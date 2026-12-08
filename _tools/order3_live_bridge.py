#!/usr/bin/env python3
"""
_tools/order3_live_bridge.py
=============================================================================
Order-3 Continuous RL Live Bridge (100% Data-Driven & Scale-Invariant)
=============================================================================
- Вход: 149D = 39D Market (16D O1 Alpha + 11D O2 Risk + 12D LOB) + 110D Agent
- Архитектура: K=4 Latent MoE + ResSwiGLU + Context Router + Per-Slot Regulator
- Token-Bucket API Rate Limiter: +0.35/s, burst cap 10.0
- 0 жестких порогов, 0 ручных весов бирж, 100% непрерывная шкала.
=============================================================================
"""

from collections import deque
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

try:
    from _tools.shm_bbo_bus import read_shm_bbo as _read_shm_bbo
except Exception:
    _read_shm_bbo = None

import numpy as np
import torch
import torch.nn.functional as F

from _tools.fused_order3_clean_tick import (
    MKT_DIM_ORDER3,
    AG_DIM_ORDER3,
    TOTAL_DIM_ORDER3,
    MEM_DIM_ORDER3,
    K_MODES_ORDER3,
    EXPERT_OUT_DIM_ORDER3,
    MOE_OUT_DIM_ORDER3,
    MOE_MLP_H_ORDER3,
    MOE_MLP_UP_DIM_ORDER3,
    ROUTER_EXTRA_DIM_ORDER3,
    ROUTER_IN_DIM_ORDER3,
    ROUTER_H_DIM_ORDER3,
    ROUTER_RES_H_ORDER3,
    ROUTER_OUT_DIM_ORDER3,
    REG_IN_DIM_ORDER3,
    REG_H_DIM_ORDER3,
    MAX_RES_BANDS_ORDER3,
    RES_PHI_DIM_ORDER3,
    M_KERN_ORDER3,
    L110_STRAT_START,
    KERN_VOL_MODE_DIM_ORDER3,
    KERN_RANK_ORDER3,
    K_WHITE_ORDER3,
    L500_LADDER_DIM_ORDER3,
    KERN_STATE_DIM_ORDER3,
    TOKEN_REFILL_PER_SEC_ORDER3,
    TOKEN_BUCKET_CAP_ORDER3,
    _apply_resonant_bank_3d,
    _eval_simplex_kernel_moe_3d,
    _extract_resonant_phi_16d,
    _fanned_slot_softmax,
    _l500_drop_pct_to_vol_bid,
    _l500_rise_pct_to_vol_ask,
    _l500_vol_to_drop_pct_bid,
    _l500_vol_to_rise_pct_ask,
    _normalize_agent_z110_per_block,
    _scale_mkt_44d,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CHAMP_PATH = BASE_DIR / "models" / "prl" / "release_champion_v1.pt"
LIVE_TOKEN_REFILL_PER_SEC = TOKEN_REFILL_PER_SEC_ORDER3
LIVE_TOKEN_BUCKET_CAP = TOKEN_BUCKET_CAP_ORDER3


class Order3LiveInferenceEngine:
    """
    Высокопроизводительный инференс-движок Order-3 для live_rl_trader.
    Обеспечивает 100% побитовый паритет с симулятором fused_order3_clean_tick.py.
    """

    def __init__(self, checkpoint_path: Optional[Union[Path, str]] = None, device: str = "cpu"):
        self.device = torch.device(device)
        p = Path(checkpoint_path) if checkpoint_path is not None else DEFAULT_CHAMP_PATH
        if not p.exists():
            cand = BASE_DIR / "models/prl/release_champion_v1.pt"
            if cand.exists():
                p = cand

        ck = torch.load(p, map_location="cpu", weights_only=False)
        self.pure_endogenous = bool(ck.get("pure_endogenous", True))

        # Веса 154D -> 384 (с бесшовной обратной совместимостью 149D / 150D -> 154D)
        w1_full = ck["w1"].to(dtype=torch.float32)
        if w1_full.shape[0] != TOTAL_DIM_ORDER3:
            old_mkt_d = w1_full.shape[0] - AG_DIM_ORDER3
            w1_adapted = torch.zeros((TOTAL_DIM_ORDER3, 384), dtype=torch.float32)
            copy_m = min(MKT_DIM_ORDER3, max(0, old_mkt_d))
            w1_adapted[:copy_m, :] = w1_full[:copy_m, :]
            w1_adapted[MKT_DIM_ORDER3:, :] = w1_full[old_mkt_d:, :]
            w1_full = w1_adapted

        self.w1_mkt = w1_full[:MKT_DIM_ORDER3, :].to(device=self.device)  # [44, 384]
        self.w1_ag = w1_full[MKT_DIM_ORDER3:, :].to(device=self.device)   # [110, 384]
        self.b1 = ck["b1"].view(1, 384).to(device=self.device, dtype=torch.float32)

        # ResSwiGLU блок
        self.w_res1 = ck["w_res1"].to(device=self.device, dtype=torch.float32)
        self.b_res1 = ck["b_res1"].view(1, 128).to(device=self.device, dtype=torch.float32)
        self.w_res2 = ck["w_res2"].to(device=self.device, dtype=torch.float32)

        # Латентная многомасштабная память (16D / 32D -> 48D + прямая связь в ствол/экспертов w_mem2h)
        wrec_raw = ck["w_rec"].to(dtype=torch.float32)
        brec_raw = ck["b_rec"].to(dtype=torch.float32).view(1, -1)
        if brec_raw.numel() != 2 * MEM_DIM_ORDER3:
            old_m = brec_raw.numel() // 2
            wrec_pad = torch.zeros((256, 2 * MEM_DIM_ORDER3), dtype=torch.float32)
            brec_pad = torch.zeros((1, 2 * MEM_DIM_ORDER3), dtype=torch.float32)
            cm_r = min(old_m, MEM_DIM_ORDER3)
            wrec_pad[:, :cm_r] = wrec_raw[:, :cm_r]
            wrec_pad[:, MEM_DIM_ORDER3 : MEM_DIM_ORDER3 + cm_r] = wrec_raw[:, old_m : old_m + cm_r]
            brec_pad[:, :cm_r] = brec_raw[:, :cm_r]
            brec_pad[:, MEM_DIM_ORDER3 : MEM_DIM_ORDER3 + cm_r] = brec_raw[:, old_m : old_m + cm_r]
            wrec_raw, brec_raw = wrec_pad, brec_pad
        self.w_rec = wrec_raw.to(device=self.device)
        self.b_rec = brec_raw.view(1, 2 * MEM_DIM_ORDER3).to(device=self.device)
        if "w_mem2h" in ck:
            wm2h_raw = ck["w_mem2h"].to(dtype=torch.float32)
            if wm2h_raw.shape == (MEM_DIM_ORDER3, 256):
                self.w_mem2h = wm2h_raw.to(device=self.device)
            else:
                wm2h_pad = torch.zeros((MEM_DIM_ORDER3, 256), dtype=torch.float32)
                cm2 = min(wm2h_raw.shape[0], MEM_DIM_ORDER3)
                wm2h_pad[:cm2, :] = wm2h_raw[:cm2, :]
                self.w_mem2h = wm2h_pad.to(device=self.device)
        else:
            self.w_mem2h = torch.zeros((MEM_DIM_ORDER3, 256), dtype=torch.float32, device=self.device)

        # Авто-определение числа мод K (поддержка как K=8 с 16D Liquid-выходами, так и старых 8D выходов!)
        bg2_numel = int(ck["b_gate2"].numel())
        self.k_modes = int(ck.get("k_modes", K_MODES_ORDER3 if bg2_numel in (K_MODES_ORDER3, 2 * K_MODES_ORDER3) else bg2_numel))
        self.moe_out_dim = self.k_modes * EXPERT_OUT_DIM_ORDER3
        self.reg_in_dim = 28 + self.k_modes

        # Двухкаскадный Вентильный рекуррентный маршрутизатор (386D -> 128 + ResSwiGLU -> 16)
        wg1_raw = ck["w_gate1"].to(dtype=torch.float32)
        bg1_raw = ck["b_gate1"].to(dtype=torch.float32).view(1, -1)
        wg2_raw = ck["w_gate2"].to(dtype=torch.float32)
        bg2_raw = ck["b_gate2"].to(dtype=torch.float32).view(1, -1)
        if wg1_raw.shape != (ROUTER_IN_DIM_ORDER3, ROUTER_H_DIM_ORDER3):
            old_rin, old_rh = wg1_raw.shape
            wg1_adap = torch.zeros((ROUTER_IN_DIM_ORDER3, ROUTER_H_DIM_ORDER3), dtype=torch.float32)
            bg1_adap = torch.zeros((1, ROUTER_H_DIM_ORDER3), dtype=torch.float32)
            ch_r = min(old_rh, ROUTER_H_DIM_ORDER3)
            bg1_adap[:, :ch_r] = bg1_raw[:, :ch_r]
            if old_rin == 386 and ROUTER_IN_DIM_ORDER3 == 402:
                wg1_adap[:378, :ch_r] = wg1_raw[:378, :ch_r]
                wg1_adap[394:402, :ch_r] = wg1_raw[378:386, :ch_r]
            elif old_rin == 370 and ROUTER_IN_DIM_ORDER3 >= 386:
                wg1_adap[:320, :ch_r] = wg1_raw[:320, :ch_r]
                wg1_adap[336:378, :ch_r] = wg1_raw[320:362, :ch_r]
                wg1_adap[ROUTER_IN_DIM_ORDER3 - 8 : ROUTER_IN_DIM_ORDER3, :ch_r] = wg1_raw[362:370, :ch_r]
            elif old_rin == 368 and ROUTER_IN_DIM_ORDER3 == 386:
                wg1_adap[:320, :ch_r] = wg1_raw[:320, :ch_r]
                wg1_adap[336:376, :ch_r] = wg1_raw[320:360, :ch_r]
                wg1_adap[378:386, :ch_r] = wg1_raw[360:368, :ch_r]
            elif old_rin == 368 and ROUTER_IN_DIM_ORDER3 == 370:
                wg1_adap[:360, :ch_r] = wg1_raw[:360, :ch_r]
                wg1_adap[362:370, :ch_r] = wg1_raw[360:368, :ch_r]
            elif old_rin == 362 and ROUTER_IN_DIM_ORDER3 >= 368:
                wg1_adap[:320, :ch_r] = wg1_raw[:320, :ch_r]
                wg1_adap[336:370, :ch_r] = wg1_raw[320:354, :ch_r]
                wg1_adap[ROUTER_IN_DIM_ORDER3 - 8 : ROUTER_IN_DIM_ORDER3, :ch_r] = wg1_raw[354:362, :ch_r]
            elif old_rin == 358 and ROUTER_IN_DIM_ORDER3 >= 362:
                wg1_adap[:320, :ch_r] = wg1_raw[:320, :ch_r]
                wg1_adap[336:366, :ch_r] = wg1_raw[320:350, :ch_r]
                wg1_adap[ROUTER_IN_DIM_ORDER3 - 8 : ROUTER_IN_DIM_ORDER3, :ch_r] = wg1_raw[350:358, :ch_r]
            elif old_rin == 326 and ROUTER_IN_DIM_ORDER3 >= 358:
                wg1_adap[:304, :ch_r] = wg1_raw[:304, :ch_r]
                wg1_adap[336:358, :ch_r] = wg1_raw[304:326, :ch_r]
            elif old_rin == 295:
                wg1_adap[:288, :ch_r] = wg1_raw[:288, :ch_r]
                wg1_adap[336:343, :ch_r] = wg1_raw[288:295, :ch_r]
            else:
                copy_r = min(ROUTER_IN_DIM_ORDER3, old_rin)
                wg1_adap[:copy_r, :ch_r] = wg1_raw[:copy_r, :ch_r]
            wg1_raw, bg1_raw = wg1_adap, bg1_adap
        if wg2_raw.shape != (ROUTER_H_DIM_ORDER3, 2 * self.k_modes):
            old_rh2, old_ro = wg2_raw.shape
            wg2_adap = torch.zeros((ROUTER_H_DIM_ORDER3, 2 * self.k_modes), dtype=torch.float32)
            bg2_adap = torch.zeros((1, 2 * self.k_modes), dtype=torch.float32)
            wg2_adap[:min(old_rh2, ROUTER_H_DIM_ORDER3), :min(old_ro, 2 * self.k_modes)] = wg2_raw[:min(old_rh2, ROUTER_H_DIM_ORDER3), :min(old_ro, 2 * self.k_modes)]
            bg2_adap[:, :min(old_ro, 2 * self.k_modes)] = bg2_raw[:, :min(old_ro, 2 * self.k_modes)]
            if old_ro <= self.k_modes:
                bg2_adap[:, self.k_modes:] = 12.0  # beta_gate=1.0 для 0.00e+00 паритета старых чекпоинтов!
            wg2_raw, bg2_raw = wg2_adap, bg2_adap
        self.w_gate1 = wg1_raw.to(device=self.device)
        self.b_gate1 = bg1_raw.view(1, ROUTER_H_DIM_ORDER3).to(device=self.device)
        if "w_gate_res1" in ck and ck["w_gate_res1"].shape == (ROUTER_H_DIM_ORDER3, 2 * ROUTER_RES_H_ORDER3):
            self.w_gate_res1 = ck["w_gate_res1"].to(device=self.device, dtype=torch.float32)
            self.b_gate_res = ck["b_gate_res"].view(1, 2 * ROUTER_RES_H_ORDER3).to(device=self.device, dtype=torch.float32)
            self.w_gate_res2 = ck["w_gate_res2"].to(device=self.device, dtype=torch.float32)
        else:
            self.w_gate_res1 = torch.zeros((ROUTER_H_DIM_ORDER3, 2 * ROUTER_RES_H_ORDER3), dtype=torch.float32, device=self.device)
            self.b_gate_res = torch.zeros((1, 2 * ROUTER_RES_H_ORDER3), dtype=torch.float32, device=self.device)
            self.w_gate_res2 = torch.zeros((ROUTER_RES_H_ORDER3, ROUTER_H_DIM_ORDER3), dtype=torch.float32, device=self.device)
        self.w_gate2 = wg2_raw.to(device=self.device)
        self.b_gate2 = bg2_raw.view(1, 2 * self.k_modes).to(device=self.device)

        # MoE эксперты (линейный путь + нелинейная Residual SwiGLU ветка на каждую моду)
        w2m_raw = ck["w2_moe"].to(dtype=torch.float32)
        b2m_raw = ck["b2_moe"].to(dtype=torch.float32).view(1, -1)
        if b2m_raw.numel() != self.moe_out_dim:
            old_ed = b2m_raw.numel() // self.k_modes
            w2m_old = w2m_raw.view(256, self.k_modes, old_ed)
            b2m_old = b2m_raw.view(1, self.k_modes, old_ed)
            w2m_pad = torch.zeros((256, self.k_modes, EXPERT_OUT_DIM_ORDER3), dtype=torch.float32)
            b2m_pad = torch.zeros((1, self.k_modes, EXPERT_OUT_DIM_ORDER3), dtype=torch.float32)
            c_ed = min(old_ed, EXPERT_OUT_DIM_ORDER3)
            w2m_pad[:, :, :c_ed] = w2m_old[:, :, :c_ed]
            b2m_pad[:, :, :c_ed] = b2m_old[:, :, :c_ed]
            if old_ed <= 45 and EXPERT_OUT_DIM_ORDER3 >= 48:
                b2m_pad[:, :, 47] = 6.0
            if old_ed <= 48 and EXPERT_OUT_DIM_ORDER3 >= 50:
                b2m_pad[:, :, 48:50] = -12.0
            if old_ed <= 50 and EXPERT_OUT_DIM_ORDER3 >= 52:
                b2m_pad[:, :, 50:52] = 12.0
            if old_ed <= 52 and EXPERT_OUT_DIM_ORDER3 >= 54:
                b2m_pad[:, :, 52:54] = -12.0
            if old_ed <= 54 and EXPERT_OUT_DIM_ORDER3 >= 55:
                b2m_pad[:, :, 54] = -12.0
            if old_ed <= 55 and EXPERT_OUT_DIM_ORDER3 >= 56:
                b2m_pad[:, :, 55] = -12.0
            if old_ed <= 56 and EXPERT_OUT_DIM_ORDER3 >= 58:
                b2m_pad[:, :, 56:58] = -12.0
            if old_ed <= 58 and EXPERT_OUT_DIM_ORDER3 >= 60:
                b2m_pad[:, :, 58:60] = -12.0
            w2m_raw = w2m_pad.reshape(256, self.moe_out_dim)
            b2m_raw = b2m_pad.reshape(1, self.moe_out_dim)
        self.w2_moe = w2m_raw.to(device=self.device)
        self.b2_moe = b2m_raw.view(1, self.moe_out_dim).to(device=self.device)
        if "w_moe_up" in ck and ck["w_moe_up"].shape == (256, MOE_MLP_UP_DIM_ORDER3):
            self.w_moe_up = ck["w_moe_up"].to(device=self.device, dtype=torch.float32)
            self.b_moe_up = ck["b_moe_up"].view(1, MOE_MLP_UP_DIM_ORDER3).to(device=self.device, dtype=torch.float32)
            wmdn_ck = ck["w_moe_dn"].to(dtype=torch.float32)
            if wmdn_ck.shape[-1] != EXPERT_OUT_DIM_ORDER3:
                wmdn_pad = torch.zeros((self.k_modes, MOE_MLP_H_ORDER3, EXPERT_OUT_DIM_ORDER3), dtype=torch.float32)
                c_dn = min(wmdn_ck.shape[-1], EXPERT_OUT_DIM_ORDER3)
                wmdn_pad[:, :, :c_dn] = wmdn_ck.view(self.k_modes, MOE_MLP_H_ORDER3, -1)[:, :, :c_dn]
                wmdn_ck = wmdn_pad
            self.w_moe_dn = wmdn_ck.view(self.k_modes, MOE_MLP_H_ORDER3, EXPERT_OUT_DIM_ORDER3).to(device=self.device, dtype=torch.float32)
        else:
            self.w_moe_up = torch.zeros((256, MOE_MLP_UP_DIM_ORDER3), dtype=torch.float32, device=self.device)
            self.b_moe_up = torch.zeros((1, MOE_MLP_UP_DIM_ORDER3), dtype=torch.float32, device=self.device)
            self.w_moe_dn = torch.zeros((self.k_modes, MOE_MLP_H_ORDER3, EXPERT_OUT_DIM_ORDER3), dtype=torch.float32, device=self.device)

        # Двухкаскадный ResSwiGLU регулятор слотов (36D -> 64 -> ResSwiGLU -> 2)
        wreg1_raw = ck["w_reg1"].to(dtype=torch.float32)
        breg1b_raw = ck["b_reg1_b"].to(dtype=torch.float32).view(1, -1)
        breg1a_raw = ck["b_reg1_a"].to(dtype=torch.float32).view(1, -1)
        wreg2_raw = ck["w_reg2"].to(dtype=torch.float32)
        if wreg1_raw.shape != (self.reg_in_dim, REG_H_DIM_ORDER3):
            old_ri, old_rh = wreg1_raw.shape
            wreg1_adap = torch.zeros((self.reg_in_dim, REG_H_DIM_ORDER3), dtype=torch.float32)
            breg1b_adap = torch.zeros((1, REG_H_DIM_ORDER3), dtype=torch.float32)
            breg1a_adap = torch.zeros((1, REG_H_DIM_ORDER3), dtype=torch.float32)
            wreg2_adap = torch.zeros((REG_H_DIM_ORDER3, 2), dtype=torch.float32)
            cr_h = min(old_rh, REG_H_DIM_ORDER3)
            if old_ri == 24 + self.k_modes and self.reg_in_dim == 28 + self.k_modes:
                wreg1_adap[:24, :cr_h] = wreg1_raw[:24, :cr_h]
                wreg1_adap[28 : 28 + self.k_modes, :cr_h] = wreg1_raw[24 : 24 + self.k_modes, :cr_h]
            elif old_ri == 26:
                wreg1_adap[:22, :cr_h] = wreg1_raw[:22, :cr_h]
                wreg1_adap[28:32, :cr_h] = wreg1_raw[22:26, :cr_h]
            else:
                cr_reg = min(self.reg_in_dim, old_ri)
                wreg1_adap[:cr_reg, :cr_h] = wreg1_raw[:cr_reg, :cr_h]
            breg1b_adap[:, :cr_h] = breg1b_raw[:, :cr_h]
            breg1a_adap[:, :cr_h] = breg1a_raw[:, :cr_h]
            wreg2_adap[:cr_h, :] = wreg2_raw[:cr_h, :]
            wreg1_raw, breg1b_raw, breg1a_raw, wreg2_raw = wreg1_adap, breg1b_adap, breg1a_adap, wreg2_adap
        self.w_reg1 = wreg1_raw.to(device=self.device)
        self.b_reg1_b = breg1b_raw.view(1, REG_H_DIM_ORDER3).to(device=self.device)
        self.b_reg1_a = breg1a_raw.view(1, REG_H_DIM_ORDER3).to(device=self.device)
        if "w_reg_res1" in ck and ck["w_reg_res1"].shape == (REG_H_DIM_ORDER3, 64):
            self.w_reg_res1 = ck["w_reg_res1"].to(device=self.device, dtype=torch.float32)
            self.b_reg_res = ck["b_reg_res"].view(1, 64).to(device=self.device, dtype=torch.float32)
            self.w_reg_res2 = ck["w_reg_res2"].to(device=self.device, dtype=torch.float32)
        else:
            self.w_reg_res1 = torch.zeros((REG_H_DIM_ORDER3, 64), dtype=torch.float32, device=self.device)
            self.b_reg_res = torch.zeros((1, 64), dtype=torch.float32, device=self.device)
            self.w_reg_res2 = torch.zeros((32, REG_H_DIM_ORDER3), dtype=torch.float32, device=self.device)
        self.w_reg2 = wreg2_raw.to(device=self.device)
        self.b_reg2_b = ck["b_reg2_b"].view(1, 2).to(device=self.device, dtype=torch.float32)
        self.b_reg2_a = ck["b_reg2_a"].view(1, 2).to(device=self.device, dtype=torch.float32)

        # L95: Узкополосный банк резонаторов High-Q Resonant Equalizer (по умолчанию res_amp=0 -> 0.00e+00 паритет с H_0!)
        if "res_amp" in ck and ck["res_amp"].numel() == MAX_RES_BANDS_ORDER3:
            self.res_amp = ck["res_amp"].to(dtype=torch.float32, device=self.device).view(1, 1, MAX_RES_BANDS_ORDER3)
            self.res_center = ck["res_center"].to(dtype=torch.float32, device=self.device).view(1, MAX_RES_BANDS_ORDER3, RES_PHI_DIM_ORDER3)
            self.res_q = ck["res_q"].to(dtype=torch.float32, device=self.device).view(1, MAX_RES_BANDS_ORDER3, RES_PHI_DIM_ORDER3)
            self.res_du = ck["res_du"].to(dtype=torch.float32, device=self.device).view(1, MAX_RES_BANDS_ORDER3, EXPERT_OUT_DIM_ORDER3)
            if "res_p" in ck and ck["res_p"].numel() == MAX_RES_BANDS_ORDER3:
                self.res_p = ck["res_p"].to(dtype=torch.float32, device=self.device).view(1, 1, MAX_RES_BANDS_ORDER3)
            else:
                self.res_p = torch.zeros((1, 1, MAX_RES_BANDS_ORDER3), dtype=torch.float32, device=self.device)
            if "res_phi_mean" in ck and ck["res_phi_mean"].numel() == RES_PHI_DIM_ORDER3:
                self.res_phi_mean = ck["res_phi_mean"].to(dtype=torch.float32, device=self.device).view(1, 1, RES_PHI_DIM_ORDER3)
            else:
                self.res_phi_mean = torch.zeros((1, 1, RES_PHI_DIM_ORDER3), dtype=torch.float32, device=self.device)
            if "res_phi_proj" in ck and ck["res_phi_proj"].numel() == RES_PHI_DIM_ORDER3 * RES_PHI_DIM_ORDER3:
                self.res_phi_proj = ck["res_phi_proj"].to(dtype=torch.float32, device=self.device).view(1, RES_PHI_DIM_ORDER3, RES_PHI_DIM_ORDER3)
            else:
                self.res_phi_proj = torch.eye(RES_PHI_DIM_ORDER3, dtype=torch.float32, device=self.device).unsqueeze(0)
        else:
            self.res_amp = torch.zeros((1, 1, MAX_RES_BANDS_ORDER3), dtype=torch.float32, device=self.device)
            self.res_center = torch.zeros((1, MAX_RES_BANDS_ORDER3, RES_PHI_DIM_ORDER3), dtype=torch.float32, device=self.device)
            self.res_q = torch.ones((1, MAX_RES_BANDS_ORDER3, RES_PHI_DIM_ORDER3), dtype=torch.float32, device=self.device)
            self.res_du = torch.zeros((1, MAX_RES_BANDS_ORDER3, EXPERT_OUT_DIM_ORDER3), dtype=torch.float32, device=self.device)
            self.res_p = torch.zeros((1, 1, MAX_RES_BANDS_ORDER3), dtype=torch.float32, device=self.device)
            self.res_phi_mean = torch.zeros((1, 1, RES_PHI_DIM_ORDER3), dtype=torch.float32, device=self.device)
            self.res_phi_proj = torch.eye(RES_PHI_DIM_ORDER3, dtype=torch.float32, device=self.device).unsqueeze(0)

        # Simplex Mahalanobis–Subbotin Kernel-MoE (M=32, 296D, при alpha=-100 -> 0.00e+00 паритет с H_0!):
        if "kern_alpha" in ck and ck["kern_alpha"].numel() in (16, M_KERN_ORDER3):
            m_in = int(ck["kern_alpha"].numel())
            ka_in = ck["kern_alpha"].to(dtype=torch.float32).view(1, 1, m_in)
            kp_in = ck["kern_p"].to(dtype=torch.float32).view(1, 1, m_in)
            kpr_in = ck["kern_proj"].to(dtype=torch.float32).view(m_in, KERN_RANK_ORDER3, -1)
            kmu_in = ck["kern_mu"].to(dtype=torch.float32).view(m_in, -1)
            ku_in = ck["kern_u"].to(dtype=torch.float32).view(1, m_in, EXPERT_OUT_DIM_ORDER3)

            ka_full = torch.full((1, 1, M_KERN_ORDER3), -100.0, dtype=torch.float32)
            kp_full = torch.ones((1, 1, M_KERN_ORDER3), dtype=torch.float32)
            kpr = torch.zeros((M_KERN_ORDER3, KERN_RANK_ORDER3, KERN_STATE_DIM_ORDER3), dtype=torch.float32)
            kmu = torch.zeros((M_KERN_ORDER3, KERN_STATE_DIM_ORDER3), dtype=torch.float32)
            ku_full = torch.zeros((1, M_KERN_ORDER3, EXPERT_OUT_DIM_ORDER3), dtype=torch.float32)

            cm_k = min(m_in, M_KERN_ORDER3)
            cd_k = min(KERN_STATE_DIM_ORDER3, kpr_in.shape[-1])
            ka_full[:, :, :cm_k] = ka_in[:, :, :cm_k]
            kp_full[:, :, :cm_k] = kp_in[:, :, :cm_k]
            kpr[:cm_k, :, :cd_k] = kpr_in[:cm_k, :, :cd_k]
            kmu[:cm_k, :cd_k] = kmu_in[:cm_k, :cd_k]
            ku_full[:, :cm_k, :] = ku_in[:, :cm_k, :]

            self.kern_alpha = ka_full.to(device=self.device)
            self.kern_p = kp_full.to(device=self.device)
            self.kern_bmu = torch.matmul(kpr, kmu.unsqueeze(-1)).squeeze(-1).view(1, 1, M_KERN_ORDER3, KERN_RANK_ORDER3).to(device=self.device)
            self.kern_proj_flat = kpr.permute(2, 0, 1).reshape(1, KERN_STATE_DIM_ORDER3, M_KERN_ORDER3 * KERN_RANK_ORDER3).to(device=self.device)
            self.kern_u = ku_full.to(device=self.device)
            ksl_full = torch.zeros((M_KERN_ORDER3, KERN_RANK_ORDER3, EXPERT_OUT_DIM_ORDER3), dtype=torch.float32)
            if "kern_slope" in ck and ck["kern_slope"].numel() == m_in * KERN_RANK_ORDER3 * EXPERT_OUT_DIM_ORDER3:
                ksl_full[:cm_k] = ck["kern_slope"].to(dtype=torch.float32).view(m_in, KERN_RANK_ORDER3, EXPERT_OUT_DIM_ORDER3)[:cm_k]
            self.kern_slope_flat = ksl_full.reshape(1, M_KERN_ORDER3 * KERN_RANK_ORDER3, EXPERT_OUT_DIM_ORDER3).to(device=self.device)
            kvm_full = torch.zeros((1, 1, KERN_VOL_MODE_DIM_ORDER3), dtype=torch.float32, device=self.device)
            if "kern_vol_mode" in ck and ck["kern_vol_mode"].numel() >= 2:
                kv_in = ck["kern_vol_mode"].to(dtype=torch.float32, device=self.device).view(-1)
                n_kv = min(KERN_VOL_MODE_DIM_ORDER3, int(kv_in.numel()))
                kvm_full[0, 0, :n_kv] = kv_in[:n_kv]
            self.kern_vol_mode = kvm_full
        else:
            self.kern_alpha = torch.full((1, 1, M_KERN_ORDER3), -100.0, dtype=torch.float32, device=self.device)
            self.kern_p = torch.ones((1, 1, M_KERN_ORDER3), dtype=torch.float32, device=self.device)
            self.kern_proj_flat = torch.zeros((1, KERN_STATE_DIM_ORDER3, M_KERN_ORDER3 * KERN_RANK_ORDER3), dtype=torch.float32, device=self.device)
            self.kern_bmu = torch.zeros((1, 1, M_KERN_ORDER3, KERN_RANK_ORDER3), dtype=torch.float32, device=self.device)
            self.kern_u = torch.zeros((1, M_KERN_ORDER3, EXPERT_OUT_DIM_ORDER3), dtype=torch.float32, device=self.device)
            self.kern_slope_flat = torch.zeros((1, M_KERN_ORDER3 * KERN_RANK_ORDER3, EXPERT_OUT_DIM_ORDER3), dtype=torch.float32, device=self.device)
            self.kern_vol_mode = torch.zeros((1, 1, KERN_VOL_MODE_DIM_ORDER3), dtype=torch.float32, device=self.device)

        # Внутреннее состояние (64D память + Liquid-вентили роутера и плана!)
        self.mem_h = torch.zeros((1, MEM_DIM_ORDER3), dtype=torch.float32, device=self.device)
        self.gate_state = torch.zeros((1, self.k_modes), dtype=torch.float32, device=self.device)
        self.strat_state = torch.zeros((1, EXPERT_OUT_DIM_ORDER3), dtype=torch.float32, device=self.device)
        self.api_tokens = float(LIVE_TOKEN_BUCKET_CAP)
        self.last_ts = time.time()
        self._runtime_restored = False
        self._last_state_save_ts = 0.0
        self.echelon_k01 = torch.linspace(0.0, 1.0, 12, dtype=torch.float32, device=self.device)

    def maybe_restore_runtime_state(self, state_path: Optional[Path] = None) -> bool:
        """Бесшовное восстановление 64D памяти mem_h с точным экспоненциальным затуханием на время рестарта (0с раскачки!)."""
        if self._runtime_restored:
            return False
        self._runtime_restored = True
        sp = state_path or (BASE_DIR / "data" / "logs" / ".order3_engine_state.pt")
        if not sp.exists():
            return False
        try:
            st = torch.load(sp, map_location=self.device, weights_only=False)
            dt = max(0.0, time.time() - float(st.get("ts", 0.0)))
            if dt > 7200.0:
                return False
            mh = st.get("mem_h")
            if mh is not None and tuple(mh.shape) == (1, MEM_DIM_ORDER3):
                # 8 банков по 8 ячеек с базовыми вентилями sigmoid([1.0, 3.8, 5.2, 6.6, 2.2, 4.5, 7.5, 8.9])
                g_base = torch.sigmoid(torch.tensor([1.0, 3.8, 5.2, 6.6, 2.2, 4.5, 7.5, 8.9], dtype=torch.float32, device=self.device))
                decay_64 = torch.pow(g_base, float(dt)).repeat_interleave(8).view(1, MEM_DIM_ORDER3)
                self.mem_h.copy_(mh.to(device=self.device, dtype=torch.float32) * decay_64)
            gs = st.get("gate_state")
            if gs is not None and tuple(gs.shape) == (1, self.k_modes) and dt < 600.0:
                self.gate_state.copy_(gs.to(device=self.device, dtype=torch.float32))
            ss = st.get("strat_state")
            if ss is not None and tuple(ss.shape) == (1, EXPERT_OUT_DIM_ORDER3) and dt < 600.0:
                self.strat_state.copy_(ss.to(device=self.device, dtype=torch.float32))
            return True
        except Exception:
            return False

    def maybe_save_runtime_state(self, now_ts: float, interval_s: float = 15.0, state_path: Optional[Path] = None) -> None:
        if now_ts - self._last_state_save_ts < interval_s:
            return
        self._last_state_save_ts = now_ts
        sp = state_path or (BASE_DIR / "data" / "logs" / ".order3_engine_state.pt")
        try:
            sp.parent.mkdir(parents=True, exist_ok=True)
            tmp = sp.with_name(sp.name + f".tmp.{os.getpid()}")
            torch.save(
                {
                    "ts": float(now_ts),
                    "mem_h": self.mem_h.detach().cpu(),
                    "gate_state": self.gate_state.detach().cpu(),
                    "strat_state": self.strat_state.detach().cpu(),
                },
                tmp,
            )
            os.replace(tmp, sp)
        except Exception:
            pass

    def refill_tokens(self, now_ts: float) -> float:
        dt = max(0.0, min(10.0, now_ts - self.last_ts))
        self.last_ts = now_ts
        self.api_tokens = min(LIVE_TOKEN_BUCKET_CAP, self.api_tokens + LIVE_TOKEN_REFILL_PER_SEC * dt)
        return self.api_tokens

    @torch.no_grad()
    def forward_tick(
        self,
        z_mkt_39d: np.ndarray,
        z_ag_110d: np.ndarray,
        b1: float,
        a1: float,
        budget: float,
        pos_qty: float,
        cash: float,
        bid_px_12: np.ndarray,
        bid_qty_12: np.ndarray,
        ask_px_12: np.ndarray,
        ask_qty_12: np.ndarray,
        tick_sz: float = 0.0001,
        maker_fee: float = 0.0010,
        trader_entry: float = 0.0,
        bid_act_12: Optional[np.ndarray] = None,
        ask_act_12: Optional[np.ndarray] = None,
        now_ts: float = 0.0,
        bid_qa_12: Optional[np.ndarray] = None,
        bid_qa0_12: Optional[np.ndarray] = None,
        ask_qa_12: Optional[np.ndarray] = None,
        ask_qa0_12: Optional[np.ndarray] = None,
        bp_10: Optional[np.ndarray] = None,
        bq_10: Optional[np.ndarray] = None,
        ap_10: Optional[np.ndarray] = None,
        aq_10: Optional[np.ndarray] = None,
        roll_sell_1s: float = 10.0,
        roll_buy_1s: float = 10.0,
        hold_sec: float = 0.0,
        min_buy_px: float = 0.0,
        low_tranche_qty: float = 0.0,
        last_sell_px: float = 0.0,
        last_sell_age_s: float = 99999.0,
    ) -> Dict[str, Any]:
        """
        Полный шаг инференса Order-3 (L46/L48 100% паритет с fused_order3_clean_tick.py).
        """
        # Тензоры (поддерживает 128D или полный 240D = [zm_128, fk_96, l500_16])
        zm_in = torch.from_numpy(z_mkt_39d).to(device=self.device, dtype=torch.float32).view(1, -1)
        if zm_in.shape[-1] >= MKT_DIM_ORDER3 + K_WHITE_ORDER3 + L500_LADDER_DIM_ORDER3:
            fk96_1 = zm_in[:, MKT_DIM_ORDER3 : MKT_DIM_ORDER3 + K_WHITE_ORDER3]
            l500_1 = zm_in[:, MKT_DIM_ORDER3 + K_WHITE_ORDER3 : MKT_DIM_ORDER3 + K_WHITE_ORDER3 + L500_LADDER_DIM_ORDER3]
        else:
            fk96_1 = torch.zeros((1, K_WHITE_ORDER3), dtype=torch.float32, device=self.device)
            l500_1 = torch.zeros((1, L500_LADDER_DIM_ORDER3), dtype=torch.float32, device=self.device)
        if zm_in.shape[-1] < MKT_DIM_ORDER3:
            zm_in = torch.cat([zm_in, torch.zeros((1, MKT_DIM_ORDER3 - zm_in.shape[-1]), dtype=torch.float32, device=self.device)], dim=-1)
        zm = _scale_mkt_44d(zm_in[:, :MKT_DIM_ORDER3], torch.float32)
        za = torch.from_numpy(z_ag_110d).to(device=self.device, dtype=torch.float32).view(1, AG_DIM_ORDER3).clone()
        kvm_vec = self.kern_vol_mode.view(-1)
        is_l110 = bool(kvm_vec.numel() >= 8 and float(kvm_vec[2].item()) > 0.5)
        is_l111 = bool(kvm_vec.numel() >= 8 and float(kvm_vec[2].item()) > 1.5)
        if is_l110:
            za[:, 5] = 0.0
            za[:, 57] = 0.0
        za_norm = _normalize_agent_z110_per_block(za, torch.float32)

        # 1. 194D -> 384
        pre_all = (zm @ self.w1_mkt + self.b1) + (za_norm @ self.w1_ag)
        h_base = torch.relu(pre_all[:, :256])
        h_gate = (2.0 * torch.sigmoid(pre_all[:, 256:384])).repeat_interleave(2, dim=-1)
        h1 = h_base * h_gate

        # ResSwiGLU
        res_pre = h1 @ self.w_res1 + self.b_res1
        res_mid = torch.relu(res_pre[:, :64]) * (2.0 * torch.sigmoid(res_pre[:, 64:128]))
        h2 = h1 + res_mid @ self.w_res2

        # 8-горизонтная латентная память 64D + обратная проекция в экспертов и роутер h2_ctx
        rec_raw = h2 @ self.w_rec + self.b_rec
        rec_u = torch.tanh(rec_raw[:, :MEM_DIM_ORDER3])
        rec_gate = torch.cat(
            [
                torch.sigmoid(rec_raw[:, 64:72] + 1.0),
                torch.sigmoid(rec_raw[:, 72:80] + 3.8),
                torch.sigmoid(rec_raw[:, 80:88] + 5.2),
                torch.sigmoid(rec_raw[:, 88:96] + 6.6),
                torch.sigmoid(rec_raw[:, 96:104] + 2.2),
                torch.sigmoid(rec_raw[:, 104:112] + 4.5),
                torch.sigmoid(rec_raw[:, 112:120] + 7.5),
                torch.sigmoid(rec_raw[:, 120:128] + 8.9),
            ],
            dim=-1,
        )
        self.mem_h = rec_gate * self.mem_h + (1.0 - rec_gate) * rec_u
        h2_ctx = h2 + self.mem_h @ self.w_mem2h

        # Двухкаскадный Вентильный рекуррентный маршрутизатор (386D -> 128 SiLU + ResSwiGLU -> 16)
        acct_8d = za[:, 54:62]
        queue_8d = za[:, 62:70]
        r_extra_30d = torch.cat(
            [
                zm[:, 0:1], zm[:, 40:44], zm[:, 44:45], zm[:, 48:49],
                zm[:, 29:34], zm[:, 36:37], zm[:, 39:40], zm[:, 55:56], zm[:, 12:13],
                zm[:, 60:66],
                zm[:, 72:76], zm[:, 79:82], zm[:, 83:84],
                zm[:, 84:88],
                zm[:, 88:96],
                zm[:, 96:112],
            ],
            dim=-1,
        )
        prev_g_mode = torch.softmax(self.gate_state, dim=-1)
        router_in = torch.cat([h2_ctx, acct_8d, queue_8d, self.mem_h, r_extra_30d, prev_g_mode], dim=-1)
        r_hid1 = F.silu(router_in @ self.w_gate1 + self.b_gate1)
        r_res_pre = r_hid1 @ self.w_gate_res1 + self.b_gate_res
        r_res_act = F.silu(r_res_pre[:, :ROUTER_RES_H_ORDER3]) * (2.0 * torch.sigmoid(r_res_pre[:, ROUTER_RES_H_ORDER3:]))
        r_hid = r_hid1 + r_res_act @ self.w_gate_res2
        gate_out = (r_hid @ self.w_gate2 + self.b_gate2).float()
        raw_logits = gate_out[:, :self.k_modes]
        beta_gate = torch.sigmoid(gate_out[:, self.k_modes : 2 * self.k_modes])
        self.gate_state = (1.0 - beta_gate) * self.gate_state + beta_gate * raw_logits
        g_mode = torch.softmax(self.gate_state, dim=-1)

        # K Нелинейных экспертов (Linear 60D + Residual SwiGLU 256 -> 96 [48 gated] -> 60D)
        moe_lin = (h2_ctx @ self.w2_moe + self.b2_moe).float().view(1, self.k_modes, EXPERT_OUT_DIM_ORDER3)
        moe_up = (h2_ctx @ self.w_moe_up + self.b_moe_up).view(1, self.k_modes, 2 * MOE_MLP_H_ORDER3)
        moe_act = F.silu(moe_up[:, :, :MOE_MLP_H_ORDER3]) * (2.0 * torch.sigmoid(moe_up[:, :, MOE_MLP_H_ORDER3:]))
        moe_mlp = torch.matmul(moe_act.permute(1, 0, 2), self.w_moe_dn).permute(1, 0, 2).float()
        moe_all = moe_lin + moe_mlp
        z_state_3d = torch.cat([zm.float(), self.mem_h.float(), acct_8d.float(), fk96_1.float()], dim=-1).unsqueeze(0)  # [1, 1, 296]
        strat_inst_3d, g_mode_3d = _eval_simplex_kernel_moe_3d(
            self.gate_state.unsqueeze(0),
            moe_all.unsqueeze(0),
            z_state_3d,
            self.kern_alpha,
            self.kern_p,
            self.kern_proj_flat,
            self.kern_bmu,
            self.kern_u,
            self.kern_slope_flat,
            self.kern_vol_mode,
        )
        strat_inst = strat_inst_3d.squeeze(0)
        g_mode = g_mode_3d.squeeze(0)
        # Диагностическая телеметрия симплекс-ядер (не влияет на вычисления стратегии!):
        kern_sum_w = float(max(0.0, 1.0 - float(g_mode.sum().item())))
        kern_top_tag = ""
        if float(self.kern_alpha.max().item()) > -50.0:
            pj_1d = torch.bmm(z_state_3d.float(), self.kern_proj_flat.float()).view(M_KERN_ORDER3, KERN_RANK_ORDER3)
            d2_1d = ((pj_1d - self.kern_bmu.view(M_KERN_ORDER3, KERN_RANK_ORDER3)) ** 2).sum(dim=-1)
            act_m = self.kern_alpha.view(-1) > -50.0
            if bool(act_m.any()):
                ell_1d = self.kern_alpha.view(-1) - 0.5 * torch.pow(d2_1d + 1e-8, torch.clamp(self.kern_p.view(-1), 0.25, 6.0))
                ell_masked = torch.where(act_m, ell_1d, torch.full_like(ell_1d, -100.0))
                k_best = int(torch.argmax(ell_masked).item())
                d2_best = float(d2_1d[k_best].item())
                kern_top_tag = f"K#{k_best}={kern_sum_w:.0%}(d²={d2_best:.1f})"
        phi_16 = _extract_resonant_phi_16d(self.mem_h.unsqueeze(0), zm.unsqueeze(0), acct_8d[:, 1:2])  # [1, 1, 16]
        strat_inst = strat_inst + _apply_resonant_bank_3d(
            phi_16, self.res_amp, self.res_center, self.res_q, self.res_du, strat_inst[:, 0:1].unsqueeze(0), self.res_p, self.res_phi_mean, self.res_phi_proj
        ).squeeze(0)
        alpha_bid = torch.sigmoid(strat_inst[:, 50:51])
        alpha_ask = torch.sigmoid(strat_inst[:, 51:52])
        bid_blend = (1.0 - alpha_bid) * self.strat_state + alpha_bid * strat_inst
        ask_blend = (1.0 - alpha_ask) * self.strat_state + alpha_ask * strat_inst
        strat_merged = torch.cat(
            [
                bid_blend[:, 0:13],
                ask_blend[:, 13:20],
                (strat_inst[:, 20:24] if is_l110 else ask_blend[:, 20:24]),
                ask_blend[:, 24:25],
                strat_inst[:, 25:26],
                bid_blend[:, 26:35], ask_blend[:, 35:36], strat_inst[:, 36:37],
                bid_blend[:, 37:41], ask_blend[:, 41:44], bid_blend[:, 44:45],
                ask_blend[:, 45:47], bid_blend[:, 47:48], strat_inst[:, 48:49],
                ask_blend[:, 49:50], strat_inst[:, 50:52],
                ask_blend[:, 52:53], bid_blend[:, 53:54],
                ask_blend[:, 54:55], bid_blend[:, 55:59], strat_inst[:, 59:60],
            ],
            dim=-1,
        )
        self.strat_state = strat_merged
        strat_raw = strat_merged.squeeze(0)  # [60]

        # 1C. 100% Эндогенная экспозиция [0..1] + L93 Двухтраншевый Изолятор [59] (1-в-1 с fused_order3_clean_tick.py):
        rel_sp_now = (a1 - b1) / max(tick_sz, float(b1))
        wide_sp_gate = min(1.0, max(0.0, (rel_sp_now - 0.0035) / 0.0045))
        eff_micro_s = float(torch.sigmoid(strat_raw[55]).item()) * wide_sp_gate
        pod_cap_mult = 1.0 - 0.80 * float(torch.sigmoid(strat_raw[59]).item())
        exp_bid_frac = max(float(torch.sigmoid(strat_raw[0]).item()) * pod_cap_mult, 0.065 * eff_micro_s)
        renorm_blend = float(torch.sigmoid(strat_raw[47]).item())

        tau_b_t = 0.08 + 2.42 * torch.sigmoid(strat_raw[34:35])
        tau_a_t = 0.08 + 2.42 * torch.sigmoid(strat_raw[35:36])
        max_share_b_t = 0.08 + 0.92 * torch.sigmoid(strat_raw[44:45])
        max_share_a_t = 0.08 + 0.92 * torch.sigmoid(strat_raw[44:45] + 0.25)

        logits_b_12 = strat_raw[1:13].clone()
        logits_b_12[0] = logits_b_12[0] + 5.0 * eff_micro_s
        pi_b_t = _fanned_slot_softmax(logits_b_12.unsqueeze(0), tau_b_t, max_share_b_t, floor=0.005).squeeze(0)
        pi_a_t = _fanned_slot_softmax(strat_raw[13:25].unsqueeze(0), tau_a_t, max_share_a_t, floor=0.005).squeeze(0)

        # 2. Непрерывные эндогенные Taker-вентили (Exit ch 25 + Impulse Wave Buy ch 48):
        u_taker = float(torch.tanh(F.relu(strat_raw[25])).item())
        u_taker_buy = float(torch.tanh(F.relu(strat_raw[48] - 1.2)).item())
        max_slip_pct = 0.005 + 0.145 * float(torch.sigmoid(strat_raw[36]).item())

        # 3. Полно-спредовая геометрия 24 слотов + L72..L79 Micro-Sniper [55] (1-в-1 с fused_order3_clean_tick.py):
        spread_room = max(0.0, a1 - b1 - tick_sz)
        inside_b = spread_room * float(torch.sigmoid(strat_raw[37]).item())
        sniper_front = float(torch.sigmoid(strat_raw[53]).item())
        retreat_b = b1 * 0.04 * float(torch.sigmoid(strat_raw[38]).item()) * (1.0 - sniper_front)
        span_b_usd = b1 * (0.0005 + 0.2495 * float(torch.sigmoid(strat_raw[39]).item()))
        gamma_b = 0.40 + 2.10 * float(torch.sigmoid(strat_raw[40]).item())

        curve_b = torch.pow(self.echelon_k01, gamma_b)
        ech0_m = (self.echelon_k01 < 0.01).float()
        eff_retreat_k = retreat_b * (1.0 - ech0_m * eff_micro_s)
        micro_step_in = min(spread_room, 2.0 * tick_sz) * eff_micro_s
        eff_inside_k = torch.clamp(inside_b + ech0_m * micro_step_in, max=spread_room)
        raw_t_bid = (b1 + eff_inside_k - eff_retreat_k) - span_b_usd * curve_b

        vol_q_w_f = float(torch.clamp(self.kern_vol_mode.view(-1)[0], 0.0, 1.0).item())
        has_l500_f = 1.0 if float(l500_1[0, 6].item()) > 1.0 else 0.0
        eff_vq_f = vol_q_w_f * has_l500_f
        if eff_vq_f > 0.0:
            sell_1h_f = max(500.0, float(l500_1[0, 14].item()))
            s38_f = float(torch.sigmoid(strat_raw[38]).item())
            s39_f = float(torch.sigmoid(strat_raw[39]).item())
            v_front_f = sell_1h_f * (0.12 * s38_f * s38_f) * (1.0 - sniper_front)
            v_span_f = sell_1h_f * (0.004 + 0.30 * s39_f)
            v_targ_12 = v_front_f * (1.0 - ech0_m * eff_micro_s) + v_span_f * curve_b
            drop_vol_12 = _l500_vol_to_drop_pct_bid(l500_1[:, 0:7], v_targ_12.unsqueeze(0), 1, 1, 12).squeeze(0)
            vol_t_bid = (b1 + eff_inside_k) * (1.0 - drop_vol_12)
            raw_t_bid = (1.0 - eff_vq_f) * raw_t_bid + eff_vq_f * vol_t_bid
        # T0.6: Якорь рециклинга [56] — потолок откупа ниже last_sell_px (1-в-1 с fused_order3_clean_tick.py):
        s_age_f = max(0.0, float(last_sell_age_s))
        if float(last_sell_px) > 1e-4 and s_age_f < 3600.0:
            rec_w_s = float(torch.sigmoid(strat_raw[56]).item()) * math.exp(-s_age_f / 1800.0)
            rec_w_k = rec_w_s * (1.0 - ech0_m * eff_micro_s)
            rec_disc = 0.0040 + 0.0160 * float(torch.sigmoid(strat_raw[56] - 1.0).item())
            rec_cap_px = float(last_sell_px) * (1.0 - rec_disc)
            raw_t_bid = (1.0 - rec_w_k) * raw_t_bid + rec_w_k * torch.clamp(raw_t_bid, max=rec_cap_px)
        # L93 Wall-Anchored Offset [58] (1-в-1 с fused_order3_clean_tick.py):
        w_dist_raw = min(1.50, max(0.003, float(zm[0, 110].item()) * 0.5 + 0.50))
        w_str_raw = float(zm[0, 111].item()) * 0.4 + 0.35
        if w_dist_raw < 0.98 and w_str_raw > 0.18:
            wall_front_px = b1 * (1.0 - 0.06 * w_dist_raw) + tick_sz
            w_wall_k = float(torch.sigmoid(strat_raw[58]).item()) * torch.pow(1.0 - self.echelon_k01, 2.0)
            raw_t_bid = (1.0 - w_wall_k) * raw_t_bid + w_wall_k * wall_front_px
        max_maker_bid = max(tick_sz, a1 - tick_sz)
        t_bid_px = torch.clamp(torch.round(torch.clamp(raw_t_bid, max=max_maker_bid) / tick_sz) * tick_sz, min=tick_sz)

        hp_now_b = pos_qty >= 2.0
        ref_entry = float(trader_entry) * (1.0 + 2.0 * maker_fee) if (hp_now_b and trader_entry > 1e-4) else a1
        has_low_tr = hp_now_b and (float(low_tranche_qty) >= 2.0) and (float(min_buy_px) > 1e-4)
        low_ref_entry = (float(min_buy_px) * (1.0 + 2.0 * maker_fee)) if has_low_tr else ref_entry
        tranche_s = float(torch.sigmoid(strat_raw[52]).item()) if has_low_tr else 0.0
        ech_front_sq = torch.pow(1.0 - self.echelon_k01, 2.0)
        tranche_w_k = tranche_s * ech_front_sq
        ref_entry_k = ref_entry * (1.0 - tranche_w_k) + low_ref_entry * tranche_w_k
        unwind_s = float(torch.sigmoid(strat_raw[54]).item())
        unwind_w_k = (unwind_s * ech_front_sq) * (ref_entry_k > a1).float()
        eff_ref_entry_k = ref_entry_k * (1.0 - unwind_w_k) + a1 * unwind_w_k

        skew_blend = float(torch.sigmoid(strat_raw[41]).item())
        z42_t = strat_raw[42]
        t42_s = float(torch.tanh(z42_t * 0.25).item())
        wave_hold_pct = 0.10 * float(torch.sigmoid(strat_raw[49] - 1.2).item())
        ask_edge_pct = 0.0035 * float(torch.tanh(z42_t).item()) + 0.0765 * (t42_s * t42_s * t42_s) + wave_hold_pct
        span_a_usd = a1 * (0.0005 + 0.2495 * float(torch.sigmoid(strat_raw[39] + 0.5 * z42_t + strat_raw[45]).item()))
        gamma_a = 0.40 + 2.10 * float(torch.sigmoid(strat_raw[40] + strat_raw[46]).item())

        inside_a = spread_room * float(torch.sigmoid(strat_raw[43]).item())
        anchor_base_a_k = a1 + skew_blend * (eff_ref_entry_k - a1) + (a1 * ask_edge_pct - inside_a)
        min_maker_ask = b1 + tick_sz
        curve_a = torch.pow(self.echelon_k01, gamma_a)
        raw_t_ask = anchor_base_a_k + span_a_usd * curve_a
        if eff_vq_f > 0.0:
            buy_1h_f = max(300.0, float(l500_1[0, 15].item()))
            v_span_a_f = buy_1h_f * (0.004 + 0.30 * float(torch.sigmoid(strat_raw[39] + 0.5 * z42_t + strat_raw[45]).item()))
            rise_vol_12 = _l500_vol_to_rise_pct_ask(l500_1[:, 7:12], (v_span_a_f * curve_a).unsqueeze(0), 1, 1, 12).squeeze(0)
            vol_t_ask = anchor_base_a_k * (1.0 + rise_vol_12)
            raw_t_ask = (1.0 - eff_vq_f) * raw_t_ask + eff_vq_f * vol_t_ask
        t_ask_px = torch.maximum(torch.full_like(raw_t_ask, min_maker_ask), torch.round(raw_t_ask / tick_sz) * tick_sz)

        tot_bud_eff = max(budget, cash + pos_qty * b1)
        ask_act_frac_f = 1.0
        p_star_f = 0.5 * (b1 + a1)
        if is_l110:
            b1_t = torch.tensor([b1], dtype=torch.float32, device=self.device)
            a1_t = torch.tensor([a1], dtype=torch.float32, device=self.device)
            mid_t = 0.5 * (b1_t + a1_t)
            pos_t = torch.tensor([float(pos_qty)], dtype=torch.float32, device=self.device)
            bud_t = torch.clamp(torch.maximum(torch.tensor([float(budget)], dtype=torch.float32, device=self.device), torch.tensor([float(cash)], dtype=torch.float32, device=self.device) + pos_t * b1_t), min=25.0)
            p_star_t = mid_t * (1.0 + 0.04 * torch.tanh(strat_raw[20:21]))
            p_star_f = float(p_star_t.item())
            w_pct_t = 0.0030 + 0.0570 * torch.sigmoid(strat_raw[21:22])
            drift_t = torch.tanh(strat_raw[22:23])
            conf_t = torch.sigmoid(strat_raw[23:24] + 1.1)
            kap_fl_t = 0.05 + 0.95 * torch.sigmoid(kvm_vec[3:4])
            kap_bk_t = 0.05 + 0.95 * torch.sigmoid(kvm_vec[4:5])
            sk_gain_t = 0.15 + 1.35 * torch.sigmoid(kvm_vec[5:6])
            dq_gain_t = 0.10 + 0.38 * torch.sigmoid(kvm_vec[6:7])
            min_hsp_t = 2.2 * maker_fee + 0.0080 * torch.sigmoid(kvm_vec[7:8])
            s1h_t = torch.clamp(l500_1[:, 14].float(), min=500.0)
            b1h_t = torch.clamp(l500_1[:, 15].float(), min=300.0)
            fl1h_t = torch.minimum(s1h_t, b1h_t)
            dep_b_t = _l500_drop_pct_to_vol_bid(l500_1[:, 0:7], w_pct_t.unsqueeze(1), 1, 1, 1).squeeze(1)
            dep_a_t = _l500_rise_pct_to_vol_ask(l500_1[:, 7:12], w_pct_t.unsqueeze(1), 1, 1, 1).squeeze(1)
            dep_w_t = torch.clamp(torch.minimum(dep_b_t, dep_a_t), min=200.0) if has_l500_f > 0.5 else fl1h_t
            a_cap_t = torch.clamp((mid_t * torch.minimum(kap_fl_t * fl1h_t, kap_bk_t * dep_w_t)) / bud_t, 0.0, 1.0) * conf_t
            if is_l111:
                dep_4b_t = torch.clamp(l500_1[:, 5].float(), min=300.0)
                dep_3a_t = torch.clamp(l500_1[:, 10].float(), min=300.0)
                sdep_t = 0.5 * (dep_4b_t + dep_3a_t) if has_l500_f > 0.5 else fl1h_t
                kfl_111 = 0.05 + 1.45 * torch.sigmoid(kvm_vec[3:4])
                kbk_111 = 0.10 + 1.90 * torch.sigmoid(kvm_vec[4:5])
                a_cap_t = torch.clamp((mid_t * torch.minimum(kfl_111 * fl1h_t, kbk_111 * torch.maximum(sdep_t, 0.25 * fl1h_t))) / bud_t, 0.0, 1.0) * conf_t
                min_hsp_t = 1.25 * maker_fee + 0.0115 * torch.sigmoid(kvm_vec[7:8])
                dq_gain_t = 0.15 + 1.15 * torch.sigmoid(kvm_vec[6:7])
            inv_targ_t = torch.clamp(0.50 + dq_gain_t * drift_t, 0.04, 0.96) if is_l111 else torch.clamp(0.50 + dq_gain_t * drift_t, 0.10, 0.90)
            exp_bid_t = a_cap_t * torch.sigmoid(strat_raw[0:1]) * pod_cap_mult
            if is_l111:
                exp_bid_t = torch.minimum(exp_bid_t, inv_targ_t)
            exp_bid_frac = float(exp_bid_t.item())
            renorm_blend = 1.0 if is_l111 else 0.0
            ech_log_t = torch.log(self.echelon_k01 + 0.12).unsqueeze(0)
            msh_b_t = (0.12 + 0.18 * torch.sigmoid(strat_raw[44:45])).unsqueeze(0)
            msh_a_t = (0.12 + 0.18 * torch.sigmoid(strat_raw[44:45] + 0.25)).unsqueeze(0)
            pi_b_t = _fanned_slot_softmax((1.6 * torch.tanh(strat_raw[1:2])).unsqueeze(0) * ech_log_t, tau_b_t.unsqueeze(0), msh_b_t, floor=0.015).squeeze(0)
            pi_a_t = _fanned_slot_softmax((1.6 * torch.tanh(strat_raw[13:14])).unsqueeze(0) * ech_log_t, tau_a_t.unsqueeze(0), msh_a_t, floor=0.015).squeeze(0)
            q_inv_t = torch.clamp((pos_t * mid_t) / bud_t, 0.0, 1.2)
            inv_err_t = q_inv_t - inv_targ_t
            sk_sh_t = sk_gain_t * w_pct_t * inv_err_t
            fr_b_t = p_star_t * (1.0 - min_hsp_t - torch.clamp(sk_sh_t, min=0.0))
            fr_a_t = p_star_t * (1.0 + min_hsp_t + torch.clamp(-sk_sh_t, min=0.0) + 0.50 * w_pct_t * torch.clamp(drift_t, min=0.0))
            sp_b_t = w_pct_t * (1.0 + 0.50 * torch.clamp(inv_err_t, min=0.0))
            sp_a_t = w_pct_t * (1.0 + 0.50 * torch.clamp(-inv_err_t, min=0.0) + 0.50 * torch.clamp(drift_t, min=0.0))
            dr_12 = (1.0 - eff_vq_f) * (sp_b_t * curve_b) + eff_vq_f * _l500_vol_to_drop_pct_bid(l500_1[:, 0:7], (torch.clamp(dep_b_t, min=100.0) * (sp_b_t / torch.clamp(w_pct_t, min=1e-4)) * curve_b).unsqueeze(0), 1, 1, 12).squeeze(0)
            rs_12 = (1.0 - eff_vq_f) * (sp_a_t * curve_a) + eff_vq_f * _l500_vol_to_rise_pct_ask(l500_1[:, 7:12], (torch.clamp(dep_a_t, min=100.0) * (sp_a_t / torch.clamp(w_pct_t, min=1e-4)) * curve_a).unsqueeze(0), 1, 1, 12).squeeze(0)
            t_bid_px = torch.clamp(torch.round(torch.clamp(fr_b_t * (1.0 - dr_12), max=max_maker_bid) / tick_sz) * tick_sz, min=tick_sz)
            t_ask_px = torch.maximum(torch.full_like(rs_12, min_maker_ask), torch.round((fr_a_t * (1.0 + rs_12)) / tick_sz) * tick_sz)
            ask_act_t = torch.clamp(1.0 - 0.65 * torch.clamp(drift_t, min=0.0) * conf_t, 0.20, 1.0)
            ask_act_frac_f = float(ask_act_t.item())
            if is_l111:
                ech_idx_1d = torch.round(self.echelon_k01 * 11.0)
                tpool_b_t = torch.clamp(bud_t * 0.996 * exp_bid_t - pos_t * b1_t, min=0.0)
                kb_t = torch.clamp(torch.floor(tpool_b_t / 18.0), min=1.0, max=12.0)
                pib_m = torch.where(ech_idx_1d < kb_t, pi_b_t, torch.zeros_like(pi_b_t))
                pi_b_t = pib_m / torch.clamp(pib_m.sum(), min=1e-6)
                ka_t = torch.clamp(torch.floor((pos_t * ask_act_t * a1_t) / 18.0), min=1.0, max=12.0)
                pia_m = torch.where(ech_idx_1d < ka_t, pi_a_t, torch.zeros_like(pi_a_t))
                pi_a_t = pia_m / torch.clamp(pia_m.sum(), min=1e-6)

        target_bid_pool_usd = max(0.0, tot_bud_eff * 0.996 * exp_bid_frac - pos_qty * b1)
        q_target_b = (target_bid_pool_usd * pi_b_t) / (t_bid_px * (1.0 + maker_fee))
        q_target_b = torch.where((q_target_b >= 2.0) & ((q_target_b * t_bid_px) >= 12.0), torch.floor(q_target_b * 10000.0) / 10000.0, torch.zeros_like(q_target_b))
        q_target_a = torch.where(torch.full_like(pi_a_t, pos_qty >= 2.0, dtype=torch.bool), torch.floor((pos_qty * ask_act_frac_f * pi_a_t) * 10000.0) / 10000.0, torch.zeros_like(pi_a_t))
        q_target_a = torch.where(q_target_a >= 2.0, q_target_a, torch.zeros_like(q_target_a))

        # 4. Модально-контекстный Послотовый Нейро-Регулятор (26D -> 48 -> 2D)
        cur_b_px = torch.from_numpy(bid_px_12).to(device=self.device, dtype=torch.float32)
        cur_b_qty = torch.from_numpy(bid_qty_12).to(device=self.device, dtype=torch.float32)
        cur_a_px = torch.from_numpy(ask_px_12).to(device=self.device, dtype=torch.float32)
        cur_a_qty = torch.from_numpy(ask_qty_12).to(device=self.device, dtype=torch.float32)

        ctx_4d_b = torch.tanh(strat_raw[26:30])
        ctx_4d_a = torch.tanh(strat_raw[30:34])

        had_b_pre = cur_b_qty > 1e-6
        had_a_pre = cur_a_qty > 1e-6

        if bid_act_12 is not None and now_ts > 0:
            b_act_f64 = np.asarray(bid_act_12, dtype=np.float64)
            b_dt_f64 = np.where(b_act_f64 > 0.0, np.maximum(0.0, float(now_ts) - b_act_f64), 0.0)
            b_dt_t = torch.from_numpy(b_dt_f64.astype(np.float32)).to(device=self.device)
            age_b_norm = torch.where(had_b_pre, torch.log1p(b_dt_t) / 6.0, torch.zeros_like(cur_b_qty))
        else:
            b_dt_t = None
            age_b_norm = torch.zeros(12, dtype=torch.float32, device=self.device)

        if ask_act_12 is not None and now_ts > 0:
            a_act_f64 = np.asarray(ask_act_12, dtype=np.float64)
            a_dt_f64 = np.where(a_act_f64 > 0.0, np.maximum(0.0, float(now_ts) - a_act_f64), 0.0)
            a_dt_t = torch.from_numpy(a_dt_f64.astype(np.float32)).to(device=self.device)
            age_a_norm = torch.where(had_a_pre, torch.log1p(a_dt_t) / 6.0, torch.zeros_like(cur_a_qty))
        else:
            a_dt_t = None
            age_a_norm = torch.zeros(12, dtype=torch.float32, device=self.device)

        bud_1d = max(25.0, tot_bud_eff)
        pos_1d = max(2.0, pos_qty)
        cur_val_b = torch.clamp((cur_b_qty * cur_b_px) / bud_1d, 0.0, 1.5)
        targ_val_b = torch.clamp((q_target_b * t_bid_px) / bud_1d, 0.0, 1.5)
        cur_val_a = torch.clamp(cur_a_qty / pos_1d, 0.0, 1.5)
        targ_val_a = torch.clamp(q_target_a / pos_1d, 0.0, 1.5)

        rel_delta_b = torch.clamp((q_target_b - cur_b_qty) / torch.maximum(torch.maximum(cur_b_qty, q_target_b), torch.full_like(cur_b_qty, 2.0)), -2.0, 2.0)
        rel_delta_a = torch.clamp((q_target_a - cur_a_qty) / torch.maximum(torch.maximum(cur_a_qty, q_target_a), torch.full_like(cur_a_qty, 2.0)), -2.0, 2.0)

        drift_b = torch.where(had_b_pre, torch.clamp(((t_bid_px - cur_b_px) / b1) * 25.0, -2.0, 2.0), torch.zeros_like(cur_b_qty))
        drift_a = torch.where(had_a_pre, torch.clamp(((cur_a_px - t_ask_px) / a1) * 25.0, -2.0, 2.0), torch.zeros_like(cur_a_qty))

        cur_dist_b = torch.where(had_b_pre, torch.clamp(((b1 - cur_b_px) / b1) * 12.0, -0.5, 3.0), torch.zeros_like(cur_b_qty))
        cur_dist_a = torch.where(had_a_pre, torch.clamp(((cur_a_px - a1) / a1) * 12.0, -0.5, 3.0), torch.zeros_like(cur_a_qty))
        if b_dt_t is not None:
            b_age_s = torch.where(had_b_pre, torch.clamp(b_dt_t / 60.0, 0.0, 2.0), torch.zeros_like(cur_b_qty))
        else:
            b_age_s = torch.zeros(12, dtype=torch.float32, device=self.device)

        if a_dt_t is not None:
            a_age_s = torch.where(had_a_pre, torch.clamp(a_dt_t / 60.0, 0.0, 2.0), torch.zeros_like(cur_a_qty))
        else:
            a_age_s = torch.zeros(12, dtype=torch.float32, device=self.device)

        depth_b_norm = torch.clamp(((b1 - t_bid_px) / b1) * 8.0, -0.2, 2.5)
        depth_a_norm = torch.clamp(((t_ask_px - a1) / a1) * 8.0, -0.2, 2.5)
        front_b_fl = (t_bid_px >= b1 - 0.5 * tick_sz).float()
        front_a_fl = (t_ask_px <= a1 + 0.5 * tick_sz).float()
        unres_cash_1d = max(0.0, cash - float((cur_b_qty * cur_b_px * (1.0 + maker_fee)).sum().item()))
        free_b_2d = torch.full((12,), float(min(1.0, unres_cash_1d / max(25.0, budget))), device=self.device)
        free_a_2d = torch.full((12,), float(torch.clamp((pos_qty - cur_a_qty.sum()) / max(2.0, pos_qty), 0.0, 1.0).item()), device=self.device)

        tot_side_b = torch.full((12,), float(cur_val_b.sum().item()), device=self.device)
        tot_side_a = torch.full((12,), float(cur_val_a.sum().item()), device=self.device)
        eye_12 = torch.eye(12, dtype=torch.bool, device=self.device)
        near_b_m = (torch.abs(cur_b_px.unsqueeze(1) - t_bid_px.unsqueeze(0)) <= 1.1 * tick_sz) & had_b_pre.unsqueeze(0) & (~eye_12)
        near_a_m = (torch.abs(cur_a_px.unsqueeze(1) - t_ask_px.unsqueeze(0)) <= 1.1 * tick_sz) & had_a_pre.unsqueeze(0) & (~eye_12)
        neigh_val_b = torch.clamp(near_b_m.float() @ cur_val_b, 0.0, 1.5)
        neigh_val_a = torch.clamp(near_a_m.float() @ cur_val_a, 0.0, 1.5)
        had_b_cnt = had_b_pre.float().sum()
        mean_age_b = torch.full((12,), float(torch.where(had_b_cnt > 0.5, (b_age_s * had_b_pre.float()).sum() / max(1.0, float(had_b_cnt.item())), torch.tensor(0.0, device=self.device)).item()), device=self.device)
        had_a_cnt = had_a_pre.float().sum()
        mean_age_a = torch.full((12,), float(torch.where(had_a_cnt > 0.5, (a_age_s * had_a_pre.float()).sum() / max(1.0, float(had_a_cnt.item())), torch.tensor(0.0, device=self.device)).item()), device=self.device)
        api_ratio_2d = torch.full((12,), float(min(1.0, self.api_tokens / TOKEN_BUCKET_CAP_ORDER3)), device=self.device)
        ech_2d = self.echelon_k01
        spread = max(tick_sz, a1 - b1)
        sp_rel_2d = torch.full((12,), float(min(3.0, (spread / b1) * 40.0)), device=self.device)
        g_mode_12 = g_mode.expand(12, self.k_modes)
        o1_slot_imp = torch.tanh(
            0.30 * (zm[:, 34:35] + zm[:, 36:37])
            + 0.35 * (zm[:, 61:62] + zm[:, 62:63])
            + 0.25 * (zm[:, 72:73] + zm[:, 74:75])
        ).squeeze(0)
        if is_l110:
            slot_edge_b = torch.clamp((((p_star_t - t_bid_px) / torch.clamp(p_star_t, min=tick_sz)) - 2.0 * maker_fee) * 40.0, -2.0, 3.0)
        else:
            slot_edge_b = torch.clamp((((a1 - t_bid_px) / torch.clamp(t_bid_px, min=tick_sz)) - 2.0 * maker_fee) * 40.0, -2.0, 3.0)
        slot_exec_b = (0.50 * zm[:, 48:49].squeeze(0) + 0.25 * zm[:, 82:83].squeeze(0) + 0.25 * zm[:, 83:84].squeeze(0) + 0.55 * o1_slot_imp).expand(12)
        if is_l110:
            slot_edge_a = torch.clamp((((t_ask_px - p_star_t) / torch.clamp(p_star_t, min=tick_sz)) - 2.0 * maker_fee) * 40.0, -2.5, 3.0) if pos_qty >= 2.0 else torch.zeros_like(t_ask_px)
        elif pos_qty >= 2.0 and trader_entry > 1e-4:
            slot_edge_a = torch.clamp((((t_ask_px - float(trader_entry)) / max(tick_sz, float(trader_entry))) - 2.0 * maker_fee) * 40.0, -2.5, 3.0)
        else:
            slot_edge_a = torch.zeros_like(t_ask_px)
        slot_exec_a = (0.55 * zm[:, 45:46].squeeze(0) + 0.25 * zm[:, 80:81].squeeze(0) - 0.55 * o1_slot_imp).expand(12)

        # 4D датчики реальной FIFO-очереди и долгого удержания (1-в-1 с fused_order3_clean_tick.py):
        bqa_t = torch.from_numpy(bid_qa_12).to(device=self.device, dtype=torch.float32) if bid_qa_12 is not None else torch.zeros_like(cur_b_qty)
        bqa0_t = torch.from_numpy(bid_qa0_12).to(device=self.device, dtype=torch.float32) if bid_qa0_12 is not None else torch.zeros_like(cur_b_qty)
        aqa_t = torch.from_numpy(ask_qa_12).to(device=self.device, dtype=torch.float32) if ask_qa_12 is not None else torch.zeros_like(cur_a_qty)
        aqa0_t = torch.from_numpy(ask_qa0_12).to(device=self.device, dtype=torch.float32) if ask_qa0_12 is not None else torch.zeros_like(cur_a_qty)
        qprog_b = torch.where(had_b_pre, torch.clamp(1.0 - bqa_t / (bqa0_t + 10.0), 0.0, 1.0), torch.zeros_like(cur_b_qty))
        qprog_a = torch.where(had_a_pre, torch.clamp(1.0 - aqa_t / (aqa0_t + 10.0), 0.0, 1.0), torch.zeros_like(cur_a_qty))
        qa_eta_b = torch.where(had_b_pre, torch.clamp(torch.log1p(bqa_t / max(10.0, float(roll_sell_1s))) / 4.0, 0.0, 2.5), torch.zeros_like(cur_b_qty))
        qa_eta_a = torch.where(had_a_pre, torch.clamp(torch.log1p(aqa_t / max(10.0, float(roll_buy_1s))) / 4.0, 0.0, 2.5), torch.zeros_like(cur_a_qty))

        if bp_10 is not None and bq_10 is not None:
            bp10_t = torch.as_tensor(bp_10, dtype=torch.float32, device=self.device).view(10)
            bq10_t = torch.as_tensor(bq_10, dtype=torch.float32, device=self.device).view(10)
            diff_b = torch.abs(bp10_t.unsqueeze(0) - t_bid_px.unsqueeze(1)) < (0.45 * tick_sz)
            t_vis_bq = torch.where(diff_b, bq10_t.unsqueeze(0), torch.zeros_like(bq10_t.unsqueeze(0))).sum(dim=1)
            if eff_vq_f > 0.01:
                b10_fl = bp10_t[9]
                deep_m = t_bid_px < (b10_fl - 0.5 * tick_sz)
                drop_b1 = torch.clamp((b1 - t_bid_px) / max(tick_sz, float(b1)), 0.0, 0.10)
                l500_ah = 0.50 * _l500_drop_pct_to_vol_bid(l500_1[:, 0:7], drop_b1.unsqueeze(0), 1, 1, 12).squeeze(0)
                t_vis_bq = torch.where(deep_m, torch.maximum(t_vis_bq, l500_ah), t_vis_bq)
        else:
            t_vis_bq = torch.zeros_like(t_bid_px)
        if ap_10 is not None and aq_10 is not None:
            ap10_t = torch.as_tensor(ap_10, dtype=torch.float32, device=self.device).view(10)
            aq10_t = torch.as_tensor(aq_10, dtype=torch.float32, device=self.device).view(10)
            diff_a = torch.abs(ap10_t.unsqueeze(0) - t_ask_px.unsqueeze(1)) < (0.45 * tick_sz)
            t_vis_aq = torch.where(diff_a, aq10_t.unsqueeze(0), torch.zeros_like(aq10_t.unsqueeze(0))).sum(dim=1)
        else:
            t_vis_aq = torch.zeros_like(t_ask_px)

        wall_b_log = torch.clamp(torch.log1p((t_vis_bq * t_bid_px) / bud_1d) / 2.0, 0.0, 2.5)
        wall_a_log = torch.clamp(torch.log1p((t_vis_aq * t_ask_px) / bud_1d) / 2.0, 0.0, 2.5)
        hl_val = min(2.0, math.log1p(max(0.0, float(hold_sec)) / 60.0) / 4.0) if pos_qty >= 2.0 else 0.0
        hold_long_2d = torch.full((12,), hl_val, dtype=torch.float32, device=self.device)

        feat_b_36 = torch.cat(
            [
                torch.stack(
                    [
                        torch.zeros_like(cur_b_qty), had_b_pre.float(), cur_val_b, targ_val_b, rel_delta_b, drift_b,
                        cur_dist_b, b_age_s, age_b_norm, depth_b_norm, front_b_fl, free_b_2d,
                    ],
                    dim=-1,
                ),
                ctx_4d_b.unsqueeze(0).expand(12, 4),
                torch.stack([tot_side_b, neigh_val_b, mean_age_b, api_ratio_2d, ech_2d, sp_rel_2d, slot_edge_b, slot_exec_b, qprog_b, qa_eta_b, wall_b_log, hold_long_2d], dim=-1),
                g_mode_12,
            ],
            dim=-1,
        )

        feat_a_36 = torch.cat(
            [
                torch.stack(
                    [
                        torch.ones_like(cur_a_qty), had_a_pre.float(), cur_val_a, targ_val_a, rel_delta_a, drift_a,
                        cur_dist_a, a_age_s, age_a_norm, depth_a_norm, front_a_fl, free_a_2d,
                    ],
                    dim=-1,
                ),
                ctx_4d_a.unsqueeze(0).expand(12, 4),
                torch.stack([tot_side_a, neigh_val_a, mean_age_a, api_ratio_2d, ech_2d, sp_rel_2d, slot_edge_a, slot_exec_a, qprog_a, qa_eta_a, wall_a_log, hold_long_2d], dim=-1),
                g_mode_12,
            ],
            dim=-1,
        )

        rb_h0 = F.silu(feat_b_36 @ self.w_reg1 + self.b_reg1_b)
        ra_h0 = F.silu(feat_a_36 @ self.w_reg1 + self.b_reg1_a)
        rb_rp = rb_h0 @ self.w_reg_res1 + self.b_reg_res
        ra_rp = ra_h0 @ self.w_reg_res1 + self.b_reg_res
        rb_h = rb_h0 + (torch.relu(rb_rp[:, :32]) * (2.0 * torch.sigmoid(rb_rp[:, 32:64]))) @ self.w_reg_res2
        ra_h = ra_h0 + (torch.relu(ra_rp[:, :32]) * (2.0 * torch.sigmoid(ra_rp[:, 32:64]))) @ self.w_reg_res2
        rb_out = rb_h @ self.w_reg2 + self.b_reg2_b  # [12, 2]
        ra_out = ra_h @ self.w_reg2 + self.b_reg2_a
        # T0.4: Эндогенный гистерезис перестановки глубоких заявок [57] (1-в-1 с fused_order3_clean_tick.py):
        hyst_band = 0.0080 * float(torch.sigmoid(strat_raw[57]).item())
        abs_drift_b = torch.abs(t_bid_px - cur_b_px) / max(tick_sz, float(b1))
        if is_l110:
            ech_hyst_1d = 0.40 + 1.20 * self.echelon_k01
            eff_hb_1d = (0.0015 + hyst_band) * ech_hyst_1d
            hyst_damp_b = 8.0 * torch.sigmoid((eff_hb_1d - abs_drift_b) * 1200.0) * had_b_pre.float()
            abs_drift_a = torch.abs(t_ask_px - cur_a_px) / max(tick_sz, float(a1))
            hyst_damp_a = 8.0 * torch.sigmoid((eff_hb_1d - abs_drift_a) * 1200.0) * had_a_pre.float()
        else:
            deep_rest_b = (had_b_pre & (cur_b_px < float(b1) * 0.992) & (hyst_band > 2e-5)).float()
            hyst_damp_b = 8.0 * torch.sigmoid((hyst_band - abs_drift_b) * 1200.0) * deep_rest_b
            hyst_damp_a = torch.zeros_like(cur_a_qty)
        rb_cnl_adj = rb_out[:, 1] - hyst_damp_b
        ra_cnl_adj = ra_out[:, 1] - hyst_damp_a
        if is_l111:
            hb111_b = 0.0020 + 0.0220 * float(torch.sigmoid(strat_raw[57]).item())
            hb111_1d = hb111_b * (0.45 + 1.35 * self.echelon_k01)
            cur_b_usd_1d = float((cur_b_qty * cur_b_px).sum().item())
            veto_evac_1d = (cur_b_usd_1d > (target_bid_pool_usd * 1.30 + 24.0)) | (q_target_b < 0.5)
            rb_cnl_adj = torch.where(
                had_b_pre,
                torch.maximum((abs_drift_b - hb111_1d) * 100.0, torch.where(veto_evac_1d, 6.0 * (0.20 + self.echelon_k01), torch.full_like(cur_b_qty, -5.0))),
                torch.full_like(cur_b_qty, -5.0),
            )
            deact_a_1d = (q_target_a < 0.5) | ((cur_a_qty < 0.42 * q_target_a) & (a_age_s > 0.35))
            ra_cnl_adj = torch.where(
                had_a_pre,
                torch.maximum((abs_drift_a - hb111_1d) * 100.0, torch.where(deact_a_1d, torch.full_like(cur_a_qty, 4.0), torch.full_like(cur_a_qty, -5.0))),
                torch.full_like(cur_a_qty, -5.0),
            )
            g_plc_b = (q_target_b >= 2.0).cpu().numpy()
            g_plc_a = (q_target_a >= 2.0).cpu().numpy()
        else:
            g_plc_b = (rb_out[:, 0] > 0.0).cpu().numpy()
            g_plc_a = (ra_out[:, 0] > 0.0).cpu().numpy()
        g_cnl_b = (rb_cnl_adj > 0.0).cpu().numpy()
        g_cnl_a = (ra_cnl_adj > 0.0).cpu().numpy()

        return {
            "exp_bid_frac": exp_bid_frac,
            "ask_act_frac": ask_act_frac_f,
            "p_star": p_star_f,
            "is_l111": is_l111,
            "renorm_blend": renorm_blend,
            "u_taker": u_taker,
            "u_taker_buy": u_taker_buy,
            "wave_hold_pct": wave_hold_pct,
            "max_slip_pct": max_slip_pct,
            "pi_bid": pi_b_t.cpu().numpy(),
            "pi_ask": pi_a_t.cpu().numpy(),
            "t_bid_px": t_bid_px.cpu().numpy(),
            "t_ask_px": t_ask_px.cpu().numpy(),
            "q_target_b": q_target_b.cpu().numpy(),
            "q_target_a": q_target_a.cpu().numpy(),
            "g_plc_b": g_plc_b,
            "g_cnl_b": g_cnl_b,
            "g_plc_a": g_plc_a,
            "g_cnl_a": g_cnl_a,
            "cnl_logit_b": rb_cnl_adj.cpu().numpy(),
            "cnl_logit_a": ra_cnl_adj.cpu().numpy(),
            "t_vis_bq": t_vis_bq.cpu().numpy(),
            "t_vis_aq": t_vis_aq.cpu().numpy(),
            "g_mode": g_mode.squeeze(0).cpu().numpy(),
            "kern_top_tag": kern_top_tag,
            "api_tokens": self.api_tokens,
        }


_LIVE_WF_CACHE: Dict[str, Any] = {"ready": False}


def _eval_latest_wf_ubj_live(trader, b1: float, a1: float) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Прямой субмиллисекундный инференс свежайшего окна win_XX (.ubj) для 100% паритета каналов 29..39 на VPS."""
    raw_feats = getattr(trader, "last_features", None)
    if not raw_feats or not isinstance(raw_feats, dict):
        return None, None
    try:
        if not _LIVE_WF_CACHE.get("ready"):
            import json
            import xgboost as xgb

            feats_p = BASE_DIR / "data/features/selected_features.json"
            o1_dir = BASE_DIR / "models/prl/variant_a_order1"
            o2_dir = BASE_DIR / "models/prl/order2_wf"
            if not feats_p.exists() or not o1_dir.exists() or not o2_dir.exists():
                _LIVE_WF_CACHE["ready"] = "unavailable"
                return None, None
            num_cols = json.loads(feats_p.read_text())["feature_order"]
            o1_wins = sorted([d for d in o1_dir.glob("win_*") if d.is_dir()], key=lambda p: int(p.name.split("_")[1]))
            o2_wins = sorted([d for d in o2_dir.glob("win_*") if d.is_dir()], key=lambda p: int(p.name.split("_")[1]))
            if not o1_wins or not o2_wins:
                _LIVE_WF_CACHE["ready"] = "unavailable"
                return None, None
            w1_latest, w2_latest = o1_wins[-1], o2_wins[-1]
            o1_models = []
            for h in (1, 2, 5, 10, 20, 40, 80, 160):
                mf = w1_latest / f"xgb_h{h}s.ubj"
                bst = xgb.Booster()
                bst.load_model(str(mf))
                bst.feature_names = None
                bst.set_param({"nthread": 1})
                o1_models.append(bst)
            o1_ext_models = []
            for h_ext in (320, 600, 900, 1800):
                mfe = w1_latest / f"xgb_h{h_ext}s.ubj"
                if mfe.exists():
                    bste = xgb.Booster()
                    bste.load_model(str(mfe))
                    bste.feature_names = None
                    bste.set_param({"nthread": 1})
                    o1_ext_models.append(bste)
            o2_names = [
                "adverse_selection_5s", "wave_exhaustion_10s", "ask_sweep_5s",
                "guard_sweep_12s", "guard_bleed_60s", "guard_crash_300s",
                "guard_exit_30s", "exec_fill_30s", "exec_frontrun_30s",
                "carousel_success", "carousel_capacity",
            ]
            o2_ext_names = [
                "guard_bleed_180s", "guard_crash_600s", "guard_crash_900s",
                "exec_fill_120s", "carousel_success_240s",
            ]
            o2_models = []
            for nm in o2_names:
                mf2 = w2_latest / f"{nm}.ubj"
                bst2 = xgb.Booster()
                bst2.load_model(str(mf2))
                bst2.feature_names = None
                bst2.set_param({"nthread": 1})
                o2_models.append(bst2)
            o2_ext_models = []
            for nme in o2_ext_names:
                mf2e = w2_latest / f"{nme}.ubj"
                if mf2e.exists():
                    bst2e = xgb.Booster()
                    bst2e.load_model(str(mf2e))
                    bst2e.feature_names = None
                    bst2e.set_param({"nthread": 1})
                    o2_ext_models.append(bst2e)
            ow_dir = BASE_DIR / "models/prl/order1_wave_wf"
            ow_models = []
            if ow_dir.exists():
                ow_wins = sorted([d for d in ow_dir.glob("win_*") if d.is_dir()], key=lambda p: int(p.name.split("_")[1]))
                if ow_wins:
                    ww_latest = ow_wins[-1]
                    for wnm in ("wave_ret_h300s", "wave_ret_h900s", "wave_ret_h1800s", "wave_ret_h3600s", "wave_launch_30m", "wave_top_15m"):
                        mfw = ww_latest / f"{wnm}.ubj"
                        if mfw.exists():
                            bstw = xgb.Booster()
                            bstw.load_model(str(mfw))
                            bstw.feature_names = None
                            bstw.set_param({"nthread": 1})
                            ow_models.append(bstw)
            o25_dir = BASE_DIR / "models/prl/order25_live"
            o25_models = {}
            if o25_dir.exists():
                for o25_nm in ("order25_bot_impact", "order25_buy_trap_3m", "order25_sell_regret_3m"):
                    mf25 = o25_dir / f"{o25_nm}.ubj"
                    if mf25.exists():
                        bst25 = xgb.Booster()
                        bst25.load_model(str(mf25))
                        bst25.feature_names = None
                        bst25.set_param({"nthread": 1})
                        o25_models[o25_nm] = bst25
            from _tools.fast_numba_streamer import compile_xgb_flat_forest
            ff_x = compile_xgb_flat_forest(o1_models + o1_ext_models + ow_models)
            ff_x66 = compile_xgb_flat_forest(o2_models + o2_ext_models)
            _LIVE_WF_CACHE.update({
                "ready": "ok",
                "xgb": xgb,
                "num_cols": num_cols,
                "x_buf": np.zeros((1, len(num_cols)), dtype=np.float32),
                "o1_models": o1_models,
                "o1_ext_models": o1_ext_models,
                "o2_models": o2_models,
                "o2_ext_models": o2_ext_models,
                "ow_models": ow_models,
                "o25_models": o25_models,
                "ff_x": ff_x,
                "ff_x_out": np.zeros(len(ff_x[-1]), dtype=np.float32),
                "ff_x66": ff_x66,
                "ff_x66_out": np.zeros(len(ff_x66[-1]), dtype=np.float32),
                "c_vals": np.array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0], dtype=np.float32),
            })
        if _LIVE_WF_CACHE.get("ready") != "ok":
            return None, None

        x_row = _LIVE_WF_CACHE["x_buf"]
        for ci, c in enumerate(_LIVE_WF_CACHE["num_cols"]):
            v_c = float(raw_feats.get(c, 0.0) or 0.0)
            x_row[0, ci] = v_c if math.isfinite(v_c) else 0.0
        c_vals = _LIVE_WF_CACHE["c_vals"]
        ez8 = np.zeros(8, dtype=np.float32)
        conf8 = np.zeros(8, dtype=np.float32)
        tail_skew_20s = 0.0
        alpha_48 = []
        from _tools.fast_numba_streamer import eval_xgb_flat_forest_f32
        ff_x, fx_out = _LIVE_WF_CACHE["ff_x"], _LIVE_WF_CACHE["ff_x_out"]
        eval_xgb_flat_forest_f32(x_row[0], *ff_x, fx_out)
        xo0, xno = ff_x[7], ff_x[8]
        n_o1 = len(_LIVE_WF_CACHE["o1_models"])
        for hi in range(n_o1):
            p_c = fx_out[int(xo0[hi]) : int(xo0[hi]) + int(xno[hi])]
            ez_h = float(np.dot(p_c, c_vals))
            conf_h = float(1.0 - p_c[3])
            bias_h = float(np.sum(p_c[4:]) - np.sum(p_c[:3]))
            ent_h = float(-np.sum(p_c * np.log(np.maximum(p_c, 1e-6))))
            ez8[hi] = ez_h
            conf8[hi] = conf_h
            if hi == 4:
                tail_skew_20s = float(np.clip(((p_c[5] + p_c[6]) - (p_c[0] + p_c[1])) * 3.0, -2.0, 2.0))
            alpha_48.extend([ez_h, conf_h, bias_h, float(p_c[0]), float(p_c[6]), ent_h])

        bq10 = getattr(trader, "last_clean_bq_10", np.full(10, 10.0, dtype=np.float32))
        aq10 = getattr(trader, "last_clean_aq_10", np.full(10, 10.0, dtype=np.float32))
        bq1, aq1 = max(0.0, float(bq10[0])), max(0.0, float(aq10[0]))
        bq5, aq5 = max(0.0, float(np.sum(bq10[:5]))), max(0.0, float(np.sum(aq10[:5])))
        now_wf = time.time()
        fh = list(getattr(trader, "flow_hist_10s", []))
        fh_ts = list(getattr(trader, "flow_ts_hist_30s", []))
        buy10 = max(0.0, float(getattr(trader, "last_buy_vol_10s", 0.0)))
        sell10 = max(0.0, float(sum(x[3] for x in fh[-10:]))) if fh else 0.0

        # Точный 30-секундный буфер потока и 15-секундный сдвиг спреда (1-в-1 с walkforward_order2_trainer.py!):
        fh30 = _LIVE_WF_CACHE.setdefault("flow_hist_30s", [])
        last_fh_ts = float(_LIVE_WF_CACHE.get("last_fh_ts", 0.0))
        if fh_ts:
            for item_t in fh_ts:
                ts_f = float(item_t[0])
                if ts_f > last_fh_ts + 1e-6:
                    fh30.append((ts_f, max(0.0, float(item_t[1])), max(0.0, float(item_t[2]))))
                    last_fh_ts = ts_f
            _LIVE_WF_CACHE["last_fh_ts"] = last_fh_ts
        elif fh:
            for item_f in fh:
                ts_f = float(item_f[0])
                if ts_f > 1e9 and ts_f > last_fh_ts + 1e-6:
                    fh30.append((ts_f, max(0.0, float(item_f[2])), max(0.0, float(item_f[3]))))
                    last_fh_ts = ts_f
            _LIVE_WF_CACHE["last_fh_ts"] = last_fh_ts
        fh30[:] = [x for x in fh30 if (now_wf - x[0]) <= 30.5]
        if len(fh30) >= 3:
            buy30 = max(buy10, float(sum(x[1] for x in fh30)))
            sell30 = max(sell10, float(sum(x[2] for x in fh30)))
        else:
            buy30, sell30 = buy10 * 3.0, sell10 * 3.0

        st_mid = max(1e-4, 0.5 * (b1 + a1))
        bo_b1 = float(getattr(trader, "last_bo_b1", 0.0))
        bo_a1 = float(getattr(trader, "last_bo_a1", 0.0))
        bo_mid = 0.5 * (bo_b1 + bo_a1) if (bo_b1 > 1e-4 and bo_a1 > 1e-4) else st_mid
        arb_bps = float(np.clip((bo_mid - st_mid) / st_mid * 1e4, -100.0, 100.0))
        sp_bps = float(np.clip((a1 - b1) / st_mid * 1e4, 1.0, 150.0))
        sp_hist = _LIVE_WF_CACHE.setdefault("sp_hist_15s", [])
        sp_hist.append((now_wf, sp_bps))
        sp_hist[:] = [x for x in sp_hist if (now_wf - x[0]) <= 20.0]
        past_sp = next((x[1] for x in sp_hist if (now_wf - x[0]) >= 14.0), sp_hist[0][1])
        lob_18 = [
            math.log1p(bq1), math.log1p(aq1), math.log1p(bq5), math.log1p(aq5),
            bq1 / (bq5 + 1e-4), aq1 / (aq5 + 1e-4), sp_bps, sp_bps - past_sp,
            math.log1p(buy10), math.log1p(sell10), math.log1p(buy30), math.log1p(sell30),
            (bq1 - aq1) / (bq1 + aq1 + 1e-4), (bq5 - aq5) / (bq5 + aq5 + 1e-4),
            min(10.0, min(buy30, sell30) / (max(bq1, aq1) + 50.0)),
            min(10.0, sell30 / (bq1 + 50.0)), min(10.0, buy30 / (aq1 + 50.0)), arb_bps,
        ]
        x66 = np.array([lob_18 + alpha_48], dtype=np.float32)
        ff_x66, fx66_out = _LIVE_WF_CACHE["ff_x66"], _LIVE_WF_CACHE["ff_x66_out"]
        eval_xgb_flat_forest_f32(x66[0], *ff_x66, fx66_out)
        n_o2 = len(_LIVE_WF_CACHE["o2_models"])
        r11 = fx66_out[:n_o2].copy()
        _LIVE_WF_CACHE["last_conf8"] = conf8
        _LIVE_WF_CACHE["last_tail_skew_20s"] = tail_skew_20s
        o1_ext_m = _LIVE_WF_CACHE.get("o1_ext_models") or []
        if len(o1_ext_m) == 4:
            ez_e, cf_e, bi_e = [], [], []
            for j_e in range(4):
                mi_e = n_o1 + j_e
                pe = fx_out[int(xo0[mi_e]) : int(xo0[mi_e]) + int(xno[mi_e])]
                ez_e.append(float(np.dot(pe, c_vals)))
                cf_e.append(float(1.0 - pe[3]))
                bi_e.append(float(np.sum(pe[4:]) - np.sum(pe[:3])))
            _LIVE_WF_CACHE["last_o1_ext7"] = np.array([ez_e[0], ez_e[1], ez_e[2], ez_e[3], cf_e[1], cf_e[3], bi_e[2]], dtype=np.float32)
        o2_ext_m = _LIVE_WF_CACHE.get("o2_ext_models") or []
        if len(o2_ext_m) == 5:
            _LIVE_WF_CACHE["last_o2_ext5"] = fx66_out[n_o2 : n_o2 + 5].copy()
        ow_mods = _LIVE_WF_CACHE.get("ow_models") or []
        if len(ow_mods) == 6:
            w_off = n_o1 + len(o1_ext_m)
            _LIVE_WF_CACHE["last_wave6"] = np.array([float(fx_out[int(xo0[w_off + j_w])]) for j_w in range(6)], dtype=np.float32)
        trader.last_p_adverse = float(np.clip(r11[0], 0.0, 1.0))
        trader.last_p_exhaust = float(np.clip(r11[1], 0.0, 1.0))
        trader.last_p_ask_sweep = float(np.clip(r11[2], 0.0, 1.0))
        trader.last_guard_probs = np.clip(r11[3:7], 0.0, 1.0)
        trader.last_ps, trader.last_pb, trader.last_pc, trader.last_pe = [float(v) for v in trader.last_guard_probs]
        trader.last_p_fill_real = float(np.clip(r11[7], 0.0, 1.0))
        trader.last_p_frontrun = float(np.clip(r11[8], 0.0, 1.0))
        car_p = float(np.clip(r11[9], 0.0, 1.0))
        trader.last_car_probs = [car_p, car_p]
        trader.last_car_cap_prl = max(0.0, float(r11[10]))
        return ez8, r11
    except Exception:
        return None, None


def build_live_hybrid_market_obs_40d(trader, b1: float, a1: float, skip_fk96: bool = False) -> np.ndarray:
    """
    100% побитовый расчет 44D гибридного вектора рынка (Lesson 35):
    12D SafeTrade LOB/Tape + 10D BigONE LOB/Basis + 12D Risks + 6D O1 Alpha + 4D Anti-FOMO Macro
    """
    z = np.zeros(MKT_DIM_ORDER3, dtype=np.float32)
    st_mid = max(1e-4, 0.5 * (a1 + b1))

    # 1. SafeTrade Raw LOB & Tape (12D)
    b1_q = float(getattr(trader, "last_b1_q", 10.0))
    a1_q = float(getattr(trader, "last_a1_q", 10.0))
    bids_top = float(getattr(trader, "last_bids_top3_q", b1_q))
    asks_top = float(getattr(trader, "last_asks_top3_q", a1_q))

    z[0] = min(0.05, max(0.0, (a1 - b1) / st_mid))
    z[1] = np.clip((b1_q - a1_q) / (b1_q + a1_q + 1e-5), -1.0, 1.0)
    z[2] = np.clip(float(getattr(trader, "last_imb3", (bids_top - asks_top) / (bids_top + asks_top + 1e-5))), -1.0, 1.0)
    z[3] = np.clip(float(getattr(trader, "last_imb5_exec", getattr(trader, "last_imb5", 0.0))), -1.0, 1.0)
    z[4] = np.clip(float(getattr(trader, "last_imb10", z[3])), -1.0, 1.0)
    z[5] = math.log1p(max(0.0, b1_q)) / 10.0
    z[6] = math.log1p(max(0.0, a1_q)) / 10.0
    z[7] = math.log1p(max(0.0, bids_top)) / 10.0
    z[8] = math.log1p(max(0.0, asks_top)) / 10.0

    fl30 = float(getattr(trader, "last_flow_30s", getattr(trader, "roll_flow_30", 0.0)))
    z[9] = float(getattr(trader, "last_flow_15s", fl30))
    z[10] = fl30
    z[11] = float(getattr(trader, "last_flow_60s", fl30))

    # 2. BigONE Raw LOB & Cross-Venue Basis (10D)
    bo_b1 = float(getattr(trader, "last_bo_b1", 0.0))
    bo_a1 = float(getattr(trader, "last_bo_a1", 0.0))
    bo_sec_age = float(getattr(trader, "last_bo_age_sec", getattr(trader, "bo_sec_age", 99.0)))
    if bo_b1 > 1e-4 and bo_a1 > 1e-4:
        bo_mid = 0.5 * (bo_b1 + bo_a1)
        bo_basis = np.clip(((bo_mid - st_mid) / st_mid) * 10.0, -2.0, 2.0)
        z[12] = bo_basis
        z[13] = min(0.05, max(0.0, (bo_a1 - bo_b1) / bo_mid))
        z[14] = np.clip(float(getattr(trader, "last_bo_imb1", 0.0)), -1.0, 1.0)
        z[15] = np.clip(float(getattr(trader, "last_bo_imb3", z[14])), -1.0, 1.0)
        z[16] = math.log1p(float(getattr(trader, "last_bo_b1_q", 10.0))) / 10.0
        z[17] = math.log1p(float(getattr(trader, "last_bo_a1_q", 10.0))) / 10.0
        z[18] = float(getattr(trader, "last_bo_flow_30s", 0.0))
        z[19] = min(1.0, max(0.0, bo_sec_age / 60.0))
        z[20] = np.sign(bo_basis) * np.sqrt(np.abs(bo_basis))
        z[21] = float(getattr(trader, "last_bo_ret_30s", 0.0))

    # 3. Strategic Multi-Horizon Signals (12D — 100% формульный паритет с build_l100_market_obs_128d.py)
    z[22] = float(getattr(trader, "last_ret_5s", 0.0))
    z[23] = float(getattr(trader, "last_ret_15s", 0.0))
    z[24] = float(getattr(trader, "last_ret_30s", 0.0))
    z[25] = float(getattr(trader, "last_ret_60s", 0.0))
    z[26] = float(getattr(trader, "last_ret_120s", 0.0))
    z[27] = float(getattr(trader, "last_vol_10s", 0.0))
    z[28] = float(np.clip(z[24] - z[26], -2.0, 2.0))

    p_sw = float(getattr(trader, "last_ps", 0.0))
    p_bl = float(getattr(trader, "last_pb", 0.0))
    p_cr = float(getattr(trader, "last_pc", 0.0))
    p_ex = float(getattr(trader, "last_pe", 0.0))
    z[29] = p_sw
    z[30] = p_bl
    z[31] = p_cr
    z[32] = p_ex
    z[33] = float(getattr(trader, "last_p_adverse", np.clip(0.4 * p_sw + 0.3 * p_bl + 0.3 * p_cr, 0.0, 1.0)))

    # 4. Multi-Horizon Causal Alpha Summary (6D) — прямой инференс последнего окна variant_a_order1 / order2_wf (.ubj) при наличии фич!
    wf_o1_ez, wf_o2_r = _eval_latest_wf_ubj_live(trader, b1, a1)
    if wf_o2_r is not None:
        z[29] = float(np.clip(wf_o2_r[3], 0.0, 1.0))  # guard_sweep_12s
        z[30] = float(np.clip(wf_o2_r[4], 0.0, 1.0))  # guard_bleed_60s
        z[31] = float(np.clip(wf_o2_r[5], 0.0, 1.0))  # guard_crash_300s
        z[32] = float(np.clip(wf_o2_r[6], 0.0, 1.0))  # guard_exit_30s
        z[33] = float(np.clip(wf_o2_r[0], 0.0, 1.0))  # adverse_selection_5s

    if wf_o1_ez is not None:
        z[34:40] = np.clip(wf_o1_ez[2:8], -3.0, 3.0)
    else:
        ez_5 = float(getattr(trader, "last_ez5", 0.0))
        ez_12 = float(getattr(trader, "last_ez12", 0.0))
        ez_25 = float(getattr(trader, "last_ez25", 0.0))
        ez_60 = float(getattr(trader, "last_ez60", ez_25))
        ez_90 = float(getattr(trader, "last_ez90", ez_60))
        ez_120 = float(getattr(trader, "last_ez120", ez_90))
        z[34] = float(np.clip(ez_5, -3.0, 3.0))
        z[35] = float(np.clip(ez_12, -3.0, 3.0))
        z[36] = float(np.clip(ez_25, -3.0, 3.0))
        z[37] = float(np.clip(ez_60, -3.0, 3.0))
        z[38] = float(np.clip(ez_90, -3.0, 3.0))
        z[39] = float(np.clip(ez_120, -3.0, 3.0))

    # 5. Anti-FOMO Macro Regime Channels (4D: ret_15m, ret_1h, range_pos_4h [-1..+1], range_amp_4h [0..2.5])
    if MKT_DIM_ORDER3 >= 44:
        z[40] = float(np.clip(getattr(trader, "last_ret_15m", z[26]), -2.5, 2.5))
        z[41] = float(np.clip(getattr(trader, "last_ret_1h", z[40]), -2.5, 2.5))
        pos_4h = float(getattr(trader, "last_pos14400", 0.5))
        z[42] = float(np.clip(getattr(trader, "last_range_pos_4h", 2.0 * pos_4h - 1.0), -1.0, 1.0))
        z[43] = float(np.clip(getattr(trader, "last_range_amp_4h", 0.05), 0.0, 2.5))

    # 6. Signal Stack v2 (Lesson 41: [44..49] 6D Order-2 Exec/Carousel + [50..55] 6D Order-1 Dist + [56..59] 4D Micro/Cross)
    if MKT_DIM_ORDER3 >= 60:
        if wf_o2_r is not None:
            z[44] = float(np.clip(wf_o2_r[1], 0.0, 1.0))  # wave_exhaustion_10s
            z[45] = float(np.clip(wf_o2_r[2], 0.0, 1.0))  # ask_sweep_5s
            z[46] = float(np.clip(wf_o2_r[7], 0.0, 1.0))  # exec_fill_30s
            z[47] = float(np.clip(wf_o2_r[8], 0.0, 1.0))  # exec_frontrun_30s
            z[48] = float(np.clip(wf_o2_r[9], 0.0, 1.0))  # carousel_success
            z[49] = float(np.clip(math.log1p(max(0.0, float(wf_o2_r[10]))) / 3.0, 0.0, 2.5))
        else:
            z[44] = float(np.clip(getattr(trader, "last_p_exhaust", 0.08), 0.0, 1.0))
            z[45] = float(np.clip(getattr(trader, "last_p_ask_sweep", 0.12), 0.0, 1.0))
            z[46] = float(np.clip(getattr(trader, "last_p_fill_real", 0.50), 0.0, 1.0))
            z[47] = float(np.clip(getattr(trader, "last_p_frontrun", 0.08), 0.0, 1.0))
            car_p = getattr(trader, "last_car_probs", [0.47])
            z[48] = float(np.clip(car_p[0] if len(car_p) > 0 else 0.47, 0.0, 1.0))
            z[49] = float(np.clip(math.log1p(max(0.0, float(getattr(trader, "last_car_cap_prl", 2.0)))) / 3.0, 0.0, 2.5))

        conf8_l = _LIVE_WF_CACHE.get("last_conf8")
        if wf_o1_ez is not None and conf8_l is not None:
            z[50] = float(np.clip(wf_o1_ez[0], -3.0, 3.0))
            z[51] = float(np.clip(wf_o1_ez[1], -3.0, 3.0))
            z[52] = float(np.clip(conf8_l[3], 0.0, 1.0))
            z[53] = float(np.clip(conf8_l[5], 0.0, 1.0))
            z[54] = float(np.clip(conf8_l[7], 0.0, 1.0))
            z[55] = float(_LIVE_WF_CACHE.get("last_tail_skew_20s", 0.0))
        else:
            z[50] = float(np.clip(z[34] * 0.5, -3.0, 3.0))
            z[51] = float(np.clip(z[34] * 0.75, -3.0, 3.0))
            z[52] = 0.45
            z[53] = 0.69
            z[54] = 0.80
            z[55] = 0.0

        rf = getattr(trader, "last_features", None) or {}
        ofi_r = float(rf.get("ST_ofi_norm_5s", 0.0) or 0.0)
        slp_r = float(rf.get("ST_log_slope_ratio", 0.0) or 0.0)
        gt_m = float(rf.get("GATE_mid_price", 0.0) or 0.0)
        gt_s = float(rf.get("GATE_sec_since_tick", 999.0) or 999.0)
        ou_m = float(rf.get("OUR_mid_price", 0.0) or 0.0)
        ou_s = float(rf.get("OUR_sec_since_tick", 999.0) or 999.0)
        z[56] = float(math.tanh(ofi_r * 8.0))
        z[57] = float(math.tanh(slp_r * 0.40))
        z[58] = float(math.tanh(((gt_m - st_mid) / st_mid) * 50.0)) if (gt_m > 1e-4 and gt_s <= 30.0) else 0.0
        z[59] = float(math.tanh(((ou_m - st_mid) / st_mid) * 50.0)) if (ou_m > 1e-4 and ou_s <= 30.0) else 0.0

    if MKT_DIM_ORDER3 >= 72:
        w6_live = _LIVE_WF_CACHE.get("last_wave6")
        if w6_live is not None and len(w6_live) == 6:
            z[60] = float(math.tanh(float(w6_live[0]) * 1.5))
            z[61] = float(math.tanh(float(w6_live[1]) * 0.85))
            z[62] = float(math.tanh(float(w6_live[2]) * 0.50))
            z[63] = float(math.tanh(float(w6_live[3]) * 0.30))
            z[64] = float(np.clip(w6_live[4], 0.0, 1.0))
            z[65] = float(np.clip(w6_live[5], 0.0, 1.0))
        else:
            z[64] = 0.25
            z[65] = 0.25
        now_m = time.time()
        mh = _LIVE_WF_CACHE.get("mid_hist_3600s")
        if mh is None or not isinstance(mh, deque):
            mh = deque(mh or ())
            _LIVE_WF_CACHE["mid_hist_3600s"] = mh
        if not mh:
            bh_warm = list(getattr(trader, "bid_hist_1h", []))[-3600:]
            if len(bh_warm) >= 10:
                sp_half = max(0.0, 0.5 * (a1 - b1))
                n_bh = len(bh_warm)
                mh.extend((now_m - float(n_bh - i), float(v) + sp_half) for i, v in enumerate(bh_warm))
        mh.append((now_m, st_mid))
        while len(mh) > 8000 or (mh and (now_m - mh[0][0]) > 7205.0):
            mh.popleft()
        m_5m = mh[0][1]
        m_15m = mh[0][1]
        m_60m = mh[0][1]
        got_5 = got_15 = got_60 = False
        mn_1800 = mx_1800 = st_mid
        mn_3600 = mx_3600 = st_mid
        for t_x, m_x in reversed(mh):
            age_x = now_m - t_x
            if not got_5 and age_x >= 299.5:
                m_5m = m_x; got_5 = True
            if not got_15 and age_x >= 899.5:
                m_15m = m_x; got_15 = True
            if not got_60 and age_x >= 3599.5:
                m_60m = m_x; got_60 = True
                break
            if age_x <= 1799.5:
                if m_x < mn_1800: mn_1800 = m_x
                if m_x > mx_1800: mx_1800 = m_x
            if age_x <= 3599.5:
                if m_x < mn_3600: mn_3600 = m_x
                if m_x > mx_3600: mx_3600 = m_x
        rng_1h = max(mx_3600 - mn_3600, st_mid * 0.005)
        z[66] = float(math.tanh((st_mid / max(m_5m, 1e-4) - 1.0) * 25.0))
        z[67] = float(math.tanh((st_mid / max(m_15m, 1e-4) - 1.0) * 16.0))
        z[68] = float(math.tanh((st_mid / max(m_60m, 1e-4) - 1.0) * 10.0))
        z[69] = float(np.clip(((st_mid - mn_3600) / rng_1h) * 2.0 - 1.0, -1.0, 1.0))
        z[70] = float(math.tanh(((st_mid - mn_1800) / st_mid) * 25.0))
        z[71] = float(math.tanh(((mx_1800 - st_mid) / st_mid) * 25.0))

    if MKT_DIM_ORDER3 >= 84:
        o1_e7 = _LIVE_WF_CACHE.get("last_o1_ext7")
        if o1_e7 is not None and len(o1_e7) == 7:
            z[72:76] = np.clip(o1_e7[0:4], -3.0, 3.0)
            z[76] = float(np.clip(o1_e7[4], 0.0, 1.0))
            z[77] = float(np.clip(o1_e7[5], 0.0, 1.0))
            z[78] = float(np.clip(o1_e7[6], -1.0, 1.0))
        else:
            z[76:78] = 0.95
        o2_e5 = _LIVE_WF_CACHE.get("last_o2_ext5")
        if o2_e5 is not None and len(o2_e5) == 5:
            z[79:84] = np.clip(o2_e5, 0.0, 1.0)
        else:
            z[79:84] = 0.40

    if MKT_DIM_ORDER3 >= 88:
        o25_m = _LIVE_WF_CACHE.get("o25_models") or {}
        xgb_mod = _LIVE_WF_CACHE.get("xgb")
        if xgb_mod is not None and len(o25_m) == 3:
            try:
                bp10_l = np.asarray(getattr(trader, "last_clean_bp_10", [b1] * 10), dtype=np.float32)[:5]
                bq10_l = np.asarray(getattr(trader, "last_clean_bq_10", np.zeros(10, dtype=np.float32)), dtype=np.float32)[:5]
                b1_c = max(0.0001, float(b1))
                a1_c = max(b1_c + 0.0001, float(a1))
                l1_u = max(20.0, float(bq10_l[0]) * b1_c if len(bq10_l) > 0 else 20.0)
                t5_u = max(50.0, float(np.sum(bq10_l * bp10_l)) if len(bq10_l) == len(bp10_l) else l1_u)
                sp_s = float(np.clip(((a1_c - b1_c) / b1_c * 10000.0) / 30.0, 0.0, 4.0))
                q_2row = _LIVE_WF_CACHE.get("_o25_q2_buf")
                if q_2row is None:
                    q_2row = np.zeros((2, 90), dtype=np.float32)
                    _LIVE_WF_CACHE["_o25_q2_buf"] = q_2row
                else:
                    q_2row.fill(0.0)
                q_2row[0, :84] = z[:84]
                q_2row[0, 86] = math.log1p(40.0) / 6.0
                q_2row[0, 87] = min(10.0, 40.0 / l1_u) / 3.0
                q_2row[0, 88] = min(5.0, 40.0 / t5_u)
                q_2row[0, 89] = sp_s
                q_2row[1, :84] = z[:84]
                q_2row[1, 86] = math.log1p(250.0) / 6.0
                q_2row[1, 87] = min(10.0, 250.0 / l1_u) / 3.0
                q_2row[1, 88] = min(5.0, 250.0 / t5_u)
                q_2row[1, 89] = sp_s
                z84_row = q_2row[0, :84]
                from _tools.fast_numba_streamer import compile_xgb_flat_forest, eval_xgb_flat_forest_f32
                ff_imp = _LIVE_WF_CACHE.get("_ff_o25_imp")
                if ff_imp is None:
                    ff_imp = compile_xgb_flat_forest([o25_m["order25_bot_impact"]])
                    ff_tr = compile_xgb_flat_forest([o25_m["order25_buy_trap_3m"], o25_m["order25_sell_regret_3m"]])
                    _LIVE_WF_CACHE["_ff_o25_imp"] = ff_imp
                    _LIVE_WF_CACHE["_ff_o25_tr"] = ff_tr
                    _LIVE_WF_CACHE["_ff_o25_o1"] = np.zeros(len(ff_imp[-1]), dtype=np.float32)
                    _LIVE_WF_CACHE["_ff_o25_o2"] = np.zeros(len(ff_tr[-1]), dtype=np.float32)
                ff_tr = _LIVE_WF_CACHE["_ff_o25_tr"]
                o1, o2 = _LIVE_WF_CACHE["_ff_o25_o1"], _LIVE_WF_CACHE["_ff_o25_o2"]
                eval_xgb_flat_forest_f32(q_2row[0], *ff_imp, o1)
                z[84] = float(np.clip(o1[0], 0.0, 1.0))
                eval_xgb_flat_forest_f32(q_2row[1], *ff_imp, o1)
                z[85] = float(np.clip(o1[0], 0.0, 1.0))
                eval_xgb_flat_forest_f32(z84_row, *ff_tr, o2)
                z[86] = float(np.clip(o2[0], 0.0, 1.0))
                z[87] = float(np.clip(o2[1], 0.0, 1.0))
            except Exception:
                z[84], z[85], z[86], z[87] = 0.35, 0.36, 0.15, 0.33
        else:
            z[84], z[85], z[86], z[87] = 0.35, 0.36, 0.15, 0.33

    if MKT_DIM_ORDER3 >= 94:
        now_m94 = time.time()
        mh94 = _LIVE_WF_CACHE.get("mid_hist_3600s")
        if not mh94:
            mh94 = deque([(now_m94, st_mid)])
        m_30m = mh94[0][1]
        m_120m = mh94[0][1]
        got_30 = got_120 = False
        sum_cur_15m = 0.0
        cnt_cur_15m = 0
        mx_cur_15m = -1e18
        mx_prv_15m = -1e18
        for t_x, m_x in reversed(mh94):
            age_x = now_m94 - t_x
            if age_x <= 899.5:
                sum_cur_15m += m_x
                cnt_cur_15m += 1
                if m_x > mx_cur_15m: mx_cur_15m = m_x
            elif age_x <= 1799.5:
                if m_x > mx_prv_15m: mx_prv_15m = m_x
            if not got_30 and age_x >= 1799.5:
                m_30m = m_x; got_30 = True
            if age_x >= 7199.5:
                m_120m = m_x; got_120 = True
                break
        mean_15m = (sum_cur_15m / float(cnt_cur_15m)) if cnt_cur_15m > 0 else st_mid
        if cnt_cur_15m == 0:
            mx_cur_15m = st_mid
        if mx_prv_15m < -1e17:
            mx_prv_15m = mx_cur_15m
        z[88] = float(math.tanh((st_mid / max(m_30m, 1e-4) - 1.0) * 12.0))
        z[89] = float(math.tanh(((st_mid - mean_15m) / st_mid) * 25.0))
        z[90] = float(math.tanh(((mx_prv_15m - mx_cur_15m) / st_mid) * 25.0))

        fh1800 = _LIVE_WF_CACHE.get("flow_hist_1800s")
        if fh1800 is None:
            fh1800 = deque()
            _LIVE_WF_CACHE["flow_hist_1800s"] = fh1800
        elif isinstance(fh1800, list):
            fh1800 = deque(fh1800)
            _LIVE_WF_CACHE["flow_hist_1800s"] = fh1800
        last_ts1800 = float(_LIVE_WF_CACHE.get("last_fh1800_ts", 0.0))
        fh_ts_live = getattr(trader, "flow_ts_hist_30s", ())
        fh_old_live = getattr(trader, "flow_hist_10s", ())
        if fh_ts_live:
            for it_f in fh_ts_live:
                ts_v = float(it_f[0])
                if ts_v > last_ts1800 + 1e-6:
                    fh1800.append((ts_v, max(0.0, float(it_f[1])), max(0.0, float(it_f[2]))))
                    last_ts1800 = ts_v
            _LIVE_WF_CACHE["last_fh1800_ts"] = last_ts1800
        elif fh_old_live:
            for it_f in fh_old_live:
                ts_v = float(it_f[0])
                if ts_v > 1e9 and ts_v > last_ts1800 + 1e-6:
                    fh1800.append((ts_v, max(0.0, float(it_f[2])), max(0.0, float(it_f[3]))))
                    last_ts1800 = ts_v
            _LIVE_WF_CACHE["last_fh1800_ts"] = last_ts1800
        while len(fh1800) > 8000 or (fh1800 and (now_m94 - fh1800[0][0]) > 7205.0):
            fh1800.popleft()
        b5 = s5 = b15 = s15 = b30 = s30 = b120 = s120 = 0.0
        for t_f, bv_f, sv_f in reversed(fh1800):
            age_f = now_m94 - t_f
            if age_f > 7199.5:
                break
            b120 += bv_f; s120 += sv_f
            if age_f <= 1799.5:
                b30 += bv_f; s30 += sv_f
                if age_f <= 899.5:
                    b15 += bv_f; s15 += sv_f
                    if age_f <= 299.5:
                        b5 += bv_f; s5 += sv_f
        z[91] = float(np.clip((b5 - s5) / (b5 + s5 + 50.0), -1.0, 1.0))
        z[92] = float(np.clip((b15 - s15) / (b15 + s15 + 150.0), -1.0, 1.0))
        z[93] = float(np.clip((b30 - s30) / (b30 + s30 + 300.0), -1.0, 1.0))
        if MKT_DIM_ORDER3 >= 96:
            z[94] = float(math.tanh((st_mid / max(m_120m, 1e-4) - 1.0) * 8.0))
            z[95] = float(np.clip((b120 - s120) / (b120 + s120 + 1000.0), -1.0, 1.0))

    if MKT_DIM_ORDER3 >= 112:
        now_v8 = float(getattr(trader, "now_ts_override", None) or time.time())
        rt_dir = Path(getattr(trader, "rt_dir_override", None) or (BASE_DIR / "data" / "realtime"))

        def _parse_ts_any(s_raw: str) -> float:
            try:
                v = float(s_raw)
                return v / 1000.0 if v > 1e12 else v
            except Exception:
                from datetime import datetime
                try:
                    return datetime.fromisoformat(s_raw.replace("Z", "+00:00")).timestamp()
                except Exception:
                    return 0.0

        # 1) Gate.io & Ourbit depth + rolling 15s mid + 5m trades CVD
        gt_hist = _LIVE_WF_CACHE.setdefault("gt_mid_hist_60s", [])
        ob_hist = _LIVE_WF_CACHE.setdefault("ob_mid_hist_60s", [])
        bm_hist = _LIVE_WF_CACHE.setdefault("bm_mid_hist_960s", [])

        if not gt_hist:
            for gl in _tail_csv_last(rt_dir / "prlusdt_gate" / "depth_gate.csv", 65536):
                gps = gl.split(",")
                if len(gps) >= 103:
                    tg = _parse_ts_any(gps[0])
                    if 0.0 <= (now_v8 - tg) <= 65.0:
                        try:
                            gb1_w, ga1_w = float(gps[1]), float(gps[101])
                            if gb1_w > 0 and ga1_w > 0:
                                gt_hist.append((tg, 0.5 * (gb1_w + ga1_w)))
                        except Exception:
                            pass
        if not ob_hist:
            for ol in _tail_csv_last(rt_dir / "prlusdt_ourbit" / "depth_ourbit.csv", 65536):
                ops = ol.split(",")
                if len(ops) >= 103:
                    to = _parse_ts_any(ops[0])
                    if 0.0 <= (now_v8 - to) <= 65.0:
                        try:
                            ob1_w, oa1_w = float(ops[1]), float(ops[101])
                            if ob1_w > 0 and oa1_w > 0:
                                ob_hist.append((to, 0.5 * (ob1_w + oa1_w)))
                        except Exception:
                            pass
        if not bm_hist:
            for bl in _tail_csv_last(rt_dir / "macro_binance" / "binance_macro.csv", 131072):
                bps = bl.split(",")
                if len(bps) >= 8:
                    tb = _parse_ts_any(bps[0])
                    if 0.0 <= (now_v8 - tb) <= 920.0:
                        try:
                            bv_w, nv_w = float(bps[3]), float(bps[7])
                            if bv_w > 1.0 and nv_w > 1e-3:
                                bm_hist.append((tb, bv_w, nv_w))
                        except Exception:
                            pass

        gt_mid_v, gt_imb5_v, gt_ok = 0.0, 0.0, False
        try:
            from _tools.shm_bbo_bus import read_shm_bbo
            gt_shm = read_shm_bbo("gate", max_age_s=3.5)
        except Exception:
            gt_shm = None
        if gt_shm is not None:
            gt_mid_v = 0.5 * (gt_shm["b1"] + gt_shm["a1"])
            gt_imb5_v = float(np.clip((gt_shm["bq5"] - gt_shm["aq5"]) / (gt_shm["bq5"] + gt_shm["aq5"] + 50.0), -1.0, 1.0))
            gt_ok = True
            gt_hist.append((now_v8, gt_mid_v))
        else:
            gt_lines = _tail_csv_last(rt_dir / "prlusdt_gate" / "depth_gate.csv", 6144)
            if gt_lines:
                ps = gt_lines[-1].split(",")
                if len(ps) >= 121:
                    t_gt = _parse_ts_any(ps[0])
                    if (now_v8 - t_gt) <= 30.0:
                        try:
                            gb1, ga1 = float(ps[1]), float(ps[101])
                            if gb1 > 0 and ga1 > 0:
                                gt_mid_v = 0.5 * (gb1 + ga1)
                                gbq5 = sum(float(ps[2 * i] or 0.0) for i in range(1, 6))
                                gaq5 = sum(float(ps[100 + 2 * i] or 0.0) for i in range(1, 6))
                                gt_imb5_v = float(np.clip((gbq5 - gaq5) / (gbq5 + gaq5 + 50.0), -1.0, 1.0))
                                gt_ok = True
                                gt_hist.append((now_v8, gt_mid_v))
                        except Exception:
                            pass
        gt_hist[:] = [x for x in gt_hist if (now_v8 - x[0]) <= 65.0]
        if gt_ok and gt_hist:
            gt_p15 = next((x[1] for x in reversed(gt_hist) if (now_v8 - x[0]) >= 14.5), gt_hist[0][1])
            z[96] = float(math.tanh((gt_mid_v / max(gt_p15, 1e-4) - 1.0) * 40.0))
            z[97] = gt_imb5_v
            z[58] = float(math.tanh(((gt_mid_v - st_mid) / st_mid) * 50.0))

        ob_mid_v, ob_ok = 0.0, False
        try:
            from _tools.shm_bbo_bus import read_shm_bbo
            ob_shm = read_shm_bbo("ourbit", max_age_s=3.5)
        except Exception:
            ob_shm = None
        if ob_shm is not None:
            ob_mid_v = 0.5 * (ob_shm["b1"] + ob_shm["a1"])
            ob_ok = True
            ob_hist.append((now_v8, ob_mid_v))
        else:
            ob_lines = _tail_csv_last(rt_dir / "prlusdt_ourbit" / "depth_ourbit.csv", 6144)
            if ob_lines:
                ps = ob_lines[-1].split(",")
                if len(ps) >= 103:
                    t_ob = _parse_ts_any(ps[0])
                    if (now_v8 - t_ob) <= 30.0:
                        try:
                            ob1, oa1 = float(ps[1]), float(ps[101])
                            if ob1 > 0 and oa1 > 0:
                                ob_mid_v = 0.5 * (ob1 + oa1)
                                ob_ok = True
                                ob_hist.append((now_v8, ob_mid_v))
                        except Exception:
                            pass
        ob_hist[:] = [x for x in ob_hist if (now_v8 - x[0]) <= 65.0]
        if ob_ok and ob_hist:
            ob_p15 = next((x[1] for x in reversed(ob_hist) if (now_v8 - x[0]) >= 14.5), ob_hist[0][1])
            z[100] = float(math.tanh((ob_mid_v / max(ob_p15, 1e-4) - 1.0) * 40.0))

        def _live_trades_cvd(fp_tr: Path, shm_venue: str) -> tuple[float, float]:
            tr_cache = _LIVE_WF_CACHE.setdefault("_tr_cvd_cache", {})
            key_t = str(fp_tr)
            shm_st_d = _LIVE_WF_CACHE.setdefault("_tr_shm_st", {}).setdefault(shm_venue, {})
            from _tools.shm_bbo_bus import read_shm_trades_delta
            ok_shm, _, _, _, shm_recs = read_shm_trades_delta(shm_venue, shm_st_d)
            cached_t = tr_cache.get(key_t)
            if ok_shm and cached_t is not None and cached_t[0] == "SHM":
                parsed_rows = cached_t[1]
                for r_ts, _, r_q, r_ib in shm_recs:
                    parsed_rows.append((float(r_ts), float(r_q), bool(r_ib)))
                if len(parsed_rows) > 300 and (now_v8 - parsed_rows[0][0]) > 310.0:
                    parsed_rows[:] = [x for x in parsed_rows if (now_v8 - x[0]) <= 305.0]
            else:
                if not fp_tr.exists():
                    if not ok_shm:
                        return 0.0, 0.0
                    parsed_rows = [(float(r_ts), float(r_q), bool(r_ib)) for r_ts, _, r_q, r_ib in shm_recs]
                    tr_cache[key_t] = ("SHM", parsed_rows)
                else:
                    try:
                        st_tr = fp_tr.stat()
                        sig_t = (st_tr.st_mtime_ns, st_tr.st_size)
                    except Exception:
                        sig_t = None
                    if cached_t is not None and sig_t is not None and cached_t[0] == sig_t:
                        parsed_rows = cached_t[1]
                    else:
                        tr_lns = _tail_csv_last(fp_tr, 24576)
                        parsed_rows = []
                        for ln in tr_lns:
                            ps = ln.split(",")
                            if len(ps) >= 5:
                                ts_t = _parse_ts_any(ps[1])
                                try:
                                    q_t = max(0.0, float(ps[3]))
                                except Exception:
                                    continue
                                parsed_rows.append((ts_t, q_t, ps[4].strip().lower() in ("buy", "bid", "b")))
                        if sig_t is not None or ok_shm:
                            tr_cache[key_t] = ("SHM" if ok_shm else sig_t, parsed_rows)
            b60 = s60 = b300 = s300 = 0.0
            for ts_t, q_t, is_b in parsed_rows:
                age_t = now_v8 - ts_t
                if 0.0 <= age_t <= 300.5:
                    if is_b:
                        b300 += q_t
                        if age_t <= 60.5:
                            b60 += q_t
                    else:
                        s300 += q_t
                        if age_t <= 60.5:
                            s60 += q_t
            return float(np.clip((b60 - s60) / (b60 + s60 + 200.0), -1.0, 1.0)), float(np.clip((b300 - s300) / (b300 + s300 + 800.0), -1.0, 1.0))

        z[98], z[99] = _live_trades_cvd(rt_dir / "prlusdt_gate" / "trades_gate.csv", "gate")
        z[101], z[102] = _live_trades_cvd(rt_dir / "prlusdt_ourbit" / "trades_ourbit.csv", "ourbit")

        lead_m = 0.5 * (gt_mid_v + ob_mid_v) if (gt_ok and ob_ok) else (gt_mid_v if gt_ok else (ob_mid_v if ob_ok else st_mid))
        z[103] = float(math.tanh(((lead_m - st_mid) / st_mid) * 35.0))

        # 2) Binance Macro (BTC + NEAR) via SHM with CSV fallback
        from _tools.shm_bbo_bus import read_shm_macro, read_shm_l2
        shm_m = read_shm_macro(max_age_s=30.0)
        btc_v, near_v = (float(shm_m[2]), float(shm_m[6])) if shm_m is not None else (0.0, 0.0)
        if btc_v <= 1.0 or near_v <= 1e-3:
            bm_lns = _tail_csv_last(rt_dir / "macro_binance" / "binance_macro.csv", 4096)
            if bm_lns:
                ps = bm_lns[-1].split(",")
                if len(ps) >= 8 and (now_v8 - _parse_ts_any(ps[0])) <= 30.0:
                    try:
                        btc_v, near_v = float(ps[3]), float(ps[7])
                    except Exception:
                        btc_v, near_v = 0.0, 0.0
        if btc_v > 1.0 and near_v > 1e-3:
            bm_hist.append((now_v8, btc_v, near_v))
            bm_hist[:] = [x for x in bm_hist if (now_v8 - x[0]) <= 920.0]
            btc_60 = next((x[1] for x in reversed(bm_hist) if (now_v8 - x[0]) >= 59.5), bm_hist[0][1])
            btc_900 = next((x[1] for x in reversed(bm_hist) if (now_v8 - x[0]) >= 899.5), bm_hist[0][1])
            nr_60 = next((x[2] for x in reversed(bm_hist) if (now_v8 - x[0]) >= 59.5), bm_hist[0][2])
            nr_900 = next((x[2] for x in reversed(bm_hist) if (now_v8 - x[0]) >= 899.5), bm_hist[0][2])
            z[104] = float(math.tanh((btc_v / max(btc_60, 1.0) - 1.0) * 120.0))
            z[105] = float(math.tanh((btc_v / max(btc_900, 1.0) - 1.0) * 50.0))
            z[106] = float(math.tanh((near_v / max(nr_60, 1e-3) - 1.0) * 80.0))
            z[107] = float(math.tanh((near_v / max(nr_900, 1e-3) - 1.0) * 35.0))

        # 3) SafeTrade L50/L500 Deep Profile via SHM with CSV fallback
        z[110] = 1.0
        shm_st = read_shm_l2("safetrade")
        if shm_st is not None:
            cb2_v, cb6_v = float(shm_st[210]), float(shm_st[213])
            ca2_v, ca5_v = float(shm_st[217]), float(shm_st[219])
            ww_px_v, ww_qt_v = float(shm_st[220]), float(shm_st[221])
        else:
            cb2_v = cb6_v = ca2_v = ca5_v = ww_px_v = ww_qt_v = 0.0
            st_lns = _tail_csv_last(rt_dir / "prlusdt" / "depth.csv", 6144)
            if st_lns:
                ps = st_lns[-1].split(",")
                if len(ps) >= 223:
                    try:
                        cb2_v, cb6_v = float(ps[209] or 0.0), float(ps[212] or 0.0)
                        ca2_v, ca5_v = float(ps[216] or 0.0), float(ps[218] or 0.0)
                        ww_px_v, ww_qt_v = float(ps[219] or 0.0), float(ps[220] or 0.0)
                    except Exception:
                        pass
        if (cb2_v + ca2_v + cb6_v + ca5_v) > 0.0 or ww_qt_v > 0.0:
            z[108] = float(np.clip((cb2_v - ca2_v) / (cb2_v + ca2_v + 500.0), -1.0, 1.0))
            z[109] = float(np.clip((cb6_v - ca5_v) / (cb6_v + ca5_v + 1000.0), -1.0, 1.0))
            if 1e-4 < ww_px_v < b1 and ww_qt_v > 1.0:
                z[110] = float(np.clip((b1 - ww_px_v) / (b1 * 0.06), 0.0, 1.5))
                z[111] = float(math.tanh(math.log1p(ww_px_v * ww_qt_v / 1000.0) / 4.0))

    if MKT_DIM_ORDER3 >= 128:
        l98_ext16 = _eval_l98_stationary_16d_live(trader, b1, a1)
        if l98_ext16 is not None and len(l98_ext16) == 16:
            z[112:128] = l98_ext16
        else:
            # Мягкий нейтральный фолбэк из текущих стационарных каналов при прогреве на 1-м тике:
            z[112] = z[36]
            z[113] = z[72]
            z[114] = z[73]
            z[115] = z[75]
            z[116] = z[55]
            z[117] = 0.55
            z[118:122] = z[60:64]
            z[122] = z[64]
            z[123] = z[65]
            z[124] = float(np.clip(z[46] - z[33], -1.0, 1.0))
            z[125] = z[45]
            z[126] = z[83]
            z[127] = float(max(z[31], z[79], z[80]))

    return _append_l103_full_knowledge_and_l500_live(z, trader, b1, a1, skip_fk96=skip_fk96)


_L103_WHITE_CACHE: Dict[str, Any] = {"ready": False, "ema_ts": 0.0, "sell_1h": 30000.0, "buy_1h": 15000.0, "tot_24h": 1400000.0, "last_warn_ts": 0.0}
_TAIL_CSV_CACHE: Dict[tuple[str, int], tuple[tuple[int, int], list[str]]] = {}


def _tail_csv_last(fp: Path, n_bytes: int = 8192) -> list[str]:
    if not fp.exists():
        return []
    try:
        st = fp.stat()
        sig = (st.st_mtime_ns, st.st_size)
        key = (str(fp), int(n_bytes))
        cached = _TAIL_CSV_CACHE.get(key)
        if cached is not None and cached[0] == sig:
            return cached[1]
        sz = st.st_size
        with open(fp, "rb") as rf:
            if sz > n_bytes:
                rf.seek(sz - n_bytes)
                lines = rf.read().decode("utf-8", errors="ignore").splitlines()[1:]
            else:
                lines = rf.read().decode("utf-8", errors="ignore").splitlines()
        out = [x for x in lines if x and not x.startswith("timestamp") and not x.startswith("id,")]
        _TAIL_CSV_CACHE[key] = (sig, out)
        return out
    except Exception:
        return []


def _parse_l500_223_line(ps: list[str], fallback_b1: float) -> dict[str, float]:
    def _f(idx: int, dflt: float = 0.0) -> float:
        if idx < len(ps) and ps[idx]:
            try:
                v = float(ps[idx])
                return v if math.isfinite(v) and v >= 0.0 else dflt
            except Exception:
                return dflt
        return dflt

    b1_v = _f(1, fallback_b1) or fallback_b1
    a1_v = max(b1_v, _f(101, b1_v))
    return {
        "bid_1_price": b1_v,
        "ask_1_price": a1_v,
        "deep_bid_vol": _f(201),
        "deep_ask_vol": _f(202),
        "max_bid_wall_price": _f(203),
        "max_bid_wall_qty": _f(204),
        "max_ask_wall_price": _f(205),
        "max_ask_wall_qty": _f(206),
        "cum_bid_05pct": _f(207),
        "cum_bid_1pct": _f(208),
        "cum_bid_2pct": _f(209),
        "cum_bid_3pct": _f(210),
        "cum_bid_4pct": _f(211),
        "cum_bid_6pct": _f(212),
        "cum_bid_10pct": _f(213),
        "cum_ask_05pct": _f(214),
        "cum_ask_1pct": _f(215),
        "cum_ask_2pct": _f(216),
        "cum_ask_3pct": _f(217),
        "cum_ask_5pct": _f(218),
        "work_bid_wall_price": _f(219),
        "work_bid_wall_qty": _f(220),
        "work_ask_wall_price": _f(221),
        "work_ask_wall_qty": _f(222),
    }


def _append_l103_full_knowledge_and_l500_live(z_128: np.ndarray, trader, b1: float, a1: float, skip_fk96: bool = False) -> np.ndarray:
    """Дополняет 128D вектор до 240D = [z_128, fk_96 (Rank-Gauss + ZCA-96D), l500_safetrade_16d]."""
    w_pt = BASE_DIR / "models/prl/l103_whitener_live.pt"
    if not w_pt.exists():
        return z_128
    try:
        mtime = w_pt.stat().st_mtime
        if not _L103_WHITE_CACHE.get("ready") or _L103_WHITE_CACHE.get("mtime") != mtime:
            from collections import deque
            from scipy.special import ndtri
            w_ck = torch.load(w_pt, map_location="cpu", weights_only=False)
            q_grid = w_ck["q_grid"].float().numpy()
            knots = w_ck["live_knots"].float().numpy()
            sparse = w_ck["live_sparse"].float().numpy()
            z_grid = ndtri(q_grid).astype(np.float32)
            # Предрасчёт монотонных уникальных узлов для субмиллисекундного 1-тикового инференса:
            tables = []
            for j in range(knots.shape[0]):
                kj = knots[j]
                if float(kj[-1] - kj[0]) < 1e-12:
                    tables.append(None)
                else:
                    uv, inv = np.unique(kj, return_inverse=True)
                    if len(uv) <= 1:
                        tables.append(None)
                    else:
                        mz = np.zeros(len(uv), dtype=np.float64)
                        cz = np.zeros(len(uv), dtype=np.float64)
                        np.add.at(mz, inv, z_grid)
                        np.add.at(cz, inv, 1.0)
                        tables.append((uv.astype(np.float32), (mz / np.maximum(cz, 1.0)).astype(np.float32), float(sparse[j])))
            ema_st = dict(w_ck.get("live_ema_state", {}) or {})
            _L103_WHITE_CACHE.update(
                {
                    "ready": True,
                    "mtime": mtime,
                    "stat_cols": list(w_ck["stat_425_cols"]),
                    "tables": tables,
                    "mu_zca": w_ck["mu_zca"].float().numpy(),
                    "W_white": w_ck["W_white"].float().numpy(),
                    "ema_sec": int(ema_st.get("ts", 0)),
                    "sell_1h": float(ema_st.get("sell_1h", _L103_WHITE_CACHE.get("sell_1h", 21000.0))),
                    "buy_1h": float(ema_st.get("buy_1h", _L103_WHITE_CACHE.get("buy_1h", 8000.0))),
                    "tot_24h": float(ema_st.get("tot_24h", _L103_WHITE_CACHE.get("tot_24h", 1500000.0))),
                    "st_tr_pos": 0,
                    "st_seen_ids": set(),
                    "st_seen_q": deque(maxlen=4000),
                }
            )

        rt_dir = Path(getattr(trader, "rt_dir_override", None) or (BASE_DIR / "data" / "realtime"))
        if skip_fk96:
            v_files = {"safetrade": rt_dir / "prlusdt" / "depth.csv"}
        else:
            v_files = {
                "safetrade": rt_dir / "prlusdt" / "depth.csv",
                "gate": rt_dir / "prlusdt_gate" / "depth_gate.csv",
                "ourbit": rt_dir / "prlusdt_ourbit" / "depth_ourbit.csv",
                "bigone": rt_dir / "prlusdt_bigone" / "depth_bigone.csv",
            }
        v_maps: dict[str, dict[str, np.ndarray]] = {}
        raw_feats = getattr(trader, "last_features", None) or {}
        from _tools.shm_bbo_bus import read_shm_l2 as _read_shm_l2
        for vn, vfp in v_files.items():
            shm_v = _read_shm_l2(vn)
            if shm_v is not None:
                v_maps[vn] = {
                    "cum_bid_05pct": np.array([float(shm_v[208])], dtype=np.float32), "cum_bid_1pct": np.array([float(shm_v[209])], dtype=np.float32),
                    "cum_bid_2pct": np.array([float(shm_v[210])], dtype=np.float32), "cum_bid_3pct": np.array([float(shm_v[211])], dtype=np.float32),
                    "cum_bid_4pct": np.array([float(shm_v[212])], dtype=np.float32), "cum_bid_6pct": np.array([float(shm_v[213])], dtype=np.float32),
                    "cum_bid_10pct": np.array([float(shm_v[214])], dtype=np.float32),
                    "cum_ask_05pct": np.array([float(shm_v[215])], dtype=np.float32), "cum_ask_1pct": np.array([float(shm_v[216])], dtype=np.float32),
                    "cum_ask_2pct": np.array([float(shm_v[217])], dtype=np.float32), "cum_ask_3pct": np.array([float(shm_v[218])], dtype=np.float32),
                    "cum_ask_5pct": np.array([float(shm_v[219])], dtype=np.float32),
                    "work_bid_wall_price": np.array([float(shm_v[220] or shm_v[2])], dtype=np.float32), "work_bid_wall_qty": np.array([float(shm_v[221])], dtype=np.float32),
                    "work_ask_wall_price": np.array([float(shm_v[222] or shm_v[102])], dtype=np.float32), "work_ask_wall_qty": np.array([float(shm_v[223])], dtype=np.float32),
                }
                if not skip_fk96:
                    v_maps[vn].update({
                        "bid_1_price": np.array([float(shm_v[2])], dtype=np.float32), "ask_1_price": np.array([float(shm_v[102])], dtype=np.float32),
                        "deep_bid_vol": np.array([float(shm_v[202])], dtype=np.float32), "deep_ask_vol": np.array([float(shm_v[203])], dtype=np.float32),
                        "max_bid_wall_price": np.array([float(shm_v[204] or shm_v[2])], dtype=np.float32), "max_bid_wall_qty": np.array([float(shm_v[205])], dtype=np.float32),
                        "max_ask_wall_price": np.array([float(shm_v[206] or shm_v[102])], dtype=np.float32), "max_ask_wall_qty": np.array([float(shm_v[207])], dtype=np.float32),
                    })
            elif vfp.exists():
                lns = _tail_csv_last(vfp, 6144)
                ps = lns[-1].split(",") if lns else []
                d1 = _parse_l500_223_line(ps, float(b1))
                v_maps[vn] = {k: np.array([val], dtype=np.float32) for k, val in d1.items()}
            else:
                pfx_m = {"safetrade": "ST", "gate": "GATE", "ourbit": "OUR", "bigone": "BO"}[vn]
                v_maps[vn] = {
                    "bid_1_price": np.array([float(raw_feats.get(f"{pfx_m}_bid_1_price", b1) or b1)], dtype=np.float32),
                    "ask_1_price": np.array([float(raw_feats.get(f"{pfx_m}_ask_1_price", a1) or a1)], dtype=np.float32),
                    "deep_bid_vol": np.array([float(raw_feats.get(f"{pfx_m}_deep_bid_vol", 0.0) or 0.0)], dtype=np.float32),
                    "deep_ask_vol": np.array([float(raw_feats.get(f"{pfx_m}_deep_ask_vol", 0.0) or 0.0)], dtype=np.float32),
                    "max_bid_wall_price": np.array([float(raw_feats.get(f"{pfx_m}_max_bid_wall_price", b1) or b1)], dtype=np.float32),
                    "max_bid_wall_qty": np.array([float(raw_feats.get(f"{pfx_m}_max_bid_wall_qty", 0.0) or 0.0)], dtype=np.float32),
                    "max_ask_wall_price": np.array([float(raw_feats.get(f"{pfx_m}_max_ask_wall_price", a1) or a1)], dtype=np.float32),
                    "max_ask_wall_qty": np.array([float(raw_feats.get(f"{pfx_m}_max_ask_wall_qty", 0.0) or 0.0)], dtype=np.float32),
                    **{k_c: np.array([0.0], dtype=np.float32) for k_c in (
                        "cum_bid_05pct", "cum_bid_1pct", "cum_bid_2pct", "cum_bid_3pct", "cum_bid_4pct", "cum_bid_6pct", "cum_bid_10pct",
                        "cum_ask_05pct", "cum_ask_1pct", "cum_ask_2pct", "cum_ask_3pct", "cum_ask_5pct",
                        "work_bid_wall_price", "work_bid_wall_qty", "work_ask_wall_price", "work_ask_wall_qty",
                    )},
                }

        now_s = int(float(getattr(trader, "now_ts_override", None) or time.time()))
        prev_ema_s = int(_L103_WHITE_CACHE.get("ema_sec", 0) or 0)
        st_tr_p = rt_dir / "prlusdt" / "trades.csv"
        a_1h_1s = 1.0 - math.exp(-1.0 / 3600.0)
        a_24h_1s = 1.0 - math.exp(-1.0 / 86400.0)
        use_fast_tr_ema = bool(skip_fk96) and bool(_L103_WHITE_CACHE.get("st_tr_warmed", False))

        if st_tr_p.exists() and not use_fast_tr_ema:
            sec_buckets: dict[int, tuple[float, float, float]] = {}
            try:
                sz_t = st_tr_p.stat().st_size
                pos_t = int(_L103_WHITE_CACHE.get("st_tr_pos", 0) or 0)
                if pos_t == 0 or pos_t > sz_t:
                    pos_t = max(0, sz_t - 524288)
                with open(st_tr_p, "r", encoding="utf-8", errors="ignore") as tf:
                    if pos_t > 0:
                        tf.seek(pos_t)
                        _ = tf.readline()
                    raw_t_lines = tf.readlines()
                    _L103_WHITE_CACHE["st_tr_pos"] = tf.tell()
                seen_s = _L103_WHITE_CACHE["st_seen_ids"]
                seen_q = _L103_WHITE_CACHE["st_seen_q"]
                from datetime import datetime as _dt_cls
                for tln in raw_t_lines:
                    tps = tln.strip().split(",")
                    if len(tps) < 5 or tps[0] == "id":
                        continue
                    tid = tps[0]
                    if tid in seen_s:
                        continue
                    if len(seen_q) == seen_q.maxlen:
                        old_id = seen_q.popleft()
                        seen_s.discard(old_id)
                    seen_q.append(tid)
                    seen_s.add(tid)
                    try:
                        px_t = float(tps[1])
                        qt_t = max(0.0, float(tps[2]))
                        sd_t = tps[3].strip().upper()
                        ts_raw = tps[4].strip()
                        try:
                            fv = float(ts_raw)
                            t_sec = int(fv / 1000.0 if fv > 1e12 else fv) + 1
                        except Exception:
                            t_sec = int(_dt_cls.fromisoformat(ts_raw.replace("Z", "+00:00")).timestamp()) + 1
                        ob_v, os_v, op_v = sec_buckets.get(t_sec, (0.0, 0.0, px_t if px_t > 0 else float(b1)))
                        if sd_t in ("BUY", "ASK"):
                            ob_v += qt_t
                        else:
                            os_v += qt_t
                        sec_buckets[t_sec] = (ob_v, os_v, px_t if px_t > 0 else op_v)
                    except Exception:
                        pass
            except Exception:
                pass

            if prev_ema_s <= 0 or (now_s - prev_ema_s) > 172800:
                prev_ema_s = min(sec_buckets.keys()) - 1 if sec_buckets else (now_s - 1)
            if now_s > prev_ema_s:
                s_cur = float(_L103_WHITE_CACHE["sell_1h"])
                b_cur = float(_L103_WHITE_CACHE["buy_1h"])
                t_cur = float(_L103_WHITE_CACHE["tot_24h"])
                start_s = max(prev_ema_s + 1, now_s - 86400)
                if start_s > prev_ema_s + 1:
                    skip_n = start_s - (prev_ema_s + 1)
                    d1 = math.exp(-skip_n / 3600.0)
                    d24 = math.exp(-skip_n / 86400.0)
                    s_cur *= d1
                    b_cur *= d1
                    t_cur *= d24
                for s_iter in range(start_s, now_s + 1):
                    bv_i, sv_i, px_i = sec_buckets.get(s_iter, (0.0, 0.0, float(b1)))
                    s_cur = (1.0 - a_1h_1s) * s_cur + a_1h_1s * (sv_i * 3600.0)
                    b_cur = (1.0 - a_1h_1s) * b_cur + a_1h_1s * (bv_i * 3600.0)
                    t_cur = (1.0 - a_24h_1s) * t_cur + a_24h_1s * ((sv_i + bv_i) * px_i * 86400.0)
                _L103_WHITE_CACHE["sell_1h"] = s_cur
                _L103_WHITE_CACHE["buy_1h"] = b_cur
                _L103_WHITE_CACHE["tot_24h"] = t_cur
                _L103_WHITE_CACHE["ema_sec"] = now_s
            _L103_WHITE_CACHE["st_tr_warmed"] = True
        else:
            sv_1s = float(raw_feats.get("ST_sell_vol", raw_feats.get("ST_sell_vol_1s", 0.0)) or 0.0)
            bv_1s = float(raw_feats.get("ST_buy_vol", raw_feats.get("ST_buy_vol_1s", 0.0)) or 0.0)
            if now_s > prev_ema_s:
                gap_s = min(300, max(1, now_s - prev_ema_s)) if prev_ema_s > 0 else 1
                if gap_s > 1:
                    d1_g = math.exp(-(gap_s - 1) / 3600.0)
                    d24_g = math.exp(-(gap_s - 1) / 86400.0)
                    _L103_WHITE_CACHE["sell_1h"] = float(_L103_WHITE_CACHE["sell_1h"]) * d1_g
                    _L103_WHITE_CACHE["buy_1h"] = float(_L103_WHITE_CACHE["buy_1h"]) * d1_g
                    _L103_WHITE_CACHE["tot_24h"] = float(_L103_WHITE_CACHE["tot_24h"]) * d24_g
                _L103_WHITE_CACHE["sell_1h"] = (1.0 - a_1h_1s) * float(_L103_WHITE_CACHE["sell_1h"]) + a_1h_1s * (sv_1s * 3600.0)
                _L103_WHITE_CACHE["buy_1h"] = (1.0 - a_1h_1s) * float(_L103_WHITE_CACHE["buy_1h"]) + a_1h_1s * (bv_1s * 3600.0)
                _L103_WHITE_CACHE["tot_24h"] = (1.0 - a_24h_1s) * float(_L103_WHITE_CACHE["tot_24h"]) + a_24h_1s * ((sv_1s + bv_1s) * float(b1) * 86400.0)
                _L103_WHITE_CACHE["ema_sec"] = now_s

        sell_1h_arr = np.array([max(500.0, float(_L103_WHITE_CACHE["sell_1h"]))], dtype=np.float32)
        buy_1h_arr = np.array([max(300.0, float(_L103_WHITE_CACHE["buy_1h"]))], dtype=np.float32)
        tot_24h_arr = np.array([max(10000.0, float(_L103_WHITE_CACHE["tot_24h"]))], dtype=np.float32)

        if skip_fk96:
            fk_96 = np.zeros(96, dtype=np.float32)
        else:
            stat_cols = _L103_WHITE_CACHE["stat_cols"]
            x_425 = np.array([float(raw_feats.get(c, 0.0) or 0.0) for c in stat_cols], dtype=np.float32)
            x_425 = np.nan_to_num(x_425, nan=0.0, posinf=0.0, neginf=0.0)
            on_tr_1h = np.array([float(raw_feats.get("onchain_transfer_vol_sum_1h", 0.0) or 0.0)], dtype=np.float32)

            from _tools.build_l103_full_knowledge_state import compute_72d_l500_physical_features
            x_72, _ = compute_72d_l500_physical_features(v_maps, sell_1h_arr, buy_1h_arr, tot_24h_arr, on_tr_1h)
            x_625 = np.concatenate([x_425, x_72[0], z_128[:128].astype(np.float32)], axis=0)

            z_rg = np.zeros_like(x_625, dtype=np.float32)
            for j, tbl in enumerate(_L103_WHITE_CACHE["tables"]):
                xj = float(x_625[j])
                if tbl is None:
                    if abs(xj) > 1e-12:
                        z_rg[j] = math.copysign(min(3.8, max(1.8, 1.8 + 0.5 * math.log1p(abs(xj)))), xj)
                else:
                    uv, uz, sp_f = tbl
                    if sp_f > 0.5 and abs(xj) < 1e-12:
                        z_rg[j] = 0.0
                    elif xj > float(uv[-1]):
                        sc = max(float(uv[-1] - uv[max(0, len(uv) - 3)]), 1e-6)
                        z_rg[j] = min(3.8, float(uz[-1]) + 0.35 * math.log1p((xj - float(uv[-1])) / sc))
                    elif xj < float(uv[0]):
                        sc = max(float(uv[min(len(uv) - 1, 2)] - uv[0]), 1e-6)
                        z_rg[j] = max(-3.8, float(uz[0]) - 0.35 * math.log1p((float(uv[0]) - xj) / sc))
                    else:
                        z_rg[j] = float(np.interp(xj, uv, uz))

            fk_96 = ((z_rg - _L103_WHITE_CACHE["mu_zca"]) @ _L103_WHITE_CACHE["W_white"]).astype(np.float32)
        stm = v_maps["safetrade"]
        l500_16 = np.array(
            [
                stm["cum_bid_05pct"][0], stm["cum_bid_1pct"][0], stm["cum_bid_2pct"][0], stm["cum_bid_3pct"][0],
                stm["cum_bid_4pct"][0], stm["cum_bid_6pct"][0], stm["cum_bid_10pct"][0],
                stm["cum_ask_05pct"][0], stm["cum_ask_1pct"][0], stm["cum_ask_2pct"][0], stm["cum_ask_3pct"][0], stm["cum_ask_5pct"][0],
                stm["work_bid_wall_price"][0], stm["work_bid_wall_qty"][0],
                sell_1h_arr[0], buy_1h_arr[0],
            ],
            dtype=np.float32,
        )
        return np.concatenate([z_128[:128].astype(np.float32), fk_96, l500_16], axis=0)
    except Exception as e_w:
        if time.time() - float(_L103_WHITE_CACHE.get("last_warn_ts", 0.0)) > 60.0:
            _L103_WHITE_CACHE["last_warn_ts"] = time.time()
            print(f"  ⚠️ [L103 LIVE WHITENER WARN]: {e_w}")
        return z_128


_L98_STAT_CACHE: Dict[str, Any] = {"ready": False}


def _eval_l98_stationary_16d_live(trader, b1: float, a1: float) -> Optional[np.ndarray]:
    """Прямой субмиллисекундный инференс стационарной 6-биржевой воронки L98 (425f O1 + 6D Wave + 94D O2 -> 16D)."""
    raw_feats = getattr(trader, "last_features", None)
    if not raw_feats or not isinstance(raw_feats, dict):
        return None
    try:
        now_chk = time.time()
        win_ov = getattr(trader, "l98_win_override", None)
        if win_ov and _L98_STAT_CACHE.get("ready") == "ok" and _L98_STAT_CACHE.get("win_name") != win_ov:
            _L98_STAT_CACHE["ready"] = False
        elif not win_ov and _L98_STAT_CACHE.get("ready") == "ok" and (now_chk - float(_L98_STAT_CACHE.get("last_win_chk", 0.0))) > 60.0:
            _L98_STAT_CACHE["last_win_chk"] = now_chk
            d_o1_chk = BASE_DIR / "models/prl/l98_o1_wf"
            if d_o1_chk.exists():
                w_chk = sorted([d.name for d in d_o1_chk.glob("win_*") if d.is_dir()], key=lambda s: int(s.split("_")[1]))
                if w_chk and w_chk[-1] != _L98_STAT_CACHE.get("win_name"):
                    _L98_STAT_CACHE["ready"] = False

        if not _L98_STAT_CACHE.get("ready"):
            import json
            import xgboost as xgb

            f_p = BASE_DIR / "data/features/selected_features_stationary_v2.json"
            d_o1 = BASE_DIR / "models/prl/l98_o1_wf"
            d_ow = BASE_DIR / "models/prl/l98_wave_wf"
            d_o2 = BASE_DIR / "models/prl/l98_o2_wf"
            if not (f_p.exists() and d_o1.exists() and d_ow.exists() and d_o2.exists()):
                _L98_STAT_CACHE["ready"] = "unavailable"
                return None
            stat_cols = json.loads(f_p.read_text())["feature_order"]
            w1_l = sorted([d for d in d_o1.glob("win_*") if d.is_dir()], key=lambda p: int(p.name.split("_")[1]))
            ww_l = sorted([d for d in d_ow.glob("win_*") if d.is_dir()], key=lambda p: int(p.name.split("_")[1]))
            w2_l = sorted([d for d in d_o2.glob("win_*") if d.is_dir()], key=lambda p: int(p.name.split("_")[1]))
            if not (w1_l and ww_l and w2_l):
                _L98_STAT_CACHE["ready"] = "unavailable"
                return None
            if win_ov and (d_o1 / win_ov).is_dir() and (d_ow / win_ov).is_dir() and (d_o2 / win_ov).is_dir():
                w1_d, ww_d, w2_d = d_o1 / win_ov, d_ow / win_ov, d_o2 / win_ov
            else:
                w1_d, ww_d, w2_d = w1_l[-1], ww_l[-1], w2_l[-1]

            def _ld_ubj(fp: Path):
                b = xgb.Booster()
                b.load_model(str(fp))
                b.feature_names = None
                b.set_param({"nthread": 1})
                return b

            o1_12 = [_ld_ubj(w1_d / f"xgb_h{h}s.ubj") for h in (1, 2, 5, 10, 20, 40, 80, 160, 320, 600, 900, 1800)]
            ow_6 = [
                _ld_ubj(ww_d / f"{wn}.ubj")
                for wn in ("wave_ret_h300s", "wave_ret_h900s", "wave_ret_h1800s", "wave_ret_h3600s", "wave_launch_30m", "wave_top_15m")
            ]
            o2_need = {
                nm: _ld_ubj(w2_d / f"{nm}.ubj")
                for nm in ("adverse_selection_5s", "ask_sweep_5s", "guard_crash_300s", "exec_fill_30s", "guard_bleed_180s", "guard_crash_600s", "carousel_success_240s")
            }
            extra10_cols = [
                "leadlag_gate_minus_st_5s_ticks", "leadlag_gate_minus_st_20s_ticks", "leadlag_gate_minus_st_60s_ticks",
                "GATE_cvd_norm_20s", "GATE_ofi_norm_20s", "leadlag_our_minus_st_20s_ticks",
                "OUR_cvd_norm_20s", "ST_imbalance_top10", "ST_liquidity_density_decay", "macro_btc_ret_60s_bps",
            ]
            from _tools.fast_numba_streamer import compile_xgb_flat_forest
            ff_xs = compile_xgb_flat_forest(o1_12 + ow_6)
            ff_x94 = compile_xgb_flat_forest(list(o2_need.values()))
            _L98_STAT_CACHE.update({
                "ready": "ok",
                "win_name": w1_d.name,
                "last_win_chk": time.time(),
                "stat_cols": stat_cols,
                "extra10_cols": extra10_cols,
                "x_stat": np.zeros((1, len(stat_cols)), dtype=np.float32),
                "x_94": np.zeros((1, 94), dtype=np.float32),
                "o1_12": o1_12,
                "ow_6": ow_6,
                "o2_need": o2_need,
                "ff_xs": ff_xs,
                "ff_xs_out": np.zeros(len(ff_xs[-1]), dtype=np.float32),
                "ff_x94": ff_x94,
                "ff_x94_out": np.zeros(len(ff_x94[-1]), dtype=np.float32),
                "c_vals": np.array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0], dtype=np.float32),
            })
        if _L98_STAT_CACHE.get("ready") != "ok":
            return None

        xs = _L98_STAT_CACHE["x_stat"]
        for i_c, col_n in enumerate(_L98_STAT_CACHE["stat_cols"]):
            vc = float(raw_feats.get(col_n, 0.0) or 0.0)
            xs[0, i_c] = vc if math.isfinite(vc) else 0.0

        c_vals = _L98_STAT_CACHE["c_vals"]
        ez12 = np.zeros(12, dtype=np.float32)
        a48 = []
        ext12 = []
        p80_v = None
        from _tools.fast_numba_streamer import eval_xgb_flat_forest_f32
        ff_xs, xs_out = _L98_STAT_CACHE["ff_xs"], _L98_STAT_CACHE["ff_xs_out"]
        eval_xgb_flat_forest_f32(xs[0], *ff_xs, xs_out)
        so0, sno = ff_xs[7], ff_xs[8]
        for hi in range(12):
            pc = xs_out[int(so0[hi]) : int(so0[hi]) + int(sno[hi])]
            ez_h = float(np.dot(pc, c_vals))
            ez12[hi] = ez_h
            if hi < 8:
                conf_h = float(1.0 - pc[3])
                bias_h = float(np.sum(pc[4:]) - np.sum(pc[:3]))
                ent_h = float(-np.sum(pc * np.log(np.maximum(pc, 1e-6))))
                a48.extend([ez_h, conf_h, bias_h, float(pc[0]), float(pc[6]), ent_h])
                if hi == 6:
                    p80_v = pc
            else:
                ext12.extend([ez_h, float(pc[0] + pc[1]), float(pc[5] + pc[6])])

        w6 = np.array([float(xs_out[int(so0[12 + j])]) for j in range(6)], dtype=np.float32)

        bq10 = getattr(trader, "last_clean_bq_10", np.full(10, 10.0, dtype=np.float32))
        aq10 = getattr(trader, "last_clean_aq_10", np.full(10, 10.0, dtype=np.float32))
        bq1, aq1 = max(0.0, float(bq10[0])), max(0.0, float(aq10[0]))
        bq5, aq5 = max(0.0, float(np.sum(bq10[:5]))), max(0.0, float(np.sum(aq10[:5])))
        fh30 = _LIVE_WF_CACHE.get("flow_hist_30s") or []
        buy10 = max(0.0, float(getattr(trader, "last_buy_vol_10s", 0.0)))
        fh10 = list(getattr(trader, "flow_hist_10s", []))
        sell10 = max(0.0, float(sum(x[3] for x in fh10[-10:]))) if fh10 else 0.0
        buy30 = max(buy10, float(sum(x[1] for x in fh30))) if len(fh30) >= 3 else buy10 * 3.0
        sell30 = max(sell10, float(sum(x[2] for x in fh30))) if len(fh30) >= 3 else sell10 * 3.0
        st_mid = max(1e-4, 0.5 * (b1 + a1))
        bo_b1 = float(getattr(trader, "last_bo_b1", 0.0))
        bo_a1 = float(getattr(trader, "last_bo_a1", 0.0))
        bo_mid = 0.5 * (bo_b1 + bo_a1) if (bo_b1 > 1e-4 and bo_a1 > 1e-4) else st_mid
        arb_bps = float(np.clip((bo_mid - st_mid) / st_mid * 1e4, -100.0, 100.0))
        sp_bps = float(np.clip((a1 - b1) / st_mid * 1e4, 1.0, 150.0))
        sp_hist = _LIVE_WF_CACHE.get("sp_hist_15s") or [(time.time(), sp_bps)]
        now_s = time.time()
        past_sp = next((x[1] for x in sp_hist if (now_s - x[0]) >= 14.0), sp_hist[0][1])

        lob18 = [
            math.log1p(bq1), math.log1p(aq1), math.log1p(bq5), math.log1p(aq5),
            bq1 / (bq5 + 1e-4), aq1 / (aq5 + 1e-4), sp_bps, sp_bps - past_sp,
            math.log1p(buy10), math.log1p(sell10), math.log1p(buy30), math.log1p(sell30),
            (bq1 - aq1) / (bq1 + aq1 + 1e-4), (bq5 - aq5) / (bq5 + aq5 + 1e-4),
            min(10.0, min(buy30, sell30) / (max(bq1, aq1) + 50.0)),
            min(10.0, sell30 / (bq1 + 50.0)), min(10.0, buy30 / (aq1 + 50.0)), arb_bps,
        ]
        ex10 = []
        for cn in _L98_STAT_CACHE["extra10_cols"]:
            vx = float(raw_feats.get(cn, 0.0) or 0.0)
            ex10.append(vx if math.isfinite(vx) else 0.0)

        x94 = _L98_STAT_CACHE["x_94"]
        x94[0, :18] = lob18
        x94[0, 18:66] = a48
        x94[0, 66:78] = ext12
        x94[0, 78:84] = w6
        x94[0, 84:94] = ex10

        ff_x94, x94_out = _L98_STAT_CACHE["ff_x94"], _L98_STAT_CACHE["ff_x94_out"]
        eval_xgb_flat_forest_f32(x94[0], *ff_x94, x94_out)
        p_adv, p_swp, p_c300, p_f30, p_b180, p_c600, p_car = [float(x94_out[i]) for i in range(7)]

        out16 = np.zeros(16, dtype=np.float32)
        out16[0] = float(np.clip(0.5 * (ez12[5] + ez12[6]), -3.0, 3.0))
        out16[1] = float(np.clip(ez12[8], -3.0, 3.0))
        out16[2] = float(np.clip(ez12[9], -3.0, 3.0))
        out16[3] = float(np.clip(ez12[11], -3.0, 3.0))
        if p80_v is not None:
            out16[4] = float(np.clip(((p80_v[5] + p80_v[6]) - (p80_v[0] + p80_v[1])) * 3.0, -2.0, 2.0))
            out16[5] = float(np.clip(p80_v[3], 0.0, 1.0))
        out16[6] = float(math.tanh(float(w6[0]) * 1.5))
        out16[7] = float(math.tanh(float(w6[1]) * 0.85))
        out16[8] = float(math.tanh(float(w6[2]) * 0.50))
        out16[9] = float(math.tanh(float(w6[3]) * 0.30))
        out16[10] = float(np.clip(w6[4], 0.0, 1.0))
        out16[11] = float(np.clip(w6[5], 0.0, 1.0))
        out16[12] = float(np.clip(p_f30 - p_adv, -1.0, 1.0))
        out16[13] = float(np.clip(p_swp, 0.0, 1.0))
        out16[14] = float(np.clip(p_car, 0.0, 1.0))
        out16[15] = float(np.clip(max(p_c300, p_c600, p_b180), 0.0, 1.0))
        return out16
    except Exception:
        return None


def _msk_ms() -> str:
    """Точная метка времени MSK с миллисекундами для строк постановки/отмены (сверка live с симулятором по секундам)."""
    t_now = time.time()
    return time.strftime("%H:%M:%S", time.gmtime(t_now + 3 * 3600)) + f".{int((t_now % 1) * 1000):03d}"


def execute_live_24slot_order3(trader, b1: float, a1: float) -> None:
    """
    Боевое исполнение 24 слотов с непрерывным Order-3 Champion:
    - 0 жестких порогов, непрерывный Token-Bucket лимитер (+0.35/s, cap 10.0)
    - Послотовый нейро-регулятор (12 Bid / 12 Ask)
    - Поддержка субцентового тика $0.0001
    """
    if getattr(trader, "order3_engine", None) is None:
        trader.order3_engine = Order3LiveInferenceEngine(device="cpu")

    now_ts = time.time()
    trader.order3_engine.refill_tokens(now_ts)

    # Подготовка текущих массивов слотов и чистого стакана
    b_px = np.array([float(s.get("px", 0.0)) for s in trader.bid_slots], dtype=np.float32)
    b_qty = np.array([float(s.get("qty", 0.0)) for s in trader.bid_slots], dtype=np.float32)
    a_px = np.array([float(s.get("px", 0.0)) for s in trader.ask_slots], dtype=np.float32)
    a_qty = np.array([float(s.get("qty", 0.0)) for s in trader.ask_slots], dtype=np.float32)

    z_mkt = build_live_hybrid_market_obs_40d(trader, b1, a1)
    z_mkt_128 = z_mkt[:MKT_DIM_ORDER3]

    # Изолированный канареечный прибор широкого спреда (8 PRL, авто-стоп -$2.50 / 80 кругов):
    bp10_pre = np.asarray(getattr(trader, "last_clean_bp_10", [b1] * 10), dtype=np.float32)[:10]
    ap10_pre = np.asarray(getattr(trader, "last_clean_ap_10", [a1] * 10), dtype=np.float32)[:10]
    bq10_pre = np.asarray(getattr(trader, "last_clean_bq_10", np.zeros(10, dtype=np.float32)), dtype=np.float32)[:10]
    aq10_pre = np.asarray(getattr(trader, "last_clean_aq_10", np.zeros(10, dtype=np.float32)), dtype=np.float32)[:10]
    fh_pre = list(getattr(trader, "flow_hist_10s", []))
    rs_1s_pre = float(fh_pre[-1][3]) if fh_pre else 0.0
    try:
        from _tools.canary_scalp_probe import step_canary_scalp
        can_info = step_canary_scalp(
            trader=trader, b1=b1, a1=a1, z_mkt=z_mkt_128,
            bp10_live=bp10_pre, bq10_live=bq10_pre, ap10_live=ap10_pre, aq10_live=aq10_pre,
            roll_sell_1s=rs_1s_pre, now_ts=now_ts,
        )
    except Exception as e_can:
        print(f"  ⚠️ [CANARY PROBE WARN]: {e_can}")
        can_info = {"canary_pos_qty": 0.0, "canary_cash_reserve": 0.0, "canary_bid_oid": None, "canary_ask_oid": None}

    can_pos_q = max(0.0, float(can_info.get("canary_pos_qty", 0.0)))
    can_cash_res = max(0.0, float(can_info.get("canary_cash_reserve", 0.0)))
    core_pos_qty = max(0.0, float(getattr(trader, "pos_qty", 0.0)) - can_pos_q)
    core_cash_usd = max(0.0, float(getattr(trader, "bot_cash_usd", 0.0)) - (can_cash_res if can_pos_q < 1.95 else 0.0))
    tot_eq = max(float(getattr(trader, "initial_budget_usd", 1022.54)) - can_cash_res, core_cash_usd + core_pos_qty * b1)
    if not getattr(trader.order3_engine, "_mem_warmed", False):
        with torch.no_grad():
            eng_w = trader.order3_engine
            zm_w = _scale_mkt_44d(torch.from_numpy(z_mkt_128).to(device=eng_w.device, dtype=torch.float32).view(1, MKT_DIM_ORDER3), torch.float32)
            pw = zm_w @ eng_w.w1_mkt + eng_w.b1
            h1w = torch.relu(pw[:, :256]) * (2.0 * torch.sigmoid(pw[:, 256:384])).repeat_interleave(2, dim=-1)
            rpw = h1w @ eng_w.w_res1 + eng_w.b_res1
            h2w = h1w + (torch.relu(rpw[:, :64]) * (2.0 * torch.sigmoid(rpw[:, 64:128]))) @ eng_w.w_res2
            rrw = h2w @ eng_w.w_rec + eng_w.b_rec
            eng_w.mem_h.copy_(torch.tanh(rrw[:, :MEM_DIM_ORDER3]))
            h2w_ctx = h2w + eng_w.mem_h @ eng_w.w_mem2h
            rex_w = torch.cat(
                [
                    zm_w[:, 0:1], zm_w[:, 40:44], zm_w[:, 44:45], zm_w[:, 48:49],
                    zm_w[:, 29:34], zm_w[:, 36:37], zm_w[:, 39:40], zm_w[:, 55:56], zm_w[:, 12:13],
                    zm_w[:, 60:66], zm_w[:, 72:76], zm_w[:, 79:82], zm_w[:, 83:84],
                    zm_w[:, 84:88], zm_w[:, 88:96], zm_w[:, 96:112],
                ],
                dim=-1,
            )
            z16_w = torch.zeros((1, 16), dtype=torch.float32, device=eng_w.device)
            p0_m = torch.full((1, eng_w.k_modes), 1.0 / float(eng_w.k_modes), dtype=torch.float32, device=eng_w.device)
            rin_w = torch.cat([h2w_ctx, z16_w, eng_w.mem_h, rex_w, p0_m], dim=-1)
            rh1_w = F.silu(rin_w @ eng_w.w_gate1 + eng_w.b_gate1)
            rres_pw = rh1_w @ eng_w.w_gate_res1 + eng_w.b_gate_res
            rh_w = rh1_w + (F.silu(rres_pw[:, :ROUTER_RES_H_ORDER3]) * (2.0 * torch.sigmoid(rres_pw[:, ROUTER_RES_H_ORDER3:]))) @ eng_w.w_gate_res2
            go_w = (rh_w @ eng_w.w_gate2 + eng_w.b_gate2)[:, :eng_w.k_modes]
            gm_w = torch.softmax(go_w, dim=-1)
            moe_lin_w = (h2w_ctx @ eng_w.w2_moe + eng_w.b2_moe).view(1, eng_w.k_modes, EXPERT_OUT_DIM_ORDER3)
            moe_up_w = (h2w_ctx @ eng_w.w_moe_up + eng_w.b_moe_up).view(1, eng_w.k_modes, 2 * MOE_MLP_H_ORDER3)
            moe_act_w = F.silu(moe_up_w[:, :, :MOE_MLP_H_ORDER3]) * (2.0 * torch.sigmoid(moe_up_w[:, :, MOE_MLP_H_ORDER3:]))
            moe_w = moe_lin_w + torch.matmul(moe_act_w.permute(1, 0, 2), eng_w.w_moe_dn).permute(1, 0, 2)
            eng_w.gate_state.copy_(go_w)
            eng_w.strat_state.copy_((gm_w.unsqueeze(-1) * moe_w).sum(dim=1))
            eng_w._mem_warmed = True

    z_ag = getattr(trader, "last_order3_ag_110d", None)
    if z_ag is None or len(z_ag) != AG_DIM_ORDER3:
        z_ag = np.zeros(AG_DIM_ORDER3, dtype=np.float32)
        b1_q_live = max(0.0, float(getattr(trader, "last_b1_q", 10.0)))
        a1_q_live = max(0.0, float(getattr(trader, "last_a1_q", 10.0)))
        l1_bid_usd = max(100.0, b1 * b1_q_live)
        l1_ask_usd = max(100.0, a1 * a1_q_live)
        res_b_usd_ag = float(np.sum(b_qty * b_px * 1.001))
        unres_cash_ag = max(0.0, core_cash_usd - res_b_usd_ag)
        roll_buy_1s = max(10.0, float(getattr(trader, "last_buy_vol_10s", 100.0)) / 10.0)
        low_tr_q = float(getattr(trader, "tr_low_qty", getattr(trader, "low_tranche_qty", 0.0)))
        raw_min_p = float(getattr(trader, "tr_low_px", getattr(trader, "min_buy_px", 0.0)))
        min_buy_p = raw_min_p if raw_min_p > 1e-4 else float(trader.avg_entry)

        t_sz_ag = max(1e-6, float(getattr(trader, "exec_tick_size", trader.tick_size)))
        m_fee_ag = 0.0010
        has_p_ag = core_pos_qty > 1e-6
        pos_rat_ag = float(np.clip((core_pos_qty * b1) / max(tot_eq, 1.0), 0.0, 1.5))
        eff_ps_ag = float(np.clip(pos_rat_ag / 0.25, 0.15, 1.0))

        z_ag[0] = math.log1p(tot_eq / l1_bid_usd) / 3.0
        z_ag[1] = math.log1p(unres_cash_ag / l1_bid_usd) / 3.0
        z_ag[2] = min(4.0, (core_pos_qty * a1) / l1_ask_usd) / 2.0
        z_ag[3] = min(10.0, core_pos_qty / roll_buy_1s) / 5.0
        z_ag[4] = float(np.clip(low_tr_q / max(core_pos_qty, 1e-6), 0.0, 1.0)) if has_p_ag else 0.0
        z_ag[5] = float(np.clip((((b1 - min_buy_p) / max(min_buy_p, t_sz_ag)) - 2.0 * m_fee_ag) * 30.0, -2.5, 2.5)) if (has_p_ag and min_buy_p > 0) else 0.0
        z_ag[6:18] = np.clip((b_qty * b1) / max(tot_eq, 25.0), 0.0, 1.0)
        z_ag[18:30] = np.clip(a_qty / max(core_pos_qty, 2.0), 0.0, 1.0)
        z_ag[30:42] = np.where(b_qty > 1e-6, np.log1p(np.maximum(0.0, (b1 - b_px) / t_sz_ag)) / 3.5, 0.0)
        z_ag[42:54] = np.where(a_qty > 1e-6, np.log1p(np.maximum(0.0, (a_px - a1) / t_sz_ag)) / 3.5, 0.0)
        z_ag[54] = 1.0 if has_p_ag else 0.0
        z_ag[55] = pos_rat_ag
        z_ag[56] = float(np.clip(unres_cash_ag / max(tot_eq, 1.0), 0.0, 1.0))
        z_ag[57] = float(np.clip(((((b1 - trader.avg_entry) / max(t_sz_ag, trader.avg_entry)) - 2.0 * m_fee_ag) * 25.0 * eff_ps_ag), -2.5, 2.5)) if (has_p_ag and trader.avg_entry > 0) else 0.0
        z_ag[58] = (min(2.0, max(0.0, trader.hold_sec / 300.0)) * eff_ps_ag) if has_p_ag else 0.0
        z_ag[59] = 1.0 if np.any(b_qty > 1e-6) else 0.0
        z_ag[60] = 1.0 if np.any(a_qty > 1e-6) else 0.0
        z_ag[61] = (np.sum(b_qty > 1e-6) - np.sum(a_qty > 1e-6)) / 12.0
        b_act_ts = np.array([float(s.get("act_ts", 0.0)) for s in trader.bid_slots], dtype=np.float64)
        a_act_ts = np.array([float(s.get("act_ts", 0.0)) for s in trader.ask_slots], dtype=np.float64)

        has_b = np.any(b_qty > 1e-6)
        has_a = np.any(a_qty > 1e-6)
        best_b_idx = int(np.argmin(np.where(b_qty > 1e-6, b1 - b_px, 999.0))) if has_b else 0
        best_a_idx = int(np.argmin(np.where(a_qty > 1e-6, a_px - a1, 999.0))) if has_a else 0
        best_b_act = float(b_act_ts[best_b_idx])
        best_a_act = float(a_act_ts[best_a_idx])
        best_b_age = min(2.0, max(0.0, (now_ts - best_b_act) / 60.0)) if (has_b and best_b_act > 0) else 0.0
        best_a_age = min(2.0, max(0.0, (now_ts - best_a_act) / 60.0)) if (has_a and best_a_act > 0) else 0.0

        zm_sc = _scale_mkt_44d(torch.from_numpy(z_mkt_128).float(), torch.float32).numpy()
        z_ag[62] = best_b_age
        z_ag[63] = best_a_age
        z_ag[64] = float(zm_sc[12]) if len(zm_sc) > 12 else 0.0
        z_ag[65] = float(zm_sc[13]) if len(zm_sc) > 13 else 0.0
        z_ag[66] = float(zm_sc[10]) if len(zm_sc) > 10 else 0.0
        z_ag[67] = float(zm_sc[3]) if len(zm_sc) > 3 else 0.0
        z_ag[68] = float(zm_sc[44]) if len(zm_sc) > 44 else 0.0
        z_ag[69] = float(zm_sc[48]) if len(zm_sc) > 48 else 0.0

        trader.order3_engine.maybe_restore_runtime_state()
        z_ag[70:86] = trader.order3_engine.mem_h[:, :16].squeeze(0).cpu().numpy()
        z_ag[86:98] = np.where(b_qty > 1e-6, np.clip(np.where(b_act_ts > 0.0, (float(now_ts) - b_act_ts) / 60.0, 0.0), 0.0, 2.0), -1.0).astype(np.float32)
        z_ag[98:110] = np.where(a_qty > 1e-6, np.clip(np.where(a_act_ts > 0.0, (float(now_ts) - a_act_ts) / 60.0, 0.0), 0.0, 2.0), -1.0).astype(np.float32)

    else:
        b_act_ts = np.array([float(s.get("act_ts", 0.0)) for s in trader.bid_slots], dtype=np.float64)
        a_act_ts = np.array([float(s.get("act_ts", 0.0)) for s in trader.ask_slots], dtype=np.float64)

    # Синхронизация живой FIFO-очереди слотов (qa / qa0) по чистому 10-уровневому стакану (1-в-1 с fused_order3_clean_tick.py):
    bp10_live = np.asarray(getattr(trader, "last_clean_bp_10", [b1] * 10), dtype=np.float32)[:10]
    ap10_live = np.asarray(getattr(trader, "last_clean_ap_10", [a1] * 10), dtype=np.float32)[:10]
    bq10_live = np.asarray(getattr(trader, "last_clean_bq_10", np.zeros(10, dtype=np.float32)), dtype=np.float32)[:10]
    aq10_live = np.asarray(getattr(trader, "last_clean_aq_10", np.zeros(10, dtype=np.float32)), dtype=np.float32)[:10]
    t_sz = float(getattr(trader, "exec_tick_size", trader.tick_size))
    fh_live = list(getattr(trader, "flow_hist_10s", []))
    fh_ts_live = list(getattr(trader, "flow_ts_hist_30s", []))
    rs_1s = max(10.0, float(sum(x[3] for x in fh_live[-10:])) / 10.0) if fh_live else 10.0
    rb_1s = max(10.0, float(getattr(trader, "last_buy_vol_10s", 100.0)) / 10.0)
    last_qa_step_ts = float(getattr(trader, "_last_qa_drain_ts", 0.0))
    if fh_ts_live:
        sv_since = float(sum(max(0.0, float(x[2])) for x in fh_ts_live if float(x[0]) > last_qa_step_ts + 1e-6)) if last_qa_step_ts > 0.0 else 0.0
        bv_since = float(sum(max(0.0, float(x[1])) for x in fh_ts_live if float(x[0]) > last_qa_step_ts + 1e-6)) if last_qa_step_ts > 0.0 else 0.0
        trader._last_qa_drain_ts = float(fh_ts_live[-1][0])
    elif fh_live and float(fh_live[-1][0]) > 1e9:
        sv_since = float(sum(max(0.0, float(x[3])) for x in fh_live if float(x[0]) > last_qa_step_ts + 1e-6)) if last_qa_step_ts > 0.0 else 0.0
        bv_since = float(sum(max(0.0, float(x[2])) for x in fh_live if float(x[0]) > last_qa_step_ts + 1e-6)) if last_qa_step_ts > 0.0 else 0.0
        trader._last_qa_drain_ts = float(fh_live[-1][0])
    else:
        sv_since = max(0.0, float(fh_live[-1][3])) if fh_live else 0.0
        bv_since = max(0.0, float(fh_live[-1][2])) if fh_live else 0.0

    b_qa_arr = np.zeros(12, dtype=np.float32)
    b_qa0_arr = np.zeros(12, dtype=np.float32)
    a_qa_arr = np.zeros(12, dtype=np.float32)
    a_qa0_arr = np.zeros(12, dtype=np.float32)
    for si in range(12):
        sb = trader.bid_slots[si]
        if sb.get("id") is not None and b_qty[si] > 1e-6:
            qa_cur = float(sb.get("qa", 0.0))
            qa0_cur = float(sb.get("qa0", qa_cur))
            if float(sb.get("acc_fill", 0.0)) > 1e-4:
                qa_cur = 0.0
            elif b_px[si] <= b1 + 0.1 * t_sz:
                if sv_since > 0.0 and b1 <= b_px[si] + 0.1 * t_sz:
                    above_bq = float(np.sum(bq10_live[bp10_live > (b_px[si] + 0.5 * t_sz)]))
                    qa_cur = max(0.0, qa_cur - max(0.0, sv_since - above_bq))
                m_b = np.abs(bp10_live - b_px[si]) < (0.45 * t_sz)
                vis_bq = float(np.sum(bq10_live[m_b])) if np.any(m_b) else 0.0
                qa_cur = min(qa_cur, vis_bq)
            sb["qa"] = qa_cur
            b_qa_arr[si], b_qa0_arr[si] = qa_cur, qa0_cur
        sa = trader.ask_slots[si]
        if sa.get("id") is not None and a_qty[si] > 1e-6:
            qa_cur = float(sa.get("qa", 0.0))
            qa0_cur = float(sa.get("qa0", qa_cur))
            if float(sa.get("acc_fill", 0.0)) > 1e-4:
                qa_cur = 0.0
            elif a_px[si] >= a1 - 0.1 * t_sz:
                if bv_since > 0.0 and a1 >= a_px[si] - 0.1 * t_sz:
                    below_aq = float(np.sum(aq10_live[ap10_live < (a_px[si] - 0.5 * t_sz)]))
                    qa_cur = max(0.0, qa_cur - max(0.0, bv_since - below_aq))
                m_a = np.abs(ap10_live - a_px[si]) < (0.45 * t_sz)
                vis_aq = float(np.sum(aq10_live[m_a])) if np.any(m_a) else 0.0
                qa_cur = min(qa_cur, vis_aq)
            sa["qa"] = qa_cur
            a_qa_arr[si], a_qa0_arr[si] = qa_cur, qa0_cur

    plan = trader.order3_engine.forward_tick(
        z_mkt_39d=z_mkt,
        z_ag_110d=z_ag,
        b1=b1,
        a1=a1,
        budget=tot_eq,
        pos_qty=core_pos_qty,
        cash=core_cash_usd,
        bid_px_12=b_px,
        bid_qty_12=b_qty,
        ask_px_12=a_px,
        ask_qty_12=a_qty,
        tick_sz=t_sz,
        maker_fee=0.0010,
        trader_entry=float(trader.avg_entry),
        bid_act_12=b_act_ts,
        ask_act_12=a_act_ts,
        now_ts=now_ts,
        bid_qa_12=b_qa_arr,
        bid_qa0_12=b_qa0_arr,
        ask_qa_12=a_qa_arr,
        ask_qa0_12=a_qa0_arr,
        bp_10=bp10_live,
        bq_10=bq10_live,
        ap_10=ap10_live,
        aq_10=aq10_live,
        roll_sell_1s=rs_1s,
        roll_buy_1s=rb_1s,
        hold_sec=float(getattr(trader, "hold_sec", 0.0)),
        min_buy_px=float(getattr(trader, "tr_low_px", getattr(trader, "min_buy_px", 0.0))),
        low_tranche_qty=float(getattr(trader, "tr_low_qty", getattr(trader, "low_tranche_qty", 0.0))),
        last_sell_px=float(getattr(trader, "last_exit_price", getattr(trader, "last_sell_px", 0.0))),
        last_sell_age_s=(now_ts - float(getattr(trader, "last_exit_ts", getattr(trader, "last_sell_ts", 0.0)))) if float(getattr(trader, "last_exit_ts", getattr(trader, "last_sell_ts", 0.0))) > 0.0 else 99999.0,
    )

    # Посекундная запись того, что реально видела нейросеть на сервере (94D рынок + 110D агент + режимы/экспозиция):
    # позволяет прогонять симулятор на ровно тех входах, что были в бою, и отделить расхождение признаков от остального.
    try:
        import struct as _st
        obs_f = getattr(trader, "_o3_obs_log_f", None)
        if obs_f is None:
            obs_p = BASE_DIR / "data" / "logs" / "order3_live_obs.bin"
            obs_p.parent.mkdir(parents=True, exist_ok=True)
            obs_f = open(obs_p, "ab", buffering=1 << 16)
            trader._o3_obs_log_f = obs_f
        g_m = np.asarray(plan.get("g_mode", np.zeros(K_MODES_ORDER3)), dtype=np.float32).reshape(-1)[:K_MODES_ORDER3]
        rec_v = np.concatenate([
            np.asarray(z_mkt, dtype=np.float32).reshape(-1)[:MKT_DIM_ORDER3],
            np.asarray(z_ag, dtype=np.float32).reshape(-1)[:AG_DIM_ORDER3],
            np.pad(g_m, (0, K_MODES_ORDER3 - len(g_m))),
            np.array([float(plan.get("exp_bid_frac", 0.0)), float(trader.order3_engine.api_tokens), core_pos_qty, core_cash_usd, b1, a1], dtype=np.float32),
        ])
        obs_f.write(_st.pack("<d", float(now_ts)) + rec_v.tobytes())
    except Exception:
        pass

    p_prec = int(getattr(trader, "price_precision", 4))
    a_prec = int(getattr(trader, "amount_precision", 4))
    min_amt = float(getattr(trader, "min_order_amount", 2.0))

    u_taker = float(plan.get("u_taker", 0.0))
    u_taker_buy = float(plan.get("u_taker_buy", 0.0))
    max_slip_pct = float(plan.get("max_slip_pct", 0.02))
    renorm_b = float(plan.get("renorm_blend", 1.0))

    # 1B. Импульсный Taker-Buy вентиль на старте волны (1-в-1 с fused_order3_clean_tick.py):
    if u_taker_buy > 1e-4 and u_taker <= 1e-4 and trader.order3_engine.api_tokens >= 1.0:
        res_b_pre = sum(float(s.get("qty", 0.0)) * float(s.get("px", 0.0)) * 1.001 for s in trader.bid_slots if s.get("id") is not None)
        free_c_tb = max(0.0, min(core_cash_usd * 0.996 - res_b_pre, float(trader.ex_usdt_free)))
        rem_e_tb = max(0.0, tot_eq * 0.996 * float(plan["exp_bid_frac"]) - core_pos_qty * b1 - res_b_pre)
        tb_usd = min(free_c_tb, rem_e_tb) * u_taker_buy
        lim_buy_px = round(math.ceil((a1 * (1.0 + min(0.03, max_slip_pct))) / t_sz) * t_sz, p_prec)
        buy_q_tb = math.floor((tb_usd / max(1e-6, lim_buy_px * 1.002)) * 10000.0) / 10000.0
        if buy_q_tb >= min_amt:
            try:
                res_tb = trader.client.place_limit_order(trader.market, "buy", buy_q_tb, lim_buy_px, price_precision=p_prec, amount_precision=a_prec, min_amount=min_amt)
                trader.order3_engine.api_tokens = max(0.0, trader.order3_engine.api_tokens - 1.0)
                if res_tb and res_tb.get("id") is not None:
                    free_sb = next((si for si in range(12) if trader.bid_slots[si].get("id") is None), 0)
                    trader.bid_slots[free_sb] = {"slot": free_sb, "id": res_tb.get("id"), "px": float(res_tb.get("price", lim_buy_px)), "qty": float(res_tb.get("origin_amount", buy_q_tb)), "act_ts": now_ts, "acc_fill": 0.0}
                    print(f"  🚀 [ENDOGENOUS WAVE TAKER BUY ({u_taker_buy:.0%})] id={res_tb.get('id')} | {buy_q_tb:.4f} PRL @ <=${lim_buy_px:.{p_prec}f}")
                trader._sync_24slot_orders(b1, count_hold=False)
                trader._save_wallet()
            except Exception as e_tb:
                print(f"  ⚠️ [ENDOGENOUS TAKER BUY WARN]: {e_tb}")
            return

    # 1. Эндогенный Taker-вентиль БЕЗ карательного сноса обеспеченных Ask-слотов при частичном хеджировании:
    if (core_pos_qty * u_taker) >= min_amt and trader.order3_engine.api_tokens >= 1.0:
        raw_sq = core_pos_qty * u_taker
        sell_q = core_pos_qty if (core_pos_qty - raw_sq) < min_amt else raw_sq
        rem_pos_est = max(0.0, core_pos_qty - sell_q)
        cum_aq = 0.0
        drop_ask_oids = []
        drop_ask_slots = []
        for s in range(12):
            if trader.ask_slots[s].get("id") is not None:
                sq_s = float(trader.ask_slots[s].get("qty", 0.0))
                cum_aq += sq_s
                keep_s = (rem_pos_est >= min_amt) and (cum_aq <= rem_pos_est + 1e-5) and (sq_s >= min_amt)
                if not keep_s:
                    drop_ask_oids.append(trader.ask_slots[s]["id"])
                    drop_ask_slots.append(s)
        if drop_ask_oids:
            n_open_all_a = sum(1 for s in trader.ask_slots if s.get("id") is not None)
            if len(drop_ask_oids) >= 2 and len(drop_ask_oids) == n_open_all_a and can_info.get("canary_ask_oid") is None:
                try:
                    raw_all_a = trader.client.cancel_all_orders(trader.market, side="sell")
                    c_m = {o.get("id"): o for o in (raw_all_a if isinstance(raw_all_a, list) else []) if isinstance(o, dict) and o.get("id") is not None}
                    trader.order3_engine.api_tokens = max(0.0, trader.order3_engine.api_tokens - 1.0)
                except Exception:
                    raw_c = list(trader._io_pool.map(trader._safe_cancel_oid, drop_ask_oids))
                    c_m = {oid: rc for oid, rc in zip(drop_ask_oids, raw_c) if isinstance(rc, dict)}
                    trader.order3_engine.api_tokens = max(0.0, trader.order3_engine.api_tokens - float(len(drop_ask_oids)))
            else:
                raw_c = list(trader._io_pool.map(trader._safe_cancel_oid, drop_ask_oids))
                c_m = {oid: rc for oid, rc in zip(drop_ask_oids, raw_c) if isinstance(rc, dict)}
                trader.order3_engine.api_tokens = max(0.0, trader.order3_engine.api_tokens - float(len(drop_ask_oids)))
            trader._sync_24slot_orders(b1, count_hold=False, pre_fetched_orders=c_m)
            for s in drop_ask_slots:
                if trader.ask_slots[s].get("id") in drop_ask_oids:
                    trader.ask_slots[s] = {"slot": s, "id": None, "px": 0.0, "qty": 0.0, "act_ts": 0.0, "acc_fill": 0.0}
        sell_q = math.floor(min(sell_q, float(getattr(trader, "ex_coin_free", trader.pos_qty)) or float(trader.pos_qty)) * 10000.0) / 10000.0
        if sell_q >= min_amt:
            lim_cross_px = round(max(t_sz, math.floor((b1 * (1.0 - max_slip_pct)) / t_sz) * t_sz), p_prec)
            try:
                res_t = trader.client.place_limit_order(trader.market, "sell", sell_q, lim_cross_px, price_precision=p_prec, amount_precision=a_prec, min_amount=min_amt)
                trader.order3_engine.api_tokens = max(0.0, trader.order3_engine.api_tokens - 1.0)
                if res_t and res_t.get("id") is not None:
                    free_s = next((si for si in range(12) if trader.ask_slots[si].get("id") is None), 0)
                    trader.ask_slots[free_s] = {"slot": free_s, "id": res_t.get("id"), "px": float(res_t.get("price", lim_cross_px)), "qty": float(res_t.get("origin_amount", sell_q)), "act_ts": now_ts, "acc_fill": 0.0}
                    print(f"  ⚡ [ENDOGENOUS TAKER EXIT ({u_taker:.0%})] id={res_t.get('id')} | {sell_q:.4f} PRL @ >=${lim_cross_px:.{p_prec}f}")
                trader._sync_24slot_orders(b1, count_hold=False)
                trader._save_wallet()
            except Exception as e_tk:
                print(f"  ⚠️ [ENDOGENOUS TAKER WARN]: {e_tk}")
            return

    # 2. Ранжированное по срочности снятие ордеров (1-в-1 с fused_order3_clean_tick.py):
    to_cnl_b, to_cnl_a = [], []
    cand_cb = []
    for s in range(12):
        if trader.bid_slots[s].get("id") is not None:
            cur_p = float(trader.bid_slots[s].get("px", 0.0))
            crossed_ask = cur_p >= (a1 - 0.1 * t_sz)
            if crossed_ask or bool(plan["g_cnl_b"][s]):
                prio = float(plan["cnl_logit_b"][s]) + (100.0 if crossed_ask else 0.0)
                cand_cb.append((prio, s, trader.bid_slots[s]["id"], crossed_ask))
    cand_cb.sort(key=lambda x: x[0], reverse=True)
    for _, s, oid, crossed_ask in cand_cb:
        if trader.order3_engine.api_tokens >= 1.0:
            to_cnl_b.append((s, oid, crossed_ask))
            trader.order3_engine.api_tokens -= 1.0

    hp_now = core_pos_qty >= min_amt
    cand_ca = []
    for s in range(12):
        if trader.ask_slots[s].get("id") is not None:
            cur_p = float(trader.ask_slots[s].get("px", 0.0))
            crossed_bid = cur_p <= (b1 + 0.1 * t_sz)
            if (not hp_now) or crossed_bid or bool(plan["g_cnl_a"][s]):
                prio = float(plan["cnl_logit_a"][s]) + (100.0 if (crossed_bid or not hp_now) else 0.0)
                cand_ca.append((prio, s, trader.ask_slots[s]["id"], crossed_bid or (not hp_now)))
    cand_ca.sort(key=lambda x: x[0], reverse=True)
    for _, s, oid, is_cr in cand_ca:
        if (not hp_now) or trader.order3_engine.api_tokens >= 1.0:
            to_cnl_a.append((s, oid, is_cr))
            if hp_now:
                trader.order3_engine.api_tokens -= 1.0

    if to_cnl_b or to_cnl_a:
        n_open_b = sum(1 for s in trader.bid_slots if s.get("id") is not None)
        n_open_a = sum(1 for s in trader.ask_slots if s.get("id") is not None)
        bulk_b = (len(to_cnl_b) >= 2) and (len(to_cnl_b) == n_open_b) and (can_info.get("canary_bid_oid") is None)
        bulk_a = (len(to_cnl_a) >= 2) and (len(to_cnl_a) == n_open_a) and (can_info.get("canary_ask_oid") is None)
        c_map = {}
        indiv_oids = []
        bulk_sides = []
        if bulk_b:
            bulk_sides.append(("buy", [x[1] for x in to_cnl_b]))
            trader.order3_engine.api_tokens = min(LIVE_TOKEN_BUCKET_CAP, trader.order3_engine.api_tokens + float(len(to_cnl_b) - 1))
        else:
            indiv_oids.extend([x[1] for x in to_cnl_b])
        if bulk_a:
            bulk_sides.append(("sell", [x[1] for x in to_cnl_a]))
            if hp_now:
                trader.order3_engine.api_tokens = min(LIVE_TOKEN_BUCKET_CAP, trader.order3_engine.api_tokens + float(len(to_cnl_a) - 1))
        else:
            indiv_oids.extend([x[1] for x in to_cnl_a])

        def _exec_cancel_op(op):
            kind, arg = op
            if kind == "bulk":
                side_s, oids_s = arg
                try:
                    res_b = trader.client.cancel_all_orders(trader.market, side=side_s)
                    return ("bulk", oids_s, res_b)
                except Exception:
                    return ("fallback", oids_s, [trader._safe_cancel_oid(x) for x in oids_s])
            return ("single", arg, trader._safe_cancel_oid(arg))

        cancel_ops = [("bulk", bs) for bs in bulk_sides] + [("single", oid) for oid in indiv_oids]
        for r_kind, r_key, r_val in trader._io_pool.map(_exec_cancel_op, cancel_ops):
            if r_kind == "single" and isinstance(r_val, dict):
                c_map[r_key] = r_val
            elif r_kind == "bulk":
                if isinstance(r_val, list):
                    for item_o in r_val:
                        if isinstance(item_o, dict) and item_o.get("id") is not None:
                            c_map[item_o["id"]] = item_o
                for oid_b in r_key:
                    c_map.setdefault(oid_b, {"id": oid_b, "state": "cancel", "filled_amount": float(next((sl.get("acc_fill", 0.0) for sl in (trader.bid_slots + trader.ask_slots) if sl.get("id") == oid_b), 0.0))})
            elif r_kind == "fallback":
                for oid_f, rc_f in zip(r_key, r_val):
                    if isinstance(rc_f, dict):
                        c_map[oid_f] = rc_f

        # Peatio v2 асинхронная очередь отмен: если cancel вернул state="wait", даём движку 120 мс и проверяем исчезновение из open_orders!
        has_wait_cnl = any(isinstance(v, dict) and str(v.get("state", "")).lower() == "wait" for v in c_map.values())
        if has_wait_cnl:
            time.sleep(0.12)
            try:
                still_open_ids = {o_it.get("id") for o_it in (trader.client.get_open_orders(trader.market) or []) if isinstance(o_it, dict)}
                for oid_w, info_w in list(c_map.items()):
                    if isinstance(info_w, dict) and str(info_w.get("state", "")).lower() == "wait" and oid_w not in still_open_ids:
                        info_w["state"] = "cancel"
            except Exception:
                pass

        need_fill_sync = False

        for s, oid, is_cross in to_cnl_b:
            c_info = c_map.get(oid)
            if c_info is None:
                try:
                    c_info = trader.client.get_order(oid)
                    if isinstance(c_info, dict):
                        c_map[oid] = c_info
                except Exception:
                    c_info = None
            if isinstance(c_info, dict):
                st_c = str(c_info.get("state", "")).lower()
                prev_acc = float(trader.bid_slots[s].get("acc_fill", 0.0))
                if float(c_info.get("filled_amount", 0.0)) - prev_acc > 1e-4:
                    need_fill_sync = True
                elif st_c in ("cancel", "done", ""):
                    s_px = float(trader.bid_slots[s].get("px", 0.0))
                    trader.ex_usdt_free += float(trader.bid_slots[s].get("qty", 0.0)) * s_px
                    trader.bid_slots[s] = {"slot": s, "id": None, "px": 0.0, "qty": 0.0, "act_ts": 0.0, "acc_fill": 0.0}
                    print(f"  ✖️ [NEURAL CANCEL BID #{s:02d} ({'crossed' if is_cross else 'reg'})] id={oid} | t={_msk_ms()}")

        for s, oid, is_cross in to_cnl_a:
            c_info = c_map.get(oid)
            if c_info is None:
                try:
                    c_info = trader.client.get_order(oid)
                    if isinstance(c_info, dict):
                        c_map[oid] = c_info
                except Exception:
                    c_info = None
            if isinstance(c_info, dict):
                st_c = str(c_info.get("state", "")).lower()
                prev_acc = float(trader.ask_slots[s].get("acc_fill", 0.0))
                if float(c_info.get("filled_amount", 0.0)) - prev_acc > 1e-4:
                    need_fill_sync = True
                elif st_c in ("cancel", "done", ""):
                    trader.ex_coin_free = float(getattr(trader, "ex_coin_free", 0.0)) + float(trader.ask_slots[s].get("qty", 0.0))
                    trader.ask_slots[s] = {"slot": s, "id": None, "px": 0.0, "qty": 0.0, "act_ts": 0.0, "acc_fill": 0.0}
                    print(f"  ✖️ [NEURAL CANCEL ASK #{s:02d} ({'crossed' if is_cross else 'reg'})] id={oid} | t={_msk_ms()}")

        if need_fill_sync:
            trader._sync_24slot_orders(b1, count_hold=False, pre_fetched_orders=c_map)

    # 3. Постановка Bid-слотов 1-в-1 с fused_order3_clean_tick.py (сортировка по pi_bid, шлюз g_plc_b):
    # Важно: Peatio v2 (SafeTrade) блокирует под лимитный BUY qty * px * (1 + taker_fee = 1.002), поэтому резервируем 1.0025 + буфер 0.990 от ex_usdt_free, чтобы исключить HTTP 422 на дальнем слоте #11!
    exp_b = float(plan["exp_bid_frac"])
    res_b_usd = sum(float(s.get("qty", 0.0)) * float(s.get("px", 0.0)) * 1.002 for s in trader.bid_slots if s.get("id") is not None)
    ex_free_net = max(0.0, float(trader.ex_usdt_free) - (can_cash_res if can_pos_q < 1.95 and can_info.get("canary_bid_oid") is None else 0.0)) * 0.994
    free_cash_b = max(0.0, min(core_cash_usd * 0.992 - res_b_usd, ex_free_net))
    rem_exp_b = max(0.0, tot_eq * 0.990 * exp_b - core_pos_qty * b1 - res_b_usd)
    avail_b_usd = min(free_cash_b, rem_exp_b)

    cand_b_slots = [
        s for s in sorted(range(12), key=lambda i: float(plan["pi_bid"][i]), reverse=True)
        if trader.bid_slots[s].get("id") is None and bool(plan["g_plc_b"][s]) and float(plan["pi_bid"][s]) > 1e-4 and avail_b_usd >= 12.0 and (avail_b_usd / max(1e-6, float(plan["t_bid_px"][s]) * 1.0025)) >= min_amt
    ]
    sel_b = []
    for s in cand_b_slots:
        if trader.order3_engine.api_tokens >= 1.0:
            sel_b.append(s)
            trader.order3_engine.api_tokens -= 1.0

    # "Легко в бою": транспортный 2-тиковый зазор от встречного BBO при широком спреде (>=3 тиков) защищает пассивный Maker от случайного Taker-перехлёста за 206 мс полёта HTTP!
    flight_guard_ticks = 2.0 if (a1 - b1) >= 2.9 * t_sz else 1.0
    max_safe_bid = max(t_sz, a1 - flight_guard_ticks * t_sz)
    min_safe_ask = b1 + flight_guard_ticks * t_sz

    sum_pi_b = sum(float(plan["pi_bid"][s]) + 1e-5 for s in sel_b)
    b_tasks = []
    rem_batch_usd = ex_free_net
    for s in sel_b:
        px_s = round(min(max_safe_bid, float(plan["t_bid_px"][s])), p_prec)
        full_sh_b = (float(plan["pi_bid"][s]) + 1e-5) / max(1e-6, sum_pi_b)
        raw_sh_b = min(float(plan["pi_bid"][s]), full_sh_b)
        share_s = renorm_b * full_sh_b + (1.0 - renorm_b) * raw_sh_b
        alloc_s_usd = min(avail_b_usd * share_s * 0.998, rem_batch_usd)
        raw_q_b = alloc_s_usd / max(1e-6, px_s * 1.0025)
        if plan.get("is_l111", False):
            raw_q_b = min(raw_q_b, 1.15 * float(plan["q_target_b"][s]))
        q_s = math.floor(raw_q_b * 10000.0) / 10000.0
        if q_s >= min_amt and px_s > 0 and (q_s * px_s) >= 12.0:
            b_tasks.append((s, q_s, px_s))
            rem_batch_usd = max(0.0, rem_batch_usd - q_s * px_s * 1.0025)
        else:
            trader.order3_engine.api_tokens = min(LIVE_TOKEN_BUCKET_CAP, trader.order3_engine.api_tokens + 1.0)

    # 4. Постановка Ask-слотов 1-в-1 с fused_order3_clean_tick.py (эндогенный резерв renorm_blend):
    res_a_qty = sum(float(s.get("qty", 0.0)) for s in trader.ask_slots if s.get("id") is not None)
    ask_act_f = float(plan.get("ask_act_frac", 1.0))
    avail_a_qty = max(0.0, min(core_pos_qty * ask_act_f - res_a_qty, float(getattr(trader, "ex_coin_free", core_pos_qty))))

    cand_a_slots = [
        s for s in sorted(range(12), key=lambda i: float(plan["pi_ask"][i]), reverse=True)
        if core_pos_qty >= min_amt and avail_a_qty >= min_amt and trader.ask_slots[s].get("id") is None and bool(plan["g_plc_a"][s]) and float(plan["pi_ask"][s]) > 1e-4
    ]
    sel_a = []
    for s in cand_a_slots:
        if trader.order3_engine.api_tokens >= 1.0:
            sel_a.append(s)
            trader.order3_engine.api_tokens -= 1.0

    sum_pi_a = sum(float(plan["pi_ask"][s]) + 1e-5 for s in sel_a)
    a_tasks = []
    for s in sel_a:
        px_s = round(max(min_safe_ask, float(plan["t_ask_px"][s])), p_prec)
        full_sh_a = (float(plan["pi_ask"][s]) + 1e-5) / max(1e-6, sum_pi_a)
        raw_sh_a = min(float(plan["pi_ask"][s]), full_sh_a)
        share_a = renorm_b * full_sh_a + (1.0 - renorm_b) * raw_sh_a
        raw_q_a = avail_a_qty * share_a
        if plan.get("is_l111", False):
            raw_q_a = min(raw_q_a, 1.15 * float(plan["q_target_a"][s]))
        q_s = math.floor(raw_q_a * 10000.0) / 10000.0
        if q_s >= min_amt:
            a_tasks.append((s, q_s, px_s))
        else:
            trader.order3_engine.api_tokens = min(LIVE_TOKEN_BUCKET_CAP, trader.order3_engine.api_tokens + 1.0)

    # 5. Единый параллельный сетевой залп Buy + Sell в 6 потоков (USDT и PRL независимы — 1 RTT вместо 2!):
    trader.order3_engine.maybe_save_runtime_state(now_ts)
    m_idx = int(np.argmax(plan["g_mode"]))
    m_prob = float(plan["g_mode"][m_idx])
    k_tag = str(plan.get("kern_top_tag", ""))
    k_sfx = f" | {k_tag}" if k_tag else ""
    joint_tasks = [("buy", s, q_s, px_s) for s, q_s, px_s in b_tasks] + [("sell", s, q_s, px_s) for s, q_s, px_s in a_tasks]
    if joint_tasks:
        joint_res = list(
            trader._io_pool.map(lambda it: (it[0], *trader._place_slot_order(it[0], it[1], it[2], it[3])), joint_tasks)
        )
        for side_s, s, res_o, q_req, p_req in joint_res:
            if res_o and res_o.get("id") is not None:
                oid_n = res_o.get("id")
                q_act = float(res_o.get("origin_amount", q_req))
                p_act = float(res_o.get("price", p_req))
                if side_s == "buy":
                    init_qa_b = 0.0 if p_act > (b1 + 0.1 * t_sz) else float(plan["t_vis_bq"][s])
                    trader.ex_usdt_free = max(0.0, trader.ex_usdt_free - q_act * p_act * 1.001)
                    trader.bid_slots[s] = {"slot": s, "id": oid_n, "px": p_act, "qty": q_act, "act_ts": now_ts, "acc_fill": 0.0, "qa": init_qa_b, "qa0": init_qa_b}
                    print(f"  📥 [NEURAL PLACE BID #{s:02d}] id={oid_n} | {q_act:.4f} PRL @ ${p_act:.{p_prec}f} (Mode#{m_idx}={m_prob:.0%}{k_sfx} | E={exp_b:.0%}) | t={_msk_ms()}")
                else:
                    init_qa_a = 0.0 if p_act < (a1 - 0.1 * t_sz) else float(plan["t_vis_aq"][s])
                    trader.ex_coin_free = max(0.0, float(getattr(trader, "ex_coin_free", 0.0)) - q_act)
                    trader.ask_slots[s] = {"slot": s, "id": oid_n, "px": p_act, "qty": q_act, "act_ts": now_ts, "acc_fill": 0.0, "qa": init_qa_a, "qa0": init_qa_a}
                    print(f"  📤 [NEURAL PLACE ASK #{s:02d}] id={oid_n} | {q_act:.4f} PRL @ ${p_act:.{p_prec}f} (Mode#{m_idx}={m_prob:.0%}{k_sfx}) | t={_msk_ms()}")

    if b_tasks or a_tasks or to_cnl_b or to_cnl_a:
        trader._save_wallet()
