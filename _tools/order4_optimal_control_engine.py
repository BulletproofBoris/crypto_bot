#!/usr/bin/env python3
"""
_tools/order4_optimal_control_engine.py
================================================================================
Order-4 Dual-Engine Direct Optimal Control (V0 Arb Sniper + V1..V5 Shock-Wick)

Два взаимодополняющих контура на 6 изолированных суб-хранилищах:
  1. V0 (22%) — Cross-Venue Arbitrage Step-In Sniper:
       • Включается строго при сильном опережении внешних бирж `cross_sig >= lead_v0_min`
         (`0.70*lead_mid + 0.30*bo_basis`) и положительном прогнозе 15м;
       • Шагает внутрь спреда (+1 тик при спреде >= 2.5 тика) с 0 очередью;
       • Выходит по короткому тейку или по пассивному scratch (a1) при исчезновении перекоса.
  2. V1..V5 (78%) — Shock-Wick & L500 Wall Traps:
       • Привязка к скользящему якорю `min(b1, ema_5m)` (медленный тренд плавно тянет биды вниз
         без токсичных филлов, а резкие 5м-проколы выкупаются +1 тик перед плитами L500);
       • Time-Decayed Bounce Exit + Profit Bank: при затягивании позиции плавно сдвигает цель
         к локальному отскоку `max(a1, ema_5m * (1 + bounce_exit_pct))`.
================================================================================
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda fn: fn

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / "data" / "cache"
SUBCENT_START = 3016277
N_VAULTS = 6


@dataclass
class Order4Params:
    shares: tuple[float, ...] = (0.3167, 0.1368, 0.1485, 0.1422, 0.1333, 0.1225)
    drops: tuple[float, ...] = (0.0, 0.01226, 0.01865, 0.02718, 0.0389, 0.05542)
    tp_mins: tuple[float, ...] = (0.00588, 0.00761, 0.01065, 0.01522, 0.0213, 0.02942)
    veto_crash: tuple[float, ...] = (0.040, 0.100, 0.130, 0.160, 0.200, 0.990)
    hyst_bids: tuple[float, ...] = (0.0002, 0.0025, 0.0025, 0.0028, 0.0032, 0.0040)
    hyst_ask: float = 0.0025
    min_quote_age_s: int = 75
    tau_ema_s: float = 279.2
    lead_v0_min: float = 0.2191
    ret_v0_min: float = 0.0
    wave_gain: float = 0.243
    bounce_exit_pct: float = 0.00135
    stale_hold_sec: int = 5311
    recycle_profit_share: float = 0.50
    enable_t2_widespr: int = 1
    wide_spr_min: float = 0.00545
    wide_imb_min: float = 0.14
    wide_cross_min: float = 0.035
    wide_tp: float = 0.00429
    enable_q1_overheat_veto: int = 1
    overheat_veto_v0: float = 0.64
    enable_q2_overheat_scratch: int = 1
    overheat_scratch_v0: float = 0.68
    ask_undercut_frac: float = 0.16
    enable_calm_turbo: int = 0
    ct_edge_min: float = 0.64205
    ct_fill_min: float = 0.44977
    ct_qprog_lock: float = 0.18603
    ct_qsurv_lock: float = 0.27035
    ct_lock_mult: float = 2.06325
    ct_min_age_v0: int = 30
    ct_min_age_deep: int = 173
    ct_v0_crash_max: float = 0.04875
    ct_calm_crash_max: float = 0.02688
    ct_v1_calm_drop_bp: float = 25.61528
    ct_v0_calm_tp_bp: float = 50.12331
    ct_hyst_mult: float = 1.80943
    ct_tp_mult: float = 0.89922
    enable_order8_trinity: int = 0
    o6_cfg26: tuple[float, ...] = (
        0.3167, 0.1368, 0.1485, 0.64205, 0.44977, 0.18603, 0.27035, 2.06325, 30.0, 173.0,
        0.04875, 0.02688, 25.61528, 50.12331, 1.80943, 0.89922, 1.0, 0.0, 1.0, 0.0,
        0.99, 0.0, 0.99, 0.99, 0.015, 0.0,
    )
    o7_cfg26: tuple[float, ...] = (
        0.32755, 0.14583, 0.15184, 0.1941, 0.36572, 0.16968, 0.39445, 2.13385, 37.81957, 241.42908,
        0.065, 0.02387, 20.31298, 32.67699, 1.83719, 0.87134, 0.82924, 0.07398, 0.83937, 20.29346,
        0.72731, 0.55425, 0.61613, 0.53823, 0.02176, 0.00103,
    )
    bull_cfg10: tuple[float, ...] = (1.0, 0.012, 0.24, 1.12, 0.35, 0.38, 0.42, 0.65, 0.42, 1.0)
    enable_order9_sovereign: int = 0
    en_soft_regime: int = 0
    en_vault_pool: int = 0
    pool_v2_frac: float = 0.35
    en_smart_ask: int = 0
    tcn_weight: float = 0.0
    enable_order10_apex: int = 0
    evseq_weight: float = 0.0
    en_subtranche_v0: int = 0
    en_slow_bleed: int = 0
    en_queue_ev: int = 0
    # cfg16:
    #   [0] w0a, [1] w0b, [2] sub_drop_b_bp, [3] sub_drop_c_bp,
    #   [4] sub_phase_cd_s, [5] sub_cr_max, [6] sub_knf_max, [7] sub_dip_min,
    #   [8] bleed_ret2h_th, [9] bleed_ema_th, [10] bleed_q50_th,
    #   [11] bleed_v0_drop_bp, [12] bleed_dip_min, [13] bleed_hyst_mult, [14] bleed_tp_mult,
    #   [15] qev_alpha
    # + qev_escape_mult stored отдельно (или через apex_cfg17):
    apex_cfg17: tuple[float, ...] = (
        0.42, 0.32, 16.0, 36.0, 35.0, 0.032, 0.36, 0.35,
        0.012, 0.0025, 0.0010, 22.0, 0.32, 1.85, 0.80,
        2.8, 3.2,
    )


@njit(nogil=True)
def _interp_l500_bid_ahead(l5_row: np.ndarray, drop_frac: float, bq1: float) -> float:
    if drop_frac <= 0.00005:
        return bq1
    knots_x = np.array([0.0, 0.005, 0.01, 0.02, 0.03, 0.04, 0.06, 0.10], dtype=np.float64)
    knots_y = np.empty(8, dtype=np.float64)
    knots_y[0] = bq1
    for i in range(7):
        knots_y[i + 1] = max(knots_y[i], float(l5_row[i]))
    if drop_frac >= 0.10:
        return knots_y[7] * (drop_frac / 0.10)
    for i in range(7):
        if drop_frac <= knots_x[i + 1]:
            w = (drop_frac - knots_x[i]) / (knots_x[i + 1] - knots_x[i])
            return knots_y[i] + w * (knots_y[i + 1] - knots_y[i])
    return knots_y[7]


@njit(nogil=True)
def compute_vault6_step(
    t_sec: int,
    b1: float,
    a1: float,
    ema_5m: float,
    pred_row: np.ndarray,
    l5_row: np.ndarray,
    cross_sig: float,
    v_cash: np.ndarray,
    v_pos: np.ndarray,
    v_avg: np.ndarray,
    v_entry_t: np.ndarray,
    profit_bank: float,
    maker_fee: float,
    tick_size: float,
    drops: np.ndarray,
    tp_mins: np.ndarray,
    veto_crash: np.ndarray,
    lead_v0_min: float,
    ret_v0_min: float,
    wave_gain: float,
    bounce_exit_pct: float,
    stale_hold_sec: int,
    recycle_share: float,
    imb_top5: float = 0.0,
    en_t2: int = 1,
    wide_spr_min: float = 0.00545,
    wide_imb_min: float = 0.14,
    wide_cross_min: float = 0.035,
    wide_tp: float = 0.00429,
    en_q1: int = 1,
    overheat_veto_v0: float = 0.64,
    en_q2: int = 1,
    overheat_scratch_v0: float = 0.68,
    ask_undercut_frac: float = 0.16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Чистый детерминированный 1-тиковый решатель Order-4 v2 Dual-Engine (Sim == Live 0.00e+00!).
    Возвращает (t_bid_px[6], t_bid_q[6], hard_veto[6], t_ask_px[6], t_ask_q[6]).
    """
    tb_px = np.zeros(N_VAULTS, dtype=np.float64)
    tb_q = np.zeros(N_VAULTS, dtype=np.float64)
    hard_veto = np.zeros(N_VAULTS, dtype=np.int8)
    ta_px = np.zeros(N_VAULTS, dtype=np.float64)
    ta_q = np.zeros(N_VAULTS, dtype=np.float64)
    if b1 <= 1e-4 or a1 <= 1e-4:
        return tb_px, tb_q, hard_veto, ta_px, ta_q

    mid = 0.5 * (b1 + a1)
    spr_rel = (a1 - b1) / mid
    spr_room = max(0.0, a1 - b1 - tick_size)
    crash_p = float(pred_row[23])
    p_bas_rev = float(pred_row[25]) if len(pred_row) > 25 else 0.0
    e_ret_15m = 0.25 * float(pred_row[7]) + 0.50 * float(pred_row[8]) + 0.25 * float(pred_row[9])
    e_ret_60m = 0.25 * float(pred_row[16]) + 0.50 * float(pred_row[17]) + 0.25 * float(pred_row[18])

    ww_px = float(l5_row[12])
    ww_q = float(l5_row[13])
    subsidy_avail = max(0.0, profit_bank * recycle_share)

    for v in range(N_VAULTS):
        # --- 1. ПРОДАЖА (ASK) ---
        if v_pos[v] >= 2.0:
            age_p = t_sec - int(v_entry_t[v])
            if v == 0:
                tp0 = wide_tp if (en_t2 == 1 and spr_rel >= wide_spr_min * 0.85 and cross_sig < lead_v0_min) else tp_mins[0]
                if (age_p > 240 and cross_sig < -0.02) or (en_q2 == 1 and age_p > 90 and p_bas_rev >= overheat_scratch_v0):
                    req_tp = a1
                else:
                    req_tp = v_avg[0] * (1.0 + 2.0 * maker_fee + tp0)
            else:
                wave_add = max(0.0, wave_gain * e_ret_60m)
                base_tp = v_avg[v] * (1.0 + 2.0 * maker_fee + tp_mins[v] + wave_add)
                bounce_px = max(a1, ema_5m * (1.0 + bounce_exit_pct))
                if age_p < stale_hold_sec:
                    req_tp = base_tp
                elif age_p < int(2.33 * stale_hold_sec):
                    w_dec = float(age_p - stale_hold_sec) / max(1.0, 1.33 * float(stale_hold_sec))
                    soft_tp = v_avg[v] * (1.0 + 2.0 * maker_fee + 0.40 * tp_mins[v])
                    req_tp = (1.0 - w_dec) * soft_tp + w_dec * bounce_px
                else:
                    req_tp = bounce_px

                if age_p >= stale_hold_sec and subsidy_avail > 0.25 and a1 < req_tp:
                    sub_floor = (v_avg[v] * (1.0 + 2.0 * maker_fee)) - (subsidy_avail / v_pos[v])
                    req_tp = min(req_tp, max(bounce_px, sub_floor))

            raw_a = max(a1 - ask_undercut_frac * spr_room, req_tp)
            px_a = max(b1 + tick_size, math.ceil(raw_a / tick_size - 1e-9) * tick_size)
            ta_px[v] = px_a
            ta_q[v] = math.floor(v_pos[v] * 10000.0) / 10000.0

        # --- 2. ЗАЩИТА И ПОКУПКА (BID) + T2 Wide-Spread + Q1 Peak-Basis Veto ---
        overheat_v0 = (en_q1 == 1) and (p_bas_rev >= overheat_veto_v0)
        is_widespr_ok = (en_t2 == 1) and (spr_rel >= wide_spr_min) and (imb_top5 >= wide_imb_min) and (cross_sig >= wide_cross_min) and (crash_p < 0.035) and (e_ret_15m > -0.0005)
        if v == 0:
            arb_ok = (cross_sig >= lead_v0_min) and (e_ret_15m > ret_v0_min) and (crash_p < veto_crash[0])
            if overheat_v0 or ((not arb_ok) and (not is_widespr_ok)):
                hard_veto[0] = 1
                continue
        else:
            if (crash_p >= veto_crash[v] and cross_sig < -0.04) or (en_q1 == 1 and v == 1 and p_bas_rev >= overheat_veto_v0 + 0.12 and cross_sig < -0.01):
                hard_veto[v] = 1
                continue

        avail_usd = v_cash[v] * 0.990
        if avail_usd < 12.5 or (v_pos[v] * b1) >= 12.0:
            continue

        if v == 0:
            step_in = tick_size if (a1 - b1) >= 2.5 * tick_size else 0.0
            cand_px = min(a1 - tick_size, b1 + step_in)
        else:
            ref_b = min(b1, ema_5m)
            cand_px = min(a1 - tick_size, ref_b * (1.0 - drops[v]))
            if ww_px > 1e-4 and ww_q >= 3500.0 and abs(cand_px - ww_px) / b1 < 0.0030:
                cand_px = min(a1 - tick_size, ww_px + tick_size)

        cand_px = max(tick_size, math.floor(cand_px / tick_size + 1e-9) * tick_size)
        q_b = math.floor((avail_usd / (cand_px * 1.0025)) * 10000.0) / 10000.0
        if q_b >= 2.0 and q_b * cand_px >= 12.0:
            tb_px[v] = cand_px
            tb_q[v] = q_b

    return tb_px, tb_q, hard_veto, ta_px, ta_q


@njit(nogil=True)
def apply_calm_turbo_overlay(
    b1: float, a1: float, pred_row: np.ndarray,
    v_cash: np.ndarray, v_pos: np.ndarray, v_avg: np.ndarray,
    tb_px: np.ndarray, tb_q: np.ndarray, hard_veto: np.ndarray,
    ta_px: np.ndarray, ta_q: np.ndarray,
    maker_fee: float, tick_size: float,
    ct_edge_min: float, ct_fill_min: float,
    ct_v0_crash_max: float, ct_calm_crash_max: float,
    ct_v1_calm_drop_bp: float, ct_v0_calm_tp_bp: float,
) -> None:
    """CalmTurbo_Bold overlay: смелый V0 вход при положительном edge и ускоренный V1 step-up/V0 TP в штиле."""
    if len(pred_row) < 28 or b1 <= 1e-4 or a1 <= 1e-4:
        return
    cr_p = float(pred_row[23])
    p_fill_b0 = float(pred_row[26])
    p_edge_pos = float(pred_row[27])
    is_calm = (cr_p < ct_calm_crash_max) and (p_edge_pos >= ct_edge_min)
    if hard_veto[0] == 1 and v_pos[0] * b1 < 12.0 and v_cash[0] * 0.99 >= 12.5 and cr_p < ct_v0_crash_max and p_edge_pos >= ct_edge_min and p_fill_b0 >= ct_fill_min:
        c0 = max(tick_size, math.floor(min(a1 - tick_size, b1 + (tick_size if (a1 - b1) >= 2.3 * tick_size else 0.0)) / tick_size + 1e-9) * tick_size)
        qb0 = math.floor((v_cash[0] * 0.99 / (c0 * 1.0025)) * 10000.0) / 10000.0
        if qb0 >= 2.0 and qb0 * c0 >= 12.0:
            hard_veto[0], tb_px[0], tb_q[0] = 0, c0, qb0
    if is_calm and v_pos[1] * b1 < 12.0 and v_cash[1] * 0.99 >= 12.5:
        c1 = max(tick_size, math.floor((b1 * (1.0 - ct_v1_calm_drop_bp * 1e-4)) / tick_size + 1e-9) * tick_size)
        qb1 = math.floor((v_cash[1] * 0.99 / (c1 * 1.0025)) * 10000.0) / 10000.0
        if qb1 >= 2.0 and qb1 * c1 >= 12.0:
            hard_veto[1], tb_px[1], tb_q[1] = 0, min(a1 - tick_size, c1), qb1
    if is_calm and v_pos[0] >= 2.0 and ta_q[0] >= 2.0:
        tp_c = math.ceil(v_avg[0] * (1.0 + 2.0 * maker_fee + ct_v0_calm_tp_bp * 1e-4) / tick_size - 1e-9) * tick_size
        ta_px[0] = max(b1 + tick_size, min(ta_px[0], max(a1, tp_c)))


@njit(nogil=True)
def compute_order8_trinity_step(
    t_sec: int,
    b1: float,
    a1: float,
    ema_5m: float,
    pred_row: np.ndarray,
    l5_row: np.ndarray,
    cs: float,
    imb: float,
    rng1h: float,
    rng6h: float,
    cr2h: float,
    cr6h: float,
    ret2h: float,
    pmp30m: float,
    v_cash: np.ndarray,
    v_pos: np.ndarray,
    v_avg: np.ndarray,
    v_entry_t: np.ndarray,
    obq_live: np.ndarray,
    c2_until: int,
    profit_bank: float,
    maker_fee: float,
    tick_size: float,
    base_dr: np.ndarray,
    base_tp: np.ndarray,
    base_vc: np.ndarray,
    base_pv: np.ndarray,
    o6_cfg26: np.ndarray,
    o7_cfg26: np.ndarray,
    bull_cfg: np.ndarray,
    mode_o8: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Единый пошаговый 3-режимный решатель Order-8 Trinity (Sim == Live 0.00e+00!)."""
    cr_p = float(pred_row[23]); p_pmp = float(pred_row[24])
    p_knf = float(pred_row[29]) if len(pred_row) > 29 else 0.0
    p_adv = float(pred_row[30]) if len(pred_row) > 30 else 0.0
    p_car = float(pred_row[31]) if len(pred_row) > 31 else 0.0
    p_d35 = float(pred_row[32]) if len(pred_row) > 32 else 0.0
    p_d80 = float(pred_row[33]) if len(pred_row) > 33 else 0.0
    p_bsr = float(pred_row[34]) if len(pred_row) > 34 else 0.0
    p_bpb = float(pred_row[35]) if len(pred_row) > 35 else 0.0
    p_rcn = float(pred_row[36]) if len(pred_row) > 36 else 0.0
    p_blw = float(pred_row[37]) if len(pred_row) > 37 else 0.0
    rip_max = max(float(pred_row[6]), float(pred_row[13]))

    is_bull = False; is_macro_calm = False; is_calm = False
    if mode_o8 == 3:
        instant_danger_calm = (cr_p >= float(o6_cfg26[10])) or (p_knf >= 0.58)
        instant_danger_bull = (cr_p >= float(o7_cfg26[10])) or (p_knf >= 0.58)
        is_bull = (
            (float(bull_cfg[0]) > 0.5)
            and (not instant_danger_bull)
            and (p_blw < float(bull_cfg[8]))
            and (b1 >= ema_5m * 0.997)
            and ((ret2h >= float(bull_cfg[1])) or (pmp30m >= 0.068 and b1 > ema_5m * 1.002))
            and ((max(p_bsr, 1.25 * p_pmp) >= float(bull_cfg[2])) or (cs >= 0.018))
        )
        is_macro_calm = (
            (float(bull_cfg[9]) > 0.5)
            and (not instant_danger_calm)
            and (not is_bull)
            and (cr2h <= float(o6_cfg26[11]) * 1.22)
            and (cr6h <= float(o6_cfg26[11]) * 1.28)
            and (rng6h <= 0.080)
        )
        is_calm = is_macro_calm and (rng1h <= float(o7_cfg26[24])) and (cr_p < float(o7_cfg26[11])) and (p_knf < float(o7_cfg26[22]))
    elif mode_o8 == 2:
        is_macro_calm = True
        is_calm = (rng1h <= float(o7_cfg26[24])) and (cr_p < float(o7_cfg26[11])) and (p_knf < float(o7_cfg26[22]))

    ac = o7_cfg26 if is_macro_calm else o6_cfg26
    tp_mult = float(bull_cfg[3]) if (mode_o8 == 3 and is_bull) else (float(ac[15]) if mode_o8 >= 1 else 1.0)
    tp_m = base_tp * tp_mult

    dr_eff = base_dr.copy()
    if is_calm:
        if p_d35 >= float(o7_cfg26[17]):
            dr_eff[1] = base_dr[1] * float(o7_cfg26[16])
        if p_d80 >= float(o7_cfg26[17]) * 0.85:
            dr_eff[2] = base_dr[2] * math.sqrt(float(o7_cfg26[16]))
            dr_eff[3] = base_dr[3] * max(0.70, math.sqrt(float(o7_cfg26[16])))
    elif mode_o8 == 3 and is_bull and p_bpb >= 0.22:
        dr_eff[1] = base_dr[1] * float(bull_cfg[7])

    use_o7_blocks = (mode_o8 == 2) or (mode_o8 == 3 and is_macro_calm)
    cs_v = cs + float(o7_cfg26[21]) * min(0.020, (a1 - b1) / (0.5 * (b1 + a1))) if (use_o7_blocks and is_calm) else cs
    v0_has_bid = (obq_live[0] > 1e-6)
    if use_o7_blocks and v0_has_bid and float(o7_cfg26[18]) < 0.99:
        lead_v0_eff = float(base_pv[0]) * float(o7_cfg26[18])
        w_spr_eff = float(base_pv[6]) * max(0.75, float(o7_cfg26[18]))
        w_crs_eff = float(base_pv[8]) * float(o7_cfg26[18])
    else:
        lead_v0_eff = float(base_pv[0]); w_spr_eff = float(base_pv[6]); w_crs_eff = float(base_pv[8])

    ema_ctrl = 0.5 * (b1 + ema_5m) if (mode_o8 == 3 and is_bull and p_bpb >= 0.22 and b1 > ema_5m) else ema_5m
    tb_p, tb_q, hv, ta_p, ta_q = compute_vault6_step(
        t_sec, b1, a1, ema_ctrl, pred_row[:26], l5_row, cs_v,
        v_cash, v_pos, v_avg, v_entry_t, profit_bank, maker_fee, tick_size,
        dr_eff, tp_m, base_vc, lead_v0_eff,
        float(base_pv[1]), float(base_pv[2]), float(base_pv[3]), int(base_pv[4]), float(base_pv[5]),
        imb, 1, w_spr_eff, float(base_pv[7]), w_crs_eff, float(base_pv[9]),
        1, float(base_pv[10]), 1, float(base_pv[11]), float(base_pv[12]),
    )
    if mode_o8 >= 1:
        ta_p0_before = ta_p[0]
        ct_tp_bp = max(float(ac[13]), float(tp_m[0]) * 10000.0) if (mode_o8 == 3 and is_bull) else float(ac[13])
        apply_calm_turbo_overlay(
            b1, a1, pred_row[:29], v_cash, v_pos, v_avg, tb_p, tb_q, hv, ta_p, ta_q,
            maker_fee, tick_size, float(ac[3]), float(ac[4]), float(ac[10]), float(ac[11]), float(ac[12]), ct_tp_bp,
        )
        if mode_o8 == 3 and is_bull and ta_p0_before > 1e-6 and float(p_rcn) >= float(bull_cfg[5]):
            ta_p[0] = max(ta_p[0], ta_p0_before)

    if use_o7_blocks:
        if is_calm and hv[0] == 1 and v_pos[0] * b1 < 12.0 and v_cash[0] * 0.99 >= 12.5 and p_car >= float(o7_cfg26[20]) and float(pred_row[27]) >= float(o7_cfg26[3]) * 0.5 and cs_v >= -0.01:
            c0 = max(tick_size, math.floor(min(a1 - tick_size, b1 + (tick_size if (a1 - b1) >= 2.3 * tick_size else 0.0)) / tick_size + 1e-9) * tick_size)
            qb0 = math.floor((v_cash[0] * 0.99 / (c0 * 1.0025)) * 10000.0) / 10000.0
            if qb0 >= 2.0 and qb0 * c0 >= 12.0:
                hv[0], tb_p[0], tb_q[0] = 0, c0, qb0
        if obq_live[0] <= 1e-6 and tb_q[0] >= 2.0 and ((p_adv > float(o7_cfg26[23])) or (p_knf > float(o7_cfg26[22]))):
            tb_q[0], tb_p[0] = 0.0, 0.0
        for v in range(1, 3):
            if obq_live[v] <= 1e-6 and tb_q[v] >= 2.0 and (p_knf > float(o7_cfg26[22]) * 1.35 or p_adv > min(0.95, float(o7_cfg26[23]) * 1.45)):
                tb_q[v], tb_p[v] = 0.0, 0.0
        if t_sec <= c2_until and v_pos[0] * b1 >= 12.0 and v_cash[0] * 0.99 >= 12.5 and cr_p < float(o7_cfg26[10]) and p_knf < float(o7_cfg26[22]) and p_adv < float(o7_cfg26[23]) and cs_v >= float(base_pv[8]):
            c2p = max(tick_size, math.floor(min(a1 - tick_size, v_avg[0] + tick_size, b1 + tick_size) / tick_size + 1e-9) * tick_size)
            c2q = math.floor((v_cash[0] * 0.99 / (c2p * 1.0025)) * 10000.0) / 10000.0
            if c2q >= 2.0 and c2q * c2p >= 12.0:
                hv[0], tb_p[0], tb_q[0] = 0, c2p, c2q
        if v_pos[0] >= 2.0 and ta_q[0] >= 2.0 and ta_p[0] < v_avg[0] * (1.0 + 1.5 * maker_fee) and cr_p < float(o7_cfg26[11]) and p_knf < float(o7_cfg26[22]):
            ta_p[0] = max(ta_p[0], math.ceil(v_avg[0] * (1.0 + 2.0 * maker_fee + 0.0012) / tick_size - 1e-9) * tick_size)
        if float(o7_cfg26[25]) > 0.0 and v_pos[0] >= 2.0 and ta_q[0] >= 2.0 and p_car >= 0.45:
            ta_p[0] = max(ta_p[0], math.ceil(v_avg[0] * (1.0 + 2.0 * maker_fee + float(o7_cfg26[25]) * (p_car - 0.40)) / tick_size - 1e-9) * tick_size)

    if mode_o8 == 3 and float(bull_cfg[0]) > 0.5:
        if is_bull:
            if hv[0] == 1 and v_pos[0] * b1 < 12.0 and v_cash[0] * 0.99 >= 12.5 and max(p_bsr, p_car * 0.85) >= float(bull_cfg[6]) and cs >= -0.005 and p_knf < 0.45 and p_adv < 0.42 and p_blw < float(bull_cfg[8]):
                c0 = max(tick_size, math.floor(min(a1 - tick_size, b1 + (tick_size if (a1 - b1) >= 2.2 * tick_size else 0.0)) / tick_size + 1e-9) * tick_size)
                qb0 = math.floor((v_cash[0] * 0.99 / (c0 * 1.0025)) * 10000.0) / 10000.0
                if qb0 >= 2.0 and qb0 * c0 >= 12.0:
                    hv[0], tb_p[0], tb_q[0] = 0, c0, qb0
            if p_rcn >= float(bull_cfg[5]) and cs >= -0.005:
                for v in range(0, 3):
                    if v_pos[v] >= 2.0 and ta_q[v] >= 2.0:
                        dyn_tp = min(0.035, max(float(tp_m[v]), float(bull_cfg[4]) * rip_max))
                        run_a = v_avg[v] * (1.0 + 2.0 * maker_fee + dyn_tp)
                        ta_p[v] = max(ta_p[v], math.ceil(run_a / tick_size - 1e-9) * tick_size)
        if b1 > ema_5m * 1.008 and p_blw >= float(bull_cfg[8]):
            for v in range(0, 3):
                if obq_live[v] <= 1e-6 and tb_q[v] >= 2.0:
                    tb_q[v], tb_p[v] = 0.0, 0.0

    regime_id = 2 if is_bull else (1 if is_macro_calm else 0)
    macro_calm_i = 1 if is_macro_calm else 0
    return tb_p, tb_q, hv, ta_p, ta_q, regime_id, macro_calm_i


@njit(nogil=True)
def compute_order9_sovereign_step(
    t_sec: int,
    b1: float,
    a1: float,
    ema_5m: float,
    pred_row: np.ndarray,
    l5_row: np.ndarray,
    cs: float,
    imb: float,
    rng1h: float,
    rng6h: float,
    cr2h: float,
    cr6h: float,
    ret2h: float,
    pmp30m: float,
    v_cash: np.ndarray,
    v_pos: np.ndarray,
    v_avg: np.ndarray,
    v_entry_t: np.ndarray,
    obq_live: np.ndarray,
    c2_until: int,
    profit_bank: float,
    maker_fee: float,
    tick_size: float,
    base_dr: np.ndarray,
    base_tp: np.ndarray,
    base_vc: np.ndarray,
    base_pv: np.ndarray,
    o6_cfg26: np.ndarray,
    o7_cfg26: np.ndarray,
    bull_cfg: np.ndarray,
    en_soft_regime: int,
    en_vault_pool: int,
    pool_v2_frac: float,
    en_smart_ask: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, float, np.ndarray]:
    """Order-9 Sovereign решатель: Soft Regime (M1) + V2->V0 Vault Pooling (M2) + Smart Ask Front-Run (M3)."""
    cr_p = float(pred_row[23]); p_pmp = float(pred_row[24])
    p_knf = float(pred_row[29]) if len(pred_row) > 29 else 0.0
    p_adv = float(pred_row[30]) if len(pred_row) > 30 else 0.0
    p_car = float(pred_row[31]) if len(pred_row) > 31 else 0.0
    p_d35 = float(pred_row[32]) if len(pred_row) > 32 else 0.0
    p_d80 = float(pred_row[33]) if len(pred_row) > 33 else 0.0
    p_bsr = float(pred_row[34]) if len(pred_row) > 34 else 0.0
    p_bpb = float(pred_row[35]) if len(pred_row) > 35 else 0.0
    p_rcn = float(pred_row[36]) if len(pred_row) > 36 else 0.0
    p_blw = float(pred_row[37]) if len(pred_row) > 37 else 0.0
    rip_max = max(float(pred_row[6]), float(pred_row[13]))

    instant_danger_calm = (cr_p >= float(o6_cfg26[10])) or (p_knf >= 0.58)
    instant_danger_bull = (cr_p >= float(o7_cfg26[10])) or (p_knf >= 0.58)
    is_bull = (
        (float(bull_cfg[0]) > 0.5)
        and (not instant_danger_bull)
        and (p_blw < float(bull_cfg[8]))
        and (b1 >= ema_5m * 0.997)
        and ((ret2h >= float(bull_cfg[1])) or (pmp30m >= 0.068 and b1 > ema_5m * 1.002))
        and ((max(p_bsr, 1.25 * p_pmp) >= float(bull_cfg[2])) or (cs >= 0.018))
    )
    th_cr2 = float(o6_cfg26[11]) * 1.22
    th_cr6 = float(o6_cfg26[11]) * 1.28
    is_macro_calm_hard = (
        (float(bull_cfg[9]) > 0.5)
        and (not instant_danger_calm)
        and (not is_bull)
        and (cr2h <= th_cr2)
        and (cr6h <= th_cr6)
        and (rng6h <= 0.080)
    )

    if en_soft_regime == 1:
        w_bull = 0.0
        if (float(bull_cfg[0]) > 0.5) and (not instant_danger_bull) and (p_blw < float(bull_cfg[8])) and (b1 >= ema_5m * 0.997):
            s_ret = min(1.0, max(0.0, (ret2h - float(bull_cfg[1]) * 0.70) / max(1e-4, float(bull_cfg[1]) * 0.45)))
            s_pmp = 1.0 if (pmp30m >= 0.068 and b1 > ema_5m * 1.002) else 0.0
            s_imp = min(1.0, max(0.0, (max(p_bsr, 1.25 * p_pmp) - float(bull_cfg[2]) * 0.80) / max(1e-4, float(bull_cfg[2]) * 0.30)))
            s_cs = 1.0 if cs >= 0.018 else 0.0
            w_bull = max(s_ret, s_pmp) * max(s_imp, s_cs)
        if (float(bull_cfg[9]) > 0.5) and (not instant_danger_calm) and (w_bull < 0.5):
            r2 = min(1.0, max(0.0, (th_cr2 - cr2h) / max(1e-5, 0.18 * th_cr2)))
            r6 = min(1.0, max(0.0, (th_cr6 - cr6h) / max(1e-5, 0.18 * th_cr6)))
            rr = min(1.0, max(0.0, (0.082 - rng6h) / 0.015))
            w_calm = (1.0 - w_bull) * r2 * r6 * rr
        else:
            w_calm = 0.0
        use_macro_calm = (w_calm >= 0.5)
        use_bull = (w_bull >= 0.5)
        ac = (1.0 - w_calm) * o6_cfg26 + w_calm * o7_cfg26
        tp_mult = (1.0 - w_bull) * float(ac[15]) + w_bull * float(bull_cfg[3])
    else:
        w_calm = 1.0 if is_macro_calm_hard else 0.0
        w_bull = 1.0 if is_bull else 0.0
        use_macro_calm = is_macro_calm_hard
        use_bull = is_bull
        ac = o7_cfg26 if use_macro_calm else o6_cfg26
        tp_mult = float(bull_cfg[3]) if use_bull else float(ac[15])

    is_calm = use_macro_calm and (rng1h <= float(o7_cfg26[24])) and (cr_p < float(o7_cfg26[11])) and (p_knf < float(o7_cfg26[22]))
    tp_m = base_tp * tp_mult

    dr_eff = base_dr.copy()
    if is_calm:
        if p_d35 >= float(o7_cfg26[17]):
            dr_eff[1] = base_dr[1] * float(o7_cfg26[16])
        if p_d80 >= float(o7_cfg26[17]) * 0.85:
            dr_eff[2] = base_dr[2] * math.sqrt(float(o7_cfg26[16]))
            dr_eff[3] = base_dr[3] * max(0.70, math.sqrt(float(o7_cfg26[16])))
    elif use_bull and p_bpb >= 0.22:
        dr_eff[1] = base_dr[1] * float(bull_cfg[7])

    cs_v = cs + float(o7_cfg26[21]) * min(0.020, (a1 - b1) / (0.5 * (b1 + a1))) if (use_macro_calm and is_calm) else cs
    v0_has_bid = (obq_live[0] > 1e-6)
    if use_macro_calm and v0_has_bid and float(o7_cfg26[18]) < 0.99:
        lead_v0_eff = float(base_pv[0]) * float(o7_cfg26[18])
        w_spr_eff = float(base_pv[6]) * max(0.75, float(o7_cfg26[18]))
        w_crs_eff = float(base_pv[8]) * float(o7_cfg26[18])
    else:
        lead_v0_eff = float(base_pv[0]); w_spr_eff = float(base_pv[6]); w_crs_eff = float(base_pv[8])

    # M2: Dynamic Vault Liquidity Pooling (V2 -> V0 temporary safe pooling when calm/bull and V2 is idle)
    v_cash_eff = v_cash.copy()
    if en_vault_pool == 1 and (use_macro_calm or use_bull) and cr_p < 0.024 and p_knf < 0.38 and p_blw < 0.35:
        if v_pos[2] < 1.95 and obq_live[2] <= 1e-6 and v_pos[0] * b1 < 12.0 and v_cash[2] > 20.0:
            pool_add = min(max(0.0, v_cash[2] * float(pool_v2_frac)), max(0.0, v_cash[2] - 15.0))
            v_cash_eff[0] += pool_add

    # M3: Large-Lot Undercut scaling for heavy inventory (only within safe profitable spread)
    ask_uc_eff = float(base_pv[12])
    flow_1h_buy = max(float(l5_row[15]), 300.0)
    if en_smart_ask == 1:
        max_pos_ratio = 0.0
        for v in range(6):
            if v_pos[v] >= 2.0 and (t_sec - int(v_entry_t[v])) >= 120:
                pr_v = v_pos[v] / flow_1h_buy
                if pr_v > max_pos_ratio:
                    max_pos_ratio = pr_v
        if max_pos_ratio >= 0.07:
            ask_uc_eff = 0.38

    ema_ctrl = 0.5 * (b1 + ema_5m) if (use_bull and p_bpb >= 0.22 and b1 > ema_5m) else ema_5m
    tb_p, tb_q, hv, ta_p, ta_q = compute_vault6_step(
        t_sec, b1, a1, ema_ctrl, pred_row[:26], l5_row, cs_v,
        v_cash_eff, v_pos, v_avg, v_entry_t, profit_bank, maker_fee, tick_size,
        dr_eff, tp_m, base_vc, lead_v0_eff,
        float(base_pv[1]), float(base_pv[2]), float(base_pv[3]), int(base_pv[4]), float(base_pv[5]),
        imb, 1, w_spr_eff, float(base_pv[7]), w_crs_eff, float(base_pv[9]),
        1, float(base_pv[10]), 1, float(base_pv[11]), ask_uc_eff,
    )

    ta_p0_before = ta_p[0]
    ct_tp_bp = max(float(ac[13]), float(tp_m[0]) * 10000.0) if use_bull else float(ac[13])
    apply_calm_turbo_overlay(
        b1, a1, pred_row[:29], v_cash_eff, v_pos, v_avg, tb_p, tb_q, hv, ta_p, ta_q,
        maker_fee, tick_size, float(ac[3]), float(ac[4]), float(ac[10]), float(ac[11]), float(ac[12]), ct_tp_bp,
    )
    if use_bull and ta_p0_before > 1e-6 and float(p_rcn) >= float(bull_cfg[5]):
        ta_p[0] = max(ta_p[0], ta_p0_before)

    if use_macro_calm:
        if is_calm and hv[0] == 1 and v_pos[0] * b1 < 12.0 and v_cash_eff[0] * 0.99 >= 12.5 and p_car >= float(o7_cfg26[20]) and float(pred_row[27]) >= float(o7_cfg26[3]) * 0.5 and cs_v >= -0.01:
            c0 = max(tick_size, math.floor(min(a1 - tick_size, b1 + (tick_size if (a1 - b1) >= 2.3 * tick_size else 0.0)) / tick_size + 1e-9) * tick_size)
            qb0 = math.floor((v_cash_eff[0] * 0.99 / (c0 * 1.0025)) * 10000.0) / 10000.0
            if qb0 >= 2.0 and qb0 * c0 >= 12.0:
                hv[0], tb_p[0], tb_q[0] = 0, c0, qb0
        if obq_live[0] <= 1e-6 and tb_q[0] >= 2.0 and ((p_adv > float(o7_cfg26[23])) or (p_knf > float(o7_cfg26[22]))):
            tb_q[0], tb_p[0] = 0.0, 0.0
        for v in range(1, 3):
            if obq_live[v] <= 1e-6 and tb_q[v] >= 2.0 and (p_knf > float(o7_cfg26[22]) * 1.35 or p_adv > min(0.95, float(o7_cfg26[23]) * 1.45)):
                tb_q[v], tb_p[v] = 0.0, 0.0
        if t_sec <= c2_until and v_pos[0] * b1 >= 12.0 and v_cash_eff[0] * 0.99 >= 12.5 and cr_p < float(o7_cfg26[10]) and p_knf < float(o7_cfg26[22]) and p_adv < float(o7_cfg26[23]) and cs_v >= float(base_pv[8]):
            c2p = max(tick_size, math.floor(min(a1 - tick_size, v_avg[0] + tick_size, b1 + tick_size) / tick_size + 1e-9) * tick_size)
            c2q = math.floor((v_cash_eff[0] * 0.99 / (c2p * 1.0025)) * 10000.0) / 10000.0
            if c2q >= 2.0 and c2q * c2p >= 12.0:
                hv[0], tb_p[0], tb_q[0] = 0, c2p, c2q
        if v_pos[0] >= 2.0 and ta_q[0] >= 2.0 and ta_p[0] < v_avg[0] * (1.0 + 1.5 * maker_fee) and cr_p < float(o7_cfg26[11]) and p_knf < float(o7_cfg26[22]):
            ta_p[0] = max(ta_p[0], math.ceil(v_avg[0] * (1.0 + 2.0 * maker_fee + 0.0012) / tick_size - 1e-9) * tick_size)
        if float(o7_cfg26[25]) > 0.0 and v_pos[0] >= 2.0 and ta_q[0] >= 2.0 and p_car >= 0.45:
            ta_p[0] = max(ta_p[0], math.ceil(v_avg[0] * (1.0 + 2.0 * maker_fee + float(o7_cfg26[25]) * (p_car - 0.40)) / tick_size - 1e-9) * tick_size)

    if float(bull_cfg[0]) > 0.5:
        if use_bull:
            if hv[0] == 1 and v_pos[0] * b1 < 12.0 and v_cash_eff[0] * 0.99 >= 12.5 and max(p_bsr, p_car * 0.85) >= float(bull_cfg[6]) and cs >= -0.005 and p_knf < 0.45 and p_adv < 0.42 and p_blw < float(bull_cfg[8]):
                c0 = max(tick_size, math.floor(min(a1 - tick_size, b1 + (tick_size if (a1 - b1) >= 2.2 * tick_size else 0.0)) / tick_size + 1e-9) * tick_size)
                qb0 = math.floor((v_cash_eff[0] * 0.99 / (c0 * 1.0025)) * 10000.0) / 10000.0
                if qb0 >= 2.0 and qb0 * c0 >= 12.0:
                    hv[0], tb_p[0], tb_q[0] = 0, c0, qb0
            if p_rcn >= float(bull_cfg[5]) and cs >= -0.005:
                for v in range(0, 3):
                    if v_pos[v] >= 2.0 and ta_q[v] >= 2.0:
                        dyn_tp = min(0.035, max(float(tp_m[v]), float(bull_cfg[4]) * rip_max))
                        run_a = v_avg[v] * (1.0 + 2.0 * maker_fee + dyn_tp)
                        ta_p[v] = max(ta_p[v], math.ceil(run_a / tick_size - 1e-9) * tick_size)
        if b1 > ema_5m * 1.008 and p_blw >= float(bull_cfg[8]):
            for v in range(0, 3):
                if obq_live[v] <= 1e-6 and tb_q[v] >= 2.0:
                    tb_q[v], tb_p[v] = 0.0, 0.0

    regime_id = 2 if use_bull else (1 if use_macro_calm else 0)
    return tb_p, tb_q, hv, ta_p, ta_q, regime_id, float(w_calm), ac


@njit(nogil=True)
def should_cancel_bid_order10(
    b1: float,
    tick_size: float,
    cur_bp: float,
    tb_p_v: float,
    tb_q_v: float,
    hv_v: int,
    age_b: float,
    m_age: float,
    base_hb_v: float,
    ac_hyst_mult: float,
    ac_lock_mult: float,
    qprog_th: float,
    qsurv_th: float,
    qp: float,
    p_qsv: float,
    v_slot: int,
    is_v0_locked_pos: bool,
    regime_id: int,
    en_slow_bleed: int,
    bleed_hyst_mult: float,
    en_queue_ev: int,
    qev_alpha: float,
    qev_escape_mult: float,
) -> tuple[bool, bool]:
    """Единая для Sim и Live функция отмены бида Order-10 (0.00e+00 паритет)."""
    urg = (hv_v == 1) or (cur_bp >= b1 + tick_size and False)  # проверка cross оставляется вызывающему (a1 - 0.1*tick)
    if is_v0_locked_pos:
        urg = True
    lk = (qp >= qprog_th) or (p_qsv >= qsurv_th)
    ehb = base_hb_v * ac_hyst_mult * (ac_lock_mult if lk else 1.0)
    if en_queue_ev == 1:
        ehb *= (1.0 + max(0.0, qev_alpha) * (max(0.0, qp) ** 1.3) * (0.4 + max(0.0, p_qsv)))
    if en_slow_bleed == 1 and regime_id == 3:
        ehb *= max(1.0, bleed_hyst_mult)

    same_px = abs(tb_p_v - cur_bp) < 0.5 * tick_size
    rel_diff = abs(tb_p_v - cur_bp) / max(b1, 1e-6)
    dr = (age_b >= m_age) and (tb_q_v >= 2.0) and (not same_px) and (rel_diff > ehb)
    if (not dr) and (en_queue_ev == 1) and (regime_id != 2) and (not same_px) and (qp < 0.05) and (age_b >= 3.0 * m_age):
        if ((b1 - cur_bp) / max(b1, 1e-6)) > max(1.5, qev_escape_mult) * ehb and (tb_q_v >= 2.0):
            dr = True
    return urg, dr


@njit(nogil=True)
def compute_order10_apex_step(
    t_sec: int,
    b1: float,
    a1: float,
    ema_5m: float,
    pred_row: np.ndarray,
    l5_row: np.ndarray,
    cs: float,
    imb: float,
    rng1h: float,
    rng6h: float,
    cr2h: float,
    cr6h: float,
    ret2h: float,
    pmp30m: float,
    v_cash8: np.ndarray,
    v_pos8: np.ndarray,
    v_avg8: np.ndarray,
    v_entry8: np.ndarray,
    obq8: np.ndarray,
    c2_until: int,
    profit_bank: float,
    maker_fee: float,
    tick_size: float,
    base_dr6: np.ndarray,
    base_tp6: np.ndarray,
    base_vc6: np.ndarray,
    base_pv: np.ndarray,
    o6_cfg26: np.ndarray,
    o7_cfg26: np.ndarray,
    bull_cfg: np.ndarray,
    en_smart_ask: int,
    en_subtranche_v0: int,
    en_slow_bleed: int,
    apex_cfg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]:
    """
    Order-10 Apex решатель (8 слотов V0a/V0b/V0c + V1..V5, 4-я мода SlowBleed):
      При en_subtranche_v0==0 и en_slow_bleed==0 вырождается в 6-слотовый Order-9 Sovereign (0.00e+00).
    """
    tb_p = np.zeros(8, dtype=np.float64)
    tb_q = np.zeros(8, dtype=np.float64)
    hv = np.ones(8, dtype=np.int8)
    ta_p = np.zeros(8, dtype=np.float64)
    ta_q = np.zeros(8, dtype=np.float64)

    vc6 = np.array([v_cash8[0], v_cash8[3], v_cash8[4], v_cash8[5], v_cash8[6], v_cash8[7]], dtype=np.float64)
    vp6 = np.array([v_pos8[0], v_pos8[3], v_pos8[4], v_pos8[5], v_pos8[6], v_pos8[7]], dtype=np.float64)
    va6 = np.array([v_avg8[0], v_avg8[3], v_avg8[4], v_avg8[5], v_avg8[6], v_avg8[7]], dtype=np.float64)
    ve6 = np.array([v_entry8[0], v_entry8[3], v_entry8[4], v_entry8[5], v_entry8[6], v_entry8[7]], dtype=np.int64)
    oq6 = np.array([obq8[0], obq8[3], obq8[4], obq8[5], obq8[6], obq8[7]], dtype=np.float64)

    tb6, tq6, hv6, ta6, taq6, regime_id, _, ac = compute_order9_sovereign_step(
        t_sec, b1, a1, ema_5m, pred_row, l5_row, cs, imb,
        rng1h, rng6h, cr2h, cr6h, ret2h, pmp30m,
        vc6, vp6, va6, ve6, oq6, c2_until, profit_bank, maker_fee, tick_size,
        base_dr6, base_tp6, base_vc6, base_pv, o6_cfg26, o7_cfg26, bull_cfg,
        0, 0, 0.0, en_smart_ask,
    )

    # Маппинг: 0 -> 0 (V0a), 1..5 -> 3..7 (V1..V5)
    tb_p[0], tb_q[0], hv[0], ta_p[0], ta_q[0] = tb6[0], tq6[0], hv6[0], ta6[0], taq6[0]
    for k in range(1, 6):
        s_idx = k + 2
        tb_p[s_idx], tb_q[s_idx], hv[s_idx], ta_p[s_idx], ta_q[s_idx] = tb6[k], tq6[k], hv6[k], ta6[k], taq6[k]

    if b1 <= 1e-4 or a1 <= 1e-4:
        return tb_p, tb_q, hv, ta_p, ta_q, regime_id, ac

    cr_p = float(pred_row[23]); q50_15m = float(pred_row[8])
    p_knf = float(pred_row[29]) if len(pred_row) > 29 else 0.0
    p_adv = float(pred_row[30]) if len(pred_row) > 30 else 0.0
    p_car = float(pred_row[31]) if len(pred_row) > 31 else 0.0
    p_d35 = float(pred_row[32]) if len(pred_row) > 32 else 0.0
    p_bsr = float(pred_row[34]) if len(pred_row) > 34 else 0.0
    p_rcn = float(pred_row[36]) if len(pred_row) > 36 else 0.0
    p_blw = float(pred_row[37]) if len(pred_row) > 37 else 0.0
    p_bas_rev = float(pred_row[25]) if len(pred_row) > 25 else 0.0
    rip_max = max(float(pred_row[6]), float(pred_row[13]))
    mid = 0.5 * (b1 + a1); spr_rel = (a1 - b1) / mid; spr_room = max(0.0, a1 - b1 - tick_size)

    # 4-я Мода: Regime 3 — Slow Bleed (строго внутри Macro-Calm при отсутствии бычьего кросс-сигнала)
    is_slow_bleed = False
    if en_slow_bleed == 1 and regime_id == 1 and cs < float(base_pv[0]) * 0.90:
        if (ret2h <= -float(apex_cfg[8])) and (b1 <= ema_5m * (1.0 - float(apex_cfg[9]))) and (q50_15m <= float(apex_cfg[10])):
            is_slow_bleed = True
            regime_id = 3

    # Если включены 3 суб-транша V0a/V0b/V0c: рассчитываем Ask для слотов 1, 2 и Bid для 0, 1, 2
    if en_subtranche_v0 >= 1:
        ask_uc = float(base_pv[12])
        if en_smart_ask == 1:
            flow_1h_buy = max(float(l5_row[15]), 300.0)
            for s in range(8):
                if v_pos8[s] >= 2.0 and (t_sec - int(v_entry8[s])) >= 120 and (v_pos8[s] / flow_1h_buy) >= 0.07:
                    ask_uc = 0.38
                    break
        tp0_eff = float(base_tp6[0]) * (float(bull_cfg[3]) if regime_id == 2 else float(ac[15]))
        for s in (1, 2):
            if v_pos8[s] >= 2.0:
                age_p = t_sec - int(v_entry8[s])
                tp0_s = float(base_pv[9]) if (spr_rel >= float(base_pv[6]) * 0.85 and cs < float(base_pv[0])) else tp0_eff
                if (age_p > 240 and cs < -0.02) or (age_p > 90 and p_bas_rev >= float(base_pv[11])):
                    req_tp = a1
                else:
                    if regime_id == 1:
                        tp0_s = min(tp0_s, float(ac[13]) * 1e-4)
                    elif regime_id == 2 and p_rcn >= float(bull_cfg[5]) and cs >= -0.005:
                        tp0_s = min(0.035, max(tp0_s, float(bull_cfg[4]) * rip_max))
                    req_tp = v_avg8[s] * (1.0 + 2.0 * maker_fee + tp0_s)
                if regime_id == 1 and ta_p[s] < v_avg8[s] * (1.0 + 1.5 * maker_fee) and cr_p < float(o7_cfg26[11]) and p_knf < float(o7_cfg26[22]):
                    req_tp = max(req_tp, v_avg8[s] * (1.0 + 2.0 * maker_fee + 0.0012))
                raw_a = max(a1 - ask_uc * spr_room, req_tp)
                ta_p[s] = max(b1 + tick_size, math.ceil(raw_a / tick_size - 1e-9) * tick_size)
                ta_q[s] = math.floor(v_pos8[s] * 10000.0) / 10000.0

    # Ограничения Regime 3 Slow Bleed на слоты V0 (0, 1, 2)
    if is_slow_bleed:
        tp_mult_bl = float(apex_cfg[14])
        n_bl_v = 3 if en_subtranche_v0 >= 1 else 1
        for s in range(n_bl_v):
            if v_pos8[s] >= 2.0 and ta_q[s] >= 2.0:
                bl_tp = max(0.0012, float(base_tp6[0]) * tp_mult_bl)
                bl_ask = max(a1 - 0.16 * spr_room, v_avg8[s] * (1.0 + 2.0 * maker_fee + bl_tp))
                ta_p[s] = max(b1 + tick_size, min(ta_p[s], math.ceil(bl_ask / tick_size - 1e-9) * tick_size))
        # Вход V0a только с отступом при сигнале отскока
        if v_pos8[0] * b1 < 12.0 and v_cash8[0] * 0.99 >= 12.5:
            if p_d35 >= float(apex_cfg[12]) and cs >= -0.008 and p_knf < 0.42 and cr_p < float(o6_cfg26[10]):
                ref_bl = min(b1, ema_5m)
                c0_bl = max(tick_size, math.floor(min(a1 - tick_size, ref_bl * (1.0 - float(apex_cfg[11]) * 1e-4)) / tick_size + 1e-9) * tick_size)
                qb0_bl = math.floor((v_cash8[0] * 0.99 / (c0_bl * 1.0025)) * 10000.0) / 10000.0
                if qb0_bl >= 2.0 and qb0_bl * c0_bl >= 12.0:
                    hv[0], tb_p[0], tb_q[0] = 0, c0_bl, qb0_bl
            else:
                hv[0], tb_p[0], tb_q[0] = 1, 0.0, 0.0

    # Ограничение максимального залпа V0a при Dynamic Lot-Cap Overflow (en_subtranche_v0 == 2)
    if en_subtranche_v0 == 2 and tb_q[0] >= 2.0 and tb_p[0] > tick_size:
        lot_cap0 = max(250.0, float(apex_cfg[0]) * 1000.0)
        if tb_q[0] * tb_p[0] > lot_cap0:
            q0_cap = math.floor((lot_cap0 / (tb_p[0] * 1.0025)) * 10000.0) / 10000.0
            if q0_cap >= 2.0:
                tb_q[0] = q0_cap

    if en_subtranche_v0 >= 1:
        safe_sub = (cr_p < float(apex_cfg[5])) and (p_knf < float(apex_cfg[6])) and (p_adv < 0.72) and (p_blw < float(bull_cfg[8]) if regime_id == 2 else True)
        if en_subtranche_v0 == 2:
            # Свободный сверх-потолочный остаток из единого казначейства v_cash8[0]
            res_b0 = obq8[0] * b1 * 1.0025 if obq8[0] > 1e-6 else (tb_q[0] * tb_p[0] * 1.0025 if tb_q[0] >= 2.0 else 0.0)
            res_b1_live = obq8[1] * b1 * 1.0025 if obq8[1] > 1e-6 else 0.0
            res_b2_live = obq8[2] * b1 * 1.0025 if obq8[2] > 1e-6 else 0.0
            lot_cap_sub = max(180.0, float(apex_cfg[0]) * 1000.0 * max(0.35, min(1.0, float(apex_cfg[1]) * 2.0)))
            cash1_avail = min(lot_cap_sub, max(0.0, v_cash8[0] - res_b0 - res_b2_live))
        else:
            cash1_avail = v_cash8[1]

        if safe_sub and (not is_slow_bleed):
            step_in_px = min(a1 - tick_size, b1 + (tick_size if (a1 - b1) >= 2.3 * tick_size else 0.0))
            v0a_busy = (v_pos8[0] * b1 >= 12.0) and ((t_sec - int(v_entry8[0])) >= int(apex_cfg[4])) and (b1 >= v_avg8[0] * 0.9960)
            v0b_busy = (v_pos8[1] * b1 >= 12.0) and ((t_sec - int(v_entry8[1])) >= int(apex_cfg[4])) and (b1 >= v_avg8[1] * 0.9960)
            # Sub-tranche V0b (slot 1)
            if v_pos8[1] * b1 < 12.0 and cash1_avail * 0.99 >= 12.5:
                px_b = step_in_px if v0a_busy else min(a1 - tick_size, b1 * (1.0 - float(apex_cfg[2]) * 1e-4))
                c1_sub = max(tick_size, math.floor(px_b / tick_size + 1e-9) * tick_size)
                q1_sub = math.floor((cash1_avail * 0.99 / (c1_sub * 1.0025)) * 10000.0) / 10000.0
                if q1_sub >= 2.0 and q1_sub * c1_sub >= 12.0:
                    hv[1], tb_p[1], tb_q[1] = 0, c1_sub, q1_sub
            if en_subtranche_v0 == 2:
                res_b1_eff = res_b1_live if obq8[1] > 1e-6 else (tb_q[1] * tb_p[1] * 1.0025 if tb_q[1] >= 2.0 else 0.0)
                cash2_avail = min(lot_cap_sub, max(0.0, v_cash8[0] - res_b0 - res_b1_eff))
            else:
                cash2_avail = v_cash8[2]
            # Sub-tranche V0c (slot 2)
            if v_pos8[2] * b1 < 12.0 and cash2_avail * 0.99 >= 12.5 and (p_d35 >= float(apex_cfg[7]) or (v0a_busy and v0b_busy)):
                px_c = step_in_px if (v0a_busy and v0b_busy) else min(a1 - tick_size, min(b1, ema_5m) * (1.0 - float(apex_cfg[3]) * 1e-4))
                c2_sub = max(tick_size, math.floor(px_c / tick_size + 1e-9) * tick_size)
                q2_sub = math.floor((cash2_avail * 0.99 / (c2_sub * 1.0025)) * 10000.0) / 10000.0
                if q2_sub >= 2.0 and q2_sub * c2_sub >= 12.0:
                    hv[2], tb_p[2], tb_q[2] = 0, c2_sub, q2_sub
        elif safe_sub and is_slow_bleed and (p_d35 >= float(apex_cfg[12])) and (cs >= -0.008):
            if v_pos8[1] * b1 < 12.0 and cash1_avail * 0.99 >= 12.5:
                ref_bl = min(b1, ema_5m)
                c1_bl = max(tick_size, math.floor(min(a1 - tick_size, ref_bl * (1.0 - (float(apex_cfg[11]) + float(apex_cfg[2])) * 1e-4)) / tick_size + 1e-9) * tick_size)
                q1_bl = math.floor((cash1_avail * 0.99 / (c1_bl * 1.0025)) * 10000.0) / 10000.0
                if q1_bl >= 2.0 and q1_bl * c1_bl >= 12.0:
                    hv[1], tb_p[1], tb_q[1] = 0, c1_bl, q1_bl

    return tb_p, tb_q, hv, ta_p, ta_q, regime_id, ac


@njit(nogil=True)
def should_cancel_ask_order11(
    b1: float,
    a1: float,
    tick_size: float,
    cur_ap: float,
    ta_p_v: float,
    ta_q_v: float,
    v_pos_v: float,
    age_a: float,
    qp_ask: float,
    en_smart_ask: int,
    en_ask_qev: int,
    ask_qev_mult: float,
) -> tuple[bool, bool]:
    """Единая для Sim и Live функция отмены аска Order-11 (при en_ask_qev==0 == Order-10)."""
    urg = (v_pos_v < 2.0) or (cur_ap <= b1 + 0.1 * tick_size)
    if en_ask_qev == 1:
        base_ha = 0.0055 if (en_smart_ask == 1 and qp_ask >= 0.25) else 0.0025
        eff_ha = base_ha * (1.0 + max(0.0, ask_qev_mult) * (max(0.0, qp_ask) ** 1.2))
    else:
        eff_ha = 0.0055 if (en_smart_ask == 1 and qp_ask >= 0.25) else 0.0025
    same_a = abs(ta_p_v - cur_ap) < 0.5 * tick_size
    dr = (age_a >= 35.0) and (ta_q_v >= 2.0) and (not same_a) and ((abs(ta_p_v - cur_ap) / max(a1, 1e-6)) > eff_ha)
    return urg, dr


@njit(nogil=True)
def compute_order11_step(
    t_sec: int,
    b1: float,
    a1: float,
    ema_5m: float,
    pred_row: np.ndarray,
    l5_row: np.ndarray,
    cs: float,
    imb: float,
    rng1h: float,
    rng6h: float,
    cr2h: float,
    cr6h: float,
    ret2h: float,
    pmp30m: float,
    v_cash8: np.ndarray,
    v_pos8: np.ndarray,
    v_avg8: np.ndarray,
    v_entry8: np.ndarray,
    obq8: np.ndarray,
    c2_until: int,
    profit_bank: float,
    maker_fee: float,
    tick_size: float,
    base_dr6: np.ndarray,
    base_tp6: np.ndarray,
    base_vc6: np.ndarray,
    base_pv: np.ndarray,
    o6_cfg26: np.ndarray,
    o7_cfg26: np.ndarray,
    bull_cfg: np.ndarray,
    en_smart_ask: int,
    en_subtranche_v0: int,
    en_slow_bleed: int,
    apex_cfg: np.ndarray,
    o11_cfg12: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]:
    """
    Order-11 Apex+ решатель:
      - o11_cfg12[5]==1: Dynamic Ask Undercut на базе p_rally_cont_300s & p_blowoff_top_300s.
      - o11_cfg12[9]==1: Liquidity-Aware Dynamic Lot Sizing (L1/L5 Queue-Cap для $3k-$5k).
      - При o11_cfg12[5]==0 и o11_cfg12[9]==0 вырождается в Order-10 (0.00e+00).
    """
    en_ask_qev = 1 if float(o11_cfg12[5]) > 0.5 else 0
    en_liq_cap = 2 if float(o11_cfg12[9]) > 1.5 else (1 if float(o11_cfg12[9]) > 0.5 else 0)

    if en_ask_qev == 1 and b1 > 1e-4 and a1 > 1e-4:
        p_rcn = float(pred_row[36]) if len(pred_row) > 36 else 0.0
        p_blw = float(pred_row[37]) if len(pred_row) > 37 else 0.0
        pv_eff = base_pv.copy()
        uc_base = float(pv_eff[12])
        if p_blw >= 0.45:
            uc_base = min(0.45, uc_base * (1.0 + max(0.0, float(o11_cfg12[8]))))
        elif p_rcn >= float(bull_cfg[5]):
            uc_base = max(0.0, uc_base * (1.0 - min(0.95, max(0.0, float(o11_cfg12[7])))))
        pv_eff[12] = uc_base
    else:
        pv_eff = base_pv

    tb_p, tb_q, hv, ta_p, ta_q, regime_id, ac = compute_order10_apex_step(
        t_sec, b1, a1, ema_5m, pred_row, l5_row, cs, imb,
        rng1h, rng6h, cr2h, cr6h, ret2h, pmp30m,
        v_cash8, v_pos8, v_avg8, v_entry8, obq8, c2_until, profit_bank, maker_fee, tick_size,
        base_dr6, base_tp6, base_vc6, pv_eff, o6_cfg26, o7_cfg26, bull_cfg,
        en_smart_ask, en_subtranche_v0, en_slow_bleed, apex_cfg,
    )

    if (en_liq_cap == 1 or (en_liq_cap == 2 and regime_id != 2)) and b1 > 1e-4 and a1 > 1e-4 and tb_q[0] >= 2.0 and tb_p[0] > tick_size:
        depth_prl = max(120.0, float(l5_row[0]) + 0.5 * float(l5_row[1]))
        depth_usd = depth_prl * b1
        cap_usd0 = max(295.0, float(o11_cfg12[10]) * depth_usd)
        raw_usd0 = tb_q[0] * tb_p[0] * (1.0 + maker_fee)
        if raw_usd0 > cap_usd0:
            q0_new = math.floor((cap_usd0 / (tb_p[0] * (1.0 + maker_fee))) * 10000.0) / 10000.0
            if q0_new >= 2.0 and q0_new * tb_p[0] >= 12.0:
                excess_usd = raw_usd0 - q0_new * tb_p[0] * (1.0 + maker_fee)
                tb_q[0] = q0_new
                ov_share = max(0.0, min(0.65, float(o11_cfg12[11])))
                cr_p = float(pred_row[23]) if len(pred_row) > 23 else 0.0
                p_knf = float(pred_row[29]) if len(pred_row) > 29 else 0.0
                if ov_share > 0.01 and cr_p < 0.032 and p_knf < 0.36 and tb_q[3] >= 2.0 and tb_p[3] > tick_size:
                    add_usd = excess_usd * ov_share
                    q1_max = math.floor(((v_cash8[3] + add_usd) * 0.99 / (tb_p[3] * (1.0 + maker_fee))) * 10000.0) / 10000.0
                    if q1_max > tb_q[3]:
                        tb_q[3] = q1_max

    return tb_p, tb_q, hv, ta_p, ta_q, regime_id, ac


@njit(nogil=True)
def should_cancel_bid_order12(
    b1: float,
    bq1: float,
    tick_size: float,
    cur_bp: float,
    tb_p_v: float,
    tb_q_v: float,
    hv_v: int,
    age_b: float,
    m_age: float,
    base_hb_v: float,
    ac_hyst_mult: float,
    ac_lock_mult: float,
    qprog_th: float,
    qsurv_th: float,
    qp: float,
    p_qsv: float,
    v_slot: int,
    is_v0_locked_pos: bool,
    regime_id: int,
    en_slow_bleed: int,
    bleed_hyst_mult: float,
    en_queue_ev: int,
    qev_alpha: float,
    qev_escape_mult: float,
    o12_cfg10: np.ndarray,
) -> tuple[bool, bool]:
    """Order-12 Anti-Pennying отмена бида (при нулевых o12_cfg10 == should_cancel_bid_order10)."""
    en_iceberg = int(o12_cfg10[0] + 0.5) if len(o12_cfg10) > 0 else 0
    locked_eff = is_v0_locked_pos and not (en_iceberg == 2 and v_slot == 0 and tb_q_v >= 2.0 and hv_v == 0)
    urg, dr = should_cancel_bid_order10(
        b1, tick_size, cur_bp, tb_p_v, tb_q_v, hv_v, age_b, m_age, base_hb_v,
        ac_hyst_mult, ac_lock_mult, qprog_th, qsurv_th, qp, p_qsv, v_slot,
        locked_eff, regime_id, en_slow_bleed, bleed_hyst_mult, en_queue_ev,
        qev_alpha, qev_escape_mult,
    )
    if dr and v_slot == 0 and len(o12_cfg10) >= 8 and float(o12_cfg10[5]) > 0.5:
        dust_max = float(o12_cfg10[6])
        chase_max = float(o12_cfg10[7]) * tick_size
        if tb_p_v > cur_bp and bq1 <= dust_max and (b1 - cur_bp) <= chase_max + 0.1 * tick_size:
            dr = False
    return urg, dr


@njit(nogil=True)
def compute_order12_step(
    t_sec: int, b1: float, a1: float, bq1: float, ema_5m: float,
    pred_row: np.ndarray, l5_row: np.ndarray, cs: float, imb: float,
    rng1h: float, rng6h: float, cr2h: float, cr6h: float, ret2h: float, pmp30m: float,
    v_cash8: np.ndarray, v_pos8: np.ndarray, v_avg8: np.ndarray, v_entry8: np.ndarray,
    obq8: np.ndarray, c2_until: int, profit_bank: float, maker_fee: float, tick_size: float,
    base_dr6: np.ndarray, base_tp6: np.ndarray, base_vc6: np.ndarray, base_pv: np.ndarray,
    o6_cfg26: np.ndarray, o7_cfg26: np.ndarray, bull_cfg: np.ndarray,
    en_smart_ask: int, en_subtranche_v0: int, en_slow_bleed: int,
    apex_cfg: np.ndarray, o11_cfg12: np.ndarray, o12_cfg10: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]:
    """Order-12 Anti-Pennying & Iceberg-lite V0 (при нулевых o12_cfg10 == compute_order11_step)."""
    tb_p, tb_q, hv, ta_p, ta_q, regime_id, ac = compute_order11_step(
        t_sec, b1, a1, ema_5m, pred_row, l5_row, cs, imb,
        rng1h, rng6h, cr2h, cr6h, ret2h, pmp30m,
        v_cash8, v_pos8, v_avg8, v_entry8, obq8, c2_until, profit_bank, maker_fee, tick_size,
        base_dr6, base_tp6, base_vc6, base_pv, o6_cfg26, o7_cfg26, bull_cfg,
        en_smart_ask, en_subtranche_v0, en_slow_bleed, apex_cfg, o11_cfg12,
    )
    if b1 <= 1e-4 or a1 <= 1e-4 or len(o12_cfg10) < 10:
        return tb_p, tb_q, hv, ta_p, ta_q, regime_id, ac

    en_iceberg = int(o12_cfg10[0] + 0.5)
    en_dust = int(o12_cfg10[3] + 0.5)
    en_2t = int(o12_cfg10[8] + 0.5)
    if en_iceberg == 0 and en_dust == 0 and en_2t == 0:
        return tb_p, tb_q, hv, ta_p, ta_q, regime_id, ac

    if en_iceberg == 2 and tb_q[0] < 2.0 and v_pos8[0] * b1 >= 12.0 and v_cash8[0] * 0.99 >= 12.5:
        cr_p = float(pred_row[23]) if len(pred_row) > 23 else 0.0
        p_knf = float(pred_row[29]) if len(pred_row) > 29 else 0.0
        p_adv = float(pred_row[30]) if len(pred_row) > 30 else 0.0
        if cr_p < 0.035 and p_knf < 0.35 and p_adv < 0.45 and cs >= -0.005:
            si = tick_size if (a1 - b1) >= 2.3 * tick_size else 0.0
            c_rep = max(tick_size, math.floor(min(a1 - tick_size, v_avg8[0] + tick_size, b1 + si) / tick_size + 1e-9) * tick_size)
            q_rep = math.floor((v_cash8[0] * 0.99 / (c_rep * 1.0025)) * 10000.0) / 10000.0
            if q_rep >= 2.0 and q_rep * c_rep >= 12.0:
                hv[0], tb_p[0], tb_q[0] = 0, c_rep, q_rep

    if tb_q[0] >= 2.0 and tb_p[0] > tick_size:
        if en_2t == 1 and (a1 - b1) >= 1.9 * tick_size and (a1 - b1) < 2.3 * tick_size and bq1 >= float(o12_cfg10[9]):
            tb_p[0] = max(tick_size, math.floor((b1 + tick_size) / tick_size + 1e-9) * tick_size)
        if (en_dust == 1 or (en_dust == 2 and regime_id != 2)) and tb_p[0] > b1 + 0.5 * tick_size and bq1 < float(o12_cfg10[4]) and float(l5_row[0]) < 3.0 * float(o12_cfg10[4]):
            tb_p[0] = b1
        if en_iceberg >= 1:
            clip_u = float(o12_cfg10[1]) if float(o12_cfg10[1]) > 1.0 else (v_cash8[0] * max(0.05, min(1.0, float(o12_cfg10[2]))))
            q_cap = math.floor((min(v_cash8[0] * 0.99, clip_u) / (tb_p[0] * (1.0 + maker_fee))) * 10000.0) / 10000.0
            if q_cap >= 2.0 and q_cap * tb_p[0] >= 12.0 and q_cap < tb_q[0]:
                tb_q[0] = q_cap

    return tb_p, tb_q, hv, ta_p, ta_q, regime_id, ac


@njit(nogil=True)
def simulate_order4_fifo(
    b1_arr: np.ndarray,
    a1_arr: np.ndarray,
    bq1_arr: np.ndarray,
    aq1_arr: np.ndarray,
    sv_arr: np.ndarray,
    bv_arr: np.ndarray,
    l500_arr: np.ndarray,
    cross_arr: np.ndarray,
    preds_arr: np.ndarray,
    budget: float,
    shares: np.ndarray,
    drops: np.ndarray,
    tp_mins: np.ndarray,
    veto_crash: np.ndarray,
    hyst_bids: np.ndarray,
    hyst_ask: float,
    min_age_s: int,
    tau_ema_s: float,
    lead_v0_min: float,
    ret_v0_min: float,
    wave_gain: float,
    bounce_exit_pct: float,
    stale_hold_sec: int,
    recycle_share: float,
    imb_arr: np.ndarray | None = None,
    en_t2: int = 1,
    wide_spr_min: float = 0.00545,
    wide_imb_min: float = 0.14,
    wide_cross_min: float = 0.035,
    wide_tp: float = 0.00429,
    maker_fee: float = 0.0010,
    tick_size: float = 0.0001,
) -> tuple[float, float, float, int, int, int]:
    """Честный посекундный FIFO-симулятор 6 хранилищ (100% L1/L500 очередь, RTT=1s, 0 Same-Price Requote)."""
    n = len(b1_arr)
    v_cash = np.empty(N_VAULTS, dtype=np.float64)
    for v in range(N_VAULTS):
        v_cash[v] = budget * shares[v]
    v_pos = np.zeros(N_VAULTS, dtype=np.float64)
    v_avg = np.zeros(N_VAULTS, dtype=np.float64)
    v_entry_t = np.zeros(N_VAULTS, dtype=np.int64)
    profit_bank = 0.0

    ord_bp = np.zeros(N_VAULTS, dtype=np.float64)
    ord_bq = np.zeros(N_VAULTS, dtype=np.float64)
    ord_bqa = np.zeros(N_VAULTS, dtype=np.float64)
    ord_bqa0 = np.zeros(N_VAULTS, dtype=np.float64)
    ord_bt = np.zeros(N_VAULTS, dtype=np.int64)

    ord_ap = np.zeros(N_VAULTS, dtype=np.float64)
    ord_aq = np.zeros(N_VAULTS, dtype=np.float64)
    ord_aqa = np.zeros(N_VAULTS, dtype=np.float64)
    ord_at = np.zeros(N_VAULTS, dtype=np.int64)

    ema_5m = 0.5 * (float(b1_arr[0]) + float(a1_arr[0]))
    alpha_ema = 1.0 / max(10.0, tau_ema_s)

    n_fills = 0
    n_places = 0
    n_cancels = 0
    peak_eq = budget
    max_dd = 0.0

    for t in range(n):
        b1 = float(b1_arr[t])
        a1 = float(a1_arr[t])
        bq1 = float(bq1_arr[t])
        aq1 = float(aq1_arr[t])
        sv = float(sv_arr[t])
        bv = float(bv_arr[t])
        if b1 <= 1e-4 or a1 <= 1e-4:
            continue

        mid = 0.5 * (b1 + a1)
        ema_5m = (1.0 - alpha_ema) * ema_5m + alpha_ema * mid

        rem_sv = sv
        for v in range(N_VAULTS):
            if ord_bq[v] > 1e-6 and ord_bt[v] <= t:
                crossed = a1 < ord_bp[v] - 0.1 * tick_size
                touched = b1 <= ord_bp[v] + 0.1 * tick_size
                if crossed or (touched and rem_sv > 0.0):
                    avail = rem_sv + (0.12 * bq1 if crossed else 0.0)
                    dr = min(ord_bqa[v], avail)
                    ord_bqa[v] -= dr
                    avail -= dr
                    rem_sv = max(0.0, rem_sv - dr)
                    if avail > 1e-6 and ord_bqa[v] <= 1e-6:
                        fq = min(ord_bq[v], avail)
                        c_raw = fq * ord_bp[v]
                        c_tot = c_raw * (1.0 + maker_fee)
                        if c_tot <= v_cash[v] + 1e-4:
                            if v_pos[v] < 1e-5:
                                v_entry_t[v] = t
                            np_q = v_pos[v] + fq
                            v_avg[v] = (v_pos[v] * v_avg[v] + c_raw) / np_q
                            v_pos[v] = np_q
                            v_cash[v] = max(0.0, v_cash[v] - c_tot)
                            ord_bq[v] -= fq
                            rem_sv = max(0.0, rem_sv - fq)
                            n_fills += 1
                            if ord_bq[v] < 2.0 or ord_bq[v] * ord_bp[v] < 12.0:
                                ord_bq[v] = 0.0
                                ord_bp[v] = 0.0

        rem_bv = bv
        for v in range(N_VAULTS):
            if ord_aq[v] > 1e-6 and ord_at[v] <= t:
                crossed = b1 > ord_ap[v] + 0.1 * tick_size
                touched = a1 >= ord_ap[v] - 0.1 * tick_size
                if crossed or (touched and rem_bv > 0.0):
                    avail = rem_bv + (0.12 * aq1 if crossed else 0.0)
                    dr = min(ord_aqa[v], avail)
                    ord_aqa[v] -= dr
                    avail -= dr
                    rem_bv = max(0.0, rem_bv - dr)
                    if avail > 1e-6 and ord_aqa[v] <= 1e-6:
                        fq = min(ord_aq[v], min(v_pos[v], avail))
                        if fq > 1e-6:
                            rev_net = fq * ord_ap[v] * (1.0 - maker_fee)
                            cost_basis = fq * v_avg[v] * (1.0 + maker_fee)
                            profit_bank = max(0.0, profit_bank + (rev_net - cost_basis))
                            v_cash[v] += rev_net
                            v_pos[v] = max(0.0, v_pos[v] - fq)
                            if v_pos[v] < 1e-5:
                                v_avg[v] = 0.0
                                v_entry_t[v] = 0
                            ord_aq[v] -= fq
                            rem_bv = max(0.0, rem_bv - fq)
                            n_fills += 1
                            if ord_aq[v] < 2.0:
                                ord_aq[v] = 0.0
                                ord_ap[v] = 0.0

        imb_t = float(imb_arr[t]) if imb_arr is not None else 0.0
        tb_px, tb_q, h_veto, ta_px, ta_q = compute_vault6_step(
            t, b1, a1, ema_5m, preds_arr[t], l500_arr[t], float(cross_arr[t]),
            v_cash, v_pos, v_avg, v_entry_t, profit_bank, maker_fee, tick_size,
            drops, tp_mins, veto_crash, lead_v0_min, ret_v0_min, wave_gain,
            bounce_exit_pct, stale_hold_sec, recycle_share,
            imb_t, en_t2, wide_spr_min, wide_imb_min, wide_cross_min, wide_tp,
        )

        for v in range(N_VAULTS):
            if ord_bq[v] > 1e-6:
                must_evac = (h_veto[v] == 1) or (v_pos[v] * b1 >= 12.0) or (ord_bp[v] >= a1 - 0.1 * tick_size)
                if v == 0:
                    drift_ok = ((t - ord_bt[0]) >= 20) and (tb_q[0] >= 2.0) and (abs(tb_px[0] - ord_bp[0]) >= 2.0 * tick_size)
                else:
                    age_ok = (t - ord_bt[v]) >= min_age_s
                    q_prog = 1.0 - (ord_bqa[v] / max(ord_bqa0[v], 10.0))
                    eff_hb = hyst_bids[v] * (1.0 + 0.8 * max(0.0, q_prog))
                    same_px = abs(tb_px[v] - ord_bp[v]) < 0.5 * tick_size
                    drift_ok = age_ok and (tb_q[v] >= 2.0) and (not same_px) and (abs(tb_px[v] - ord_bp[v]) / b1 > eff_hb)
                if must_evac or drift_ok:
                    ord_bq[v] = 0.0
                    ord_bp[v] = 0.0
                    n_cancels += 1

            if ord_bq[v] <= 1e-6 and tb_q[v] >= 2.0 and tb_px[v] > tick_size:
                ord_bp[v] = tb_px[v]
                ord_bq[v] = tb_q[v]
                df = max(0.0, (b1 - tb_px[v]) / b1)
                qa0 = 0.0 if tb_px[v] > b1 + 0.5 * tick_size else _interp_l500_bid_ahead(l500_arr[t], df, bq1)
                ord_bqa[v] = qa0
                ord_bqa0[v] = qa0
                ord_bt[v] = t + 1
                n_places += 1

            if ord_aq[v] > 1e-6:
                no_p = v_pos[v] < 2.0
                over_q = ord_aq[v] > v_pos[v] + 1e-5
                req_age_a = 20 if v == 0 else 45
                topup = (v_pos[v] - ord_aq[v] >= 4.0) and ((t - ord_at[v]) >= req_age_a)
                same_a = abs(ta_px[v] - ord_ap[v]) < 0.5 * tick_size
                diff_a = abs(ta_px[v] - ord_ap[v]) / a1 if ta_px[v] > tick_size else 0.0
                if no_p or over_q or topup or ((t - ord_at[v]) >= req_age_a and (not same_a) and diff_a > hyst_ask):
                    ord_aq[v] = 0.0
                    ord_ap[v] = 0.0
                    n_cancels += 1

            if ord_aq[v] <= 1e-6 and ta_q[v] >= 2.0 and ta_px[v] > tick_size:
                ord_ap[v] = ta_px[v]
                ord_aq[v] = min(v_pos[v], ta_q[v])
                ord_aqa[v] = 0.0 if ta_px[v] < a1 - 0.5 * tick_size else aq1
                ord_at[v] = t + 1
                n_places += 1

        tot_c = 0.0
        tot_p = 0.0
        for v in range(N_VAULTS):
            tot_c += v_cash[v]
            tot_p += v_pos[v]
        eq = tot_c + tot_p * b1
        if eq > peak_eq:
            peak_eq = eq
        dd = (peak_eq - eq) / max(peak_eq, 1.0)
        if dd > max_dd:
            max_dd = dd

    tot_c = 0.0
    tot_p = 0.0
    for v in range(N_VAULTS):
        tot_c += v_cash[v]
        tot_p += v_pos[v]
    final_eq = tot_c + tot_p * float(b1_arr[-1])
    return (final_eq / budget - 1.0) * 100.0, max_dd * 100.0, profit_bank, n_fills, n_places, n_cancels


def main() -> None:
    f_npz = np.load(CACHE_DIR / "order4_wf14d_dec.npz", mmap_mode="r")
    preds = np.asarray(f_npz["preds"], dtype=np.float64)
    eval_rel = int(f_npz["eval_start_rel"])
    abs_start = SUBCENT_START + eval_rel
    lob = np.load(CACHE_DIR / "rl_guard_lob_cache_600h.npz", mmap_mode="r")
    obs128 = np.load(CACHE_DIR / "rl_hybrid_market_obs_128d.npz", mmap_mode="r")["market_obs_128d"]
    l500 = np.load(CACHE_DIR / "rl_l500_safetrade_16d.npz", mmap_mode="r")["l500_ladder_16d"]
    cross_all = 0.70 * np.asarray(obs128[abs_start:, 103], dtype=np.float64) + 0.30 * np.asarray(obs128[abs_start:, 12], dtype=np.float64)
    imb_all = np.asarray(obs128[abs_start:, 3], dtype=np.float64)

    cfg = Order4Params()
    for tag, s0, s1 in (("Dev_Days0_7", 0, 7 * 86400), ("Blind_D1_D7", 7 * 86400, 14 * 86400)):
        r7, dd7, pb7, fl7, pl7, cn7 = simulate_order4_fifo(
            np.asarray(lob["bid_p"][abs_start + s0 : abs_start + s1, 0], dtype=np.float64),
            np.asarray(lob["ask_p"][abs_start + s0 : abs_start + s1, 0], dtype=np.float64),
            np.asarray(lob["bid_q"][abs_start + s0 : abs_start + s1, 0], dtype=np.float64),
            np.asarray(lob["ask_q"][abs_start + s0 : abs_start + s1, 0], dtype=np.float64),
            np.asarray(lob["sell_vol"][abs_start + s0 : abs_start + s1], dtype=np.float64),
            np.asarray(lob["buy_vol"][abs_start + s0 : abs_start + s1], dtype=np.float64),
            np.asarray(l500[eval_rel + s0 : eval_rel + s1], dtype=np.float64),
            cross_all[s0:s1], preds[s0:s1], 1158.8,
            np.array(cfg.shares), np.array(cfg.drops), np.array(cfg.tp_mins),
            np.array(cfg.veto_crash), np.array(cfg.hyst_bids), cfg.hyst_ask,
            cfg.min_quote_age_s, cfg.tau_ema_s, cfg.lead_v0_min, cfg.ret_v0_min,
            cfg.wave_gain, cfg.bounce_exit_pct, cfg.stale_hold_sec, cfg.recycle_profit_share,
            imb_all[s0:s1], cfg.enable_t2_widespr, cfg.wide_spr_min, cfg.wide_imb_min, cfg.wide_cross_min, cfg.wide_tp,
        )
        print(f"Order-4 v2 Champion [{tag:13s} | $1158.8]: PnL={r7:+6.2f}% | MaxDD={dd7:5.2f}% | Bank=${pb7:6.1f} | F={fl7} | C={cn7}")


if __name__ == "__main__":
    main()
