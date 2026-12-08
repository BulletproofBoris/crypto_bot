#!/usr/bin/env python3
"""
_tools/order4_live_bridge.py
================================================================================
Боевой CPU-мост Order-4 v2 (Dual-Engine Direct Optimal Control + T2 Wide-Spread):
  1. Поддерживает строго каузальные кольцевые буферы за 12ч (`mid_ring`, `sv_ring`,
     `bv_ring`, `cross_s_ring`, `spr_ring`) и вычисляет точную 160D матрицу
     физических признаков (идентичную `build_order4_causal_features` в
     `_tools/order4_physical_forecaster.py`).
  2. Выполняет инференс 13 бустеров XGBoost (`models/prl/order4_forecaster/live_head/*.ubj`)
     на CPU в 25D-вектор физических квантильных и объёмных прогнозов.
  3. Вызывает скомпилированный решатель `compute_vault6_step` по параметрам из
     `models/prl/order4_forecaster/order4_champion_passport.json`, гарантируя
     истинный побитовый паритет `0.00e+00` между GPU/Numba-симулятором и боем.
================================================================================
"""
from __future__ import annotations

from collections import deque
from dataclasses import fields
import json
import math
from pathlib import Path

import numpy as np
import xgboost as xgb

from _tools.order4_optimal_control_engine import (
    N_VAULTS,
    Order4Params,
    apply_calm_turbo_overlay,
    compute_order8_trinity_step,
    compute_order9_sovereign_step,
    compute_order10_apex_step,
    compute_order12_step,
    compute_vault6_step,
    should_cancel_bid_order10,
    should_cancel_bid_order12,
)

K_EV = 32
D_EV = 24
OBS_EV_IDX = (103, 12, 3, 1, 9, 11, 18)
X160_EV_IDX = (128, 130, 132, 136, 148, 152)


def _build_shares8_np(base_sh6: np.ndarray, en_sub: int, w0a: float, w0b: float) -> np.ndarray:
    sh8 = np.zeros(8, dtype=np.float64)
    v0_tot = float(base_sh6[0])
    if en_sub == 1:
        wa = min(0.80, max(0.20, w0a))
        wb = min(0.95 - wa, max(0.05, w0b))
        wc = max(0.0, 1.0 - wa - wb)
        sh8[0], sh8[1], sh8[2] = v0_tot * wa, v0_tot * wb, v0_tot * wc
    else:
        sh8[0] = v0_tot
    sh8[3:8] = base_sh6[1:6]
    s = float(sh8.sum())
    return sh8 / s if s > 0.0 else sh8


def _build_hb8_np(base_hb6: np.ndarray) -> np.ndarray:
    hb8 = np.empty(8, dtype=np.float64)
    hb8[0] = base_hb6[0]
    hb8[1] = base_hb6[0] * 3.0 if base_hb6[0] < 0.0005 else base_hb6[0]
    hb8[2] = base_hb6[0] * 6.0 if base_hb6[0] < 0.0005 else base_hb6[0]
    hb8[3:8] = base_hb6[1:6]
    return hb8


def _causal_glu_conv1d_np(x: np.ndarray, w: np.ndarray, b: np.ndarray, dilation: int) -> np.ndarray:
    _, C, L = x.shape
    pad = 2 * dilation
    xp = np.pad(x, ((0, 0), (0, 0), (pad, 0)), mode="constant")
    uv = (
        np.einsum("oi,bit->bot", w[:, :, 0], xp[:, :, :L])
        + np.einsum("oi,bit->bot", w[:, :, 1], xp[:, :, dilation : dilation + L])
        + np.einsum("oi,bit->bot", w[:, :, 2], xp[:, :, 2 * dilation : 2 * dilation + L])
        + b[None, :, None]
    )
    u, v = uv[:, :C, :], uv[:, C:, :]
    return u * (np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(v, -40.0, 40.0))))


def predict_eventseq16_numpy(X_160: np.ndarray, E_seq_32x24: np.ndarray, npz_data: dict) -> np.ndarray:
    """Чистый CPU NumPy-инференс Calibrated EventSeqNet16 (0 зависимостей от PyTorch на VPS)."""
    def _ln(z: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
        m = z.mean(axis=-1, keepdims=True)
        v = ((z - m) ** 2).mean(axis=-1, keepdims=True)
        return ((z - m) / np.sqrt(v + np.float32(1e-5))) * w + b

    def _silu(z: np.ndarray) -> np.ndarray:
        return z / (np.float32(1.0) + np.exp(-np.clip(z, -40.0, 40.0)))

    x_norm = np.clip((X_160.astype(np.float32) - npz_data["x_mu"]) / npz_data["x_sd"], -10.0, 10.0).astype(np.float32)
    e_norm = ((E_seq_32x24.astype(np.float32) - npz_data["ev_mu"]) / npz_data["ev_sd"]).astype(np.float32)
    n_seeds = int(npz_data["n_seeds"])
    raw_acc = np.zeros((x_norm.shape[0], 16), dtype=np.float32)
    for s_idx in range(n_seeds):
        p = f"s{s_idx}_"
        hx = _silu(_ln(x_norm @ npz_data[p + "x_in_w"].T + npz_data[p + "x_in_b"], npz_data[p + "x_ln0_w"], npz_data[p + "x_ln0_b"]))
        hx = _ln(hx + _silu(hx @ npz_data[p + "g1_w"].T + npz_data[p + "g1_b"]) * (hx @ npz_data[p + "v1_w"].T + npz_data[p + "v1_b"]), npz_data[p + "n1_w"], npz_data[p + "n1_b"])
        hx = _ln(hx + _silu(hx @ npz_data[p + "g2_w"].T + npz_data[p + "g2_b"]) * (hx @ npz_data[p + "v2_w"].T + npz_data[p + "v2_b"]), npz_data[p + "n2_w"], npz_data[p + "n2_b"])
        he = _silu(_ln(e_norm @ npz_data[p + "ev_in_w"].T + npz_data[p + "ev_in_b"], npz_data[p + "ev_ln0_w"], npz_data[p + "ev_ln0_b"]))
        hec = he.transpose(0, 2, 1)
        hec = hec + _causal_glu_conv1d_np(hec, npz_data[p + "c1_w"], npz_data[p + "c1_b"], 1)
        hec = hec + _causal_glu_conv1d_np(hec, npz_data[p + "c2_w"], npz_data[p + "c2_b"], 3)
        hev = _ln(hec.transpose(0, 2, 1), npz_data[p + "ev_ln_out_w"], npz_data[p + "ev_ln_out_b"])
        q = hx @ npz_data[p + "q_w"].T + npz_data[p + "q_b"]
        k = hev @ npz_data[p + "k_w"].T + npz_data[p + "k_b"]
        v = hev @ npz_data[p + "v_w"].T + npz_data[p + "v_b"]
        sc = (q[:, None, :] * k).sum(axis=-1) / np.float32(8.0)
        sc -= sc.max(axis=-1, keepdims=True)
        ex = np.exp(sc)
        ctx = ((ex / ex.sum(axis=-1, keepdims=True))[:, :, None] * v).sum(axis=1)
        zf = _silu(_ln(np.concatenate([hx, ctx, hev[:, -1, :]], axis=-1) @ npz_data[p + "fuse_fc_w"].T + npz_data[p + "fuse_fc_b"], npz_data[p + "fuse_ln_w"], npz_data[p + "fuse_ln_b"]))
        raw_acc += (zf @ npz_data[p + "head_w"].T + npz_data[p + "head_b"]) / np.float32(n_seeds)

    out = np.empty_like(raw_acc, dtype=np.float32)
    out[:, :3] = (raw_acc[:, :3] + npz_data["cal_bias"][:3]) / np.float32(100.0)
    out[:, 3:] = np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(raw_acc[:, 3:] * npz_data["cal_scale"][3:] + npz_data["cal_bias"][3:], -40.0, 40.0)))
    return out

BASE_DIR = Path(__file__).resolve().parent.parent
LIVE_HEAD_DIR = BASE_DIR / "models" / "prl" / "order4_forecaster" / "live_head"
PASSPORT_PATH = BASE_DIR / "models" / "prl" / "order4_forecaster" / "order4_champion_passport.json"
T16_TO_38 = (7, 8, 9, 23, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37)
_O4_PV = np.array([0.2191, 0.0, 0.243, 0.00135, 5311.0, 0.50, 0.00545, 0.14, 0.035, 0.00429, 0.64, 0.68, 0.16], dtype=np.float64)


def predict_swiglu16_numpy(X_160: np.ndarray, npz_data: dict) -> np.ndarray:
    """Чистый NumPy-инференс 3-сидового SwiGLUNet(160, 256, 16) на CPU без зависимости от PyTorch."""
    x_norm = (X_160.astype(np.float32) - npz_data["mu"]) / npz_data["sd"]
    acc = np.zeros((x_norm.shape[0], 16), dtype=np.float32)

    def _ln(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
        m = x.mean(axis=-1, keepdims=True)
        v = ((x - m) ** 2).mean(axis=-1, keepdims=True)
        return ((x - m) / np.sqrt(v + np.float32(1e-5))) * w + b

    def _silu(x: np.ndarray) -> np.ndarray:
        return x / (np.float32(1.0) + np.exp(-np.clip(x, -40.0, 40.0)))

    for s in range(3):
        p = f"s{s}_"
        h = x_norm @ npz_data[p + "in_w"].T + npz_data[p + "in_b"]
        h = _silu(_ln(h, npz_data[p + "in_ln_w"], npz_data[p + "in_ln_b"]))
        g1 = _silu(h @ npz_data[p + "g1_w"].T + npz_data[p + "g1_b"])
        v1 = h @ npz_data[p + "v1_w"].T + npz_data[p + "v1_b"]
        h = _ln(h + g1 * v1, npz_data[p + "n1_w"], npz_data[p + "n1_b"])
        g2 = _silu(h @ npz_data[p + "g2_w"].T + npz_data[p + "g2_b"])
        v2 = h @ npz_data[p + "v2_w"].T + npz_data[p + "v2_b"]
        h = _ln(h + g2 * v2, npz_data[p + "n2_w"], npz_data[p + "n2_b"])
        out = h @ npz_data[p + "head_w"].T + npz_data[p + "head_b"]
        out[:, :3] = out[:, :3] / np.float32(100.0)
        out[:, 3:] = np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(out[:, 3:], -40.0, 40.0)))
        acc += out / np.float32(3.0)
    return acc


class Order4LiveEngine:
    """Пошаговый боевой движок Order-4..8 Trinity (160D -> 38D TeacherBlend -> 6 Vaults) с паритетом 0.00e+00."""

    def __init__(self, passport_path: Path = PASSPORT_PATH, live_head_dir: Path = LIVE_HEAD_DIR) -> None:
        doc = json.loads(passport_path.read_text(encoding="utf-8"))
        raw_cfg = doc.get("config") or doc.get("params") or {}
        valid_keys = {f.name for f in fields(Order4Params)}
        filt_cfg = {
            k: (tuple(v) if isinstance(v, list) else v)
            for k, v in raw_cfg.items()
            if k in valid_keys
        }
        self.params = Order4Params(**filt_cfg)
        self.drops = np.asarray(self.params.drops, dtype=np.float64)
        self.base_tp_mins = np.asarray(self.params.tp_mins, dtype=np.float64)
        self.tp_mins = np.asarray(self.params.tp_mins, dtype=np.float64)
        if int(getattr(self.params, "enable_calm_turbo", 0)) == 1:
            self.tp_mins = self.tp_mins * float(self.params.ct_tp_mult)
        self.veto_crash = np.asarray(self.params.veto_crash, dtype=np.float64)
        self.shares = np.asarray(self.params.shares, dtype=np.float64)
        self.enable_order8 = int(getattr(self.params, "enable_order8_trinity", 0)) == 1
        self.enable_order9 = int(getattr(self.params, "enable_order9_sovereign", 0)) == 1
        self.enable_order10 = int(getattr(self.params, "enable_order10_apex", 0)) == 1
        self.en_soft_regime = int(getattr(self.params, "en_soft_regime", 0))
        self.en_vault_pool = int(getattr(self.params, "en_vault_pool", 0))
        self.pool_v2_frac = float(getattr(self.params, "pool_v2_frac", 0.35))
        self.en_smart_ask = int(getattr(self.params, "en_smart_ask", 0))
        self.evseq_weight = float(getattr(self.params, "evseq_weight", 0.0))
        self.en_subtranche_v0 = int(getattr(self.params, "en_subtranche_v0", 0))
        self.en_slow_bleed = int(getattr(self.params, "en_slow_bleed", 0))
        self.en_queue_ev = int(getattr(self.params, "en_queue_ev", 0))
        self.apex_cfg17 = np.asarray(self.params.apex_cfg17, dtype=np.float64)
        self.o11_cfg12 = np.asarray(raw_cfg.get("o11_cfg12", [0.0]*12), dtype=np.float64)
        self.o12_cfg10 = np.asarray(raw_cfg.get("o12_cfg10", [0.0]*10), dtype=np.float64)
        self.n_slots = 8 if (self.enable_order10 and self.en_subtranche_v0 >= 1) else N_VAULTS
        if self.enable_order10 and self.en_subtranche_v0 >= 1:
            self.shares8 = _build_shares8_np(self.shares, self.en_subtranche_v0, float(self.apex_cfg17[0]), float(self.apex_cfg17[1]))
            self.hb8 = _build_hb8_np(np.asarray(self.params.hyst_bids, dtype=np.float64))
        else:
            self.shares8 = _build_shares8_np(self.shares, 0, 1.0, 0.0)
            self.hb8 = _build_hb8_np(np.asarray(self.params.hyst_bids, dtype=np.float64))
        self.v0_borrowed_v2: float = 0.0
        self.o6_cfg26 = np.asarray(self.params.o6_cfg26, dtype=np.float64)
        self.o7_cfg26 = np.asarray(self.params.o7_cfg26, dtype=np.float64)
        self.bull_cfg10 = np.asarray(self.params.bull_cfg10, dtype=np.float64)
        self.last_active_cfg26 = self.o6_cfg26
        self.last_regime_id: int = 0
        self.last_macro_calm: int = 0
        self.c2_until: int = -1
        self._pred_warmed: bool = False

        self.models: list[tuple[int, xgb.Booster]] = []
        for ubj_path in sorted(live_head_dir.glob("o4_*.ubj")):
            col_off = int(ubj_path.name.split("_")[1])
            bst = xgb.Booster()
            bst.load_model(str(ubj_path))
            bst.set_param({"device": "cpu", "nthread": 2})
            self.models.append((col_off, bst))

        self.dx_models: list[tuple[int, xgb.Booster]] = []
        for dx_path in sorted(live_head_dir.glob("dx_*.ubj")):
            coff = int(dx_path.name.split("_")[1])
            bst = xgb.Booster()
            bst.load_model(str(dx_path))
            bst.set_param({"device": "cpu", "nthread": 2})
            self.dx_models.append((coff, bst))

        nn_path = live_head_dir / "o8_neural16_3seed.npz"
        self.nn_weights: dict[str, np.ndarray] | None = None
        if nn_path.exists():
            with np.load(nn_path) as znn:
                self.nn_weights = {k: np.asarray(znn[k], dtype=np.float32) for k in znn.files}

        ev_path = live_head_dir / "o10_eventseq16_3seed.npz"
        self.evseq_weights: dict[str, np.ndarray] | None = None
        if ev_path.exists():
            with np.load(ev_path) as zev:
                self.evseq_weights = {k: np.asarray(zev[k], dtype=np.float32) for k in zev.files}

        self.mid_ring: deque[float] = deque(maxlen=43200)
        self.sv_ring: deque[float] = deque(maxlen=60)
        self.bv_ring: deque[float] = deque(maxlen=60)
        self.cross_s_ring: deque[float] = deque(maxlen=61)
        self.spr_ring: deque[float] = deque(maxlen=900)
        self.cr2h_ring: deque[float] = deque(maxlen=7200)
        self.cr6h_ring: deque[float] = deque(maxlen=21600)
        self.pmp30m_ring: deque[float] = deque(maxlen=1800)
        self._mid_buf = np.zeros(86400, dtype=np.float32)
        self._mid_pos = 0
        self._mid_synced_id: int = -1
        self._spr_sum: float = 0.0
        self._cr2h_sum: float = 0.0
        self._cr6h_sum: float = 0.0
        self._pmp_sum: float = 0.0
        self._sum_tick: int = 0
        self.ev_ring: deque[tuple[int, float, np.ndarray]] = deque(maxlen=K_EV)
        self._last_ev_raw: tuple[float, float, float, float, float] | None = None
        self._last_ev_t: int = -1
        self._last_ev_mid: float = 0.0
        self.n_seen: int = 0
        self.ema_5m: float | None = None
        self.alpha_ema = 1.0 / max(10.0, float(self.params.tau_ema_s))
        self.feat_buf = np.zeros((1, 160), dtype=np.float32)
        self.pred_buf = np.zeros(38, dtype=np.float64)
        self.last_p_fill_b0 = 0.0
        self.last_p_edge_pos = 0.0
        self.last_p_qsurv = 0.0

    def warmup_history(
        self,
        b1_hist: np.ndarray,
        a1_hist: np.ndarray,
        obs128_hist: np.ndarray | None = None,
        sv_hist: np.ndarray | None = None,
        bv_hist: np.ndarray | None = None,
        init_ema_5m: float | None = None,
        pred_hist: np.ndarray | None = None,
        bq1_hist: np.ndarray | None = None,
        aq1_hist: np.ndarray | None = None,
        l500_hist: np.ndarray | None = None,
        X160_hist: np.ndarray | None = None,
        t_start_sec: int = 0,
    ) -> None:
        """Прогревает каузальные кольцевые буферы за 12ч и `ema_5m` для побитового старта."""
        self.mid_ring.clear()
        self.sv_ring.clear()
        self.bv_ring.clear()
        self.cross_s_ring.clear()
        self.spr_ring.clear()
        self.cr2h_ring.clear()
        self.cr6h_ring.clear()
        self.pmp30m_ring.clear()
        self.ev_ring.clear()
        self._last_ev_raw = None
        self._last_ev_t = -1
        self._last_ev_mid = 0.0
        self._pred_warmed = False

        n_h = len(b1_hist)
        self.n_seen = n_h
        b1_f32 = np.asarray(b1_hist, dtype=np.float32)
        a1_f32 = np.asarray(a1_hist, dtype=np.float32)
        mid_f32 = np.maximum(0.5 * (b1_f32 + a1_f32), 1e-4).astype(np.float32)
        for v in mid_f32[-43200:]:
            self.mid_ring.append(float(v))

        spr_f32 = np.clip((a1_f32[-900:] - b1_f32[-900:]) / mid_f32[-900:], 0.0, 0.08).astype(np.float32)
        for v in spr_f32:
            self.spr_ring.append(float(v))

        if sv_hist is not None and bv_hist is not None:
            for v in np.maximum(0.0, np.asarray(sv_hist[-60:], dtype=np.float64)):
                self.sv_ring.append(float(v))
            for v in np.maximum(0.0, np.asarray(bv_hist[-60:], dtype=np.float64)):
                self.bv_ring.append(float(v))

        if obs128_hist is not None and len(obs128_hist) > 0:
            o_tail = obs128_hist[-61:]
            cs_tail = (0.50 * o_tail[:, 103] + 0.25 * o_tail[:, 12] + 0.15 * o_tail[:, 96] + 0.10 * o_tail[:, 100]).astype(np.float32)
            for v in cs_tail:
                self.cross_s_ring.append(float(v))

        if init_ema_5m is not None:
            self.ema_5m = float(init_ema_5m)
        elif n_h > 0:
            ema = 0.5 * (float(b1_hist[0]) + float(a1_hist[0]))
            for k in range(n_h):
                m_k = 0.5 * (float(b1_hist[k]) + float(a1_hist[k]))
                ema = (1.0 - self.alpha_ema) * ema + self.alpha_ema * m_k
            self.ema_5m = ema

        self._mid_synced_id = -1
        self._spr_sum = float(sum(self.spr_ring))
        self._cr2h_sum = float(sum(self.cr2h_ring))
        self._cr6h_sum = float(sum(self.cr6h_ring))
        self._pmp_sum = float(sum(self.pmp30m_ring))
        self._sum_tick = 0

        if pred_hist is not None and len(pred_hist) > 0:
            ph = np.asarray(pred_hist, dtype=np.float64)
            for v in ph[-21600:, 23]:
                self.cr6h_ring.append(float(v))
            for v in ph[-7200:, 23]:
                self.cr2h_ring.append(float(v))
            for v in ph[-1800:, 24]:
                self.pmp30m_ring.append(float(v))
            self._pred_warmed = True

        if (self.enable_order10 and self.evseq_weight > 0.0) and n_h > 0:
            m_ev_w = min(600, n_h)
            i0 = n_h - m_ev_w
            obs_def = np.zeros(128, dtype=np.float32)
            x_def = np.zeros(160, dtype=np.float32)
            for j in range(m_ev_w):
                idx_h = i0 + j
                t_j = int(t_start_sec + idx_h)
                ob_j = obs128_hist[idx_h] if obs128_hist is not None and idx_h < len(obs128_hist) else obs_def
                x_j = X160_hist[idx_h] if X160_hist is not None and idx_h < len(X160_hist) else x_def
                bq_j = float(bq1_hist[idx_h]) if bq1_hist is not None and idx_h < len(bq1_hist) else 0.0
                aq_j = float(aq1_hist[idx_h]) if aq1_hist is not None and idx_h < len(aq1_hist) else 0.0
                sv_j = float(sv_hist[idx_h]) if sv_hist is not None and idx_h < len(sv_hist) else 0.0
                bv_j = float(bv_hist[idx_h]) if bv_hist is not None and idx_h < len(bv_hist) else 0.0
                self._update_event_ring(t_j, float(b1_hist[idx_h]), float(a1_hist[idx_h]), bq_j, aq_j, sv_j, bv_j, ob_j, x_j)

    def _get_mid_view(self) -> np.ndarray:
        mr = self.mid_ring
        n_m = len(mr)
        if n_m == 0:
            return self._mid_buf[:0]
        cur_id = id(mr)
        if self._mid_synced_id != cur_id or self._mid_pos < n_m:
            if n_m <= 43200:
                self._mid_buf[:n_m] = np.fromiter(mr, dtype=np.float32, count=n_m)
                self._mid_pos = n_m
            self._mid_synced_id = cur_id
        return self._mid_buf[self._mid_pos - n_m : self._mid_pos]

    def _append_mid_fast(self, val: float) -> None:
        self._get_mid_view()
        self.mid_ring.append(val)
        if self._mid_pos >= 86400:
            self._mid_buf[:43200] = self._mid_buf[43200:86400]
            self._mid_pos = 43200
        self._mid_buf[self._mid_pos] = np.float32(val)
        self._mid_pos += 1

    def build_step_features_160d(
        self,
        obs128_row: np.ndarray,
        l500_row: np.ndarray,
        b1: float,
        a1: float,
        sv: float | None = None,
        bv: float | None = None,
        update_ring: bool = True,
    ) -> np.ndarray:
        """Собирает 160D-вектор признаков на 1 тик (побитово идентично build_order4_causal_features)."""
        b1_f32 = np.float32(b1)
        a1_f32 = np.float32(a1)
        mid_f32 = np.float32(max(float(np.float32(0.5) * (b1_f32 + a1_f32)), 1e-4))
        spr_f32 = np.float32(min(0.08, max(0.0, float((a1_f32 - b1_f32) / mid_f32))))
        o_f32 = np.asarray(obs128_row, dtype=np.float32)
        cross_s_f32 = np.float32(
            0.50 * float(o_f32[103]) + 0.25 * float(o_f32[12]) + 0.15 * float(o_f32[96]) + 0.10 * float(o_f32[100])
        )

        if update_ring or not self.mid_ring:
            self._append_mid_fast(float(mid_f32))
            if len(self.spr_ring) == 900:
                self._spr_sum -= float(self.spr_ring[0])
            self.spr_ring.append(float(spr_f32))
            self._spr_sum += float(spr_f32)
            self.cross_s_ring.append(float(cross_s_f32))
            if sv is not None and bv is not None:
                self.sv_ring.append(max(0.0, float(np.float32(sv))))
                self.bv_ring.append(max(0.0, float(np.float32(bv))))
            self.n_seen += 1
            m64 = 0.5 * (float(b1) + float(a1))
            self.ema_5m = m64 if self.ema_5m is None else ((1.0 - self.alpha_ema) * self.ema_5m + self.alpha_ema * m64)

        X = self.feat_buf
        X[0, :128] = o_f32
        l5 = np.asarray(l500_row, dtype=np.float32)
        sell_1h = max(float(l5[14]), 300.0)
        buy_1h = max(float(l5[15]), 300.0)
        flow_1h = 0.5 * (sell_1h + buy_1h)

        X[0, 128] = math.log1p(max(0.0, float(l5[0])) / sell_1h)
        X[0, 129] = math.log1p(max(0.0, float(l5[1])) / sell_1h)
        X[0, 130] = math.log1p(max(0.0, float(l5[2])) / sell_1h)
        X[0, 131] = math.log1p(max(0.0, float(l5[4])) / sell_1h)
        X[0, 132] = math.log1p(max(0.0, float(l5[7])) / buy_1h)
        X[0, 133] = math.log1p(max(0.0, float(l5[8])) / buy_1h)
        X[0, 134] = math.log1p(max(0.0, float(l5[9])) / buy_1h)
        X[0, 135] = math.log1p(max(0.0, float(l5[11])) / buy_1h)

        X[0, 136] = (float(l5[1]) - float(l5[8])) / (float(l5[1]) + float(l5[8]) + 200.0)
        X[0, 137] = (float(l5[2]) - float(l5[9])) / (float(l5[2]) + float(l5[9]) + 500.0)
        X[0, 138] = (float(l5[4]) - float(l5[10])) / (float(l5[4]) + float(l5[10]) + 1000.0)
        ww_px = float(l5[12])
        X[0, 139] = min(0.12, max(0.0, float((b1_f32 - np.float32(ww_px)) / mid_f32))) if (ww_px > 1e-4 and ww_px < float(b1_f32)) else 0.12

        arr_ring = self._get_mid_view()
        for ci, w_sec in ((140, 900), (141, 3600), (142, 14400), (143, 43200)):
            win_s = arr_ring[-min(len(arr_ring), w_sec) :]
            mn_w = win_s.min()
            mx_w = win_s.max()
            rng_w = np.float32(max(float(mx_w - mn_w), 1e-4))
            X[0, ci] = (mid_f32 - mn_w) / rng_w
            if w_sec == 3600:
                X[0, 144] = rng_w / mid_f32
            elif w_sec == 14400:
                X[0, 145] = rng_w / mid_f32

        X[0, 146] = spr_f32
        X[0, 147] = math.log1p(flow_1h * float(mid_f32) / 1000.0)

        if sv is not None and bv is not None and len(self.sv_ring) > 0:
            sv60 = np.float32(sum(self.sv_ring))
            bv60 = np.float32(sum(self.bv_ring))
            X[0, 148] = math.log1p(float(sv60) / max(sell_1h / 60.0, 10.0))
            X[0, 149] = math.log1p(float(bv60) / max(buy_1h / 60.0, 10.0))
        else:
            X[0, 148] = 0.0
            X[0, 149] = 0.0
        X[0, 150] = X[0, 148] - X[0, 149]

        cs_len = len(self.cross_s_ring)
        cs_15 = np.float32(self.cross_s_ring[-16] if cs_len >= 16 else self.cross_s_ring[0])
        cs_60 = np.float32(self.cross_s_ring[-61] if cs_len >= 61 else self.cross_s_ring[0])
        X[0, 151] = cross_s_f32
        X[0, 152] = cross_s_f32 - cs_15
        X[0, 153] = cross_s_f32 - cs_60

        denom_spr = min(900.0, float(max(1, self.n_seen)))
        if (self._sum_tick % 1000) == 0 or self._spr_sum <= 0.0:
            self._spr_sum = float(sum(self.spr_ring))
        spr_900_mean = np.float32(np.float32(self._spr_sum) / np.float32(denom_spr))
        X[0, 154] = min(5.0, max(0.1, float(spr_f32 / np.float32(max(float(spr_900_mean), 1e-4)))))

        rng_1h = np.float32(max(float(X[0, 144]), 0.004))
        m_60 = arr_ring[-61] if len(arr_ring) >= 61 else arr_ring[0]
        m_300 = arr_ring[-301] if len(arr_ring) >= 301 else arr_ring[0]
        X[0, 155] = min(3.0, max(-3.0, float(((mid_f32 - m_60) / m_60) / rng_1h)))
        X[0, 156] = min(3.0, max(-3.0, float(((mid_f32 - m_300) / m_300) / rng_1h)))
        X[0, 157] = math.log1p(max(0.0, float(l5[8])) / max(float(l5[1]), 50.0))
        X[0, 158] = X[0, 129] - X[0, 133]
        X[0, 159] = 0.60 * float(o_f32[104]) + 0.40 * float(o_f32[106])
        np.nan_to_num(X, copy=False, nan=0.0, posinf=3.0, neginf=-3.0)
        return X

    def _update_event_ring(
        self, t_sec: int, b1: float, a1: float, bq1: float, aq1: float,
        sv: float, bv: float, obs128_row: np.ndarray, X160_row: np.ndarray,
    ) -> np.ndarray:
        prev = self._last_ev_raw
        is_ev = (
            prev is None
            or sv > 0.0 or bv > 0.0
            or abs(b1 - prev[0]) > 1e-6
            or abs(a1 - prev[1]) > 1e-6
            or abs(bq1 - prev[2]) > 5.0
            or abs(aq1 - prev[3]) > 5.0
            or abs(float(obs128_row[103]) - prev[4]) > 0.0015
        )
        self._last_ev_raw = (float(b1), float(a1), float(bq1), float(aq1), float(obs128_row[103]))
        cur_mid = max(1e-4, 0.5 * (float(b1) + float(a1)))
        if is_ev:
            feat = np.zeros(D_EV, dtype=np.float32)
            if self._last_ev_t >= 0 and self._last_ev_mid > 1e-4:
                ret_ev = math.log(cur_mid / self._last_ev_mid) * 100.0
                dt_prev = math.log1p(float(max(0, int(t_sec) - self._last_ev_t)))
            else:
                ret_ev = 0.0
                dt_prev = 0.0
            feat[1] = min(5.0, max(-5.0, ret_ev))
            feat[2] = min(50.0, max(0.0, (float(a1) - float(b1)) / cur_mid * 1000.0))
            feat[3] = math.log1p(max(0.0, float(sv)))
            feat[4] = math.log1p(max(0.0, float(bv)))
            feat[5] = (float(bv) - float(sv)) / (float(bv) + float(sv) + 10.0)
            feat[6] = math.log1p(max(0.0, float(bq1)))
            feat[7] = math.log1p(max(0.0, float(aq1)))
            feat[8] = (float(bq1) - float(aq1)) / (float(bq1) + float(aq1) + 10.0)
            for k in range(7):
                feat[9 + k] = float(obs128_row[OBS_EV_IDX[k]])
            for k in range(6):
                feat[16 + k] = float(X160_row[X160_EV_IDX[k]])
            feat[23] = dt_prev
            self.ev_ring.append((int(t_sec), cur_mid, feat))
            self._last_ev_t = int(t_sec)
            self._last_ev_mid = cur_mid

        E_win = np.zeros((1, K_EV, D_EV), dtype=np.float32)
        if self.ev_ring:
            n_r = len(self.ev_ring)
            for j in range(K_EV):
                src_i = max(0, n_r - K_EV + j)
                ev_t, ev_m, ev_f = self.ev_ring[src_i]
                E_win[0, j, :] = ev_f
                E_win[0, j, 0] = min(8.0, max(-8.0, math.log(max(1e-4, ev_m) / cur_mid) * 100.0))
                E_win[0, j, 22] = math.log1p(float(max(0, int(t_sec) - ev_t)))
        return E_win

    def predict_38d(self, X_160: np.ndarray, E_seq_win: np.ndarray | None = None) -> np.ndarray:
        """Инференс FastXGB + DeepXGB16 + NumPy SwiGLUNet16 (+ EventSeqNet16) через единый Numba FlatForest."""
        from _tools.fast_numba_streamer import compile_xgb_flat_forest, eval_xgb_flat_forest_f32
        p = self.pred_buf
        p.fill(0.0)
        has_tr = bool((self.enable_order8 or self.enable_order9 or self.enable_order10) and self.dx_models and self.nn_weights is not None)
        sig_ff = (len(self.models), len(self.dx_models) if has_tr else 0, id(self.models), id(self.dx_models))
        ff = getattr(self, "_flat_forest_cache", None)
        if ff is None or ff[0] != sig_ff:
            bsts = [b for coff, b in self.models if coff < len(p)]
            fast_cnt = len(bsts)
            if has_tr:
                bsts.extend(b for coff, b in self.dx_models if coff < 16)
            arrs = compile_xgb_flat_forest(bsts)
            out_buf = np.zeros(len(arrs[-1]), dtype=np.float32)
            ff = (sig_ff, fast_cnt, arrs, out_buf)
            self._flat_forest_cache = ff
        _, fast_cnt, arrs, out_buf = ff
        eval_xgb_flat_forest_f32(np.asarray(X_160[0], dtype=np.float32), *arrs, out_buf)
        m_o0, m_nout = arrs[7], arrs[8]
        for idx_m, (col_off, _) in enumerate(b for b in self.models if b[0] < len(p)):
            o0, no = int(m_o0[idx_m]), int(m_nout[idx_m])
            if no == 1:
                p[col_off] = float(out_buf[o0])
            else:
                p[col_off : col_off + no] = out_buf[o0 : o0 + no]
        if has_tr:
            dx_p = np.zeros(16, dtype=np.float64)
            dx_list = [b for b in self.dx_models if b[0] < 16]
            for j_m, (coff, _) in enumerate(dx_list):
                idx_m = fast_cnt + j_m
                o0, no = int(m_o0[idx_m]), int(m_nout[idx_m])
                if no == 1:
                    dx_p[coff] = float(out_buf[o0])
                else:
                    dx_p[coff : coff + no] = out_buf[o0 : o0 + no]
            nn_p = predict_swiglu16_numpy(X_160, self.nn_weights)[0].astype(np.float64)
            w_ev = self.evseq_weight if (self.enable_order10 and self.evseq_weight > 0.0 and self.evseq_weights is not None and E_seq_win is not None) else 0.0
            if w_ev > 0.0:
                ev_p = predict_eventseq16_numpy(X_160, E_seq_win, self.evseq_weights)[0].astype(np.float64)
                w_f = 0.55 - 0.50 * w_ev
                w_n = 0.20 - 0.50 * w_ev
                for k, ci in enumerate(T16_TO_38):
                    p[ci] = (w_f * p[ci] + 0.25 * dx_p[k] + w_n * nn_p[k] + w_ev * ev_p[k]) if k >= 4 else (0.55 * p[ci] + 0.25 * dx_p[k] + 0.20 * nn_p[k])
            else:
                for k, ci in enumerate(T16_TO_38):
                    p[ci] = 0.55 * p[ci] + 0.25 * dx_p[k] + 0.20 * nn_p[k]
        return p

    def predict_25d(self, X_160: np.ndarray) -> np.ndarray:
        return self.predict_38d(X_160)

    def step(
        self,
        t_sec: int,
        b1: float,
        a1: float,
        obs128_row: np.ndarray,
        l500_row: np.ndarray,
        v_cash: np.ndarray,
        v_pos: np.ndarray,
        v_avg: np.ndarray,
        v_entry_t: np.ndarray,
        profit_bank: float,
        sv: float | None = None,
        bv: float | None = None,
        maker_fee: float = 0.0010,
        tick_size: float = 0.0001,
        pred_override: np.ndarray | None = None,
        obq_live: np.ndarray | None = None,
        bq1: float = 0.0,
        aq1: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        X_160 = self.build_step_features_160d(obs128_row, l500_row, b1, a1, sv=sv, bv=bv, update_ring=True)
        e_win = None
        if self.enable_order10 and self.evseq_weight > 0.0 and self.evseq_weights is not None:
            e_win = self._update_event_ring(int(t_sec), b1, a1, bq1, aq1, sv or 0.0, bv or 0.0, obs128_row, X_160[0])
        pred_row = pred_override if pred_override is not None else self.predict_38d(X_160, E_seq_win=e_win)
        cross_sig = 0.70 * float(obs128_row[103]) + 0.30 * float(obs128_row[12])
        imb_top5 = float(obs128_row[3])
        self.last_step_mid = 0.5 * (float(b1) + float(a1))
        self.last_cross_sig = cross_sig
        self.last_imb_top5 = imb_top5
        self.last_e_ret_15m = 0.25 * float(pred_row[7]) + 0.50 * float(pred_row[8]) + 0.25 * float(pred_row[9])

        if self.enable_order8 or self.enable_order9 or self.enable_order10:
            p23_v = float(pred_row[23])
            p24_v = float(pred_row[24])
            if len(self.cr2h_ring) == 7200:
                self._cr2h_sum -= float(self.cr2h_ring[0])
            self.cr2h_ring.append(p23_v)
            self._cr2h_sum += p23_v
            if len(self.cr6h_ring) == 21600:
                self._cr6h_sum -= float(self.cr6h_ring[0])
            self.cr6h_ring.append(p23_v)
            self._cr6h_sum += p23_v
            if len(self.pmp30m_ring) == 1800:
                self._pmp_sum -= float(self.pmp30m_ring[0])
            self.pmp30m_ring.append(p24_v)
            self._pmp_sum += p24_v
            self._sum_tick += 1
            if (self._sum_tick % 1000) == 0 or (self._cr2h_sum == 0.0 and len(self.cr2h_ring) > 0):
                self._cr2h_sum = float(sum(self.cr2h_ring))
                self._cr6h_sum = float(sum(self.cr6h_ring))
                self._pmp_sum = float(sum(self.pmp30m_ring))
            arr_ring = self._get_mid_view()
            m_now = float(arr_ring[-1])
            w1 = arr_ring[-min(len(arr_ring), 3600) :]
            w6 = arr_ring[-min(len(arr_ring), 21600) :]
            rng1h = float((float(w1.max()) - float(w1.min())) / max(m_now, 1e-4))
            rng6h = float((float(w6.max()) - float(w6.min())) / max(m_now, 1e-4))
            ret2h = float(m_now / float(arr_ring[-7201]) - 1.0) if len(arr_ring) >= 7201 else 0.0
            cr2h = float(self._cr2h_sum / max(1, len(self.cr2h_ring)))
            cr6h = float(self._cr6h_sum / max(1, len(self.cr6h_ring)))
            pmp30m = float(self._pmp_sum / max(1, len(self.pmp30m_ring)))
            if (not self._pred_warmed) and len(self.cr2h_ring) < 300:
                cr2h = max(cr2h, float(self.o6_cfg26[11]) * 1.30)
            if self.enable_order10:
                vc8 = np.zeros(8, dtype=np.float64); vp8 = np.zeros(8, dtype=np.float64)
                va8 = np.zeros(8, dtype=np.float64); ve8 = np.zeros(8, dtype=np.int64); oq8 = np.zeros(8, dtype=np.float64)
                if len(v_cash) == 8:
                    vc8[:], vp8[:], va8[:], ve8[:] = v_cash, v_pos, v_avg, v_entry_t
                    if obq_live is not None:
                        oq8[: min(8, len(obq_live))] = obq_live[: min(8, len(obq_live))]
                else:
                    vc8[0], vc8[3:8] = v_cash[0], v_cash[1:6]
                    vp8[0], vp8[3:8] = v_pos[0], v_pos[1:6]
                    va8[0], va8[3:8] = v_avg[0], v_avg[1:6]
                    ve8[0], ve8[3:8] = v_entry_t[0], v_entry_t[1:6]
                    if obq_live is not None:
                        oq8[0], oq8[3:8] = obq_live[0], obq_live[1:6]
                res10 = compute_order12_step(
                    int(t_sec), float(b1), float(a1), float(bq1), float(self.ema_5m),
                    np.asarray(pred_row, dtype=np.float64), np.asarray(l500_row, dtype=np.float64),
                    float(cross_sig), float(imb_top5), rng1h, rng6h, cr2h, cr6h, ret2h, pmp30m,
                    vc8, vp8, va8, ve8, oq8, int(self.c2_until), float(profit_bank), float(maker_fee), float(tick_size),
                    self.drops, self.base_tp_mins, self.veto_crash, _O4_PV,
                    self.o6_cfg26, self.o7_cfg26, self.bull_cfg10,
                    self.en_smart_ask, self.en_subtranche_v0, self.en_slow_bleed, self.apex_cfg17,
                    getattr(self, "o11_cfg12", np.zeros(12)), getattr(self, "o12_cfg10", np.zeros(10)),
                )
                self.last_regime_id = int(res10[5])
                self.last_macro_calm = 1 if self.last_regime_id == 1 else 0
                self.last_active_cfg26 = res10[6]
                self.last_p_fill_b0 = float(pred_row[26])
                self.last_p_edge_pos = float(pred_row[27])
                self.last_p_qsurv = float(pred_row[28])
                self.last_hard_veto_v0 = int(res10[2][0])
                if len(v_cash) == 8:
                    return res10[0], res10[1], res10[2], res10[3], res10[4]
                idx6 = np.array([0, 3, 4, 5, 6, 7], dtype=np.int64)
                return res10[0][idx6], res10[1][idx6], res10[2][idx6], res10[3][idx6], res10[4][idx6]
            obq_arr = np.zeros(N_VAULTS, dtype=np.float64) if obq_live is None else np.asarray(obq_live, dtype=np.float64)
            if self.enable_order9:
                res9 = compute_order9_sovereign_step(
                    int(t_sec), float(b1), float(a1), float(self.ema_5m),
                    np.asarray(pred_row, dtype=np.float64), np.asarray(l500_row, dtype=np.float64),
                    float(cross_sig), float(imb_top5), rng1h, rng6h, cr2h, cr6h, ret2h, pmp30m,
                    np.asarray(v_cash, dtype=np.float64), np.asarray(v_pos, dtype=np.float64),
                    np.asarray(v_avg, dtype=np.float64), np.asarray(v_entry_t, dtype=np.int64),
                    obq_arr, int(self.c2_until), float(profit_bank), float(maker_fee), float(tick_size),
                    self.drops, self.base_tp_mins, self.veto_crash, _O4_PV,
                    self.o6_cfg26, self.o7_cfg26, self.bull_cfg10,
                    self.en_soft_regime, self.en_vault_pool, self.pool_v2_frac, self.en_smart_ask,
                )
                self.last_regime_id = int(res9[5])
                self.last_macro_calm = 1 if float(res9[6]) >= 0.5 else 0
                self.last_active_cfg26 = res9[7]
                self.last_p_fill_b0 = float(pred_row[26])
                self.last_p_edge_pos = float(pred_row[27])
                self.last_p_qsurv = float(pred_row[28])
                self.last_hard_veto_v0 = int(res9[2][0])
                return res9[0], res9[1], res9[2], res9[3], res9[4]
            res8 = compute_order8_trinity_step(
                int(t_sec), float(b1), float(a1), float(self.ema_5m),
                np.asarray(pred_row, dtype=np.float64), np.asarray(l500_row, dtype=np.float64),
                float(cross_sig), float(imb_top5), rng1h, rng6h, cr2h, cr6h, ret2h, pmp30m,
                np.asarray(v_cash, dtype=np.float64), np.asarray(v_pos, dtype=np.float64),
                np.asarray(v_avg, dtype=np.float64), np.asarray(v_entry_t, dtype=np.int64),
                obq_arr, int(self.c2_until), float(profit_bank), float(maker_fee), float(tick_size),
                self.drops, self.base_tp_mins, self.veto_crash, _O4_PV,
                self.o6_cfg26, self.o7_cfg26, self.bull_cfg10, 3,
            )
            self.last_regime_id = int(res8[5])
            self.last_macro_calm = int(res8[6])
            self.last_active_cfg26 = self.o7_cfg26 if self.last_macro_calm == 1 else self.o6_cfg26
            self.last_p_fill_b0 = float(pred_row[26])
            self.last_p_edge_pos = float(pred_row[27])
            self.last_p_qsurv = float(pred_row[28])
            self.last_hard_veto_v0 = int(res8[2][0])
            return res8[0], res8[1], res8[2], res8[3], res8[4]

        res_step = compute_vault6_step(
            int(t_sec), float(b1), float(a1), float(self.ema_5m),
            np.asarray(pred_row, dtype=np.float64), np.asarray(l500_row, dtype=np.float64),
            float(cross_sig), np.asarray(v_cash, dtype=np.float64), np.asarray(v_pos, dtype=np.float64),
            np.asarray(v_avg, dtype=np.float64), np.asarray(v_entry_t, dtype=np.int64),
            float(profit_bank), float(maker_fee), float(tick_size),
            self.drops, self.tp_mins, self.veto_crash,
            float(self.params.lead_v0_min), float(self.params.ret_v0_min), float(self.params.wave_gain),
            float(self.params.bounce_exit_pct), int(self.params.stale_hold_sec), float(self.params.recycle_profit_share),
            imb_top5, int(self.params.enable_t2_widespr), float(self.params.wide_spr_min),
            float(self.params.wide_imb_min), float(self.params.wide_cross_min), float(self.params.wide_tp),
            int(self.params.enable_q1_overheat_veto), float(self.params.overheat_veto_v0),
            int(self.params.enable_q2_overheat_scratch), float(self.params.overheat_scratch_v0),
            float(self.params.ask_undercut_frac),
        )
        if int(getattr(self.params, "enable_calm_turbo", 0)) == 1 and len(pred_row) >= 29:
            self.last_p_fill_b0 = float(pred_row[26])
            self.last_p_edge_pos = float(pred_row[27])
            self.last_p_qsurv = float(pred_row[28])
            apply_calm_turbo_overlay(
                float(b1), float(a1), np.asarray(pred_row, dtype=np.float64),
                np.asarray(v_cash, dtype=np.float64), np.asarray(v_pos, dtype=np.float64), np.asarray(v_avg, dtype=np.float64),
                res_step[0], res_step[1], res_step[2], res_step[3], res_step[4],
                float(maker_fee), float(tick_size),
                float(self.params.ct_edge_min), float(self.params.ct_fill_min),
                float(self.params.ct_v0_crash_max), float(self.params.ct_calm_crash_max),
                float(self.params.ct_v1_calm_drop_bp), float(self.params.ct_v0_calm_tp_bp),
            )
        self.last_hard_veto_v0 = int(res_step[2][0])
        return res_step

    def refill_tokens(self, now_ts: float) -> float:
        last_ts = float(getattr(self, "_last_tok_ts", now_ts))
        cur_tok = float(getattr(self, "api_tokens", 10.0))
        self.api_tokens = min(10.0, cur_tok + max(0.0, now_ts - last_ts) * 0.45)
        self._last_tok_ts = now_ts
        return self.api_tokens

    def warmup_from_realtime_depth_csv(self, depth_csv: Path, max_rows: int = 43200) -> int:
        """Мгновенный прогрев 12ч истории `mid_ring`, `spr_ring` и `ema_5m` из хвоста depth.csv на VPS."""
        if not depth_csv.exists():
            return 0
        try:
            fsize = depth_csv.stat().st_size
            read_bytes = min(fsize, max_rows * 1650)
            with depth_csv.open("rb") as fp:
                if fsize > read_bytes:
                    fp.seek(fsize - read_bytes)
                raw_lines = fp.read().splitlines()
            if len(raw_lines) > 1 and fsize > read_bytes:
                raw_lines = raw_lines[1:]
            b1_list, a1_list, bq1_list, aq1_list = [], [], [], []
            for ln in raw_lines[-max_rows:]:
                s = ln.decode("utf-8", errors="ignore")
                if not s or s.startswith("timestamp"):
                    continue
                ps = s.split(",")
                if len(ps) > 102:
                    try:
                        b_v = float(ps[1] or 0.0)
                        bq_v = float(ps[2] or 0.0)
                        a_v = float(ps[101] or 0.0)
                        aq_v = float(ps[102] or 0.0)
                        if b_v > 1e-4 and a_v >= b_v:
                            b1_list.append(b_v)
                            a1_list.append(a_v)
                            bq1_list.append(bq_v)
                            aq1_list.append(aq_v)
                    except ValueError:
                        continue
            if b1_list:
                self.warmup_history(
                    np.asarray(b1_list, dtype=np.float32),
                    np.asarray(a1_list, dtype=np.float32),
                    bq1_hist=np.asarray(bq1_list, dtype=np.float32),
                    aq1_hist=np.asarray(aq1_list, dtype=np.float32),
                )
            return len(b1_list)
        except Exception as e_w:
            print(f"  ⚠️ [ORDER-4 WARMUP WARN]: {e_w}")
            return 0

    def ensure_vault_state(self, state_path: Path, bot_cash_usd: float, pos_qty: float, avg_entry: float, now_ts: float) -> None:
        if getattr(self, "_vaults_initialized", False):
            return
        self.state_path = state_path
        nv = int(self.n_slots)
        active_shares = self.shares8 if nv == 8 else self.shares
        self.hyst_bids = self.hb8 if nv == 8 else np.asarray(self.params.hyst_bids, dtype=np.float64)
        self.v_cash = np.zeros(nv, dtype=np.float64)
        self.v_pos = np.zeros(nv, dtype=np.float64)
        self.v_avg = np.zeros(nv, dtype=np.float64)
        self.v_entry_t = np.zeros(nv, dtype=np.int64)
        self.profit_bank = 0.0
        self.api_tokens = 10.0
        self._last_tok_ts = now_ts

        loaded = False
        if state_path.exists():
            try:
                st = json.loads(state_path.read_text(encoding="utf-8"))
                n_st = len(st.get("v_cash", []))
                if n_st == nv:
                    self.v_cash = np.asarray(st["v_cash"], dtype=np.float64)
                    self.v_pos = np.asarray(st["v_pos"], dtype=np.float64)
                    self.v_avg = np.asarray(st["v_avg"], dtype=np.float64)
                    self.v_entry_t = np.asarray(st["v_entry_t"], dtype=np.int64)
                    loaded = True
                elif n_st == 6 and nv == 8:
                    c0 = float(st["v_cash"][0])
                    v0_tot_sh = max(1e-6, float(self.shares8[:3].sum()))
                    self.v_cash[:3] = c0 * (self.shares8[:3] / v0_tot_sh)
                    self.v_cash[3:8] = np.asarray(st["v_cash"][1:6], dtype=np.float64)
                    self.v_pos[0] = float(st["v_pos"][0]); self.v_pos[3:8] = np.asarray(st["v_pos"][1:6], dtype=np.float64)
                    self.v_avg[0] = float(st["v_avg"][0]); self.v_avg[3:8] = np.asarray(st["v_avg"][1:6], dtype=np.float64)
                    self.v_entry_t[0] = int(st["v_entry_t"][0]); self.v_entry_t[3:8] = np.asarray(st["v_entry_t"][1:6], dtype=np.int64)
                    loaded = True
                elif n_st == 8 and nv == 6:
                    self.v_cash[0] = float(sum(st["v_cash"][:3])); self.v_cash[1:6] = np.asarray(st["v_cash"][3:8], dtype=np.float64)
                    p0_sum = float(sum(st["v_pos"][:3]))
                    if p0_sum > 1e-6:
                        self.v_avg[0] = sum(float(st["v_pos"][k]) * float(st["v_avg"][k]) for k in range(3)) / p0_sum
                    self.v_pos[0] = p0_sum; self.v_pos[1:6] = np.asarray(st["v_pos"][3:8], dtype=np.float64)
                    self.v_avg[1:6] = np.asarray(st["v_avg"][3:8], dtype=np.float64)
                    self.v_entry_t[0] = max(int(x) for x in st["v_entry_t"][:3])
                    self.v_entry_t[1:6] = np.asarray(st["v_entry_t"][3:8], dtype=np.int64)
                    loaded = True

                if loaded:
                    self.profit_bank = float(st.get("profit_bank", 0.0))
                    self.c2_until = int(st.get("c2_until", -1))
                    saved_ts = float(st.get("saved_ts", 0.0))
                    if saved_ts > 0.0 and abs(float(now_ts) - saved_ts) < 1800.0:
                        for v in st.get("cr_hist_60s", []):
                            self.cr6h_ring.extend([float(v)] * 60)
                        for v in list(st.get("cr_hist_60s", []))[-120:]:
                            self.cr2h_ring.extend([float(v)] * 60)
                        for v in st.get("pmp_hist_60s", []):
                            self.pmp30m_ring.extend([float(v)] * 60)
                        if len(self.cr2h_ring) >= 300:
                            self._pred_warmed = True
            except Exception:
                loaded = False

        deep_idx = 3 if nv == 8 else 1
        if not loaded:
            self.v_cash = np.maximum(0.0, float(bot_cash_usd)) * active_shares
            if pos_qty >= 2.0:
                self.v_pos[deep_idx] = float(pos_qty)
                self.v_avg[deep_idx] = float(avg_entry) if avg_entry > 0 else 0.0
                self.v_entry_t[deep_idx] = int(now_ts)
        else:
            sum_c = float(np.sum(self.v_cash))
            if abs(sum_c - float(bot_cash_usd)) > 0.50:
                if sum_c > 1.0:
                    self.v_cash = self.v_cash * (max(0.0, float(bot_cash_usd)) / sum_c)
                else:
                    self.v_cash = max(0.0, float(bot_cash_usd)) * active_shares
            sum_p = float(np.sum(self.v_pos))
            if float(pos_qty) < 1.95 and sum_p > 0.0:
                self.v_pos.fill(0.0)
                self.v_avg.fill(0.0)
                self.v_entry_t.fill(0)
            elif float(pos_qty) >= 2.0 and abs(sum_p - float(pos_qty)) > 0.5:
                if sum_p > 1e-3:
                    self.v_pos = self.v_pos * (float(pos_qty) / sum_p)
                else:
                    self.v_pos[deep_idx] = float(pos_qty)
                    self.v_avg[deep_idx] = float(avg_entry)
                    self.v_entry_t[deep_idx] = int(now_ts)

        self._vaults_initialized = True
        self.save_vault_state(force=True)

    def reconcile_vault_state(self, bot_cash_usd: float, pos_qty: float, avg_entry: float, now_ts: float) -> str:
        """Deadlock-Proof Bridge v2: посекундная сверка сводов с биржей для исключения фантомных остатков."""
        if not getattr(self, "_vaults_initialized", False):
            return "UNINIT"
        nv = int(self.n_slots)
        active_shares = self.shares8 if nv == 8 else self.shares
        deep_idx = 3 if nv == 8 else 1
        sum_p = float(np.sum(self.v_pos))
        if float(pos_qty) < 1.95 and sum_p > 1e-3:
            self.v_pos.fill(0.0)
            self.v_avg.fill(0.0)
            self.v_entry_t.fill(0)
            self.v_cash[:] = np.maximum(0.0, float(bot_cash_usd)) * active_shares
            self.save_vault_state(force=True)
            print(f"🛡️ [DEADLOCK-PROOF] Сброс фантомной позиции сводов ({sum_p:.4f} -> 0.0 PRL, кэш=${float(bot_cash_usd):.2f})")
            return "RESET_PHANTOM_ZERO_POS"
        changed = False
        if float(pos_qty) >= 2.0 and abs(sum_p - float(pos_qty)) > 0.5:
            if sum_p > 1e-3:
                self.v_pos[:] = self.v_pos * (float(pos_qty) / sum_p)
            else:
                self.v_pos[deep_idx] = float(pos_qty)
                self.v_avg[deep_idx] = float(avg_entry) if avg_entry > 0 else 0.0
                self.v_entry_t[deep_idx] = int(now_ts)
            changed = True
        sum_c = float(np.sum(self.v_cash))
        if abs(sum_c - float(bot_cash_usd)) > 1.50 and float(bot_cash_usd) > 1.0:
            if sum_c > 1.0:
                self.v_cash[:] = self.v_cash * (max(0.0, float(bot_cash_usd)) / sum_c)
            else:
                self.v_cash[:] = np.maximum(0.0, float(bot_cash_usd)) * active_shares
            changed = True
        if changed:
            self.save_vault_state(force=True)
        return "OK"

    def save_vault_state(self, force: bool = False) -> None:
        sp = getattr(self, "state_path", None)
        if sp is None:
            return
        now_t = math.floor(float(getattr(self, "_last_tok_ts", 0.0)))
        if not force and now_t - int(getattr(self, "_last_save_sec", 0)) < 10:
            return
        self._last_save_sec = now_t
        try:
            sp.parent.mkdir(parents=True, exist_ok=True)
            tmp_p = sp.with_suffix(".json.tmp")
            cr_l = list(self.cr6h_ring)
            pmp_l = list(self.pmp30m_ring)
            payload = {
                "v_cash": [round(float(x), 6) for x in self.v_cash],
                "v_pos": [round(float(x), 6) for x in self.v_pos],
                "v_avg": [round(float(x), 6) for x in self.v_avg],
                "v_entry_t": [int(x) for x in self.v_entry_t],
                "profit_bank": round(float(self.profit_bank), 6),
                "c2_until": int(getattr(self, "c2_until", -1)),
                "saved_ts": round(float(getattr(self, "_last_tok_ts", 0.0)), 1),
                "cr_hist_60s": [round(float(x), 5) for x in cr_l[::60]],
                "pmp_hist_60s": [round(float(x), 5) for x in pmp_l[::60]],
            }
            tmp_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp_p.replace(sp)
        except Exception:
            pass

    def on_live_slot_fill(self, side: str, slot_idx: int, d_fill: float, px: float, fee_rate: float, now_ts: float) -> None:
        if not getattr(self, "_vaults_initialized", False) or not (0 <= int(slot_idx) < int(self.n_slots)):
            return
        v = int(slot_idx)
        c_idx = 0 if (self.enable_order10 and self.en_subtranche_v0 == 2 and v in (0, 1, 2)) else v
        if side == "buy":
            net_q = math.floor(float(d_fill) * (1.0 - float(fee_rate)) * 10000.0) / 10000.0
            cost_usd = float(d_fill) * float(px)
            if net_q > 0.0:
                if self.v_pos[v] < 1.95:
                    self.v_entry_t[v] = int(now_ts)
                    if v == 0 and (self.enable_order8 or self.enable_order9 or self.enable_order10) and int(self.o7_cfg26[19]) > 0:
                        self.c2_until = int(now_ts) + int(self.o7_cfg26[19])
                np_q = self.v_pos[v] + net_q
                self.v_avg[v] = (self.v_pos[v] * self.v_avg[v] + net_q * float(px)) / max(np_q, 1e-6)
                self.v_pos[v] = np_q
                self.v_cash[c_idx] = max(0.0, self.v_cash[c_idx] - cost_usd)
        else:
            rev_net = float(d_fill) * float(px) * (1.0 - float(fee_rate))
            ref_avg = self.v_avg[v] if self.v_avg[v] > 0.0 else float(px)
            cost_b = float(d_fill) * ref_avg / max(1.0 - float(fee_rate), 1e-6)
            self.profit_bank = max(0.0, self.profit_bank + (rev_net - cost_b))
            self.v_cash[c_idx] += rev_net
            self.v_pos[v] = max(0.0, self.v_pos[v] - float(d_fill))
            if self.v_pos[v] < 1.95:
                self.v_pos[v] = 0.0
                self.v_avg[v] = 0.0
                self.v_entry_t[v] = 0
        self.save_vault_state(force=True)


def _msk_ms_o4() -> str:
    import time as _t
    lt = _t.gmtime(_t.time() + 10800.0)
    ms = int((_t.time() % 1.0) * 1000.0)
    return f"{lt.tm_hour:02d}:{lt.tm_min:02d}:{lt.tm_sec:02d}.{ms:03d}"


def execute_live_6vault_order4(trader, b1: float, a1: float) -> None:
    """Боевое исполнение 6 изолированных сводов Order-4 v2 Dual-Engine (160D -> 25D -> V0..V5)."""
    import time as _t
    from _tools.order3_live_bridge import build_live_hybrid_market_obs_40d
    from _tools.order4_optimal_control_engine import _interp_l500_bid_ahead

    now_ts = _t.time()
    eng: Order4LiveEngine | None = getattr(trader, "order4_engine", None)
    if eng is None:
        eng = Order4LiveEngine()
        depth_csv = BASE_DIR / "data" / "realtime" / "prlusdt" / "depth.csv"
        n_w = eng.warmup_from_realtime_depth_csv(depth_csv)
        print(f"🚀 [ORDER-4 v2 INIT] Прогрет 160D буфер по {n_w} тикам depth.csv (ema_5m={eng.ema_5m or 0.0:.4f})!")
        trader.order4_engine = eng

    st_file = BASE_DIR / "models" / trader.coin / "rl_execution" / "order4_vault_state.json"
    eng.ensure_vault_state(st_file, float(trader.bot_cash_usd), float(trader.pos_qty), float(trader.avg_entry), now_ts)
    eng.reconcile_vault_state(float(trader.bot_cash_usd), float(trader.pos_qty), float(trader.avg_entry), now_ts)
    eng.refill_tokens(now_ts)

    # Очистка лишних слотов (nv..11), если они остались от предыдущей конфигурации
    nv = int(eng.n_slots)
    for s_old in range(nv, 12):
        for sl_arr in (trader.bid_slots, trader.ask_slots):
            oid_old = sl_arr[s_old].get("id")
            if oid_old is not None and eng.api_tokens >= 1.0:
                eng.api_tokens -= 1.0
                trader._safe_cancel_oid(oid_old)
                sl_arr[s_old] = {"slot": s_old, "id": None, "px": 0.0, "qty": 0.0, "act_ts": 0.0, "acc_fill": 0.0}

    z_mkt = build_live_hybrid_market_obs_40d(trader, b1, a1, skip_fk96=True)
    obs128_row = np.asarray(z_mkt[:128], dtype=np.float32)
    l500_row = np.asarray(z_mkt[224:240], dtype=np.float64) if len(z_mkt) >= 240 else np.zeros(16, dtype=np.float64)
    fh = list(getattr(trader, "flow_hist_10s", []))
    bv_1s = float(fh[-1][2]) if fh else 0.0
    sv_1s = float(fh[-1][3]) if fh else 0.0
    bq1 = max(0.0, float(getattr(trader, "last_b1_q", 0.0)))
    aq1 = max(0.0, float(getattr(trader, "last_a1_q", 0.0)))

    t_sz = max(1e-6, float(getattr(trader, "exec_tick_size", trader.tick_size)))
    p_prec = int(getattr(trader, "price_precision", 4))
    min_amt = float(getattr(trader, "min_order_amount", 2.0))

    obq_live = np.array([float(trader.bid_slots[v].get("qty", 0.0)) if trader.bid_slots[v].get("id") is not None else 0.0 for v in range(nv)], dtype=np.float64)
    tb_px, tb_q, h_veto, ta_px, ta_q = eng.step(
        int(now_ts), float(b1), float(a1), obs128_row, l500_row,
        eng.v_cash, eng.v_pos, eng.v_avg, eng.v_entry_t, eng.profit_bank,
        sv=sv_1s, bv=bv_1s, maker_fee=0.0010, tick_size=t_sz, obq_live=obq_live, bq1=bq1, aq1=aq1,
    )
    trader.last_p_adverse = float(eng.pred_buf[23])
    trader.last_p_exhaust = float(eng.pred_buf[24])

    # Дренаж оценки FIFO-очереди активных бидов (sv_1s) и асков (bv_1s)
    rem_sv = sv_1s
    rem_bv = bv_1s
    for v in range(nv):
        sl_b = trader.bid_slots[v]
        if sl_b.get("id") is not None and b1 <= float(sl_b.get("px", 0.0)) + 0.1 * t_sz and rem_sv > 0.0:
            qa_cur = float(sl_b.get("qa", 0.0))
            dr = min(qa_cur, rem_sv)
            sl_b["qa"] = max(0.0, qa_cur - dr)
            rem_sv = max(0.0, rem_sv - dr)
        sl_a_d = trader.ask_slots[v]
        if sl_a_d.get("id") is not None and a1 >= float(sl_a_d.get("px", 0.0)) - 0.1 * t_sz and rem_bv > 0.0:
            qa_cur_a = float(sl_a_d.get("qa", 0.0))
            dr_a = min(qa_cur_a, rem_bv)
            sl_a_d["qa"] = max(0.0, qa_cur_a - dr_a)
            rem_bv = max(0.0, rem_bv - dr_a)

    use_o89 = eng.enable_order8 or eng.enable_order9 or eng.enable_order10
    ct_on = (int(getattr(eng.params, "enable_calm_turbo", 0)) == 1) or use_o89
    c2_keep = use_o89 and (eng.last_regime_id in (1, 2)) and (int(now_ts) <= int(eng.c2_until))
    ac_cfg = eng.last_active_cfg26
    to_cnl_b, to_cnl_a = [], []
    for v in range(nv):
        sl_b = trader.bid_slots[v]
        if sl_b.get("id") is not None:
            cur_bp = float(sl_b.get("px", 0.0))
            age_b = now_ts - float(sl_b.get("act_ts", now_ts))
            v0_locked = (v == 0 and (not c2_keep) and eng.v_pos[0] * b1 >= 12.0) or (nv == 8 and v in (1, 2) and eng.v_pos[v] * b1 >= 12.0)
            if eng.enable_order10:
                qa0_v = max(float(sl_b.get("qa0", 10.0)), 10.0)
                qp = 1.0 - (float(sl_b.get("qa", qa0_v)) / qa0_v)
                m_age = float(ac_cfg[8]) if (v == 0 or (nv == 8 and v in (1, 2))) else float(ac_cfg[9])
                must_evac, drift_b = should_cancel_bid_order12(
                    float(b1), float(bq1), float(t_sz), cur_bp, float(tb_px[v]), float(tb_q[v]), int(h_veto[v]),
                    age_b, m_age, float(eng.hyst_bids[v]), float(ac_cfg[14]), float(ac_cfg[7]),
                    float(ac_cfg[5]), float(ac_cfg[6]), qp, float(getattr(eng, "last_p_qsurv", 0.0)),
                    v, v0_locked, int(eng.last_regime_id),
                    int(eng.en_slow_bleed), float(eng.apex_cfg17[13]), int(eng.en_queue_ev), float(eng.apex_cfg17[15]), float(eng.apex_cfg17[16]),
                    getattr(eng, "o12_cfg10", np.zeros(10)),
                )
                if cur_bp >= a1 - 0.1 * t_sz:
                    must_evac = True
            elif use_o89:
                must_evac = (int(h_veto[v]) == 1) or v0_locked or (cur_bp >= a1 - 0.1 * t_sz)
                qa0_v = max(float(sl_b.get("qa0", 10.0)), 10.0)
                q_prog = 1.0 - (float(sl_b.get("qa", qa0_v)) / qa0_v)
                locked = (q_prog >= float(ac_cfg[5])) or (float(getattr(eng, "last_p_qsurv", 0.0)) >= float(ac_cfg[6]))
                m_age = float(ac_cfg[8]) if v == 0 else float(ac_cfg[9])
                eff_hb = float(eng.hyst_bids[v]) * float(ac_cfg[14]) * (float(ac_cfg[7]) if locked else 1.0)
                same_px = abs(tb_px[v] - cur_bp) < 0.5 * t_sz
                drift_b = (age_b >= m_age) and (tb_q[v] >= min_amt) and (not same_px) and (abs(tb_px[v] - cur_bp) / b1 > eff_hb)
            elif ct_on:
                qa0_v = max(float(sl_b.get("qa0", 10.0)), 10.0)
                q_prog = 1.0 - (float(sl_b.get("qa", qa0_v)) / qa0_v)
                locked = (q_prog >= float(eng.params.ct_qprog_lock)) or (float(getattr(eng, "last_p_qsurv", 0.0)) >= float(eng.params.ct_qsurv_lock))
                m_age = float(eng.params.ct_min_age_v0) if v == 0 else float(eng.params.ct_min_age_deep)
                eff_hb = float(eng.hyst_bids[v]) * float(eng.params.ct_hyst_mult) * (float(eng.params.ct_lock_mult) if locked else 1.0)
                same_px = abs(tb_px[v] - cur_bp) < 0.5 * t_sz
                drift_b = (age_b >= m_age) and (tb_q[v] >= min_amt) and (not same_px) and (abs(tb_px[v] - cur_bp) / b1 > eff_hb)
            elif v == 0:
                drift_b = (age_b >= 20.0) and (tb_q[0] >= min_amt) and (abs(tb_px[0] - cur_bp) >= 2.0 * t_sz)
            else:
                qa0_v = max(float(sl_b.get("qa0", 10.0)), 10.0)
                q_prog = 1.0 - (float(sl_b.get("qa", qa0_v)) / qa0_v)
                eff_hb = float(eng.hyst_bids[v]) * (1.0 + 0.8 * max(0.0, q_prog))
                same_px = abs(tb_px[v] - cur_bp) < 0.5 * t_sz
                drift_b = (age_b >= float(eng.params.min_quote_age_s)) and (tb_q[v] >= min_amt) and (not same_px) and (abs(tb_px[v] - cur_bp) / b1 > eff_hb)
            if (must_evac or drift_b) and (must_evac or eng.api_tokens >= 1.0):
                to_cnl_b.append((v, sl_b["id"], must_evac))
                eng.api_tokens = max(0.0, eng.api_tokens - 1.0)

        sl_a = trader.ask_slots[v]
        if sl_a.get("id") is not None:
            cur_ap = float(sl_a.get("px", 0.0))
            cur_aq = float(sl_a.get("qty", 0.0))
            age_a = now_ts - float(sl_a.get("act_ts", now_ts))
            req_age_a = 35.0 if ct_on else (20.0 if v == 0 else 45.0)
            no_p = eng.v_pos[v] < min_amt
            over_q = cur_aq > eng.v_pos[v] + 1e-4
            topup = (eng.v_pos[v] - cur_aq >= 4.0) and (age_a >= req_age_a)
            same_a = abs(ta_px[v] - cur_ap) < 0.5 * t_sz
            diff_a = abs(ta_px[v] - cur_ap) / a1 if ta_px[v] > t_sz else 0.0
            crossed_b = cur_ap <= b1 + 0.1 * t_sz
            urgent_a = no_p or over_q or crossed_b
            qa0_a = max(float(sl_a.get("qa0", 10.0)), 10.0)
            qp_ask = 1.0 - (float(sl_a.get("qa", qa0_a)) / qa0_a)
            eff_ha = 0.0055 if ((eng.enable_order9 or eng.enable_order10) and eng.en_smart_ask == 1 and qp_ask >= 0.25) else float(eng.params.hyst_ask)
            if (urgent_a or topup or (age_a >= req_age_a and (not same_a) and diff_a > eff_ha)) and (urgent_a or eng.api_tokens >= 1.0):
                to_cnl_a.append((v, sl_a["id"], urgent_a))
                eng.api_tokens = max(0.0, eng.api_tokens - 1.0)

    need_sync = False
    if to_cnl_b or to_cnl_a:
        n_act_b = sum(1 for v_i in range(nv) if trader.bid_slots[v_i].get("id") is not None)
        used_bulk_b = False
        if len(to_cnl_b) >= 3 and len(to_cnl_b) == n_act_b and (not to_cnl_a) and hasattr(trader.client, "cancel_all_orders"):
            try:
                trader.client.cancel_all_orders(trader.market, side="buy")
                used_bulk_b = True
                need_sync = True
                for v, oid, urg in to_cnl_b:
                    s_px = float(trader.bid_slots[v].get("px", 0.0))
                    trader.ex_usdt_free += float(trader.bid_slots[v].get("qty", 0.0)) * s_px * 1.002
                    trader.bid_slots[v] = {"slot": v, "id": None, "px": 0.0, "qty": 0.0, "act_ts": 0.0, "acc_fill": 0.0}
                    print(f"  ✖️ [O4-v2 BULK CANCEL BID V{v}] id={oid} ({'veto/cross' if urg else 'drift'}) | t={_msk_ms_o4()}")
            except Exception:
                used_bulk_b = False
        if not used_bulk_b:
            all_oids = [x[1] for x in to_cnl_b] + [x[1] for x in to_cnl_a]
            raw_res = list(trader._io_pool.map(trader._safe_cancel_oid, all_oids))
            c_map = {oid: r for oid, r in zip(all_oids, raw_res) if isinstance(r, dict)}
            for v, oid, urg in to_cnl_b:
                ci = c_map.get(oid) or {}
                prev_acc = float(trader.bid_slots[v].get("acc_fill", 0.0))
                if float(ci.get("filled_amount", 0.0) or 0.0) - prev_acc > 1e-4:
                    need_sync = True
                else:
                    s_px = float(trader.bid_slots[v].get("px", 0.0))
                    trader.ex_usdt_free += float(trader.bid_slots[v].get("qty", 0.0)) * s_px * 1.002
                    trader.bid_slots[v] = {"slot": v, "id": None, "px": 0.0, "qty": 0.0, "act_ts": 0.0, "acc_fill": 0.0}
                    print(f"  ✖️ [O4-v2 CANCEL BID V{v}] id={oid} ({'veto/cross' if urg else 'drift'}) | t={_msk_ms_o4()}")
            for v, oid, urg in to_cnl_a:
                ci = c_map.get(oid) or {}
                prev_acc = float(trader.ask_slots[v].get("acc_fill", 0.0))
                if float(ci.get("filled_amount", 0.0) or 0.0) - prev_acc > 1e-4:
                    need_sync = True
                else:
                    trader.ex_coin_free = float(getattr(trader, "ex_coin_free", 0.0)) + float(trader.ask_slots[v].get("qty", 0.0))
                    trader.ask_slots[v] = {"slot": v, "id": None, "px": 0.0, "qty": 0.0, "act_ts": 0.0, "acc_fill": 0.0}
                    print(f"  ✖️ [O4-v2 CANCEL ASK V{v}] id={oid} | t={_msk_ms_o4()}")
            if need_sync:
                trader._sync_24slot_orders(b1, count_hold=False, pre_fetched_orders=c_map)
        elif need_sync:
            trader.sync_account_balances(b1)

    flight_guard = 2.0 if (a1 - b1) >= 2.9 * t_sz else 1.0
    max_safe_b = max(t_sz, a1 - flight_guard * t_sz)
    min_safe_a = b1 + flight_guard * t_sz

    rem_usdt = max(0.0, float(trader.ex_usdt_free)) * 0.994
    rem_coin = max(0.0, float(getattr(trader, "ex_coin_free", trader.pos_qty)))
    tasks = []
    for v in range(nv):
        if trader.bid_slots[v].get("id") is None and tb_q[v] >= min_amt and tb_px[v] > t_sz and eng.api_tokens >= 1.0:
            px_b = round(min(max_safe_b, float(tb_px[v])), p_prec)
            max_q_b = math.floor((min(rem_usdt, float(tb_q[v]) * px_b * 1.0025) / max(px_b * 1.0025, 1e-6)) * 10000.0) / 10000.0
            if max_q_b >= min_amt and max_q_b * px_b >= 12.0:
                tasks.append(("buy", v, max_q_b, px_b))
                rem_usdt = max(0.0, rem_usdt - max_q_b * px_b * 1.0025)
                eng.api_tokens -= 1.0
        if trader.ask_slots[v].get("id") is None and ta_q[v] >= min_amt and ta_px[v] > t_sz and eng.api_tokens >= 1.0:
            px_a = round(max(min_safe_a, float(ta_px[v])), p_prec)
            max_q_a = math.floor(min(rem_coin, float(eng.v_pos[v]), float(ta_q[v])) * 10000.0) / 10000.0
            if max_q_a >= min_amt:
                tasks.append(("sell", v, max_q_a, px_a))
                rem_coin = max(0.0, rem_coin - max_q_a)
                eng.api_tokens -= 1.0

    if tasks:
        res_all = list(trader._io_pool.map(lambda it: (it[0], *trader._place_slot_order(it[0], it[1], it[2], it[3])), tasks))
        for side_s, v, res_o, q_req, p_req in res_all:
            if res_o and res_o.get("id") is not None:
                oid_n = res_o.get("id")
                q_act = float(res_o.get("origin_amount", q_req))
                p_act = float(res_o.get("price", p_req))
                if side_s == "buy":
                    df = max(0.0, (b1 - p_act) / b1)
                    qa0 = 0.0 if p_act > b1 + 0.5 * t_sz else float(_interp_l500_bid_ahead(l500_row, df, bq1))
                    trader.ex_usdt_free = max(0.0, trader.ex_usdt_free - q_act * p_act * 1.002)
                    trader.bid_slots[v] = {"slot": v, "id": oid_n, "px": p_act, "qty": q_act, "act_ts": now_ts, "acc_fill": 0.0, "qa": qa0, "qa0": qa0}
                    print(f"  📥 [O4-v2 PLACE BID V{v}] id={oid_n} | {q_act:.4f} PRL @ ${p_act:.{p_prec}f} | qa0={qa0:.0f} | t={_msk_ms_o4()}")
                else:
                    trader.ex_coin_free = max(0.0, float(getattr(trader, "ex_coin_free", 0.0)) - q_act)
                    trader.ask_slots[v] = {"slot": v, "id": oid_n, "px": p_act, "qty": q_act, "act_ts": now_ts, "acc_fill": 0.0, "qa": aq1, "qa0": aq1}
                    print(f"  📤 [O4-v2 PLACE ASK V{v}] id={oid_n} | {q_act:.4f} PRL @ ${p_act:.{p_prec}f} | t={_msk_ms_o4()}")

    eng.save_vault_state()
    if tasks or to_cnl_b or to_cnl_a:
        trader._save_wallet()
