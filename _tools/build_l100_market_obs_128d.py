#!/usr/bin/env python3
"""
_tools/build_l100_market_obs_128d.py
================================================================================
Единый каузальный сборщик рыночных матриц наблюдения Order-3 (Signal Stack v9):
  • `--stage 84d`  : Прямая сборка `rl_hybrid_market_obs_84d.npz` (каналы [0..83])
                     без промежуточных дисковых кэшей 40d / 60d / 72d.
  • `--stage 112d` : Прямая сборка `rl_hybrid_market_obs_112d*.npz` (каналы [0..111],
                     включая макро/CVD [88..95], кросс-биржи [96..107] и L50/L500 профиль
                     `rl_deep_lob_profile.npz`) напрямую из `88d` без кэша 96d.
  • `--stage 128d` : (по умолчанию) Сборка `rl_hybrid_market_obs_128d*.npz` (DEC + RAW)
                     с добавлением 16 стационарных каналов 6-биржевой воронки L98 [112..127].
================================================================================
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.ndimage import maximum_filter1d, minimum_filter1d

BASE_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = BASE_DIR / "data" / "processed"
FEAT_DIR = BASE_DIR / "data" / "features"
CACHE_DIR = BASE_DIR / "data" / "cache"
CACHE_L98 = BASE_DIR / "data" / "cache_l98"
SUBCENT_START = 3016277


def fast_ema(arr: np.ndarray, alpha: float) -> np.ndarray:
    n = len(arr)
    out = np.zeros(n, dtype=np.float32)
    if n == 0:
        return out
    cur = float(arr[0])
    out[0] = cur
    one_m_a = 1.0 - alpha
    for i in range(1, n):
        cur = one_m_a * cur + alpha * float(arr[i])
        out[i] = cur
    return out


def causal_rolling_min_max(arr: np.ndarray, win: int) -> tuple[np.ndarray, np.ndarray]:
    assert win % 2 == 0, "win must be even for exact causal [t - win + 1 .. t] alignment"
    pad = np.concatenate([np.full(win - 1, arr[0], dtype=arr.dtype), arr])
    idx_k = np.arange(len(arr), dtype=np.int64) + (win // 2)
    mn_full = minimum_filter1d(pad, size=win, mode="nearest")
    mx_full = maximum_filter1d(pad, size=win, mode="nearest")
    return mn_full[idx_k], mx_full[idx_k]


def causal_rolling_max(arr: np.ndarray, win: int) -> np.ndarray:
    assert win % 2 == 0, "win must be even for exact causal alignment"
    pad = np.concatenate([np.full(win - 1, arr[0], dtype=arr.dtype), arr])
    mx_full = maximum_filter1d(pad, size=win, mode="nearest")
    return mx_full[np.arange(len(arr), dtype=np.int64) + (win // 2)]


def causal_rolling_sum_f64(arr: np.ndarray, win: int) -> np.ndarray:
    cs = np.empty(len(arr) + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(arr, dtype=np.float64, out=cs[1:])
    idx_hi = np.arange(1, len(arr) + 1, dtype=np.int64)
    idx_lo = np.maximum(0, idx_hi - win)
    return cs[idx_hi] - cs[idx_lo]


def causal_rolling_mean_padded(arr: np.ndarray, win: int) -> np.ndarray:
    pad = np.concatenate([np.full(win - 1, arr[0], dtype=np.float64), arr.astype(np.float64)])
    cs = np.empty(len(pad) + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(pad, dtype=np.float64, out=cs[1:])
    idx = np.arange(len(arr), dtype=np.int64)
    return ((cs[idx + win] - cs[idx]) / float(win)).astype(np.float32)


def build_market_obs_84d() -> None:
    """Прямая сборка каузального `rl_hybrid_market_obs_84d.npz` ([0..83]) в памяти без кэшей 40d/60d/72d."""
    t0 = time.time()
    lob = np.load(CACHE_DIR / "rl_guard_lob_cache_600h.npz", mmap_mode="r")
    o1_56 = np.load(CACHE_DIR / "order1_alpha_matrix_56d.npz", mmap_mode="r")
    o1_84 = np.load(CACHE_DIR / "order1_alpha_matrix_84d.npz", mmap_mode="r")
    o2_11 = np.load(CACHE_DIR / "order2_risk_matrix_11d.npz", mmap_mode="r")["risk_matrix_11d"]
    o2_16 = np.load(CACHE_DIR / "order2_risk_matrix_16d.npz", mmap_mode="r")["risk_matrix_16d"]
    w6 = np.load(CACHE_DIR / "order1_wave_matrix_6d.npz", mmap_mode="r")["wave_matrix_6d"]

    n = len(lob["bid_p"])
    assert len(o1_56["expected_z_8h"]) == n and len(o1_84["expected_z_12h"]) == n
    assert len(o2_11) == n and len(o2_16) == n and len(w6) == n

    obs = np.empty((n, 84), dtype=np.float32)

    # [0..11] SafeTrade LOB & Tape
    st_b1 = lob["bid_p"][:, 0].astype(np.float32)
    st_a1 = lob["ask_p"][:, 0].astype(np.float32)
    st_mid = np.maximum(0.5 * (st_b1 + st_a1), 1e-4)
    bq = lob["bid_q"].astype(np.float32)
    aq = lob["ask_q"].astype(np.float32)
    obs[:, 0] = np.clip((st_a1 - st_b1) / st_mid, 0.0, 0.05)
    obs[:, 1] = np.clip((bq[:, 0] - aq[:, 0]) / (bq[:, 0] + aq[:, 0] + 1e-5), -1.0, 1.0)
    obs[:, 2] = np.clip((bq[:, :3].sum(axis=1) - aq[:, :3].sum(axis=1)) / (bq[:, :3].sum(axis=1) + aq[:, :3].sum(axis=1) + 1e-5), -1.0, 1.0)
    obs[:, 3] = np.clip((bq[:, :5].sum(axis=1) - aq[:, :5].sum(axis=1)) / (bq[:, :5].sum(axis=1) + aq[:, :5].sum(axis=1) + 1e-5), -1.0, 1.0)
    obs[:, 4] = np.clip((bq[:, :10].sum(axis=1) - aq[:, :10].sum(axis=1)) / (bq[:, :10].sum(axis=1) + aq[:, :10].sum(axis=1) + 1e-5), -1.0, 1.0)
    obs[:, 5] = np.log1p(np.maximum(0.0, bq[:, 0])) / 10.0
    obs[:, 6] = np.log1p(np.maximum(0.0, aq[:, 0])) / 10.0
    obs[:, 7] = np.log1p(np.maximum(0.0, bq[:, :3].sum(axis=1))) / 10.0
    obs[:, 8] = np.log1p(np.maximum(0.0, aq[:, :3].sum(axis=1))) / 10.0

    st_bv = lob["buy_vol"].astype(np.float32)
    st_sv = lob["sell_vol"].astype(np.float32)
    for col_i, alpha_f in ((9, 2.0 / 16.0), (10, 2.0 / 31.0), (11, 2.0 / 61.0)):
        eb, es = fast_ema(st_bv, alpha_f), fast_ema(st_sv, alpha_f)
        obs[:, col_i] = np.clip((eb - es) / (eb + es + 1e-5), -1.0, 1.0)

    # [12..21] BigONE LOB & Cross-Venue Basis
    bo_b1 = lob["bo_bid_p"][:, 0].astype(np.float32)
    bo_a1 = lob["bo_ask_p"][:, 0].astype(np.float32)
    bo_mid = np.maximum(0.5 * (bo_b1 + bo_a1), 1e-4)
    bo_valid = (bo_b1 > 1e-4).astype(np.float32)
    bo_basis_rel = np.where(bo_valid > 0.5, np.clip(((bo_mid - st_mid) / st_mid) * 10.0, -2.0, 2.0), 0.0).astype(np.float32)
    bo_bq = lob["bo_bid_q"].astype(np.float32)
    bo_aq = lob["bo_ask_q"].astype(np.float32)
    bo_eb30 = fast_ema(lob["bo_buy_vol"].astype(np.float32), 2.0 / 31.0)
    bo_es30 = fast_ema(lob["bo_sell_vol"].astype(np.float32), 2.0 / 31.0)
    bo_sec_col = "bo_sec_since_tick" if "bo_sec_since_tick" in lob.files else "bo_sec"
    bo_mid_roll30 = fast_ema(bo_mid, 2.0 / 31.0)
    obs[:, 12] = bo_basis_rel
    obs[:, 13] = np.where(bo_valid > 0.5, np.clip((bo_a1 - bo_b1) / bo_mid, 0.0, 0.05), 0.0).astype(np.float32)
    obs[:, 14] = np.where(bo_valid > 0.5, np.clip((bo_bq[:, 0] - bo_aq[:, 0]) / (bo_bq[:, 0] + bo_aq[:, 0] + 1e-5), -1.0, 1.0), 0.0).astype(np.float32)
    obs[:, 15] = np.where(bo_valid > 0.5, np.clip((bo_bq[:, :3].sum(axis=1) - bo_aq[:, :3].sum(axis=1)) / (bo_bq[:, :3].sum(axis=1) + bo_aq[:, :3].sum(axis=1) + 1e-5), -1.0, 1.0), 0.0).astype(np.float32)
    obs[:, 16] = np.where(bo_valid > 0.5, np.log1p(np.maximum(0.0, bo_bq[:, 0])) / 10.0, 0.0).astype(np.float32)
    obs[:, 17] = np.where(bo_valid > 0.5, np.log1p(np.maximum(0.0, bo_aq[:, 0])) / 10.0, 0.0).astype(np.float32)
    obs[:, 18] = np.where(bo_valid > 0.5, np.clip((bo_eb30 - bo_es30) / (bo_eb30 + bo_es30 + 1e-5), -1.0, 1.0), 0.0).astype(np.float32)
    obs[:, 19] = np.clip(lob[bo_sec_col].astype(np.float32) / 60.0, 0.0, 1.0)
    obs[:, 20] = np.sign(bo_basis_rel) * np.sqrt(np.abs(bo_basis_rel))
    obs[:, 21] = np.where(bo_valid > 0.5, np.clip(((bo_mid - bo_mid_roll30) / bo_mid) * 50.0, -2.0, 2.0), 0.0).astype(np.float32)

    # [22..33] Momentum & Order-2 Risk (12D)
    obs[:, 22] = np.clip((st_mid - fast_ema(st_mid, 2.0 / 6.0)) / st_mid * 50.0, -2.0, 2.0)
    obs[:, 23] = np.clip((st_mid - fast_ema(st_mid, 2.0 / 16.0)) / st_mid * 40.0, -2.0, 2.0)
    obs[:, 24] = np.clip((st_mid - fast_ema(st_mid, 2.0 / 31.0)) / st_mid * 30.0, -2.0, 2.0)
    obs[:, 25] = np.clip((st_mid - fast_ema(st_mid, 2.0 / 61.0)) / st_mid * 20.0, -2.0, 2.0)
    obs[:, 26] = np.clip((st_mid - fast_ema(st_mid, 2.0 / 121.0)) / st_mid * 15.0, -2.0, 2.0)
    obs[:, 27] = np.clip(np.abs(obs[:, 22]) * 2.0, 0.0, 2.0)
    obs[:, 28] = np.clip(obs[:, 24] - obs[:, 26], -2.0, 2.0)
    obs[:, 29] = np.clip(o2_11[:, 3].astype(np.float32), 0.0, 1.0)
    obs[:, 30] = np.clip(o2_11[:, 4].astype(np.float32), 0.0, 1.0)
    obs[:, 31] = np.clip(o2_11[:, 5].astype(np.float32), 0.0, 1.0)
    obs[:, 32] = np.clip(o2_11[:, 6].astype(np.float32), 0.0, 1.0)
    obs[:, 33] = np.clip(o2_11[:, 0].astype(np.float32), 0.0, 1.0)

    # [34..43] Order-1 Alpha H=5..160s (6D) & Macro Anti-FOMO 4h (4D)
    ez8 = o1_56["expected_z_8h"]
    obs[:, 34:40] = np.clip(ez8[:, 2:8].astype(np.float32), -3.0, 3.0)
    obs[:, 40] = np.clip(((st_mid - fast_ema(st_mid, 2.0 / 901.0)) / st_mid) * 10.0, -2.5, 2.5)
    obs[:, 41] = np.clip(((st_mid - fast_ema(st_mid, 2.0 / 3601.0)) / st_mid) * 6.0, -2.5, 2.5)
    b1_ser = pd.Series(st_b1)
    h_14400 = b1_ser.rolling(14400, min_periods=1).max().values.astype(np.float32)
    l_14400 = b1_ser.rolling(14400, min_periods=1).min().values.astype(np.float32)
    pos_14400 = (st_b1 - l_14400) / np.maximum(h_14400 - l_14400, 1e-4)
    obs[:, 42] = np.clip(2.0 * pos_14400 - 1.0, -1.0, 1.0)
    obs[:, 43] = np.clip(((h_14400 - l_14400) / np.maximum(l_14400, 1e-4)) * 4.0, 0.0, 2.5)

    # [44..59] Signal Stack v2: Extra Order-2 (6D), Fast Order-1/Conf (6D), Micro/Gate/Ourbit (4D)
    obs[:, 44] = np.clip(o2_11[:, 1].astype(np.float32), 0.0, 1.0)
    obs[:, 45] = np.clip(o2_11[:, 2].astype(np.float32), 0.0, 1.0)
    obs[:, 46] = np.clip(o2_11[:, 7].astype(np.float32), 0.0, 1.0)
    obs[:, 47] = np.clip(o2_11[:, 8].astype(np.float32), 0.0, 1.0)
    obs[:, 48] = np.clip(o2_11[:, 9].astype(np.float32), 0.0, 1.0)
    obs[:, 49] = np.clip(np.log1p(np.maximum(0.0, o2_11[:, 10].astype(np.float32))) / 3.0, 0.0, 2.5)
    conf8 = o1_56["confidence_8h"]
    probs56 = o1_56["probs_56d"]
    obs[:, 50] = np.clip(ez8[:, 0].astype(np.float32), -3.0, 3.0)
    obs[:, 51] = np.clip(ez8[:, 1].astype(np.float32), -3.0, 3.0)
    obs[:, 52] = np.clip(conf8[:, 3].astype(np.float32), 0.0, 1.0)
    obs[:, 53] = np.clip(conf8[:, 5].astype(np.float32), 0.0, 1.0)
    obs[:, 54] = np.clip(conf8[:, 7].astype(np.float32), 0.0, 1.0)
    p_up_tail = probs56[:, 33].astype(np.float32) + probs56[:, 34].astype(np.float32)
    p_dn_tail = probs56[:, 28].astype(np.float32) + probs56[:, 29].astype(np.float32)
    obs[:, 55] = np.clip((p_up_tail - p_dn_tail) * 3.0, -2.0, 2.0)

    pf = pq.ParquetFile(FEAT_DIR / "prl_1s_features.parquet")
    assert pf.metadata.num_rows == n
    tbl = pf.read(columns=["ST_ofi_norm_5s", "ST_log_slope_ratio", "GATE_mid_price", "GATE_sec_since_tick", "OUR_mid_price", "OUR_sec_since_tick"])
    ofi_raw = np.nan_to_num(tbl["ST_ofi_norm_5s"].to_numpy(zero_copy_only=False).astype(np.float32), nan=0.0)
    slope_raw = np.nan_to_num(tbl["ST_log_slope_ratio"].to_numpy(zero_copy_only=False).astype(np.float32), nan=0.0)
    gt_mid = np.nan_to_num(tbl["GATE_mid_price"].to_numpy(zero_copy_only=False).astype(np.float32), nan=0.0)
    gt_sec = np.nan_to_num(tbl["GATE_sec_since_tick"].to_numpy(zero_copy_only=False).astype(np.float32), nan=999.0)
    our_mid = np.nan_to_num(tbl["OUR_mid_price"].to_numpy(zero_copy_only=False).astype(np.float32), nan=0.0)
    our_sec = np.nan_to_num(tbl["OUR_sec_since_tick"].to_numpy(zero_copy_only=False).astype(np.float32), nan=999.0)
    obs[:, 56] = np.tanh(ofi_raw * 8.0)
    obs[:, 57] = np.tanh(slope_raw * 0.40)
    obs[:, 58] = np.where((gt_mid > 1e-4) & (gt_sec <= 30.0), np.tanh(((gt_mid - st_mid) / st_mid) * 50.0), 0.0)
    obs[:, 59] = np.where((our_valid := ((our_mid > 1e-4) & (our_sec <= 30.0))), np.tanh(((our_mid - st_mid) / st_mid) * 50.0), 0.0)

    # [60..71] Signal Stack v3: Wave 6D + Macro Wave Geometry 6D
    mn_1800, mx_1800 = causal_rolling_min_max(st_mid, 1800)
    mn_3600, mx_3600 = causal_rolling_min_max(st_mid, 3600)
    idx_ar = np.arange(n, dtype=np.int64)
    obs[:, 60] = np.tanh(w6[:, 0] * 1.5)
    obs[:, 61] = np.tanh(w6[:, 1] * 0.85)
    obs[:, 62] = np.tanh(w6[:, 2] * 0.50)
    obs[:, 63] = np.tanh(w6[:, 3] * 0.30)
    obs[:, 64] = np.clip(w6[:, 4], 0.0, 1.0)
    obs[:, 65] = np.clip(w6[:, 5], 0.0, 1.0)
    obs[:, 66] = np.tanh((st_mid / st_mid[np.maximum(0, idx_ar - 300)] - 1.0) * 25.0)
    obs[:, 67] = np.tanh((st_mid / st_mid[np.maximum(0, idx_ar - 900)] - 1.0) * 16.0)
    obs[:, 68] = np.tanh((st_mid / st_mid[np.maximum(0, idx_ar - 3600)] - 1.0) * 10.0)
    rng_1h = np.maximum(mx_3600 - mn_3600, st_mid * 0.005)
    obs[:, 69] = np.clip(((st_mid - mn_3600) / rng_1h) * 2.0 - 1.0, -1.0, 1.0)
    obs[:, 70] = np.tanh(((st_mid - mn_1800) / st_mid) * 25.0)
    obs[:, 71] = np.tanh(((mx_1800 - st_mid) / st_mid) * 25.0)

    # [72..83] Signal Stack v4: Extended Order-1 12H (7D) + Order-2 16D (5D)
    ez12 = o1_84["expected_z_12h"]
    cf12 = o1_84["confidence_12h"]
    bi12 = o1_84["bias_12h"]
    obs[:, 72:76] = np.clip(ez12[:, 8:12].astype(np.float32), -3.0, 3.0)
    obs[:, 76] = np.clip(cf12[:, 9].astype(np.float32), 0.0, 1.0)
    obs[:, 77] = np.clip(cf12[:, 11].astype(np.float32), 0.0, 1.0)
    obs[:, 78] = np.clip(bi12[:, 10].astype(np.float32), -1.0, 1.0)
    obs[:, 79:84] = np.clip(o2_16[:, 11:16].astype(np.float32), 0.0, 1.0)
    obs = np.nan_to_num(obs, nan=0.0, posinf=3.0, neginf=-3.0)

    stds = np.std(obs[SUBCENT_START::50], axis=0)
    assert np.all(stds > 1e-4), f"Dead channels in 84D: {np.where(stds <= 1e-4)[0]}"

    out_p = CACHE_DIR / "rl_hybrid_market_obs_84d.npz"
    tmp_p = out_p.with_name("rl_hybrid_market_obs_84d_tmp.npz")
    np.savez(tmp_p, market_obs_84d=obs)
    tmp_p.replace(out_p)
    print(f"✅ [84D] Built {out_p.name} ({obs.shape}, {out_p.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s!", flush=True)


def _to_unix_s(ser) -> np.ndarray:
    return pd.to_datetime(ser, utc=True).astype("datetime64[s, UTC]").astype("int64").to_numpy()


def _align_asof_1s(ts_grid_s: np.ndarray, src_s: np.ndarray, vals: np.ndarray, max_stale_s: float = 45.0) -> tuple[np.ndarray, np.ndarray]:
    src_s = src_s.astype(np.int64)
    order = np.argsort(src_s, kind="mergesort")
    src_s = src_s[order]
    vals = vals[order]
    pos = np.searchsorted(src_s, ts_grid_s, side="right") - 1
    valid = pos >= 0
    pos_clip = np.maximum(pos, 0)
    age = np.where(valid, ts_grid_s - src_s[pos_clip], 999999)
    fresh = valid & (age <= max_stale_s)
    out = vals[pos_clip].copy()
    if out.ndim == 1:
        out[~fresh] = 0.0
    else:
        out[~fresh, :] = 0.0
    return out, fresh


def _bin_trades_1s(ts_grid_s: np.ndarray, parquet_path: Path) -> tuple[np.ndarray, np.ndarray]:
    n = len(ts_grid_s)
    buy_1s = np.zeros(n, dtype=np.float32)
    sell_1s = np.zeros(n, dtype=np.float32)
    if not parquet_path.exists():
        return buy_1s, sell_1s
    tbl = pq.read_table(parquet_path, columns=["timestamp", "amount", "side"])
    ts_s = _to_unix_s(tbl["timestamp"].to_pandas())
    amt = np.nan_to_num(pd.to_numeric(tbl["amount"].to_pandas(), errors="coerce").to_numpy(dtype=np.float32), nan=0.0)
    side = tbl["side"].to_pandas().astype(str).str.lower().to_numpy()
    idx = np.searchsorted(ts_grid_s, ts_s, side="left")
    in_bounds = (idx >= 0) & (idx < n) & (ts_grid_s[np.minimum(idx, n - 1)] == ts_s)
    idx_v = idx[in_bounds]
    amt_v = np.maximum(0.0, amt[in_bounds])
    is_buy = np.isin(side[in_bounds], ["buy", "bid", "b"])
    np.add.at(buy_1s, idx_v[is_buy], amt_v[is_buy])
    np.add.at(sell_1s, idx_v[~is_buy], amt_v[~is_buy])
    return buy_1s, sell_1s


def _extract_st_deep_profile(ts_grid_s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pf = pq.ParquetFile(PROC_DIR / "safetrade_depth.parquet")
    schema_names = set(pf.schema.names)
    bp_cols = [f"bid_{i}_price" for i in range(1, 51) if f"bid_{i}_price" in schema_names]
    bq_cols = [f"bid_{i}_qty" for i in range(1, 51) if f"bid_{i}_qty" in schema_names]
    ap_cols = [f"ask_{i}_price" for i in range(1, 51) if f"ask_{i}_price" in schema_names]
    aq_cols = [f"ask_{i}_qty" for i in range(1, 51) if f"ask_{i}_qty" in schema_names]
    opt_cols = [
        c for c in (
            "cum_bid_2pct", "cum_bid_4pct", "cum_bid_6pct", "cum_ask_2pct", "cum_ask_5pct",
            "work_bid_wall_price", "work_bid_wall_qty", "max_bid_wall_price", "max_bid_wall_qty",
        ) if c in schema_names
    ]
    read_cols = ["timestamp"] + bp_cols + bq_cols + ap_cols + aq_cols + opt_cols

    min_grid_s = int(ts_grid_s[max(0, len(ts_grid_s) - 1_600_000)]) - 120
    ts_chunks, val_chunks = [], []
    for rg in range(pf.num_row_groups):
        t_rg = pf.read_row_group(rg, columns=["timestamp"])
        ts_s_rg = _to_unix_s(t_rg["timestamp"].to_pandas())
        if len(ts_s_rg) == 0 or ts_s_rg[-1] < min_grid_s:
            continue
        df = pf.read_row_group(rg, columns=read_cols).to_pandas()
        bp = np.nan_to_num(df[bp_cols].to_numpy(dtype=np.float32), nan=0.0)
        bq = np.nan_to_num(df[bq_cols].to_numpy(dtype=np.float32), nan=0.0)
        ap = np.nan_to_num(df[ap_cols].to_numpy(dtype=np.float32), nan=0.0)
        aq = np.nan_to_num(df[aq_cols].to_numpy(dtype=np.float32), nan=0.0)
        b1 = np.maximum(bp[:, 0:1], 1e-4)
        a1 = np.maximum(ap[:, 0:1], 1e-4)

        cb2 = (bq * (bp >= b1 * 0.98)).sum(axis=1)
        ca2 = (aq * ((ap > 0) & (ap <= a1 * 1.02))).sum(axis=1)
        cb5 = (bq * (bp >= b1 * 0.945)).sum(axis=1)
        ca5 = (aq * ((ap > 0) & (ap <= a1 * 1.05))).sum(axis=1)

        in_wz = (bp >= b1 * 0.935) & (bp <= b1 * 0.997)
        wz_q = np.where(in_wz, bq, 0.0)
        wz_idx = np.argmax(wz_q, axis=1)
        rows_ar = np.arange(len(df))
        ww_px, ww_qt = bp[rows_ar, wz_idx], wz_q[rows_ar, wz_idx]

        if "max_bid_wall_price" in df.columns and "max_bid_wall_qty" in df.columns:
            mw_p = np.nan_to_num(df["max_bid_wall_price"].to_numpy(dtype=np.float32), nan=0.0)
            mw_q = np.nan_to_num(df["max_bid_wall_qty"].to_numpy(dtype=np.float32), nan=0.0)
            mw_ok = (mw_p >= b1[:, 0] * 0.935) & (mw_p <= b1[:, 0] * 0.997) & (mw_q > ww_qt)
            ww_px = np.where(mw_ok, mw_p, ww_px)
            ww_qt = np.where(mw_ok, mw_q, ww_qt)

        if "work_bid_wall_price" in df.columns and "work_bid_wall_qty" in df.columns:
            wbp = np.nan_to_num(df["work_bid_wall_price"].to_numpy(dtype=np.float32), nan=0.0)
            wbq = np.nan_to_num(df["work_bid_wall_qty"].to_numpy(dtype=np.float32), nan=0.0)
            has_wb = (wbp > 0.0) & (wbq > 0.0)
            ww_px = np.where(has_wb, wbp, ww_px)
            ww_qt = np.where(has_wb, wbq, ww_qt)
        for col_nm, cur_arr_nm in (("cum_bid_2pct", "cb2"), ("cum_bid_6pct", "cb5"), ("cum_ask_2pct", "ca2"), ("cum_ask_5pct", "ca5")):
            if col_nm in df.columns:
                cv = np.nan_to_num(df[col_nm].to_numpy(dtype=np.float32), nan=-1.0)
                if cur_arr_nm == "cb2":
                    cb2 = np.where(cv >= 0.0, cv, cb2)
                elif cur_arr_nm == "cb5":
                    cb5 = np.where(cv >= 0.0, cv, cb5)
                elif cur_arr_nm == "ca2":
                    ca2 = np.where(cv >= 0.0, cv, ca2)
                else:
                    ca5 = np.where(cv >= 0.0, cv, ca5)

        ts_chunks.append(ts_s_rg)
        val_chunks.append(np.column_stack([cb2, ca2, cb5, ca5, ww_px, ww_qt]).astype(np.float32))

    aligned, _ = _align_asof_1s(ts_grid_s, np.concatenate(ts_chunks), np.concatenate(val_chunks, axis=0), max_stale_s=30.0)
    return aligned[:, 0], aligned[:, 1], aligned[:, 2], aligned[:, 3], aligned[:, 4], aligned[:, 5]


def build_market_obs_112d() -> None:
    """Прямая сборка `rl_hybrid_market_obs_112d*.npz` + `rl_deep_lob_profile.npz` из `88d` без кэша 96d."""
    t0 = time.time()
    lob_dec = np.load(CACHE_DIR / "rl_guard_lob_cache_600h.npz", mmap_mode="r")
    ts_grid = np.asarray(lob_dec["ts"], dtype=np.int64)
    n = len(ts_grid)
    idx_ar = np.arange(n, dtype=np.int64)

    gt_cols = ["timestamp"] + [f"bid_{i}_price" for i in range(1, 6)] + [f"bid_{i}_qty" for i in range(1, 6)] + [f"ask_{i}_price" for i in range(1, 6)] + [f"ask_{i}_qty" for i in range(1, 6)]
    gt_tb = pq.read_table(PROC_DIR / "gate_depth.parquet", columns=gt_cols).to_pandas()
    gt_ts = _to_unix_s(gt_tb["timestamp"])
    gt_mid_raw = 0.5 * (np.nan_to_num(gt_tb["bid_1_price"].to_numpy(dtype=np.float32), nan=0.0) + np.nan_to_num(gt_tb["ask_1_price"].to_numpy(dtype=np.float32), nan=0.0))
    gt_bq5 = np.nan_to_num(gt_tb[[f"bid_{i}_qty" for i in range(1, 6)]].to_numpy(dtype=np.float32), nan=0.0).sum(axis=1)
    gt_aq5 = np.nan_to_num(gt_tb[[f"ask_{i}_qty" for i in range(1, 6)]].to_numpy(dtype=np.float32), nan=0.0).sum(axis=1)
    gt_imb5_raw = (gt_bq5 - gt_aq5) / (gt_bq5 + gt_aq5 + 50.0)
    gt_mat, gt_fresh = _align_asof_1s(ts_grid, gt_ts, np.column_stack([gt_mid_raw, gt_imb5_raw]).astype(np.float32), max_stale_s=30.0)
    gt_mid, gt_imb5 = gt_mat[:, 0], np.clip(gt_mat[:, 1], -1.0, 1.0)
    gt_prev15 = gt_mid[np.maximum(0, idx_ar - 15)]
    gt_ret_15s = np.where(gt_fresh & (gt_prev15 > 1e-4), np.tanh((gt_mid / np.maximum(gt_prev15, 1e-4) - 1.0) * 40.0), 0.0).astype(np.float32)

    gt_bv, gt_sv = _bin_trades_1s(ts_grid, PROC_DIR / "gate_trades.parquet")
    gt_b60, gt_s60 = causal_rolling_sum_f64(gt_bv, 60), causal_rolling_sum_f64(gt_sv, 60)
    gt_b300, gt_s300 = causal_rolling_sum_f64(gt_bv, 300), causal_rolling_sum_f64(gt_sv, 300)
    gt_cvd_60s = np.clip((gt_b60 - gt_s60) / (gt_b60 + gt_s60 + 200.0), -1.0, 1.0).astype(np.float32)
    gt_cvd_300s = np.clip((gt_b300 - gt_s300) / (gt_b300 + gt_s300 + 800.0), -1.0, 1.0).astype(np.float32)

    ob_tb = pq.read_table(PROC_DIR / "ourbit_depth.parquet", columns=["timestamp", "bid_1_price", "ask_1_price"]).to_pandas()
    ob_mid_raw = 0.5 * (np.nan_to_num(ob_tb["bid_1_price"].to_numpy(dtype=np.float32), nan=0.0) + np.nan_to_num(ob_tb["ask_1_price"].to_numpy(dtype=np.float32), nan=0.0))
    ob_mid, ob_fresh = _align_asof_1s(ts_grid, _to_unix_s(ob_tb["timestamp"]), ob_mid_raw, max_stale_s=30.0)
    ob_prev15 = ob_mid[np.maximum(0, idx_ar - 15)]
    ob_ret_15s = np.where(ob_fresh & (ob_prev15 > 1e-4), np.tanh((ob_mid / np.maximum(ob_prev15, 1e-4) - 1.0) * 40.0), 0.0).astype(np.float32)

    ob_bv, ob_sv = _bin_trades_1s(ts_grid, PROC_DIR / "ourbit_trades.parquet")
    ob_b60, ob_s60 = causal_rolling_sum_f64(ob_bv, 60), causal_rolling_sum_f64(ob_sv, 60)
    ob_b300, ob_s300 = causal_rolling_sum_f64(ob_bv, 300), causal_rolling_sum_f64(ob_sv, 300)
    ob_cvd_60s = np.clip((ob_b60 - ob_s60) / (ob_b60 + ob_s60 + 200.0), -1.0, 1.0).astype(np.float32)
    ob_cvd_300s = np.clip((ob_b300 - ob_s300) / (ob_b300 + ob_s300 + 800.0), -1.0, 1.0).astype(np.float32)

    bm_tb = pq.read_table(PROC_DIR / "binance_macro.parquet", columns=["timestamp", "btc_mid", "near_mid"]).to_pandas()
    bm_raw = np.column_stack([np.nan_to_num(bm_tb["btc_mid"].to_numpy(dtype=np.float32), nan=0.0), np.nan_to_num(bm_tb["near_mid"].to_numpy(dtype=np.float32), nan=0.0)])
    bm_mat, bm_fresh = _align_asof_1s(ts_grid, _to_unix_s(bm_tb["timestamp"]), bm_raw, max_stale_s=30.0)
    btc_m, near_m = bm_mat[:, 0], bm_mat[:, 1]
    btc_p60, btc_p900 = btc_m[np.maximum(0, idx_ar - 60)], btc_m[np.maximum(0, idx_ar - 900)]
    near_p60, near_p900 = near_m[np.maximum(0, idx_ar - 60)], near_m[np.maximum(0, idx_ar - 900)]
    btc_ret_60s = np.where(bm_fresh & (btc_p60 > 1.0), np.tanh((btc_m / np.maximum(btc_p60, 1.0) - 1.0) * 120.0), 0.0).astype(np.float32)
    btc_ret_900s = np.where(bm_fresh & (btc_p900 > 1.0), np.tanh((btc_m / np.maximum(btc_p900, 1.0) - 1.0) * 50.0), 0.0).astype(np.float32)
    near_ret_60s = np.where(bm_fresh & (near_p60 > 1e-3), np.tanh((near_m / np.maximum(near_p60, 1e-3) - 1.0) * 80.0), 0.0).astype(np.float32)
    near_ret_900s = np.where(bm_fresh & (near_p900 > 1e-3), np.tanh((near_m / np.maximum(near_p900, 1e-3) - 1.0) * 35.0), 0.0).astype(np.float32)

    cb2, ca2, cb5, ca5, ww_px, ww_qt = _extract_st_deep_profile(ts_grid)
    prof_tmp = CACHE_DIR / "rl_deep_lob_profile_tmp.npz"
    np.savez(
        prof_tmp, ts=ts_grid,
        cum_bid_2pct=cb2.astype(np.float32), cum_ask_2pct=ca2.astype(np.float32),
        cum_bid_5pct=cb5.astype(np.float32), cum_ask_5pct=ca5.astype(np.float32),
        work_bid_wall_px=ww_px.astype(np.float32), work_bid_wall_qty=ww_qt.astype(np.float32),
    )
    prof_tmp.replace(CACHE_DIR / "rl_deep_lob_profile.npz")

    for tag, in_88, in_lob, out_112 in (
        ("DEC", CACHE_DIR / "rl_hybrid_market_obs_88d.npz", CACHE_DIR / "rl_guard_lob_cache_600h.npz", CACHE_DIR / "rl_hybrid_market_obs_112d.npz"),
        ("RAW", CACHE_DIR / "rl_hybrid_market_obs_88d_raw_with_self.npz", CACHE_DIR / "rl_guard_lob_cache_600h_raw_with_self.npz", CACHE_DIR / "rl_hybrid_market_obs_112d_raw_with_self.npz"),
    ):
        if not in_88.exists() or not in_lob.exists():
            continue
        obs88 = np.load(in_88, mmap_mode="r")["market_obs_88d"]
        lob = np.load(in_lob, mmap_mode="r")
        b1_raw = np.asarray(lob["bid_p"][:, 0], dtype=np.float32)
        a1_raw = np.asarray(lob["ask_p"][:, 0], dtype=np.float32)
        st_b1 = np.maximum(b1_raw, 1e-4)
        mid = np.maximum(0.5 * (b1_raw + a1_raw), 1e-4)
        bv = np.maximum(0.0, np.asarray(lob["buy_vol"], dtype=np.float32))
        sv = np.maximum(0.0, np.asarray(lob["sell_vol"], dtype=np.float32))

        mx_cur_15m = causal_rolling_max(mid, 900)
        b_5m, s_5m = causal_rolling_sum_f64(bv, 300), causal_rolling_sum_f64(sv, 300)
        b_15m, s_15m = causal_rolling_sum_f64(bv, 900), causal_rolling_sum_f64(sv, 900)
        b_30m, s_30m = causal_rolling_sum_f64(bv, 1800), causal_rolling_sum_f64(sv, 1800)
        b_120m, s_120m = causal_rolling_sum_f64(bv, 7200), causal_rolling_sum_f64(sv, 7200)

        both_ok = gt_fresh & ob_fresh & (gt_mid > 1e-4) & (ob_mid > 1e-4)
        lead_mid = np.where(both_ok, 0.5 * (gt_mid + ob_mid), np.where(gt_fresh & (gt_mid > 1e-4), gt_mid, np.where(ob_fresh & (ob_mid > 1e-4), ob_mid, mid)))
        has_ww = (ww_px > 1e-4) & (ww_px < st_b1) & (ww_qt > 1.0)

        obs112 = np.empty((n, 112), dtype=np.float32)
        obs112[:, :88] = obs88
        obs112[:, 58] = np.where(gt_fresh & (gt_mid > 1e-4), np.tanh(((gt_mid - mid) / mid) * 50.0), 0.0)
        obs112[:, 88] = np.tanh((mid / mid[np.maximum(0, idx_ar - 1800)] - 1.0) * 12.0)
        obs112[:, 89] = np.tanh(((mid - causal_rolling_mean_padded(mid, 900)) / mid) * 25.0)
        obs112[:, 90] = np.tanh(((mx_cur_15m[np.maximum(0, idx_ar - 900)] - mx_cur_15m) / mid) * 25.0)
        obs112[:, 91] = np.clip((b_5m - s_5m) / (b_5m + s_5m + 50.0), -1.0, 1.0)
        obs112[:, 92] = np.clip((b_15m - s_15m) / (b_15m + s_15m + 150.0), -1.0, 1.0)
        obs112[:, 93] = np.clip((b_30m - s_30m) / (b_30m + s_30m + 300.0), -1.0, 1.0)
        obs112[:, 94] = np.tanh((mid / mid[np.maximum(0, idx_ar - 7200)] - 1.0) * 8.0)
        obs112[:, 95] = np.clip((b_120m - s_120m) / (b_120m + s_120m + 1000.0), -1.0, 1.0)
        obs112[:, 96] = gt_ret_15s
        obs112[:, 97] = gt_imb5
        obs112[:, 98] = gt_cvd_60s
        obs112[:, 99] = gt_cvd_300s
        obs112[:, 100] = ob_ret_15s
        obs112[:, 101] = ob_cvd_60s
        obs112[:, 102] = ob_cvd_300s
        obs112[:, 103] = np.tanh(((lead_mid - mid) / mid) * 35.0)
        obs112[:, 104] = btc_ret_60s
        obs112[:, 105] = btc_ret_900s
        obs112[:, 106] = near_ret_60s
        obs112[:, 107] = near_ret_900s
        obs112[:, 108] = np.clip((cb2 - ca2) / (cb2 + ca2 + 500.0), -1.0, 1.0)
        obs112[:, 109] = np.clip((cb5 - ca5) / (cb5 + ca5 + 1000.0), -1.0, 1.0)
        obs112[:, 110] = np.where(has_ww, np.clip((st_b1 - ww_px) / (st_b1 * 0.06), 0.0, 1.5), 1.0)
        obs112[:, 111] = np.where(has_ww, np.tanh(np.log1p(ww_px * ww_qt / 1000.0) / 4.0), 0.0)
        obs112 = np.nan_to_num(obs112, nan=0.0, posinf=3.0, neginf=-3.0)

        stds = np.std(obs112[SUBCENT_START::50], axis=0)
        assert np.all(stds > 1e-4), f"Dead channels in {tag} 112D: {np.where(stds <= 1e-4)[0]}"
        tmp_p = out_112.with_name(out_112.stem + "_tmp.npz")
        np.savez(tmp_p, market_obs_112d=obs112)
        tmp_p.replace(out_112)
        print(f"✅ [{tag} 112D] Built {out_112.name} ({obs112.shape}, {out_112.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s!", flush=True)


def build_market_obs_128d() -> None:
    """Сборка `rl_hybrid_market_obs_128d*.npz` (DEC + RAW) из `112d` + стационарной воронки L98 [112..127]."""
    t0 = time.time()
    o1 = np.load(CACHE_L98 / "order1_alpha_matrix_84d.npz", mmap_mode="r")
    ow = np.load(CACHE_L98 / "order1_wave_matrix_6d.npz", mmap_mode="r")["wave_matrix_6d"]
    r16 = np.load(CACHE_L98 / "order2_risk_matrix_16d.npz", mmap_mode="r")["risk_matrix_16d"]
    ez12 = o1["expected_z_12h"]
    p80 = o1["probs_84d"][:, 6 * 7 : 7 * 7].astype(np.float32)
    n = len(ez12)

    l98_16 = np.empty((n, 16), dtype=np.float32)
    l98_16[:, 0] = np.clip(0.5 * (ez12[:, 5] + ez12[:, 6]), -3.0, 3.0)
    l98_16[:, 1] = np.clip(ez12[:, 8], -3.0, 3.0)
    l98_16[:, 2] = np.clip(ez12[:, 9], -3.0, 3.0)
    l98_16[:, 3] = np.clip(ez12[:, 11], -3.0, 3.0)
    l98_16[:, 4] = np.clip(((p80[:, 5] + p80[:, 6]) - (p80[:, 0] + p80[:, 1])) * 3.0, -2.0, 2.0)
    l98_16[:, 5] = np.clip(p80[:, 3], 0.0, 1.0)
    l98_16[:, 6] = np.tanh(ow[:, 0] * 1.5)
    l98_16[:, 7] = np.tanh(ow[:, 1] * 0.85)
    l98_16[:, 8] = np.tanh(ow[:, 2] * 0.50)
    l98_16[:, 9] = np.tanh(ow[:, 3] * 0.30)
    l98_16[:, 10] = np.clip(ow[:, 4], 0.0, 1.0)
    l98_16[:, 11] = np.clip(ow[:, 5], 0.0, 1.0)
    l98_16[:, 12] = np.clip(r16[:, 7] - r16[:, 0], -1.0, 1.0)
    l98_16[:, 13] = np.clip(r16[:, 2], 0.0, 1.0)
    l98_16[:, 14] = np.clip(r16[:, 15], 0.0, 1.0)
    l98_16[:, 15] = np.clip(np.maximum.reduce([r16[:, 5], r16[:, 12], r16[:, 11]]), 0.0, 1.0)
    l98_16 = np.nan_to_num(l98_16, nan=0.0, posinf=3.0, neginf=-3.0)

    for tag, in_112, out_128 in (
        ("DEC", CACHE_DIR / "rl_hybrid_market_obs_112d.npz", CACHE_DIR / "rl_hybrid_market_obs_128d.npz"),
        ("RAW", CACHE_DIR / "rl_hybrid_market_obs_112d_raw_with_self.npz", CACHE_DIR / "rl_hybrid_market_obs_128d_raw_with_self.npz"),
    ):
        if in_112.exists():
            obs112 = np.load(in_112, mmap_mode="r")["market_obs_112d"]
        elif out_128.exists():
            obs112 = np.load(out_128, mmap_mode="r")["market_obs_128d"][:, :112]
        else:
            continue
        assert len(obs112) == n, f"Length mismatch: obs112={len(obs112)} vs l98={n}"
        obs128 = np.empty((n, 128), dtype=np.float32)
        obs128[:, :112] = obs112
        obs128[:, 112:128] = l98_16
        del obs112
        tmp_p = out_128.with_name(out_128.stem + "_tmp.npz")
        np.savez(tmp_p, market_obs_128d=obs128)
        tmp_p.replace(out_128)
        in_112.unlink(missing_ok=True)
        print(f"✅ [{tag} 128D] Built {out_128.name} ({obs128.shape}, {out_128.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Unified causal Order-3 market observation builder (84d / 112d / 128d).")
    ap.add_argument("--stage", choices=["84d", "112d", "128d"], default="128d")
    args = ap.parse_args()
    if args.stage == "84d":
        build_market_obs_84d()
    elif args.stage == "112d":
        build_market_obs_112d()
    else:
        build_market_obs_128d()


if __name__ == "__main__":
    main()
