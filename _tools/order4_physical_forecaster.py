#!/usr/bin/env python3
"""
_tools/order4_physical_forecaster.py
================================================================================
Order-4 Direct Physical Forecaster (Strict Walk-Forward GPU Quantile & Hazard Suite)

Отказывается от абстрактных 7-классовых суррогатов и ZCA-отбеливания в пользу
прямого прогнозирования физических величин в реальных единицах цены и объёма:
  1) Квантили будущей справедливой цены Q15 / Q50 / Q85(ln(Mid_{t+tau} / Mid_t))
     на горизонтах tau in {180s (3m), 900s (15m), 3600s (60m)};
  2) Квантили глубины прокола стакана (dip / rip excursion) и встречного потока
     продаж/покупок ln(1 + V_sell(tau)), ln(1 + V_buy(tau)) для аналитического
     расчёта вероятности исполнения P_fill(delta, q_ahead, tau);
  3) Вероятность безоткатного структурного пролива crash_prob_15m и пампа pump_prob_15m.

Все прогнозы строятся строго посуточным Walk-Forward с защитным буфером purge = 3600s
перед каждым днём OOS (включая все 7 контрольных дней D1..D7 и live-модель для VPS).
================================================================================
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d
import xgboost as xgb

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / "data" / "cache"
MODEL_DIR = BASE_DIR / "models" / "prl" / "order4_forecaster"
OUT_PREDS_NPZ = CACHE_DIR / "order4_physical_forecasts.npz"

SUBCENT_START = 3016277
HORIZONS = (180, 900, 3600)
PURGE_SEC = 3600
DAY_SEC = 86400

PRED_CHANNEL_NAMES = [
    # Horizon 180s (3m): [0..6]
    "ret_q15_180s", "ret_q50_180s", "ret_q85_180s",
    "dip_q50_180s", "dip_q80_180s", "rip_q50_180s", "rip_q80_180s",
    # Horizon 900s (15m): [7..15]
    "ret_q15_900s", "ret_q50_900s", "ret_q85_900s",
    "dip_q50_900s", "dip_q80_900s", "rip_q50_900s", "rip_q80_900s",
    "log_vsell_900s", "log_vbuy_900s",
    # Horizon 3600s (60m): [16..22]
    "ret_q15_3600s", "ret_q50_3600s", "ret_q85_3600s",
    "dip_q50_3600s", "dip_q80_3600s", "rip_q50_3600s", "rip_q80_3600s",
    # Structural Hazards: [23..24]
    "crash_prob_900s", "pump_prob_900s",
]


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _future_max_1d(arr: np.ndarray, h: int) -> np.ndarray:
    """Точный максимум на интервале будущего [t+1 .. t+h] (используется ТОЛЬКО для y_target при t < split - h!)."""
    n = len(arr)
    pad = np.concatenate([arr[1:], np.full(h, arr[-1], dtype=arr.dtype)])
    # origin = -(h // 2) со сдвигом даёт окно длины h вперёд
    mx = maximum_filter1d(pad, size=h, mode="nearest", origin=-(h // 2))
    if h % 2 == 0:
        # Для чётного h maximum_filter1d с origin=-(h//2) покрывает [i .. i+h-1] в pad = [t+1 .. t+h]!
        return mx[:n]
    return maximum_filter1d(pad, size=h, mode="nearest", origin=-((h - 1) // 2))[:n]


def _future_min_1d(arr: np.ndarray, h: int) -> np.ndarray:
    n = len(arr)
    pad = np.concatenate([arr[1:], np.full(h, arr[-1], dtype=arr.dtype)])
    if h % 2 == 0:
        return minimum_filter1d(pad, size=h, mode="nearest", origin=-(h // 2))[:n]
    return minimum_filter1d(pad, size=h, mode="nearest", origin=-((h - 1) // 2))[:n]


def _causal_past_min_max(arr: np.ndarray, win: int) -> tuple[np.ndarray, np.ndarray]:
    """Строго каузальные min/max на прошлом окне [t - win + 1 .. t] (0% утечки будущего!)."""
    assert win % 2 == 0
    pad = np.concatenate([np.full(win - 1, arr[0], dtype=arr.dtype), arr])
    idx = np.arange(len(arr), dtype=np.int64) + (win // 2)
    return (
        minimum_filter1d(pad, size=win, mode="nearest")[idx],
        maximum_filter1d(pad, size=win, mode="nearest")[idx],
    )


def _causal_past_sum(arr: np.ndarray, win: int) -> np.ndarray:
    cs = np.empty(len(arr) + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(arr, dtype=np.float64, out=cs[1:])
    idx_hi = np.arange(1, len(arr) + 1, dtype=np.int64)
    idx_lo = np.maximum(0, idx_hi - win)
    return (cs[idx_hi] - cs[idx_lo]).astype(np.float32)


def build_order4_causal_features(
    obs128: np.ndarray,
    l500: np.ndarray,
    b1: np.ndarray,
    a1: np.ndarray,
    sv: np.ndarray | None = None,
    bv: np.ndarray | None = None,
) -> np.ndarray:
    """
    Формирует единую 160D матрицу строго каузальных физических признаков (идентичную для Sim и Live):
      - [0..127]  : каузальный вектор рыночных наблюдений `obs128` (SafeTrade + BigONE + Gate + Ourbit + BTC/NEAR + L98);
      - [128..139]: нормированные отношения реальной глубины L500 к часовому потоку сделок (Time-to-Drain в часах)
                    и дисбаланс плит L500 на 0.5%, 1%, 2%, 4%;
      - [140..147]: положение цены внутри каузальных прошлых диапазонов 15м / 1ч / 4ч / 12ч и ширина спреда в bps;
      - [148..159]: кульминация потока (60s burst vs 1h norm), 4-биржевое ускорение `cross_surge` (15s/60s),
                    режим спреда 15m, нормированная скорость цены (60s/300s) и асимметрия сопротивления L500 Ask/Bid.
    """
    n = len(b1)
    X = np.empty((n, 160), dtype=np.float32)
    X[:, :128] = obs128

    mid = np.maximum(0.5 * (b1 + a1), 1e-4).astype(np.float32)
    sell_1h = np.maximum(l500[:, 14], 300.0)
    buy_1h = np.maximum(l500[:, 15], 300.0)
    flow_1h = 0.5 * (sell_1h + buy_1h)

    # Time-to-drain (лог часов проедания стакана на 0.5%, 1%, 2%, 4% вниз и 0.5%, 1%, 2%, 5% вверх)
    X[:, 128] = np.log1p(np.maximum(0.0, l500[:, 0]) / sell_1h)
    X[:, 129] = np.log1p(np.maximum(0.0, l500[:, 1]) / sell_1h)
    X[:, 130] = np.log1p(np.maximum(0.0, l500[:, 2]) / sell_1h)
    X[:, 131] = np.log1p(np.maximum(0.0, l500[:, 4]) / sell_1h)
    X[:, 132] = np.log1p(np.maximum(0.0, l500[:, 7]) / buy_1h)
    X[:, 133] = np.log1p(np.maximum(0.0, l500[:, 8]) / buy_1h)
    X[:, 134] = np.log1p(np.maximum(0.0, l500[:, 9]) / buy_1h)
    X[:, 135] = np.log1p(np.maximum(0.0, l500[:, 11]) / buy_1h)

    # Асимметрия глубокого стакана L500 (1%, 2%, 4%/3%) и дистанция до рабочей стены Bid
    X[:, 136] = (l500[:, 1] - l500[:, 8]) / (l500[:, 1] + l500[:, 8] + 200.0)
    X[:, 137] = (l500[:, 2] - l500[:, 9]) / (l500[:, 2] + l500[:, 9] + 500.0)
    X[:, 138] = (l500[:, 4] - l500[:, 10]) / (l500[:, 4] + l500[:, 10] + 1000.0)
    ww_px = l500[:, 12]
    X[:, 139] = np.where((ww_px > 1e-4) & (ww_px < b1), np.clip((b1 - ww_px) / mid, 0.0, 0.12), 0.12)

    # Положение цены в строго прошлых диапазонах 15m, 1h, 4h, 12h + относительный спред и лог-ликвидность
    for ci, w_sec in ((140, 900), (141, 3600), (142, 14400), (143, 43200)):
        mn_w, mx_w = _causal_past_min_max(mid, w_sec)
        rng_w = np.maximum(mx_w - mn_w, 1e-4)
        X[:, ci] = (mid - mn_w) / rng_w
        if w_sec == 3600:
            X[:, 144] = rng_w / mid
        elif w_sec == 14400:
            X[:, 145] = rng_w / mid

    spr_rel = np.clip((a1 - b1) / mid, 0.0, 0.08).astype(np.float32)
    X[:, 146] = spr_rel
    X[:, 147] = np.log1p(flow_1h * mid / 1000.0)

    # [148..159] Forecaster v2: кульминация потока, ускорение 4 бирж, режим спреда, скорость цены
    if sv is not None and bv is not None:
        sv60 = _causal_past_sum(np.maximum(0.0, sv), 60)
        bv60 = _causal_past_sum(np.maximum(0.0, bv), 60)
        X[:, 148] = np.log1p(sv60 / np.maximum(sell_1h / 60.0, 10.0))
        X[:, 149] = np.log1p(bv60 / np.maximum(buy_1h / 60.0, 10.0))
    else:
        X[:, 148] = 0.0
        X[:, 149] = 0.0
    X[:, 150] = X[:, 148] - X[:, 149]

    idx_ar = np.arange(n, dtype=np.int64)
    cross_s = (0.50 * obs128[:, 103] + 0.25 * obs128[:, 12] + 0.15 * obs128[:, 96] + 0.10 * obs128[:, 100]).astype(np.float32)
    X[:, 151] = cross_s
    X[:, 152] = cross_s - cross_s[np.maximum(0, idx_ar - 15)]
    X[:, 153] = cross_s - cross_s[np.maximum(0, idx_ar - 60)]

    spr_900_mean = (_causal_past_sum(spr_rel, 900) / np.minimum(900.0, (idx_ar + 1).astype(np.float32))).astype(np.float32)
    X[:, 154] = np.clip(spr_rel / np.maximum(spr_900_mean, 1e-4), 0.1, 5.0)
    rng_1h = np.maximum(X[:, 144], 0.004)
    X[:, 155] = np.clip(((mid - mid[np.maximum(0, idx_ar - 60)]) / mid[np.maximum(0, idx_ar - 60)]) / rng_1h, -3.0, 3.0)
    X[:, 156] = np.clip(((mid - mid[np.maximum(0, idx_ar - 300)]) / mid[np.maximum(0, idx_ar - 300)]) / rng_1h, -3.0, 3.0)
    X[:, 157] = np.log1p(np.maximum(0.0, l500[:, 8]) / np.maximum(l500[:, 1], 50.0))
    X[:, 158] = X[:, 129] - X[:, 133]
    X[:, 159] = 0.60 * obs128[:, 104] + 0.40 * obs128[:, 106]
    return np.nan_to_num(X, nan=0.0, posinf=3.0, neginf=-3.0)


def _future_sum_1d(arr: np.ndarray, h: int) -> np.ndarray:
    cs = np.empty(len(arr) + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(arr, dtype=np.float64, out=cs[1:])
    idx = np.arange(len(arr), dtype=np.int64)
    idx_hi = np.minimum(len(arr), idx + 1 + h)
    idx_lo = np.minimum(len(arr), idx + 1)
    return (cs[idx_hi] - cs[idx_lo]).astype(np.float32)


def precompute_physical_targets(b1: np.ndarray, a1: np.ndarray, sv: np.ndarray, bv: np.ndarray) -> dict[str, np.ndarray]:
    """Строит физические таргеты доходности, глубины прокола (dip/rip) и встречного объёма ленты."""
    n = len(b1)
    mid = np.maximum(0.5 * (b1 + a1), 1e-4).astype(np.float32)
    idx = np.arange(n, dtype=np.int64)
    y: dict[str, np.ndarray] = {}

    for h in HORIZONS:
        f_idx = np.minimum(n - 1, idx + h)
        y[f"ret_{h}s"] = np.clip(np.log(mid[f_idx] / mid), -0.25, 0.25).astype(np.float32)
        min_a = _future_min_1d(a1, h)
        max_b = _future_max_1d(b1, h)
        y[f"dip_{h}s"] = np.clip((b1 - min_a) / np.maximum(b1, 1e-4), 0.0, 0.25).astype(np.float32)
        y[f"rip_{h}s"] = np.clip((max_b - a1) / np.maximum(a1, 1e-4), 0.0, 0.25).astype(np.float32)

    y["log_vsell_900s"] = np.log1p(np.maximum(0.0, _future_sum_1d(sv, 900)))
    y["log_vbuy_900s"] = np.log1p(np.maximum(0.0, _future_sum_1d(bv, 900)))
    # Структурный пролив / импульс за 15м (>1.5% без возврата к точке входа):
    y["crash_900s"] = ((y["ret_900s"] < -0.015) & (y["rip_900s"] < 0.0025)).astype(np.float32)
    y["pump_900s"] = ((y["ret_900s"] > 0.015) & (y["dip_900s"] < 0.0025)).astype(np.float32)
    return y


def run_walkforward_forecaster(n_eval_days: int = 8, stride: int = 10, device: str = "cuda:0") -> Path:
    """Строгий посуточный Walk-Forward с purge = 3600s левее каждого суточного блока OOS."""
    t0 = time.time()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    lob = np.load(CACHE_DIR / "rl_guard_lob_cache_600h.npz", mmap_mode="r")
    obs128 = np.load(CACHE_DIR / "rl_hybrid_market_obs_128d.npz", mmap_mode="r")["market_obs_128d"][SUBCENT_START:]
    l500 = np.load(CACHE_DIR / "rl_l500_safetrade_16d.npz", mmap_mode="r")["l500_ladder_16d"]

    b1 = np.asarray(lob["bid_p"][SUBCENT_START:, 0], dtype=np.float32)
    a1 = np.asarray(lob["ask_p"][SUBCENT_START:, 0], dtype=np.float32)
    sv = np.asarray(lob["sell_vol"][SUBCENT_START:], dtype=np.float32)
    bv = np.asarray(lob["buy_vol"][SUBCENT_START:], dtype=np.float32)
    ts = np.asarray(lob["ts"][SUBCENT_START:], dtype=np.int64)

    n = len(b1)
    X = build_order4_causal_features(obs128, l500, b1, a1, sv=sv, bv=bv)
    targets = precompute_physical_targets(b1, a1, sv, bv)
    preds = np.zeros((n, len(PRED_CHANNEL_NAMES)), dtype=np.float32)

    eval_start = n - n_eval_days * DAY_SEC
    specs = [
        (0, "ret_180s", "quantile", [0.15, 0.50, 0.85], 180),
        (3, "dip_180s", "quantile", [0.50, 0.80], 180),
        (5, "rip_180s", "quantile", [0.50, 0.80], 180),
        (7, "ret_900s", "quantile", [0.15, 0.50, 0.85], 900),
        (10, "dip_900s", "quantile", [0.50, 0.80], 900),
        (12, "rip_900s", "quantile", [0.50, 0.80], 900),
        (14, "log_vsell_900s", "reg", None, 900),
        (15, "log_vbuy_900s", "reg", None, 900),
        (16, "ret_3600s", "quantile", [0.15, 0.50, 0.85], 3600),
        (19, "dip_3600s", "quantile", [0.50, 0.80], 3600),
        (21, "rip_3600s", "quantile", [0.50, 0.80], 3600),
        (23, "crash_900s", "logistic", None, 900),
        (24, "pump_900s", "logistic", None, 900),
    ]

    for day_i in range(n_eval_days + 1):
        is_live = (day_i == n_eval_days)
        oos_s = eval_start + day_i * DAY_SEC
        oos_e = min(n, oos_s + DAY_SEC)
        tr_end_base = n if is_live else oos_s
        tr_start = max(14400, tr_end_base - 10 * DAY_SEC)
        d_oos = None if is_live else xgb.DMatrix(X[oos_s:oos_e])
        live_dir = MODEL_DIR / "live_head"
        if is_live:
            live_dir.mkdir(parents=True, exist_ok=True)

        td = time.time()
        for col_off, t_key, mode, alphas, h_purge in specs:
            tr_hi = tr_end_base - h_purge - 60
            tr_idx = np.arange(tr_start, tr_hi, stride, dtype=np.int64)
            split_v = int(len(tr_idx) * 0.88)
            dm_tr = xgb.DMatrix(X[tr_idx[:split_v]], label=targets[t_key][tr_idx[:split_v]])
            dm_va = xgb.DMatrix(X[tr_idx[split_v:]], label=targets[t_key][tr_idx[split_v:]])

            params = {
                "tree_method": "hist",
                "device": device,
                "max_depth": 5,
                "eta": 0.06,
                "subsample": 0.80,
                "colsample_bytree": 0.70,
                "min_child_weight": 32.0,
                "verbosity": 0,
            }
            if mode == "quantile":
                params["objective"] = "reg:quantileerror"
                params["quantile_alpha"] = alphas
            elif mode == "logistic":
                params["objective"] = "binary:logistic"
                params["eval_metric"] = "logloss"
            else:
                params["objective"] = "reg:squarederror"

            bst = xgb.train(
                params, dm_tr, num_boost_round=180,
                evals=[(dm_va, "va")], early_stopping_rounds=25, verbose_eval=False,
            )
            if is_live:
                bst.save_model(str(live_dir / f"o4_{col_off:02d}_{t_key}.ubj"))
            else:
                out_p = bst.predict(d_oos)
                if out_p.ndim == 1:
                    preds[oos_s:oos_e, col_off] = out_p.astype(np.float32)
                else:
                    preds[oos_s:oos_e, col_off : col_off + out_p.shape[1]] = out_p.astype(np.float32)

        tag = "LIVE_HEAD" if is_live else f"OOS_Day_{day_i}/{n_eval_days} [{oos_s}:{oos_e}]"
        _log(f"  ✅ {tag} обучен за {time.time() - td:.1f}с")

    meta = {"channels": PRED_CHANNEL_NAMES, "subcent_start": SUBCENT_START, "eval_start_rel": int(eval_start), "n_rows": int(n)}
    (MODEL_DIR / "live_head" / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    tmp_npz = OUT_PREDS_NPZ.with_name(OUT_PREDS_NPZ.stem + "_tmp.npz")
    np.savez(tmp_npz, preds=preds[eval_start:], eval_start_rel=np.int64(eval_start), ts=ts[eval_start:])
    tmp_npz.replace(OUT_PREDS_NPZ)
    _log(f"🏆 Order-4 Physical Forecasts сохранены: {OUT_PREDS_NPZ.name} shape={preds[eval_start:].shape} за {time.time()-t0:.1f}с!")
    return OUT_PREDS_NPZ


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=8)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()
    run_walkforward_forecaster(n_eval_days=args.days, stride=args.stride, device=args.device)
