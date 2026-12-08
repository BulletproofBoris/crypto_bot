#!/usr/bin/env python3
"""
_tools/build_order11_rolling_wf_dual_gpu.py
================================================================================
Инкрементальное расширение Walk-Forward полигона для 38D ансамбля Order-11:
  - Загружает запечатанный префикс из `order11_wf_rolling_{world}.npz` (если есть)
    или из базовых 21-дневных кэшей `order8_wf21d_{world}.npz` / `order8_*_21d_dec.npz`.
  - Запечатывает все полные суточные блоки (DAY_SEC), которые уже посчитаны, и
    дообучает только свежий приросший хвост [sealed_full_days * DAY_SEC : n - ev]
    с честным purge-отступом `h_purge + 60` на обоих RTX 5060 Ti.
================================================================================
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import xgboost as xgb

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from _tools.build_order8_wf21d_dual_gpu import (
    ALL_SPECS_38,
    SwiGLUNet,
    TEACHER_SPECS_16,
    build_order8_targets,
)
from _tools.order4_physical_forecaster import (
    CACHE_DIR,
    DAY_SEC,
    SUBCENT_START,
    build_order4_causal_features,
)


def _load_world_full(world: str):
    lob_n = "rl_guard_lob_cache_600h_raw_with_self.npz" if world == "raw" else "rl_guard_lob_cache_600h.npz"
    obs_n = "rl_hybrid_market_obs_128d_raw_with_self.npz" if world == "raw" else "rl_hybrid_market_obs_128d.npz"
    lob = np.load(CACHE_DIR / lob_n, mmap_mode="r")
    obs128 = np.load(CACHE_DIR / obs_n, mmap_mode="r")["market_obs_128d"][SUBCENT_START:]
    l500 = np.load(CACHE_DIR / "rl_l500_safetrade_16d.npz", mmap_mode="r")["l500_ladder_16d"]
    n = min(len(lob["bid_p"]) - SUBCENT_START, len(obs128), len(l500))
    b1 = np.asarray(lob["bid_p"][SUBCENT_START : SUBCENT_START + n, 0], dtype=np.float32)
    a1 = np.asarray(lob["ask_p"][SUBCENT_START : SUBCENT_START + n, 0], dtype=np.float32)
    bq1 = np.asarray(lob["bid_q"][SUBCENT_START : SUBCENT_START + n, 0], dtype=np.float32)
    sv = np.asarray(lob["sell_vol"][SUBCENT_START : SUBCENT_START + n], dtype=np.float32)
    bv = np.asarray(lob["buy_vol"][SUBCENT_START : SUBCENT_START + n], dtype=np.float32)
    ts = np.asarray(lob["ts"][SUBCENT_START : SUBCENT_START + n], dtype=np.int64)
    X = build_order4_causal_features(obs128[:n], l500[:n], b1, a1, sv=sv, bv=bv)
    tg = build_order8_targets(b1, a1, bq1, sv, bv)
    return X, tg, ts, n


def _train_xgb_slice(X, tg, s_rel, e_rel, eval_start, specs, preds, stride=8, max_depth=5, eta=0.055, min_cw=32.0, n_round=180, early=22):
    oos_s = eval_start + s_rel
    oos_e = eval_start + e_rel
    tr_start = max(14400, oos_s - 10 * DAY_SEC)
    d_oos = xgb.DMatrix(X[oos_s:oos_e])
    for col_off, t_key, mode, alphas, h_purge in specs:
        tr_end = oos_s - h_purge - 60
        tr_start_eff = max(3600, tr_end - 3600 * 4) if (tr_end - tr_start < 3600) else tr_start
        tr_idx = np.arange(tr_start_eff, tr_end, stride, dtype=np.int64)
        sp = int(len(tr_idx) * 0.88)
        dm_tr = xgb.DMatrix(X[tr_idx[:sp]], label=tg[t_key][tr_idx[:sp]])
        dm_va = xgb.DMatrix(X[tr_idx[sp:]], label=tg[t_key][tr_idx[sp:]])
        prms = {
            "tree_method": "hist",
            "device": "cuda:0",
            "max_depth": max_depth,
            "eta": eta,
            "subsample": 0.80,
            "colsample_bytree": 0.70,
            "min_child_weight": min_cw,
            "verbosity": 0,
        }
        if mode == "quantile":
            prms["objective"] = "reg:quantileerror"
            prms["quantile_alpha"] = alphas
        elif mode == "logistic":
            prms["objective"] = "binary:logistic"
            prms["eval_metric"] = "logloss"
        else:
            prms["objective"] = "reg:squarederror"
        bst = xgb.train(prms, dm_tr, num_boost_round=n_round, evals=[(dm_va, "va")], early_stopping_rounds=early, verbose_eval=False)
        pa = bst.predict(d_oos)
        if pa.ndim == 1:
            preds[s_rel:e_rel, col_off] = pa.astype(np.float32)
        else:
            preds[s_rel:e_rel, col_off : col_off + pa.shape[1]] = pa.astype(np.float32)


def run_wf_rolling(world: str, stride: int = 8):
    t0 = time.perf_counter()
    roll_p = CACHE_DIR / f"order11_wf_rolling_{world}.npz"
    base_p = CACHE_DIR / f"order8_wf21d_{world}.npz"
    src_p = roll_p if roll_p.exists() else base_p
    prev = np.load(src_p, mmap_mode="r")
    ev = int(prev["eval_start_rel"])
    prev_preds = np.asarray(prev["preds"], dtype=np.float32)
    sealed_days = prev_preds.shape[0] // DAY_SEC

    X, tg, ts, n = _load_world_full(world)
    n_oos = n - ev
    assert n_oos >= sealed_days * DAY_SEC, f"Data shrunk: n_oos={n_oos} < sealed={sealed_days * DAY_SEC}"

    preds = np.zeros((n_oos, 38), dtype=np.float32)
    sealed_len = sealed_days * DAY_SEC
    preds[:sealed_len] = prev_preds[:sealed_len]

    cur = sealed_len
    print(f"[O11 WF-{world.upper()}] Base={src_p.name} sealed={sealed_days}d ({sealed_len:,}s), target={n_oos:,}s (+{n_oos-sealed_len:,}s)", flush=True)
    while cur < n_oos:
        nxt = min(n_oos, cur + DAY_SEC)
        td = time.perf_counter()
        _train_xgb_slice(X, tg, cur, nxt, ev, ALL_SPECS_38, preds, stride=stride)
        print(f"  [O11 WF-{world.upper()}] Slice [{cur:,}..{nxt:,}] ({nxt-cur:,}s) DONE in {time.perf_counter()-td:.1f}s", flush=True)
        cur = nxt

    tmp_p = roll_p.with_name(roll_p.stem + "_tmp.npz")
    np.savez(tmp_p, preds=preds, eval_start_rel=np.int64(ev), ts=ts[ev:n], n_subcent=np.int64(n))
    tmp_p.replace(roll_p)
    print(f"[O11 WF-{world.upper()} SAVED {(time.perf_counter()-t0)/60:.2f}m] -> {roll_p.name} shape={preds.shape}", flush=True)


def run_deepxgb16_rolling(stride: int = 8):
    t0 = time.perf_counter()
    wf_ref = np.load(CACHE_DIR / "order8_wf21d_dec.npz", mmap_mode="r")
    ev = int(wf_ref["eval_start_rel"])
    roll_p = CACHE_DIR / "order11_deepxgb16_rolling_dec.npz"
    base_p = CACHE_DIR / "order8_deepxgb16_21d_dec.npz"
    src_p = roll_p if roll_p.exists() else base_p
    prev_preds = np.asarray(np.load(src_p, mmap_mode="r")["preds"], dtype=np.float32)
    sealed_days = prev_preds.shape[0] // DAY_SEC

    X, tg, _, n = _load_world_full("dec")
    n_oos = n - ev
    preds = np.zeros((n_oos, 16), dtype=np.float32)
    sealed_len = sealed_days * DAY_SEC
    preds[:sealed_len] = prev_preds[:sealed_len]

    cur = sealed_len
    print(f"[O11 DeepXGB16] Base={src_p.name} sealed={sealed_days}d, target={n_oos:,}s (+{n_oos-sealed_len:,}s)", flush=True)
    while cur < n_oos:
        nxt = min(n_oos, cur + DAY_SEC)
        td = time.perf_counter()
        _train_xgb_slice(X, tg, cur, nxt, ev, TEACHER_SPECS_16, preds, stride=stride, max_depth=7, eta=0.04, min_cw=64.0, n_round=260, early=25)
        print(f"  [O11 DeepXGB16] Slice [{cur:,}..{nxt:,}] ({nxt-cur:,}s) DONE in {time.perf_counter()-td:.1f}s", flush=True)
        cur = nxt

    tmp = roll_p.with_name(roll_p.stem + "_tmp.npz")
    np.savez(tmp, preds=preds, eval_start_rel=np.int64(ev), n_subcent=np.int64(n))
    tmp.replace(roll_p)
    print(f"[O11 DeepXGB16 SAVED {(time.perf_counter()-t0)/60:.2f}m] -> {roll_p.name} shape={preds.shape}", flush=True)


def run_neural16_rolling(stride: int = 8):
    t0 = time.perf_counter()
    wf_ref = np.load(CACHE_DIR / "order8_wf21d_dec.npz", mmap_mode="r")
    ev = int(wf_ref["eval_start_rel"])
    roll_p = CACHE_DIR / "order11_neural16_rolling_dec.npz"
    base_p = CACHE_DIR / "order8_neural16_21d_dec.npz"
    src_p = roll_p if roll_p.exists() else base_p
    prev_preds = np.asarray(np.load(src_p, mmap_mode="r")["preds"], dtype=np.float32)
    sealed_days = prev_preds.shape[0] // DAY_SEC

    X, tg, _, n = _load_world_full("dec")
    n_oos = n - ev
    preds = np.zeros((n_oos, 16), dtype=np.float32)
    sealed_len = sealed_days * DAY_SEC
    preds[:sealed_len] = prev_preds[:sealed_len]

    Y = np.stack([
        tg["ret_900s"] * 100, tg["ret_900s"] * 100, tg["ret_900s"] * 100,
        tg["crash_900s"], tg["fill_b0"], tg["edge_pos"], tg["qsurv"],
        tg["p_knife_180s"], tg["p_adverse_fill_60s"], tg["p_carousel_win"],
        tg["p_dip35_win"], tg["p_dip80_win"],
        tg["p_bull_surge_900s"], tg["p_bull_pullback_win"], tg["p_rally_cont_300s"], tg["p_blowoff_top_300s"],
    ], axis=1).astype(np.float32)

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    bce = nn.BCEWithLogitsLoss()
    qs = torch.tensor([0.15, 0.50, 0.85], device=dev)

    cur = sealed_len
    print(f"[O11 Neural16] Base={src_p.name} sealed={sealed_days}d, target={n_oos:,}s (+{n_oos-sealed_len:,}s)", flush=True)
    while cur < n_oos:
        nxt = min(n_oos, cur + DAY_SEC)
        td = time.perf_counter()
        oos_s = ev + cur
        oos_e = ev + nxt
        tr_start = max(14400, oos_s - 10 * DAY_SEC)
        idx = np.arange(tr_start, oos_s - 1860, stride, dtype=np.int64)
        mu = X[idx].mean(0, keepdims=True)
        sd = np.maximum(1e-3, X[idx].std(0, keepdims=True))
        Xt = torch.from_numpy((X[idx] - mu) / sd)
        Yt = torch.from_numpy(Y[idx])
        Xo = torch.from_numpy((X[oos_s:oos_e] - mu) / sd).to(dev)
        acc = np.zeros((nxt - cur, 16), np.float32)
        for seed in (11, 29, 47):
            torch.manual_seed(seed)
            m = SwiGLUNet(X.shape[1], h=256, d_out=16).to(dev)
            opt = torch.optim.AdamW(m.parameters(), lr=1.2e-3, weight_decay=2e-4)
            dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xt, Yt), batch_size=2048, shuffle=True)
            for _ in range(10):
                m.train()
                for xb, yb in dl:
                    xb, yb = xb.to(dev), yb.to(dev)
                    out = m(xb)
                    err = yb[:, :3] - out[:, :3]
                    loss = torch.maximum(qs * err, (qs - 1.0) * err).mean() + bce(out[:, 3:], yb[:, 3:])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            m.eval()
            with torch.no_grad():
                p = m(Xo)
                p[:, :3] /= 100.0
                p[:, 3:] = torch.sigmoid(p[:, 3:])
                acc += p.cpu().numpy() / 3.0
        preds[cur:nxt] = acc
        print(f"  [O11 Neural16] Slice [{cur:,}..{nxt:,}] ({nxt-cur:,}s) DONE in {time.perf_counter()-td:.1f}s", flush=True)
        cur = nxt

    tmp = roll_p.with_name(roll_p.stem + "_tmp.npz")
    np.savez(tmp, preds=preds, eval_start_rel=np.int64(ev), n_subcent=np.int64(n))
    tmp.replace(roll_p)
    print(f"[O11 Neural16 SAVED {(time.perf_counter()-t0)/60:.2f}m] -> {roll_p.name} shape={preds.shape}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=("wf_dec", "wf_raw", "wf_both", "xgb16", "neural16", "teachers_both", "all"), default="all")
    ap.add_argument("--stride", type=int, default=8)
    args = ap.parse_args()
    py = sys.executable

    if args.task in ("wf_both", "all"):
        p0 = subprocess.Popen([py, __file__, "--task", "wf_dec", "--stride", str(args.stride)], env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"})
        p1 = subprocess.Popen([py, __file__, "--task", "wf_raw", "--stride", str(args.stride)], env={**os.environ, "CUDA_VISIBLE_DEVICES": "1"})
        if p0.wait() != 0 or p1.wait() != 0:
            raise SystemExit(1)
    if args.task in ("teachers_both", "all"):
        p0 = subprocess.Popen([py, __file__, "--task", "xgb16", "--stride", str(args.stride)], env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"})
        p1 = subprocess.Popen([py, __file__, "--task", "neural16", "--stride", str(args.stride)], env={**os.environ, "CUDA_VISIBLE_DEVICES": "1"})
        if p0.wait() != 0 or p1.wait() != 0:
            raise SystemExit(1)
    if args.task == "wf_dec":
        run_wf_rolling("dec", args.stride)
    elif args.task == "wf_raw":
        run_wf_rolling("raw", args.stride)
    elif args.task == "xgb16":
        run_deepxgb16_rolling(args.stride)
    elif args.task == "neural16":
        run_neural16_rolling(args.stride)


if __name__ == "__main__":
    main()
