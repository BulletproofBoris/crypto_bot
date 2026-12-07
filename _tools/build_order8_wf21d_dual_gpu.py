import argparse, os, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import xgboost as xgb

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
from _tools.order4_physical_forecaster import (
    CACHE_DIR,
    DAY_SEC,
    SUBCENT_START,
    _future_max_1d,
    _future_min_1d,
    _future_sum_1d,
    build_order4_causal_features,
    precompute_physical_targets,
)


class SwiGLUNet(nn.Module):
    def __init__(self, d_in: int, h: int = 256, d_out: int = 12):
        super().__init__()
        self.in_p = nn.Sequential(nn.Linear(d_in, h), nn.LayerNorm(h), nn.SiLU())
        self.g1 = nn.Linear(h, h); self.v1 = nn.Linear(h, h); self.n1 = nn.LayerNorm(h)
        self.g2 = nn.Linear(h, h); self.v2 = nn.Linear(h, h); self.n2 = nn.LayerNorm(h)
        self.drop = nn.Dropout(0.15); self.head = nn.Linear(h, d_out)

    def forward(self, x):
        h = self.in_p(x)
        h = self.n1(h + self.drop(torch.nn.functional.silu(self.g1(h)) * self.v1(h)))
        h = self.n2(h + self.drop(torch.nn.functional.silu(self.g2(h)) * self.v2(h)))
        return self.head(h)


def _shift_left_hold(arr: np.ndarray, k: int) -> np.ndarray:
    out = np.empty_like(arr)
    if k <= 0:
        out[:] = arr
    else:
        out[:-k] = arr[k:]
        out[-k:] = arr[-1]
    return out


def _build_bold_micro_targets12(b1: np.ndarray, a1: np.ndarray, sv: np.ndarray, bv: np.ndarray) -> np.ndarray:
    n = len(b1)
    b1_f = np.maximum(1e-4, b1.astype(np.float32))
    a1_f = np.maximum(b1_f + 1e-4, a1.astype(np.float32))
    mid = 0.5 * (b1_f + a1_f)
    min_a60 = _future_min_1d(a1_f, 60)
    min_a180 = _future_min_1d(a1_f, 180)
    min_a300 = _future_min_1d(a1_f, 300)
    min_a600 = _future_min_1d(a1_f, 600)
    max_b180 = _future_max_1d(b1_f, 180)
    max_b300 = _future_max_1d(b1_f, 300)
    max_b600 = _future_max_1d(b1_f, 600)
    idx = np.arange(n, dtype=np.int64)

    Y = np.zeros((n, 12), dtype=np.float32)
    Y[:, 0] = (min_a60 <= b1_f + 0.0001).astype(np.float32)
    Y[:, 1] = (min_a180 <= b1_f * 0.9999).astype(np.float32)
    Y[:, 2] = (min_a300 <= b1_f * 0.9985).astype(np.float32)
    Y[:, 3] = (min_a600 <= b1_f * 0.9965).astype(np.float32)
    Y[:, 4] = (min_a600 <= b1_f * 0.9925).astype(np.float32)
    Y[:, 5] = ((Y[:, 0] > 0.5) & (max_b180 >= (b1_f + 0.0001) * 1.0022)).astype(np.float32)
    Y[:, 6] = ((Y[:, 1] > 0.5) & (max_b300 >= b1_f * 1.0030)).astype(np.float32)
    Y[:, 7] = ((min_a300 <= b1_f * 0.9980) & (max_b600 >= b1_f * 1.0025)).astype(np.float32)
    Y[:, 8] = np.clip(np.log(mid[np.minimum(n - 1, idx + 60)] / mid), -0.12, 0.12)
    Y[:, 9] = np.clip(np.log(mid[np.minimum(n - 1, idx + 180)] / mid), -0.15, 0.15)
    Y[:, 10] = np.log1p(np.maximum(0.0, _future_sum_1d(sv.astype(np.float32), 60)))
    Y[:, 11] = np.log1p(np.maximum(0.0, _future_sum_1d(bv.astype(np.float32), 60)))
    return Y


def _build_carousel_target(b1: np.ndarray, a1: np.ndarray, sv: np.ndarray, bv: np.ndarray) -> np.ndarray:
    px_in = np.minimum(a1 - 0.0001, b1 + 0.0001)
    eff_sell_b = np.where(sv >= 12.0, b1, 1e9).astype(np.float32)
    touch_90 = _future_min_1d(eff_sell_b, 90) <= px_in + 1e-5
    eff_buy_a = np.where(bv >= 12.0, a1 - 0.0001, 0.0).astype(np.float32)
    max_exit_after = _shift_left_hold(_future_max_1d(eff_buy_a, 900), 90)
    min_b_after = _shift_left_hold(_future_min_1d(b1, 900), 90)
    win = touch_90 & (max_exit_after >= px_in * 1.0055) & (min_b_after >= px_in * 0.988)
    return win.astype(np.float32)


O7_SPECS = [
    (0, "ret_180s", "quantile", [0.15, 0.50, 0.85], 180), (3, "dip_180s", "quantile", [0.50, 0.80], 180),
    (5, "rip_180s", "quantile", [0.50, 0.80], 180), (7, "ret_900s", "quantile", [0.15, 0.50, 0.85], 900),
    (10, "dip_900s", "quantile", [0.50, 0.80], 900), (12, "rip_900s", "quantile", [0.50, 0.80], 900),
    (14, "log_vsell_900s", "reg", None, 900), (15, "log_vbuy_900s", "reg", None, 900),
    (16, "ret_3600s", "quantile", [0.15, 0.50, 0.85], 3600), (19, "dip_3600s", "quantile", [0.50, 0.80], 3600),
    (21, "rip_3600s", "quantile", [0.50, 0.80], 3600), (23, "crash_900s", "logistic", None, 900),
    (24, "pump_900s", "logistic", None, 900), (25, "basis_rev", "logistic", None, 900),
    (26, "fill_b0", "logistic", None, 180), (27, "edge_pos", "logistic", None, 180),
    (28, "qsurv", "logistic", None, 180), (29, "p_knife_180s", "logistic", None, 180),
    (30, "p_adverse_fill_60s", "logistic", None, 300), (31, "p_carousel_win", "logistic", None, 1050),
    (32, "p_dip35_win", "logistic", None, 1200), (33, "p_dip80_win", "logistic", None, 1800),
]

TEACHER_SPECS = [
    (0, "ret_900s", "quantile", [0.15, 0.50, 0.85], 900),
    (3, "crash_900s", "logistic", None, 900),
    (4, "fill_b0", "logistic", None, 180),
    (5, "edge_pos", "logistic", None, 180),
    (6, "qsurv", "logistic", None, 180),
    (7, "p_knife_180s", "logistic", None, 180),
    (8, "p_adverse_fill_60s", "logistic", None, 300),
    (9, "p_carousel_win", "logistic", None, 1050),
    (10, "p_dip35_win", "logistic", None, 1200),
    (11, "p_dip80_win", "logistic", None, 1800),
]

BULL_SPECS = [
    (34, "p_bull_surge_900s", "logistic", None, 900),
    (35, "p_bull_pullback_win", "logistic", None, 1200),
    (36, "p_rally_cont_300s", "logistic", None, 300),
    (37, "p_blowoff_top_300s", "logistic", None, 300),
]
ALL_SPECS_38 = O7_SPECS + BULL_SPECS
TEACHER_SPECS_16 = TEACHER_SPECS + [
    (12, "p_bull_surge_900s", "logistic", None, 900),
    (13, "p_bull_pullback_win", "logistic", None, 1200),
    (14, "p_rally_cont_300s", "logistic", None, 300),
    (15, "p_blowoff_top_300s", "logistic", None, 300),
]


def build_order8_targets(b1, a1, bq1, sv, bv):
    tg = precompute_physical_targets(b1, a1, sv, bv)
    ym = _build_bold_micro_targets12(b1, a1, sv, bv)
    tg["basis_rev"] = (_future_min_1d(a1, 900) <= a1 * (1.0 - 0.0075)).astype(np.float32)
    tg["fill_b0"] = np.asarray(ym[:, 0], dtype=np.float32)
    tg["edge_pos"] = np.asarray(ym[:, 5], dtype=np.float32)
    tg["qsurv"] = (_future_sum_1d(sv, 180) >= np.maximum(10.0, bq1)).astype(np.float32)
    tg["p_knife_180s"] = (_future_min_1d(b1, 180) <= b1 * (1.0 - 0.0045)).astype(np.float32)
    tg["p_adverse_fill_60s"] = ((ym[:, 0] > 0.5) & (_future_min_1d(b1, 300) <= b1 * (1.0 - 0.0040))).astype(np.float32)
    tg["p_carousel_win"] = _build_carousel_target(b1, a1, sv, bv)
    tg["p_dip35_win"] = ((_future_min_1d(a1, 300) <= b1 * 0.9965) & (_future_max_1d(b1, 1200) >= b1 * 1.0010) & (_future_min_1d(b1, 1200) >= b1 * 0.985)).astype(np.float32)
    tg["p_dip80_win"] = ((_future_min_1d(a1, 600) <= b1 * 0.9920) & (_future_max_1d(b1, 1800) >= b1 * 0.9975) & (_future_min_1d(b1, 1800) >= b1 * 0.978)).astype(np.float32)
    b1_f300 = np.empty_like(b1)
    b1_f300[:-300] = b1[300:]
    b1_f300[-300:] = b1[-1]
    tg["p_bull_surge_900s"] = ((_future_max_1d(b1, 900) >= a1 * 1.0080) & (_future_min_1d(b1, 900) >= b1 * 0.9940)).astype(np.float32)
    tg["p_bull_pullback_win"] = ((_future_min_1d(a1, 240) <= b1 * 0.9975) & (_future_max_1d(b1, 1200) >= b1 * 1.0045) & (_future_min_1d(b1, 1200) >= b1 * 0.9900)).astype(np.float32)
    tg["p_rally_cont_300s"] = ((b1_f300 >= a1 * 1.0025) & (_future_min_1d(b1, 300) >= b1 * 0.9970)).astype(np.float32)
    tg["p_blowoff_top_300s"] = (_future_min_1d(b1, 300) <= b1 * 0.9925).astype(np.float32)
    return tg


def _load_world_data(world: str, n_days: int = 21):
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
    eval_start = n - n_days * DAY_SEC
    return X, tg, ts, n, eval_start


def _train_xgb_fold(X, tg, d_i, eval_start, specs, preds, stride=8, max_depth=5, eta=0.055, min_cw=32.0, n_round=180, early=22):
    oos_s = eval_start + d_i * DAY_SEC
    oos_e = oos_s + DAY_SEC
    tr_start = max(14400, oos_s - 10 * DAY_SEC)
    d_oos = xgb.DMatrix(X[oos_s:oos_e])
    for col_off, t_key, mode, alphas, h_purge in specs:
        tr_end = oos_s - h_purge - 60
        if tr_end - tr_start < 3600:
            tr_start_eff = max(3600, tr_end - 3600 * 4)
        else:
            tr_start_eff = tr_start
        tr_idx = np.arange(tr_start_eff, tr_end, stride, dtype=np.int64)
        sp = int(len(tr_idx) * 0.88)
        dm_tr = xgb.DMatrix(X[tr_idx[:sp]], label=tg[t_key][tr_idx[:sp]])
        dm_va = xgb.DMatrix(X[tr_idx[sp:]], label=tg[t_key][tr_idx[sp:]])
        prms = {"tree_method": "hist", "device": "cuda:0", "max_depth": max_depth, "eta": eta, "subsample": 0.80, "colsample_bytree": 0.70, "min_child_weight": min_cw, "verbosity": 0}
        if mode == "quantile":
            prms["objective"] = "reg:quantileerror"; prms["quantile_alpha"] = alphas
        elif mode == "logistic":
            prms["objective"] = "binary:logistic"; prms["eval_metric"] = "logloss"
        else:
            prms["objective"] = "reg:squarederror"
        bst = xgb.train(prms, dm_tr, num_boost_round=n_round, evals=[(dm_va, "va")], early_stopping_rounds=early, verbose_eval=False)
        pa = bst.predict(d_oos)
        rs, re = d_i * DAY_SEC, (d_i + 1) * DAY_SEC
        if pa.ndim == 1:
            preds[rs:re, col_off] = pa.astype(np.float32)
        else:
            preds[rs:re, col_off : col_off + pa.shape[1]] = pa.astype(np.float32)


def run_wf21(world: str, stride: int = 8):
    t0 = time.perf_counter()
    n_days = 21
    X, tg, ts, n, ev = _load_world_data(world, n_days)
    preds = np.zeros((n_days * DAY_SEC, 38), dtype=np.float32)
    o7_p = CACHE_DIR / f"order7_wf16d_{world}.npz"
    o7 = np.load(o7_p, mmap_mode="r")
    assert int(o7["eval_start_rel"]) == ev + 5 * DAY_SEC, "eval_start alignment mismatch"
    preds[5 * DAY_SEC :, :34] = np.asarray(o7["preds"], dtype=np.float32)
    print(f"[WF21 {world.upper()}] Reused Days 5..20 (34ch) from {o7_p.name}; building Days 0..4 (38ch) + Days 5..20 (4 bull ch)", flush=True)
    for d_i in range(n_days):
        td = time.perf_counter()
        specs_d = ALL_SPECS_38 if d_i < 5 else BULL_SPECS
        _train_xgb_fold(X, tg, d_i, ev, specs_d, preds, stride=stride)
        print(f"  [WF21 {world.upper()}] Fold {d_i+1}/{n_days} ({len(specs_d)} specs) DONE in {time.perf_counter()-td:.1f}s", flush=True)
    out_p = CACHE_DIR / f"order8_wf21d_{world}.npz"
    tmp_p = out_p.with_name(out_p.stem + "_tmp.npz")
    np.savez(tmp_p, preds=preds, eval_start_rel=np.int64(ev), ts=ts[ev:], n_subcent=np.int64(n))
    tmp_p.replace(out_p)
    print(f"[Order8 WF21D {world.upper()} DONE {(time.perf_counter()-t0)/60:.1f}m] shape={preds.shape} ev={ev}", flush=True)


def run_deepxgb16(stride: int = 8):
    t0 = time.perf_counter()
    n_days = 21
    X, tg, _, n, ev = _load_world_data("dec", n_days)
    preds = np.zeros((n_days * DAY_SEC, 16), dtype=np.float32)
    o7_dx = np.load(CACHE_DIR / "order7_deepxgb12_dec.npz", mmap_mode="r")["preds"]
    preds[5 * DAY_SEC :, :12] = np.asarray(o7_dx, dtype=np.float32)
    for d_i in range(n_days):
        td = time.perf_counter()
        specs_d = TEACHER_SPECS_16 if d_i < 5 else TEACHER_SPECS_16[10:]  # 10..13 are bull cols 12..15
        _train_xgb_fold(X, tg, d_i, ev, specs_d, preds, stride=stride, max_depth=7, eta=0.04, min_cw=64.0, n_round=260, early=25)
        print(f"  [DeepXGB16] Fold {d_i+1}/{n_days} ({len(specs_d)} specs) DONE in {time.perf_counter()-td:.1f}s", flush=True)
    out = CACHE_DIR / "order8_deepxgb16_21d_dec.npz"
    tmp = out.with_name(out.stem + "_tmp.npz")
    np.savez(tmp, preds=preds)
    tmp.replace(out)
    print(f"[Order8 DeepXGB16 DONE {(time.perf_counter()-t0)/60:.1f}m]", flush=True)


def run_neural16(stride: int = 8):
    t0 = time.perf_counter()
    n_days = 21
    X, tg, _, n, ev = _load_world_data("dec", n_days)
    preds = np.zeros((n_days * DAY_SEC, 16), dtype=np.float32)
    o7_nn = np.load(CACHE_DIR / "order7_neural12_dec.npz", mmap_mode="r")["preds"]
    preds[5 * DAY_SEC :, :12] = np.asarray(o7_nn, dtype=np.float32)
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
    for d_i in range(n_days):
        td = time.perf_counter()
        oos_s = ev + d_i * DAY_SEC
        tr_start = max(14400, oos_s - 10 * DAY_SEC)
        idx = np.arange(tr_start, oos_s - 1860, stride, dtype=np.int64)
        mu = X[idx].mean(0, keepdims=True)
        sd = np.maximum(1e-3, X[idx].std(0, keepdims=True))
        Xt = torch.from_numpy((X[idx] - mu) / sd)
        Yt = torch.from_numpy(Y[idx])
        Xo = torch.from_numpy((X[oos_s : oos_s + DAY_SEC] - mu) / sd).to(dev)
        acc = np.zeros((DAY_SEC, 16), np.float32)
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
                    opt.zero_grad(); loss.backward(); opt.step()
            m.eval()
            with torch.no_grad():
                p = m(Xo); p[:, :3] /= 100.0; p[:, 3:] = torch.sigmoid(p[:, 3:])
                acc += p.cpu().numpy() / 3.0
        if d_i < 5:
            preds[d_i * DAY_SEC : (d_i + 1) * DAY_SEC] = acc
        else:
            preds[d_i * DAY_SEC : (d_i + 1) * DAY_SEC, 12:16] = acc[:, 12:16]
        print(f"  [Neural16] Fold {d_i+1}/{n_days} DONE in {time.perf_counter()-td:.1f}s", flush=True)
    out = CACHE_DIR / "order8_neural16_21d_dec.npz"
    tmp = out.with_name(out.stem + "_tmp.npz")
    np.savez(tmp, preds=preds)
    tmp.replace(out)
    print(f"[Order8 Neural16 DONE {(time.perf_counter()-t0)/60:.1f}m]", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=("wf_dec", "wf_raw", "wf_both", "xgb16", "neural16", "teachers_both"), default="wf_both")
    ap.add_argument("--stride", type=int, default=8)
    args = ap.parse_args()
    py = sys.executable
    if args.task == "wf_both":
        p0 = subprocess.Popen([py, __file__, "--task", "wf_dec", "--stride", str(args.stride)], env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"})
        p1 = subprocess.Popen([py, __file__, "--task", "wf_raw", "--stride", str(args.stride)], env={**os.environ, "CUDA_VISIBLE_DEVICES": "1"})
        if p0.wait() != 0 or p1.wait() != 0: raise SystemExit(1)
    elif args.task == "teachers_both":
        p0 = subprocess.Popen([py, __file__, "--task", "xgb16", "--stride", str(args.stride)], env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"})
        p1 = subprocess.Popen([py, __file__, "--task", "neural16", "--stride", str(args.stride)], env={**os.environ, "CUDA_VISIBLE_DEVICES": "1"})
        if p0.wait() != 0 or p1.wait() != 0: raise SystemExit(1)
    elif args.task == "wf_dec": run_wf21("dec", args.stride)
    elif args.task == "wf_raw": run_wf21("raw", args.stride)
    elif args.task == "xgb16": run_deepxgb16(args.stride)
    elif args.task == "neural16": run_neural16(args.stride)
