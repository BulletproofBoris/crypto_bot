#!/usr/bin/env python3
"""
_tools/train_order8_live_heads.py
================================================================================
Обучение полного боевого 38D TeacherBlend ансамбля Order-8 Trinity для CPU на VPS:
  1. 26 быстрых XGBoost-бустеров (o4_{col_off:02d}_{t_key}.ubj) по ALL_SPECS_38.
  2. 14 глубоких XGBoost-учителей (dx_{coff:02d}_{t_key}.ubj) по TEACHER_SPECS_16.
  3. 3-сидовая нейросеть SwiGLUNet(160->256->16) в чистом NumPy-пакете
     (o8_neural16_3seed.npz) без зависимости инференса от PyTorch на VPS.
  4. Автоматическая проверка совпадения PyTorch eval() == NumPy (< 1e-5).
================================================================================
"""
import os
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

from _tools.build_order8_wf21d_dual_gpu import ALL_SPECS_38, SwiGLUNet, TEACHER_SPECS_16, build_order8_targets
from _tools.order4_physical_forecaster import CACHE_DIR, DAY_SEC, SUBCENT_START, build_order4_causal_features

LIVE_HEAD_DIR = BASE_DIR / "models" / "prl" / "order4_forecaster" / "live_head"


def predict_swiglu16_numpy(X_160: np.ndarray, npz_data: dict) -> np.ndarray:
    """Чистый NumPy-инференс 3-сидового SwiGLUNet(160, 256, 16) на CPU без PyTorch."""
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


def main() -> None:
    t0 = time.perf_counter()
    LIVE_HEAD_DIR.mkdir(parents=True, exist_ok=True)
    for old_f in list(LIVE_HEAD_DIR.glob("o4_*.ubj")) + list(LIVE_HEAD_DIR.glob("dx_*.ubj")) + list(LIVE_HEAD_DIR.glob("*.npz")):
        old_f.unlink()

    lob = np.load(CACHE_DIR / "rl_guard_lob_cache_600h.npz", mmap_mode="r")
    obs128 = np.load(CACHE_DIR / "rl_hybrid_market_obs_128d.npz", mmap_mode="r")["market_obs_128d"][SUBCENT_START:]
    l500 = np.load(CACHE_DIR / "rl_l500_safetrade_16d.npz", mmap_mode="r")["l500_ladder_16d"]
    n = min(len(lob["bid_p"]) - SUBCENT_START, len(obs128), len(l500))
    b1 = np.asarray(lob["bid_p"][SUBCENT_START : SUBCENT_START + n, 0], dtype=np.float32)
    a1 = np.asarray(lob["ask_p"][SUBCENT_START : SUBCENT_START + n, 0], dtype=np.float32)
    bq1 = np.asarray(lob["bid_q"][SUBCENT_START : SUBCENT_START + n, 0], dtype=np.float32)
    sv = np.asarray(lob["sell_vol"][SUBCENT_START : SUBCENT_START + n], dtype=np.float32)
    bv = np.asarray(lob["buy_vol"][SUBCENT_START : SUBCENT_START + n], dtype=np.float32)
    X = build_order4_causal_features(obs128[:n], l500[:n], b1, a1, sv=sv, bv=bv)
    tg = build_order8_targets(b1, a1, bq1, sv, bv)
    tr_start = max(14400, n - 10 * DAY_SEC)

    dev_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    for col_off, t_key, mode, alphas, h_purge in ALL_SPECS_38:
        idx = np.arange(tr_start, n - h_purge - 60, 8, dtype=np.int64)
        sp = int(len(idx) * 0.88)
        prms = {"tree_method": "hist", "device": dev_str, "max_depth": 5, "eta": 0.055, "subsample": 0.80, "colsample_bytree": 0.70, "min_child_weight": 32.0, "verbosity": 0}
        if mode == "quantile":
            prms["objective"] = "reg:quantileerror"; prms["quantile_alpha"] = alphas
        elif mode == "logistic":
            prms["objective"] = "binary:logistic"; prms["eval_metric"] = "logloss"
        else:
            prms["objective"] = "reg:squarederror"
        bst = xgb.train(prms, xgb.DMatrix(X[idx[:sp]], label=tg[t_key][idx[:sp]]), num_boost_round=180, evals=[(xgb.DMatrix(X[idx[sp:]], label=tg[t_key][idx[sp:]]), "va")], early_stopping_rounds=22, verbose_eval=False)
        bst.save_model(str(LIVE_HEAD_DIR / f"o4_{col_off:02d}_{t_key}.ubj"))

    for coff, t_key, mode, alphas, h_purge in TEACHER_SPECS_16:
        idx = np.arange(tr_start, n - h_purge - 60, 8, dtype=np.int64)
        sp = int(len(idx) * 0.88)
        prms = {"tree_method": "hist", "device": dev_str, "max_depth": 7, "eta": 0.04, "subsample": 0.78, "colsample_bytree": 0.65, "min_child_weight": 64.0, "verbosity": 0}
        if mode == "quantile":
            prms["objective"] = "reg:quantileerror"; prms["quantile_alpha"] = alphas
        else:
            prms["objective"] = "binary:logistic"; prms["eval_metric"] = "logloss"
        bst = xgb.train(prms, xgb.DMatrix(X[idx[:sp]], label=tg[t_key][idx[:sp]]), num_boost_round=260, evals=[(xgb.DMatrix(X[idx[sp:]], label=tg[t_key][idx[sp:]]), "va")], early_stopping_rounds=25, verbose_eval=False)
        bst.save_model(str(LIVE_HEAD_DIR / f"dx_{coff:02d}_{t_key}.ubj"))

    Y = np.stack([
        tg["ret_900s"] * 100, tg["ret_900s"] * 100, tg["ret_900s"] * 100,
        tg["crash_900s"], tg["fill_b0"], tg["edge_pos"], tg["qsurv"],
        tg["p_knife_180s"], tg["p_adverse_fill_60s"], tg["p_carousel_win"],
        tg["p_dip35_win"], tg["p_dip80_win"],
        tg["p_bull_surge_900s"], tg["p_bull_pullback_win"], tg["p_rally_cont_300s"], tg["p_blowoff_top_300s"],
    ], axis=1).astype(np.float32)
    idx_n = np.arange(tr_start, n - 1860, 8, dtype=np.int64)
    mu = X[idx_n].mean(0, keepdims=True).astype(np.float32)
    sd = np.maximum(1e-3, X[idx_n].std(0, keepdims=True)).astype(np.float32)
    Xt = torch.from_numpy((X[idx_n] - mu) / sd)
    Yt = torch.from_numpy(Y[idx_n])
    dev = torch.device(dev_str)
    bce = nn.BCEWithLogitsLoss()
    qs = torch.tensor([0.15, 0.50, 0.85], device=dev)

    weights = {"mu": mu, "sd": sd}
    X_chk = X[n - 200 : n]
    Xo_t = torch.from_numpy((X_chk - mu) / sd).to(dev)
    pt_acc = np.zeros((200, 16), dtype=np.float32)

    for si, seed in enumerate((11, 29, 47)):
        torch.manual_seed(seed)
        m = SwiGLUNet(X.shape[1], h=256, d_out=16).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=1.2e-3, weight_decay=2e-4)
        dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xt, Yt), batch_size=2048, shuffle=True)
        for _ in range(10):
            m.train()
            for xb, yb in dl:
                xb, yb = xb.to(dev), yb.to(dev)
                out = m(xb); err = yb[:, :3] - out[:, :3]
                loss = torch.maximum(qs * err, (qs - 1.0) * err).mean() + bce(out[:, 3:], yb[:, 3:])
                opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            p = m(Xo_t); p[:, :3] /= 100.0; p[:, 3:] = torch.sigmoid(p[:, 3:])
            pt_acc += p.cpu().numpy() / 3.0
        sd_m = m.state_dict()
        pfx = f"s{si}_"
        weights[pfx + "in_w"] = sd_m["in_p.0.weight"].cpu().numpy().astype(np.float32)
        weights[pfx + "in_b"] = sd_m["in_p.0.bias"].cpu().numpy().astype(np.float32)
        weights[pfx + "in_ln_w"] = sd_m["in_p.1.weight"].cpu().numpy().astype(np.float32)
        weights[pfx + "in_ln_b"] = sd_m["in_p.1.bias"].cpu().numpy().astype(np.float32)
        for k in ("g1", "v1", "n1", "g2", "v2", "n2", "head"):
            weights[pfx + f"{k}_w"] = sd_m[f"{k}.weight"].cpu().numpy().astype(np.float32)
            weights[pfx + f"{k}_b"] = sd_m[f"{k}.bias"].cpu().numpy().astype(np.float32)

    npz_p = LIVE_HEAD_DIR / "o8_neural16_3seed.npz"
    np.savez(npz_p, **weights)
    np_loaded = {k: np.asarray(v) for k, v in np.load(npz_p).items()}
    np_acc = predict_swiglu16_numpy(X_chk, np_loaded)
    max_diff = float(np.max(np.abs(pt_acc - np_acc)))
    print(f"[Order-8 Live Heads DONE in {time.perf_counter()-t0:.1f}s] o4={len(list(LIVE_HEAD_DIR.glob('o4_*.ubj')))} dx={len(list(LIVE_HEAD_DIR.glob('dx_*.ubj')))} | PyTorch vs NumPy max_diff={max_diff:.2e}", flush=True)
    assert max_diff < 1e-5, f"PyTorch vs NumPy mismatch: {max_diff}"


if __name__ == "__main__":
    main()
