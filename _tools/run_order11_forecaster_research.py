#!/usr/bin/env python3
"""
_tools/run_order11_forecaster_research.py
================================================================================
Этап 2 Order-11 Apex+: Исследование Forecaster Alpha на 2x RTX 5060 Ti + 18 CPU:
  - F1: Recency Sample Weighting (tau in {4d, 7d, 12d}) и длина окна (7d/10d/14d)
        для FastXGB и DeepXGB16 (Purged Walk-Forward).
  - F2: Разнообразные учителя:
        * RegXGB16 (max_depth=4, colsample=0.45, reg_lambda=10.0, min_cw=96)
        * CosineSWA-ResMLP16 (3-seed CosineAnnealingLR + Huber/BCE + Purged Platt Calib)
  - F3: Поканальный выпуклый OOS мета-блендер (Per-Channel Stacker) строго на Dev
        (Days 0..12) + 18-ядерная валидация в 1 Гц FIFO-симуляторе Order-10
        на Bull, Dev, Storm, Calm, TAPE_CLEAN, RAW и свежем слепом окне B3_FreshLive!
================================================================================
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
import torch
import torch.nn as nn
import xgboost as xgb

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from _tools.build_order8_wf21d_dual_gpu import TEACHER_SPECS_16, build_order8_targets
from _tools.order4_physical_forecaster import CACHE_DIR, DAY_SEC, SUBCENT_START, build_order4_causal_features
from _tools.sim_order9_sovereign import (
    BASE_O6_CFG,
    BULL_SEED,
    DR6,
    HB6,
    O4_PV,
    O7_CALM_CFG,
    SH6,
    T16_TO_38,
    TP6,
    VC6,
    _add_blend_macro,
    _causal_past_min_max,
    _cmean,
    _fmt,
)
from _tools.sim_order10_apex import DEFAULT_APEX_CFG17, sim_order10_apex

OUT_DIR = BASE_DIR / "logs" / "order11_apex"
OUT_JSON = OUT_DIR / "order11_forecaster_results.json"
PASSPORT_JSON = BASE_DIR / "models" / "prl" / "order4_forecaster" / "order4_champion_passport.json"


def load_rolling_world(world: str) -> dict:
    lob_n = "rl_guard_lob_cache_600h_raw_with_self.npz" if world == "raw" else "rl_guard_lob_cache_600h.npz"
    obs_n = "rl_hybrid_market_obs_128d_raw_with_self.npz" if world == "raw" else "rl_hybrid_market_obs_128d.npz"
    roll_p = CACHE_DIR / f"order11_wf_rolling_{world}.npz"
    wf_p = roll_p if roll_p.exists() else (CACHE_DIR / f"order8_wf21d_{world}.npz")
    wf = np.load(wf_p, mmap_mode="r")
    ev = int(wf["eval_start_rel"])
    pr = np.asarray(wf["preds"], np.float64)
    ne = len(pr)
    s0 = SUBCENT_START + ev
    lob = np.load(CACHE_DIR / lob_n, mmap_mode="r")
    obs = np.load(CACHE_DIR / obs_n, mmap_mode="r")["market_obs_128d"]
    l5 = np.load(CACHE_DIR / "rl_l500_safetrade_16d.npz", mmap_mode="r")["l500_ladder_16d"]
    b1 = np.asarray(lob["bid_p"][s0 : s0 + ne, 0], np.float64)
    a1 = np.asarray(lob["ask_p"][s0 : s0 + ne, 0], np.float64)
    mid = np.maximum(0.5 * (b1 + a1), 1e-4)
    mn1h, mx1h = _causal_past_min_max(mid.astype(np.float32), 3600)
    rng1h = ((mx1h - mn1h) / mid).astype(np.float64)
    mn6h, mx6h = _causal_past_min_max(mid.astype(np.float32), 21600)
    rng6h = ((mx6h - mn6h) / mid).astype(np.float64)
    ret2h = np.zeros(ne, np.float64)
    ret2h[7200:] = mid[7200:] / mid[:-7200] - 1.0
    return {
        "ev": ev,
        "ne": ne,
        "b1": b1,
        "a1": a1,
        "bq1": np.asarray(lob["bid_q"][s0 : s0 + ne, 0], np.float64),
        "aq1": np.asarray(lob["ask_q"][s0 : s0 + ne, 0], np.float64),
        "sv": np.asarray(lob["sell_vol"][s0 : s0 + ne], np.float64),
        "bv": np.asarray(lob["buy_vol"][s0 : s0 + ne], np.float64),
        "obs": np.asarray(obs[s0 : s0 + ne], np.float64),
        "l5": np.asarray(l5[ev : ev + ne], np.float64),
        "rng1h": rng1h,
        "rng6h": rng6h,
        "ret2h": ret2h,
        "pr": pr,
        "cr2h": _cmean(pr[:, 23], 7200),
        "cr6h": _cmean(pr[:, 23], 21600),
        "pmp30m": _cmean(pr[:, 24], 1800),
    }


def _load_feat_and_targets(world: str = "dec"):
    lob_n = "rl_guard_lob_cache_600h_raw_with_self.npz" if world == "raw" else "rl_guard_lob_cache_600h.npz"
    obs_n = "rl_hybrid_market_obs_128d_raw_with_self.npz" if world == "raw" else "rl_hybrid_market_obs_128d.npz"
    wf_p = CACHE_DIR / f"order11_wf_rolling_{world}.npz"
    if not wf_p.exists():
        wf_p = CACHE_DIR / f"order8_wf21d_{world}.npz"
    wf = np.load(wf_p, mmap_mode="r")
    ev = int(wf["eval_start_rel"])
    ne = len(wf["preds"])
    lob = np.load(CACHE_DIR / lob_n, mmap_mode="r")
    obs128 = np.load(CACHE_DIR / obs_n, mmap_mode="r")["market_obs_128d"][SUBCENT_START:]
    l500 = np.load(CACHE_DIR / "rl_l500_safetrade_16d.npz", mmap_mode="r")["l500_ladder_16d"]
    n = min(ev + ne, len(lob["bid_p"]) - SUBCENT_START, len(obs128), len(l500))
    b1 = np.asarray(lob["bid_p"][SUBCENT_START : SUBCENT_START + n, 0], dtype=np.float32)
    a1 = np.asarray(lob["ask_p"][SUBCENT_START : SUBCENT_START + n, 0], dtype=np.float32)
    bq1 = np.asarray(lob["bid_q"][SUBCENT_START : SUBCENT_START + n, 0], dtype=np.float32)
    sv = np.asarray(lob["sell_vol"][SUBCENT_START : SUBCENT_START + n], dtype=np.float32)
    bv = np.asarray(lob["buy_vol"][SUBCENT_START : SUBCENT_START + n], dtype=np.float32)
    X = build_order4_causal_features(obs128[:n], l500[:n], b1, a1, sv=sv, bv=bv)
    tg = build_order8_targets(b1, a1, bq1, sv, bv)
    return X, tg, ev, ne


def _xgb_recency_worker(tag: str, win_days: int, tau_days: float, depth: int, colsample: float, min_cw: float, reg_lam: float, reg_alp: float, eta: float, n_round: int, stride: int = 8):
    t0 = time.perf_counter()
    X, tg, ev, ne = _load_feat_and_targets("dec")
    preds = np.zeros((ne, 16), dtype=np.float32)
    cur = 0
    while cur < ne:
        nxt = min(ne, cur + DAY_SEC)
        oos_s = ev + cur
        oos_e = ev + nxt
        tr_start = max(14400, oos_s - win_days * DAY_SEC)
        d_oos = xgb.DMatrix(X[oos_s:oos_e])
        for col_off, t_key, mode, alphas, h_purge in TEACHER_SPECS_16:
            tr_end = oos_s - h_purge - 60
            tr_start_eff = max(3600, tr_end - 3600 * 4) if (tr_end - tr_start < 3600) else tr_start
            tr_idx = np.arange(tr_start_eff, tr_end, stride, dtype=np.int64)
            sp = int(len(tr_idx) * 0.88)
            if tau_days > 0.0:
                age_d = (tr_end - tr_idx[:sp]).astype(np.float32) / float(DAY_SEC)
                w_tr = np.exp(-age_d / float(tau_days)).astype(np.float32)
            else:
                w_tr = None
            dm_tr = xgb.DMatrix(X[tr_idx[:sp]], label=tg[t_key][tr_idx[:sp]], weight=w_tr)
            dm_va = xgb.DMatrix(X[tr_idx[sp:]], label=tg[t_key][tr_idx[sp:]])
            prms = {
                "tree_method": "hist",
                "device": "cuda:0",
                "max_depth": depth,
                "eta": eta,
                "subsample": 0.78,
                "colsample_bytree": colsample,
                "min_child_weight": min_cw,
                "reg_lambda": reg_lam,
                "reg_alpha": reg_alp,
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
            bst = xgb.train(prms, dm_tr, num_boost_round=n_round, evals=[(dm_va, "va")], early_stopping_rounds=24, verbose_eval=False)
            pa = bst.predict(d_oos)
            if pa.ndim == 1:
                preds[cur:nxt, col_off] = pa.astype(np.float32)
            else:
                preds[cur:nxt, col_off : col_off + pa.shape[1]] = pa.astype(np.float32)
        cur = nxt
        print(f"  [{tag}] Slice {nxt:,}/{ne:,} ({time.perf_counter()-t0:.1f}s)", flush=True)
    out_p = CACHE_DIR / f"order11_{tag}_dec.npz"
    tmp_p = out_p.with_name(out_p.stem + "_tmp.npz")
    np.savez(tmp_p, preds=preds)
    tmp_p.replace(out_p)
    print(f"[{tag} DONE {(time.perf_counter()-t0)/60:.2f}m] -> {out_p.name}", flush=True)


class ResMLP16(nn.Module):
    def __init__(self, d_in: int = 160, h: int = 256, d_out: int = 16):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(d_in, h), nn.LayerNorm(h), nn.SiLU())
        self.fc1a = nn.Linear(h, h); self.fc1b = nn.Linear(h, h); self.ln1 = nn.LayerNorm(h)
        self.fc2a = nn.Linear(h, h); self.fc2b = nn.Linear(h, h); self.ln2 = nn.LayerNorm(h)
        self.drop = nn.Dropout(0.18)
        self.head = nn.Linear(h, d_out)

    def forward(self, x):
        h = self.in_proj(x)
        h = self.ln1(h + self.drop(torch.nn.functional.silu(self.fc1a(h)) * self.fc1b(h)))
        h = self.ln2(h + self.drop(torch.nn.functional.silu(self.fc2a(h)) * self.fc2b(h)))
        return self.head(h)


def _resmlp_worker(stride: int = 8):
    t0 = time.perf_counter()
    X, tg, ev, ne = _load_feat_and_targets("dec")
    Y = np.stack([
        tg["ret_900s"] * 100, tg["ret_900s"] * 100, tg["ret_900s"] * 100,
        tg["crash_900s"], tg["fill_b0"], tg["edge_pos"], tg["qsurv"],
        tg["p_knife_180s"], tg["p_adverse_fill_60s"], tg["p_carousel_win"],
        tg["p_dip35_win"], tg["p_dip80_win"],
        tg["p_bull_surge_900s"], tg["p_bull_pullback_win"], tg["p_rally_cont_300s"], tg["p_blowoff_top_300s"],
    ], axis=1).astype(np.float32)

    preds = np.zeros((ne, 16), dtype=np.float32)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    bce = nn.BCEWithLogitsLoss()
    qs = torch.tensor([0.15, 0.50, 0.85], device=dev)

    cur = 0
    while cur < ne:
        nxt = min(ne, cur + DAY_SEC)
        oos_s = ev + cur
        oos_e = ev + nxt
        tr_start = max(14400, oos_s - 10 * DAY_SEC)
        idx = np.arange(tr_start, oos_s - 1860, stride, dtype=np.int64)
        sp = int(len(idx) * 0.88)
        idx_tr, idx_va = idx[:sp], idx[sp:]
        mu = X[idx_tr].mean(0, keepdims=True)
        sd = np.maximum(1e-3, X[idx_tr].std(0, keepdims=True))
        Xt = torch.from_numpy((X[idx_tr] - mu) / sd)
        Yt = torch.from_numpy(Y[idx_tr])
        Xv = torch.from_numpy((X[idx_va] - mu) / sd).to(dev)
        Yv = Y[idx_va]
        Xo = torch.from_numpy((X[oos_s:oos_e] - mu) / sd).to(dev)

        raw_va = np.zeros((len(idx_va), 16), dtype=np.float64)
        raw_oos = np.zeros((nxt - cur, 16), dtype=np.float64)
        for seed in (17, 43, 89):
            torch.manual_seed(seed)
            m = ResMLP16(X.shape[1], h=256, d_out=16).to(dev)
            opt = torch.optim.AdamW(m.parameters(), lr=1.4e-3, weight_decay=5e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=12, eta_min=1e-4)
            dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xt, Yt), batch_size=2048, shuffle=True)
            for _ in range(12):
                m.train()
                for xb, yb in dl:
                    xb, yb = xb.to(dev), yb.to(dev)
                    out = m(xb)
                    err = yb[:, :3] - out[:, :3]
                    loss = torch.maximum(qs * err, (qs - 1.0) * err).mean() + bce(out[:, 3:], yb[:, 3:])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                sched.step()
            m.eval()
            with torch.no_grad():
                raw_va += m(Xv).cpu().numpy() / 3.0
                raw_oos += m(Xo).cpu().numpy() / 3.0

        # Purged Platt calibration on idx_va
        slice_p = np.zeros((nxt - cur, 16), dtype=np.float32)
        for k in range(3):
            bias_q = float(np.quantile(Yv[:, k] - raw_va[:, k], [0.15, 0.50, 0.85][k]))
            slice_p[:, k] = ((raw_oos[:, k] + bias_q) / 100.0).astype(np.float32)
        for k in range(3, 16):
            yv_k = Yv[:, k].astype(np.float64)
            rv_k = np.clip(raw_va[:, k], -20.0, 20.0)
            pos_r = float(yv_k.mean())
            if pos_r < 0.002 or pos_r > 0.998:
                a_k, b_k = 1.0, 0.0
            else:
                def _nll(ab):
                    z = np.clip(ab[0] * rv_k + ab[1], -30.0, 30.0)
                    pr_k = 1.0 / (1.0 + np.exp(-z))
                    pr_k = np.clip(pr_k, 1e-6, 1.0 - 1e-6)
                    return -np.mean(yv_k * np.log(pr_k) + (1.0 - yv_k) * np.log(1.0 - pr_k)) + 1e-3 * ((ab[0] - 1.0) ** 2 + ab[1] ** 2)
                r_opt = minimize(_nll, np.array([1.0, 0.0]), bounds=[(0.25, 2.5), (-2.0, 2.0)], method="L-BFGS-B")
                a_k, b_k = float(r_opt.x[0]), float(r_opt.x[1])
            z_oos = np.clip(a_k * raw_oos[:, k] + b_k, -35.0, 35.0)
            slice_p[:, k] = (1.0 / (1.0 + np.exp(-z_oos))).astype(np.float32)

        preds[cur:nxt] = slice_p
        cur = nxt
        print(f"  [ResMLP16_Cal] Slice {nxt:,}/{ne:,} ({time.perf_counter()-t0:.1f}s)", flush=True)

    out_p = CACHE_DIR / "order11_resmlp16_dec.npz"
    tmp_p = out_p.with_name(out_p.stem + "_tmp.npz")
    np.savez(tmp_p, preds=preds)
    tmp_p.replace(out_p)
    print(f"[ResMLP16_Cal DONE {(time.perf_counter()-t0)/60:.2f}m] -> {out_p.name}", flush=True)


def _eval_sim_suite(dec_w: dict, raw_w: dict, tc_w: dict, o7c: np.ndarray, bc: np.ndarray, cfg17: np.ndarray, name: str) -> dict:
    ne = dec_w["ne"]
    wins = [
        ("bull_pure_72h_dec", dec_w, 0, 3 * DAY_SEC, 962.80),
        ("bull_pure_3k_dec", dec_w, 0, 3 * DAY_SEC, 3000.0),
        ("dev_7d_dec", dec_w, 5 * DAY_SEC, 12 * DAY_SEC, 962.80),
        ("dev_7d_3k_dec", dec_w, 5 * DAY_SEC, 12 * DAY_SEC, 3000.0),
        ("b1_storm_7d_dec", dec_w, 12 * DAY_SEC, 19 * DAY_SEC, 962.80),
        ("b2_calm_48h_dec", dec_w, 19 * DAY_SEC, 21 * DAY_SEC, 962.80),
        ("b1_storm_7d_tclean", tc_w, 12 * DAY_SEC, 19 * DAY_SEC, 962.80),
        ("b1_storm_7d_raw", raw_w, 12 * DAY_SEC, 19 * DAY_SEC, 962.80),
    ]
    if ne > 21 * DAY_SEC + 3600:
        wins.extend([
            ("b3_fresh_dec", dec_w, 21 * DAY_SEC, ne, 962.80),
            ("b3_fresh_3k_dec", dec_w, 21 * DAY_SEC, ne, 3000.0),
            ("b3_fresh_tclean", tc_w, 21 * DAY_SEC, ne, 962.80),
            ("b3_fresh_raw", raw_w, 21 * DAY_SEC, ne, 962.80),
        ])

    def _run1(src, a, b, bd):
        return sim_order10_apex(
            src["b1"][a:b], src["a1"][a:b], src["bq1"][a:b], src["aq1"][a:b], src["sv"][a:b], src["bv"][a:b],
            src["obs"][a:b], src["l5"][a:b], src["rng1h"][a:b], src["rng6h"][a:b], src["cr2h"][a:b], src["cr6h"][a:b],
            src["ret2h"][a:b], src["pmp30m"][a:b], src["pr"][a:b], bd,
            SH6, DR6, TP6, VC6, HB6, O4_PV, BASE_O6_CFG, o7c, bc,
            1, 0, 0, 1, cfg17,
        )

    out = {}
    with ThreadPoolExecutor(max_workers=min(18, len(wins))) as ex:
        futs = {k: ex.submit(_run1, src, a, b, bd) for k, src, a, b, bd in wins}
        for k, f in futs.items():
            out[k] = _fmt(f.result())

    b3_s = f" | Fresh={out['b3_fresh_dec']['ret']:+.2f}%(TC={out['b3_fresh_tclean']['ret']:+.2f}%)" if "b3_fresh_dec" in out else ""
    print(
        f"  [{name:22s}] Dev={out['dev_7d_dec']['ret']:+.2f}%(3k={out['dev_7d_3k_dec']['ret']:+.2f}%) | "
        f"Bull={out['bull_pure_72h_dec']['ret']:+.2f}% | Storm={out['b1_storm_7d_dec']['ret']:+.2f}% | "
        f"Calm={out['b2_calm_48h_dec']['ret']:+.2f}% | TC={out['b1_storm_7d_tclean']['ret']:+.2f}%{b3_s}",
        flush=True,
    )
    return out


def run_eval_and_stack():
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p_cfg = json.loads(PASSPORT_JSON.read_text()).get("config", {})
    o7c = np.array(p_cfg.get("o7_cfg26", O7_CALM_CFG), np.float64)
    bc = np.array(p_cfg.get("bull_cfg10", BULL_SEED), np.float64)
    cfg17 = np.array(p_cfg.get("apex_cfg17", DEFAULT_APEX_CFG17), np.float64)

    dec = load_rolling_world("dec")
    raw = load_rolling_world("raw")
    ne = dec["ne"]
    ev = dec["ev"]

    dx_roll = np.asarray(np.load(CACHE_DIR / "order11_deepxgb16_rolling_dec.npz", mmap_mode="r")["preds"][:ne], np.float64)
    nn_roll = np.asarray(np.load(CACHE_DIR / "order11_neural16_rolling_dec.npz", mmap_mode="r")["preds"][:ne], np.float64)
    f1_tau7 = np.asarray(np.load(CACHE_DIR / "order11_f1_tau7_d10_dec.npz", mmap_mode="r")["preds"][:ne], np.float64)
    f1_tau4 = np.asarray(np.load(CACHE_DIR / "order11_f1_tau4_d14_dec.npz", mmap_mode="r")["preds"][:ne], np.float64)
    f2_reg = np.asarray(np.load(CACHE_DIR / "order11_f2_regxgb16_dec.npz", mmap_mode="r")["preds"][:ne], np.float64)
    f2_mlp = np.asarray(np.load(CACHE_DIR / "order11_resmlp16_dec.npz", mmap_mode="r")["preds"][:ne], np.float64)

    ct_npz = np.load(CACHE_DIR / "order9_clean_tape_subcent.npz", mmap_mode="r")
    sv_tc = np.asarray(ct_npz["sv_clean"][ev : ev + ne], np.float64)
    bv_tc = np.asarray(ct_npz["bv_clean"][ev : ev + ne], np.float64)

    # Targets on Dev [0..12d] for OOS loss & per-channel convex stacking
    _, tg, _, _ = _load_feat_and_targets("dec")
    tkeys = (
        "ret_900s_q15", "ret_900s_q50", "ret_900s_q85",
        "crash_900s", "fill_b0", "edge_pos", "qsurv",
        "p_knife_180s", "p_adverse_fill_60s", "p_carousel_win",
        "p_dip35_win", "p_dip80_win",
        "p_bull_surge_900s", "p_bull_pullback_win", "p_rally_cont_300s", "p_blowoff_top_300s",
    )
    # Flatten to 16 target arrays aligned with [ev : ev + ne]
    Y16 = np.column_stack([
        tg["ret_900s"][ev : ev + ne], tg["ret_900s"][ev : ev + ne], tg["ret_900s"][ev : ev + ne],
        tg["crash_900s"][ev : ev + ne], tg["fill_b0"][ev : ev + ne], tg["edge_pos"][ev : ev + ne], tg["qsurv"][ev : ev + ne],
        tg["p_knife_180s"][ev : ev + ne], tg["p_adverse_fill_60s"][ev : ev + ne], tg["p_carousel_win"][ev : ev + ne],
        tg["p_dip35_win"][ev : ev + ne], tg["p_dip80_win"][ev : ev + ne],
        tg["p_bull_surge_900s"][ev : ev + ne], tg["p_bull_pullback_win"][ev : ev + ne], tg["p_rally_cont_300s"][ev : ev + ne], tg["p_blowoff_top_300s"][ev : ev + ne],
    ]).astype(np.float64)

    fast16 = dec["pr"][:, list(T16_TO_38)]
    dev_sl = slice(0, 12 * DAY_SEC)
    blind_sl = slice(12 * DAY_SEC, ne)

    def _chan_loss(k: int, p_arr: np.ndarray, sl: slice) -> float:
        yk = Y16[sl, k]
        pk = p_arr[sl]
        if k < 3:
            q = (0.15, 0.50, 0.85)[k]
            e = yk - pk
            return float(np.mean(np.maximum(q * e, (q - 1.0) * e)))
        pkc = np.clip(pk, 1e-6, 1.0 - 1e-6)
        return float(-np.mean(yk * np.log(pkc) + (1.0 - yk) * np.log(1.0 - pkc)))

    # Fit per-channel convex blend weights strictly on Dev [0..12d] (stride 4 for speed)
    dev_idx = np.arange(0, 12 * DAY_SEC, 4, dtype=np.int64)
    M_list = [fast16, dx_roll, nn_roll, f1_tau7, f2_reg, f2_mlp]
    names_m = ["fast_xgb", "deep_xgb", "swiglu16", "recency_tau7", "reg_xgb16", "resmlp16"]
    W_opt = np.zeros((16, len(M_list)), dtype=np.float64)
    oos_metrics = {}

    for k in range(16):
        P_tr = np.column_stack([m[dev_idx, k] for m in M_list])
        yk_tr = Y16[dev_idx, k]

        def _obj(w):
            p = P_tr @ w
            if k < 3:
                q = (0.15, 0.50, 0.85)[k]
                e = yk_tr - p
                return float(np.mean(np.maximum(q * e, (q - 1.0) * e))) + 5e-5 * float(np.sum((w - np.array([0.55, 0.25, 0.20, 0, 0, 0])) ** 2))
            pc = np.clip(p, 1e-6, 1.0 - 1e-6)
            return float(-np.mean(yk_tr * np.log(pc) + (1.0 - yk_tr) * np.log(1.0 - pc))) + 5e-4 * float(np.sum((w - np.array([0.55, 0.25, 0.20, 0, 0, 0])) ** 2))

        w0 = np.array([0.55, 0.25, 0.20, 0.0, 0.0, 0.0], dtype=np.float64)
        res_w = minimize(_obj, w0, bounds=[(0.0, 1.0)] * len(M_list), constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0}, method="SLSQP")
        W_opt[k] = res_w.x if res_w.success else w0

        p_b0 = 0.55 * fast16[:, k] + 0.25 * dx_roll[:, k] + 0.20 * nn_roll[:, k]
        p_st = np.zeros(ne, dtype=np.float64)
        for j, mj in enumerate(M_list):
            p_st += W_opt[k, j] * mj[:, k]
        l_b0_bl = _chan_loss(k, p_b0, blind_sl)
        l_st_bl = _chan_loss(k, p_st, blind_sl)
        oos_metrics[f"ch{k:02d}_{tkeys[k]}"] = {
            "b0_blind_loss": round(l_b0_bl, 6),
            "stack_blind_loss": round(l_st_bl, 6),
            "delta_pct": round((l_b0_bl - l_st_bl) / max(abs(l_b0_bl), 1e-9) * 100.0, 3),
            "weights": {nm: round(float(W_opt[k, j]), 4) for j, nm in enumerate(names_m)},
        }

    def _build_dec_from_16(m16: np.ndarray) -> dict:
        pr_b = dec["pr"].copy()
        for k, ci in enumerate(T16_TO_38):
            pr_b[:, ci] = m16[:, k]
        return _add_blend_macro(dec, pr_b)

    raw_b0 = _add_blend_macro(raw, raw["pr"].copy())
    m16_b0 = 0.55 * fast16 + 0.25 * dx_roll + 0.20 * nn_roll
    m16_f1_t7 = 0.45 * fast16 + 0.30 * f1_tau7 + 0.25 * nn_roll
    m16_f1_t4 = 0.45 * fast16 + 0.30 * f1_tau4 + 0.25 * nn_roll
    m16_f2_reg = 0.45 * fast16 + 0.20 * dx_roll + 0.20 * f2_reg + 0.15 * nn_roll
    m16_f2_mlp = 0.55 * fast16 + 0.25 * dx_roll + 0.10 * nn_roll + 0.10 * f2_mlp
    m16_f3_stack = np.column_stack([
        sum(W_opt[k, j] * M_list[j][:, k] for j in range(len(M_list))) for k in range(16)
    ])

    sim_results = {}
    for nm, m16 in (
        ("B0_Order10_Base", m16_b0),
        ("F1_Recency_Tau7", m16_f1_t7),
        ("F1_Recency_Tau4", m16_f1_t4),
        ("F2_RegXGB16", m16_f2_reg),
        ("F2_ResMLP16_Cal", m16_f2_mlp),
        ("F3_PerChan_Stack", m16_f3_stack),
    ):
        d_cur = _build_dec_from_16(m16)
        tc_cur = {**d_cur, "sv": sv_tc, "bv": bv_tc}
        sim_results[nm] = _eval_sim_suite(d_cur, raw_b0, tc_cur, o7c, bc, cfg17, nm)

    out_payload = {
        "n_oos_sec": int(ne),
        "oos_channel_losses": oos_metrics,
        "sim_ablation": sim_results,
    }
    OUT_JSON.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"[Order-11 Forecaster Research DONE {(time.perf_counter()-t0)/60:.2f}m] -> {OUT_JSON}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=("train_pair1", "train_pair2", "f1_tau7", "f1_tau4", "f2_reg", "f2_mlp", "eval", "all"), default="all")
    ap.add_argument("--stride", type=int, default=8)
    args = ap.parse_args()
    py = sys.executable

    if args.task in ("train_pair1", "all"):
        p0 = subprocess.Popen([py, __file__, "--task", "f1_tau7", "--stride", str(args.stride)], env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"})
        p1 = subprocess.Popen([py, __file__, "--task", "f2_reg", "--stride", str(args.stride)], env={**os.environ, "CUDA_VISIBLE_DEVICES": "1"})
        if p0.wait() != 0 or p1.wait() != 0:
            raise SystemExit(1)
    if args.task in ("train_pair2", "all"):
        p0 = subprocess.Popen([py, __file__, "--task", "f1_tau4", "--stride", str(args.stride)], env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"})
        p1 = subprocess.Popen([py, __file__, "--task", "f2_mlp", "--stride", str(args.stride)], env={**os.environ, "CUDA_VISIBLE_DEVICES": "1"})
        if p0.wait() != 0 or p1.wait() != 0:
            raise SystemExit(1)
    if args.task in ("eval", "all"):
        run_eval_and_stack()
    elif args.task == "f1_tau7":
        _xgb_recency_worker("f1_tau7_d10", win_days=10, tau_days=7.0, depth=6, colsample=0.65, min_cw=48.0, reg_lam=2.0, reg_alp=0.5, eta=0.045, n_round=240, stride=args.stride)
    elif args.task == "f1_tau4":
        _xgb_recency_worker("f1_tau4_d14", win_days=14, tau_days=4.0, depth=6, colsample=0.65, min_cw=48.0, reg_lam=2.0, reg_alp=0.5, eta=0.045, n_round=240, stride=args.stride)
    elif args.task == "f2_reg":
        _xgb_recency_worker("f2_regxgb16", win_days=10, tau_days=0.0, depth=4, colsample=0.45, min_cw=96.0, reg_lam=10.0, reg_alp=2.0, eta=0.045, n_round=240, stride=args.stride)
    elif args.task == "f2_mlp":
        _resmlp_worker(stride=args.stride)


if __name__ == "__main__":
    main()
