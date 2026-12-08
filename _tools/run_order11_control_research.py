#!/usr/bin/env python3
"""
_tools/run_order11_control_research.py
================================================================================
Этап 3 Order-11 Apex+: 18-ядерная CEM-оптимизация и двухволновая абляция
  • B0 : Order-10 Apex (эталон: en_queue_ev=1, qev_alpha=0.91835, qev_escape_mult=8.30679)
  • C1 : Regime-Conditioned Bid Queue-EV + Ask-Side Queue-EV & Dynamic Ask Undercut
  • C2 : Liquidity-Aware Dynamic Lot Sizing (L1/L5 Queue-Cap для $963..$5000)
  • C1+C2 : Совместная проверка + Joint Multi-Regime Polish (C3)
  • Полный 4-бюджетный ($963, $1159, $3000, $5000) x 3-мирный (DEC, RAW, TAPE_CLEAN)
    слепой кросс-экзамен, включая новое живое окно B3_FreshLive!
================================================================================
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from _tools.order4_physical_forecaster import CACHE_DIR, DAY_SEC
from _tools.run_order11_forecaster_research import load_rolling_world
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
    _fmt,
)
from _tools.sim_order10_apex import DEFAULT_APEX_CFG17
from _tools.sim_order11_apex import DEFAULT_O11_CFG12, sim_order11_apex

OUT_JSON = BASE_DIR / "logs" / "order11_apex" / "order11_control_results.json"
PASSPORT_JSON = BASE_DIR / "models" / "prl" / "order4_forecaster" / "order4_champion_passport.json"
N_WORKERS = 18

# CEM границы для непрерывных параметров o11_cfg12 (индексы 1,2,3,4, 6,7,8, 10,11; флаги 0,5,9 маскируются)
O11_LO = np.array([0.0, 0.45, 0.35, 0.45, 5.0, 0.0, 0.10, 0.05, 0.05, 0.0, 0.45, 0.00], np.float64)
O11_HI = np.array([1.0, 2.20, 2.20, 2.40, 12.0, 1.0, 2.60, 0.90, 0.90, 1.0, 1.80, 0.60], np.float64)


def _eval11(src: dict, a: int, b: int, bud: float, o7c: np.ndarray, bc: np.ndarray, cfg17: np.ndarray, o11c: np.ndarray):
    return sim_order11_apex(
        src["b1"][a:b], src["a1"][a:b], src["bq1"][a:b], src["aq1"][a:b], src["sv"][a:b], src["bv"][a:b],
        src["obs"][a:b], src["l5"][a:b], src["rng1h"][a:b], src["rng6h"][a:b], src["cr2h"][a:b], src["cr6h"][a:b],
        src["ret2h"][a:b], src["pmp30m"][a:b], src["pr"][a:b], bud,
        SH6, DR6, TP6, VC6, HB6, O4_PV, BASE_O6_CFG, o7c, bc,
        1, 0, 0, 1, cfg17, o11c,
    )


def _dev_score11(d_dec: dict, o7c: np.ndarray, bc: np.ndarray, cfg17: np.ndarray, o11c: np.ndarray, b0_dev_963: dict, b0_dev_3k: dict) -> float:
    # Строго Dev + старый Bull (Days 0..12, не касаясь слепых Days 12..end!)
    s0, s1 = 5 * DAY_SEC, 12 * DAY_SEC
    sb0, sb1 = 8 * DAY_SEC + 3600, 12 * DAY_SEC
    r_1k = _eval11(d_dec, s0, s1, 962.80, o7c, bc, cfg17, o11c)
    r_3k = _eval11(d_dec, s0, s1, 3000.0, o7c, bc, cfg17, o11c)
    r_bleed = _eval11(d_dec, sb0, sb1, 962.80, o7c, bc, cfg17, o11c)
    r_bull_1k = _eval11(d_dec, 0, 3 * DAY_SEC, 962.80, o7c, bc, cfg17, o11c)
    r_bull_5k = _eval11(d_dec, 0, 3 * DAY_SEC, 5000.0, o7c, bc, cfg17, o11c)

    dd_pen = (
        max(0.0, r_1k[6] - (b0_dev_963["dd"] + 0.05)) * 4.5
        + max(0.0, r_3k[6] - b0_dev_3k["dd"]) * 5.0
        + max(0.0, r_bull_1k[6] - 3.30) * 4.0
        + max(0.0, r_bull_5k[6] - 3.50) * 4.0
    )
    ctf_1k = r_1k[9] / max(1, r_1k[8])
    ctf_pen = max(0.0, ctf_1k - 28.0) * 0.05
    return (
        1.15 * r_1k[5] + 1.35 * r_3k[5] + 0.75 * r_bleed[5]
        + 0.45 * r_bull_1k[5] + 0.70 * r_bull_5k[5]
        + 0.02 * (r_1k[0] + r_3k[0]) - dd_pen - ctf_pen
    )


def _cem_search_o11(d_dec: dict, o7c: np.ndarray, bc: np.ndarray, cfg17: np.ndarray, init_c: np.ndarray, mask: np.ndarray, b0_963: dict, b0_3k: dict, gens: int = 24, pop_n: int = 36, seed: int = 2026, label: str = "CEM11") -> np.ndarray:
    rng = np.random.default_rng(seed)
    mu = init_c.copy()
    sd = 0.28 * (O11_HI - O11_LO) * mask
    best_s = _dev_score11(d_dec, o7c, bc, cfg17, mu, b0_963, b0_3k)
    best_c = mu.copy()
    print(f"  [{label}] start score={best_s:.3f}", flush=True)
    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        for g in range(gens):
            cands = []
            for i in range(pop_n):
                if i == 0:
                    cand = best_c.copy()
                else:
                    cand = mu + sd * rng.standard_normal(len(mu)) * mask
                    cand = np.where(mask > 0.5, np.clip(cand, O11_LO, O11_HI), init_c)
                cands.append(cand)
            futs = [ex.submit(_dev_score11, d_dec, o7c, bc, cfg17, c, b0_963, b0_3k) for c in cands]
            scores = np.array([f.result() for f in futs], dtype=np.float64)
            el_idx = np.argsort(-scores)[: max(6, pop_n // 5)]
            if float(scores[el_idx[0]]) > best_s:
                best_s = float(scores[el_idx[0]])
                best_c = cands[int(el_idx[0])].copy()
            el_mat = np.stack([cands[int(k)] for k in el_idx], axis=0)
            mu = 0.65 * el_mat.mean(0) + 0.35 * mu
            sd = 0.65 * np.maximum(el_mat.std(0), 0.015 * (O11_HI - O11_LO)) * mask + 0.35 * sd
            if (g + 1) % 6 == 0 or g == gens - 1:
                print(f"  [{label}] gen {g+1:02d}/{gens} best={best_s:.3f}", flush=True)
    return best_c


def _run_suite11(nm: str, dec_w: dict, raw_w: dict, tc_w: dict, o7c: np.ndarray, bc: np.ndarray, cfg17: np.ndarray, o11c: np.ndarray) -> dict:
    ne = dec_w["ne"]
    wins = [
        ("bull_pure_72h_dec", dec_w, 0, 3 * DAY_SEC, 962.80),
        ("bull_pure_3k_dec", dec_w, 0, 3 * DAY_SEC, 3000.0),
        ("bull_pure_5k_dec", dec_w, 0, 3 * DAY_SEC, 5000.0),
        ("bull_pd_96h_dec", dec_w, 0, 4 * DAY_SEC, 962.80),
        ("dev_7d_dec", dec_w, 5 * DAY_SEC, 12 * DAY_SEC, 962.80),
        ("dev_7d_3k_dec", dec_w, 5 * DAY_SEC, 12 * DAY_SEC, 3000.0),
        ("dev_bleed_84h_dec", dec_w, 8 * DAY_SEC + 3600, 12 * DAY_SEC, 962.80),
        ("b1_storm_7d_dec", dec_w, 12 * DAY_SEC, 19 * DAY_SEC, 962.80),
        ("b1_storm_3k_dec", dec_w, 12 * DAY_SEC, 19 * DAY_SEC, 3000.0),
        ("b1_storm_5k_dec", dec_w, 12 * DAY_SEC, 19 * DAY_SEC, 5000.0),
        ("b2_calm_48h_dec", dec_w, 19 * DAY_SEC, 21 * DAY_SEC, 962.80),
        ("b2_calm_3k_dec", dec_w, 19 * DAY_SEC, 21 * DAY_SEC, 3000.0),
        ("b1_storm_7d_raw", raw_w, 12 * DAY_SEC, 19 * DAY_SEC, 962.80),
        ("b2_calm_48h_raw", raw_w, 19 * DAY_SEC, 21 * DAY_SEC, 962.80),
        ("b1_storm_7d_tclean", tc_w, 12 * DAY_SEC, 19 * DAY_SEC, 962.80),
        ("b2_calm_48h_tclean", tc_w, 19 * DAY_SEC, 21 * DAY_SEC, 962.80),
    ]
    if ne > 21 * DAY_SEC + 3600:
        wins.extend([
            ("b3_fresh_dec", dec_w, 21 * DAY_SEC, ne, 962.80),
            ("b3_fresh_3k_dec", dec_w, 21 * DAY_SEC, ne, 3000.0),
            ("b3_fresh_tclean", tc_w, 21 * DAY_SEC, ne, 962.80),
            ("b3_fresh_raw", raw_w, 21 * DAY_SEC, ne, 962.80),
        ])
    out = {}
    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = {k: ex.submit(_eval11, src, a, b, bd, o7c, bc, cfg17, o11c) for k, src, a, b, bd in wins}
        for k, f in futs.items():
            out[k] = _fmt(f.result())
    f_str = f" | Fresh={out['b3_fresh_dec']['ret']:+.2f}%(TC={out['b3_fresh_tclean']['ret']:+.2f}%)" if "b3_fresh_dec" in out else ""
    print(
        f"  [{nm:22s}] Dev={out['dev_7d_dec']['ret']:+.2f}%(3k={out['dev_7d_3k_dec']['ret']:+.2f}%) | "
        f"Bull={out['bull_pure_72h_dec']['ret']:+.2f}%(5k={out['bull_pure_5k_dec']['ret']:+.2f}%) | "
        f"Storm={out['b1_storm_7d_dec']['ret']:+.2f}%(3k={out['b1_storm_3k_dec']['ret']:+.2f}%) | "
        f"Calm={out['b2_calm_48h_dec']['ret']:+.2f}% | TC={out['b1_storm_7d_tclean']['ret']:+.2f}%{f_str}",
        flush=True,
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", type=int, default=24)
    ap.add_argument("--pop", type=int, default=36)
    args = ap.parse_args()

    t0 = time.perf_counter()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    p_cfg = json.loads(PASSPORT_JSON.read_text()).get("config", {})
    o7_vec26 = np.array(p_cfg.get("o7_cfg26", O7_CALM_CFG), np.float64)
    bull_vec10 = np.array(p_cfg.get("bull_cfg10", BULL_SEED), np.float64)
    cfg17 = np.array(p_cfg.get("apex_cfg17", DEFAULT_APEX_CFG17), np.float64)

    dec = load_rolling_world("dec")
    raw = load_rolling_world("raw")
    ne, ev = dec["ne"], dec["ev"]

    dx_dec = np.asarray(np.load(CACHE_DIR / "order11_deepxgb16_rolling_dec.npz", mmap_mode="r")["preds"][:ne], np.float64)
    nn_dec = np.asarray(np.load(CACHE_DIR / "order11_neural16_rolling_dec.npz", mmap_mode="r")["preds"][:ne], np.float64)
    pr_d = dec["pr"].copy()
    for k, ci in enumerate(T16_TO_38):
        pr_d[:, ci] = 0.55 * dec["pr"][:, ci] + 0.25 * dx_dec[:, k] + 0.20 * nn_dec[:, k]
    dec_b0 = _add_blend_macro(dec, pr_d)
    raw_b0 = _add_blend_macro(raw, raw["pr"].copy())
    ct_npz = np.load(CACHE_DIR / "order9_clean_tape_subcent.npz", mmap_mode="r")
    tc_b0 = {
        **dec_b0,
        "sv": np.asarray(ct_npz["sv_clean"][ev : ev + ne], np.float64),
        "bv": np.asarray(ct_npz["bv_clean"][ev : ev + ne], np.float64),
    }

    res = {"n_oos_sec": int(ne), "ablation": {}, "gates": {}, "configs": {}, "final_pareto": {}}
    print("=== [1] BASELINE ORDER-10 APEX ===", flush=True)
    b0 = _run_suite11("B0_Order10_Apex", dec_b0, raw_b0, tc_b0, o7_vec26, bull_vec10, cfg17, DEFAULT_O11_CFG12)
    res["ablation"]["B0_Order10_Apex"] = b0

    def _agg(m):
        sc = (
            1.1 * m["dev_7d_dec"]["ret"] + 1.1 * m["dev_7d_3k_dec"]["ret"]
            + m["b1_storm_7d_dec"]["ret"] + 2.0 * m["b2_calm_48h_dec"]["ret"]
            + 0.5 * m["bull_pure_72h_dec"]["ret"] + 0.6 * m["bull_pure_3k_dec"]["ret"] + 0.7 * m["bull_pure_5k_dec"]["ret"]
            + m["b1_storm_3k_dec"]["ret"] + m["b2_calm_3k_dec"]["ret"]
            + m["b1_storm_5k_dec"]["ret"] + 0.5 * m["b1_storm_7d_tclean"]["ret"] + m["b2_calm_48h_tclean"]["ret"]
        )
        if "b3_fresh_dec" in m:
            sc += 1.2 * m["b3_fresh_dec"]["ret"] + 0.8 * m["b3_fresh_tclean"]["ret"]
        return sc

    def _passes(m):
        storm_ok = (m["b1_storm_7d_dec"]["ret"] >= b0["b1_storm_7d_dec"]["ret"] - 0.12) and (m["b1_storm_7d_dec"]["dd"] <= max(3.25, b0["b1_storm_7d_dec"]["dd"] + 0.15))
        tc_ok = m["b1_storm_7d_tclean"]["ret"] >= b0["b1_storm_7d_tclean"]["ret"] - 0.15
        calm_ok = m["b2_calm_48h_dec"]["ret"] >= b0["b2_calm_48h_dec"]["ret"] - 0.12
        bull_ok = (m["bull_pure_72h_dec"]["ret"] >= b0["bull_pure_72h_dec"]["ret"] - 0.20) and (m["bull_pure_3k_dec"]["ret"] >= b0["bull_pure_3k_dec"]["ret"] - 0.20)
        dev3k_ok = m["dev_7d_3k_dec"]["ret"] >= b0["dev_7d_3k_dec"]["ret"] - 0.10
        fresh_ok = True
        if "b3_fresh_dec" in m:
            fresh_ok = (m["b3_fresh_dec"]["ret"] >= b0["b3_fresh_dec"]["ret"] - 0.10) and (m["b3_fresh_tclean"]["ret"] >= b0["b3_fresh_tclean"]["ret"] - 0.12)
        gain_ok = _agg(m) > _agg(b0) + 0.15
        return bool(storm_ok and tc_ok and calm_ok and bull_ok and dev3k_ok and fresh_ok and gain_ok), {
            "storm_ok": storm_ok, "tc_ok": tc_ok, "calm_ok": calm_ok, "bull_ok": bull_ok,
            "dev3k_ok": dev3k_ok, "fresh_ok": fresh_ok, "agg_delta": round(_agg(m) - _agg(b0), 3),
        }

    # --- C1a: Regime-Conditioned Bid Queue-EV ---
    print("\n=== [2] C1a: REGIME-CONDITIONED BID QUEUE-EV ===", flush=True)
    init_c1a = DEFAULT_O11_CFG12.copy(); init_c1a[0] = 1.0
    mask_c1a = np.array([0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0], np.float64)
    c1a_vec = _cem_search_o11(dec_b0, o7_vec26, bull_vec10, cfg17, init_c1a, mask_c1a, b0["dev_7d_dec"], b0["dev_7d_3k_dec"], gens=args.gens, pop_n=args.pop, seed=111, label="C1a_RegQEV")
    m_c1a = _run_suite11("C1a_RegQEV", dec_b0, raw_b0, tc_b0, o7_vec26, bull_vec10, cfg17, c1a_vec)
    p_c1a, g_c1a = _passes(m_c1a)
    res["ablation"]["C1a_RegQEV"] = m_c1a; res["gates"]["C1a_RegQEV"] = g_c1a; res["configs"]["C1a_RegQEV"] = [round(float(x), 5) for x in c1a_vec]

    # --- C1b: Ask-Side Queue-EV & Dynamic Ask Undercut ---
    print("\n=== [3] C1b: ASK-SIDE QUEUE-EV & DYNAMIC UNDERCUT ===", flush=True)
    init_c1b = DEFAULT_O11_CFG12.copy(); init_c1b[5] = 1.0
    mask_c1b = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0], np.float64)
    c1b_vec = _cem_search_o11(dec_b0, o7_vec26, bull_vec10, cfg17, init_c1b, mask_c1b, b0["dev_7d_dec"], b0["dev_7d_3k_dec"], gens=args.gens, pop_n=args.pop, seed=222, label="C1b_AskQEV")
    m_c1b = _run_suite11("C1b_AskQEV", dec_b0, raw_b0, tc_b0, o7_vec26, bull_vec10, cfg17, c1b_vec)
    p_c1b, g_c1b = _passes(m_c1b)
    res["ablation"]["C1b_AskQEV"] = m_c1b; res["gates"]["C1b_AskQEV"] = g_c1b; res["configs"]["C1b_AskQEV"] = [round(float(x), 5) for x in c1b_vec]

    # --- C2: Liquidity-Aware Dynamic Lot Sizing ---
    print("\n=== [4] C2: LIQUIDITY-AWARE LOT-CAP & OVERFLOW ===", flush=True)
    init_c2 = DEFAULT_O11_CFG12.copy(); init_c2[9] = 1.0
    mask_c2 = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1], np.float64)
    c2_vec = _cem_search_o11(dec_b0, o7_vec26, bull_vec10, cfg17, init_c2, mask_c2, b0["dev_7d_dec"], b0["dev_7d_3k_dec"], gens=args.gens, pop_n=args.pop, seed=333, label="C2_LiqCap")
    m_c2 = _run_suite11("C2_LiqCap", dec_b0, raw_b0, tc_b0, o7_vec26, bull_vec10, cfg17, c2_vec)
    p_c2, g_c2 = _passes(m_c2)
    res["ablation"]["C2_LiqCap"] = m_c2; res["gates"]["C2_LiqCap"] = g_c2; res["configs"]["C2_LiqCap"] = [round(float(x), 5) for x in c2_vec]

    # --- C3: Joint Combo of best passing hypotheses ---
    print("\n=== [5] C3: JOINT MULTI-COMPONENT POLISH ===", flush=True)
    init_c3 = DEFAULT_O11_CFG12.copy()
    mask_c3 = np.zeros(12, np.float64)
    if p_c1a or g_c1a["agg_delta"] > 0.0:
        init_c3[0] = 1.0; init_c3[1:5] = c1a_vec[1:5]; mask_c3[1:5] = 1.0
    if p_c1b or g_c1b["agg_delta"] > 0.0:
        init_c3[5] = 1.0; init_c3[6:9] = c1b_vec[6:9]; mask_c3[6:9] = 1.0
    if p_c2 or g_c2["agg_delta"] > 0.0:
        init_c3[9] = 1.0; init_c3[10:12] = c2_vec[10:12]; mask_c3[10:12] = 1.0

    if mask_c3.sum() > 0.5:
        c3_vec = _cem_search_o11(dec_b0, o7_vec26, bull_vec10, cfg17, init_c3, mask_c3, b0["dev_7d_dec"], b0["dev_7d_3k_dec"], gens=args.gens, pop_n=args.pop, seed=444, label="C3_Joint")
        m_c3 = _run_suite11("C3_Joint", dec_b0, raw_b0, tc_b0, o7_vec26, bull_vec10, cfg17, c3_vec)
        p_c3, g_c3 = _passes(m_c3)
        res["ablation"]["C3_Joint"] = m_c3; res["gates"]["C3_Joint"] = g_c3; res["configs"]["C3_Joint"] = [round(float(x), 5) for x in c3_vec]
    else:
        c3_vec = DEFAULT_O11_CFG12.copy(); m_c3 = b0; p_c3 = False; g_c3 = {"agg_delta": 0.0}

    # Выбор победителя по Strict Non-Degradation Gate
    pool = []
    for tag, passed, g_info, m_res, vec in (
        ("C1a_RegQEV", p_c1a, g_c1a, m_c1a, c1a_vec),
        ("C1b_AskQEV", p_c1b, g_c1b, m_c1b, c1b_vec),
        ("C2_LiqCap", p_c2, g_c2, m_c2, c2_vec),
        ("C3_Joint", p_c3, g_c3, m_c3, c3_vec),
    ):
        if passed:
            pool.append((g_info["agg_delta"], tag, g_info, m_res, vec))
    pool.sort(key=lambda x: -x[0])

    if pool:
        _, sel_tag, sel_gate, sel_m, sel_vec = pool[0]
    else:
        sel_tag, sel_gate, sel_m, sel_vec = "B0_Order10_Apex", {"agg_delta": 0.0, "fallback": True}, b0, DEFAULT_O11_CFG12.copy()

    res["gates"]["selected"] = {"tag": sel_tag, "gate": sel_gate, "o11_cfg12": [round(float(x), 5) for x in sel_vec]}
    print("\n  [SELECTED ORDER-11 GATE]", json.dumps(res["gates"]["selected"], indent=2), flush=True)

    # Полная 4-бюджетная матрица
    print("\n=== [6] FULL 4-BUDGET x 3-WORLD PARETO MATRIX ===", flush=True)
    wins_p = [
        ("bull_pure_72h_dec", dec_b0, 0, 3 * DAY_SEC),
        ("bull_pd_96h_dec", dec_b0, 0, 4 * DAY_SEC),
        ("dev_7d_dec", dec_b0, 5 * DAY_SEC, 12 * DAY_SEC),
        ("dev_bleed_84h_dec", dec_b0, 8 * DAY_SEC + 3600, 12 * DAY_SEC),
        ("b1_storm_7d_dec", dec_b0, 12 * DAY_SEC, 19 * DAY_SEC),
        ("b2_calm_48h_dec", dec_b0, 19 * DAY_SEC, 21 * DAY_SEC),
        ("b1_storm_7d_raw", raw_b0, 12 * DAY_SEC, 19 * DAY_SEC),
        ("b2_calm_48h_raw", raw_b0, 19 * DAY_SEC, 21 * DAY_SEC),
        ("b1_storm_7d_tclean", tc_b0, 12 * DAY_SEC, 19 * DAY_SEC),
        ("b2_calm_48h_tclean", tc_b0, 19 * DAY_SEC, 21 * DAY_SEC),
    ]
    if ne > 21 * DAY_SEC + 3600:
        wins_p.extend([
            ("b3_fresh_dec", dec_b0, 21 * DAY_SEC, ne),
            ("b3_fresh_raw", raw_b0, 21 * DAY_SEC, ne),
            ("b3_fresh_tclean", tc_b0, 21 * DAY_SEC, ne),
        ])
    for nm, vec in (("B0_Order10_Apex", DEFAULT_O11_CFG12), ("Order11_Best", sel_vec)):
        res["final_pareto"][nm] = {rn: {} for rn, *_ in wins_p}
        with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
            futs = [(rn, str(int(round(bd))), ex.submit(_eval11, src, a, b, bd, o7_vec26, bull_vec10, cfg17, vec)) for rn, src, a, b in wins_p for bd in (962.80, 1158.8, 3000.0, 5000.0)]
            for rn, bkey, f in futs:
                res["final_pareto"][nm][rn][bkey] = _fmt(f.result())

    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[Order-11 Control Research DONE {(time.perf_counter()-t0)/60:.1f}m] -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
