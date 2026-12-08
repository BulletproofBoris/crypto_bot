#!/usr/bin/env python3
"""
_tools/run_order10_apex_research.py
================================================================================
Этап 4 Order-10 Apex: 18-ядерная CEM-оптимизация на Dev 7d + Strict Non-Degradation Gate
на 21-дневном полигоне, 4 бюджетах ($963, $1159, $3000, $5000) и 3 мирах (DEC, RAW, TAPE_CLEAN):
  - B0 : Order-9 Sovereign (эталон)
  - H1 : Calibrated EventSeqNet16 Blend (w_ev in {0.08, 0.12, 0.16, 0.20, 0.25})
  - H2 : 8-Slot Sub-Tranche Carousel (V0 -> V0a/V0b/V0c)
  - H3 : Regime 3 Slow Bleed + EV Queue-State Feedback
  - Final : Совместная проверка + Strict Non-Degradation Gate -> Order10_Apex_v1
================================================================================
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _tools.order4_physical_forecaster import CACHE_DIR, DAY_SEC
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
    _load_world,
)
from _tools.sim_order10_apex import DEFAULT_APEX_CFG17, sim_order10_apex

OUT_JSON = Path("logs/order10_apex/order10_apex_research_results.json")
PASSPORT_JSON = Path("models/prl/order4_forecaster/order4_champion_passport.json")

N_WORKERS = 18

# Границы CEM поиска для 17 параметров apex_cfg17:
#  [0] w0a, [1] w0b, [2] sub_drop_b_bp, [3] sub_drop_c_bp,
#  [4] sub_phase_cd_s, [5] sub_cr_max, [6] sub_knf_max, [7] sub_dip_min,
#  [8] bleed_ret2h_th, [9] bleed_ema_th, [10] bleed_q50_th,
#  [11] bleed_v0_drop_bp, [12] bleed_dip_min, [13] bleed_hyst_mult, [14] bleed_tp_mult,
#  [15] qev_alpha, [16] qev_escape_mult
APEX_LO = np.array([0.31, 0.20,  8.0, 22.0, 15.0, 0.022, 0.25, 0.20, 0.004, 0.0006, -0.0020, 10.0, 0.18, 1.15, 0.70, 0.5, 4.5], np.float64)
APEX_HI = np.array([0.75, 0.48, 28.0, 58.0, 65.0, 0.045, 0.48, 0.55, 0.022, 0.0050,  0.0025, 42.0, 0.50, 2.80, 0.96, 6.0, 9.0], np.float64)


def _eval10(d, s, e, bud, o7_cfg26, bull_cfg, en_sub, en_bleed, en_qev, cfg17):
    return sim_order10_apex(
        d["b1"][s:e], d["a1"][s:e], d["bq1"][s:e], d["aq1"][s:e], d["sv"][s:e], d["bv"][s:e],
        d["obs"][s:e], d["l5"][s:e], d["rng1h"][s:e], d["rng6h"][s:e], d["cr2h"][s:e], d["cr6h"][s:e],
        d["ret2h"][s:e], d["pmp30m"][s:e], d["pr"][s:e], bud,
        SH6, DR6, TP6, VC6, HB6, O4_PV, BASE_O6_CFG, o7_cfg26, bull_cfg,
        1, en_sub, en_bleed, en_qev, cfg17,
    )


def _dev_score(d_dev, o7c, bc, en_sub, en_bleed, en_qev, cfg17, b0_dev_963, b0_dev_3k):
    # Оцениваем строго ТОЛЬКО Dev + Bull $3k (Days 0..12, не касаясь слепых Storm/Calm Days 12..21!)
    s0, s1 = 5 * DAY_SEC, 12 * DAY_SEC
    sb0, sb1 = 8 * DAY_SEC + 3600, 12 * DAY_SEC
    r_1k = _eval10(d_dev, s0, s1, 962.80, o7c, bc, en_sub, en_bleed, en_qev, cfg17)
    r_3k = _eval10(d_dev, s0, s1, 3000.0, o7c, bc, en_sub, en_bleed, en_qev, cfg17)
    r_bleed = _eval10(d_dev, sb0, sb1, 962.80, o7c, bc, en_sub, en_bleed, en_qev, cfg17)
    r_bull3k = _eval10(d_dev, 0, 3 * DAY_SEC, 3000.0, o7c, bc, en_sub, en_bleed, en_qev, cfg17)

    dd_pen = max(0.0, r_1k[6] - max(2.95, b0_dev_963["dd"] + 0.15)) * 5.0 + max(0.0, r_3k[6] - 3.10) * 4.0
    ctf_1k = r_1k[9] / max(1, r_1k[8])
    ctf_pen = max(0.0, ctf_1k - 22.0) * 0.06
    que_bonus = 0.03 * min(100.0, r_1k[4]) + 0.02 * (r_1k[0] + r_3k[0])
    return 1.25 * r_1k[5] + 1.15 * r_3k[5] + 0.70 * r_bleed[5] + 0.45 * r_bull3k[5] + que_bonus - dd_pen - ctf_pen


def _cem_optimize(d_dev, o7c, bc, en_sub, en_bleed, en_qev, active_mask, init_cfg, b0_dev_963, b0_dev_3k, gens=36, pop_n=36, seed=1010, label="CEM"):
    rng = np.random.default_rng(seed)
    mu = init_cfg.copy()
    sd = 0.25 * (APEX_HI - APEX_LO) * active_mask
    best_s = _dev_score(d_dev, o7c, bc, en_sub, en_bleed, en_qev, mu, b0_dev_963, b0_dev_3k)
    best_c = mu.copy()
    print(f"  [{label}] start score={best_s:.3f}", flush=True)

    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        for gi in range(gens):
            cands = [mu.copy()]
            for _ in range(pop_n - 1):
                c = mu + rng.normal(0.0, 1.0, size=17) * sd
                c = np.clip(c, APEX_LO, APEX_HI)
                c = np.where(active_mask > 0.5, c, init_cfg)
                cands.append(c)
            futs = [ex.submit(_dev_score, d_dev, o7c, bc, en_sub, en_bleed, en_qev, c, b0_dev_963, b0_dev_3k) for c in cands]
            scores = np.array([f.result() for f in futs], dtype=np.float64)
            ord_idx = np.argsort(scores)[::-1]
            if scores[ord_idx[0]] > best_s:
                best_s = float(scores[ord_idx[0]])
                best_c = cands[ord_idx[0]].copy()
            elite = np.stack([cands[k] for k in ord_idx[: max(6, pop_n // 4)]], axis=0)
            mu = np.clip(0.55 * elite.mean(axis=0) + 0.45 * best_c, APEX_LO, APEX_HI)
            mu = np.where(active_mask > 0.5, mu, init_cfg)
            sd = np.maximum(0.025 * (APEX_HI - APEX_LO) * active_mask, 0.70 * sd + 0.30 * elite.std(axis=0))
            if (gi + 1) % 9 == 0 or gi == gens - 1:
                print(f"    [{label} g={gi+1:02d}/{gens}] best_dev_score={best_s:.3f}", flush=True)
    return best_c


def _run_suite(nm, d_dec, d_raw, d_tclean, o7c, bc, en_sub, en_bleed, en_qev, cfg17):
    wins = [
        ("bull_pure_72h_dec", d_dec, 0, 3 * DAY_SEC, 962.80),
        ("bull_pure_3k_dec", d_dec, 0, 3 * DAY_SEC, 3000.0),
        ("bull_pd_96h_dec", d_dec, 0, 4 * DAY_SEC, 962.80),
        ("dev_7d_dec", d_dec, 5 * DAY_SEC, 12 * DAY_SEC, 962.80),
        ("dev_7d_3k_dec", d_dec, 5 * DAY_SEC, 12 * DAY_SEC, 3000.0),
        ("dev_bleed_84h_dec", d_dec, 8 * DAY_SEC + 3600, 12 * DAY_SEC, 962.80),
        ("b1_storm_7d_dec", d_dec, 12 * DAY_SEC, 19 * DAY_SEC, 962.80),
        ("b2_calm_48h_dec", d_dec, 19 * DAY_SEC, 21 * DAY_SEC, 962.80),
        ("b1_storm_3k_dec", d_dec, 12 * DAY_SEC, 19 * DAY_SEC, 3000.0),
        ("b2_calm_3k_dec", d_dec, 19 * DAY_SEC, 21 * DAY_SEC, 3000.0),
        ("b1_storm_5k_dec", d_dec, 12 * DAY_SEC, 19 * DAY_SEC, 5000.0),
        ("b1_storm_7d_raw", d_raw, 12 * DAY_SEC, 19 * DAY_SEC, 962.80),
        ("b2_calm_48h_raw", d_raw, 19 * DAY_SEC, 21 * DAY_SEC, 962.80),
        ("b1_storm_7d_tclean", d_tclean, 12 * DAY_SEC, 19 * DAY_SEC, 962.80),
        ("b2_calm_48h_tclean", d_tclean, 19 * DAY_SEC, 21 * DAY_SEC, 962.80),
    ]
    out = {}
    with ThreadPoolExecutor(max_workers=len(wins)) as ex:
        futs = {k: ex.submit(_eval10, src, a, b, bd, o7c, bc, en_sub, en_bleed, en_qev, cfg17) for k, src, a, b, bd in wins}
        for k, f in futs.items():
            out[k] = _fmt(f.result())
    print(
        f"  [{nm:26s}] Dev7d={out['dev_7d_dec']['ret']:+5.2f}%(c/f={out['dev_7d_dec']['c_to_f']:.1f}) | "
        f"Bull={out['bull_pure_72h_dec']['ret']:+6.2f}% | Storm={out['b1_storm_7d_dec']['ret']:+6.2f}%(DD={out['b1_storm_7d_dec']['dd']:.2f}%) | "
        f"Calm={out['b2_calm_48h_dec']['ret']:+5.2f}% | St3k={out['b1_storm_3k_dec']['ret']:+5.2f}% | St5k={out['b1_storm_5k_dec']['ret']:+5.2f}% | "
        f"TC={out['b1_storm_7d_tclean']['ret']:+6.2f}%",
        flush=True,
    )
    return out


def main():
    t0 = time.perf_counter()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    p_cfg = json.loads(PASSPORT_JSON.read_text()).get("config", {})
    o7_vec26 = np.array(p_cfg.get("o7_cfg26", O7_CALM_CFG), np.float64)
    bull_vec10 = np.array(p_cfg.get("bull_cfg10", BULL_SEED), np.float64)

    dec, raw = _load_world("dec"), _load_world("raw")
    dx_dec = np.asarray(np.load(CACHE_DIR / "order8_deepxgb16_21d_dec.npz", mmap_mode="r")["preds"], np.float64)
    nn_dec = np.asarray(np.load(CACHE_DIR / "order8_neural16_21d_dec.npz", mmap_mode="r")["preds"], np.float64)
    ev_dec = np.asarray(np.load(CACHE_DIR / "order10_eventseq16_21d_dec.npz", mmap_mode="r")["preds"], np.float64)
    ev_raw = np.asarray(np.load(CACHE_DIR / "order10_eventseq16_21d_raw.npz", mmap_mode="r")["preds"], np.float64)

    def _make_blend(w_ev: float):
        # Селективный micro-only бленд: подмешиваем EventSeqNet16 ТОЛЬКО в каналы k>=4 [26..37]
        pr_d = dec["pr"].copy()
        w_f = 0.55 - 0.50 * w_ev
        w_n = 0.20 - 0.50 * w_ev
        for k, ci in enumerate(T16_TO_38):
            if k >= 4 and w_ev > 0.0:
                pr_d[:, ci] = w_f * dec["pr"][:, ci] + 0.25 * dx_dec[:, k] + w_n * nn_dec[:, k] + w_ev * ev_dec[:, k]
            else:
                pr_d[:, ci] = 0.55 * dec["pr"][:, ci] + 0.25 * dx_dec[:, k] + 0.20 * nn_dec[:, k]
        dec_b = _add_blend_macro(dec, pr_d)

        pr_r = raw["pr"].copy()
        if w_ev > 0.0:
            for k, ci in enumerate(T16_TO_38):
                if k >= 4:
                    pr_r[:, ci] = (1.0 - w_ev) * raw["pr"][:, ci] + w_ev * ev_raw[:, k]
        raw_b = _add_blend_macro(raw, pr_r)
        return dec_b, raw_b

    dec_b0, raw_b0 = _make_blend(0.0)
    ct_npz = np.load(CACHE_DIR / "order9_clean_tape_subcent.npz", mmap_mode="r")
    wf = np.load(CACHE_DIR / "order8_wf21d_dec.npz", mmap_mode="r")
    ev = int(wf["eval_start_rel"]); ne = len(wf["preds"])
    sv_tc = np.asarray(ct_npz["sv_clean"][ev : ev + ne], dtype=np.float64)
    bv_tc = np.asarray(ct_npz["bv_clean"][ev : ev + ne], dtype=np.float64)
    tc_b0 = {**dec_b0, "sv": sv_tc, "bv": bv_tc}

    res = {"ablation": {}, "gates": {}, "cem_configs": {}, "final_pareto": {}}
    print("=== [1] BASELINE ORDER-9 SOVEREIGN ===", flush=True)
    b0 = _run_suite("B0_Order9_Sovereign", dec_b0, raw_b0, tc_b0, o7_vec26, bull_vec10, 0, 0, 0, DEFAULT_APEX_CFG17)
    res["ablation"]["B0_Order9_Sovereign"] = b0

    def _agg(m):
        return (
            1.1 * m["dev_7d_dec"]["ret"] + 0.7 * m["dev_7d_3k_dec"]["ret"]
            + m["b1_storm_7d_dec"]["ret"] + 2.0 * m["b2_calm_48h_dec"]["ret"]
            + 0.4 * m["bull_pure_72h_dec"]["ret"] + 0.4 * m["bull_pure_3k_dec"]["ret"]
            + m["b1_storm_3k_dec"]["ret"] + m["b2_calm_3k_dec"]["ret"]
            + m["b1_storm_5k_dec"]["ret"] + 0.5 * m["b1_storm_7d_tclean"]["ret"] + m["b2_calm_48h_tclean"]["ret"]
        )

    def _passes(m):
        storm_ok = (m["b1_storm_7d_dec"]["ret"] >= b0["b1_storm_7d_dec"]["ret"] - 0.15) and (m["b1_storm_7d_dec"]["dd"] <= max(3.25, b0["b1_storm_7d_dec"]["dd"] + 0.15))
        tc_ok = m["b1_storm_7d_tclean"]["ret"] >= b0["b1_storm_7d_tclean"]["ret"] - 0.20
        calm_ok = m["b2_calm_48h_dec"]["ret"] >= b0["b2_calm_48h_dec"]["ret"] - 0.15
        bull_ok = (m["bull_pure_72h_dec"]["ret"] >= b0["bull_pure_72h_dec"]["ret"] - 0.25) and (m["bull_pure_3k_dec"]["ret"] >= b0["bull_pure_3k_dec"]["ret"] - 0.20)
        dev3k_ok = m["dev_7d_3k_dec"]["ret"] >= b0["dev_7d_3k_dec"]["ret"] - 0.15
        gain_ok = _agg(m) > _agg(b0) + 0.15
        return bool(storm_ok and tc_ok and calm_ok and bull_ok and dev3k_ok and gain_ok), {
            "storm_ok": storm_ok, "tc_ok": tc_ok, "calm_ok": calm_ok, "bull_ok": bull_ok, "dev3k_ok": dev3k_ok,
            "agg_delta": round(_agg(m) - _agg(b0), 3),
        }

    # --- H1: Selective Micro-Only EventSeqNet16 sweep ---
    print("\n=== [2] H1: MICRO-ONLY CALIBRATED EVENTSEQNET16 SWEEP ===", flush=True)
    best_wev = 0.0
    best_dev_ev = _dev_score(dec_b0, o7_vec26, bull_vec10, 0, 0, 0, DEFAULT_APEX_CFG17, b0["dev_7d_dec"], b0["b1_storm_3k_dec"])
    for w_cand in (0.08, 0.14, 0.20):
        dc, rc = _make_blend(w_cand)
        sc = _dev_score(dc, o7_vec26, bull_vec10, 0, 0, 0, DEFAULT_APEX_CFG17, b0["dev_7d_dec"], b0["b1_storm_3k_dec"])
        tc_c = {**dc, "sv": sv_tc, "bv": bv_tc}
        m_ev = _run_suite(f"H1_MicroEvSeq_w{int(w_cand*100)}", dc, rc, tc_c, o7_vec26, bull_vec10, 0, 0, 0, DEFAULT_APEX_CFG17)
        res["ablation"][f"H1_MicroEvSeq_w{int(w_cand*100)}"] = m_ev
        p_ev, g_ev = _passes(m_ev)
        res["gates"][f"H1_w{int(w_cand*100)}"] = g_ev
        if p_ev and sc > best_dev_ev:
            best_dev_ev = sc
            best_wev = w_cand

    dec_ev_w, raw_ev_w = _make_blend(best_wev)
    tc_ev_w = {**dec_ev_w, "sv": sv_tc, "bv": bv_tc}

    # --- H2: Dynamic Lot-Cap Overflow 8-Slot Sub-Tranches (en_subtranche_v0=2) ---
    print("\n=== [3] H2: DYNAMIC LOT-CAP 8-SLOT SUB-TRANCHE CEM (DEV 7D) ===", flush=True)
    mask_sub = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float64)
    seed_w2 = DEFAULT_APEX_CFG17.copy()
    seed_w2[16] = 6.5
    cfg_sub = _cem_optimize(dec_ev_w, o7_vec26, bull_vec10, 2, 0, 0, mask_sub, seed_w2, b0["dev_7d_dec"], b0["b1_storm_3k_dec"], gens=36, pop_n=36, seed=2020, label="H2_LotCap8")
    m_sub = _run_suite("H2_LotCap_8Slot", dec_ev_w, raw_ev_w, tc_ev_w, o7_vec26, bull_vec10, 2, 0, 0, cfg_sub)
    res["ablation"]["H2_LotCap_8Slot"] = m_sub
    p_sub, g_sub = _passes(m_sub)
    res["gates"]["H2_LotCap_8Slot"] = g_sub
    res["cem_configs"]["H2_LotCap_8Slot"] = [round(float(x), 5) for x in cfg_sub]

    # --- H3a: Calm-Gated Slow Bleed CEM ---
    print("\n=== [4] H3a: CALM-GATED SLOW BLEED CEM (DEV 7D) ===", flush=True)
    mask_bleed = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0], dtype=np.float64)
    cfg_bleed = _cem_optimize(dec_ev_w, o7_vec26, bull_vec10, 0, 1, 0, mask_bleed, seed_w2, b0["dev_7d_dec"], b0["b1_storm_3k_dec"], gens=32, pop_n=36, seed=2030, label="H3a_CalmBleed")
    m_bleed = _run_suite("H3a_CalmGated_Bleed", dec_ev_w, raw_ev_w, tc_ev_w, o7_vec26, bull_vec10, 0, 1, 0, cfg_bleed)
    res["ablation"]["H3a_CalmGated_Bleed"] = m_bleed
    p_bleed, g_bleed = _passes(m_bleed)
    res["gates"]["H3a_CalmGated_Bleed"] = g_bleed
    res["cem_configs"]["H3a_CalmGated_Bleed"] = [round(float(x), 5) for x in cfg_bleed]

    # --- H3b: EV Queue-State CEM ---
    print("\n=== [5] H3b: EV QUEUE-STATE FEEDBACK CEM (DEV 7D) ===", flush=True)
    mask_qev = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1], dtype=np.float64)
    cfg_qev = _cem_optimize(dec_ev_w, o7_vec26, bull_vec10, 0, 0, 1, mask_qev, seed_w2, b0["dev_7d_dec"], b0["b1_storm_3k_dec"], gens=32, pop_n=36, seed=2040, label="H3b_QueueEV")
    m_qev = _run_suite("H3b_QueueEV_Only", dec_ev_w, raw_ev_w, tc_ev_w, o7_vec26, bull_vec10, 0, 0, 1, cfg_qev)
    res["ablation"]["H3b_QueueEV_Only"] = m_qev
    p_qev, g_qev = _passes(m_qev)
    res["gates"]["H3b_QueueEV_Only"] = g_qev
    res["cem_configs"]["H3b_QueueEV_Only"] = [round(float(x), 5) for x in cfg_qev]

    # --- Joint Combination of passing components ---
    use_sub = 2 if p_sub else 0
    use_bleed = 1 if p_bleed else 0
    use_qev = 1 if p_qev else 0
    seed_joint = seed_w2.copy()
    if use_sub: seed_joint[:8] = cfg_sub[:8]
    if use_bleed: seed_joint[8:15] = cfg_bleed[8:15]
    if use_qev: seed_joint[15:17] = cfg_qev[15:17]

    n_passed = int(use_sub > 0) + use_bleed + use_qev
    if n_passed >= 2:
        print("\n=== [6] JOINT COMBINATION OF ALL PASSED WAVE-2 COMPONENTS ===", flush=True)
        mask_j = np.array([int(use_sub > 0)] * 8 + [use_bleed] * 7 + [use_qev] * 2, dtype=np.float64)
        cfg_fin = _cem_optimize(dec_ev_w, o7_vec26, bull_vec10, use_sub, use_bleed, use_qev, mask_j, seed_joint, b0["dev_7d_dec"], b0["b1_storm_3k_dec"], gens=28, pop_n=36, seed=2050, label="Joint_Wave2")
        m_fin = _run_suite("Order10_Apex_v1", dec_ev_w, raw_ev_w, tc_ev_w, o7_vec26, bull_vec10, use_sub, use_bleed, use_qev, cfg_fin)
        p_fin, g_fin = _passes(m_fin)
    elif n_passed == 1:
        cfg_fin = seed_joint
        m_fin = m_sub if use_sub else (m_bleed if use_bleed else m_qev)
        p_fin, g_fin = _passes(m_fin)
    else:
        cfg_fin = seed_w2.copy()
        m_fin = _run_suite("Order10_Apex_v1_Fallback", dec_ev_w, raw_ev_w, tc_ev_w, o7_vec26, bull_vec10, 0, 0, 0, cfg_fin)
        p_fin, g_fin = _passes(m_fin)

    if (not p_fin) or (n_passed >= 2 and _agg(m_fin) < max([_agg(m_sub) if p_sub else -1e9, _agg(m_bleed) if p_bleed else -1e9, _agg(m_qev) if p_qev else -1e9])):
        cands_ok = []
        if best_wev > 0: cands_ok.append((_agg(res["ablation"][f"H1_MicroEvSeq_w{int(best_wev*100)}"]), 0, 0, 0, seed_w2, best_wev))
        if p_sub: cands_ok.append((_agg(m_sub), 2, 0, 0, cfg_sub, best_wev))
        if p_bleed: cands_ok.append((_agg(m_bleed), 0, 1, 0, cfg_bleed, best_wev))
        if p_qev: cands_ok.append((_agg(m_qev), 0, 0, 1, cfg_qev, best_wev))
        cands_ok.sort(key=lambda x: -x[0])
        if cands_ok:
            _, use_sub, use_bleed, use_qev, cfg_fin, best_wev = cands_ok[0]
            m_fin = _run_suite("Order10_Apex_v1_BestGate", dec_ev_w, raw_ev_w, tc_ev_w, o7_vec26, bull_vec10, use_sub, use_bleed, use_qev, cfg_fin)
            p_fin, g_fin = _passes(m_fin)

    res["ablation"]["Order10_Apex_v1"] = m_fin
    res["gates"]["selected"] = {
        "evseq_weight": float(best_wev),
        "en_subtranche_v0": int(use_sub),
        "en_slow_bleed": int(use_bleed),
        "en_queue_ev": int(use_qev),
        "final_gate": g_fin,
        "apex_cfg17": [round(float(x), 5) for x in cfg_fin],
    }
    print("\n  [SELECTED GATE]", json.dumps(res["gates"]["selected"], indent=2), flush=True)

    # Полный 4-бюджетный кросс-экзамен B0 vs Order10_Apex_v1
    print("\n=== [6] FULL 4-BUDGET x 3-WORLD MATRIX ===", flush=True)
    for nm, d_d, d_r, d_tc, es, eb, eq, cf in (
        ("B0_Order9_Sovereign", dec_b0, raw_b0, tc_b0, 0, 0, 0, DEFAULT_APEX_CFG17),
        ("Order10_Apex_v1", dec_ev_w, raw_ev_w, tc_ev_w, use_sub, use_bleed, use_qev, cfg_fin),
    ):
        res["final_pareto"][nm] = {}
        for rn, src, a, b in (
            ("bull_pure_72h_dec", d_d, 0, 3 * DAY_SEC),
            ("bull_pd_96h_dec", d_d, 0, 4 * DAY_SEC),
            ("dev_7d_dec", d_d, 5 * DAY_SEC, 12 * DAY_SEC),
            ("dev_bleed_84h_dec", d_d, 8 * DAY_SEC + 3600, 12 * DAY_SEC),
            ("b1_storm_7d_dec", d_d, 12 * DAY_SEC, 19 * DAY_SEC),
            ("b2_calm_48h_dec", d_d, 19 * DAY_SEC, 21 * DAY_SEC),
            ("b1_storm_7d_raw", d_r, 12 * DAY_SEC, 19 * DAY_SEC),
            ("b2_calm_48h_raw", d_r, 19 * DAY_SEC, 21 * DAY_SEC),
            ("b1_storm_7d_tclean", d_tc, 12 * DAY_SEC, 19 * DAY_SEC),
            ("b2_calm_48h_tclean", d_tc, 19 * DAY_SEC, 21 * DAY_SEC),
        ):
            res["final_pareto"][nm][rn] = {
                str(int(round(bd))): _fmt(_eval10(src, a, b, bd, o7_vec26, bull_vec10, es, eb, eq, cf))
                for bd in (962.80, 1158.8, 3000.0, 5000.0)
            }

    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"[Order-10 Apex Research DONE {(time.perf_counter()-t0)/60:.1f}m] -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
