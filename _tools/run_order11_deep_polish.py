#!/usr/bin/env python3
"""
_tools/run_order11_deep_polish.py
================================================================================
Волны 3B и 3C Order-11 Apex+ (18 CPU в tmux):
  • 3B (Localized Multi-Regime Polish):
      Локальный CEM-поиск (+-10..15% вокруг эталона) по:
        - P1: o7_cfg26 ключевым параметрам Calm (edge/fill/lock/drop/tp)
        - P2: bull_cfg10 (surge/pullback/rally_cont/blowoff)
        - P3: shares[0..5] (распределение капитала по 6 сводам)
        - P4: совместный polish лучшего o11_cfg12 + P1..P3
      Обучение строго на Dev (Days 0..12), слепой экзамен на Storm/Calm/RAW/TC/Fresh.
  • 3C (Variance/Logit-Matched Forecaster Check):
      Квантильно/дисперсионное выравнивание в логит-пространстве (только по статистике
      Dev Days 0..12) для F2_RegXGB16 и F3_PerChan_Stack -> строгий тест в 1 Гц
      симуляторе против эталона Order-10 Apex!
================================================================================
"""
from __future__ import annotations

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

CTRL_JSON = BASE_DIR / "logs" / "order11_apex" / "order11_control_results.json"
FC_JSON = BASE_DIR / "logs" / "order11_apex" / "order11_forecaster_results.json"
OUT_JSON = BASE_DIR / "logs" / "order11_apex" / "order11_deep_polish_results.json"
PASSPORT_JSON = BASE_DIR / "models" / "prl" / "order4_forecaster" / "order4_champion_passport.json"
N_WORKERS = 18


def _eval_full(src: dict, a: int, b: int, bud: float, sh6: np.ndarray, o6c: np.ndarray, o7c: np.ndarray, bc: np.ndarray, cfg17: np.ndarray, o11c: np.ndarray):
    return sim_order11_apex(
        src["b1"][a:b], src["a1"][a:b], src["bq1"][a:b], src["aq1"][a:b], src["sv"][a:b], src["bv"][a:b],
        src["obs"][a:b], src["l5"][a:b], src["rng1h"][a:b], src["rng6h"][a:b], src["cr2h"][a:b], src["cr6h"][a:b],
        src["ret2h"][a:b], src["pmp30m"][a:b], src["pr"][a:b], bud,
        sh6, DR6, TP6, VC6, HB6, O4_PV, o6c, o7c, bc,
        1, 0, 0, 1, cfg17, o11c,
    )


def _run_suite_polish(nm: str, dec_w: dict, raw_w: dict, tc_w: dict, sh6, o6c, o7c, bc, cfg17, o11c) -> dict:
    ne = dec_w["ne"]
    wins = [
        ("bull_pure_72h_dec", dec_w, 0, 3 * DAY_SEC, 962.80),
        ("bull_pure_3k_dec", dec_w, 0, 3 * DAY_SEC, 3000.0),
        ("bull_pure_5k_dec", dec_w, 0, 3 * DAY_SEC, 5000.0),
        ("dev_7d_dec", dec_w, 5 * DAY_SEC, 12 * DAY_SEC, 962.80),
        ("dev_7d_3k_dec", dec_w, 5 * DAY_SEC, 12 * DAY_SEC, 3000.0),
        ("dev_bleed_84h_dec", dec_w, 8 * DAY_SEC + 3600, 12 * DAY_SEC, 962.80),
        ("b1_storm_7d_dec", dec_w, 12 * DAY_SEC, 19 * DAY_SEC, 962.80),
        ("b1_storm_3k_dec", dec_w, 12 * DAY_SEC, 19 * DAY_SEC, 3000.0),
        ("b1_storm_5k_dec", dec_w, 12 * DAY_SEC, 19 * DAY_SEC, 5000.0),
        ("b2_calm_48h_dec", dec_w, 19 * DAY_SEC, 21 * DAY_SEC, 962.80),
        ("b2_calm_3k_dec", dec_w, 19 * DAY_SEC, 21 * DAY_SEC, 3000.0),
        ("b1_storm_7d_raw", raw_w, 12 * DAY_SEC, 19 * DAY_SEC, 962.80),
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
        futs = {k: ex.submit(_eval_full, src, a, b, bd, sh6, o6c, o7c, bc, cfg17, o11c) for k, src, a, b, bd in wins}
        for k, f in futs.items():
            out[k] = _fmt(f.result())
    f_str = f" | Fresh={out['b3_fresh_dec']['ret']:+.2f}%(TC={out['b3_fresh_tclean']['ret']:+.2f}%)" if "b3_fresh_dec" in out else ""
    print(
        f"  [{nm:22s}] Dev={out['dev_7d_dec']['ret']:+.2f}%(3k={out['dev_7d_3k_dec']['ret']:+.2f}%) | "
        f"Bull={out['bull_pure_72h_dec']['ret']:+.2f}%(5k={out['bull_pure_5k_dec']['ret']:+.2f}%) | "
        f"Storm={out['b1_storm_7d_dec']['ret']:+.2f}% | Calm={out['b2_calm_48h_dec']['ret']:+.2f}% | "
        f"TC={out['b1_storm_7d_tclean']['ret']:+.2f}%{f_str}",
        flush=True,
    )
    return out


def _cem_subvec(label, dec_b0, b0, init_vec, lo_vec, hi_vec, unpack_fn, gens=22, pop_n=36, seed=700):
    rng = np.random.default_rng(seed)
    mu = init_vec.copy()
    sd = 0.25 * (hi_vec - lo_vec)
    best_s = -1e9
    best_v = mu.copy()

    def _score1(v):
        sh6, o6c, o7c, bc, cfg17, o11c = unpack_fn(v)
        s0, s1 = 5 * DAY_SEC, 12 * DAY_SEC
        sb0, sb1 = 8 * DAY_SEC + 3600, 12 * DAY_SEC
        r_1k = _eval_full(dec_b0, s0, s1, 962.80, sh6, o6c, o7c, bc, cfg17, o11c)
        r_3k = _eval_full(dec_b0, s0, s1, 3000.0, sh6, o6c, o7c, bc, cfg17, o11c)
        r_bl = _eval_full(dec_b0, sb0, sb1, 962.80, sh6, o6c, o7c, bc, cfg17, o11c)
        r_bu1 = _eval_full(dec_b0, 0, 3 * DAY_SEC, 962.80, sh6, o6c, o7c, bc, cfg17, o11c)
        r_bu5 = _eval_full(dec_b0, 0, 3 * DAY_SEC, 5000.0, sh6, o6c, o7c, bc, cfg17, o11c)
        dd_pen = (
            max(0.0, r_1k[6] - (b0["dev_7d_dec"]["dd"] + 0.05)) * 4.5
            + max(0.0, r_3k[6] - b0["dev_7d_3k_dec"]["dd"]) * 5.0
            + max(0.0, r_bu1[6] - 3.25) * 4.0
            + max(0.0, r_bu5[6] - 3.40) * 4.0
        )
        ctf_pen = max(0.0, (r_1k[9] / max(1, r_1k[8])) - 28.0) * 0.05
        return 1.15 * r_1k[5] + 1.30 * r_3k[5] + 0.75 * r_bl[5] + 0.50 * r_bu1[5] + 0.65 * r_bu5[5] - dd_pen - ctf_pen

    best_s = _score1(mu)
    print(f"  [{label}] start score={best_s:.3f}", flush=True)
    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        for g in range(gens):
            cands = [best_v.copy()] + [np.clip(mu + sd * rng.standard_normal(len(mu)), lo_vec, hi_vec) for _ in range(pop_n - 1)]
            scores = np.array([f.result() for f in [ex.submit(_score1, c) for c in cands]], dtype=np.float64)
            el = np.argsort(-scores)[: max(6, pop_n // 5)]
            if float(scores[el[0]]) > best_s:
                best_s = float(scores[el[0]])
                best_v = cands[int(el[0])].copy()
            el_mat = np.stack([cands[int(k)] for k in el], axis=0)
            mu = 0.65 * el_mat.mean(0) + 0.35 * mu
            sd = 0.65 * np.maximum(el_mat.std(0), 0.02 * (hi_vec - lo_vec)) + 0.35 * sd
            if (g + 1) % 6 == 0 or g == gens - 1:
                print(f"  [{label}] gen {g+1:02d}/{gens} best={best_s:.3f}", flush=True)
    return best_v


def main():
    t0 = time.perf_counter()
    p_cfg = json.loads(PASSPORT_JSON.read_text()).get("config", {})
    sh6_b0 = np.array(p_cfg.get("shares", SH6), np.float64)
    o6_b0 = np.array(p_cfg.get("o6_cfg26", BASE_O6_CFG), np.float64)
    o7_b0 = np.array(p_cfg.get("o7_cfg26", O7_CALM_CFG), np.float64)
    bc_b0 = np.array(p_cfg.get("bull_cfg10", BULL_SEED), np.float64)
    cfg17_b0 = np.array(p_cfg.get("apex_cfg17", DEFAULT_APEX_CFG17), np.float64)
    o11_base = np.array(json.loads(CTRL_JSON.read_text())["gates"]["selected"]["o11_cfg12"], np.float64) if CTRL_JSON.exists() else DEFAULT_O11_CFG12.copy()

    dec = load_rolling_world("dec")
    raw = load_rolling_world("raw")
    ne, ev = dec["ne"], dec["ev"]

    dx_dec = np.asarray(np.load(CACHE_DIR / "order11_deepxgb16_rolling_dec.npz", mmap_mode="r")["preds"][:ne], np.float64)
    nn_dec = np.asarray(np.load(CACHE_DIR / "order11_neural16_rolling_dec.npz", mmap_mode="r")["preds"][:ne], np.float64)
    fast16 = dec["pr"][:, list(T16_TO_38)]
    m16_b0 = 0.55 * fast16 + 0.25 * dx_dec + 0.20 * nn_dec

    pr_d = dec["pr"].copy()
    for k, ci in enumerate(T16_TO_38):
        pr_d[:, ci] = m16_b0[:, k]
    dec_b0 = _add_blend_macro(dec, pr_d)
    raw_b0 = _add_blend_macro(raw, raw["pr"].copy())
    ct_npz = np.load(CACHE_DIR / "order9_clean_tape_subcent.npz", mmap_mode="r")
    tc_b0 = {**dec_b0, "sv": np.asarray(ct_npz["sv_clean"][ev : ev + ne], np.float64), "bv": np.asarray(ct_npz["bv_clean"][ev : ev + ne], np.float64)}

    res = {"ablation": {}, "configs": {}, "gates": {}}
    b0 = _run_suite_polish("B0_Ref_O10_or_W3A", dec_b0, raw_b0, tc_b0, sh6_b0, o6_b0, o7_b0, bc_b0, cfg17_b0, o11_base)
    res["ablation"]["B0_Ref"] = b0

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
        ok = (
            (m["b1_storm_7d_dec"]["ret"] >= b0["b1_storm_7d_dec"]["ret"] - 0.12)
            and (m["b1_storm_7d_dec"]["dd"] <= max(3.25, b0["b1_storm_7d_dec"]["dd"] + 0.15))
            and (m["b1_storm_7d_tclean"]["ret"] >= b0["b1_storm_7d_tclean"]["ret"] - 0.15)
            and (m["b2_calm_48h_dec"]["ret"] >= b0["b2_calm_48h_dec"]["ret"] - 0.12)
            and (m["bull_pure_72h_dec"]["ret"] >= b0["bull_pure_72h_dec"]["ret"] - 0.20)
            and (m["bull_pure_3k_dec"]["ret"] >= b0["bull_pure_3k_dec"]["ret"] - 0.20)
            and (m["dev_7d_3k_dec"]["ret"] >= b0["dev_7d_3k_dec"]["ret"] - 0.10)
            and (_agg(m) > _agg(b0) + 0.15)
        )
        if "b3_fresh_dec" in m:
            ok = ok and (m["b3_fresh_dec"]["ret"] >= b0["b3_fresh_dec"]["ret"] - 0.10) and (m["b3_fresh_tclean"]["ret"] >= b0["b3_fresh_tclean"]["ret"] - 0.12)
        return bool(ok), round(_agg(m) - _agg(b0), 3)

    # --- P1: Calm o7_cfg26 local polish (indices 3,4,7,11,12,13,14,15,20,25) ---
    print("\n=== [3B-1] LOCAL CALM o7_cfg26 POLISH ===", flush=True)
    p1_idx = [3, 4, 7, 11, 12, 13, 14, 15, 20, 25]
    p1_init = o7_b0[p1_idx].copy()
    p1_lo = np.maximum(np.array([0.05, 0.15, 1.2, 0.015, 10.0, 18.0, 1.2, 0.70, 0.45, 0.0]), p1_init * 0.78)
    p1_hi = np.minimum(np.array([0.50, 0.65, 3.2, 0.045, 38.0, 55.0, 2.6, 1.10, 0.92, 0.006]), np.maximum(p1_init * 1.22, p1_lo + 1e-4))
    def _unp1(v):
        o7 = o7_b0.copy(); o7[p1_idx] = v
        return sh6_b0, o6_b0, o7, bc_b0, cfg17_b0, o11_base
    v_p1 = _cem_subvec("P1_CalmPolish", dec_b0, b0, p1_init, p1_lo, p1_hi, _unp1, gens=22, pop_n=36, seed=701)
    m_p1 = _run_suite_polish("P1_CalmPolish", dec_b0, raw_b0, tc_b0, *_unp1(v_p1))
    ok1, d1 = _passes(m_p1); res["ablation"]["P1_CalmPolish"] = m_p1; res["gates"]["P1_CalmPolish"] = {"ok": ok1, "agg_delta": d1}; res["configs"]["P1_o7"] = [round(float(x), 5) for x in _unp1(v_p1)[2]]

    # --- P2: Bull bull_cfg10 local polish (indices 2..8) ---
    print("\n=== [3B-2] LOCAL BULL bull_cfg10 POLISH ===", flush=True)
    p2_idx = [2, 3, 4, 5, 6, 7, 8]
    p2_init = bc_b0[p2_idx].copy()
    p2_lo = np.maximum(np.array([0.12, 0.85, 0.15, 0.22, 0.25, 0.45, 0.25]), p2_init * 0.78)
    p2_hi = np.minimum(np.array([0.45, 1.45, 0.60, 0.60, 0.65, 0.90, 0.68]), p2_init * 1.22)
    def _unp2(v):
        bc = bc_b0.copy(); bc[p2_idx] = v
        return sh6_b0, o6_b0, o7_b0, bc, cfg17_b0, o11_base
    v_p2 = _cem_subvec("P2_BullPolish", dec_b0, b0, p2_init, p2_lo, p2_hi, _unp2, gens=22, pop_n=36, seed=702)
    m_p2 = _run_suite_polish("P2_BullPolish", dec_b0, raw_b0, tc_b0, *_unp2(v_p2))
    ok2, d2 = _passes(m_p2); res["ablation"]["P2_BullPolish"] = m_p2; res["gates"]["P2_BullPolish"] = {"ok": ok2, "agg_delta": d2}; res["configs"]["P2_bull"] = [round(float(x), 5) for x in _unp2(v_p2)[3]]

    # --- P3: Shares[0..5] allocation polish ---
    print("\n=== [3B-3] SHARES[0..5] CAPITAL POLISH ===", flush=True)
    p3_init = sh6_b0.copy()
    p3_lo = np.maximum(0.06, p3_init * 0.72)
    p3_hi = np.minimum(0.45, p3_init * 1.28)
    def _unp3(v):
        s = np.maximum(0.05, v); s = s / s.sum()
        return s, o6_b0, o7_b0, bc_b0, cfg17_b0, o11_base
    v_p3 = _cem_subvec("P3_SharesPolish", dec_b0, b0, p3_init, p3_lo, p3_hi, _unp3, gens=22, pop_n=36, seed=703)
    m_p3 = _run_suite_polish("P3_SharesPolish", dec_b0, raw_b0, tc_b0, *_unp3(v_p3))
    ok3, d3 = _passes(m_p3); res["ablation"]["P3_SharesPolish"] = m_p3; res["gates"]["P3_SharesPolish"] = {"ok": ok3, "agg_delta": d3}; res["configs"]["P3_shares"] = [round(float(x), 5) for x in _unp3(v_p3)[0]]

    # --- 3C: Variance/Logit-Matched F2_RegXGB16 & F3_Stack Check ---
    print("\n=== [3C] VARIANCE/LOGIT-MATCHED FORECASTER CHECK ===", flush=True)
    f2_reg = np.asarray(np.load(CACHE_DIR / "order11_f2_regxgb16_dec.npz", mmap_mode="r")["preds"][:ne], np.float64)
    f1_tau7 = np.asarray(np.load(CACHE_DIR / "order11_f1_tau7_d10_dec.npz", mmap_mode="r")["preds"][:ne], np.float64)
    f2_mlp = np.asarray(np.load(CACHE_DIR / "order11_resmlp16_dec.npz", mmap_mode="r")["preds"][:ne], np.float64)

    fc_data = json.loads(FC_JSON.read_text()) if FC_JSON.exists() else None
    M_list = [fast16, dx_dec, nn_dec, f1_tau7, f2_reg, f2_mlp]
    names_m = ["fast_xgb", "deep_xgb", "swiglu16", "recency_tau7", "reg_xgb16", "resmlp16"]

    def _logit_match(m_cand: np.ndarray) -> np.ndarray:
        out = m_cand.copy()
        dev_i = np.arange(0, 12 * DAY_SEC, 4)
        for k in range(3):
            m0, s0 = m16_b0[dev_i, k].mean(), max(1e-6, m16_b0[dev_i, k].std())
            m1, s1 = m_cand[dev_i, k].mean(), max(1e-6, m_cand[dev_i, k].std())
            out[:, k] = (m_cand[:, k] - m1) * (s0 / s1) + m0
        for k in range(3, 16):
            p0 = np.clip(m16_b0[dev_i, k], 1e-5, 1.0 - 1e-5)
            p1 = np.clip(m_cand[dev_i, k], 1e-5, 1.0 - 1e-5)
            l0 = np.log(p0 / (1.0 - p0))
            l1 = np.log(p1 / (1.0 - p1))
            pall = np.clip(m_cand[:, k], 1e-5, 1.0 - 1e-5)
            lall = np.log(pall / (1.0 - pall))
            l_match = (lall - l1.mean()) * (l0.std() / max(1e-6, l1.std())) + l0.mean()
            out[:, k] = 1.0 / (1.0 + np.exp(-np.clip(l_match, -25.0, 25.0)))
        return out

    m16_reg_mix = 0.45 * fast16 + 0.20 * dx_dec + 0.20 * f2_reg + 0.15 * nn_dec
    for tag_m, raw_m in [("3C_RegXGB16_Matched", m16_reg_mix)]:
        m_matched = _logit_match(raw_m)
        pr_m = dec["pr"].copy()
        for k, ci in enumerate(T16_TO_38):
            pr_m[:, ci] = m_matched[:, k]
        dm = _add_blend_macro(dec, pr_m)
        tcm = {**dm, "sv": tc_b0["sv"], "bv": tc_b0["bv"]}
        mm = _run_suite_polish(tag_m, dm, raw_b0, tcm, sh6_b0, o6_b0, o7_b0, bc_b0, cfg17_b0, o11_base)
        ok_m, d_m = _passes(mm)
        res["ablation"][tag_m] = mm; res["gates"][tag_m] = {"ok": ok_m, "agg_delta": d_m}

    if fc_data is not None:
        m16_stack = np.zeros_like(m16_b0)
        for k, (_, ch_info) in enumerate(fc_data["oos_channel_losses"].items()):
            for j, nm_j in enumerate(names_m):
                m16_stack[:, k] += float(ch_info["weights"][nm_j]) * M_list[j][:, k]
        m_matched_st = _logit_match(m16_stack)
        pr_s = dec["pr"].copy()
        for k, ci in enumerate(T16_TO_38):
            pr_s[:, ci] = m_matched_st[:, k]
        ds = _add_blend_macro(dec, pr_s)
        tcs = {**ds, "sv": tc_b0["sv"], "bv": tc_b0["bv"]}
        ms = _run_suite_polish("3C_Stack_Matched", ds, raw_b0, tcs, sh6_b0, o6_b0, o7_b0, bc_b0, cfg17_b0, o11_base)
        ok_s, d_s = _passes(ms)
        res["ablation"]["3C_Stack_Matched"] = ms; res["gates"]["3C_Stack_Matched"] = {"ok": ok_s, "agg_delta": d_s}

    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[Order-11 Deep Polish DONE {(time.perf_counter()-t0)/60:.1f}m] -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
