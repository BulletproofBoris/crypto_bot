#!/usr/bin/env python3
"""
_tools/run_order9_sovereign_research.py
================================================================================
Этап 3 Order-9 Sovereign: Проверка каждого улучшения через Strict Non-Degradation Gate
на 21-дневном полигоне, 4 бюджетах ($963..$5000) и 3 мирах (DEC, RAW, TAPE_CLEAN):
  - H1: CausalTCN16 (64s x 24ch) QuadBlend (w=0.10, w=0.15)
  - H2: Soft Regime Interpolation
  - H3: Dynamic V2 -> V0 Liquidity Pooling (35%)
  - H4: Smart Ask Queue-Lock + Large-Lot Undercut
================================================================================
"""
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
    sim_order9_sovereign,
)

OUT_JSON = Path("logs/kpd9h/order9_sovereign_research_results.json")
PASSPORT_JSON = Path("models/prl/order4_forecaster/order4_champion_passport.json")


def _eval9(d, s, e, bud, o7_cfg26, bull_cfg, en_soft, en_pool, pool_frac, en_ask):
    return sim_order9_sovereign(
        d["b1"][s:e], d["a1"][s:e], d["bq1"][s:e], d["aq1"][s:e], d["sv"][s:e], d["bv"][s:e],
        d["obs"][s:e], d["l5"][s:e], d["rng1h"][s:e], d["rng6h"][s:e], d["cr2h"][s:e], d["cr6h"][s:e],
        d["ret2h"][s:e], d["pmp30m"][s:e], d["pr"][s:e], bud,
        SH6, DR6, TP6, VC6, HB6, O4_PV, BASE_O6_CFG, o7_cfg26, bull_cfg,
        en_soft, en_pool, pool_frac, en_ask,
    )


def _run_suite(nm, d_dec, d_raw, d_tclean, o7c, bc, en_soft, en_pool, pool_frac, en_ask):
    wins = [
        ("bull_pure_72h_dec", d_dec, 0, 3 * DAY_SEC, 962.80),
        ("bull_pd_96h_dec", d_dec, 0, 4 * DAY_SEC, 962.80),
        ("dev_7d_dec", d_dec, 5 * DAY_SEC, 12 * DAY_SEC, 962.80),
        ("b1_storm_7d_dec", d_dec, 12 * DAY_SEC, 19 * DAY_SEC, 962.80),
        ("b2_calm_48h_dec", d_dec, 19 * DAY_SEC, 21 * DAY_SEC, 962.80),
        ("b1_storm_3k_dec", d_dec, 12 * DAY_SEC, 19 * DAY_SEC, 3000.0),
        ("b2_calm_3k_dec", d_dec, 19 * DAY_SEC, 21 * DAY_SEC, 3000.0),
        ("b1_storm_7d_raw", d_raw, 12 * DAY_SEC, 19 * DAY_SEC, 962.80),
        ("b2_calm_48h_raw", d_raw, 19 * DAY_SEC, 21 * DAY_SEC, 962.80),
        ("b1_storm_7d_tclean", d_tclean, 12 * DAY_SEC, 19 * DAY_SEC, 962.80),
        ("b2_calm_48h_tclean", d_tclean, 19 * DAY_SEC, 21 * DAY_SEC, 962.80),
    ]
    out = {}
    with ThreadPoolExecutor(max_workers=11) as ex:
        futs = {k: ex.submit(_eval9, src, a, b, bd, o7c, bc, en_soft, en_pool, pool_frac, en_ask) for k, src, a, b, bd in wins}
        for k, f in futs.items():
            out[k] = _fmt(f.result())
    print(
        f"  [{nm:24s}] Bull={out['bull_pure_72h_dec']['ret']:+6.2f}% | Storm={out['b1_storm_7d_dec']['ret']:+6.2f}% (DD={out['b1_storm_7d_dec']['dd']:.2f}%) | "
        f"Calm={out['b2_calm_48h_dec']['ret']:+5.2f}% | Storm3k={out['b1_storm_3k_dec']['ret']:+5.2f}% | TClean_St={out['b1_storm_7d_tclean']['ret']:+6.2f}%",
        flush=True,
    )
    return out


def main():
    t0 = time.perf_counter()
    if PASSPORT_JSON.exists():
        p_cfg = json.loads(PASSPORT_JSON.read_text()).get("config", {})
        o7_vec26 = np.array(p_cfg.get("o7_cfg26", O7_CALM_CFG), np.float64)
    else:
        o7_vec26 = O7_CALM_CFG.copy()
    dec, raw = _load_world("dec"), _load_world("raw")
    dx = np.asarray(np.load(CACHE_DIR / "order8_deepxgb16_21d_dec.npz", mmap_mode="r")["preds"], np.float64)
    nn = np.asarray(np.load(CACHE_DIR / "order8_neural16_21d_dec.npz", mmap_mode="r")["preds"], np.float64)
    tcn = np.asarray(np.load(CACHE_DIR / "order9_tcn16_21d_dec.npz", mmap_mode="r")["preds"], np.float64)

    def _make_blend(w_tcn: float) -> dict:
        pr = dec["pr"].copy()
        w_f = 0.55 - w_tcn
        for k, ci in enumerate(T16_TO_38):
            pr[:, ci] = w_f * dec["pr"][:, ci] + 0.25 * dx[:, k] + 0.20 * nn[:, k] + w_tcn * tcn[:, k]
        return _add_blend_macro(dec, pr)

    dec_b0 = _make_blend(0.0)
    dec_t10 = _make_blend(0.10)
    dec_t15 = _make_blend(0.15)

    ct_npz = np.load(CACHE_DIR / "order9_clean_tape_subcent.npz", mmap_mode="r")
    wf = np.load(CACHE_DIR / "order8_wf21d_dec.npz", mmap_mode="r")
    ev = int(wf["eval_start_rel"]); ne = len(wf["preds"])
    tclean_b0 = {
        **dec_b0,
        "sv": np.asarray(ct_npz["sv_clean"][ev : ev + ne], dtype=np.float64),
        "bv": np.asarray(ct_npz["bv_clean"][ev : ev + ne], dtype=np.float64),
    }
    tclean_t10 = {**dec_t10, "sv": tclean_b0["sv"], "bv": tclean_b0["bv"]}
    tclean_t15 = {**dec_t15, "sv": tclean_b0["sv"], "bv": tclean_b0["bv"]}

    res = {"ablation": {}, "gates": {}, "final_pareto": {}}
    b0 = _run_suite("B0_Order8_Trinity", dec_b0, raw, tclean_b0, o7_vec26, BULL_SEED, 0, 0, 0.0, 0)
    h1a = _run_suite("H1a_TCN_w10", dec_t10, raw, tclean_t10, o7_vec26, BULL_SEED, 0, 0, 0.0, 0)
    h1b = _run_suite("H1b_TCN_w15", dec_t15, raw, tclean_t15, o7_vec26, BULL_SEED, 0, 0, 0.0, 0)
    h2 = _run_suite("H2_SoftRegime", dec_b0, raw, tclean_b0, o7_vec26, BULL_SEED, 1, 0, 0.0, 0)
    h3 = _run_suite("H3_VaultPool_35", dec_b0, raw, tclean_b0, o7_vec26, BULL_SEED, 0, 1, 0.35, 0)
    h4 = _run_suite("H4_SmartAsk", dec_b0, raw, tclean_b0, o7_vec26, BULL_SEED, 0, 0, 0.0, 1)

    res["ablation"] = {"B0_Order8_Trinity": b0, "H1a_TCN_w10": h1a, "H1b_TCN_w15": h1b, "H2_SoftRegime": h2, "H3_VaultPool_35": h3, "H4_SmartAsk": h4}

    def _agg(m):
        return (
            m["dev_7d_dec"]["ret"] + m["b1_storm_7d_dec"]["ret"] + 2.0 * m["b2_calm_48h_dec"]["ret"]
            + 0.3 * m["bull_pure_72h_dec"]["ret"] + m["b1_storm_3k_dec"]["ret"] + m["b2_calm_3k_dec"]["ret"]
            + 0.5 * m["b1_storm_7d_tclean"]["ret"] + m["b2_calm_48h_tclean"]["ret"]
        )

    def _passes(m):
        storm_ok = (m["b1_storm_7d_dec"]["ret"] >= b0["b1_storm_7d_dec"]["ret"] - 0.15) and (m["b1_storm_7d_dec"]["dd"] <= max(3.25, b0["b1_storm_7d_dec"]["dd"] + 0.15))
        tclean_ok = (m["b1_storm_7d_tclean"]["ret"] >= b0["b1_storm_7d_tclean"]["ret"] - 0.25)
        gain_ok = _agg(m) > _agg(b0) + 0.05
        return bool(storm_ok and tclean_ok and gain_ok), {"storm_ok": storm_ok, "tclean_ok": tclean_ok, "agg_delta": round(_agg(m) - _agg(b0), 3)}

    p_1a, g_1a = _passes(h1a); p_1b, g_1b = _passes(h1b)
    w_tcn_win = (0.15 if (p_1b and _agg(h1b) >= _agg(h1a)) else (0.10 if p_1a else 0.0))
    p_h2, g_h2 = _passes(h2)
    p_h3, g_h3 = _passes(h3)
    p_h4, g_h4 = _passes(h4)
    res["gates"] = {"TCN_w10": g_1a, "TCN_w15": g_1b, "SoftRegime": g_h2, "VaultPool_35": g_h3, "SmartAsk": g_h4, "selected": {"tcn_w": w_tcn_win, "en_soft": int(p_h2), "en_pool": int(p_h3), "en_ask": int(p_h4)}}
    print("  [GATES]", json.dumps(res["gates"]["selected"]), flush=True)

    dec_fin = _make_blend(w_tcn_win)
    tclean_fin = {**dec_fin, "sv": tclean_b0["sv"], "bv": tclean_b0["bv"]}
    o9_fin = _run_suite("Order9_Sovereign_v1", dec_fin, raw, tclean_fin, o7_vec26, BULL_SEED, int(p_h2), int(p_h3), 0.35, int(p_h4))
    res["ablation"]["Order9_Sovereign_v1"] = o9_fin

    # Full 4-budget check across DEC, RAW, TAPE_CLEAN for B0 vs Order9_Sovereign_v1
    for nm, d_dec_s, d_tc_s, es, ep, pf, ea in (
        ("B0_Order8_Trinity", dec_b0, tclean_b0, 0, 0, 0.0, 0),
        ("Order9_Sovereign_v1", dec_fin, tclean_fin, int(p_h2), int(p_h3), 0.35, int(p_h4)),
    ):
        res["final_pareto"][nm] = {}
        for rn, src, a, b in (
            ("bull_pure_72h_dec", d_dec_s, 0, 3 * DAY_SEC), ("bull_pd_96h_dec", d_dec_s, 0, 4 * DAY_SEC),
            ("dev_7d_dec", d_dec_s, 5 * DAY_SEC, 12 * DAY_SEC),
            ("b1_storm_7d_dec", d_dec_s, 12 * DAY_SEC, 19 * DAY_SEC), ("b2_calm_48h_dec", d_dec_s, 19 * DAY_SEC, 21 * DAY_SEC),
            ("b1_storm_7d_raw", raw, 12 * DAY_SEC, 19 * DAY_SEC), ("b2_calm_48h_raw", raw, 19 * DAY_SEC, 21 * DAY_SEC),
            ("b1_storm_7d_tclean", d_tc_s, 12 * DAY_SEC, 19 * DAY_SEC), ("b2_calm_48h_tclean", d_tc_s, 19 * DAY_SEC, 21 * DAY_SEC),
        ):
            res["final_pareto"][nm][rn] = {str(int(round(bd))): _fmt(_eval9(src, a, b, bd, o7_vec26, BULL_SEED, es, ep, pf, ea)) for bd in (962.80, 1158.8, 3000.0, 5000.0)}

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"[Order-9 Research DONE {(time.perf_counter()-t0)/60:.1f}m]", flush=True)


if __name__ == "__main__":
    main()
