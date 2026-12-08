#!/usr/bin/env python3
"""Order-12 Anti-Pennying & Iceberg-lite V0 Research (1Hz DEC / TC / RAW, 18 CPU)."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import json, os, sys, time
from pathlib import Path
import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from _tools.order4_physical_forecaster import CACHE_DIR, DAY_SEC
from _tools.run_order11_forecaster_research import load_rolling_world
from _tools.sim_order9_sovereign import DR6, HB6, O4_PV, T16_TO_38, TP6, VC6, _add_blend_macro, _fmt
from _tools.sim_order11_apex import DEFAULT_O11_CFG12, DEFAULT_O12_CFG10, sim_order11_apex

PASSPORT_PATH = BASE_DIR / "models" / "prl" / "order4_forecaster" / "order4_champion_passport.json"
OUT_JSON = BASE_DIR / "logs" / "order11_apex" / "order12_antipenny_results.json"


def _ev(src, a, b, bud, sh6, o6c, o7c, bc, c17, o12c, fee=0.0010):
    return sim_order11_apex(
        src["b1"][a:b], src["a1"][a:b], src["bq1"][a:b], src["aq1"][a:b], src["sv"][a:b], src["bv"][a:b],
        src["obs"][a:b], src["l5"][a:b], src["rng1h"][a:b], src["rng6h"][a:b], src["cr2h"][a:b], src["cr6h"][a:b],
        src["ret2h"][a:b], src["pmp30m"][a:b], src["pr"][a:b], bud,
        sh6, DR6, TP6, VC6, HB6, O4_PV, o6c, o7c, bc, 1, 0, 0, 1, c17, DEFAULT_O11_CFG12, fee, 0.0001, o12c,
    )


def _eval_dev(dec_w, raw_w, sh6, o6c, o7c, bc, c17, o12c):
    tasks = [
        ("bull_963_dec", dec_w, 0, 3 * DAY_SEC, 962.80),
        ("bull_3k_dec", dec_w, 0, 3 * DAY_SEC, 3000.0),
        ("dev_963_dec", dec_w, 5 * DAY_SEC, 12 * DAY_SEC, 962.80),
        ("dev_3k_dec", dec_w, 5 * DAY_SEC, 12 * DAY_SEC, 3000.0),
        ("bull_963_raw", raw_w, 0, 3 * DAY_SEC, 962.80),
        ("dev_963_raw", raw_w, 5 * DAY_SEC, 12 * DAY_SEC, 962.80),
        ("dev_3k_raw", raw_w, 5 * DAY_SEC, 12 * DAY_SEC, 3000.0),
    ]
    res = {}
    for k, w, a, b, bud in tasks:
        r = _ev(w, a, b, bud, sh6, o6c, o7c, bc, c17, o12c)
        res[k] = {"ret": float(r[5]), "dd": float(r[6]), "fills": int(r[8]), "cnl": int(r[9]), "cal": float(r[4])}
    sc = (
        res["bull_963_dec"]["ret"] + res["bull_3k_dec"]["ret"]
        + res["dev_963_dec"]["ret"] + res["dev_3k_dec"]["ret"]
        + 1.3 * (res["bull_963_raw"]["ret"] + res["dev_963_raw"]["ret"] + res["dev_3k_raw"]["ret"])
        - 0.35 * max(0.0, res["dev_963_raw"]["dd"] - 3.5)
    )
    return sc, res

def _full_blind_gate(nm, dec_w, tc_w, raw_w, sh6, o6c, o7c, bc, c17, o12c):
    ne = dec_w["ne"]
    wins = [("bull_72h", 0, 3 * DAY_SEC), ("dev_7d", 5 * DAY_SEC, 12 * DAY_SEC),
            ("storm_7d", 12 * DAY_SEC, 19 * DAY_SEC), ("calm_48h", 19 * DAY_SEC, 21 * DAY_SEC)]
    if ne > 21 * DAY_SEC + 3600:
        wins.append(("fresh_20h", 21 * DAY_SEC, ne))
    buds = [962.80, 1159.0, 3000.0, 5000.0]
    jobs = []
    for w_nm, w_d in (("dec", dec_w), ("tc", tc_w), ("raw", raw_w)):
        for wn, a, b in wins:
            for bud in buds:
                jobs.append((f"{wn}_{w_nm}_{int(bud)}", w_d, a, b, bud, 0.0010, 1.0))
    jobs.append(("storm_raw_fee12_963", raw_w, 12 * DAY_SEC, 19 * DAY_SEC, 962.80, 0.0012, 1.0))
    jobs.append(("bull_dec_q125_963", dec_w, 0, 3 * DAY_SEC, 962.80, 0.0010, 1.25))

    out = {}
    with ThreadPoolExecutor(max_workers=18) as ex:
        futs = []
        for k, wd, a, b, bud, fee, qm in jobs:
            src = dict(wd)
            if qm > 1.01:
                src["bq1"] = wd["bq1"] * qm
                src["aq1"] = wd["aq1"] * qm
            futs.append((k, ex.submit(_ev, src, a, b, bud, sh6, o6c, o7c, bc, c17, o12c, fee)))
        for k, f in futs:
            r = f.result()
            out[k] = {"ret": round(float(r[5]), 3), "dd": round(float(r[6]), 3), "kpd": round(float(r[0]), 2),
                      "fills": int(r[8]), "cnl": int(r[9]), "turn": round(float(r[7]), 0)}
    return out

def main() -> None:
    t0 = time.perf_counter()
    pp = json.loads(PASSPORT_PATH.read_text(encoding="utf-8"))["config"]
    sh6 = np.array(pp["shares"], dtype=np.float64)
    o6c = np.array(pp["o6_cfg26"], dtype=np.float64)
    o7c = np.array(pp["o7_cfg26"], dtype=np.float64)
    bc = np.array(pp["bull_cfg10"], dtype=np.float64)
    c17 = np.array(pp["apex_cfg17"], dtype=np.float64)

    print("⏳ Загрузка 3 миров (DEC / TAPE_CLEAN / RAW) с 38D TeacherBlend...", flush=True)
    dec0 = load_rolling_world("dec")
    raw0 = load_rolling_world("raw")
    ne, ev = dec0["ne"], dec0["ev"]
    dx_dec = np.asarray(np.load(CACHE_DIR / "order11_deepxgb16_rolling_dec.npz", mmap_mode="r")["preds"][:ne], np.float64)
    nn_dec = np.asarray(np.load(CACHE_DIR / "order11_neural16_rolling_dec.npz", mmap_mode="r")["preds"][:ne], np.float64)
    pr_d = dec0["pr"].copy()
    m16 = 0.55 * dec0["pr"][:, list(T16_TO_38)] + 0.25 * dx_dec + 0.20 * nn_dec
    for k, ci in enumerate(T16_TO_38):
        pr_d[:, ci] = m16[:, k]
    dec_w = _add_blend_macro(dec0, pr_d)
    raw_w = _add_blend_macro(raw0, raw0["pr"].copy())
    ct_npz = np.load(CACHE_DIR / "order9_clean_tape_subcent.npz", mmap_mode="r")
    tc_w = {**dec_w, "sv": np.asarray(ct_npz["sv_clean"][ev : ev + ne], np.float64), "bv": np.asarray(ct_npz["bv_clean"][ev : ev + ne], np.float64)}

    cands = [("BASE_O11", np.zeros(10, dtype=np.float64))]
    for m_ib in (1.0, 2.0):
        for cu in (60.0, 90.0, 140.0):
            cands.append((f"H1_ib{int(m_ib)}_u{int(cu)}", np.array([m_ib, cu, 0.25, 0, 18, 0, 20, 3, 0, 220], dtype=np.float64)))
    for d_th in (12.0, 20.0, 35.0):
        cands.append((f"H2_dust{int(d_th)}", np.array([0, 85, 0.25, 1.0, d_th, 1.0, d_th + 5.0, 3.0, 0, 220], dtype=np.float64)))
        cands.append((f"H2_chase_only{int(d_th)}", np.array([0, 85, 0.25, 0.0, d_th, 1.0, d_th, 3.0, 0, 220], dtype=np.float64)))
    cands.append(("H2_nb_dust25", np.array([0, 85, 0.25, 2.0, 25.0, 0.0, 20.0, 3.0, 0, 220], dtype=np.float64)))
    cands.append(("H2_nb_dust35", np.array([0, 85, 0.25, 2.0, 35.0, 0.0, 20.0, 3.0, 0, 220], dtype=np.float64)))
    for hq in (120.0, 220.0, 350.0):
        cands.append((f"H3_2tick_q{int(hq)}", np.array([0, 85, 0.25, 0, 18, 0, 20, 3, 1.0, hq], dtype=np.float64)))
    for m_ib in (1.0, 2.0):
        for cu in (80.0, 120.0):
            cands.append((f"H4_comb_ib{int(m_ib)}_u{int(cu)}", np.array([m_ib, cu, 0.25, 1.0, 18.0, 1.0, 20.0, 3.0, 1.0, 220.0], dtype=np.float64)))

    print(f"🚀 Dev-калибровка {len(cands)} конфигураций на 18 CPU...", flush=True)
    with ThreadPoolExecutor(max_workers=18) as ex:
        futs = [(nm, cfg, ex.submit(_eval_dev, dec_w, raw_w, sh6, o6c, o7c, bc, c17, cfg)) for nm, cfg in cands]
        dev_res = []
        for nm, cfg, f in futs:
            sc, r = f.result()
            dev_res.append((sc, nm, cfg, r))
    dev_res.sort(key=lambda x: x[0], reverse=True)
    for sc, nm, _, r in dev_res[:10]:
        print(f"  [{nm:20s}] sc={sc:6.2f} | BullD={r['bull_963_dec']['ret']:+5.2f}% DevD={r['dev_963_dec']['ret']:+5.2f}% | "
              f"BullR={r['bull_963_raw']['ret']:+5.2f}% DevR={r['dev_963_raw']['ret']:+5.2f}% (DD={r['dev_963_raw']['dd']:.2f}%) Dev3kR={r['dev_3k_raw']['ret']:+5.2f}%", flush=True)

    pick = [("BASE_O11", np.zeros(10, dtype=np.float64))]
    for fam in ("H2_nb", "H2_dust", "H1_ib2", "H3_", "H4_"):
        for sc, nm, cfg, _ in dev_res:
            if nm.startswith(fam):
                pick.append((nm, cfg))
                break

    blind = {}
    print("\n🏁 СЛЕПОЙ ЭКЗАМЕН 5x3x4 (DEC / TC / RAW)...", flush=True)
    for nm, cfg in pick:
        b_out = _full_blind_gate(nm, dec_w, tc_w, raw_w, sh6, o6c, o7c, bc, c17, cfg)
        blind[nm] = {"o12_cfg10": cfg.tolist(), "metrics": b_out}
        s_d = b_out["storm_7d_dec_962"]["ret"]; s_t = b_out["storm_7d_tc_962"]["ret"]; s_r = b_out["storm_7d_raw_962"]["ret"]
        c_d = b_out["calm_48h_dec_962"]["ret"]; c_r = b_out["calm_48h_raw_962"]["ret"]
        f_d = b_out.get("fresh_20h_dec_962", {}).get("ret", 0.0); f_r = b_out.get("fresh_20h_raw_962", {}).get("ret", 0.0)
        s3_d = b_out["storm_7d_dec_3000"]["ret"]; s3_r = b_out["storm_7d_raw_3000"]["ret"]
        print(f"  ★ {nm:20s} | Stm D/TC/R={s_d:+5.2f}/{s_t:+5.2f}/{s_r:+5.2f}% | Stm3k D/R={s3_d:+5.2f}/{s3_r:+5.2f}% | Clm D/R={c_d:+5.2f}/{c_r:+5.2f}% | Frsh D/R={f_d:+5.2f}/{f_r:+5.2f}%", flush=True)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({"blind": blind, "elapsed_s": round(time.perf_counter() - t0, 1)}, indent=2), encoding="utf-8")
    print(f"✅ Сохранено в {OUT_JSON} за {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
