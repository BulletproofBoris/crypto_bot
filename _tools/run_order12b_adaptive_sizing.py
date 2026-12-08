#!/usr/bin/env python3
"""Order-12B Adaptive Liquidity Sizing 62-cell Gate (DEC / TC / RAW x 4 budgets)."""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from _tools.order4_physical_forecaster import CACHE_DIR
from _tools.run_order11_forecaster_research import load_rolling_world
from _tools.sim_order9_sovereign import T16_TO_38, _add_blend_macro
from _tools.sim_order11_apex import DEFAULT_O12_CFG10, sim_order11_apex
from _tools.sim_order9_sovereign import DR6, HB6, O4_PV, TP6, VC6
from _tools.run_order12_antipenny_research import _full_blind_gate

PASSPORT_PATH = BASE_DIR / "models" / "prl" / "order4_forecaster" / "order4_champion_passport.json"
OUT_JSON = BASE_DIR / "logs" / "order11_apex" / "order12b_sizing_results.json"


def main() -> None:
    t0 = time.perf_counter()
    pp = json.loads(PASSPORT_PATH.read_text(encoding="utf-8"))["config"]
    sh6 = np.array(pp["shares"], dtype=np.float64)
    o6c, o7c = np.array(pp["o6_cfg26"], dtype=np.float64), np.array(pp["o7_cfg26"], dtype=np.float64)
    bc, c17 = np.array(pp["bull_cfg10"], dtype=np.float64), np.array(pp["apex_cfg17"], dtype=np.float64)

    dec0, raw0 = load_rolling_world("dec"), load_rolling_world("raw")
    ne, ev = dec0["ne"], dec0["ev"]
    dx_dec = np.asarray(np.load(CACHE_DIR / "order11_deepxgb16_rolling_dec.npz", mmap_mode="r")["preds"][:ne], np.float64)
    nn_dec = np.asarray(np.load(CACHE_DIR / "order11_neural16_rolling_dec.npz", mmap_mode="r")["preds"][:ne], np.float64)
    pr_d = dec0["pr"].copy()
    m16 = 0.55 * dec0["pr"][:, list(T16_TO_38)] + 0.25 * dx_dec + 0.20 * nn_dec
    for k, ci in enumerate(T16_TO_38): pr_d[:, ci] = m16[:, k]
    dec_w, raw_w = _add_blend_macro(dec0, pr_d), _add_blend_macro(raw0, raw0["pr"].copy())
    ct_npz = np.load(CACHE_DIR / "order9_clean_tape_subcent.npz", mmap_mode="r")
    tc_w = {**dec_w, "sv": np.asarray(ct_npz["sv_clean"][ev : ev + ne], np.float64), "bv": np.asarray(ct_npz["bv_clean"][ev : ev + ne], np.float64)}
    import _tools.run_order12_antipenny_research as r12
    cands = [("BASE_O11", [0.0]*12), ("S2_LiqCap_All", [0,0.9,0.9,0.9,8.3,0,0.8,0.5,0.4, 1.0, 0.85, 0.35]),
             ("S2_LiqCap_NonBull", [0,0.9,0.9,0.9,8.3,0,0.8,0.5,0.4, 2.0, 0.85, 0.35]),
             ("S2_LiqCap_Soft", [0,0.9,0.9,0.9,8.3,0,0.8,0.5,0.4, 2.0, 1.15, 0.35])]
    out = {}
    for nm, o11v in cands:
        o11a = np.array(o11v, dtype=np.float64)
        r12.DEFAULT_O11_CFG12 = o11a
        m = _full_blind_gate(nm, dec_w, tc_w, raw_w, sh6, o6c, o7c, bc, c17, np.zeros(10, dtype=np.float64))
        out[nm] = {"o11_cfg12": o11v, "metrics": m}
        b = out["BASE_O11"]["metrics"]
        diffs = [round(m[k]["ret"] - b[k]["ret"], 3) for k in b]
        w, l = sum(1 for x in diffs if x > 0.001), sum(1 for x in diffs if x < -0.05)
        print(f"  ★ {nm:18s} | wins={w:2d} losses(<-0.05%)={l:2d} | Stm3k R={m['storm_7d_raw_3000']['ret']:+5.2f}% Stm5k R={m['storm_7d_raw_5000']['ret']:+5.2f}% | Bull5k D={m['bull_72h_dec_5000']['ret']:+5.2f}%", flush=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"✅ Завершено за {time.perf_counter()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
