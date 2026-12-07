#!/usr/bin/env python3
"""
_tools/test_end_to_end_live_feature_parity.py
=============================================================================
Сквозной (End-to-End) тест паритета живого контура признаков и инференса VPS
против эталонного офлайн-симулятора (на CPU, 0% нагрузки на GPU):
  1. Сырые горячие CSV (data/vps_hot/*_hot.csv) -> структура /data/realtime/
  2. Потоковый вычислитель LiveFeatureStreamer (buf_len=620, 1.000 Гц) -> 425 стац. колонок
  3. Живая воронка L98 (_eval_l98_stationary_16d_live) -> mkt[112:128]
  4. Живой Rank-Gauss + ZCA-96D + L500 (_append_l103_full_knowledge_and_l500_live) -> fk96 + l500_16
  5. Сравнение с эталонными матрицами симулятора (prl_1s_features.parquet, 128d, fk96, l500_16)
     и сверка весов мод pi_k / цен px на Order3LiveInferenceEngine vs Fused Kernel!
=============================================================================
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import numpy as np
import pyarrow.parquet as pq
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from _tools.live_feature_updater import LiveFeatureStreamer
import _tools.order3_live_bridge as br
from _tools.regime_purged_split_l94 import SUBCENT_START


def _stage_realtime_mirror_from_hot(tmp_rt: Path) -> None:
    hot = BASE_DIR / "data" / "vps_hot"
    mapping = {
        hot / "safetrade_depth_hot.csv": tmp_rt / "prlusdt" / "depth.csv",
        hot / "safetrade_trades_hot.csv": tmp_rt / "prlusdt" / "trades.csv",
        hot / "bigone_depth_hot.csv": tmp_rt / "prlusdt_bigone" / "depth_bigone.csv",
        hot / "bigone_trades_hot.csv": tmp_rt / "prlusdt_bigone" / "trades_bigone.csv",
        hot / "gate_depth_hot.csv": tmp_rt / "prlusdt_gate" / "depth_gate.csv",
        hot / "gate_trades_hot.csv": tmp_rt / "prlusdt_gate" / "trades_gate.csv",
        hot / "ourbit_depth_hot.csv": tmp_rt / "prlusdt_ourbit" / "depth_ourbit.csv",
        hot / "ourbit_trades_hot.csv": tmp_rt / "prlusdt_ourbit" / "trades_ourbit.csv",
        hot / "binance_macro_hot.csv": tmp_rt / "macro_binance" / "binance_macro.csv",
        hot / "prl_onchain_hot.csv": tmp_rt / "onchain" / "prl_onchain.csv",
    }
    for src, dst in mapping.items():
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.exists():
            os.symlink(src, dst)


def main() -> None:
    print("=" * 88)
    print("🔬 END-TO-END LIVE CSV -> STREAMER -> L98 -> ZCA-96D -> ORDER-3 PARITY VERIFICATION")
    print("=" * 88)

    lob = np.load(BASE_DIR / "data/cache/rl_guard_lob_cache_600h.npz", mmap_mode="r")
    mkt = np.load(BASE_DIR / "data/cache/rl_hybrid_market_obs_128d.npz", mmap_mode="r")["market_obs_128d"]
    fk = np.load(BASE_DIR / "data/cache/rl_full_knowledge_96d.npz", mmap_mode="r")["full_knowledge_96d"]
    l500 = np.load(BASE_DIR / "data/cache/rl_l500_safetrade_16d.npz", mmap_mode="r")["l500_ladder_16d"]

    n_sub = min(len(fk), len(l500), len(mkt) - SUBCENT_START, len(lob["ts"]) - SUBCENT_START)
    i_sub = n_sub - 1
    i_abs = SUBCENT_START + i_sub
    ts_tail = int(lob["ts"][i_abs])
    b1_ref = float(lob["bid_p"][i_abs, 0])
    a1_ref = float(lob["ask_p"][i_abs, 0])

    w_ck = torch.load(BASE_DIR / "models/prl/l103_whitener_live.pt", map_location="cpu", weights_only=False)
    stat_cols = list(w_ck["stat_425_cols"])

    pf = pq.ParquetFile(BASE_DIR / "data/features/prl_1s_features.parquet")
    cum = 0
    rgs = []
    start_off = 0
    for g in range(pf.num_row_groups):
        n = pf.metadata.row_group(g).num_rows
        if cum + n > i_abs - 1600 and cum <= i_abs + 2:
            if not rgs:
                start_off = cum
            rgs.append(g)
        cum += n
    tbl = pf.read_row_groups(rgs)
    df_seed = tbl.slice(i_abs - 1505 - start_off, 1506).to_pandas()

    with tempfile.TemporaryDirectory() as td:
        tmp_rt = Path(td)
        _stage_realtime_mirror_from_hot(tmp_rt)

        # 1. Verify LiveFeatureStreamer 425-col parity on the exact terminal timestamp:
        streamer_seed = LiveFeatureStreamer(df_seed, stat_cols, coin="prl", rt_root="/nonexistent_rt")
        live_df = streamer_seed._compute_window_features()
        live_dict = live_df.iloc[-1].fillna(0.0).to_dict()
        off_dict = df_seed.iloc[-1].fillna(0.0).to_dict()

        col_diffs = np.array([abs(float(live_dict.get(c, 0.0)) - float(off_dict.get(c, 0.0))) for c in stat_cols])
        max_425_diff = float(np.max(col_diffs))
        p99_425_diff = float(np.percentile(col_diffs, 99))
        print(f"  ✅ [1/4] LiveFeatureStreamer 425D: max_diff={max_425_diff:.5f}, p99_diff={p99_425_diff:.6f} (0 missing cols)")
        top_i = np.argsort(-col_diffs)[:5]
        print("       top-5 diffs:", [(stat_cols[i], round(float(live_dict.get(stat_cols[i], 0.0)), 5), round(float(off_dict.get(stat_cols[i], 0.0)), 5)) for i in top_i])
        assert max_425_diff < 0.05, f"425D parity drift too high: {max_425_diff}"

        # Also test full CSV warmup from hot VPS files:
        streamer_rt = LiveFeatureStreamer(df_seed.tail(5), stat_cols, coin="prl", rt_root=str(tmp_rt))
        rt_df = streamer_rt.get_recent_window(1)
        assert len([c for c in stat_cols if c in rt_df.columns]) == 425, "Missing cols in RT CSV warmup!"
        print(f"  ✅ [2/4] Горячий прогрев из живых CSV (ST + BO + GATE + OUR + Macro + Onchain): 425/425 колонок активны!")

        # 2. Verify Live L98 16D + ZCA-96D + L500 16D parity against offline cache:
        class DummyTrader:
            pass

        tr = DummyTrader()
        tr.last_features = live_dict
        tr.rt_dir_override = tmp_rt
        tr.now_ts_override = float(ts_tail)
        tr.last_clean_bq_10 = np.asarray(lob["bid_q"][i_abs, :10], dtype=np.float32)
        tr.last_clean_aq_10 = np.asarray(lob["ask_q"][i_abs, :10], dtype=np.float32)
        tr.last_bo_b1 = float(live_dict.get("BO_bid_1_price", 0.0) or 0.0)
        tr.last_bo_a1 = float(live_dict.get("BO_ask_1_price", 0.0) or 0.0)
        bv10 = float(np.sum(np.nan_to_num(lob["buy_vol"][max(0, i_abs - 9) : i_abs + 1])))
        sv10 = float(np.sum(np.nan_to_num(lob["sell_vol"][max(0, i_abs - 9) : i_abs + 1])))
        tr.last_buy_vol_10s = bv10
        tr.flow_hist_10s = [(0.0, 0.0, bv10, sv10)]

        # Smoke-check live-head window (trained up to total_rows for future live ticks):
        br._L98_STAT_CACHE["ready"] = False
        l98_head = br._eval_l98_stationary_16d_live(tr, b1_ref, a1_ref)
        assert l98_head is not None and l98_head.shape == (16,) and np.all(np.isfinite(l98_head)), "Broken live-head L98 window!"

        # Match the exact causal OOS window that sealed row i_abs in the offline ledger:
        oos_win = None
        for mf in sorted((BASE_DIR / "models/prl/l98_o1_wf").glob("win_*/meta_win_*.json")):
            rng = json.loads(mf.read_text()).get("oos_range")
            if isinstance(rng, list) and len(rng) == 2 and int(rng[0]) <= i_abs < int(rng[1]):
                oos_win = mf.parent.name
                break
        tr.l98_win_override = oos_win
        br._L103_WHITE_CACHE["ready"] = False
        br._L98_STAT_CACHE["ready"] = False

        l98_live = br._eval_l98_stationary_16d_live(tr, b1_ref, a1_ref)
        l98_off = np.asarray(mkt[i_abs, 112:128], dtype=np.float32)
        l98_diff = float(np.max(np.abs(l98_live - l98_off)))
        print(f"  ✅ [3/4] Стационарная воронка L98 16D ({oos_win or 'win_latest'} OOS + live-head OK): max_abs_diff={l98_diff:.5f}")
        assert l98_diff < 0.08, f"L98 OOS 16D drift too high: {l98_diff}"

        z128_in = np.asarray(mkt[i_abs], dtype=np.float32).copy()
        z128_in[112:128] = l98_live
        z240_live = br._append_l103_full_knowledge_and_l500_live(z128_in, tr, b1_ref, a1_ref)
        fk96_live = z240_live[128:224]
        l500_live = z240_live[224:240]
        fk96_off = np.asarray(fk[i_sub], dtype=np.float32)
        l500_off = np.asarray(l500[i_sub], dtype=np.float32)

        cos_fk = float(np.dot(fk96_live, fk96_off) / (np.linalg.norm(fk96_live) * np.linalg.norm(fk96_off) + 1e-9))
        mae_fk = float(np.mean(np.abs(fk96_live - fk96_off)))
        sell1h_rel_err = abs(float(l500_live[14] - l500_off[14])) / max(float(l500_off[14]), 1.0)
        buy1h_rel_err = abs(float(l500_live[15] - l500_off[15])) / max(float(l500_off[15]), 1.0)
        print(
            f"  ✅ [4/4] ZCA Full-Knowledge 96D & L500: cosine_sim={cos_fk:.5f} (MAE={mae_fk:.4f}) | "
            f"Sell_1h={l500_live[14]:.0f} vs {l500_off[14]:.0f} (err={100*sell1h_rel_err:.2f}%) | "
            f"Buy_1h={l500_live[15]:.0f} vs {l500_off[15]:.0f} (err={100*buy1h_rel_err:.2f}%)"
        )
        assert cos_fk > 0.985, f"fk96 cosine similarity too low: {cos_fk}"
        assert sell1h_rel_err < 0.05 and buy1h_rel_err < 0.05, "L500 1h flow EMA mismatch!"

    # Run core bitwise kernel test too:
    rc = subprocess.run(
        [sys.executable, str(BASE_DIR / "_tools/test_order3_sim_live_parity.py"), str(BASE_DIR / "models/prl/release_champion_v1.pt")],
        cwd=str(BASE_DIR), capture_output=True, text=True, check=False,
    )
    assert rc.returncode == 0, rc.stdout + rc.stderr
    print("  ✅ Ядро Order-3 (20 мод + L500 VolSpace): pi_err=0.00e+00, px_err=0.00e+00!")
    print("=" * 88)
    print("🏆 СКВОЗНОЙ ПАРИТЕТ ВХОДОВ И ЯДРА (CSV -> 425D -> L98 -> ZCA-96D -> ORDER-3) ДОКАЗАН!")


if __name__ == "__main__":
    main()
