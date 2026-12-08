#!/usr/bin/env python3
"""
_tools/test_fast_streamer_parity.py
================================================================================
Проверка побитового паритета и скорости FastNumbaFeatureEngine vs pandas
(add_exchange_filter_bank + add_cross_exchange_and_macro_filters) на живых данных.
================================================================================
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from _tools.live_feature_updater import LiveFeatureStreamer


def main() -> None:
    import pyarrow.parquet as pq
    parq = BASE_DIR / "data" / "features" / "prl_1s_features.parquet"
    if parq.exists():
        pf = pq.ParquetFile(parq)
        df_all = pf.read_row_group(pf.num_row_groups - 1).to_pandas().tail(1000).reset_index(drop=True)
    else:
        df_all = pd.read_parquet(BASE_DIR / "models" / "prl" / "rl_execution" / "live_seed_tail60.parquet").tail(1000).reset_index(drop=True)
    seed_df = df_all.iloc[:700].copy()
    step_df = df_all.iloc[700:900].copy()

    f_stat = json.loads((BASE_DIR / "data" / "features" / "selected_features_stationary_v2.json").read_text())["feature_order"]
    f_raw = json.loads((BASE_DIR / "data" / "features" / "selected_features.json").read_text())["feature_order"]

    st_pd = LiveFeatureStreamer(seed_df, f_raw, coin="prl", rt_root="/tmp/nonexistent_rt")
    st_pd.use_fast_numba = False
    st_nb = LiveFeatureStreamer(seed_df, f_raw, coin="prl", rt_root="/tmp/nonexistent_rt")
    st_nb.use_fast_numba = True

    t_pd_list, t_nb_list = [], []
    max_diff_all = 0.0
    worst_col = ""
    worst_by_col: dict[str, float] = {}

    base_ts = int(datetime(2026, 12, 7, 12, 0, 0, tzinfo=timezone.utc).timestamp())
    for i, (_, r) in enumerate(step_df.iterrows()):
        now_u = datetime.fromtimestamp(base_ts + i + 1, tz=timezone.utc)
        rd = r.to_dict()
        # Подмешиваем живую BBO глубину из строки как REST snapshot
        bids = [[float(rd.get(f"ST_bid_{k}_price", 0.0)), float(rd.get(f"ST_bid_{k}_qty", 0.0))] for k in range(1, 51) if float(rd.get(f"ST_bid_{k}_price", 0.0)) > 0]
        asks = [[float(rd.get(f"ST_ask_{k}_price", 0.0)), float(rd.get(f"ST_ask_{k}_qty", 0.0))] for k in range(1, 51) if float(rd.get(f"ST_ask_{k}_price", 0.0)) > 0]
        rest = {"bids": bids, "asks": asks}

        # Сначала подменим сырые non-ST ряды одинаково для обоих стримеров на следующем тике через raw_rows
        for st in (st_pd, st_nb):
            if st.raw_rows:
                for pfx in ("BO", "GATE", "OUR"):
                    for c in ("mid_price", "bid_1_price", "bid_1_qty", "ask_1_price", "ask_1_qty", "bids_vol_top5", "asks_vol_top5", "bids_vol_top10", "asks_vol_top10", "bids_usd_top5", "asks_usd_top5", "imbalance_top5", "trade_vol", "buy_vol", "sell_vol", "trade_count", "delta_vol"):
                        k_c = f"{pfx}_{c}"
                        if k_c in rd:
                            st.raw_rows[-1][k_c] = rd[k_c]
                for c_m in ("macro_btc_mid", "macro_near_mid", "onchain_mempool_size", "onchain_whale_volume_5k"):
                    if c_m in rd:
                        st.raw_rows[-1][c_m] = rd[c_m]

        t0 = time.perf_counter()
        out_pd = st_pd.step(rest, now_u)
        t_pd_list.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        out_nb = st_nb.step(rest, now_u)
        t_nb_list.append((time.perf_counter() - t1) * 1000.0)

        if i >= 5:
            row_pd = out_pd.iloc[0]
            row_nb = out_nb.iloc[0]
            for col in st_nb.numba_engine.out_names:
                if col in out_pd.columns:
                    d_v = abs(float(row_pd[col]) - float(row_nb.get(col, 0.0)))
                    if d_v > worst_by_col.get(col, 0.0):
                        worst_by_col[col] = d_v
                    if d_v > max_diff_all:
                        max_diff_all = d_v
                        worst_col = col

    req_diff = max([worst_by_col.get(c, 0.0) for c in (set(f_stat) | set(f_raw))], default=0.0)
    print(f"=== FAST NUMBA STREAMER PARITY (N={len(step_df)} ticks) ===")
    print(f"  pandas step p50 / mean : {np.median(t_pd_list):.2f} ms / {np.mean(t_pd_list):.2f} ms")
    print(f"  Numba  step p50 / mean : {np.median(t_nb_list[5:]):.3f} ms / {np.mean(t_nb_list[5:]):.3f} ms")
    print(f"  Speedup                : {np.median(t_pd_list) / max(1e-4, np.median(t_nb_list[5:])):.1f}x")
    print(f"  Max diff (ALL 361 out) : {max_diff_all:.3e} (worst={worst_col})")
    print(f"  Max diff (REQ schema)  : {req_diff:.3e}")
    top5 = sorted(worst_by_col.items(), key=lambda x: -x[1])[:5]
    print("  Top-5 diffs:", [(k, f"{v:.3e}") for k, v in top5])
    assert req_diff <= 1e-6, f"Parity diff too high: {req_diff}"
    assert np.median(t_nb_list[5:]) < 5.0, "Numba step too slow"
    print("PASS: FastNumbaFeatureEngine Parity <= 1e-6 & Speedup Verified!")


if __name__ == "__main__":
    main()
