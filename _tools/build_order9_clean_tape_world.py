#!/usr/bin/env python3
"""
_tools/build_order9_clean_tape_world.py
================================================================================
Этап 1 Order-9 Sovereign: Полная декантаминация исторической ленты сделок (TAPE_CLEAN).
Парсит все исторические исполнения (FILL BID/BUY и ASK/SELL) из лога
`data/vps_live_history/full_live_rl_trader_history.log` и вычитает собственные
объёмы робота из `sell_vol` / `buy_vol` субцентового кэша, сохраняя результат в
отдельный файл `data/cache/order9_clean_tape_subcent.npz` (не трогая эталон DEC).
================================================================================
"""
from __future__ import annotations

import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from _tools.order4_physical_forecaster import CACHE_DIR, SUBCENT_START

HIST_LOG = BASE_DIR / "data" / "vps_live_history" / "full_live_rl_trader_history.log"
OUT_NPZ = CACHE_DIR / "order9_clean_tape_subcent.npz"

MSK_TZ = timezone(timedelta(hours=3))
RE_FILL = re.compile(r"FILL\s+(BID|ASK|BUY|SELL)\b.*?([+-]?\d+(?:\.\d+)?)\s*PRL\b")
RE_LINE_TS = re.compile(r"\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d+) MSK")
RE_HMS = re.compile(r"\bt=(\d{2}:\d{2}:\d{2}(?:\.\d+)?)\b")


def main() -> None:
    t0 = time.perf_counter()
    lob = np.load(CACHE_DIR / "rl_guard_lob_cache_600h.npz", mmap_mode="r")
    ts = np.asarray(lob["ts"][SUBCENT_START:], dtype=np.int64)
    sv = np.asarray(lob["sell_vol"][SUBCENT_START:], dtype=np.float64).copy()
    bv = np.asarray(lob["buy_vol"][SUBCENT_START:], dtype=np.float64).copy()
    ts0, ts1 = int(ts[0]), int(ts[-1])

    cur_date: str | None = None
    matched_b, matched_a = 0, 0
    rem_sv, rem_bv = 0.0, 0.0

    with HIST_LOG.open("r", encoding="utf-8", errors="ignore") as f:
        for ln in f:
            m_line_ts = RE_LINE_TS.search(ln)
            if m_line_ts:
                cur_date = m_line_ts.group(1)[:10]
            if "FILL" not in ln:
                continue
            mf = RE_FILL.search(ln)
            if not mf or cur_date is None:
                continue
            side = mf.group(1)
            qty = abs(float(mf.group(2)))
            if qty <= 0.0:
                continue
            mh = RE_HMS.search(ln)
            if mh:
                hms = mh.group(1).split(".")[0]
                dt = datetime.strptime(f"{cur_date} {hms}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=MSK_TZ)
                u_t = int(dt.timestamp())
            elif m_line_ts:
                dt = datetime.strptime(m_line_ts.group(1).split(".")[0], "%Y-%m-%d %H:%M:%S").replace(tzinfo=MSK_TZ)
                u_t = int(dt.timestamp())
            else:
                continue

            if u_t < ts0 or u_t > ts1:
                continue
            idx = int(np.searchsorted(ts, u_t, side="left"))
            lo = max(0, idx - 3)
            hi = min(len(ts), idx + 4)
            if side in ("BID", "BUY"):
                best_k = lo + int(np.argmax(sv[lo:hi]))
                sub = min(qty, float(sv[best_k]))
                sv[best_k] = max(0.0, sv[best_k] - sub)
                rem_sv += sub
                matched_b += 1
            else:
                best_k = lo + int(np.argmax(bv[lo:hi]))
                sub = min(qty, float(bv[best_k]))
                bv[best_k] = max(0.0, bv[best_k] - sub)
                rem_bv += sub
                matched_a += 1

    tmp_p = OUT_NPZ.with_name(OUT_NPZ.stem + "_tmp.npz")
    np.savez(
        tmp_p,
        sv_clean=sv.astype(np.float32),
        bv_clean=bv.astype(np.float32),
        matched_fills_count=np.int64(matched_b + matched_a),
        removed_prl=np.float64(rem_sv + rem_bv),
    )
    tmp_p.replace(OUT_NPZ)
    print(
        f"[TAPE_CLEAN DONE {time.perf_counter()-t0:.1f}s] matched_bid={matched_b} (-{rem_sv:,.1f} PRL sv) | "
        f"matched_ask={matched_a} (-{rem_bv:,.1f} PRL bv) -> {OUT_NPZ.name}",
        flush=True,
    )


if __name__ == "__main__":
    main()
