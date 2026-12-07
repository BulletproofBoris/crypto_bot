#!/usr/bin/env python3
"""
_tools/shm_bbo_bus.py
================================================================================
Ультрабыстрая RAM-шина (/dev/shm/crypto_bot_rt/) для мгновенной передачи
лучших котировок стаканов (Gate / Ourbit / BigONE / SafeTrade) от коллекторов
в живого робота без дискового I/O и парсинга хвостов больших CSV-файлов.
================================================================================
"""
from __future__ import annotations

import os
import time
from pathlib import Path

_SHM_ROOT = Path("/dev/shm/crypto_bot_rt") if Path("/dev/shm").is_dir() else Path("/tmp/crypto_bot_rt")


def write_shm_bbo(
    venue: str,
    ts: float,
    b1: float,
    bq1: float,
    a1: float,
    aq1: float,
    bq5: float = 0.0,
    aq5: float = 0.0,
) -> None:
    try:
        _SHM_ROOT.mkdir(parents=True, exist_ok=True)
        fin = _SHM_ROOT / f"{venue}.txt"
        tmp = _SHM_ROOT / f".{venue}.{os.getpid()}.tmp"
        tmp.write_text(
            f"{ts:.3f},{b1:.6f},{bq1:.4f},{a1:.6f},{aq1:.4f},{bq5:.4f},{aq5:.4f}\n",
            encoding="ascii",
        )
        os.replace(tmp, fin)
    except Exception:
        pass


def read_shm_bbo(venue: str, max_age_s: float = 3.0) -> dict | None:
    try:
        fin = _SHM_ROOT / f"{venue}.txt"
        if not fin.exists():
            return None
        raw = fin.read_text(encoding="ascii").strip()
        if not raw:
            return None
        ps = raw.split(",")
        if len(ps) < 5:
            return None
        ts = float(ps[0])
        if (time.time() - ts) > max_age_s:
            return None
        b1, bq1, a1, aq1 = float(ps[1]), float(ps[2]), float(ps[3]), float(ps[4])
        if b1 <= 0.0 or a1 < b1:
            return None
        bq5 = float(ps[5]) if len(ps) > 5 else bq1
        aq5 = float(ps[6]) if len(ps) > 6 else aq1
        return {"ts": ts, "b1": b1, "bq1": bq1, "a1": a1, "aq1": aq1, "bq5": bq5, "aq5": aq5}
    except Exception:
        return None
