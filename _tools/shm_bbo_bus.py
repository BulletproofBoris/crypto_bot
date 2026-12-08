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
import struct
import time
from pathlib import Path
import numpy as np

_SHM_ROOT = Path("/dev/shm/crypto_bot_rt") if Path("/dev/shm").is_dir() else Path("/tmp/crypto_bot_rt")
_L2_FMT = "<224d"  # write_ts, ts_sec, bp(50), bq(50), ap(50), aq(50), extras(22)
_L2_SZ = struct.calcsize(_L2_FMT)
_MACRO_FMT = "<18d"  # write_ts, vals(16), ts_sec
_MACRO_SZ = struct.calcsize(_MACRO_FMT)
_ONCHAIN_FMT = "<6d"  # write_ts, bh, mp_sz, diff, whale_5k, ts_sec
_ONCHAIN_SZ = struct.calcsize(_ONCHAIN_FMT)
_TR_HDR = "<QQd"  # pid, seq, write_ts
_TR_REC = "<Qddd"  # seq, ts_sec, px, amt_signed (+buy, -sell)
_TR_CAP = 256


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


def _write_bin(name: str, buf: bytes) -> None:
    try:
        _SHM_ROOT.mkdir(parents=True, exist_ok=True)
        fin = _SHM_ROOT / name
        tmp = _SHM_ROOT / f".{name}.{os.getpid()}.tmp"
        with open(tmp, "wb") as f:
            f.write(buf)
        os.replace(tmp, fin)
    except Exception:
        pass


def write_shm_l2(venue: str, ts_sec: float, bp50, bq50, ap50, aq50, extras22=None) -> None:
    arr = np.zeros(224, dtype=np.float64)
    arr[0] = time.time()
    arr[1] = float(ts_sec)
    nb = min(50, len(bp50)); na = min(50, len(ap50))
    if nb > 0:
        arr[2 : 2 + nb] = bp50[:nb]
        arr[52 : 52 + nb] = bq50[:nb]
    if na > 0:
        arr[102 : 102 + na] = ap50[:na]
        arr[152 : 152 + na] = aq50[:na]
    if extras22 is not None:
        ne = min(22, len(extras22))
        arr[202 : 202 + ne] = extras22[:ne]
    _write_bin(f"{venue}_l2.bin", arr.tobytes())


def read_shm_l2(venue: str, max_age_s: float = 15.0):
    try:
        fin = _SHM_ROOT / f"{venue}_l2.bin"
        if not fin.exists() or fin.stat().st_size != _L2_SZ:
            return None
        arr = np.fromfile(fin, dtype=np.float64, count=224)
        if len(arr) != 224 or (time.time() - float(arr[0])) > max_age_s or float(arr[2]) <= 0.0 or float(arr[102]) <= 0.0:
            return None
        return arr
    except Exception:
        return None


def write_shm_macro(vals16) -> None:
    arr = [time.time()] + [float(x or 0.0) for x in vals16[:16]] + [time.time()]
    if len(arr) == 18:
        _write_bin("binance_macro.bin", struct.pack(_MACRO_FMT, *arr))


def read_shm_macro(max_age_s: float = 35.0):
    try:
        fin = _SHM_ROOT / "binance_macro.bin"
        if not fin.exists() or fin.stat().st_size != _MACRO_SZ:
            return None
        vals = struct.unpack(_MACRO_FMT, fin.read_bytes())
        return vals[1:17] if (time.time() - vals[0]) <= max_age_s else None
    except Exception:
        return None


def write_shm_onchain(bh: float, mp_sz: float, diff: float, whale_5k: float) -> None:
    now_t = time.time()
    _write_bin("onchain.bin", struct.pack(_ONCHAIN_FMT, now_t, float(bh), float(mp_sz), float(diff), float(whale_5k), now_t))


def read_shm_onchain(max_age_s: float = 90.0):
    try:
        fin = _SHM_ROOT / "onchain.bin"
        if not fin.exists() or fin.stat().st_size != _ONCHAIN_SZ:
            return None
        vals = struct.unpack(_ONCHAIN_FMT, fin.read_bytes())
        return vals[1:5] if (time.time() - vals[0]) <= max_age_s else None
    except Exception:
        return None


class ShmTradeRingPublisher:
    def __init__(self, venue: str, cap: int = _TR_CAP):
        self.venue = venue
        self.cap = cap
        self.pid = os.getpid()
        self.seq = 0
        self.buf = [(0, 0.0, 0.0, 0.0)] * cap

    def publish_batch(self, trades: list[tuple[float, float, float, bool]]) -> None:
        if not trades:
            return
        for ts_s, px, amt, is_buy in trades:
            self.seq += 1
            self.buf[(self.seq - 1) % self.cap] = (self.seq, float(ts_s), float(px), float(amt) if is_buy else -float(amt))
        hdr = struct.pack(_TR_HDR, self.pid, self.seq, time.time())
        body = b"".join(struct.pack(_TR_REC, *r) for r in self.buf)
        _write_bin(f"{self.venue}_trades.bin", hdr + body)


def read_shm_trades_delta(venue: str, state: dict, max_age_s: float = 30.0):
    try:
        fin = _SHM_ROOT / f"{venue}_trades.bin"
        if not fin.exists():
            return False, 0.0, 0.0, 0, []
        raw = fin.read_bytes()
        h_sz, r_sz = struct.calcsize(_TR_HDR), struct.calcsize(_TR_REC)
        if len(raw) < h_sz + r_sz:
            return False, 0.0, 0.0, 0, []
        pid, cur_seq, w_ts = struct.unpack_from(_TR_HDR, raw, 0)
        if (time.time() - w_ts) > max_age_s:
            return False, 0.0, 0.0, 0, []
        prev_pid, prev_seq = state.get("pid"), state.get("seq", 0)
        if prev_pid != pid or cur_seq < prev_seq:
            state["pid"], state["seq"] = pid, cur_seq
            return True, 0.0, 0.0, 0, []
        if cur_seq == prev_seq:
            return True, 0.0, 0.0, 0, []
        cap = (len(raw) - h_sz) // r_sz
        buy_v = sell_v = 0.0; cnt = 0; items = []
        for s_i in range(max(prev_seq + 1, cur_seq - cap + 1), cur_seq + 1):
            r_seq, r_ts, r_px, r_amt = struct.unpack_from(_TR_REC, raw, h_sz + ((s_i - 1) % cap) * r_sz)
            if r_seq == s_i:
                cnt += 1
                a = abs(r_amt)
                if r_amt >= 0.0: buy_v += a
                else: sell_v += a
                items.append((r_ts, r_px, a, r_amt >= 0.0))
        state["seq"] = cur_seq
        return True, buy_v, sell_v, cnt, items
    except Exception:
        return False, 0.0, 0.0, 0, []
