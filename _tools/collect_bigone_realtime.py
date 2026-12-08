import asyncio
import csv
import logging
from logging.handlers import RotatingFileHandler
import os
import socket
import time
from datetime import datetime, timezone
import traceback
from curl_cffi import requests

try:
    from _tools.shm_bbo_bus import ShmTradeRingPublisher, write_shm_bbo, write_shm_l2
except Exception:
    try:
        from shm_bbo_bus import ShmTradeRingPublisher, write_shm_bbo, write_shm_l2
    except Exception:
        def write_shm_bbo(*args, **kwargs): pass
        def write_shm_l2(*args, **kwargs): pass
        class ShmTradeRingPublisher:
            def __init__(self, *a, **kw): pass
            def publish_batch(self, *a, **kw): pass

_SHM_TR_BO = ShmTradeRingPublisher("bigone")

def notify_systemd(state="WATCHDOG=1"):
    """Отправляет сигнал сторожевому таймеру systemd (WatchdogSec)."""
    sock_path = os.environ.get("NOTIFY_SOCKET")
    if not sock_path:
        return
    try:
        if sock_path.startswith("@"):
            sock_path = "\0" + sock_path[1:]
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
            sock.connect(sock_path)
            sock.sendall(state.encode())
    except Exception:
        pass

PAIRS = [
    {
        "symbol": "PEARL-USDT",
        "dir": "/opt/crypto_bot/data/realtime/prlusdt_bigone"
    }
]

DEPTH_LEVELS = 50
POLL_INTERVAL = 1.0  # секунды
LOG_FILE = "/opt/crypto_bot/data/realtime/collection_bigone.log"

for p in PAIRS:
    os.makedirs(p["dir"], exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        RotatingFileHandler(LOG_FILE, maxBytes=10 * 1024 * 1024, backupCount=2),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("bigone_collector")

PROXIES = None
last_trade_ids = {p["symbol"]: None for p in PAIRS}

DEPTH_TAIL_COLS = [
    "deep_bid_vol", "deep_ask_vol",
    "max_bid_wall_price", "max_bid_wall_qty",
    "max_ask_wall_price", "max_ask_wall_qty",
    "cum_bid_05pct", "cum_bid_1pct", "cum_bid_2pct", "cum_bid_3pct", "cum_bid_4pct", "cum_bid_6pct", "cum_bid_10pct",
    "cum_ask_05pct", "cum_ask_1pct", "cum_ask_2pct", "cum_ask_3pct", "cum_ask_5pct",
    "work_bid_wall_price", "work_bid_wall_qty",
    "work_ask_wall_price", "work_ask_wall_qty",
]

def build_depth_headers():
    headers = ["timestamp"]
    for i in range(1, DEPTH_LEVELS + 1):
        headers.extend([f"bid_{i}_price", f"bid_{i}_qty"])
    for i in range(1, DEPTH_LEVELS + 1):
        headers.extend([f"ask_{i}_price", f"ask_{i}_qty"])
    headers.extend(DEPTH_TAIL_COLS)
    return headers

DEPTH_HEADERS = build_depth_headers()


def upgrade_csv_header_if_needed(file_path, expected_headers):
    if not os.path.exists(file_path) or os.path.getsize(file_path) == 0:
        return
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            first_line = f.readline().strip()
            if not first_line:
                return
            current_cols = first_line.split(",")
            if len(current_cols) >= len(expected_headers):
                return
            rest = f.read()
        tmp_path = file_path + ".hdr_tmp"
        with open(tmp_path, "w", encoding="utf-8", newline="") as f:
            f.write(",".join(expected_headers) + "\n")
            f.write(rest)
        os.replace(tmp_path, file_path)
        logger.info(f"Обновлен заголовок {file_path}: {len(current_cols)} -> {len(expected_headers)} колонок")
    except Exception as e:
        logger.warning(f"Не удалось обновить заголовок {file_path}: {e}")


def init_csv_files():
    for p in PAIRS:
        depth_file = os.path.join(p["dir"], "depth_bigone.csv")
        trades_file = os.path.join(p["dir"], "trades_bigone.csv")

        depth_exists = os.path.exists(depth_file)
        if not depth_exists:
            with open(depth_file, "a", newline="") as f:
                csv.writer(f).writerow(DEPTH_HEADERS)
        else:
            upgrade_csv_header_if_needed(depth_file, DEPTH_HEADERS)

        trades_exists = os.path.exists(trades_file)
        with open(trades_file, "a", newline="") as f:
            writer = csv.writer(f)
            if not trades_exists:
                writer.writerow(["id", "timestamp", "price", "amount", "side"])

        if trades_exists and os.path.getsize(trades_file) > 0:
            try:
                with open(trades_file, "rb") as f:
                    f.seek(0, os.SEEK_END)
                    size = f.tell()
                    f.seek(max(0, size - 2048))
                    lines = f.read().decode("utf-8", errors="ignore").strip().splitlines()
                    if lines:
                        last_col = lines[-1].split(",")[0].strip()
                        if last_col.isdigit():
                            last_trade_ids[p["symbol"]] = int(last_col)
            except Exception:
                pass

async def fetch_pair(session, pair_info):
    symbol = pair_info["symbol"]
    p_dir = pair_info["dir"]
    depth_file = os.path.join(p_dir, "depth_bigone.csv")
    trades_file = os.path.join(p_dir, "trades_bigone.csv")

    try:
        depth_url = f"https://big.one/api/v3/asset_pairs/{symbol}/depth?limit=200"
        trades_url = f"https://big.one/api/v3/asset_pairs/{symbol}/trades?limit=50"
        depth_resp, trades_resp = await asyncio.gather(
            session.get(depth_url, timeout=5),
            session.get(trades_url, timeout=5),
            return_exceptions=True
        )

        # 1. Process Depth
        if isinstance(depth_resp, Exception):
            logger.warning(f"[{symbol}] Ошибка запроса стакана: {depth_resp}")
        elif depth_resp.status_code != 200:
            logger.warning(f"[{symbol}] HTTP {depth_resp.status_code} при запросе стакана: {depth_resp.text[:100]}")
        else:
            depth_data = depth_resp.json().get('data', {})
            bids = depth_data.get('bids', [])
            asks = depth_data.get('asks', [])

            if bids and asks:
                ts = datetime.now(timezone.utc).isoformat()
                row = [ts]
                for i in range(DEPTH_LEVELS):
                    if i < len(bids):
                        row.extend([bids[i]['price'], bids[i]['quantity']])
                    else:
                        row.extend(["", ""])
                for i in range(DEPTH_LEVELS):
                    if i < len(asks):
                        row.extend([asks[i]['price'], asks[i]['quantity']])
                    else:
                        row.extend(["", ""])

                deep_bid_vol = sum(float(b.get('quantity', 0) or 0) for b in bids[DEPTH_LEVELS:])
                deep_ask_vol = sum(float(a.get('quantity', 0) or 0) for a in asks[DEPTH_LEVELS:])
                max_bid_wall = max(bids, key=lambda b: float(b.get('quantity', 0) or 0))
                max_ask_wall = max(asks, key=lambda a: float(a.get('quantity', 0) or 0))
                b_pq = [(float(b['price']), float(b.get('quantity', 0) or 0), str(b['price']), str(b.get('quantity', ''))) for b in bids if b.get('price')]
                a_pq = [(float(a['price']), float(a.get('quantity', 0) or 0), str(a['price']), str(a.get('quantity', ''))) for a in asks if a.get('price')]
                b1_p = b_pq[0][0] if b_pq else 0.0
                a1_p = a_pq[0][0] if a_pq else 0.0
                cum_b = [sum(q for p, q, _, _ in b_pq if p >= b1_p * (1.0 - thr)) for thr in (0.005, 0.01, 0.02, 0.03, 0.04, 0.06, 0.10)]
                cum_a = [sum(q for p, q, _, _ in a_pq if p <= a1_p * (1.0 + thr)) for thr in (0.005, 0.01, 0.02, 0.03, 0.05)]
                wb_cands = [x for x in b_pq if b1_p * 0.935 <= x[0] <= b1_p * 0.997] or b_pq
                wa_cands = [x for x in a_pq if a1_p * 1.003 <= x[0] <= a1_p * 1.065] or a_pq
                wb_max = max(wb_cands, key=lambda x: x[1]) if wb_cands else (0.0, 0.0, "", "")
                wa_max = max(wa_cands, key=lambda x: x[1]) if wa_cands else (0.0, 0.0, "", "")
                row.extend([
                    f"{deep_bid_vol:.4f}",
                    f"{deep_ask_vol:.4f}",
                    max_bid_wall.get('price', ''),
                    max_bid_wall.get('quantity', ''),
                    max_ask_wall.get('price', ''),
                    max_ask_wall.get('quantity', ''),
                    *[f"{v:.4f}" for v in cum_b],
                    *[f"{v:.4f}" for v in cum_a],
                    wb_max[2],
                    wb_max[3],
                    wa_max[2],
                    wa_max[3],
                ])

                with open(depth_file, "a", newline="") as f:
                    csv.writer(f).writerow(row)
                try:
                    bq5 = sum(x[1] for x in b_pq[:5])
                    aq5 = sum(x[1] for x in a_pq[:5])
                    now_w = time.time()
                    write_shm_bbo("bigone", now_w, b1_p, b_pq[0][1] if b_pq else 0.0, a1_p, a_pq[0][1] if a_pq else 0.0, bq5, aq5)
                    extras = [
                        deep_bid_vol, deep_ask_vol,
                        float(max_bid_wall.get("price", b1_p) or b1_p), float(max_bid_wall.get("quantity", 0.0) or 0.0),
                        float(max_ask_wall.get("price", a1_p) or a1_p), float(max_ask_wall.get("quantity", 0.0) or 0.0),
                        *cum_b, *cum_a, wb_max[0], wb_max[1], wa_max[0], wa_max[1],
                    ]
                    write_shm_l2("bigone", now_w, [x[0] for x in b_pq[:50]], [x[1] for x in b_pq[:50]], [x[0] for x in a_pq[:50]], [x[1] for x in a_pq[:50]], extras)
                except Exception:
                    pass

        # 2. Process Trades
        if isinstance(trades_resp, Exception):
            logger.debug(f"[{symbol}] Ошибка запроса сделок: {trades_resp}")
        elif trades_resp.status_code == 200:
            trades_data = trades_resp.json().get('data', [])
            if trades_data:
                trades_data.sort(key=lambda x: int(x['id']))
                last_id = last_trade_ids[symbol]
                new_trades = [t for t in trades_data if last_id is None or int(t['id']) > last_id]

                if new_trades:
                    shm_b = []
                    with open(trades_file, "a", newline="") as f:
                        writer = csv.writer(f)
                        for t in new_trades:
                            writer.writerow([
                                t['id'],
                                t['created_at'],
                                t['price'],
                                t['amount'],
                                t['taker_side']
                            ])
                            try:
                                shm_b.append((time.time(), float(t['price']), float(t['amount']), str(t['taker_side']).strip().upper() in ("BID", "BUY")))
                            except Exception:
                                pass
                    _SHM_TR_BO.publish_batch(shm_b)
                    last_trade_ids[symbol] = int(new_trades[-1]['id'])

    except Exception as e:
        logger.error(f"[{symbol}] Ошибка получения данных: {e}")

async def poll_data():
    session = requests.AsyncSession(impersonate="chrome120", proxies=PROXIES)
    logger.info(f"Запуск параллельного HTTP/2 BigONE polling для пар: {[p['symbol'] for p in PAIRS]}...")
    notify_systemd("READY=1")
    last_watchdog_ping = 0.0

    while True:
        start_time = time.time()
        await asyncio.gather(*(fetch_pair(session, p) for p in PAIRS), return_exceptions=True)

        now = time.time()
        if now - last_watchdog_ping >= 5.0:
            notify_systemd("WATCHDOG=1")
            last_watchdog_ping = now

        elapsed = time.time() - start_time
        sleep_time = max(0.05, POLL_INTERVAL - elapsed)
        await asyncio.sleep(sleep_time)

if __name__ == "__main__":
    init_csv_files()
    try:
        asyncio.run(poll_data())
    except KeyboardInterrupt:
        logger.info("BigONE polling остановлен пользователем")
