#!/usr/bin/env python3
"""
Боевой и Paper-Live (Shadow / Replay) исполнительный демон Order-3 (24 слота, Signal Stack v9: 296D ZCA + L500 VolSpace).
Непрерывный 1-секундный контур с субсекундным физическим сторожем очереди и Hot-Reload чекпоинта без снятия ордеров.

Режимы запуска:
  1. --mode replay : Проверка живого цикла Order-3 на последних N секундах датасета (тест латентности CPU).
  2. --mode shadow : Живой Paper-Live по реальному стакану SafeTrade без отправки реальных ордеров.
  3. --mode live   : Боевая торговля 24 лимитными слотами через приватный REST API SafeTrade (Peatio v2 HMAC-SHA256).
"""

import os
import sys
import time
import math
import hmac
import json
import hashlib
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from datetime import timedelta as _td_msk
from pathlib import Path
import numpy as np
import pandas as pd


def _msk_ms() -> str:
    """Точная метка времени MSK с миллисекундами для строк исполнения/отмен (сверка live с симулятором по секундам)."""
    return datetime.now(timezone(_td_msk(hours=3))).strftime("%H:%M:%S.%f")[:-3]
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from _tools.system_resources import SAFE_WORKERS
from _tools.vps_config import SAFETRADE_PROXY


def _load_dotenv():
    env_path = BASE_DIR / ".env"
    if env_path.exists():
        parsed = {}
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                parsed[k.strip()] = v.strip().strip('"').strip("'")
        for k, v in parsed.items():
            os.environ.setdefault(k, v)


class SafeTradePrivateClient:
    """Клиент приватного и публичного REST API SafeTrade (Peatio v2 HMAC-SHA256) с поддержкой SSH-моста через белый IP 81.19.137.18."""

    BASE_URL = "https://safe.trade/api/v2"

    def __init__(self, api_key: str = None, api_secret: str = None, use_proxy: bool = True, use_vps_bridge: bool = True):
        import threading
        _load_dotenv()
        self.api_key = api_key or os.environ.get("SAFETRADE_API_KEY", "")
        self.api_secret = api_secret or os.environ.get("SAFETRADE_API_SECRET", "")
        self.proxies = {"http": SAFETRADE_PROXY, "https": SAFETRADE_PROXY} if (use_proxy and SAFETRADE_PROXY) else None
        from curl_cffi import requests as cffi_requests, CurlOpt
        import queue
        self._cffi_requests = cffi_requests
        self._CurlOpt = CurlOpt
        self.session = cffi_requests.Session(
            impersonate="chrome120",
            curl_options={CurlOpt.IPRESOLVE: 1},
        )
        self._req_lock = threading.Lock()
        self._last_nonce = int(time.time() * 1000)
        self._last_dispatch_ts = 0.0
        self.use_vps_bridge = use_vps_bridge
        self._ssh = None
        self._bridge_in = None
        self._bridge_out = None
        self._sess_pool = queue.Queue()
        if self.use_vps_bridge:
            self._init_vps_bridge()
        else:
            def _make_warm_sess(_):
                s = cffi_requests.Session(
                    impersonate="chrome120",
                    curl_options={CurlOpt.IPRESOLVE: 1},
                )
                try:
                    s.get(f"{self.BASE_URL}/trade/public/markets/pearlusdt/depth?limit=1", timeout=4)
                except Exception:
                    pass
                return s
            with ThreadPoolExecutor(max_workers=6) as wp:
                for ws in wp.map(_make_warm_sess, range(6)):
                    self._sess_pool.put(ws)

    def _init_vps_bridge(self):
        from _tools.vps_config import create_ssh_client
        worker_code = (
            "import os, sys, csv, time, hmac, hashlib, json\n"
            "from curl_cffi import requests, CurlOpt\n"
            f"K = {repr(self.api_key)}\n"
            f"S = {repr(self.api_secret)}\n"
            "TEL_PATH = '/opt/crypto_bot/data/realtime/prlusdt/rl_telemetry.csv'\n"
            "os.makedirs(os.path.dirname(TEL_PATH), exist_ok=True)\n"
            "COLS = ['timestamp','ts_msk','step','latency_ms','b1','a1','act','act_name','v_pred','pos_qty','avg_entry','bot_cash_usd','equity_usd','active_bid_id','active_bid_p','active_bid_q','active_ask_id','active_ask_p','active_ask_q','obs_json','mask_json']\n"
            "if not os.path.exists(TEL_PATH) or os.path.getsize(TEL_PATH) == 0:\n"
            "    with open(TEL_PATH, 'w', newline='', encoding='utf-8') as f:\n"
            "        csv.writer(f).writerow(COLS)\n"
            "sess = requests.Session(impersonate='chrome120', curl_options={CurlOpt.IPRESOLVE: 1})\n"
            "last_n = int(time.time() * 1000)\n"
            "while True:\n"
            "    line = sys.stdin.readline()\n"
            "    if not line:\n"
            "        break\n"
            "    req = json.loads(line)\n"
            "    if req['method'] == 'TELEMETRY':\n"
            "        d = req['body']\n"
            "        with open(TEL_PATH, 'a', newline='', encoding='utf-8') as f:\n"
            "            csv.writer(f).writerow([d.get(c, '') for c in COLS])\n"
            "        sys.stdout.write('{\"status\": 200, \"text\": \"ok\"}\\n')\n"
            "        sys.stdout.flush()\n"
            "        continue\n"
            "    try:\n"
            "        for att in range(3):\n"
            "            last_n = max(int(time.time() * 1000), last_n + 1)\n"
            "            n = str(last_n)\n"
            "            sig = hmac.new(S.encode(), (n + K).encode(), hashlib.sha256).hexdigest()\n"
            "            hdr = {'X-Auth-Apikey': K, 'X-Auth-Nonce': n, 'X-Auth-Signature': sig, 'Content-Type': 'application/json'}\n"
            "            if req['method'] == 'GET':\n"
            "                r = sess.get(req['url'], headers=hdr if req.get('auth', True) else None, timeout=(1.5, 2.5))\n"
            "            else:\n"
            "                body = json.dumps(req['body']) if req.get('body') is not None else None\n"
            "                r = sess.post(req['url'], headers=hdr, data=body, timeout=(1.5, 2.5))\n"
            "            if r.status_code in (401, 403, 429) and att < 2:\n"
            "                time.sleep(0.25 * (att + 1))\n"
            "                last_n = max(int(time.time() * 1000), last_n + 5)\n"
            "                continue\n"
            "            break\n"
            "        sys.stdout.write(json.dumps({'status': r.status_code, 'text': r.text}) + '\\n')\n"
            "    except Exception as e:\n"
            "        sys.stdout.write(json.dumps({'status': 599, 'text': str(e)}) + '\\n')\n"
            "    sys.stdout.flush()\n"
        )
        import base64
        if self._ssh is not None:
            try:
                self._ssh.close()
            except Exception:
                pass
            self._ssh = None
        b64_code = base64.b64encode(worker_code.encode("utf-8")).decode("ascii")
        self._ssh = create_ssh_client()
        self._bridge_in, self._bridge_out, _ = self._ssh.exec_command(
            f"/opt/crypto_bot/venv/bin/python -u -c \"import base64; exec(base64.b64decode('{b64_code}'))\""
        )

    def append_vps_telemetry(self, rec: dict):
        import csv
        cols = ["timestamp","ts_msk","step","latency_ms","b1","a1","act","act_name","v_pred","pos_qty","avg_entry","bot_cash_usd","equity_usd","active_bid_id","active_bid_p","active_bid_q","active_ask_id","active_ask_p","active_ask_q","obs_json","mask_json"]
        row = dict(rec)
        row["timestamp"] = rec["ts_utc"]
        row["obs_json"] = json.dumps(rec["obs"], separators=(",", ":"))
        row["mask_json"] = json.dumps([int(x) for x in rec["mask"]], separators=(",", ":"))
        if not self.use_vps_bridge:
            try:
                tel_path = Path("/opt/crypto_bot/data/realtime/prlusdt/rl_telemetry.csv")
                tel_path.parent.mkdir(parents=True, exist_ok=True)
                need_hdr = not tel_path.exists() or tel_path.stat().st_size == 0
                with open(tel_path, "a", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    if need_hdr:
                        w.writerow(cols)
                    w.writerow([row.get(c, "") for c in cols])
            except OSError:
                pass
            return
        with self._req_lock:
            try:
                self._bridge_in.write(json.dumps({"method": "TELEMETRY", "body": row}) + "\n")
                self._bridge_in.flush()
                self._bridge_out.readline()
            except Exception:
                pass

    def _private_req(self, method: str, path: str, body: dict = None, auth: bool = True) -> dict | list:
        url = f"{self.BASE_URL}{path}"
        if self.use_vps_bridge:
            with self._req_lock:
                try:
                    self._bridge_in.write(json.dumps({"method": method, "url": url, "body": body, "auth": auth}) + "\n")
                    self._bridge_in.flush()
                    resp_line = self._bridge_out.readline()
                    if not resp_line:
                        self._init_vps_bridge()
                        self._bridge_in.write(json.dumps({"method": method, "url": url, "body": body, "auth": auth}) + "\n")
                        self._bridge_in.flush()
                        resp_line = self._bridge_out.readline()
                    res = json.loads(resp_line)
                    if res["status"] >= 400:
                        raise RuntimeError(f"SafeTrade HTTP {res['status']}: {res['text']}")
                    return json.loads(res["text"]) if res["text"] else {}
                except Exception as e:
                    if "SafeTrade HTTP" in str(e):
                        raise
                    self._init_vps_bridge()
                    raise
        data_str = json.dumps(body) if body else None
        sess = self._sess_pool.get()
        try:
            for attempt in range(3):
                with self._req_lock:
                    dt_disp = time.perf_counter() - self._last_dispatch_ts
                    if dt_disp < 0.010:
                        time.sleep(0.010 - dt_disp)
                    hdrs = self._auth_headers() if auth else None
                    self._last_dispatch_ts = time.perf_counter()
                if method == "GET":
                    r = sess.get(url, headers=hdrs, timeout=(1.5, 2.5))
                else:
                    r = sess.post(url, headers=hdrs, data=data_str, timeout=(1.5, 2.5))
                if r.status_code in (401, 403, 429) and attempt < 2:
                    time.sleep(0.12 * (attempt + 1))
                    with self._req_lock:
                        self._last_nonce = max(int(time.time() * 1000), self._last_nonce + 5)
                    continue
                break
        finally:
            self._sess_pool.put(sess)
        if r.status_code >= 400:
            raise RuntimeError(f"SafeTrade HTTP {r.status_code}: {r.text}")
        return r.json() if r.text else {}

    def _auth_headers(self) -> dict:
        now_ms = int(time.time() * 1000)
        self._last_nonce = max(now_ms, self._last_nonce + 1)
        nonce = str(self._last_nonce)
        msg = f"{nonce}{self.api_key}".encode("utf-8")
        sig = hmac.new(self.api_secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()
        return {
            "X-Auth-Apikey": self.api_key,
            "X-Auth-Nonce": nonce,
            "X-Auth-Signature": sig,
            "Content-Type": "application/json",
        }

    def get_depth(self, market: str = "pearlusdt", limit: int = 100) -> dict:
        if self.use_vps_bridge:
            try:
                return self._private_req("GET", f"/trade/public/markets/{market}/depth?limit={limit}", auth=False)
            except Exception:
                pass
        url = f"{self.BASE_URL}/trade/public/markets/{market}/depth?limit={limit}"
        for px in (None, self.proxies):
            try:
                r = self.session.get(url, proxies=px, timeout=5)
                if r.status_code == 200:
                    return r.json()
            except Exception:
                continue
        return {"bids": [], "asks": []}

    def get_trades(self, market: str = "pearlusdt", limit: int = 50) -> list:
        url = f"{self.BASE_URL}/trade/public/markets/{market}/trades?limit={limit}"
        for px in (None, self.proxies):
            try:
                r = self.session.get(url, proxies=px, timeout=5)
                if r.status_code == 200:
                    return r.json()
            except Exception:
                continue
        return []

    def get_spot_balances(self) -> list:
        return self._private_req("GET", "/trade/account/balances/spot")

    def get_order(self, order_id: int | str) -> dict:
        return self._private_req("GET", f"/trade/market/orders/{order_id}")

    def get_open_orders(self, market: str = "pearlusdt") -> list:
        return self._private_req("GET", f"/trade/market/orders?market={market}&state=wait&limit=50")

    def place_limit_order(
        self,
        market: str,
        side: str,
        volume: float,
        price: float,
        price_precision: int | None = None,
        amount_precision: int = 4,
        min_amount: float = 2.0,
    ) -> dict:
        if price_precision is None:
            price_precision = 4 if market.lower() == "pearlusdt" else 2
        prec = max(0, min(8, int(price_precision)))
        aprec = max(0, min(8, int(amount_precision)))
        payload = {
            "market": market,
            "side": side.lower(),
            "amount": f"{max(float(min_amount), float(volume)):.{aprec}f}",
            "price": f"{float(price):.{prec}f}",
            "type": "limit",
        }
        return self._private_req("POST", "/trade/market/orders", payload)

    def cancel_order(self, order_id: int | str) -> dict:
        return self._private_req("POST", f"/trade/market/orders/{order_id}/cancel")

    def cancel_all_orders(self, market: str = "pearlusdt", side: str = None) -> dict:
        payload = {"market": market}
        if side:
            payload["side"] = side.lower()
        return self._private_req("POST", "/trade/market/orders/cancel", payload)



class LiveTriadRLTrader:
    """
    Ядро принятия решений и исполнения в реальном времени (1 Гц).
    Поддерживает режимы:
      - 'replay' : прогон по живому кольцевому буферу на последних N секундах с замером задержки (мс).
      - 'shadow' : Paper-Live на реальном живом стакане SafeTrade (с виртуальным FIFO-ордером).
      - 'live'   : боевое выставление лимитных заявок на SafeTrade.
    """

    ACTION_NAMES = {
        0: "HOLD_WAIT",
        1: "QUOTE_BID_1",
        2: "QUOTE_BID_2",
        3: "QUOTE_ASK_1",
        4: "QUOTE_ASK_2",
        5: "CANCEL_BID",
        6: "PANIC_TAKER_EXIT",
    }

    def __init__(self, coin: str = "prl", order_usd: float = 50.0, initial_budget_usd: float = 50.0, mode: str = "shadow", use_neural: bool = True):
        self.coin = coin.lower()
        self.market = "pearlusdt" if self.coin == "prl" else f"{self.coin}usdt"
        self.initial_budget_usd = float(initial_budget_usd)
        self.order_usd = float(min(order_usd, initial_budget_usd))
        self.mode = mode.lower()
        # Эталонный шаг центовых признаков (1 unit = $0.01 для PRL, 100% инвариантность входов MultiTaskLOBNet / Swarm / 480D)
        self.tick_size = 0.01 if self.coin == "prl" else 0.05
        # Реальный биржевой шаг дискретизации цены (например, $0.0001 / price_precision=4 на SafeTrade pearlusdt)
        self.price_precision = 4 if self.coin == "prl" else 2
        self.amount_precision = 4
        self.min_order_amount = 2.0
        self.exec_tick_size = round(10.0 ** (-self.price_precision), 8) if self.coin == "prl" else self.tick_size
        self._refresh_market_precision(verbose=True)


        import torch
        print(f"🧠 Инициализация боевого ядра LiveTriadRLTrader ({self.coin.upper()}, режим={self.mode.upper()}, бюджет=${self.initial_budget_usd:.2f})...")
        torch.set_num_threads(2)
        self._io_pool = ThreadPoolExecutor(max_workers=6)
        self.feature_names = []
        w_live_p = BASE_DIR / "models" / self.coin / "l103_whitener_live.pt"
        f_stat_p = BASE_DIR / "data" / "features" / "selected_features_stationary_v2.json"
        f_base_p = BASE_DIR / "data" / "features" / "selected_features.json"
        if w_live_p.exists():
            try:
                w_ck = torch.load(w_live_p, map_location="cpu", weights_only=False)
                self.feature_names = list(w_ck.get("stat_425_cols", []))
            except Exception:
                pass
        if not self.feature_names and f_stat_p.exists():
            self.feature_names = list(json.loads(f_stat_p.read_text(encoding="utf-8")))
        if not self.feature_names and f_base_p.exists():
            self.feature_names = list(json.loads(f_base_p.read_text(encoding="utf-8")))

        self.agent = None
        self.order3_mode = False
        self.order3_engine = None
        self.order4_mode = False
        self.order4_engine = None
        self.last_exec_act = 0
        self.o4_passport_path = BASE_DIR / "models" / self.coin / "order4_forecaster" / "order4_champion_passport.json"
        self.o4_passport_mtime = 0.0
        self.rel_ckpt_path = BASE_DIR / "models" / self.coin / "release_champion_v1.pt"
        self.rel_ckpt_mtime = 0.0
        if self.o4_passport_path.exists() or self.rel_ckpt_path.exists():
            self.maybe_hot_reload_champion(force=True)

        self.last_guard_probs = np.array([0.05, 0.05, 0.02, 0.05], dtype=np.float32)
        self.last_regime_probs = np.array([0.9, 0.05, 0.0, 0.05], dtype=np.float32)
        self.last_car_probs = np.full(5, 0.5, dtype=np.float32)
        self.last_car_cap_prl = 120.0
        self.last_p_adverse = 0.0
        self.last_p_exhaust = 0.0
        self.last_p_fill_real = 0.5
        self.last_p_frontrun = 0.2
        self.last_ez90 = 0.0
        self.last_ez120 = 0.0

        self.bid_hist_1h = deque(maxlen=14400)
        self.ez12_hist = deque(maxlen=16)

        # Изолированный субсчет бота ($50.00) и динамический учет резерва пользователя
        self.base_currency = "pearl" if self.coin == "prl" else self.coin
        self.bot_cash_usd = float(self.initial_budget_usd)
        self.reserved_account_usdt = 0.0
        self.user_reserved_coin = 0.0
        self.ex_usdt_free = 0.0
        self.ex_coin_free = 0.0
        self.pos_qty = 0.0
        self.avg_entry = 0.0
        self.hold_sec = 0
        self.peak_bid = 0.0
        self.ez25_entry = 0.0
        self.last_ez25 = 0.0
        self.last_inertia = 0.0
        self.last_pos3600 = 0.0
        self.last_vel10 = 0.0
        self.last_imb5 = 0.0
        self.active_bid_p = 0.0
        self.active_bid_q = 0.0
        self.active_bid_id = None
        self.active_ask_p = 0.0
        self.active_ask_q = 0.0
        self.active_ask_id = None
        self.slot2_ask_p = 0.0
        self.slot2_ask_q = 0.0
        self.slot2_ask_id = None
        self.max_slots = 24
        self.extra_slots = []
        self.bid_slots = [{"slot": s, "id": None, "px": 0.0, "qty": 0.0, "act_ts": 0.0, "acc_fill": 0.0} for s in range(12)]
        self.ask_slots = [{"slot": s, "id": None, "px": 0.0, "qty": 0.0, "act_ts": 0.0, "acc_fill": 0.0} for s in range(12)]
        self.tr_low_px = 0.0
        self.tr_low_qty = 0.0
        self.tr_mid_px = 0.0
        self.tr_mid_qty = 0.0
        self.tr_high_px = 0.0
        self.tr_high_qty = 0.0
        self.last_buy_fill_ts = 0.0
        self.split_done_for_pos = False
        self.last_dd300 = 0.0
        self.last_dd900 = 0.0
        self.last_sp_ticks = 1.0
        self.last_ez12 = 0.0
        self.last_hold_edge = 0.0
        self.last_q_a1 = 0.0
        self.last_q_a2 = 0.0
        self.q_ahead = 0.0
        self.realized_pnl_usd = 0.0
        self.net_deposits_usd = 0.0
        self.deposits_log = []
        self.n_trades = 0
        self.wallet_file = BASE_DIR / "models" / self.coin / "rl_execution" / "live_wallet_state.json"
        on_vps = str(BASE_DIR).startswith("/opt/crypto_bot")
        self.client = SafeTradePrivateClient(use_vps_bridge=(self.mode == "live" and not on_vps)) if self.mode in ("shadow", "live") else None
        if self.mode == "live":
            self._init_isolated_wallet()

    def _init_isolated_wallet(self):
        st = {}
        if self.wallet_file.exists():
            try:
                st = json.loads(self.wallet_file.read_text(encoding="utf-8"))
            except Exception as e:
                print(f"⚠️ Ошибка чтения {self.wallet_file.name}: {e}. Пробуем .bak резервную копию...")
                bak_file = self.wallet_file.with_suffix(".json.bak")
                if bak_file.exists():
                    try:
                        st = json.loads(bak_file.read_text(encoding="utf-8"))
                        print("✅ Успешно восстановлено состояние из резервной копии .bak")
                    except Exception as e2:
                        print(f"❌ Резервная копия .bak также повреждена: {e2}")
        if st:
            self.initial_budget_usd = float(st.get("initial_budget_usd", self.initial_budget_usd))
            self.bot_cash_usd = float(st.get("bot_cash_usd", self.initial_budget_usd))
            self.pos_qty = float(st.get("pos_qty", 0.0))
            self.avg_entry = float(st.get("avg_entry", 0.0))
            self.realized_pnl_usd = float(st.get("realized_pnl_usd", 0.0))
            self.net_deposits_usd = float(st.get("net_deposits_usd", 0.0))
            if not bool(st.get("base_1023_applied", False)):
                self.initial_budget_usd = 1023.0
                self.net_deposits_usd = 1023.0
            self.base_1023_applied = True
            self.deposits_log = list(st.get("deposits_log", []))
            self.n_trades = int(st.get("n_trades", 0))
            self.reserved_account_usdt = float(st.get("reserved_account_usdt", 0.0))
            self.user_reserved_coin = float(st.get("user_reserved_coin", 0.0))
            self.active_bid_id = st.get("active_bid_id")
            self.active_bid_p = float(st.get("active_bid_p", 0.0))
            self.active_bid_q = float(st.get("active_bid_q", 0.0))
            self.active_ask_id = st.get("active_ask_id")
            self.active_ask_p = float(st.get("active_ask_p", 0.0))
            self.active_ask_q = float(st.get("active_ask_q", 0.0))
            self.slot2_ask_id = st.get("slot2_ask_id")
            self.slot2_ask_p = float(st.get("slot2_ask_p", 0.0))
            self.slot2_ask_q = float(st.get("slot2_ask_q", 0.0))
            self.extra_slots = list(st.get("extra_slots", []))
            self.tr_low_px = float(st.get("tr_low_px", 0.0))
            self.tr_low_qty = float(st.get("tr_low_qty", 0.0))
            self.tr_mid_px = float(st.get("tr_mid_px", 0.0))
            self.tr_mid_qty = float(st.get("tr_mid_qty", 0.0))
            self.tr_high_px = float(st.get("tr_high_px", self.avg_entry if self.pos_qty >= 1.95 else 0.0))
            self.tr_high_qty = float(st.get("tr_high_qty", self.pos_qty if self.pos_qty >= 1.95 else 0.0))
            self._reconcile_lifo_tranches()
            raw_b_slots = st.get("bid_slots", [])
            if isinstance(raw_b_slots, list) and len(raw_b_slots) == 12:
                for s_i in range(12):
                    item = raw_b_slots[s_i] if isinstance(raw_b_slots[s_i], dict) else {}
                    self.bid_slots[s_i] = {
                        "slot": s_i,
                        "id": item.get("id"),
                        "px": float(item.get("px", 0.0)),
                        "qty": float(item.get("qty", 0.0)),
                        "act_ts": float(item.get("act_ts", 0.0)),
                        "acc_fill": float(item.get("acc_fill", 0.0)),
                    }
            elif self.active_bid_id is not None:
                self.bid_slots[2] = {
                    "slot": 2,
                    "id": self.active_bid_id,
                    "px": float(self.active_bid_p),
                    "qty": float(self.active_bid_q),
                    "act_ts": time.time(),
                    "acc_fill": 0.0,
                }
            raw_a_slots = st.get("ask_slots", [])
            if isinstance(raw_a_slots, list) and len(raw_a_slots) == 12:
                for s_i in range(12):
                    item = raw_a_slots[s_i] if isinstance(raw_a_slots[s_i], dict) else {}
                    self.ask_slots[s_i] = {
                        "slot": s_i,
                        "id": item.get("id"),
                        "px": float(item.get("px", 0.0)),
                        "qty": float(item.get("qty", 0.0)),
                        "act_ts": float(item.get("act_ts", 0.0)),
                        "acc_fill": float(item.get("acc_fill", 0.0)),
                    }
            else:
                if self.active_ask_id is not None:
                    self.ask_slots[2] = {
                        "slot": 2,
                        "id": self.active_ask_id,
                        "px": float(self.active_ask_p),
                        "qty": float(self.active_ask_q),
                        "act_ts": time.time(),
                        "acc_fill": 0.0,
                    }
                if self.slot2_ask_id is not None:
                    self.ask_slots[4] = {
                        "slot": 4,
                        "id": self.slot2_ask_id,
                        "px": float(self.slot2_ask_p),
                        "qty": float(self.slot2_ask_q),
                        "act_ts": time.time(),
                        "acc_fill": 0.0,
                    }
            self.last_buy_fill_ts = float(st.get("last_buy_fill_ts", 0.0))
            self.split_done_for_pos = bool(st.get("split_done_for_pos", False))
            self.hold_sec = int(st.get("hold_sec", 120 if self.pos_qty >= 2.0 else 0))
            self.car_state = int(st.get("car_state", 0))
            self.car_sell_px = float(st.get("car_sell_px", 0.0))
            self.car_cycles = int(st.get("car_cycles", 0))
            self.cooldown_until_ts = float(st.get("cooldown_until_ts", 0.0))
            self.last_exit_ts = float(st.get("last_exit_ts", 0.0))
            self.last_exit_price = float(st.get("last_exit_price", 0.0))
            if self.pos_qty < 2.0:
                self.car_state = 0
            elif self.car_state == 1 and self.slot2_ask_id is None:
                self.car_state = 0
            elif self.car_state == 2 and self.active_bid_id is None and self.bot_cash_usd < 3.5:
                self.car_state = 0
        cur_key_fp = (
            hashlib.sha256(self.client.api_key.encode("utf-8")).hexdigest()[:12]
            if (self.client is not None and getattr(self.client, "api_key", ""))
            else ""
        )
        saved_key_fp = str(st.get("api_key_fp", "")).strip() if st else ""
        if saved_key_fp and cur_key_fp and saved_key_fp != cur_key_fp:
            raise RuntimeError(
                f"🚨 ACCOUNT MISMATCH GUARD: Текущий SAFETRADE_API_KEY (fp={cur_key_fp}) "
                f"не совпадает с привязанным к кошельку бота (fp={saved_key_fp})! Старт заблокирован."
            )
        self.api_key_fp = cur_key_fp or saved_key_fp
        self.bid_age_sec = 0
        self.bid_partial_filled = 0.0
        self.adverse_streak = 0
        b1_init = 0.0
        try:
            d_init = self.client.get_depth(self.market, limit=5)
            bids_init = d_init.get("bids", [])
            if bids_init:
                b1_init = float(bids_init[0][0])
        except Exception:
            pass
        self.sync_live_orders(b1_init)
        self.sync_account_balances(b1_init, init_mode=True)
        print(
            f"🛡️ Изолированный субсчет бота: кэш=${self.bot_cash_usd:.2f} USDT, поз={self.pos_qty:.4f} {self.coin.upper()} "
            f"(база капитала=${self.initial_budget_usd:.2f}, пополнения=${self.net_deposits_usd:+.2f}) | "
            f"личный резерв пользователя=${self.reserved_account_usdt:,.2f} USDT + {self.user_reserved_coin:,.4f} {self.coin.upper()}"
        )

    def _refresh_market_precision(self, verbose: bool = False) -> None:
        """Автоопределение биржевого шага цены (price_precision / exec_tick_size) из exchange_rules.json без искажения признакового tick_size."""
        rules_path = BASE_DIR / "data" / "metadata" / "exchange_rules.json"
        if not rules_path.exists():
            return
        try:
            mtime = float(rules_path.stat().st_mtime)
            if not verbose and mtime <= float(getattr(self, "_rules_mtime", 0.0)) + 0.5:
                return
            with open(rules_path, "r", encoding="utf-8") as rf:
                rules_doc = json.load(rf)
            self._rules_mtime = mtime
            st_mkt = (rules_doc.get("safetrade") or {}).get(self.market) or {}
            if st_mkt and str(st_mkt.get("state", "enabled")).lower() == "enabled":
                new_pp = int(st_mkt.get("price_precision", self.price_precision))
                new_ap = int(st_mkt.get("amount_precision", getattr(self, "amount_precision", 4)))
                new_min = float(st_mkt.get("min_amount", getattr(self, "min_order_amount", 2.0)) or 2.0)
                if 1 <= new_pp <= 8:
                    old_exec = getattr(self, "exec_tick_size", self.tick_size)
                    self.price_precision = new_pp
                    self.amount_precision = max(0, min(8, new_ap))
                    self.min_order_amount = max(0.01, new_min)
                    self.exec_tick_size = round(10.0 ** (-new_pp), 8)
                    if verbose or abs(self.exec_tick_size - old_exec) > 1e-9:
                        print(
                            f"📐 [MARKET RULES] {self.market}: price_precision={self.price_precision} "
                            f"(exec_tick=${self.exec_tick_size:.{self.price_precision}f}, feat_tick=${self.tick_size:.2f}, "
                            f"amount_prec={self.amount_precision}, min_amount={self.min_order_amount})"
                        )
        except Exception:
            pass


    def maybe_hot_reload_champion(self, force: bool = False):
        """Бесшовная горячая подгрузка чемпиона Order-4 v2 (160D) или fallback Order-3 без рестарта."""
        self._refresh_market_precision(verbose=False)
        o4_p = getattr(self, "o4_passport_path", None)
        if o4_p is not None and o4_p.exists() and (o4_p.parent / "live_head").exists():
            try:
                cur_o4_mt = float(o4_p.stat().st_mtime)
                if force or not getattr(self, "order4_mode", False) or cur_o4_mt > float(getattr(self, "o4_passport_mtime", 0.0)) + 0.5:
                    from _tools.order4_live_bridge import Order4LiveEngine
                    old_eng = getattr(self, "order4_engine", None)
                    new_eng = Order4LiveEngine(passport_path=o4_p, live_head_dir=o4_p.parent / "live_head")
                    if old_eng is not None and len(old_eng.mid_ring) > 0:
                        new_eng.mid_ring = old_eng.mid_ring
                        new_eng.spr_ring = old_eng.spr_ring
                        new_eng.sv_ring = old_eng.sv_ring
                        new_eng.bv_ring = old_eng.bv_ring
                        new_eng.cross_s_ring = old_eng.cross_s_ring
                        new_eng.n_seen = old_eng.n_seen
                        new_eng.ema_5m = old_eng.ema_5m
                        if hasattr(old_eng, "cr2h_ring"):
                            new_eng.cr2h_ring = old_eng.cr2h_ring
                            new_eng.cr6h_ring = old_eng.cr6h_ring
                            new_eng.pmp30m_ring = old_eng.pmp30m_ring
                            new_eng.ev_ring = getattr(old_eng, "ev_ring", new_eng.ev_ring)
                            new_eng._last_ev_raw = getattr(old_eng, "_last_ev_raw", None)
                            new_eng._last_ev_t = getattr(old_eng, "_last_ev_t", -1)
                            new_eng._last_ev_mid = getattr(old_eng, "_last_ev_mid", 0.0)
                            new_eng.c2_until = getattr(old_eng, "c2_until", -1)
                            new_eng._pred_warmed = getattr(old_eng, "_pred_warmed", False)
                    else:
                        d_csv = BASE_DIR / "data" / "realtime" / "prlusdt" / "depth.csv"
                        n_w = new_eng.warmup_from_realtime_depth_csv(d_csv)
                        print(f"🚀 [ORDER-4 v2 WARMUP] Прогрето {n_w} тиков стакана (ema_5m={new_eng.ema_5m or 0.0:.4f})")
                    self.order4_engine = new_eng
                    self.order4_mode = True
                    self.order3_mode = True
                    self.o4_passport_mtime = cur_o4_mt
                    is_o10 = bool(getattr(new_eng, "enable_order10", False))
                    is_o9 = bool(getattr(new_eng, "enable_order9", False))
                    is_o8 = bool(getattr(new_eng, "enable_order8", False))
                    is_ct = int(getattr(new_eng.params, "enable_calm_turbo", 0)) == 1
                    if is_o10:
                        hl_tag = "HOT-RELOAD ORDER-10 APEX"
                        hl_desc = f"{new_eng.n_slots}-Slot EVQueue + Bleed={new_eng.en_slow_bleed} + EvSeqW={new_eng.evseq_weight:.2f} + FastNumba"
                    elif is_o9:
                        hl_tag = "HOT-RELOAD ORDER-9 SOVEREIGN"
                        hl_desc = "160D->38D TeacherBlend 3-Regime + SmartAsk + ShmBus"
                    elif is_o8:
                        hl_tag = "HOT-RELOAD ORDER-8 TRINITY"
                        hl_desc = "160D->38D TeacherBlend 3-Regime (Storm/Calm/Bull)"
                    elif is_ct:
                        hl_tag = "HOT-RELOAD ORDER-6 CALMTURBO-BOLD"
                        hl_desc = "160D->29D CalmTurbo Queue-Lock + Deadlock-Proof"
                    else:
                        hl_tag = "HOT-RELOAD ORDER-5 STAGE-A"
                        hl_desc = "160D->26D Full-Spread Carousel"
                    print(
                        f"🔥 [{hl_tag}] Загружен {hl_desc} "
                        f"(V0={new_eng.params.shares[0]*100:.1f}%, ask_uc={new_eng.params.ask_undercut_frac:.2f}) из {o4_p.name}!"
                    )
                return
            except Exception as e_o4:
                print(f"  ⚠️ [ORDER-4 HOT-RELOAD WARN]: {e_o4}")
        ckpt_p = getattr(self, "rel_ckpt_path", None)
        if ckpt_p is None or not ckpt_p.exists():
            return
        try:
            cur_mtime = float(ckpt_p.stat().st_mtime)
            if not force and cur_mtime <= float(getattr(self, "rel_ckpt_mtime", 0.0)) + 0.5:
                return
            import torch
            from _tools.order3_live_bridge import Order3LiveInferenceEngine
            rel_ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            self.order3_mode = True
            self.order3_engine = Order3LiveInferenceEngine(checkpoint_path=ckpt_p, device="cpu")
            self.rel_ckpt_mtime = cur_mtime
            in_d = int(rel_ck["w1"].shape[0]) if "w1" in rel_ck else int(rel_ck.get("in_dim", 206))
            print(
                f"🔥 [HOT-RELOAD ORDER-3 CHAMPION] Загружен непрерывный {in_d}D Order-3 Чемпион "
                f"({rel_ck.get('arch_version', 'order3_v2')}, tag={rel_ck.get('champ_tag', rel_ck.get('lesson', 'v1'))}) "
                f"из {ckpt_p.name}!"
            )
        except Exception as e_hr:
            print(f"  ⚠️ [HOT-RELOAD WARN]: {e_hr}")

    def _refresh_legacy_slot_mirrors(self):
        if not self.is_24slot_active:
            return

        act_b = [s for s in self.bid_slots if s.get("id") is not None and float(s.get("qty", 0.0)) > 1e-4]
        if act_b:
            act_b.sort(key=lambda x: (-float(x.get("px", 0.0)), int(x.get("slot", 0))))
            top_b = act_b[0]
            self.active_bid_id = top_b["id"]
            self.active_bid_p = float(top_b["px"])
            self.active_bid_q = float(sum(float(x.get("qty", 0.0)) for x in act_b))
        else:
            self.active_bid_id, self.active_bid_p, self.active_bid_q = None, 0.0, 0.0

        act_a = [s for s in self.ask_slots if s.get("id") is not None and float(s.get("qty", 0.0)) > 1e-4]
        if act_a:
            act_a.sort(key=lambda x: (float(x.get("px", 0.0)), int(x.get("slot", 0))))
            top_a = act_a[0]
            self.active_ask_id = top_a["id"]
            self.active_ask_p = float(top_a["px"])
            self.active_ask_q = float(top_a["qty"])
            if len(act_a) >= 2:
                sec_a = act_a[1]
                self.slot2_ask_id = sec_a["id"]
                self.slot2_ask_p = float(sec_a["px"])
                self.slot2_ask_q = float(sec_a["qty"])
            else:
                self.slot2_ask_id, self.slot2_ask_p, self.slot2_ask_q = None, 0.0, 0.0
        else:
            self.active_ask_id, self.active_ask_p, self.active_ask_q = None, 0.0, 0.0
            self.slot2_ask_id, self.slot2_ask_p, self.slot2_ask_q = None, 0.0, 0.0

    def _reconcile_lifo_tranches(self):
        """
        Поддерживает строгий инвариант 3-уровневого LIFO-стека [tr_low, tr_mid, tr_high]:
        1) При пустой позиции (< 1.95 PRL) все транши обнуляются.
        2) Сумма траншей никогда не превышает pos_qty (исключает фантомный low_tr > pos_qty после внешней сверки).
        3) При распродаже нижнего транша (< 1.95 PRL) и наличии mid_tranche >= 1.95 PRL выполняется всплытие mid -> low.
        """
        if self.pos_qty < 1.95:
            self.tr_low_px, self.tr_low_qty = 0.0, 0.0
            self.tr_mid_px, self.tr_mid_qty = 0.0, 0.0
            self.tr_high_px, self.tr_high_qty = 0.0, 0.0
            return

        ref_px = self.avg_entry if self.avg_entry > 0.0 else max(self.tr_high_px, self.tr_mid_px, self.tr_low_px, self.tick_size)
        self.tr_low_qty = max(0.0, float(getattr(self, "tr_low_qty", 0.0)))
        self.tr_mid_qty = max(0.0, float(getattr(self, "tr_mid_qty", 0.0)))
        self.tr_high_qty = max(0.0, float(getattr(self, "tr_high_qty", 0.0)))
        if self.tr_low_qty <= 1e-4 or self.tr_low_px <= 0.0:
            self.tr_low_qty, self.tr_low_px = 0.0, 0.0
        if self.tr_mid_qty <= 1e-4 or self.tr_mid_px <= 0.0:
            self.tr_mid_qty, self.tr_mid_px = 0.0, 0.0
        if self.tr_high_qty <= 1e-4 or self.tr_high_px <= 0.0:
            self.tr_high_qty, self.tr_high_px = 0.0, 0.0

        # Сверху вниз подрезаем избыток или доливаем недостачу в core (tr_high), чтобы сумма точно равнялась pos_qty
        rem_cap = float(self.pos_qty)
        if self.tr_low_qty > rem_cap:
            self.tr_low_qty = rem_cap
        rem_cap = max(0.0, rem_cap - self.tr_low_qty)
        if self.tr_mid_qty > rem_cap:
            self.tr_mid_qty = rem_cap
        rem_cap = max(0.0, rem_cap - self.tr_mid_qty)
        if abs(self.tr_high_qty - rem_cap) > 1e-4:
            if rem_cap > 1e-4 and self.tr_high_px <= 0.0:
                used_cost = self.tr_low_qty * self.tr_low_px + self.tr_mid_qty * self.tr_mid_px
                tot_cost = self.pos_qty * ref_px
                self.tr_high_px = max(self.tick_size, (tot_cost - used_cost) / rem_cap) if tot_cost > used_cost else ref_px
            self.tr_high_qty = rem_cap
            if self.tr_high_qty <= 1e-4:
                self.tr_high_px = 0.0

        # Автоматическое всплытие mid_tranche -> low_tranche, когда нижний транш < 1.95 PRL
        if self.tr_low_qty < 1.95 and self.tr_mid_qty >= 1.95:
            prom_q = self.tr_low_qty + self.tr_mid_qty
            self.tr_low_px = (
                (self.tr_low_qty * self.tr_low_px + self.tr_mid_qty * self.tr_mid_px) / prom_q
                if self.tr_low_qty > 1e-4 else self.tr_mid_px
            )
            self.tr_low_qty = prom_q
            self.tr_mid_qty, self.tr_mid_px = 0.0, 0.0
        elif 0.0 < self.tr_low_qty < 1.95:
            # Склеиваем микро-пыль нижнего транша в верхний/средний
            if self.tr_high_qty > 1e-4:
                tot_h = self.tr_high_qty + self.tr_low_qty
                self.tr_high_px = (self.tr_high_qty * self.tr_high_px + self.tr_low_qty * self.tr_low_px) / tot_h
                self.tr_high_qty = tot_h
            else:
                self.tr_high_qty = self.tr_low_qty
                self.tr_high_px = self.tr_low_px
            self.tr_low_qty, self.tr_low_px = 0.0, 0.0

        # Если tr_low_px оказался не дешевле avg_entry (размылся выше средней), переносим его в core (tr_high)
        if self.tr_low_qty > 1e-4 and self.avg_entry > 0.0 and self.tr_low_px >= self.avg_entry - 0.05 * self.tick_size:
            if self.tr_mid_qty >= 1.95 and self.tr_mid_px < self.avg_entry - 0.1 * self.tick_size:
                # Меняем местами с более дешевым mid_tranche
                self.tr_low_px, self.tr_mid_px = self.tr_mid_px, self.tr_low_px
                self.tr_low_qty, self.tr_mid_qty = self.tr_mid_qty, self.tr_low_qty
            else:
                tot_h = self.tr_high_qty + self.tr_low_qty
                self.tr_high_px = (
                    (self.tr_high_qty * (self.tr_high_px or ref_px) + self.tr_low_qty * self.tr_low_px) / tot_h
                    if tot_h > 1e-4 else ref_px
                )
                self.tr_high_qty = tot_h
                self.tr_low_qty, self.tr_low_px = 0.0, 0.0

    def _save_wallet(self):
        self._refresh_legacy_slot_mirrors()
        payload = {
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "api_key_fp": str(getattr(self, "api_key_fp", "")),
            "initial_budget_usd": round(self.initial_budget_usd, 6),
            "base_1023_applied": bool(getattr(self, "base_1023_applied", True)),
            "bot_cash_usd": round(self.bot_cash_usd, 6),
            "pos_qty": round(self.pos_qty, 6),
            "avg_entry": round(self.avg_entry, 6),
            "hold_sec": int(self.hold_sec),
            "realized_pnl_usd": round(self.realized_pnl_usd, 6),
            "net_deposits_usd": round(self.net_deposits_usd, 6),
            "deposits_log": self.deposits_log[-50:],
            "n_trades": int(self.n_trades),
            "reserved_account_usdt": round(self.reserved_account_usdt, 6),
            "user_reserved_coin": round(self.user_reserved_coin, 6),
            "active_bid_id": self.active_bid_id,
            "active_bid_p": round(self.active_bid_p, 4),
            "active_bid_q": round(self.active_bid_q, 4),
            "active_ask_id": self.active_ask_id,
            "active_ask_p": round(self.active_ask_p, 4),
            "active_ask_q": round(self.active_ask_q, 4),
            "slot2_ask_id": self.slot2_ask_id,
            "slot2_ask_p": round(self.slot2_ask_p, 4),
            "slot2_ask_q": round(self.slot2_ask_q, 4),
            "extra_slots": getattr(self, "extra_slots", []),
            "bid_slots": getattr(self, "bid_slots", []),
            "ask_slots": getattr(self, "ask_slots", []),
            "tr_low_px": round(float(getattr(self, "tr_low_px", 0.0)), 6),
            "tr_low_qty": round(float(getattr(self, "tr_low_qty", 0.0)), 6),
            "tr_mid_px": round(float(getattr(self, "tr_mid_px", 0.0)), 6),
            "tr_mid_qty": round(float(getattr(self, "tr_mid_qty", 0.0)), 6),
            "tr_high_px": round(float(getattr(self, "tr_high_px", 0.0)), 6),
            "tr_high_qty": round(float(getattr(self, "tr_high_qty", 0.0)), 6),
            "last_buy_fill_ts": round(float(getattr(self, "last_buy_fill_ts", 0.0)), 3),
            "split_done_for_pos": bool(self.split_done_for_pos),
            "car_state": int(getattr(self, "car_state", 0)),
            "car_sell_px": round(float(getattr(self, "car_sell_px", 0.0)), 4),
            "car_cycles": int(getattr(self, "car_cycles", 0)),
            "cooldown_until_ts": round(float(getattr(self, "cooldown_until_ts", 0.0)), 3),
            "last_exit_ts": round(float(getattr(self, "last_exit_ts", 0.0)), 3),
            "last_exit_price": round(float(getattr(self, "last_exit_price", 0.0)), 4),
        }
        try:
            self.wallet_file.parent.mkdir(parents=True, exist_ok=True)
            tmp_file = self.wallet_file.with_name(f"{self.wallet_file.name}.tmp.{os.getpid()}")
            bak_file = self.wallet_file.with_suffix(".json.bak")
            content = json.dumps(payload, indent=2)
            tmp_file.write_text(content, encoding="utf-8")
            if self.wallet_file.exists():
                try:
                    os.replace(self.wallet_file, bak_file)
                except Exception:
                    pass
            os.replace(tmp_file, self.wallet_file)
        except Exception as e:
            print(f"❌ Ошибка атомарной записи кошелька {self.wallet_file.name}: {e}")

    def _sync_24slot_orders(self, b1: float, count_hold: bool = False, pre_fetched_orders: dict = None, allow_network: bool = True):
        if count_hold and self.pos_qty > 1e-4:
            self.hold_sec += 1
            if b1 > 0:
                self.peak_bid = max(self.peak_bid, self.avg_entry, b1)

        if pre_fetched_orders is None and (not allow_network or time.monotonic() < float(getattr(self, "_api_cooldown_until", 0.0))):
            return

        active_oids = [
            s["id"] for s in (self.bid_slots + self.ask_slots)
            if s.get("id") is not None
        ]
        if not active_oids:
            self._refresh_legacy_slot_mirrors()
            return

        oid_map = dict(pre_fetched_orders) if pre_fetched_orders else {}
        failed_oids: set = set()
        missing_for_open = [oid for oid in active_oids if oid not in oid_map]
        if allow_network and len(missing_for_open) >= 1:
            try:
                open_list = self.client.get_open_orders(self.market)
                self._api_err_streak = 0
                for o_item in open_list:
                    oid_k = o_item.get("id")
                    if oid_k is not None:
                        oid_map[oid_k] = o_item
            except Exception as e_open:
                msg_o = str(e_open)
                if any(k in msg_o for k in ("500", "502", "503", "504", "52", "599", "timed out", "timeout", "curl", "connect")):
                    st_cnt = int(getattr(self, "_api_err_streak", 0)) + 1
                    self._api_err_streak = st_cnt
                    cd_s = min(6.0, 1.5 * (1.5 ** max(0, st_cnt - 1)))
                    self._api_cooldown_until = time.monotonic() + cd_s
                    print(f"  ⏳ [API CIRCUIT-BREAKER] SafeTrade сбой, пауза синка {cd_s:.1f}s ({msg_o[:75]})", flush=True)
                    return

        still_missing = [oid for oid in active_oids if oid not in oid_map]
        if allow_network and len(still_missing) > 1:
            def _fetch_one(m_oid):
                try:
                    return (m_oid, self.client.get_order(m_oid))
                except Exception:
                    return (m_oid, None)
            for m_oid, m_ord in self._io_pool.map(_fetch_one, still_missing):
                if m_ord is not None:
                    oid_map[m_oid] = m_ord
                else:
                    failed_oids.add(m_oid)

        had_any_fill = False
        had_any_change = False

        # 1. Синхронизация 12 Bid-слотов (0..11)
        for s_idx, slot in enumerate(self.bid_slots):
            oid = slot.get("id")
            if oid is None:
                continue
            try:
                o = oid_map.get(oid)
                if o is None:
                    if not allow_network or oid in failed_oids:
                        continue
                    o = self.client.get_order(oid)
                filled = float(o.get("filled_amount", 0.0))
                orig_q = float(o.get("origin_amount", slot.get("qty", 0.0)))
                st = str(o.get("state", "")).lower()
                prev_acc = float(slot.get("acc_fill", 0.0))
                d_fill = max(0.0, filled - prev_acc)

                if ((st == "wait" and (d_fill >= 2.0 or (bool(getattr(self, "order3_mode", False)) and d_fill > 1e-4))) or (st in ("done", "cancel") and d_fill > 1e-4)):
                    px = float(o.get("avg_price", 0.0)) or float(o.get("price", slot.get("px", b1)))
                    fee_rate = float(o.get("maker_fee", 0.001) or 0.001)
                    cost = d_fill * px
                    net_d = math.floor(d_fill * (1.0 - fee_rate) * 10000.0) / 10000.0
                    if net_d > 0.0:
                        self._reconcile_lifo_tranches()
                        was_flat = self.pos_qty < 1.95
                        old_q = self.pos_qty
                        old_avg = self.avg_entry
                        if was_flat:
                            self.tr_high_px = px
                            self.tr_high_qty = net_d
                            self.tr_mid_px, self.tr_mid_qty = 0.0, 0.0
                            self.tr_low_px, self.tr_low_qty = 0.0, 0.0
                            self.hold_sec = 0
                        elif self.tr_low_qty <= 1e-4:
                            if px <= old_avg - 0.35 * self.tick_size:
                                self.tr_low_px = px
                                self.tr_low_qty = net_d
                            elif old_q >= 1.95 and px >= old_avg + 0.35 * self.tick_size:
                                self.tr_low_px = old_avg
                                self.tr_low_qty = old_q
                                self.tr_high_px = px
                                self.tr_high_qty = net_d
                            else:
                                new_h_q = self.tr_high_qty + net_d
                                self.tr_high_px = (self.tr_high_qty * (self.tr_high_px or old_avg) + net_d * px) / max(1e-6, new_h_q)
                                self.tr_high_qty = new_h_q
                        else:
                            # Уже есть нижний транш tr_low: проверяем более глубокое дно (deeper_dip), тот же уровень (same_low) или средний эшелон (mid_dip)
                            if px < self.tr_low_px - 0.35 * self.tick_size:
                                pushed_m_q = self.tr_mid_qty + self.tr_low_qty
                                self.tr_mid_px = (self.tr_mid_qty * self.tr_mid_px + self.tr_low_qty * self.tr_low_px) / max(1e-6, pushed_m_q)
                                self.tr_mid_qty = pushed_m_q
                                self.tr_low_px = px
                                self.tr_low_qty = net_d
                            elif abs(px - self.tr_low_px) <= 0.35 * self.tick_size:
                                new_l_q = self.tr_low_qty + net_d
                                self.tr_low_px = (self.tr_low_qty * self.tr_low_px + net_d * px) / max(1e-6, new_l_q)
                                self.tr_low_qty = new_l_q
                            elif px <= old_avg - 0.35 * self.tick_size:
                                new_m_q = self.tr_mid_qty + net_d
                                self.tr_mid_px = (self.tr_mid_qty * self.tr_mid_px + net_d * px) / max(1e-6, new_m_q)
                                self.tr_mid_qty = new_m_q
                            else:
                                new_h_q = self.tr_high_qty + net_d
                                self.tr_high_px = (self.tr_high_qty * (self.tr_high_px or old_avg) + net_d * px) / max(1e-6, new_h_q)
                                self.tr_high_qty = new_h_q

                        self.bot_cash_usd = max(0.0, self.bot_cash_usd - cost)
                        self.avg_entry = (self.pos_qty * self.avg_entry + net_d * px) / max(1e-6, self.pos_qty + net_d)
                        self.pos_qty = math.floor((self.pos_qty + net_d) * 10000.0) / 10000.0
                        self._reconcile_lifo_tranches()
                        self.ex_coin_free = max(0.0, self.ex_coin_free + net_d)
                        self.peak_bid = max(self.peak_bid, px, b1 if b1 > 0 else px)
                        self.last_buy_fill_ts = time.time()
                        if getattr(self, "order4_mode", False) and getattr(self, "order4_engine", None) is not None:
                            self.order4_engine.on_live_slot_fill("buy", s_idx, d_fill, px, fee_rate, self.last_buy_fill_ts)
                        slot["acc_fill"] = filled
                        slot["qty"] = max(0.0, orig_q - filled)
                        had_any_fill = True
                        had_any_change = True
                        print(
                            f"  🟢 [24-SLOT FILL BID #{s_idx:02d}] +{net_d:.4f} PRL @ ${px:.2f} | "
                            f"Поз={self.pos_qty:.4f} PRL (avg=${self.avg_entry:.4f}, low_tr={self.tr_low_qty:.1f}@${self.tr_low_px:.2f}, mid_tr={self.tr_mid_qty:.1f}@${self.tr_mid_px:.2f}) | "
                            f"Кэш=${self.bot_cash_usd:.2f} | px4={px:.4f} id={oid} t={_msk_ms()}"
                        )
                if st in ("done", "cancel"):
                    if st == "cancel" and d_fill <= 1e-4:
                        print(f"  ✖️ [24-SLOT SYNC-CLEARED BID #{s_idx:02d}] id={oid} state=cancel filled={filled:.4f} | t={_msk_ms()}")
                    slot["id"] = None
                    slot["px"] = 0.0
                    slot["qty"] = 0.0
                    slot["act_ts"] = 0.0
                    slot["acc_fill"] = 0.0
                    had_any_change = True
                elif st == "wait":
                    slot["qty"] = max(0.0, orig_q - filled)
            except Exception as e_b:
                print(f"  ⚠️ [24-SLOT SYNC BID #{s_idx:02d} WARN] id={oid}: {e_b}")

        # 2. Синхронизация 12 Ask-слотов (0..11)
        for s_idx, slot in enumerate(self.ask_slots):
            oid = slot.get("id")
            if oid is None:
                continue
            try:
                o = oid_map.get(oid)
                if o is None:
                    if not allow_network or oid in failed_oids:
                        continue
                    o = self.client.get_order(oid)
                filled = float(o.get("filled_amount", 0.0))
                orig_q = float(o.get("origin_amount", slot.get("qty", 0.0)))
                st = str(o.get("state", "")).lower()
                prev_acc = float(slot.get("acc_fill", 0.0))
                d_fill = max(0.0, filled - prev_acc)

                if ((st == "wait" and (d_fill >= 2.0 or (bool(getattr(self, "order3_mode", False)) and d_fill > 1e-4))) or (st in ("done", "cancel") and d_fill > 1e-4)):
                    self._reconcile_lifo_tranches()
                    exec_vol = float(o.get("executed_volume", o.get("funds_received", 0.0)) or 0.0)
                    lim_px = float(o.get("price", slot.get("px", b1)) or b1)
                    px = float(o.get("avg_price", 0.0) or 0.0) or (
                        (exec_vol / filled) if (exec_vol > 0.0 and filled > 1e-6) else (max(lim_px, b1) if (b1 > 0.0 and lim_px < 0.96 * b1) else lim_px)
                    )
                    fee_rate = float(o.get("maker_fee", 0.001) or 0.001)
                    proceeds = d_fill * px * (1.0 - fee_rate)
                    # 3-уровневый LIFO учет списания себестоимости (сначала tr_low -> tr_mid для LIFO-слотов, остальное из core tr_high)
                    is_lifo_slot = (2 <= s_idx < 6) if getattr(self, "l7_allow_scratch", False) else (s_idx < 6)
                    from_low = min(d_fill, self.tr_low_qty) if is_lifo_slot else 0.0
                    rem_lifo = max(0.0, d_fill - from_low) if is_lifo_slot else 0.0
                    from_mid = min(rem_lifo, self.tr_mid_qty)
                    from_high = max(0.0, d_fill - from_low - from_mid)
                    if from_high > self.tr_high_qty + 1e-4:
                        spill = from_high - self.tr_high_qty
                        from_high = self.tr_high_qty
                        extra_mid = min(spill, max(0.0, self.tr_mid_qty - from_mid))
                        from_mid += extra_mid
                        spill -= extra_mid
                        from_low += min(spill, max(0.0, self.tr_low_qty - from_low))

                    fallback_ref = self.avg_entry if self.avg_entry > 0.0 else px
                    low_ref = self.tr_low_px if self.tr_low_px > 0.0 else fallback_ref
                    mid_ref = self.tr_mid_px if self.tr_mid_px > 0.0 else fallback_ref
                    high_ref = self.tr_high_px if self.tr_high_px > 0.0 else fallback_ref
                    cost_basis = ((from_low * low_ref) + (from_mid * mid_ref) + (from_high * high_ref)) / max(1e-6, 1.0 - fee_rate)
                    pnl = proceeds - cost_basis

                    self.tr_low_qty = max(0.0, self.tr_low_qty - from_low)
                    self.tr_mid_qty = max(0.0, self.tr_mid_qty - from_mid)
                    self.tr_high_qty = max(0.0, self.tr_high_qty - from_high)
                    self.bot_cash_usd += proceeds
                    self.realized_pnl_usd += pnl
                    self.pos_qty = max(0.0, math.floor((self.pos_qty - d_fill) * 10000.0) / 10000.0)
                    if self.pos_qty < 1.95:
                        self.pos_qty, self.avg_entry, self.hold_sec, self.peak_bid = 0.0, 0.0, 0, 0.0
                        self._reconcile_lifo_tranches()
                    else:
                        rem_tr_q = self.tr_low_qty + self.tr_mid_qty + self.tr_high_qty
                        if rem_tr_q > 1e-4:
                            self.avg_entry = (
                                self.tr_low_qty * low_ref
                                + self.tr_mid_qty * mid_ref
                                + self.tr_high_qty * high_ref
                            ) / rem_tr_q
                        self._reconcile_lifo_tranches()
                    self.n_trades += 1
                    self.last_exit_ts = time.time()
                    self.last_exit_price = float(px)
                    if getattr(self, "order4_mode", False) and getattr(self, "order4_engine", None) is not None:
                        self.order4_engine.on_live_slot_fill("sell", s_idx, d_fill, px, fee_rate, self.last_exit_ts)
                    slot["acc_fill"] = filled
                    slot["qty"] = max(0.0, orig_q - filled)
                    had_any_fill = True
                    had_any_change = True
                    print(
                        f"  💰 [24-SLOT FILL ASK #{s_idx:02d}] -{d_fill:.4f} PRL @ ${px:.2f} | "
                        f"PnL={pnl:+.4f}$ | Остаток поз={self.pos_qty:.4f} PRL (avg=${self.avg_entry:.4f}, low_tr={self.tr_low_qty:.1f}@${self.tr_low_px:.2f}) | "
                        f"Кэш=${self.bot_cash_usd:.2f} | px4={px:.4f} id={oid} t={_msk_ms()}"
                    )
                if st in ("done", "cancel"):
                    if st == "cancel" and d_fill <= 1e-4:
                        print(f"  ✖️ [24-SLOT SYNC-CLEARED ASK #{s_idx:02d}] id={oid} state=cancel filled={filled:.4f} | t={_msk_ms()}")
                    slot["id"] = None
                    slot["px"] = 0.0
                    slot["qty"] = 0.0
                    slot["act_ts"] = 0.0
                    slot["acc_fill"] = 0.0
                    had_any_change = True
                elif st == "wait":
                    slot["qty"] = max(0.0, orig_q - filled)
            except Exception as e_a:
                print(f"  ⚠️ [24-SLOT SYNC ASK #{s_idx:02d} WARN] id={oid}: {e_a}")

        self._refresh_legacy_slot_mirrors()
        if had_any_fill:
            if allow_network:
                self.sync_account_balances(b1, from_trade_fill=True)
            else:
                self.request_bg_sync(need_bal=True)
        if had_any_change or had_any_fill:
            self._save_wallet()


    @property
    def is_24slot_active(self) -> bool:
        return bool(getattr(self, "order3_mode", False))

    def request_bg_sync(self, need_orders: bool = False, need_bal: bool = False):
        if self.mode != "live" or self.client is None:
            return
        if not hasattr(self, "_bg_sync_lock"):
            import threading
            self._bg_sync_lock = threading.Lock()
            self._sync_req_evt = threading.Event()
            self._bg_want_orders, self._bg_want_bal = False, False
            self._bg_orders_snap, self._bg_bals_snap = None, None
        with self._bg_sync_lock:
            self._bg_want_orders = self._bg_want_orders or bool(need_orders)
            self._bg_want_bal = self._bg_want_bal or bool(need_bal)
            if not hasattr(self, "_bg_worker_started"):
                self._bg_sync_stop = False
                self._bg_worker_started = True
                import threading
                threading.Thread(target=self._async_order_balance_worker, daemon=True).start()
        self._sync_req_evt.set()

    def apply_bg_sync(self, b1: float):
        if self.mode != "live" or not hasattr(self, "_bg_sync_lock"):
            return
        with self._bg_sync_lock:
            o_snap, self._bg_orders_snap = self._bg_orders_snap, None
            b_snap, self._bg_bals_snap = self._bg_bals_snap, None
        if o_snap is not None and self.is_24slot_active:
            self._sync_24slot_orders(b1, count_hold=False, pre_fetched_orders=o_snap, allow_network=False)
        if b_snap is not None:
            self.sync_account_balances(b1, pre_fetched_balances=b_snap)

    def _async_order_balance_worker(self):
        while not getattr(self, "_bg_sync_stop", False):
            self._sync_req_evt.wait(timeout=1.0)
            self._sync_req_evt.clear()
            with self._bg_sync_lock:
                want_o, self._bg_want_orders = self._bg_want_orders, False
                want_b, self._bg_want_bal = self._bg_want_bal, False
            if (not want_o and not want_b) or time.monotonic() < float(getattr(self, "_api_cooldown_until", 0.0)):
                continue
            if want_o and self.is_24slot_active:
                active_oids = [s["id"] for s in (self.bid_slots + self.ask_slots) if s.get("id") is not None]
                if active_oids:
                    try:
                        oid_map = {o["id"]: o for o in self.client.get_open_orders(self.market) if o.get("id") is not None}
                        self._api_err_streak = 0
                        still_miss = [oid for oid in active_oids if oid not in oid_map]
                        if still_miss:
                            for m_oid, m_ord in self._io_pool.map(lambda m: (m, self._safe_get_order(m)), still_miss):
                                if m_ord is not None:
                                    oid_map[m_oid] = m_ord
                        with self._bg_sync_lock:
                            self._bg_orders_snap = oid_map
                    except Exception as e_bg:
                        msg_o = str(e_bg)
                        if any(k in msg_o for k in ("500", "502", "503", "504", "52", "599", "timed out", "timeout", "curl", "connect")):
                            st_cnt = int(getattr(self, "_api_err_streak", 0)) + 1
                            self._api_err_streak = st_cnt
                            cd_s = min(6.0, 1.5 * (1.5 ** max(0, st_cnt - 1)))
                            self._api_cooldown_until = time.monotonic() + cd_s
                            print(f"  ⏳ [API CIRCUIT-BREAKER] SafeTrade сбой, пауза фонового синка {cd_s:.1f}s ({msg_o[:75]})", flush=True)
            if want_b:
                try:
                    bals = self.client.get_spot_balances()
                    with self._bg_sync_lock:
                        self._bg_bals_snap = bals
                except Exception:
                    pass

    def _safe_get_order(self, oid):
        try:
            return self.client.get_order(oid)
        except Exception:
            return None

    def _start_private_ws_listener(self):
        if self.mode != "live" or self.client is None or getattr(self.client, "use_vps_bridge", True):
            return
        if getattr(self, "_pws_started", False):
            return
        import threading
        self._pws_started = True
        self._ws_last_ok_mono = 0.0
        self._ws_event_seq = 0
        threading.Thread(target=self._async_private_ws_worker, daemon=True).start()

    def _async_private_ws_worker(self):
        from curl_cffi import Curl, CurlOpt, CurlHttpVersion, CurlWsFlag
        sub_b = json.dumps({"event": "subscribe", "streams": ["order", "trade", "balance"]}).encode("utf-8")
        backoff = 2.0
        while not getattr(self, "_bg_sync_stop", False):
            curl = None
            try:
                with self.client._req_lock:
                    hdr_d = self.client._auth_headers()
                hdrs = [f"{k}: {v}".encode("utf-8") for k, v in hdr_d.items() if k.lower() != "content-type"]
                curl = Curl()
                curl.impersonate("chrome120")
                curl.setopt(CurlOpt.URL, b"wss://safe.trade/api/v2/websocket/private")
                curl.setopt(CurlOpt.IPRESOLVE, 1)
                curl.setopt(CurlOpt.HTTP_VERSION, CurlHttpVersion.V1_1)
                curl.setopt(CurlOpt.CONNECT_ONLY, 2)
                curl.setopt(CurlOpt.HTTPHEADER, hdrs)
                curl.perform()
                curl.ws_send(sub_b, CurlWsFlag.TEXT)
                self._ws_last_ok_mono = time.monotonic()
                last_ping = self._ws_last_ok_mono
                backoff = 2.0
                print("🔌 [PRIVATE WS] Подключён wss://safe.trade/api/v2/websocket/private (order/trade/balance)", flush=True)
                while not getattr(self, "_bg_sync_stop", False):
                    try:
                        raw, _ = curl.ws_recv()
                        now_m = time.monotonic()
                        self._ws_last_ok_mono = now_m
                        if raw:
                            try:
                                msg = json.loads(raw.decode("utf-8", errors="ignore"))
                                if isinstance(msg, dict) and any(k in msg for k in ("order", "trade", "balance")):
                                    self._ws_event_seq = int(getattr(self, "_ws_event_seq", 0)) + 1
                                    self.request_bg_sync(need_orders=True, need_bal=("trade" in msg or "balance" in msg))
                            except Exception:
                                pass
                    except Exception as e_r:
                        if getattr(e_r, "code", 0) == 81 or "(81)" in str(e_r):
                            now_m = time.monotonic()
                            sil = now_m - self._ws_last_ok_mono
                            if sil >= 45.0:
                                raise RuntimeError(f"WS silence {sil:.1f}s")
                            if (now_m - last_ping) >= 20.0:
                                curl.ws_send(sub_b, CurlWsFlag.TEXT)
                                last_ping = now_m
                            time.sleep(0.04)
                        else:
                            raise
            except Exception as e_ws:
                self._ws_last_ok_mono = 0.0
                print(f"  ⚠️ [PRIVATE WS] Отключён ({str(e_ws)[:80]}), повтор через {backoff:.0f}с", flush=True)
                time.sleep(backoff)
                backoff = min(15.0, backoff * 1.5)
            finally:
                if curl is not None:
                    try:
                        curl.close()
                    except Exception:
                        pass

    def sync_live_orders(self, b1: float, count_hold: bool = False):
        if self.mode != "live":
            return
        if self.is_24slot_active:
            self._sync_24slot_orders(b1, count_hold=count_hold)

    def sync_account_balances(self, b1: float = 0.0, init_mode: bool = False, from_trade_fill: bool = False, pre_fetched_balances: list = None):
        if self.mode != "live" or self.client is None:
            return
        try:
            raw_bals = pre_fetched_balances if pre_fetched_balances is not None else self.client.get_spot_balances()
            b_map = {b["currency"]: (float(b.get("balance", 0.0)), float(b.get("locked", 0.0))) for b in raw_bals}
            u_free, u_lock = b_map.get("usdt", (0.0, 0.0))
            c_free, c_lock = b_map.get(self.base_currency, (0.0, 0.0))
            if self.reserved_account_usdt <= 1e-4 and self.user_reserved_coin <= 1e-4:
                is_24slot = self.is_24slot_active
                if is_24slot:
                    tracked_bid_oids = {s["id"] for s in self.bid_slots if s.get("id") is not None}
                    tracked_bid_usd = sum(float(s.get("qty", 0.0)) * float(s.get("px", 0.0)) for s in self.bid_slots if s.get("id") is not None)
                    max_bid_dist = max(7.0 * self.tick_size, 0.30 * b1) if b1 > 0 else 7.0 * self.tick_size
                    stale_tracked_bid = any(
                        s.get("id") is not None and b1 > 0 and float(s.get("px", 0.0)) <= b1 - max_bid_dist + 1e-6
                        for s in self.bid_slots
                    )
                else:
                    tracked_bid_oids = {self.active_bid_id} if self.active_bid_id is not None else set()
                    tracked_bid_usd = (self.active_bid_q * self.active_bid_p) if self.active_bid_id is not None else 0.0
                    stale_tracked_bid = (
                        self.active_bid_id is not None
                        and b1 > 0
                        and self.active_bid_p <= b1 - 2.0 * self.tick_size + 1e-6
                    )
                    max_bid_dist = 2.0 * self.tick_size
                if u_lock > tracked_bid_usd + 0.50 or stale_tracked_bid:
                    try:
                        open_ords = self.client.get_open_orders(self.market)
                        swept_any = False
                        for o_b in open_ords:
                            if str(o_b.get("side", "")).lower() != "buy":
                                continue
                            oid_b = o_b.get("id")
                            o_px = float(o_b.get("price", 0.0))
                            o_q = float(o_b.get("remaining_volume", o_b.get("origin_amount", 0.0)))
                            is_orphan = (oid_b not in tracked_bid_oids)
                            is_far_below = (not is_24slot and b1 > 0 and o_px <= b1 - max_bid_dist + 1e-6)
                            if is_orphan or is_far_below:
                                try:
                                    self.client.cancel_order(oid_b)
                                    swept_any = True
                                    reason = "осиротевший" if is_orphan else f"далеко от рынка (Bid=${b1:.2f})"
                                    print(f"  🧹 [SWEEP STALE BUY] Снят неактуальный ({reason}) ордер покупки id={oid_b}: {o_q:.4f} PRL @ ${o_px:.2f}")
                                    if is_24slot:
                                        for s in self.bid_slots:
                                            if s.get("id") == oid_b:
                                                s["id"], s["px"], s["qty"], s["act_ts"], s["acc_fill"] = None, 0.0, 0.0, 0.0, 0.0
                                        self._refresh_legacy_slot_mirrors()
                                    elif oid_b == self.active_bid_id:
                                        self.active_bid_id, self.active_bid_p, self.active_bid_q = None, 0.0, 0.0
                                        self.bid_age_sec = 0
                                        self.bid_partial_filled = 0.0
                                except Exception:
                                    pass
                        if swept_any:
                            time.sleep(0.15)
                            raw_bals = self.client.get_spot_balances()
                            b_map = {b["currency"]: (float(b.get("balance", 0.0)), float(b.get("locked", 0.0))) for b in raw_bals}
                            u_free, u_lock = b_map.get("usdt", (0.0, 0.0))
                            c_free, c_lock = b_map.get(self.base_currency, (0.0, 0.0))
                    except Exception:
                        pass
                # Симметричная зачистка осиротевших ордеров ПРОДАЖИ: биржа приняла заявку, а ответ потерян по таймауту API,
                # монеты заблокированы (c_lock), бот считает слот пустым и получает insufficient_balance при каждой перестановке.
                if is_24slot:
                    tracked_ask_oids = {s["id"] for s in getattr(self, "ask_slots", []) if s.get("id") is not None}
                    tracked_ask_q = sum(float(s.get("qty", 0.0)) for s in getattr(self, "ask_slots", []) if s.get("id") is not None)
                else:
                    tracked_ask_oids = {x for x in (self.active_ask_id, getattr(self, "slot2_ask_id", None)) if x is not None}
                    tracked_ask_q = float(self.active_ask_q or 0.0) + float(getattr(self, "slot2_ask_q", 0.0) or 0.0)
                if c_lock > tracked_ask_q + 0.5:
                    try:
                        open_ords_a = self.client.get_open_orders(self.market)
                        swept_a = False
                        for o_a in open_ords_a:
                            if str(o_a.get("side", "")).lower() != "sell":
                                continue
                            oid_a = o_a.get("id")
                            if oid_a in tracked_ask_oids:
                                continue
                            try:
                                self.client.cancel_order(oid_a)
                                swept_a = True
                                print(f"  🧹 [SWEEP ORPHAN SELL] Снят осиротевший ордер продажи id={oid_a} @ ${float(o_a.get('price', 0.0)):.4f} (не отслеживался после таймаута API)")
                            except Exception:
                                pass
                        if swept_a:
                            time.sleep(0.15)
                            raw_bals = self.client.get_spot_balances()
                            b_map = {b["currency"]: (float(b.get("balance", 0.0)), float(b.get("locked", 0.0))) for b in raw_bals}
                            u_free, u_lock = b_map.get("usdt", (0.0, 0.0))
                            c_free, c_lock = b_map.get(self.base_currency, (0.0, 0.0))
                    except Exception:
                        pass
            u_tot, c_tot = u_free + u_lock, c_free + c_lock
            self.ex_usdt_free, self.ex_coin_free = u_free, c_free

            # На выделенном аккаунте (reserved_account_usdt == 0 и user_reserved_coin == 0)
            # 100% спотового баланса биржи (USDT + PRL) является прямым источником истины для бота!
            if self.reserved_account_usdt <= 1e-4 and self.user_reserved_coin <= 1e-4:
                prev_pos = self.pos_qty
                prev_cash_tot = self.bot_cash_usd
                real_pos = math.floor(c_tot * 10000.0) / 10000.0 if c_tot >= 1.95 else 0.0
                px_ref = b1 if b1 > 0 else (self.avg_entry if self.avg_entry > 0 else (self.active_bid_p if self.active_bid_p > 0 else 1.77))
                prev_eq_est = prev_cash_tot + prev_pos * px_ref
                cur_eq_est = u_tot + real_pos * px_ref
                if not init_mode and prev_eq_est >= 5.0 and cur_eq_est < prev_eq_est * 0.5:
                    time.sleep(0.15)
                    raw_bals = self.client.get_spot_balances()
                    b_map = {b["currency"]: (float(b.get("balance", 0.0)), float(b.get("locked", 0.0))) for b in raw_bals}
                    u_free, u_lock = b_map.get("usdt", (0.0, 0.0))
                    c_free, c_lock = b_map.get(self.base_currency, (0.0, 0.0))
                    u_tot, c_tot = u_free + u_lock, c_free + c_lock
                    self.ex_usdt_free, self.ex_coin_free = u_free, c_free
                    real_pos = math.floor(c_tot * 10000.0) / 10000.0 if c_tot >= 1.95 else 0.0
                    if (u_tot + real_pos * px_ref) < prev_eq_est * 0.5:
                        return

                # Автоматический учет внешних пополнений монетами (PRL) или кэшем (USDT) без искажения PnL
                if not from_trade_fill and self.initial_budget_usd > 0.0:
                    dc_ext = real_pos - prev_pos
                    du_ext = u_tot - prev_cash_tot
                    if dc_ext >= 1.0 and du_ext >= -1.0:
                        dep_usd = round(dc_ext * px_ref, 6)
                        self.net_deposits_usd = round(self.net_deposits_usd + dep_usd, 6)
                        self.initial_budget_usd = round(self.initial_budget_usd + dep_usd, 6)
                        if prev_pos < 1.95:
                            self.avg_entry = px_ref
                            self.hold_sec = 0
                            self.peak_bid = px_ref
                        else:
                            self.avg_entry = round((prev_pos * self.avg_entry + dc_ext * px_ref) / real_pos, 6)
                            self.peak_bid = max(self.peak_bid, self.avg_entry, px_ref)
                            if self.active_ask_id is not None or self.slot2_ask_id is not None:
                                for oid_attr in ("active_ask_id", "slot2_ask_id"):
                                    oid = getattr(self, oid_attr)
                                    if oid is not None:
                                        try:
                                            self.client.cancel_order(oid)
                                        except Exception:
                                            pass
                                self.active_ask_id, self.active_ask_p, self.active_ask_q = None, 0.0, 0.0
                                self.slot2_ask_id, self.slot2_ask_p, self.slot2_ask_q = None, 0.0, 0.0
                                self.split_done_for_pos = False
                                self.ex_coin_free = real_pos
                        self.deposits_log.append({
                            "ts_utc": datetime.now(timezone.utc).isoformat(),
                            "asset": self.coin.upper(),
                            "qty": round(dc_ext, 6),
                            "price_usd": round(px_ref, 4),
                            "usd_equiv": round(dep_usd, 4),
                            "new_budget_usd": round(self.initial_budget_usd, 4),
                        })
                        print(
                            f"  🏦 [DEPOSIT SYNC] Внешнее пополнение: +{dc_ext:.4f} {self.coin.upper()} (~${dep_usd:.2f} по Bid=${px_ref:.2f}) | "
                            f"База капитала бота: ${self.initial_budget_usd:.2f} (чистый торговый PnL сохранен)"
                        )
                    if du_ext >= 1.0 and dc_ext >= -0.5:
                        self.net_deposits_usd = round(self.net_deposits_usd + du_ext, 6)
                        self.initial_budget_usd = round(self.initial_budget_usd + du_ext, 6)
                        self.deposits_log.append({
                            "ts_utc": datetime.now(timezone.utc).isoformat(),
                            "asset": "USDT",
                            "qty": round(du_ext, 4),
                            "price_usd": 1.0,
                            "usd_equiv": round(du_ext, 4),
                            "new_budget_usd": round(self.initial_budget_usd, 4),
                        })
                        print(
                            f"  🏦 [DEPOSIT SYNC] Внешнее пополнение: +${du_ext:.2f} USDT | "
                            f"База капитала бота: ${self.initial_budget_usd:.2f} (чистый торговый PnL сохранен)"
                        )

                self.bot_cash_usd = u_tot
                if real_pos >= 1.95 and prev_pos < 1.95:
                    self.avg_entry = self.avg_entry if self.avg_entry > 0 else px_ref
                    self.peak_bid = max(self.peak_bid, self.avg_entry, px_ref)
                    if (self.tr_low_qty + self.tr_high_qty) <= 1e-4:
                        self.tr_high_px = self.avg_entry
                        self.tr_high_qty = real_pos
                    if not init_mode:
                        print(f"  🔄 [SPOT SYNC] Позиция на споте активна: {real_pos:.4f} PRL (вход=${self.avg_entry:.2f}) | Свободный USDT=${u_free:.2f}")
                elif real_pos < 1.95 and prev_pos >= 1.95:
                    self.avg_entry, self.hold_sec, self.peak_bid = 0.0, 0, 0.0
                    self.tr_low_px, self.tr_low_qty = 0.0, 0.0
                    self.tr_mid_px, self.tr_mid_qty = 0.0, 0.0
                    self.tr_high_px, self.tr_high_qty = 0.0, 0.0
                    self.n_trades += 1
                    self.realized_pnl_usd = u_tot - self.initial_budget_usd
                    if not init_mode:
                        print(f"  🔄 [SPOT SYNC] Позиция полностью продана в USDT: баланс=${u_tot:.2f} (PnL={self.realized_pnl_usd:+.4f}$)")
                self.pos_qty = real_pos
                self._reconcile_lifo_tranches()
                ind_locked_q = sum(float(s.get("q", 0.0)) for s in getattr(self, "extra_slots", []))
                if (
                    not is_24slot
                    and not init_mode
                    and real_pos >= 2.0
                    and c_free >= 2.0
                    and self.active_ask_id is not None
                    and self.slot2_ask_id is None
                    and (self.active_ask_q + ind_locked_q) < real_pos - 1.5
                ):
                    old_ask_id = self.active_ask_id
                    try:
                        self.client.cancel_order(old_ask_id)
                        print(f"  🔄 [MERGE ORPHAN COINS] Снят частичный Ask id={old_ask_id} ({self.active_ask_q:.4f} PRL) для объединения со свободными {c_free:.4f} PRL (всего {real_pos:.4f} PRL)")
                    except Exception:
                        pass
                    self.active_ask_id, self.active_ask_p, self.active_ask_q = None, 0.0, 0.0
                    self.split_done_for_pos = False
                    self.ex_coin_free = max(0.0, real_pos - ind_locked_q)
                if init_mode and self.initial_budget_usd <= 0.0:
                    self.initial_budget_usd = round(u_tot + real_pos * px_ref, 4)
                self._save_wallet()
                return

            if self.pos_qty >= 2.0 and self.active_ask_id is None and c_tot < 2.0:
                px_ref = b1 if b1 > 0 else (self.avg_entry if self.avg_entry > 0 else 1.82)
                if self.bot_cash_usd < self.initial_budget_usd * 0.5:
                    self.bot_cash_usd += self.pos_qty * px_ref * 0.999
                    self.realized_pnl_usd = self.bot_cash_usd - self.initial_budget_usd
                print(f"  🔄 [BALANCE SYNC] Позиция бота ({self.pos_qty:.4f} PRL) закрыта извне. Кэш бота=${self.bot_cash_usd:.2f}")
                self.pos_qty, self.avg_entry, self.hold_sec = 0.0, 0.0, 0
            elif self.pos_qty >= 2.0 and self.active_ask_id is None and c_free < self.pos_qty:
                clamped = math.floor(c_free * 10000.0) / 10000.0
                if clamped != self.pos_qty:
                    print(f"  🔧 [POS SYNC] Уточнен объем позиции бота по споту: {self.pos_qty:.4f} -> {clamped:.4f} PRL")
                    self.pos_qty = clamped if clamped >= 2.0 else 0.0

            new_res_u = max(0.0, u_tot - self.bot_cash_usd)
            new_res_c = max(0.0, c_tot - self.pos_qty)
            if not init_mode and (abs(new_res_u - self.reserved_account_usdt) >= 0.50 or abs(new_res_c - self.user_reserved_coin) >= 0.50):
                du = new_res_u - self.reserved_account_usdt
                dc = new_res_c - self.user_reserved_coin
                print(
                    f"  🔄 [USER TRADE SYNC] Движение личного резерва счета: USDT=${new_res_u:,.2f} ({du:+.2f}$), "
                    f"личные монеты={new_res_c:,.4f} {self.coin.upper()} ({dc:+.4f}) | Бот изолирован: кэш=${self.bot_cash_usd:.2f}, поз={self.pos_qty:.4f}"
                )
            self.reserved_account_usdt = new_res_u
            self.user_reserved_coin = new_res_c
            self._save_wallet()
        except Exception as e:
            print(f"  ⚠️ [BALANCE SYNC WARN] {e}")

    def _compute_order3_fast_state(self, row_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """
        Сверхбыстрый (100% побитово эквивалентный) контур потоковых признаков стакана и EMA для Order-3 (~1.5 мс вместо ~95 мс):
        обновляет чистый L2 стакан без собственного импакта, 4-часовой диапазон и каузальные EMA без вызова устаревших сетей.
        """
        r = row_df.iloc[-1]
        exec_tick = float(getattr(self, "exec_tick_size", self.tick_size))
        tol = exec_tick * 0.25
        _clean_v = float(r.get("_l2_cleaned", 0.0) or 0.0)
        already_cleaned = math.isfinite(_clean_v) and (_clean_v > 0.5)
        _b1_v = float(r.get("ST_bid_1_price", r.get("ST_best_bid", 0.0)) or 0.0)
        b1_raw = _b1_v if (math.isfinite(_b1_v) and _b1_v > exec_tick) else exec_tick
        _a1_v = float(r.get("ST_ask_1_price", r.get("ST_best_ask", b1_raw + exec_tick)) or 0.0)
        a1_raw = _a1_v if (math.isfinite(_a1_v) and _a1_v > b1_raw + exec_tick) else (b1_raw + exec_tick)

        max_raw_lvl = 50 if "ST_bid_50_price" in r.index else 11
        bp_exec_list, bq_exec_list, ap_exec_list, aq_exec_list = [], [], [], []
        act_bids = [(float(s.get("px", 0.0)), float(s.get("qty", 0.0))) for s in self.bid_slots if s.get("id") is not None and float(s.get("qty", 0.0)) > 0.0]
        act_asks = [(float(s.get("px", 0.0)), float(s.get("qty", 0.0))) for s in self.ask_slots if s.get("id") is not None and float(s.get("qty", 0.0)) > 0.0]

        for i in range(1, max_raw_lvl + 1):
            bp = float(r.get(f"ST_bid_{i}_price", b1_raw if i == 1 else 0.0) or 0.0)
            bq = max(0.0, float(r.get(f"ST_bid_{i}_qty", r.get("ST_bid_qty_1", 0.0) if i == 1 else 0.0) or 0.0))
            if not already_cleaned and bp > 0.0 and act_bids:
                for spx, sq in act_bids:
                    if abs(bp - spx) <= tol:
                        bq = max(0.0, bq - sq)
            if bp > 0.0 and (bq > 1e-4 or i == max_raw_lvl):
                bp_exec_list.append(bp)
                bq_exec_list.append(bq)

            ap = float(r.get(f"ST_ask_{i}_price", a1_raw if i == 1 else 0.0) or 0.0)
            aq = max(0.0, float(r.get(f"ST_ask_{i}_qty", r.get("ST_ask_qty_1", 0.0) if i == 1 else 0.0) or 0.0))
            if not already_cleaned and ap > 0.0 and act_asks:
                for spx, sq in act_asks:
                    if abs(ap - spx) <= tol:
                        aq = max(0.0, aq - sq)
            if ap > 0.0 and (aq > 1e-4 or i == max_raw_lvl):
                ap_exec_list.append(ap)
                aq_exec_list.append(aq)

        if not bp_exec_list:
            bp_exec_list, bq_exec_list = [b1_raw], [0.0]
        if not ap_exec_list:
            ap_exec_list, aq_exec_list = [a1_raw], [0.0]

        b1 = float(max(bp_exec_list[0], exec_tick))
        a1 = float(max(ap_exec_list[0], b1 + exec_tick))
        self.last_clean_bp_10 = (bp_exec_list + [b1] * 10)[:10]
        self.last_clean_ap_10 = (ap_exec_list + [a1] * 10)[:10]
        self.last_clean_bq_10 = np.asarray((bq_exec_list + [0.0] * 10)[:10], dtype=np.float32)
        self.last_clean_aq_10 = np.asarray((aq_exec_list + [0.0] * 10)[:10], dtype=np.float32)

        self.last_b1_q = float(self.last_clean_bq_10[0])
        self.last_a1_q = float(self.last_clean_aq_10[0])
        self.last_bids_top3_q = float(np.sum(self.last_clean_bq_10[:3]))
        self.last_asks_top3_q = float(np.sum(self.last_clean_aq_10[:3]))
        b5_ex = float(np.sum(self.last_clean_bq_10[:5]))
        a5_ex = float(np.sum(self.last_clean_aq_10[:5]))
        b10_ex = float(np.sum(self.last_clean_bq_10[:10]))
        a10_ex = float(np.sum(self.last_clean_aq_10[:10]))
        self.last_imb3 = float(np.clip((self.last_bids_top3_q - self.last_asks_top3_q) / (self.last_bids_top3_q + self.last_asks_top3_q + 1e-5), -1.0, 1.0))
        self.last_imb5_exec = float(np.clip((b5_ex - a5_ex) / (b5_ex + a5_ex + 1e-5), -1.0, 1.0))
        self.last_imb5 = self.last_imb5_exec
        self.last_imb10 = float(np.clip((b10_ex - a10_ex) / (b10_ex + a10_ex + 1e-5), -1.0, 1.0))

        self.bid_hist_1h.append(b1)
        if getattr(self, "_bid_dq_src", None) is not self.bid_hist_1h or getattr(self, "_bid_dq_prev_len", -1) != len(self.bid_hist_1h) - 1:
            self._bid_max_dq, self._bid_min_dq = deque(), deque()
            self._bid_seq = 0
            for bv_i in self.bid_hist_1h:
                while self._bid_max_dq and self._bid_max_dq[-1][1] <= bv_i:
                    self._bid_max_dq.pop()
                self._bid_max_dq.append((self._bid_seq, bv_i))
                while self._bid_min_dq and self._bid_min_dq[-1][1] >= bv_i:
                    self._bid_min_dq.pop()
                self._bid_min_dq.append((self._bid_seq, bv_i))
                self._bid_seq += 1
            self._bid_dq_src = self.bid_hist_1h
        else:
            cutoff = self._bid_seq - 14400
            if self._bid_max_dq and self._bid_max_dq[0][0] <= cutoff:
                self._bid_max_dq.popleft()
            if self._bid_min_dq and self._bid_min_dq[0][0] <= cutoff:
                self._bid_min_dq.popleft()
            while self._bid_max_dq and self._bid_max_dq[-1][1] <= b1:
                self._bid_max_dq.pop()
            self._bid_max_dq.append((self._bid_seq, b1))
            while self._bid_min_dq and self._bid_min_dq[-1][1] >= b1:
                self._bid_min_dq.pop()
            self._bid_min_dq.append((self._bid_seq, b1))
            self._bid_seq += 1
        self._bid_dq_prev_len = len(self.bid_hist_1h)
        h_14400 = self._bid_max_dq[0][1]
        l_14400 = self._bid_min_dq[0][1]
        pos_14400 = (b1 - l_14400) / max(h_14400 - l_14400, self.tick_size)
        self.last_pos14400 = pos_14400
        self.last_range_pos_4h = float(np.clip(2.0 * pos_14400 - 1.0, -1.0, 1.0))
        self.last_range_amp_4h = float(np.clip(((h_14400 - l_14400) / max(l_14400, 1e-4)) * 4.0, 0.0, 2.5))

        if not hasattr(self, "flow_hist_10s"):
            self.flow_hist_10s = deque(maxlen=11)
        if not hasattr(self, "flow_ts_hist_30s"):
            self.flow_ts_hist_30s = deque(maxlen=45)
        buy_v1 = float(r.get("ST_buy_vol", r.get("ST_buy_vol_1s", 0.0)) or 0.0)
        sell_v1 = float(r.get("ST_sell_vol", r.get("ST_sell_vol_1s", 0.0)) or 0.0)
        self.flow_hist_10s.append((self.last_b1_q, self.last_a1_q, buy_v1, sell_v1))
        self.flow_ts_hist_30s.append((time.time(), buy_v1, sell_v1))
        self.last_buy_vol_10s = float(sum(x[2] for x in list(self.flow_hist_10s)[-10:]))

        st_mid_now = max(1e-4, 0.5 * (b1 + a1))
        if not hasattr(self, "_o3_ema_state") or self._o3_ema_state is None:
            bo_b1_init = float(r.get("BO_bid_1_price", r.get("BO_best_bid", 0.0)) or 0.0)
            bo_a1_init = float(r.get("BO_ask_1_price", r.get("BO_best_ask", 0.0)) or 0.0)
            bo_m_init = 0.5 * (bo_b1_init + bo_a1_init) if (bo_b1_init > 1e-4 and bo_a1_init > 1e-4) else st_mid_now
            self._o3_ema_state = {
                "b15": buy_v1, "s15": sell_v1,
                "b30": buy_v1, "s30": sell_v1,
                "b60": buy_v1, "s60": sell_v1,
                "bo_b30": 0.0, "bo_s30": 0.0,
                "bo_m30": bo_m_init,
                "m5": st_mid_now, "m15": st_mid_now, "m30": st_mid_now, "m60": st_mid_now, "m120": st_mid_now,
                "m900": st_mid_now, "m3600": st_mid_now,
            }
        es = self._o3_ema_state
        es.setdefault("m900", st_mid_now)
        es.setdefault("m3600", st_mid_now)
        for k_w, a_w in (("15", 2.0 / 16.0), ("30", 2.0 / 31.0), ("60", 2.0 / 61.0)):
            es[f"b{k_w}"] = (1.0 - a_w) * es[f"b{k_w}"] + a_w * buy_v1
            es[f"s{k_w}"] = (1.0 - a_w) * es[f"s{k_w}"] + a_w * sell_v1
        self.last_flow_15s = float(np.clip((es["b15"] - es["s15"]) / (es["b15"] + es["s15"] + 1e-5), -1.0, 1.0))
        self.last_flow_30s = float(np.clip((es["b30"] - es["s30"]) / (es["b30"] + es["s30"] + 1e-5), -1.0, 1.0))
        self.last_flow_60s = float(np.clip((es["b60"] - es["s60"]) / (es["b60"] + es["s60"] + 1e-5), -1.0, 1.0))

        for k_m, a_m in (("m5", 2.0 / 6.0), ("m15", 2.0 / 16.0), ("m30", 2.0 / 31.0), ("m60", 2.0 / 61.0), ("m120", 2.0 / 121.0), ("m900", 2.0 / 901.0), ("m3600", 2.0 / 3601.0)):
            es[k_m] = (1.0 - a_m) * es[k_m] + a_m * st_mid_now
        self.last_ret_5s = float(np.clip(((st_mid_now - es["m5"]) / st_mid_now) * 50.0, -2.0, 2.0))
        self.last_ret_15s = float(np.clip(((st_mid_now - es["m15"]) / st_mid_now) * 40.0, -2.0, 2.0))
        self.last_ret_30s = float(np.clip(((st_mid_now - es["m30"]) / st_mid_now) * 30.0, -2.0, 2.0))
        self.last_ret_60s = float(np.clip(((st_mid_now - es["m60"]) / st_mid_now) * 20.0, -2.0, 2.0))
        self.last_ret_120s = float(np.clip(((st_mid_now - es["m120"]) / st_mid_now) * 15.0, -2.0, 2.0))
        self.last_ret_15m = float(np.clip(((st_mid_now - es["m900"]) / st_mid_now) * 10.0, -2.5, 2.5))
        self.last_ret_1h = float(np.clip(((st_mid_now - es["m3600"]) / st_mid_now) * 6.0, -2.5, 2.5))
        self.last_vol_10s = float(np.clip(abs(self.last_ret_5s) * 2.0, 0.0, 2.0))

        bo_b1_v = float(r.get("BO_bid_1_price", r.get("BO_best_bid", 0.0)) or 0.0)
        bo_a1_v = float(r.get("BO_ask_1_price", r.get("BO_best_ask", 0.0)) or 0.0)
        self.last_bo_b1 = bo_b1_v
        self.last_bo_a1 = bo_a1_v
        self.last_bo_age_sec = float(r.get("BO_sec_since_tick", 0.0) or 0.0)
        if bo_b1_v > 1e-4 and bo_a1_v > 1e-4:
            bo_bq1 = max(0.0, float(r.get("BO_bid_1_qty", 0.0) or 0.0))
            bo_aq1 = max(0.0, float(r.get("BO_ask_1_qty", 0.0) or 0.0))
            bo_bq3 = bo_bq1 + max(0.0, float(r.get("BO_bid_2_qty", 0.0) or 0.0)) + max(0.0, float(r.get("BO_bid_3_qty", 0.0) or 0.0))
            bo_aq3 = bo_aq1 + max(0.0, float(r.get("BO_ask_2_qty", 0.0) or 0.0)) + max(0.0, float(r.get("BO_ask_3_qty", 0.0) or 0.0))
            bo_bv1 = max(0.0, float(r.get("BO_buy_vol", r.get("BO_buy_vol_1s", 0.0)) or 0.0))
            bo_sv1 = max(0.0, float(r.get("BO_sell_vol", r.get("BO_sell_vol_1s", 0.0)) or 0.0))
            a_bo30 = 2.0 / 31.0
            es["bo_b30"] = (1.0 - a_bo30) * es["bo_b30"] + a_bo30 * bo_bv1
            es["bo_s30"] = (1.0 - a_bo30) * es["bo_s30"] + a_bo30 * bo_sv1
            bo_mid_v = 0.5 * (bo_b1_v + bo_a1_v)
            es["bo_m30"] = (1.0 - a_bo30) * es["bo_m30"] + a_bo30 * bo_mid_v
            self.last_bo_b1_q = bo_bq1
            self.last_bo_a1_q = bo_aq1
            self.last_bo_imb1 = float(np.clip((bo_bq1 - bo_aq1) / (bo_bq1 + bo_aq1 + 1e-5), -1.0, 1.0))
            self.last_bo_imb3 = float(np.clip((bo_bq3 - bo_aq3) / (bo_bq3 + bo_aq3 + 1e-5), -1.0, 1.0))
            self.last_bo_flow_30s = float(np.clip((es["bo_b30"] - es["bo_s30"]) / (es["bo_b30"] + es["bo_s30"] + 1e-5), -1.0, 1.0))
            self.last_bo_ret_30s = float(np.clip(((bo_mid_v - es["bo_m30"]) / bo_mid_v) * 50.0, -2.0, 2.0))
        self.last_features = r if isinstance(r, dict) else r.to_dict()


        obs_stub = getattr(self, "_order3_obs_stub", None)
        if obs_stub is None:
            obs_stub = np.zeros(49, dtype=np.float32)
            self._order3_obs_stub = obs_stub
        mask_stub = np.array([True, False, False, False, False, False, False], dtype=bool)
        return obs_stub, mask_stub

    def compute_obs_and_mask(self, X_seq_2d: np.ndarray, row_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        return self._compute_order3_fast_state(row_df)

    def decide_action(self, obs: np.ndarray, mask: np.ndarray) -> tuple[int, float]:
        return 0, 0.0

    def execute_live_24slot_grid(self, b1: float, a1: float):
        if self.mode != "live" or self.client is None:
            return
        if getattr(self, "order4_mode", False) and b1 > 0 and a1 > 0:
            from _tools.order4_live_bridge import execute_live_6vault_order4
            execute_live_6vault_order4(self, b1, a1)
            return
        if getattr(self, "order3_mode", False) and getattr(self, "order3_engine", None) is not None and b1 > 0 and a1 > 0:
            from _tools.order3_live_bridge import execute_live_24slot_order3
            execute_live_24slot_order3(self, b1, a1)

    def _safe_cancel_oid(self, oid):
        for attempt in range(3):
            try:
                if attempt > 0:
                    time.sleep(0.16 * attempt)
                return self.client.cancel_order(oid)
            except Exception as e_c:
                if "429" in str(e_c) or "limit_exceeded" in str(e_c):
                    time.sleep(0.22 * (attempt + 1))
                    continue
                return None
        return None

    def _place_slot_order(self, side: str, slot_idx: int, qty: float, price: float):
        if not bool(getattr(self, "order3_mode", False)):
            time.sleep(0.11)
        p_prec = int(getattr(self, "price_precision", 4 if self.coin == "prl" else 2))
        a_prec = int(getattr(self, "amount_precision", 4))
        min_amt = float(getattr(self, "min_order_amount", 2.0))
        try:
            res = self.client.place_limit_order(
                self.market, side, qty, price,
                price_precision=p_prec, amount_precision=a_prec, min_amount=min_amt,
            )
            return (slot_idx, res, qty, price)
        except Exception as e:
            err_s = str(e)
            if "429" in err_s or "limit_exceeded" in err_s:
                for attempt in range(1, 3):
                    time.sleep(0.25 * attempt)
                    try:
                        res_r429 = self.client.place_limit_order(
                            self.market, side, qty, price,
                            price_precision=p_prec, amount_precision=a_prec, min_amount=min_amt,
                        )
                        return (slot_idx, res_r429, qty, price)
                    except Exception as e429:
                        err_s = str(e429)
                        if "429" not in err_s and "limit_exceeded" not in err_s:
                            break
            if "insufficient_balance" in err_s:
                time.sleep(0.18)
                retry_qty = math.floor((qty * 0.999) * 10000.0) / 10000.0
                if retry_qty >= min_amt:
                    try:
                        res_r = self.client.place_limit_order(
                            self.market, side, retry_qty, price,
                            price_precision=p_prec, amount_precision=a_prec, min_amount=min_amt,
                        )
                        return (slot_idx, res_r, retry_qty, price)
                    except Exception as e2:
                        err_s = str(e2)
            print(f"  ⚠️ [24-SLOT ORDER {side.upper()} #{slot_idx:02d} WARN] qty={qty:.4f} @ ${price:.2f}: {err_s}")
            return (slot_idx, None, qty, price)

    def execute_live_action(self, act: int, b1: float, a1: float):
        if self.is_24slot_active:
            self.execute_live_24slot_grid(b1, a1)
            return

        self.last_exec_act = int(act)

    def subsecond_guardian_step(self, streamer, rest_depth: dict = None):
        """
        Внутрисекундный Сторож Очереди и Контур Исполнения ~2.8 Гц (+350 мс и +680 мс между тиками):
        1) Экстренно снимает лимитный бид при внезапном обвале подпорки b1_q или пробое на BigONE.
        2) Мгновенно обнаруживает полный/частичный налив нашего бида (даже без пробоя уровня b1 вниз!)
           по уменьшению b1_q и выставляет тейк-профит (Ask) за <350 мс.
        """
        if self.mode != "live" or self.client is None:
            return
        if self.is_24slot_active:
            has_b_slots = any(s.get("id") is not None for s in self.bid_slots)
            has_a_slots = any(s.get("id") is not None for s in self.ask_slots)
            if not has_b_slots and not has_a_slots and self.pos_qty < 2.005:
                return
            snap = streamer.peek_fast_bbo(rest_depth)
            b1, a1 = snap["b1"], snap["a1"]
            b1_q, a1_q = snap["b1_q"], snap.get("a1_q", 0.0)
            if b1 <= 0 or a1 <= 0:
                return
            exec_t = float(getattr(self, "exec_tick_size", self.tick_size))
            tol = exec_t * 0.25
            prev_b1_q = float(getattr(self, "_last_subsec_b1_q", b1_q))
            prev_a1_q = float(getattr(self, "_last_subsec_a1_q", a1_q))
            self._last_subsec_b1_q = b1_q
            self._last_subsec_a1_q = a1_q
            if bool(getattr(self, "order3_mode", False)):
                # Строго физический событийный сторож (без внетактового шага рекуррентной памяти mem_h 1.0 Гц!):
                need_sync = False
                crossed_oids = []
                if has_b_slots:
                    top_b_px = max(float(s.get("px", 0.0)) for s in self.bid_slots if s.get("id") is not None)
                    if b1 < top_b_px - tol or ((abs(top_b_px - b1) <= tol) and ((prev_b1_q - b1_q) >= 2.0)):
                        need_sync = True
                    for s in self.bid_slots:
                        if s.get("id") is not None and float(s.get("px", 0.0)) >= (a1 - 0.1 * exec_t):
                            crossed_oids.append(("b", s["slot"], s["id"]))
                    # L93/Order9 200ms Cross-Venue Fast-Cancel Reflex (RAM-шина /dev/shm + фолбэк CSV без лишнего I/O):
                    try:
                        from _tools.shm_bbo_bus import read_shm_bbo
                        rt_g = BASE_DIR / "data" / "realtime"
                        now_mono = time.monotonic()
                        for v_key, shm_name, v_path in (("gt", "gate", rt_g / "prlusdt_gate" / "depth_gate.csv"), ("ob", "ourbit", rt_g / "prlusdt_ourbit" / "depth_ourbit.csv")):
                            vb1, va1 = 0.0, 0.0
                            shm_q = read_shm_bbo(shm_name, max_age_s=3.5)
                            if shm_q is not None:
                                prev_sts = getattr(self, f"_subsec_{v_key}_shm_ts", 0.0)
                                if shm_q["ts"] != prev_sts:
                                    setattr(self, f"_subsec_{v_key}_shm_ts", shm_q["ts"])
                                    vb1, va1 = shm_q["b1"], shm_q["a1"]
                            elif v_path.exists():
                                st_v = v_path.stat()
                                prev_ns = getattr(self, f"_subsec_{v_key}_ns", 0)
                                if st_v.st_mtime_ns != prev_ns and (time.time() - st_v.st_mtime) <= 4.0:
                                    setattr(self, f"_subsec_{v_key}_ns", st_v.st_mtime_ns)
                                    with v_path.open("rb") as vf:
                                        vf.seek(max(0, st_v.st_size - 4096))
                                        lines_v = vf.read().splitlines()
                                    if len(lines_v) >= 2:
                                        cols_v = lines_v[-1].decode("utf-8", errors="ignore").split(",")
                                        if len(cols_v) >= 5:
                                            vb1, va1 = float(cols_v[1] or 0.0), float(cols_v[3] or 0.0)
                            if vb1 > 0.0 and va1 >= vb1:
                                vmid = 0.5 * (vb1 + va1)
                                hist_attr = f"_subsec_{v_key}_ring"
                                ring_v = getattr(self, hist_attr, None)
                                if ring_v is None:
                                    ring_v = []
                                    setattr(self, hist_attr, ring_v)
                                ring_v.append((now_mono, vmid))
                                ring_v[:] = [(ts_r, m_r) for ts_r, m_r in ring_v if (now_mono - ts_r) <= 3.5]
                                peak_3s = max(m_r for _, m_r in ring_v)
                                drop_3s = (vmid - peak_3s) / max(peak_3s, 1e-8)
                                if drop_3s <= -0.012:
                                    already_c = {x[2] for x in crossed_oids}
                                    for s in self.bid_slots:
                                        oid_s = s.get("id")
                                        px_s = float(s.get("px", 0.0))
                                        if oid_s is not None and oid_s not in already_c and (px_s >= b1 * 0.992 or px_s > va1 * 1.003):
                                            crossed_oids.append(("b", s["slot"], oid_s))
                    except Exception:
                        pass
                if has_a_slots:
                    low_a_px = min(float(s.get("px", 1e9)) for s in self.ask_slots if s.get("id") is not None)
                    if a1 > low_a_px + tol or ((abs(low_a_px - a1) <= tol) and ((prev_a1_q - a1_q) >= 2.0)):
                        need_sync = True
                    for s in self.ask_slots:
                        if s.get("id") is not None and float(s.get("px", 0.0)) <= (b1 + 0.1 * exec_t):
                            crossed_oids.append(("a", s["slot"], s["id"]))
                act_eng = self.order4_engine if getattr(self, "order4_mode", False) else getattr(self, "order3_engine", None)
                if crossed_oids and act_eng is not None and act_eng.api_tokens >= 1.0:
                    c_oids = [x[2] for x in crossed_oids]
                    raw_c = list(self._io_pool.map(self._safe_cancel_oid, c_oids))
                    c_m = {oid: rc for oid, rc in zip(c_oids, raw_c) if isinstance(rc, dict)}
                    act_eng.api_tokens = max(0.0, act_eng.api_tokens - float(len(c_oids)))
                    self._sync_24slot_orders(b1, count_hold=False, pre_fetched_orders=c_m)
                    need_sync = False
                if need_sync and (time.time() - float(getattr(self, "_last_subsec_sync_ts", 0.0))) >= 1.5:
                    self._last_subsec_sync_ts = time.time()
                    self.apply_bg_sync(b1)
                    self.request_bg_sync(need_orders=True)
                # Субсекундный перехват раскрытия широкого спреда в V0 (~250 мс, 100% паритет с фильтрами T2+Q1 ядра!):
                if getattr(self, "order4_mode", False) and act_eng is not None and getattr(act_eng, "_vaults_initialized", False):
                    mid_ss = 0.5 * (b1 + a1)
                    spr_ss = (a1 - b1) / max(mid_ss, 1e-4)
                    prev_m = max(1e-4, float(getattr(act_eng, "last_step_mid", mid_ss)))
                    # Поправка cross_sig на внутрисекундный сдвиг mid_ss (чтобы следующий 1с тик никогда не отменял ордер по veto/cross!):
                    live_cross_ss = float(getattr(act_eng, "last_cross_sig", -9.9)) - ((mid_ss - prev_m) / prev_m) * 10.0
                    live_imb5_ss = float(getattr(act_eng, "last_imb_top5", getattr(self, "last_imb5_exec", getattr(self, "last_imb5", -9.9))))
                    live_eret15 = float(getattr(act_eng, "last_e_ret_15m", -9.9))
                    overheat_ss = (int(getattr(act_eng.params, "enable_q1_overheat_veto", 1)) == 1) and (float(act_eng.pred_buf[25]) >= float(act_eng.params.overheat_veto_v0))
                    if (
                        int(getattr(act_eng.params, "enable_t2_widespr", 1)) == 1
                        and (not overheat_ss)
                        and self.bid_slots[0].get("id") is None
                        and act_eng.v_pos[0] * b1 < 12.0
                        and act_eng.v_cash[0] * 0.990 >= 12.5
                        and spr_ss >= float(act_eng.params.wide_spr_min)
                        and live_imb5_ss >= float(act_eng.params.wide_imb_min)
                        and live_cross_ss >= float(act_eng.params.wide_cross_min) + 0.005
                        and live_eret15 > -0.0005
                        and float(act_eng.pred_buf[23]) < 0.035
                        and act_eng.api_tokens >= 1.5
                        and (time.time() - float(getattr(self, "_last_subsec_v0_ts", 0.0))) >= 2.0
                    ):
                        self._last_subsec_v0_ts = time.time()
                        p_pr = int(getattr(self, "price_precision", 4))
                        px_v0 = round(min(a1 - 2.0 * exec_t, b1 + exec_t), p_pr)
                        avail_v0 = min(float(self.ex_usdt_free) * 0.994, float(act_eng.v_cash[0]) * 0.990)
                        q_v0 = math.floor((avail_v0 / max(px_v0 * 1.0025, 1e-6)) * 10000.0) / 10000.0
                        if q_v0 >= float(getattr(self, "min_order_amount", 2.0)) and q_v0 * px_v0 >= 12.0:
                            act_eng.api_tokens -= 1.0
                            _, r_o, q_rq, p_rq = self._place_slot_order("buy", 0, q_v0, px_v0)
                            if r_o and r_o.get("id") is not None:
                                q_a = float(r_o.get("origin_amount", q_rq))
                                p_a = float(r_o.get("price", p_rq))
                                self.ex_usdt_free = max(0.0, self.ex_usdt_free - q_a * p_a * 1.002)
                                self.bid_slots[0] = {"slot": 0, "id": r_o["id"], "px": p_a, "qty": q_a, "act_ts": time.time(), "acc_fill": 0.0, "qa": 0.0, "qa0": 0.0}
                                print(f"  ⚡ [O5-SUBSEC PLACE BID V0] id={r_o['id']} | {q_a:.4f} PRL @ ${p_a:.{p_pr}f} (spr={spr_ss*100:.2f}%) | t={_msk_ms()}")
                return

def run_replay_test(coin: str = "prl", steps: int = 30):
    import pyarrow.parquet as pq
    trader = LiveTriadRLTrader(coin=coin, mode="replay")
    pf = pq.ParquetFile(BASE_DIR / "data" / "features" / f"{coin}_1s_features.parquet")
    df_tail = pf.read_row_group(pf.num_row_groups - 1).to_pandas().iloc[-(steps + 60):].reset_index(drop=True)
    latencies = []
    for i in range(60, len(df_tail)):
        t0 = time.perf_counter()
        obs, mask = trader.compute_obs_and_mask(None, df_tail.iloc[i : i + 1])
        act, v_pred = trader.decide_action(obs, mask)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(dt_ms)
        if i >= len(df_tail) - 5:
            print(f"  [Tick {i-59:02d}] Act={trader.ACTION_NAMES[act]:<16} | B1={df_tail.iloc[i].get('ST_bid_1_price', 0.0):.4f} | Latency={dt_ms:.2f} ms")
    if latencies[1:]:
        print(f"\n⚡ Средняя задержка контура подготовки Order-3 состояния: {np.mean(latencies[1:]):.2f} мс (макс: {np.max(latencies[1:]):.2f} мс)")

def run_live_or_shadow_loop(coin: str = "prl", mode: str = "shadow", steps: int = 60, order_usd: float = 50.0, budget_usd: float = 50.0):
    import subprocess
    trader = LiveTriadRLTrader(coin=coin, order_usd=order_usd, initial_budget_usd=budget_usd, mode=mode)

    seed_pq = BASE_DIR / "models" / coin / "rl_execution" / "live_seed_tail60.parquet"
    df_sub = pd.read_parquet(seed_pq).reset_index(drop=True)
    b_col = "ST_bid_1_price" if "ST_bid_1_price" in df_sub.columns else "ST_best_bid"
    for b_val in df_sub[b_col].values:
        if b_val > 0:
            trader.bid_hist_1h.append(float(b_val))

    local_depth = Path("/opt/crypto_bot/data/realtime/prlusdt/depth.csv")
    raw_d_lines = []
    if local_depth.exists():
        raw_d_lines = subprocess.run(["tail", "-n", "14400", str(local_depth)], capture_output=True, text=True).stdout.splitlines()
    elif trader.client and trader.client._ssh is not None:
        try:
            _, out, _ = trader.client._ssh.exec_command("tail -n 14400 /opt/crypto_bot/data/realtime/prlusdt/depth.csv")
            raw_d_lines = out.read().decode("utf-8", errors="ignore").splitlines()
        except Exception:
            pass
    sec_bp = []
    for line in raw_d_lines:
        parts = line.split(",")
        if len(parts) > 2:
            try:
                ts_v = float(parts[0])
                sec_i = int(ts_v // 1000) if ts_v > 1e11 else int(ts_v)
                bp = float(parts[1])
                if sec_i > 1000 and bp > 0:
                    sec_bp.append((sec_i, bp))
            except ValueError:
                pass
    if sec_bp:
        trader.bid_hist_1h.clear()
        end_s = sec_bp[-1][0]
        cur_bp = sec_bp[0][1]
        idx_p = 0
        for s in range(end_s - 14399, end_s + 1):
            while idx_p < len(sec_bp) and sec_bp[idx_p][0] <= s:
                cur_bp = sec_bp[idx_p][1]
                idx_p += 1
            trader.bid_hist_1h.append(cur_bp)

    from _tools.live_feature_updater import LiveFeatureStreamer
    streamer = LiveFeatureStreamer(df_sub, trader.feature_names, coin=coin)
    df_init = streamer.get_recent_window(180)
    # Полный прогрев медленных каналов Order-3 при старте демона (0 холодного старта после деплоя):
    # mid по секундам из depth.csv (60m окна [66..71, 88..90], EMA m5..m3600) и лента taker-объёмов из trades.csv (30m CVD [91..93], EMA b15..s60).
    if getattr(trader, "order3_mode", False):
        try:
            from collections import defaultdict as _dd
            from _tools.order3_live_bridge import _LIVE_WF_CACHE as _o3_cache
            sec_mid = {}
            for line in raw_d_lines:
                p_d = line.split(",")
                if len(p_d) > 101:
                    try:
                        tv_d = float(p_d[0])
                        si_d = int(tv_d // 1000) if tv_d > 1e11 else int(tv_d)
                        bp_d, ap_d = float(p_d[1]), float(p_d[101])
                        if bp_d > 0 and ap_d > bp_d:
                            sec_mid[si_d] = 0.5 * (bp_d + ap_d)
                    except ValueError:
                        pass
            tr_path = Path("/opt/crypto_bot/data/realtime/prlusdt/trades.csv")
            tr_lines = subprocess.run(["tail", "-n", "40000", str(tr_path)], capture_output=True, text=True).stdout.splitlines() if tr_path.exists() else []
            sec_bv, sec_sv = _dd(float), _dd(float)
            for line in tr_lines:
                p_t = line.split(",")
                if len(p_t) >= 5:
                    try:
                        amt_t, side_t, tv_t = float(p_t[2]), p_t[3].strip().lower(), float(p_t[4])
                    except ValueError:
                        continue
                    si_t = int(tv_t // 1000) if tv_t > 1e11 else int(tv_t)
                    if side_t == "buy":
                        sec_bv[si_t] += max(0.0, amt_t)
                    elif side_t == "sell":
                        sec_sv[si_t] += max(0.0, amt_t)
            if len(sec_mid) >= 600:
                end_s = max(sec_mid)
                start_s = end_s - 3600
                cur_m = next(sec_mid[s] for s in sorted(sec_mid) if s >= start_s)
                es_w = {"b15": 0.0, "s15": 0.0, "b30": 0.0, "s30": 0.0, "b60": 0.0, "s60": 0.0, "bo_b30": 0.0, "bo_s30": 0.0, "bo_m30": cur_m,
                        "m5": cur_m, "m15": cur_m, "m30": cur_m, "m60": cur_m, "m120": cur_m, "m900": cur_m, "m3600": cur_m}
                mh_w, fh_w = [], []
                for s_w in range(start_s, end_s + 1):
                    cur_m = sec_mid.get(s_w, cur_m)
                    bv_w, sv_w = sec_bv.get(s_w, 0.0), sec_sv.get(s_w, 0.0)
                    for k_w, a_w in (("15", 2.0 / 16.0), ("30", 2.0 / 31.0), ("60", 2.0 / 61.0)):
                        es_w[f"b{k_w}"] = (1.0 - a_w) * es_w[f"b{k_w}"] + a_w * bv_w
                        es_w[f"s{k_w}"] = (1.0 - a_w) * es_w[f"s{k_w}"] + a_w * sv_w
                    for k_m, a_m in (("m5", 2.0 / 6.0), ("m15", 2.0 / 16.0), ("m30", 2.0 / 31.0), ("m60", 2.0 / 61.0), ("m120", 2.0 / 121.0), ("m900", 2.0 / 901.0), ("m3600", 2.0 / 3601.0)):
                        es_w[k_m] = (1.0 - a_m) * es_w[k_m] + a_m * cur_m
                    mh_w.append((float(s_w), cur_m))
                    if s_w > end_s - 1800 and (bv_w > 0.0 or sv_w > 0.0):
                        fh_w.append((float(s_w), bv_w, sv_w))
                es_w["bo_m30"] = cur_m
                trader._o3_ema_state = es_w
                _o3_cache["mid_hist_3600s"] = deque(mh_w)
                _o3_cache["flow_hist_1800s"] = deque(fh_w)
                _o3_cache["last_fh1800_ts"] = float(end_s)
                print(f"✅ [ORDER-3 WARMUP] Прогреты 60m mid ({len(mh_w)} сек) и 30m лента ({len(fh_w)} сек с объёмом, "
                      f"buy={sum(x[1] for x in fh_w):.0f} / sell={sum(x[2] for x in fh_w):.0f} PRL) + EMA m5..m3600", flush=True)
            else:
                print(f"⚠️ [ORDER-3 WARMUP] Недостаточно истории depth.csv ({len(sec_mid)} сек) — холодный старт медленных каналов", flush=True)
        except Exception as e_w:
            print(f"⚠️ [ORDER-3 WARMUP WARN]: {e_w}", flush=True)

    print(f"✅ Прогрет буфер стакана ({len(trader.bid_hist_1h)} сек, диапазон Bid=[${min(trader.bid_hist_1h):.4f}..${max(trader.bid_hist_1h):.4f}]) и потоковый банк {len(trader.feature_names)} признаков")

    from datetime import timedelta
    msk_tz = timezone(timedelta(hours=3))
    telemetry_path = BASE_DIR / "data" / "logs" / "live_rl_telemetry.jsonl"
    telemetry_path.parent.mkdir(parents=True, exist_ok=True)
    telemetry_f = open(telemetry_path, "a", encoding="utf-8")

    now_str = datetime.now(msk_tz).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    p_prec_log = int(getattr(trader, "price_precision", 4 if coin.lower() == "prl" else 2))
    exec_t_log = float(getattr(trader, "exec_tick_size", trader.tick_size))
    print(f"🚀 [{now_str} MSK] Старт боевого цикла {mode.upper()} на {steps} сек (лимит капитала=${budget_usd:.2f}, ордер=${order_usd:.2f}, exec_tick=${exec_t_log:.{p_prec_log}f}, feat_tick=${trader.tick_size:.2f})...")

    import threading
    shared_depth = {"data": None, "ts": 0.0, "stop": False}

    def _async_depth_poller():
        last_keepalive = 0.0
        while not shared_depth["stop"]:
            try:
                now_t = time.time()
                from _tools.shm_bbo_bus import _SHM_ROOT
                shm_st_bin = _SHM_ROOT / "safetrade_l2.bin"
                shm_fresh = shm_st_bin.exists() and (now_t - shm_st_bin.stat().st_mtime) < 1.5
                need_poll = not shm_fresh and not (local_depth.exists() and (now_t - local_depth.stat().st_mtime) < 1.2)
                if need_poll:
                    d_res = trader.client.get_depth(trader.market, limit=100)
                    last_keepalive = now_t
                    if d_res and d_res.get("bids"):
                        shared_depth["data"] = d_res
                        shared_depth["ts"] = now_t
            except Exception:
                pass
            time.sleep(0.35)

    poller_th = threading.Thread(target=_async_depth_poller, daemon=True)
    poller_th.start()
    trader._start_private_ws_listener()

    for step_idx in range(1, steps + 1):
        t0 = time.perf_counter()
        now_utc = datetime.now(timezone.utc)
        now_msk = now_utc.astimezone(msk_tz)
        ts_msk_str = now_msk.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

        depth = shared_depth["data"] if (time.time() - shared_depth["ts"]) < 3.0 else None
        is_24s = trader.is_24slot_active
        own_orders = {
            "bid_p": trader.active_bid_p,
            "bid_q": trader.active_bid_q,
            "bids": (
                [(float(s.get("px", 0.0)), float(s.get("qty", 0.0))) for s in trader.bid_slots if s.get("id") is not None]
                if is_24s else ([(trader.active_bid_p, trader.active_bid_q)] if trader.active_bid_q > 0 else [])
            ),
            "asks": (
                [(float(s.get("px", 0.0)), float(s.get("qty", 0.0))) for s in trader.ask_slots if s.get("id") is not None]
                if is_24s else [
                    (trader.active_ask_p, trader.active_ask_q),
                    (trader.slot2_ask_p, trader.slot2_ask_q),
                    *[(float(s.get("p", 0.0)), float(s.get("q", 0.0))) for s in getattr(trader, "extra_slots", [])],
                ]
            ),
            "tick_size": float(getattr(trader, "exec_tick_size", trader.tick_size)),
        }
        last_row = streamer.step(depth, now_utc, own_orders=own_orders)

        b1_col = "ST_best_bid" if "ST_best_bid" in last_row.columns else ("best_bid" if "best_bid" in last_row.columns else last_row.columns[0])
        a1_col = "ST_best_ask" if "ST_best_ask" in last_row.columns else ("best_ask" if "best_ask" in last_row.columns else last_row.columns[1])
        b1 = float(last_row[b1_col].iloc[0])
        a1 = float(last_row[a1_col].iloc[0])
        if trader.pos_qty > 1e-4:
            trader.hold_sec += 1
            if b1 > 0:
                trader.peak_bid = max(trader.peak_bid, trader.avg_entry, b1)

        # Пред-инференсная синхронизация исполнений при касании спреда (убирает 2–5с слепоту нейросети после реального филла!):
        if getattr(trader, "order3_mode", False) and is_24s and b1 > 0:
            exec_t_pre = float(getattr(trader, "exec_tick_size", trader.tick_size))
            touched_b = any(s.get("id") is not None and float(s.get("px", 0.0)) > b1 - 0.1 * exec_t_pre for s in trader.bid_slots)
            touched_a = any(s.get("id") is not None and float(s.get("px", 0.0)) < a1 + 0.1 * exec_t_pre for s in trader.ask_slots)
            cur_bq1_pre = float(getattr(trader, "last_b1_q", 0.0))
            cur_aq1_pre = float(getattr(trader, "last_a1_q", 0.0))
            prev_bq1_pre = float(getattr(trader, "_last_pre_bq1", cur_bq1_pre))
            prev_aq1_pre = float(getattr(trader, "_last_pre_aq1", cur_aq1_pre))
            trader._last_pre_bq1, trader._last_pre_aq1 = cur_bq1_pre, cur_aq1_pre
            q_drop = ((prev_bq1_pre - cur_bq1_pre) >= 1.0) or ((prev_aq1_pre - cur_aq1_pre) >= 1.0)
            has_flow = (float(last_row.get("ST_buy_vol", 0.0) or 0.0) > 0.0) or (float(last_row.get("ST_sell_vol", 0.0) or 0.0) > 0.0)
            since_sync = time.time() - float(getattr(trader, "_last_pre_inf_sync_ts", 0.0))
            ws_live = (time.monotonic() - float(getattr(trader, "_ws_last_ok_mono", 0.0))) < 35.0
            need_rest_trig = (
                ((touched_b or touched_a) and since_sync >= 2.5) or since_sync >= 25.0
                if ws_live else
                (((touched_b or touched_a or q_drop or has_flow) and since_sync >= 0.95) or since_sync >= 10.0)
            )
            if need_rest_trig:
                trader._last_pre_inf_sync_ts = time.time()
                trader.request_bg_sync(need_orders=True)
            trader.apply_bg_sync(b1)


        obs, mask = trader.compute_obs_and_mask(None, last_row)

        act, v_pred = trader.decide_action(obs, mask)
        trader.execute_live_action(act, b1, a1)
        act = int(getattr(trader, "last_exec_act", act))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        eq_usd = trader.bot_cash_usd + trader.pos_qty * b1
        pnl_tot = eq_usd - trader.initial_budget_usd

        rec = {
            "ts_utc": now_utc.isoformat(),
            "ts_msk": ts_msk_str,
            "step": step_idx,
            "latency_ms": round(dt_ms, 1),
            "b1": b1,
            "a1": a1,
            "act": int(act),
            "act_name": trader.ACTION_NAMES[act],
            "v_pred": round(v_pred, 4),
            "obs": [round(float(x), 5) for x in obs],
            "mask": [bool(x) for x in mask],
            "pos_qty": round(trader.pos_qty, 4),
            "avg_entry": round(trader.avg_entry, 4),
            "bot_cash_usd": round(trader.bot_cash_usd, 4),
            "equity_usd": round(eq_usd, 4),
            "active_bid_id": trader.active_bid_id,
            "active_bid_p": trader.active_bid_p,
            "active_bid_q": trader.active_bid_q,
            "active_ask_id": trader.active_ask_id,
            "active_ask_p": trader.active_ask_p,
            "active_ask_q": trader.active_ask_q,
            "p_car50": round(float(trader.last_car_probs[1]), 4),
            "cap_prl": round(float(trader.last_car_cap_prl), 1),
            "p_adv": round(float(trader.last_p_adverse), 4),
            "p_exh": round(float(trader.last_p_exhaust), 4),
        }
        telemetry_f.write(json.dumps(rec) + "\n")
        telemetry_f.flush()
        if trader.client is not None:
            trader.client.append_vps_telemetry(rec)

        if step_idx <= 5 or step_idx % 5 == 0 or act != 0:
            reg_idx = int(np.argmax(getattr(trader, "last_regime_probs", [1, 0, 0, 0])))
            reg_tag = ["FLAT", "ACC", "BRK", "TOX"][reg_idx]
            gp = getattr(trader, "last_guard_probs", [0, 0, 0, 0])
            g_tag = f"G=[Sw{gp[0]*100:.0f}%|Bl{gp[1]*100:.0f}%|Cr{gp[2]*100:.0f}%|Ex{gp[3]*100:.0f}%]"
            nb_act = sum(1 for s in trader.bid_slots if s.get("id") is not None) if is_24s else (1 if trader.active_bid_id is not None else 0)
            na_act = sum(1 for s in trader.ask_slots if s.get("id") is not None) if is_24s else (1 if trader.active_ask_id is not None else 0)
            eng_o4 = getattr(trader, "order4_engine", None)
            n_cap_sl = int(getattr(eng_o4, "n_slots", 6)) if getattr(trader, "order4_mode", False) else 12
            sl_tag = f"Slots=[B:{nb_act}/{n_cap_sl} A:{na_act}/{n_cap_sl}]"
            p_prec = int(getattr(trader, "price_precision", 4 if coin.lower() == "prl" else 2))
            m_tag = ""
            if getattr(trader, "order4_mode", False):
                if eng_o4 is not None and bool(getattr(eng_o4, "enable_order10", False)):
                    r_id = int(getattr(eng_o4, "last_regime_id", 0))
                    r_lbl = "Bleed" if r_id == 3 else ("Bull" if r_id == 2 else ("Calm" if r_id == 1 else "Storm"))
                    m_tag = f" M#v10A[{r_lbl}]"
                elif eng_o4 is not None and bool(getattr(eng_o4, "enable_order9", False)):
                    r_id = int(getattr(eng_o4, "last_regime_id", 0))
                    r_lbl = "Bull" if r_id == 2 else ("Calm" if r_id == 1 else "Storm")
                    m_tag = f" M#v9S[{r_lbl}]"
                elif eng_o4 is not None and bool(getattr(eng_o4, "enable_order8", False)):
                    r_id = int(getattr(eng_o4, "last_regime_id", 0))
                    r_lbl = "Bull" if r_id == 2 else ("Calm" if r_id == 1 else "Storm")
                    m_tag = f" M#v8T[{r_lbl}]"
                else:
                    is_ct_m = bool(eng_o4 is not None and int(getattr(eng_o4.params, "enable_calm_turbo", 0)) == 1)
                    m_tag = " M#v6CT(CalmTurbo)" if is_ct_m else " M#v5A(Order5-W1)"
            elif getattr(trader, "order3_mode", False):
                m_tag = " M#v1(Order3)"

            pnl_pct = (pnl_tot / max(1.0, trader.initial_budget_usd)) * 100.0
            print(
                f"  [{ts_msk_str} MSK | #{step_idx:04d}] Bid={b1:.{p_prec}f} Ask={a1:.{p_prec}f} | Act={trader.ACTION_NAMES[act]:<14} | "
                f"{sl_tag}{m_tag} | Reg={reg_tag} {g_tag} Adv={trader.last_p_adverse:.0%} | "
                f"Equity=${eq_usd:.2f} ({pnl_tot:+.2f}$ / {pnl_pct:+.2f}%) | {dt_ms:.1f} ms",
                flush=True,
            )

        # Используем свободные ~800 мс между 1-секундными тиками для фоновой сверки ордеров/кошелька
        # и 2 внутрисекундных проверок Контура Исполнения ~2.8 Гц (на +350 мс и +680 мс)
        has_open_orders = (
            any(s.get("id") is not None for s in (trader.bid_slots + trader.ask_slots))
            if is_24s else (
                trader.active_bid_id is not None
                or trader.active_ask_id is not None
                or trader.slot2_ask_id is not None
                or len(getattr(trader, "extra_slots", [])) > 0
            )
        )
        near_touch = False
        if has_open_orders and is_24s and b1 > 0:
            near_b = any(s.get("id") is not None and abs(b1 - float(s.get("px", 0.0))) <= b1 * 0.002 for s in trader.bid_slots)
            near_a = any(s.get("id") is not None and abs(float(s.get("px", 0.0)) - a1) <= a1 * 0.002 for s in trader.ask_slots)
            near_touch = near_b or near_a
        since_bg_sync = time.time() - float(getattr(trader, "_last_pre_inf_sync_ts", 0.0))
        ws_live_bg = (time.monotonic() - float(getattr(trader, "_ws_last_ok_mono", 0.0))) < 35.0
        hb_sec_bg = 25.0 if ws_live_bg else 10.0
        if ((not ws_live_bg) and near_touch and since_bg_sync >= 2.0 and step_idx % 3 == 0) or (has_open_orders and since_bg_sync >= hb_sec_bg):
            trader._last_pre_inf_sync_ts = time.time()
            trader.request_bg_sync(need_orders=True)
        if step_idx % 25 == 0:
            trader.request_bg_sync(need_bal=True)
        trader.apply_bg_sync(b1)
        if step_idx % 30 == 0:
            trader.maybe_hot_reload_champion()

        if getattr(trader, "order3_mode", False):
            from _tools.shm_bbo_bus import _SHM_ROOT
            gate_depth_f = _SHM_ROOT / "gate.txt"
            ourbit_depth_f = _SHM_ROOT / "ourbit.txt"
            shm_st_f = _SHM_ROOT / "safetrade.txt"
            shm_bo_f = _SHM_ROOT / "bigone.txt"
            last_depth_ns = local_depth.stat().st_mtime_ns if local_depth.exists() else 0
            last_st_shm_ns = shm_st_f.stat().st_mtime_ns if shm_st_f.exists() else 0
            last_bo_shm_ns = shm_bo_f.stat().st_mtime_ns if shm_bo_f.exists() else 0
            last_gt_ns = gate_depth_f.stat().st_mtime_ns if gate_depth_f.exists() else 0
            last_ob_ns = ourbit_depth_f.stat().st_mtime_ns if ourbit_depth_f.exists() else 0
            last_rest_ts = float(shared_depth["ts"])
            last_ws_ev = int(getattr(trader, "_ws_event_seq", 0))
            while True:
                rem_sec = 1.0 - (time.perf_counter() - t0)
                if rem_sec <= 0.015:
                    break
                time.sleep(min(0.025, rem_sec - 0.005))
                cur_ws_ev = int(getattr(trader, "_ws_event_seq", 0))
                if cur_ws_ev != last_ws_ev:
                    last_ws_ev = cur_ws_ev
                    trader.apply_bg_sync(b1)
                if has_open_orders or trader.pos_qty >= 2.005:
                    cur_ns = local_depth.stat().st_mtime_ns if local_depth.exists() else 0
                    cur_st_shm_ns = shm_st_f.stat().st_mtime_ns if shm_st_f.exists() else 0
                    cur_bo_shm_ns = shm_bo_f.stat().st_mtime_ns if shm_bo_f.exists() else 0
                    cur_gt_ns = gate_depth_f.stat().st_mtime_ns if gate_depth_f.exists() else 0
                    cur_ob_ns = ourbit_depth_f.stat().st_mtime_ns if ourbit_depth_f.exists() else 0
                    cur_rest_ts = float(shared_depth["ts"])
                    if (
                        cur_ns != last_depth_ns or cur_rest_ts != last_rest_ts
                        or cur_gt_ns != last_gt_ns or cur_ob_ns != last_ob_ns
                        or cur_st_shm_ns != last_st_shm_ns or cur_bo_shm_ns != last_bo_shm_ns
                    ):
                        last_depth_ns = cur_ns
                        last_st_shm_ns = cur_st_shm_ns
                        last_bo_shm_ns = cur_bo_shm_ns
                        last_gt_ns = cur_gt_ns
                        last_ob_ns = cur_ob_ns
                        last_rest_ts = cur_rest_ts
                        trader.subsecond_guardian_step(streamer, shared_depth["data"])

        time.sleep(max(0.005, 1.0 - (time.perf_counter() - t0)))
    shared_depth["stop"] = True


def show_live_status(tail_lines: int = 25):
    """Онлайн-запрос статуса фонового демона на VPS (81.19.137.18), ресурсов сервера, субсчета и хвоста лога."""
    from _tools.vps_config import create_ssh_client
    print("⏳ Запрос статуса демона на VPS (81.19.137.18)...", flush=True)
    ssh = create_ssh_client(timeout=12.0)
    cmd = (
        "PID=$(cat /opt/crypto_bot/data/logs/live_rl_trader.pid 2>/dev/null); "
        "if [ -z \"$PID\" ] || ! kill -0 \"$PID\" 2>/dev/null; then PID=$(pgrep -f '[_]tools[./]live_rl_trader' 2>/dev/null | head -n 1); fi; "
        "if [ -n \"$PID\" ] && kill -0 \"$PID\" 2>/dev/null; then "
        "  echo \"RUNNING:$PID\"; ps -p \"$PID\" -o pcpu=,pmem=,rss=,etime= 2>/dev/null; "
        "else echo \"STOPPED\"; echo \"\"; fi; "
        "echo '---WALLET---'; cat /opt/crypto_bot/models/prl/rl_execution/live_wallet_state.json 2>/dev/null || echo '{}'; "
        f"echo '---LOG---'; tail -n {int(tail_lines)} /opt/crypto_bot/data/logs/live_rl_trader.log 2>/dev/null || true"
    )
    _, out, _ = ssh.exec_command(cmd, timeout=12.0)
    raw = out.read().decode("utf-8", errors="ignore")
    ssh.close()

    st_part, rest = raw.split("---WALLET---", 1) if "---WALLET---" in raw else (raw, "")
    w_part, log_part = rest.split("---LOG---", 1) if "---LOG---" in rest else (rest, "")
    st_lines = [x.strip() for x in st_part.strip().splitlines() if x.strip()]
    st_line = st_lines[0] if st_lines else "STOPPED"
    ps_line = st_lines[1] if len(st_lines) > 1 else ""
    running = st_line.startswith("RUNNING:")
    pid = st_line.split(":", 1)[1] if running else None

    res_info = ""
    if running and ps_line:
        parts = ps_line.split()
        if len(parts) >= 4:
            rss_mb = float(parts[2]) / 1024.0
            res_info = f" | CPU={parts[0]}% | RAM={rss_mb:.0f} МБ ({parts[1]}%) | Uptime={parts[3]}"

    print(f"📡 Статус демона на VPS (81.19.137.18): {'🟢 РАБОТАЕТ НА СЕРВЕРЕ (PID=' + str(pid) + ')' + res_info if running else '🔴 ОСТАНОВЛЕН'}", flush=True)
    try:
        w = json.loads(w_part.strip() or "{}")
        if w:
            (BASE_DIR / "models" / "prl" / "rl_execution" / "live_wallet_state.json").write_text(
                json.dumps(w, indent=2), encoding="utf-8"
            )
            print(
                f"💼 Счет бота: Кэш=${w.get('bot_cash_usd', 0.0):.2f} | Позиция={w.get('pos_qty', 0.0):.4f} PRL "
                f"(вход=${w.get('avg_entry', 0.0):.2f}) | Реализ. PnL={w.get('realized_pnl_usd', 0.0):+.4f}$ | "
                f"Сделок={w.get('n_trades', 0)}",
                flush=True,
            )
    except Exception:
        pass
    print(f"\n📜 Онлайн-лог с сервера VPS (/opt/crypto_bot/data/logs/live_rl_trader.log, последние {tail_lines} строк):", flush=True)
    print("-" * 100, flush=True)
    print(log_part.strip(), flush=True)


def stream_live_log(duration_sec: int = 30):
    """Потоковый вывод новых строк лога с VPS в ячейку ноутбука (остановка: кнопка Stop в Jupyter без остановки самого бота на VPS)."""
    from _tools.vps_config import create_ssh_client
    print(f"👀 Онлайн-трансляция лога с VPS на {duration_sec} сек (нажмите ■ Interrupt в ноутбуке, чтобы остановить просмотр лога)...", flush=True)
    ssh = create_ssh_client()
    _, stdout, _ = ssh.exec_command(
        f"timeout {int(duration_sec)} tail -n 15 -f /opt/crypto_bot/data/logs/live_rl_trader.log",
        get_pty=True,
    )
    try:
        while not stdout.channel.exit_status_ready():
            if stdout.channel.recv_ready():
                chunk = stdout.channel.recv(4096).decode("utf-8", errors="ignore")
                print(chunk, end="", flush=True)
            else:
                time.sleep(0.2)
    except KeyboardInterrupt:
        print("\n⏹️ Просмотр лога остановлен (фоновый бот на VPS продолжает работать автономно).", flush=True)
    finally:
        ssh.close()


def stop_live_daemon(cancel_open_orders: bool = True):
    """Останавливает фоновый демон бота (и локально, и на VPS) и при необходимости снимает активные ордера бота на SafeTrade."""
    pid_file = BASE_DIR / "data" / "logs" / "live_rl_trader.pid"
    if pid_file.exists():
        try:
            os.kill(int(pid_file.read_text().strip()), 15)
        except Exception:
            pass
    from _tools.vps_config import create_ssh_client
    ssh = create_ssh_client()
    _, out, _ = ssh.exec_command(
        "PIDS=$(pgrep -f '[_]tools[./]live_rl_trader' 2>/dev/null | tr '\\n' ' '); "
        "if [ -n \"$PIDS\" ]; then kill -15 $PIDS 2>/dev/null; sleep 1; kill -9 $PIDS 2>/dev/null; echo \"STOPPED:$PIDS\"; "
        "else echo \"NOT_RUNNING\"; fi; rm -f /opt/crypto_bot/data/logs/live_rl_trader.pid"
    )
    res_str = out.read().decode().strip()
    ssh.close()
    print(f"🛑 Статус остановки демона на VPS: {res_str}")
    if cancel_open_orders:
        client = SafeTradePrivateClient(use_vps_bridge=True)
        w_file = BASE_DIR / "models" / "prl" / "rl_execution" / "live_wallet_state.json"
        bot_oids = set()
        if w_file.exists():
            try:
                w_st = json.loads(w_file.read_text(encoding="utf-8"))
                for k in ("active_bid_id", "active_ask_id", "slot2_ask_id"):
                    if w_st.get(k):
                        bot_oids.add(w_st[k])
                for arr_k in ("bid_slots", "ask_slots", "extra_slots"):
                    for item in w_st.get(arr_k, []) or []:
                        if isinstance(item, dict) and item.get("id") is not None:
                            bot_oids.add(item["id"])
            except Exception:
                pass
        for oid in bot_oids:
            try:
                client.cancel_order(oid)
                print(f"✖️ Снят активный ордер бота id={oid}")
            except Exception:
                pass
        print("✅ Открытые заявки бота проверены и сняты (ручные ордера пользователя не затронуты).")


def sync_and_inspect_telemetry(last_n: int = 20) -> pd.DataFrame:
    """Молниеносная онлайн-синхронизация горячей телеметрии RL с VPS (81.19.137.18) через gzip-поток (~1 сек вместо 85 МБ SFTP)."""
    import io
    import gzip
    from _tools.vps_config import create_ssh_client
    hot_dir = BASE_DIR / "data" / "vps_hot"
    proc_dir = BASE_DIR / "data" / "processed" / "prl"
    hot_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)
    local_csv = hot_dir / "prl_rl_telemetry_hot.csv"
    pq_file = proc_dir / "rl_telemetry.parquet"

    print("⏳ Сжатая выгрузка горячей телеметрии с VPS (81.19.137.18)...", flush=True)
    ssh = create_ssh_client(timeout=12.0)
    _, out, _ = ssh.exec_command("gzip -1 -c /opt/crypto_bot/data/realtime/prlusdt/rl_telemetry.csv", timeout=20.0)
    gz_bytes = out.read()
    ssh.close()

    raw_bytes = gzip.decompress(gz_bytes)
    local_csv.write_bytes(raw_bytes)
    df = pd.read_csv(io.BytesIO(raw_bytes))
    df.to_parquet(pq_file, index=False)
    print(f"✅ Онлайн-синхронизация с VPS (81.19.137.18): {len(df):,} тиков ({len(gz_bytes)/1024:.0f} КБ gzip) -> {pq_file.relative_to(BASE_DIR)}", flush=True)
    if len(df) > 0:
        print(f"⏱️ Интервал: {df['ts_msk'].iloc[0]} MSK ➔ {df['ts_msk'].iloc[-1]} MSK | Средняя задержка на VPS: {df['latency_ms'].tail(100).mean():.1f} мс", flush=True)
        print("📊 Распределение действий агента:", df["act_name"].value_counts().to_dict(), flush=True)
    cols_show = [c for c in ["ts_msk", "step", "b1", "a1", "act_name", "v_pred", "pos_qty", "bot_cash_usd", "equity_usd", "latency_ms"] if c in df.columns]
    return df[cols_show].tail(last_n)


def start_live_daemon(budget_usd: float = 54.0, order_usd: float = 54.0, steps: int = 86400, push_wallet: bool = False):
    """Перезапускает автономный фоновый демон Order-3 на VPS (81.19.137.18) после синхронизации кода/чекпоинта."""
    from _tools.vps_config import create_ssh_client
    ssh = create_ssh_client(timeout=12.0)
    try:
        sftp = ssh.open_sftp()
        if sftp.get_channel() is not None:
            sftp.get_channel().settimeout(20.0)
        env_local = BASE_DIR / ".env"
        if env_local.exists():
            sftp.put(str(env_local), "/opt/crypto_bot/.env")
        for mod_name in (
            "system_resources.py", "vps_config.py", "live_rl_trader.py", "order3_live_bridge.py",
            "fused_order3_clean_tick.py", "build_l103_full_knowledge_state.py",
            "live_feature_updater.py", "microstructure_features.py", "canary_scalp_probe.py",
        ):
            loc_mod = BASE_DIR / "_tools" / mod_name
            if loc_mod.exists():
                sftp.put(str(loc_mod), f"/opt/crypto_bot/_tools/{mod_name}")
        for rel_m in ("release_champion_v1.pt", "canary_neural_v1.pt", "l103_whitener_live.pt"):
            loc_m = BASE_DIR / "models" / "prl" / rel_m
            if loc_m.exists():
                sftp.put(str(loc_m), f"/opt/crypto_bot/models/prl/{rel_m}")
        w_local = BASE_DIR / "models" / "prl" / "rl_execution" / "live_wallet_state.json"
        if push_wallet and w_local.exists():
            sftp.put(str(w_local), "/opt/crypto_bot/models/prl/rl_execution/live_wallet_state.json")
        sftp.close()
    except Exception as e:
        print(f"⚠️ SFTP sync warning: {e}")
    stop_live_daemon(cancel_open_orders=False)
    cmd = (
        f"cd /opt/crypto_bot && /opt/crypto_bot/venv/bin/python -m _tools.live_rl_trader "
        f"--mode live --budget-usd {float(budget_usd)} --order-usd {float(order_usd)} --steps {int(steps)} --daemon"
    )
    _, out, err = ssh.exec_command(cmd)
    print(out.read().decode().strip())
    err_s = err.read().decode().strip()
    if err_s:
        print(err_s)
    ssh.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--coin", type=str, default="prl")
    parser.add_argument("--mode", type=str, default="replay", choices=["replay", "shadow", "live"])
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--order-usd", type=float, default=50.0)
    parser.add_argument("--budget-usd", type=float, default=50.0)
    parser.add_argument("--daemon", action="store_true")
    args = parser.parse_args()
    if args.daemon:
        import subprocess
        log_dir = BASE_DIR / "data" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / "live_rl_trader.log"
        pid_file = log_dir / "live_rl_trader.pid"
        cmd = [
            sys.executable, "-u", "-m", "_tools.live_rl_trader",
            "--coin", args.coin, "--mode", args.mode,
            "--steps", str(args.steps), "--order-usd", str(args.order_usd), "--budget-usd", str(args.budget_usd),
        ]
        with open(log_file, "a", encoding="utf-8") as lf:
            proc = subprocess.Popen(cmd, cwd=str(BASE_DIR), stdin=subprocess.DEVNULL, stdout=lf, stderr=lf, start_new_session=True, close_fds=True)
        pid_file.write_text(str(proc.pid), encoding="utf-8")
        print(f"🚀 Фоновый демон запущен (PID={proc.pid}). Лог: {log_file}")
    elif args.mode == "replay":
        run_replay_test(coin=args.coin, steps=args.steps)
    else:
        run_live_or_shadow_loop(coin=args.coin, mode=args.mode, steps=args.steps, order_usd=args.order_usd, budget_usd=args.budget_usd)
