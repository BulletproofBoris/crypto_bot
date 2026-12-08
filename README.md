# SafeTrade `Order-11 Apex+` Autonomous Multi-Regime Trading System (`crypto_bot`)

Автономная каузальная система алгоритмического маркет-мейкинга и управления 6-слотовым спотовым портфелем **`PRL/USDT` (SafeTrade)** с кросс-биржевым радаром (`BigONE`, `Gate.io`, `Ourbit`, `Binance`), 3-режимным ядром (`Storm` + `Macro-Calm` + `Bull Surge`), механизмом `Smart Ask Queue-Lock` + `EV Queue-State Feedback` (`qev_alpha=0.92538`), оптимизированным Numba/O(1) тиковым трактом (`~40 ms` на VPS, ускорение в ~2.2×) и побитовым паритетом симуляции и боя **`0.00e+00`**.

---

## Актуальная архитектура (`Order-11 Apex+` — `order11_apex_v1`)

| Уровень | Ключевые модули | Назначение |
| :--- | :--- | :--- |
| **1. Сбор данных 24/7 + RAM-шина 25ms (VPS)** | `_tools/watchdog_collectors.py`<br>`_tools/collect_*_realtime.py`<br>`_tools/shm_bbo_bus.py` | Непрерывный сбор стаканов и ленты `SafeTrade`, `BigONE`, `Gate.io`, `Ourbit`, макро `Binance` и ончейн-метрик; публикация живого BBO в RAM (`/dev/shm/crypto_bot_rt/`) и субсекундный триггер демона с интервалом `25 ms`. |
| **2. Каузальный конвейер + Fast Numba Streamer** | `_tools/sync_live_exchange_and_bot_ledger.py`<br>`_tools/build_l94_write_once_ledger.py`..`_tools/build_l103_full_knowledge_state.py`<br>`_tools/fast_numba_streamer.py`<br>`_tools/live_feature_updater.py` | Синхронизация стаканов и боевого лога VPS (`RAW → DEC`, `TAPE_CLEAN`), сборка `128D` + `ZCA-96D` + `L500-16D`, и потоковый Numba-движок `FastNumbaFeatureEngine` (`~30x` быстрее на шаге). |
| **3. Ансамбль прогнозирования (`160D → 38D`)** | `_tools/order4_physical_forecaster.py`<br>`_tools/build_order8_wf21d_dual_gpu.py`<br>`_tools/build_order11_rolling_wf_dual_gpu.py`<br>`_tools/train_order8_live_heads.py` | 38 физических и микроструктурных горизонтов: `26` бустеров `XGBoost` (`o4_*.ubj`) + `14` глубоких учителей `DeepXGB16` (`dx_*.ubj`) + pure-NumPy 3-seed `SwiGLUNet` (`o8_neural16_3seed.npz`) + инфраструктура калиброванной `EventSeqNet16` (`o10_eventseq16_3seed.npz`). |
| **4. Многорежимный движок оптимального управления** | `_tools/order4_optimal_control_engine.py`<br>`_tools/order4_live_bridge.py`<br>`_tools/sim_order11_apex.py`<br>`_tools/run_order11_control_research.py` | Единый Numba-шаг `compute_order10_apex_step` / `compute_order11_step` (`Mix_keep_o6_15`: `Storm` + `Macro-Calm` + `Bull Surge` `P2_BullPolish` + `EV Queue-State` `qev_alpha=0.92538`, `qev_escape_mult=8.06134`), 1 Гц FIFO+L500 симулятор и строгий не-деградационный отбор. |
| **5. Боевой демон, авто-рефит и деплой** | `_tools/live_rl_trader.py`<br>`_tools/auto_refit_order9_rolling.py`<br>`_tools/test_order4_parity.py`<br>`_tools/test_fast_streamer_parity.py`<br>`_tools/deploy_vps.py` | Боевое исполнение 6 слотов с `25 ms` реакцией на смену BBO, скользящий авто-рефит голов, паритет фич (`max_diff < 1e-13`) и движка (`0.00e+00`), аудит КПД (`_tools/vps_kpd_audit.py`) и деплой на VPS. |

---

## Основные команды эксплуатации

```bash
# 1. Двухфазное обновление данных бирж/логов VPS и пересборка Write-Once реестра:
.venv/bin/python _tools/sync_live_exchange_and_bot_ledger.py --net-download
.venv/bin/python _tools/sync_live_exchange_and_bot_ledger.py --local-rebuild --gpu-id 1

# 2. Скользящий авто-рефит 38D голов с Shadow Parity Gate:
.venv/bin/python _tools/auto_refit_order9_rolling.py

# 3. Проверка паритета FastNumbaFeatureEngine и Order-10 Apex (diff == 0.00e+00):
CUDA_VISIBLE_DEVICES="" .venv/bin/python _tools/test_fast_streamer_parity.py
CUDA_VISIBLE_DEVICES="" .venv/bin/python _tools/test_order4_parity.py

# 4. Локальный replay-прогон боевого демона:
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m _tools.live_rl_trader --mode replay --steps 30

# 5. Выгрузка кода/моделей на VPS и мониторинг КПД:
.venv/bin/python _tools/deploy_vps.py
.venv/bin/python _tools/deploy_vps.py --audit-only
```
