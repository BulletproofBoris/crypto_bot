# SafeTrade `Order-9 Sovereign` Autonomous Multi-Regime Trading System (`crypto_bot`)

Автономная каузальная система алгоритмического маркет-мейкинга и управления 6-слотовым спотовым портфелем **`PRL/USDT` (SafeTrade)** с кросс-биржевым радаром (`BigONE`, `Gate.io`, `Ourbit`, `Binance`), 3-режимным ядром (`Storm` + `Macro-Calm` + `Bull Surge`), механизмом `Smart Ask Queue-Lock` и побитовым паритетом симуляции и боя **`0.00e+00`**.

---

## Актуальная архитектура (`Order-9 Sovereign` — `order9_sovereign_v1`)

| Уровень | Ключевые модули | Назначение |
| :--- | :--- | :--- |
| **1. Сбор данных 24/7 + RAM-шина (VPS)** | `_tools/watchdog_collectors.py`<br>`_tools/collect_*_realtime.py`<br>`_tools/shm_bbo_bus.py` | Непрерывный сбор стаканов и ленты `SafeTrade`, `BigONE`, `Gate.io`, `Ourbit`, макро `Binance` и ончейн-метрик; публикация живого BBO в RAM (`/dev/shm/crypto_bot_rt/`) без дискового I/O. |
| **2. Каузальный конвейер данных (`Write-Once Ledger`)** | `_tools/sync_live_exchange_and_bot_ledger.py`<br>`_tools/build_l94_write_once_ledger.py`<br>`_tools/build_l98_stationary_funnel.py`<br>`_tools/build_l100_market_obs_128d.py`<br>`_tools/build_l103_full_knowledge_state.py` | Синхронизация стаканов и боевого лога VPS, декантаминация собственных сделок (`RAW → DEC`, а также `TAPE_CLEAN`), сборка `128D` + `ZCA-96D` + `L500-16D` и ускоренный потоковый расчёт признаков (`_tools/live_feature_updater.py`). |
| **3. Ансамбль прогнозирования (`160D → 38D`)** | `_tools/order4_physical_forecaster.py`<br>`_tools/build_order8_wf21d_dual_gpu.py`<br>`_tools/train_order8_live_heads.py`<br>`_tools/build_order9_tcn16_21d.py` | 38 физических и микроструктурных горизонтов: `26` бустеров `XGBoost` (`o4_*.ubj`) + `14` глубоких учителей `DeepXGB16` (`dx_*.ubj`) + pure-NumPy 3-seed `SwiGLUNet` (`o8_neural16_3seed.npz`). |
| **4. 3-режимный движок оптимального управления** | `_tools/order4_optimal_control_engine.py`<br>`_tools/order4_live_bridge.py`<br>`_tools/sim_order9_sovereign.py`<br>`_tools/run_order9_sovereign_research.py` | Единый Numba-совместимый шаг `compute_order9_sovereign_step` (`Storm o6_cfg26`, `Macro-Calm o7_cfg26`, `Bull Surge bull_cfg10`) с `Smart Ask Queue-Lock`, 1 Гц FIFO+L500 симулятор и абляционный стенд со строгим gate-отбором. |
| **5. Боевой демон, авто-рефит и деплой** | `_tools/live_rl_trader.py`<br>`_tools/auto_refit_order9_rolling.py`<br>`_tools/test_order4_parity.py`<br>`_tools/deploy_vps.py` | Боевое исполнение 6 слотов (`~201–224 ms/tick` на VPS), скользящий 10-дневный авто-рефит с `Shadow Parity Gate`, тест паритета `0.00e+00`, аудит КПД (`_tools/vps_kpd_audit.py`) и деплой одной командой. |

---

## Основные команды эксплуатации

```bash
# 1. Двухфазное обновление данных бирж/логов VPS и пересборка Write-Once реестра:
.venv/bin/python _tools/sync_live_exchange_and_bot_ledger.py --net-download
.venv/bin/python _tools/sync_live_exchange_and_bot_ledger.py --local-rebuild --gpu-id 1

# 2. Скользящий 10-дневный авто-рефит 38D голов с Shadow Parity Gate:
.venv/bin/python _tools/auto_refit_order9_rolling.py

# 3. Проверка побитового паритета Sim/Live Order-9 Sovereign (diff == 0.00e+00) и латентности CPU:
CUDA_VISIBLE_DEVICES="" .venv/bin/python _tools/test_order4_parity.py

# 4. Локальный replay-прогон боевого демона:
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m _tools.live_rl_trader --mode replay --steps 30

# 5. Выгрузка кода/моделей на VPS и мониторинг КПД:
.venv/bin/python _tools/deploy_vps.py
.venv/bin/python _tools/deploy_vps.py --audit-only
```
