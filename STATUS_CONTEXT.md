# Текущий контекст проекта (`Order-9 Sovereign`: `order9_sovereign_v1`, `160D → 38D TeacherBlend`)

- **Актуальная боевая архитектура (`Order-9 Sovereign`):**
  - Ядро управления: `compute_order9_sovereign_step` в `_tools/order4_optimal_control_engine.py` + адаптер `_tools/order4_live_bridge.py` (`Order4LiveBridge`).
  - Конфигурация и параметры: `models/prl/order4_forecaster/order4_champion_passport.json` (`o6_cfg26` для `Storm`, `o7_cfg26` для `Macro-Calm`, `bull_cfg10` для `Bull Surge`, `en_smart_ask = 1`, `tcn_weight = 0.0`, `en_soft_regime = 0`, `en_vault_pool = 0`).
  - Веса прогнозирования (`models/prl/order4_forecaster/live_head/`): `26` бустеров `o4_*.ubj` + `14` глубоких учителей `dx_*.ubj` + 3-сидовая pure-NumPy сеть `o8_neural16_3seed.npz`.
  - Транспорт и скорость на VPS (`81.19.137.18`): Zero-Disk-IO RAM-шина `/dev/shm/crypto_bot_rt/` (`_tools/shm_bbo_bus.py`) + оптимизированный потоковый генератор фич (`_tools/live_feature_updater.py`, ~201–224 ms на 1 Гц тик).

- **Каузальный конвейер данных и переобучения:**
  - Обновление данных и реестра: `_tools/sync_live_exchange_and_bot_ledger.py` (`--net-download` / `--local-rebuild`).
  - Чистый мир `TAPE_CLEAN` и абляции: `_tools/build_order9_clean_tape_world.py`, `_tools/build_order9_tcn16_21d.py`, `_tools/sim_order9_sovereign.py`, `_tools/run_order9_sovereign_research.py`.
  - Авто-рефит 38D голов: `_tools/auto_refit_order9_rolling.py` → `_tools/train_order8_live_heads.py` → автоматический `Shadow Parity Gate` (`_tools/test_order4_parity.py`).

- **Вспомогательные модели (`deploy_vps.py`):**
  - Резервный `Order-3` чекпоинт: `models/prl/release_champion_v1.pt`, канарейка широкого спреда: `models/prl/canary_neural_v1.pt`, ZCA-отбеливатель: `models/prl/l103_whitener_live.pt`, `order25_live/*.ubj` и WF-бустеры `win_*`.

- **Важное правило:** НЕ читай `.log` файлы целиком! Используй только `tail -n 20` или `manage_task`.
