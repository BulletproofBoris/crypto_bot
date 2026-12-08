# Текущий контекст проекта (`Order-11 Apex+`: `order11_apex_v1`, `160D → 38D TeacherBlend`)

- **Актуальная боевая архитектура (`Order-11 Apex+`):**
  - Ядро управления: `compute_order10_apex_step` / `compute_order11_step` в `_tools/order4_optimal_control_engine.py` + адаптер `_tools/order4_live_bridge.py` (`Order4LiveBridge`, O(1) кольцевые суммы + `skip_fk96` ускорение).
  - Конфигурация и параметры: `models/prl/order4_forecaster/order4_champion_passport.json` (`Mix_keep_o6_15`: полированный `o6_cfg26` индексы `[7,12,13,14]` с сохранением `o6[15]=0.89922` для `Storm`, `o7_cfg26` для `Macro-Calm`, полированный `bull_cfg10` `P2_BullPolish` для `Bull Surge`, `en_smart_ask = 1`, `enable_order10_apex = 1`, `enable_order11_apex = 1`, `en_queue_ev = 1` с `qev_alpha = 0.92538`, `qev_escape_mult = 8.06134`; отклонённые gate-ом гипотезы под `= 0`: `en_subtranche_v0 = 0`, `en_slow_bleed = 0`, `en_ask_qev = 0`, `en_liq_cap = 0`, `evseq_weight = 0.0`).
  - Веса прогнозирования (`models/prl/order4_forecaster/live_head/`): `26` бустеров `o4_*.ubj` + `14` глубоких учителей `dx_*.ubj` + 3-сидовая pure-NumPy сеть `o8_neural16_3seed.npz` (+ резервный вес `o10_eventseq16_3seed.npz`).
  - Транспорт и скорость: Zero-Disk-IO RAM-шина `/dev/shm/crypto_bot_rt/` (`_tools/shm_bbo_bus.py`) с `25 ms` SHM-опросом в `_tools/live_rl_trader.py` + оптимизированный `FastNumbaFeatureEngine` + O(1) инкрементальный `_Order3Bridge` (`p50 ~ 39.5–44.3 ms` на боевом VPS).

- **Каузальный конвейер данных, абляции и переобучение:**
  - Обновление данных и реестра: `_tools/sync_live_exchange_and_bot_ledger.py` (`--net-download` / `--local-rebuild`).
  - Стенды Order-11 Apex+: `_tools/build_order11_rolling_wf_dual_gpu.py`, `_tools/sim_order11_apex.py`, `_tools/run_order11_control_research.py`, `_tools/run_order11_deep_polish.py`, `_tools/run_order11_forecaster_research.py`.
  - Авто-рефит 38D голов: `_tools/auto_refit_order9_rolling.py` → `_tools/train_order8_live_heads.py` + `_tools/build_order10_event_seq_dual_gpu.py --live-only` → `Shadow Parity Gate` (`_tools/test_order4_parity.py`).

- **Вспомогательные модели (`deploy_vps.py`):**
  - Резервный `Order-3` чекпоинт: `models/prl/release_champion_v1.pt`, канарейка широкого спреда: `models/prl/canary_neural_v1.pt`, ZCA-отбеливатель: `models/prl/l103_whitener_live.pt`, `order25_live/*.ubj` и WF-бустеры `win_*`.

- **Важное правило:** НЕ читай `.log` файлы целиком! Используй только `tail -n 20` или `manage_task`.
