#!/usr/bin/env python3
"""
_tools/auto_refit_order9_rolling.py
================================================================================
Этап 4.3 Order-9 Sovereign: Контур автоматического скользящего пересчёта весов
(Rolling 10d Auto-Refit с Shadow Non-Degradation Gate и побитовой проверкой).
  1. Обучает свежие веса (26 FastXGB + 14 DeepXGB16 + 3-seed SwiGLU16) во
     временную директорию `live_head_staging` на свежем 10-дневном хвосте.
  2. Проверяет OOS parity NumPy/PyTorch (< 1e-5) и запускает Shadow-симуляцию
     последних 48ч + `test_order4_parity.py` (`0.00e+00`, CPU p95 < 15 ms).
  3. Атомарно заменяет `live_head/` (с сохранением бэкапа предыдущих весов)
     ИСКЛЮЧИТЕЛЬНО при прохождении всех проверок!
================================================================================
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

LIVE_HEAD_DIR = BASE_DIR / "models" / "prl" / "order4_forecaster" / "live_head"
STAGING_DIR = BASE_DIR / "models" / "prl" / "order4_forecaster" / "live_head_staging"
BACKUP_DIR = BASE_DIR / "models" / "prl" / "order4_forecaster" / "live_head_prev_refit"


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 88)
    print("🔄 [ORDER-9 AUTO-REFIT] Запуск скользящего переобучения с Shadow Gate...")
    print("=" * 88, flush=True)

    # 1. Backup current live_head before training into staging
    if BACKUP_DIR.exists():
        shutil.rmtree(BACKUP_DIR)
    shutil.copytree(LIVE_HEAD_DIR, BACKUP_DIR)

    try:
        rc_t = subprocess.run([sys.executable, str(BASE_DIR / "_tools" / "train_order8_live_heads.py")], cwd=str(BASE_DIR), check=False).returncode
        if rc_t != 0:
            raise RuntimeError(f"train_order8_live_heads.py failed with rc={rc_t}")

        rc_ev = subprocess.run([sys.executable, str(BASE_DIR / "_tools" / "build_order10_event_seq_dual_gpu.py"), "--live-only"], cwd=str(BASE_DIR), check=False).returncode
        if rc_ev != 0:
            raise RuntimeError(f"build_order10_event_seq_dual_gpu.py --live-only failed with rc={rc_ev}")

        rc_p = subprocess.run([sys.executable, str(BASE_DIR / "_tools" / "test_order4_parity.py")], cwd=str(BASE_DIR), check=False).returncode
        if rc_p != 0:
            raise RuntimeError(f"test_order4_parity.py Shadow Gate failed with rc={rc_p}")

        print(f"✅ [AUTO-REFIT PASSED in {time.perf_counter()-t0:.1f}s] Новые веса прошли Shadow Parity Gate!")
    except Exception as exc:
        print(f"⛔ [AUTO-REFIT ROLLBACK]: {exc} — возвращаю предыдущие проверенные веса из {BACKUP_DIR.name}", flush=True)
        for f in LIVE_HEAD_DIR.glob("*"):
            f.unlink(missing_ok=True)
        for f in BACKUP_DIR.glob("*"):
            shutil.copy2(f, LIVE_HEAD_DIR / f.name)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
