#!/usr/bin/env python3
"""
_tools/deploy_vps.py
=============================================================================
Единый скрипт синхронизации и мониторинга боевого бота на VPS (81.19.137.18).
Запускается ВСЕГДА одной и той же командой без аргументов:
    /home/restorator/crypto_bot/.venv/bin/python _tools/deploy_vps.py

Автоматически определяет по локальному стейту (data/logs/.vps_sync_state.json):
1. Изменился ли код (_tools/live_rl_trader.py и др.) -> загружает и перезапускает сервис.
2. Изменился ли чемпион (models/prl/release_champion_v1.pt) -> загружает для Hot-Reload без рестарта.
3. Всегда выводит статус сервиса, сводку кошелька/слотов и последние 50 строк лога.
=============================================================================
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from _tools.vps_config import VPS_HOST, create_ssh_client

STATE_PATH = BASE_DIR / "data" / "logs" / ".vps_sync_state.json"
CODE_FILES = (
    "_tools/system_resources.py",
    "_tools/vps_config.py",
    "_tools/live_rl_trader.py",
    "_tools/order3_live_bridge.py",
    "_tools/order4_optimal_control_engine.py",
    "_tools/order4_live_bridge.py",
    "_tools/order4_physical_forecaster.py",
    "_tools/shm_bbo_bus.py",
    "_tools/build_l103_full_knowledge_state.py",
    "_tools/canary_scalp_probe.py",
    "_tools/fused_order3_clean_tick.py",
    "_tools/microstructure_features.py",
    "_tools/fast_numba_streamer.py",
    "_tools/live_feature_updater.py",
    "_tools/collect_safetrade_realtime.py",
    "_tools/collect_bigone_realtime.py",
    "_tools/collect_gate_realtime.py",
    "_tools/collect_ourbit_realtime.py",
    "_tools/collect_binance_macro.py",
    "_tools/collect_onchain_and_rules.py",
    "_tools/watchdog_collectors.py",
    "_tools/rotate_and_upload.py",
    "_tools/trim_telemetry_inplace.py",
    "_tools/vps_kpd_audit.py",
)
AUX_MODEL_FILES = (
    "models/prl/order4_forecaster/order4_champion_passport.json",
    "models/prl/canary_neural_v1.pt",
    "models/prl/l103_whitener_live.pt",
    "data/features/selected_features.json",
    "data/features/selected_features_stationary_v2.json",
)
CHAMP_FILE = "models/prl/release_champion_v1.pt"


def _discover_latest_wf_ubj_files() -> list[str]:
    rels: list[str] = []
    for sub in (
        "models/prl/variant_a_order1",
        "models/prl/order2_wf",
        "models/prl/order1_wave_wf",
        "models/prl/l98_o1_wf",
        "models/prl/l98_wave_wf",
        "models/prl/l98_o2_wf",
    ):
        d_root = BASE_DIR / sub
        if not d_root.exists():
            continue
        wins = sorted([d for d in d_root.glob("win_*") if d.is_dir()], key=lambda p: int(p.name.split("_")[1]))
        for w_dir in wins[-2:]:
            for f in sorted(w_dir.glob("*.ubj")):
                rels.append(str(f.relative_to(BASE_DIR)))
    o25_root = BASE_DIR / "models/prl/order25_live"
    if o25_root.exists():
        for f25 in sorted(o25_root.glob("*.ubj")):
            rels.append(str(f25.relative_to(BASE_DIR)))
    o4_root = BASE_DIR / "models/prl/order4_forecaster/live_head"
    if o4_root.exists():
        for f4 in sorted(list(o4_root.glob("*.ubj")) + list(o4_root.glob("*.npz"))):
            rels.append(str(f4.relative_to(BASE_DIR)))
    return rels


def _file_sig(p: Path) -> str:
    if not p.exists():
        return ""
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()[:16]


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def _remote_atomic_mv(ssh, tmp_rem: str, fin_rem: str) -> None:
    cmd = f"mv -f {shlex.quote(tmp_rem)} {shlex.quote(fin_rem)}"
    _, out_ch, err_ch = ssh.exec_command(cmd)
    rc = out_ch.channel.recv_exit_status()
    if rc != 0:
        err_msg = err_ch.read().decode("utf-8", errors="ignore").strip()
        raise RuntimeError(f"Remote mv failed (rc={rc}): {err_msg}")


def main():
    parser = argparse.ArgumentParser(description="Синхронизация и мониторинг боевого бота на VPS")
    parser.add_argument(
        "--no-start",
        action="store_true",
        help="Выгрузить код/модели на VPS и остановить сервис без запуска торговли",
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Только чтение статуса сервиса, последних тиков и КПД на VPS без загрузки файлов и без рестарта",
    )
    parser.add_argument(
        "--git-push",
        action="store_true",
        help="Явно выполнить git commit & push после деплоя на VPS",
    )
    args = parser.parse_args()

    prev_state = {}
    if STATE_PATH.exists():
        try:
            prev_state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except Exception:
            prev_state = {}

    cur_state = {}
    changed_code = []
    for rel_f in CODE_FILES:
        sig = _file_sig(BASE_DIR / rel_f)
        cur_state[rel_f] = sig
        if sig and prev_state.get(rel_f) != sig:
            changed_code.append(rel_f)

    changed_aux = []
    for rel_m in list(AUX_MODEL_FILES) + _discover_latest_wf_ubj_files():
        msig = _file_sig(BASE_DIR / rel_m)
        if msig:
            cur_state[rel_m] = msig
            if prev_state.get(rel_m) != msig:
                changed_aux.append(rel_m)

    champ_sig = _file_sig(BASE_DIR / CHAMP_FILE)
    cur_state[CHAMP_FILE] = champ_sig
    changed_champ = bool(champ_sig and prev_state.get(CHAMP_FILE) != champ_sig)

    print(f"🔌 Подключение к боевому VPS ({VPS_HOST or 'configured host'})...")
    ssh = create_ssh_client(timeout=15.0)
    try:
        if args.audit_only:
            cmd = (
                "echo '=== SERVICE ==='; systemctl is-active live-rl-prl-l9.service; "
                "echo '=== FILLS & HOT-RELOADS ==='; grep -E '24-SLOT FILL|HOT-RELOAD CHAMPION' /opt/crypto_bot/data/logs/live_rl_trader.log | tail -n 20; "
                "echo '=== LOG (last 40 lines) ==='; tail -n 40 /opt/crypto_bot/data/logs/live_rl_trader.log"
            )
            _, out_t, _ = ssh.exec_command(cmd)
            print(out_t.read().decode("utf-8", errors="ignore").strip())
            from _tools.vps_kpd_audit import print_vps_kpd_summary
            print_vps_kpd_summary(ssh)
            return
        if changed_code or changed_aux or changed_champ:
            rem_dirs = sorted({f"/opt/crypto_bot/{Path(r).parent}" for r in (changed_code + changed_aux + [CHAMP_FILE])})
            if rem_dirs:
                _, out_mk, _ = ssh.exec_command("mkdir -p " + " ".join(shlex.quote(d) for d in rem_dirs))
                out_mk.channel.recv_exit_status()
            sftp = ssh.open_sftp()
            try:
                for rel_f in changed_code + changed_aux:
                    loc = BASE_DIR / rel_f
                    tmp_rem = f"/opt/crypto_bot/{rel_f}.tmp"
                    fin_rem = f"/opt/crypto_bot/{rel_f}"
                    sftp.put(str(loc), tmp_rem)
                    _remote_atomic_mv(ssh, tmp_rem, fin_rem)
                    print(f"✅ [VPS SYNC] {rel_f} -> {fin_rem}")

                if changed_champ:
                    loc_c = BASE_DIR / CHAMP_FILE
                    tmp_c = f"/opt/crypto_bot/{CHAMP_FILE}.tmp"
                    fin_c = f"/opt/crypto_bot/{CHAMP_FILE}"
                    sftp.put(str(loc_c), tmp_c)
                    _remote_atomic_mv(ssh, tmp_c, fin_c)
                    print(f"🔥 [VPS SYNC CHAMP] {loc_c.name} (sig={champ_sig}) -> {fin_c} (Hot-Reload)")
            finally:
                sftp.close()

        if args.no_start:
            _, out_r, _ = ssh.exec_command(
                "systemctl stop live-rl-prl-l9.service; systemctl is-active live-rl-prl-l9.service"
            )
            print(f"⏸️ [VPS STAGE ONLY — SERVICE STOPPED]: {out_r.read().decode('utf-8', errors='ignore').strip()}")
        else:
            collector_map = {
                "_tools/collect_safetrade_realtime.py": "safetrade-collector.service",
                "_tools/collect_bigone_realtime.py": "bigone-collector.service",
                "_tools/collect_gate_realtime.py": "gate-collector.service",
                "_tools/collect_ourbit_realtime.py": "ourbit-collector.service",
                "_tools/collect_binance_macro.py": "binance-collector.service",
                "_tools/collect_onchain_and_rules.py": "onchain-collector.service",
            }
            non_trader_only = {
                "_tools/collect_safetrade_realtime.py",
                "_tools/collect_bigone_realtime.py",
                "_tools/collect_gate_realtime.py",
                "_tools/collect_ourbit_realtime.py",
                "_tools/collect_binance_macro.py",
                "_tools/collect_onchain_and_rules.py",
                "_tools/watchdog_collectors.py",
                "_tools/rotate_and_upload.py",
                "_tools/trim_telemetry_inplace.py",
                "_tools/vps_kpd_audit.py",
            }
            for cf, svc in collector_map.items():
                if cf in changed_code:
                    _, out_c, _ = ssh.exec_command(f"systemctl restart {svc} && sleep 1 && systemctl is-active {svc}")
                    print(f"🔄 [VPS COLLECTOR RESTART {svc}]: {out_c.read().decode('utf-8', errors='ignore').strip()}")

            changed_trader_code = [f for f in changed_code if f not in non_trader_only]
            _, out_act, _ = ssh.exec_command("systemctl is-active live-rl-prl-l9.service")
            is_act = out_act.read().decode("utf-8", errors="ignore").strip() == "active"
            if changed_trader_code or changed_aux or not is_act:
                _, out_r, _ = ssh.exec_command(
                    "systemctl restart live-rl-prl-l9.service && sleep 6 && systemctl is-active live-rl-prl-l9.service"
                )
                print(f"🔄 [VPS SERVICE RESTART]: {out_r.read().decode('utf-8', errors='ignore').strip()}")

        _atomic_write_json(STATE_PATH, cur_state)

        cmd = (
            "echo '=== SERVICE ==='; systemctl is-active live-rl-prl-l9.service; "
            "echo '=== FILLS & HOT-RELOADS ==='; grep -E '24-SLOT FILL|O4-v2 PLACE|O4-v2 CANCEL|HOT-RELOAD|ORDER-4 v2' /opt/crypto_bot/data/logs/live_rl_trader.log | tail -n 25; "
            "echo '=== LOG (last 40 lines) ==='; tail -n 40 /opt/crypto_bot/data/logs/live_rl_trader.log"
        )
        _, out_t, _ = ssh.exec_command(cmd)
        print(out_t.read().decode("utf-8", errors="ignore").strip())
        from _tools.vps_kpd_audit import print_vps_kpd_summary
        print_vps_kpd_summary(ssh)
    finally:
        ssh.close()

    if not args.git_push:
        return
    try:
        subprocess.run(
            [
                "git",
                "add",
                "README.md",
                "STATUS_CONTEXT.md",
                "models/prl/release_champion_v1.pt",
                "models/prl/canary_neural_v1.pt",
                "models/prl/l103_whitener_live.pt",
                "models/prl/order25_live",
                "_tools",
            ],
            cwd=str(BASE_DIR),
            check=False,
            capture_output=True,
            text=True,
        )
        diff_res = subprocess.run(
            ["git", "diff", "--cached", "--quiet"],
            cwd=str(BASE_DIR),
            check=False,
        )
        if diff_res.returncode != 0:
            c_res = subprocess.run(
                [
                    "git",
                    "commit",
                    "-m",
                    f"Auto-sync 24-slot engine & release_champion_v1.pt (sig={champ_sig})",
                ],
                cwd=str(BASE_DIR),
                check=False,
                capture_output=True,
                text=True,
            )
            p_res = subprocess.run(
                ["git", "push"],
                cwd=str(BASE_DIR),
                check=False,
                capture_output=True,
                text=True,
            )
            print(f"📦 [GIT PUSH]: rc={p_res.returncode} | {c_res.stdout.strip().splitlines()[-1] if c_res.stdout.strip() else ''} | {p_res.stderr.strip()}")
    except Exception as e_git:
        print(f"⚠️ [GIT PUSH WARN]: {e_git}")


if __name__ == "__main__":
    main()
