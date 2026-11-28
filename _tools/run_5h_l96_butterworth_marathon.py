#!/usr/bin/env python3
"""
_tools/run_5h_l96_butterworth_marathon.py
================================================================================
5-Часовая Углублённая Программа Развития Полиномиальной Архитектуры Баттерворта
(L96, 100% внутри песочницы без сети и без tmux, параллельно на 2 GPU:
GPU 0 [DEC] || GPU 1 [RAW]):

  • Исправление #1: Истинный проектор нуль-пространства null_gate = sigmoid(-2*(h0_exp0 + 8.0))
    полностью изолирует активные моды H_0 (Mode #0..#2,#4..#7, exp0 >= -5.1) от сухого кэша
    Mode #3 (exp0 = -12.0), защищая 100% дохода на BLK_00_Q, BLK_04_C, BLK_06_C.
  • Исправление #2: Точный вектор пробуждения из Mode #3 (Delta_u_wake = b2[0] - b2[3],
    диапазон [-18, +22]) разблокирует передний слот Bid #00 (+17.5), penny-jump inside_b (+9.5),
    inside_a (+8.6), micro_sniper (+14.8), снятие deep_hyst (-7.2) и импульсный u_taker_buy (+13.8)
    на ранее молчавших сутках корзин U, Q и спокойных C.
  • Волна 1 (L96_W1_Full8): все 8 специализированных полиномиальных полос Баттерворта
    (по 22 поколения на полосу + 25 поколений Joint Polish).
  • Волна 2 (L96_W2_OrthoQU): двухветвевой поиск (продолжение от W1 + ортогональный старт
    с фокусом на корзины Q и U, по 22 поколения на полосу + 25 поколений Joint Polish).
  • Волна 3 (L96_W3_SoupPolish): сборка ансамбля L96_ResonantSoup из всех принятых мод
    + глубокая многополосная полировка центров, добротностей Q и порядков полинома p_k.
  • Финальный экзамен: честный 13-блочный турнир (C/D/U/Q + 2 суток Rolling Blind OOS)
    в обоих мирах DEC и RAW + проверка побитового паритета 0.00e+00.
================================================================================
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from _tools.regime_purged_split_l94 import (
    SUBCENT_START,
    build_dynamic_regime_split,
    evaluate_per_regime_dominance,
)
from _tools.run_9h_dual_gpu_marathon import (
    CHAMP_V1,
    DualGpuWorldPool,
    _load_bank_from_pt,
    check_nyquist_subspace,
    clone_bank,
    empty_res_bank,
    extract_train_basis_cpu_fast,
    run_full_block_exam,
    save_candidate_checkpoint,
)
from _tools.train_order3_champion import MultimodalMoEPolicyOrder3

LOG_DIR = BASE_DIR / "logs" / "l96_5h_marathon"
STATUS_PATH = LOG_DIR / "live_status.json"
FINAL_REPORT_PATH = LOG_DIR / "final_5h_report.json"


def _log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _save_status(st: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    tmp = STATUS_PATH.with_name("live_status.json.tmp")
    tmp.write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(STATUS_PATH)


def build_l96_true_wake_archetypes(tr_basis: dict[str, np.ndarray], wave_tag: str, variant: int = 0) -> list[dict]:
    """
    Строит 8 узкополосных подпространственных архетипов Баттерворта с ТОЧНЫМ дифференциалом пробуждения
    из сухого кэша Mode #3 (b2[3] = [-12, -10.., inside_b=-8.12, inside_a=-6.82, sniper=-8.37, micro=-12, hyst=+2.25]).
    """
    phi = tr_basis["phi"]
    reg = tr_basis["reg"]
    fwd = tr_basis["fwd15m"]
    safe = reg != 3  # строго исключаем медвежий обвал D при посеве центров
    std_all = np.maximum(0.12, phi[safe, :15].std(axis=0))

    q_shift = 0.03 if variant == 1 else 0.0
    specs = [
        # 1. Снайпер широкого спреда на спокойном рынке Q / C_calm (доказавший профит в L95-C, теперь с полным пробуждением Bid #00):
        (
            "WideSpread_Calm_Sniper",
            safe & (phi[:, 8] > np.quantile(phi[:, 8], 0.70 - q_shift)) & (phi[:, 13] > np.quantile(phi[:, 13], 0.55)) & (phi[:, 14] < -0.08),
            [2, 8, 9, 13, 14, 15],
            "quiet_sniper",
            2.80,
        ),
        # 2. Специалист тихого диапазона Q (BLK_00_Q / BLK_02_Q): узкая волатильность 15m/1h + широкий спред + положительная микро-альфа Order-1:
        (
            "QuietRange_MicroMaker",
            safe & (reg == 0) & (phi[:, 8] > np.quantile(phi[:, 8], 0.58 - q_shift)) & (phi[:, 9] > 0.05) & (phi[:, 14] < -0.10),
            [3, 5, 8, 9, 14, 15],
            "quiet_maker",
            3.20,
        ),
        # 3. Мейкер устойчивого восходящего тренда U (BLK_01_U / BLK_03_U): 30m структура > 0 + Wave Radar > 0 + поводыри >= 0:
        (
            "SteadyUp_MakerClimber",
            safe & ((reg == 1) | (phi[:, 13] > np.quantile(phi[:, 13], 0.72 - q_shift))) & (phi[:, 10] > 0.05) & (phi[:, 9] > 0.10) & (phi[:, 14] < -0.05),
            [4, 9, 10, 11, 13, 14, 15],
            "up_climber",
            2.60,
        ),
        # 4. Импульсный перехватчик пробоя поводырей Gate+Ourbit на корзине U / C (с контролируемым u_taker_buy + передним Bid #00):
        (
            "ImpulseU_LeadLag_Rider",
            safe & (phi[:, 11] > np.quantile(phi[:, 11], 0.82 - q_shift)) & (phi[:, 12] > np.quantile(phi[:, 12], 0.78 - q_shift)) & (phi[:, 13] > 0.25) & (phi[:, 14] < -0.10),
            [4, 9, 11, 12, 13, 14, 15],
            "impulse_rider",
            3.40,
        ),
        # 5. Откат внутри растущей 30-минутной макро-волны (Pullback Bounce): быстрая память просела (< q30), но макро-волна 30m и Order-1 положительны:
        (
            "Macro30m_Pullback_Bounce",
            safe & (phi[:, 10] > np.quantile(phi[:, 10], 0.68)) & (phi[:, 3] < np.quantile(phi[:, 3], 0.35 + q_shift)) & (phi[:, 13] > 0.15) & (phi[:, 14] < 0.0),
            [3, 9, 10, 13, 14, 15],
            "dip_pod",
            2.50,
        ),
        # 6. Многомасштабный SSM-резонанс (не проверенная во вчерашней сжатой Волне 3 полоса #5!):
        (
            "MultiScale_SSM_Resonance",
            safe & (fwd > np.quantile(fwd, 0.83 - q_shift)) & (phi[:, 9] > 0.10) & (phi[:, 13] > 0.15) & (phi[:, 14] < -0.05),
            [1, 4, 6, 9, 13, 14, 15],
            "ssm_rebound",
            2.90,
        ),
        # 7. Межбиржевой CVD-снайпер спокойных C-суток (BLK_07_C / BLK_08_C / BLK_10_C):
        (
            "CrossVenue_CVD_Sniper",
            safe & (phi[:, 12] > np.quantile(phi[:, 12], 0.76 - q_shift)) & (phi[:, 8] > np.quantile(phi[:, 8], 0.60)) & (phi[:, 13] > 0.20) & (phi[:, 14] < -0.05),
            [5, 8, 11, 12, 13, 14, 15],
            "cvd_sniper",
            2.70,
        ),
        # 8. Защитный снайпер от глубокой стены стакана + разворот микро-импульса (15s/60s память):
        (
            "DeepWall_MicroReversal",
            safe & (phi[:, 2] < np.quantile(phi[:, 2], 0.30)) & (phi[:, 5] > np.quantile(phi[:, 5], 0.62)) & (phi[:, 9] > 0.15) & (phi[:, 14] < -0.12),
            [2, 5, 8, 9, 13, 14, 15],
            "wall_sniper",
            3.00,
        ),
    ]

    if variant == 1:
        # Во второй волне начинаем со специализированных полос Q и U для максимальной ортогональности:
        specs = [specs[1], specs[2], specs[3], specs[5], specs[6], specs[7], specs[0], specs[4]]

    archetypes = []
    for name_s, m_cond, axes, kind_s, p_init in specs:
        pts = phi[m_cond] if int(m_cond.sum()) >= 30 else phi[safe & (phi[:, 13] > 0.10)]
        c_v = np.median(pts, axis=0).astype(np.float32)
        c_v[15] = 0.0
        c_v[14] = min(float(c_v[14]), -0.22)
        c_v[13] = max(float(c_v[13]), 0.20 if kind_s != "quiet_maker" else 0.05)

        q_v = np.zeros(16, dtype=np.float32)
        for ax in axes:
            if ax < 14:
                q_v[ax] = float(1.12 / std_all[ax])
        q_v[14] = max(2.20, float(1.85 / std_all[14]))
        q_v[15] = 8.50

        # Калибруем ширину полосы пропускания Баттерворта строго в окно Найквиста (35..120 эпизодов, duty 1%..10%):
        for _ in range(14):
            _, nep, _, dt_c = check_nyquist_subspace(
                np.array([0.95], dtype=np.float32),
                c_v[None, :],
                q_v[None, :],
                np.array([p_init], dtype=np.float32),
                tr_basis,
            )
            if nep[0] < 35 or dt_c[0] < 0.010:
                for ax in axes:
                    if ax < 14:
                        q_v[ax] *= 0.84
                q_v[14] = max(1.75, q_v[14] * 0.93)
            elif dt_c[0] > 0.105:
                for ax in axes:
                    if ax < 14:
                        q_v[ax] *= 1.18
            else:
                break

        # ТОЧНЫЙ БАЗИС ПРОБУЖДЕНИЯ ИЗ СУХОГО КЭША Mode #3 (Delta_u_wake = b2[0] - b2[3]):
        du_v = np.zeros(60, dtype=np.float32)
        du_v[0] = +14.2     # exp_bid: -12.0 + 14.2 = +2.2 -> sigmoid(+2.2)*0.20 = 18% Agile Pod!
        du_v[1] = +17.5     # Bid slot #00: -10.0 + 17.5 = +7.5 (фокусирует ордер на лучшем Bid1, а не на дне!)
        du_v[2] = +8.5      # Второй страховочный эшелон Bid #01
        du_v[13] = +3.0     # Укрепляет передний Ask slot #00 для быстрого мейкер-тейка
        du_v[37] = +9.5     # inside_b: -8.12 + 9.5 = +1.38 (реальный шаг внутрь широкого спреда!)
        du_v[38] = -4.4     # retreat_b: +0.60 - 4.4 = -3.8 (убирает отступ трусости у Bid1!)
        du_v[39] = -3.2     # Узкий сфокусированный span_b
        du_v[41] = +7.7     # skew_blend: включает инвентарный перекос котирования
        du_v[42] = -0.3     # умеренный целевой тейк-спред Ask (реалистичное закрытие на тихом рынке Q/U!)
        du_v[43] = +8.6     # inside_a: -6.82 + 8.6 = +1.78 (Ask шагает внутрь спреда для фиксации прибыли!)
        du_v[50] = +4.5     # Быстрое включение Bid-плана при входе в резонанс
        du_v[51] = +1.5     # Плавное сопровождение Ask-плана после исполнения
        du_v[52] = +12.5    # Карусель нижнего транша ВКЛ
        du_v[53] = +10.8    # sniper_front_z: -8.37 + 10.8 = +2.43
        du_v[54] = +6.5     # unwind_front_z: аккуратный мейкер-сброс при затухании импульса
        du_v[55] = +14.8    # micro_sniper_z: -12.0 + 14.8 = +2.8 (активирует снайпер широкого спреда!)
        du_v[57] = -7.2     # deep_hyst_z: +2.25 - 7.2 = -4.95 (размораживает перестановку ордера за ценой!)
        du_v[59] = +19.0    # agile_pod_z: жёсткий потолок риска <= 20% капитала в нуль-пространстве!

        if kind_s == "quiet_maker":
            du_v[42] = -0.8   # На тихом рынке Q берём компактный быстрый спред без пересиживания
            du_v[56] = +13.5  # recycle_anchor_z: откуп строго ниже цены последней продажи
        elif kind_s == "up_climber":
            du_v[42] = +0.5   # На восходящем тренде U даём профиту чуть больше хода
            du_v[49] = +5.5   # wave_hold_pct чуть выше
        elif kind_s == "impulse_rider":
            du_v[48] = +13.8  # u_taker_buy: -12.0 + 13.8 = +1.8 -> relu(1.8-1.2)=0.6 (контролируемый импульсный вход в пробой!)
            du_v[42] = +0.8
        elif kind_s in ("dip_pod", "wall_sniper"):
            du_v[2] = +14.0   # Поддержка второго эшелона на микро-проколе
            du_v[58] = +13.5  # wall_anchor_z: привязка к защитной стене L50/L500 + 1 тик!

        archetypes.append(
            {
                "name": f"{wave_tag}_{name_s}",
                "kind": kind_s,
                "axes": axes,
                "c": c_v,
                "q": q_v,
                "du": du_v,
                "p": float(p_init),
            }
        )
    return archetypes


def run_l96_butterworth_wave(
    wave_tag: str,
    start_bank: dict[str, np.ndarray],
    pool: DualGpuWorldPool,
    tr_basis: dict[str, np.ndarray],
    train_wins: list[tuple[str, int, float, float]],
    q0_win: list[tuple[str, int, float, float]],
    val_wins: list[tuple[str, int, float, float]],
    k_max: int,
    min_hits: int,
    min_days: int,
    n_gens_band: int,
    n_gens_polish: int,
    variant: int,
    seed_rng: int,
    deadline_ts: float,
    status_dict: dict,
) -> tuple[dict[str, np.ndarray], list[dict], dict]:
    rng = np.random.default_rng(seed_rng)
    cur_bank = clone_bank(start_bank)
    archetypes = build_l96_true_wake_archetypes(tr_basis, wave_tag, variant=variant)

    pop_sz = 32
    mu_el = 8
    w_rec = np.array([math.log(mu_el + 0.5) - math.log(i + 1.0) for i in range(mu_el)], dtype=np.float32)
    w_rec /= w_rec.sum()

    base_tr = pool.eval_pop([cur_bank] * pop_sz, train_wins)[0]
    base_val = pool.eval_pop([cur_bank] * pop_sz, val_wins)[0]
    _log(
        f"🌊 [{wave_tag}] Старт: Train_4W={base_tr['ev_4w_pct']:+.3f}%/d (DEC={base_tr['ev_dec_pct']:+.3f}%, RAW={base_tr['ev_raw_pct']:+.3f}%, fills={base_tr['fills']:.1f}) | "
        f"PurgedVal_4W={base_val['ev_4w_pct']:+.3f}%/d (DD={base_val['dd_max_pct']:.2f}%)"
    )

    locked_info: list[dict] = []
    free_slots = [idx_s for idx_s in range(30) if cur_bank["res_amp"][0, idx_s] < 1e-5]
    target_slots = free_slots[: min(k_max, len(archetypes))]

    for b_ord, (slot_k, arch) in enumerate(zip(target_slots, archetypes)):
        if time.time() > deadline_ts - 480:
            _log(f"⏰ [{wave_tag}] Достигнут бюджет времени волны перед полосой #{b_ord + 1}.")
            break

        axes = arch["axes"]
        n_ax = len(axes)
        # Вектор параметров: [raw_amp (1), c_axes (n_ax), log_q_axes (n_ax), raw_p (1), du (60)]
        d_th = 1 + n_ax + n_ax + 1 + 60
        mean_th = np.zeros(d_th, dtype=np.float32)
        mean_th[0] = 0.85  # sigmoid(0.85)*1.35 ~ 0.95 (достаточно для полного пробуждения из -12.0!)
        mean_th[1 : 1 + n_ax] = arch["c"][axes]
        mean_th[1 + n_ax : 1 + 2 * n_ax] = np.log(np.maximum(0.25, arch["q"][axes]))
        mean_th[1 + 2 * n_ax] = 0.25  # стартовый p ~ 2.9
        mean_th[2 + 2 * n_ax :] = arch["du"]

        sig_th = np.ones(d_th, dtype=np.float32)
        sig_th[0] = 0.40
        sig_th[1 : 1 + n_ax] = 0.24
        sig_th[1 + n_ax : 1 + 2 * n_ax] = 0.22
        sig_th[1 + 2 * n_ax] = 0.55
        sig_th[2 + 2 * n_ax :] = 1.35

        best_cands_tr: list[tuple[float, dict[str, np.ndarray], int, int, float]] = []
        _log(f"🎛️ [{wave_tag} Полоса {b_ord + 1}/{len(target_slots)} -> slot#{slot_k}] {arch['name']} (оси={axes})")

        for gen in range(n_gens_band):
            if time.time() > deadline_ts - 300:
                break
            t_g0 = time.time()
            half = (pop_sz - 2) // 2
            eps = rng.standard_normal((half, d_th)).astype(np.float32)
            th_pop = np.zeros((pop_sz, d_th), dtype=np.float32)
            th_pop[0] = mean_th
            th_pop[1] = mean_th
            th_pop[2 : 2 + half] = mean_th[None, :] + eps * sig_th[None, :]
            th_pop[2 + half :] = mean_th[None, :] - eps * sig_th[None, :]

            amp_v = 0.30 + 1.10 / (1.0 + np.exp(-np.clip(th_pop[:, 0], -6.0, 6.0)))
            amp_v[0] = 0.0
            cen_v = np.repeat(arch["c"][None, :], pop_sz, axis=0)
            cen_v[:, axes] = th_pop[:, 1 : 1 + n_ax]
            cen_v[:, 14] = np.minimum(cen_v[:, 14], -0.18)
            cen_v[:, 15] = 0.0
            if arch["kind"] != "quiet_maker":
                cen_v[:, 13] = np.maximum(cen_v[:, 13], 0.15)
            else:
                cen_v[:, 13] = np.maximum(cen_v[:, 13], -0.05)

            q_v = np.zeros((pop_sz, 16), dtype=np.float32)
            q_v[:, axes] = np.clip(np.exp(np.clip(th_pop[:, 1 + n_ax : 1 + 2 * n_ax], -1.4, 2.45)), 0.25, 11.5)
            q_v[:, 14] = np.maximum(q_v[:, 14], 1.85)
            q_v[:, 15] = np.maximum(q_v[:, 15], 8.00)
            if 13 in axes:
                q_v[:, 13] = np.maximum(q_v[:, 13], 1.15)

            # Порядок полинома Баттерворта p_k in [1.0 .. 5.5]:
            p_v = np.clip(1.0 + 4.5 / (1.0 + np.exp(-np.clip(th_pop[:, 1 + 2 * n_ax], -6.0, 6.0))), 1.0, 5.5)

            du_v = np.clip(th_pop[:, 2 + 2 * n_ax :], -18.0, 22.0)
            du_v[:, 59] = np.clip(du_v[:, 59], 17.5, 22.0)  # Строгий 20% потолок Agile Pod
            du_v[:, 25] = np.clip(du_v[:, 25], -6.0, 0.3)   # Без панических Taker-сбросов в резонаторе входа
            if arch["kind"] != "impulse_rider":
                du_v[:, 48] = np.minimum(du_v[:, 48], 5.0)  # Taker-buy разрешён только специализированному импульсному перехватчику!

            valid_nyq, n_ep, n_dy, duty_v = check_nyquist_subspace(
                amp_v, cen_v, q_v, p_v, tr_basis, min_hits=min_hits, min_days=min_days
            )
            valid_nyq[0] = True

            banks_pop = []
            for ci in range(pop_sz):
                bk = clone_bank(cur_bank)
                if valid_nyq[ci] and ci > 0:
                    bk["res_amp"][0, slot_k] = amp_v[ci]
                    bk["res_center"][slot_k] = cen_v[ci]
                    bk["res_q"][slot_k] = q_v[ci]
                    bk["res_du"][slot_k] = du_v[ci]
                    bk["res_p"][0, slot_k] = p_v[ci]
                else:
                    bk["res_amp"][0, slot_k] = 0.0
                banks_pop.append(bk)

            tr_res = pool.eval_pop(banks_pop, train_wins)
            c0 = tr_res[0]
            scores = np.full(pop_sz, -1e6, dtype=np.float32)

            for ci in range(1, pop_sz):
                if not valid_nyq[ci]:
                    continue
                rc = tr_res[ci]
                d_ev = rc["ev_4w_pct"] - c0["ev_4w_pct"]
                d_dec = rc["ev_dec_pct"] - c0["ev_dec_pct"]
                d_raw = rc["ev_raw_pct"] - c0["ev_raw_pct"]
                d_worst = min(d_dec, d_raw)
                d_fills = rc["fills"] - c0["fills"]
                dd_pen = max(0.0, rc["dd_max_pct"] - max(c0["dd_max_pct"] + 0.06, 6.10))
                # Бонус за реальные новые сделки в нуль-пространстве при росте EV в обоих мирах DEC и RAW!
                act_bonus = 0.004 * min(max(0.0, d_fills), 4.0) if (d_ev > 0.003 and d_worst >= -0.004) else 0.0
                sc = d_ev + 0.55 * d_worst + act_bonus - 3.5 * dd_pen
                scores[ci] = sc
                if d_ev > 0.005 and d_dec >= -0.004 and d_raw >= -0.004 and dd_pen <= 0.05:
                    best_cands_tr.append((float(sc), clone_bank(banks_pop[ci]), int(n_ep[ci]), int(n_dy[ci]), float(duty_v[ci])))

            best_cands_tr.sort(key=lambda x: x[0], reverse=True)
            best_cands_tr = best_cands_tr[:4]

            elites = [i for i in np.argsort(-scores)[:mu_el] if scores[i] > -1e5]
            if elites:
                wu = w_rec[: len(elites)]
                wu /= wu.sum()
                el_m = th_pop[elites]
                var_m = (wu[:, None] * ((el_m - mean_th[None, :]) ** 2)).sum(axis=0)
                sig_th = np.clip(0.76 * sig_th + 0.24 * np.sqrt(var_m + 1e-6), 0.04, 1.90)
                mean_th = (wu[:, None] * el_m).sum(axis=0)

            best_i = int(np.argmax(scores)) if np.max(scores) > -1e5 else 0
            bg = tr_res[best_i]
            _log(
                f"  Gen {gen + 1:02d}/{n_gens_band} ({time.time()-t_g0:.1f}s) | nyq={int(valid_nyq[1:].sum()):2d}/31 | "
                f"Train_4W {c0['ev_4w_pct']:+.3f}% -> {bg['ev_4w_pct']:+.3f}% (DEC={bg['ev_dec_pct']:+.3f}%, RAW={bg['ev_raw_pct']:+.3f}%, fills={bg['fills']:.1f})"
            )
            status_dict["last_gen"] = f"{wave_tag} band {b_ord + 1}/{len(target_slots)} gen {gen + 1}/{n_gens_band}"
            status_dict["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            _save_status(status_dict)

        if not best_cands_tr:
            _log(f"  ⚪ Полоса {arch['name']} не улучшила Train — пропуск.")
            continue

        # Дополнительный барьер Train-безопасности на BLK_00_Q (чтобы исключить просадку DEC Q как во вчерашнем L95-C!):
        selected_cand = None
        for cand_tuple in best_cands_tr[:2]:
            _, cand_bk_chk, _, _, _ = cand_tuple
            q0_chk = pool.eval_pop([cur_bank, cand_bk_chk] + [cur_bank] * (pop_sz - 2), q0_win)
            dq0_dec = q0_chk[1]["ev_dec_pct"] - q0_chk[0]["ev_dec_pct"]
            dq0_raw = q0_chk[1]["ev_raw_pct"] - q0_chk[0]["ev_raw_pct"]
            if dq0_dec >= -0.03 and dq0_raw >= -0.03:
                selected_cand = cand_tuple
                break
        if selected_cand is None:
            _log(f"  🛡️ Полоса {arch['name']} задела Train BLK_00_Q — отсеяна до PurgedVal.")
            continue

        # Строго ОДНА проверка на PurgedVal (0% selection bias!):
        top_sc, top_bk, ep_c, dy_c, dt_c = selected_cand
        val_chk = pool.eval_pop([cur_bank, top_bk] + [cur_bank] * (pop_sz - 2), val_wins)
        v0, v1 = val_chk[0], val_chk[1]
        dv_4w = v1["ev_4w_pct"] - v0["ev_4w_pct"]
        dv_dec = v1["ev_dec_pct"] - v0["ev_dec_pct"]
        dv_raw = v1["ev_raw_pct"] - v0["ev_raw_pct"]
        dd_ok = v1["dd_max_pct"] <= max(v0["dd_max_pct"] + 0.12, 5.50)

        _log(
            f"  🔎 PurgedVal {arch['name']} (ep={ep_c}, days={dy_c}, duty={100*dt_c:.2f}%, p={top_bk['res_p'][0, slot_k]:.2f}): "
            f"{v0['ev_4w_pct']:+.3f}% -> {v1['ev_4w_pct']:+.3f}% (Δ4W={dv_4w:+.3f}%, ΔDEC={dv_dec:+.3f}%, ΔRAW={dv_raw:+.3f}%, fills={v0['fills']:.1f}->{v1['fills']:.1f}, DD={v1['dd_max_pct']:.2f}%)"
        )
        if dv_4w > 0.004 and dv_dec >= -0.006 and dv_raw >= -0.006 and dd_ok:
            cur_bank = top_bk
            locked_info.append(
                {
                    "slot": int(slot_k),
                    "name": arch["name"],
                    "amp": round(float(cur_bank["res_amp"][0, slot_k]), 4),
                    "order_p": round(float(cur_bank["res_p"][0, slot_k]), 3),
                    "episodes": ep_c,
                    "days": dy_c,
                    "duty_pct": round(100.0 * dt_c, 2),
                    "delta_val_4w_pct": round(dv_4w, 4),
                    "val_4w_pct": round(v1["ev_4w_pct"], 4),
                    "val_fills": round(v1["fills"], 2),
                }
            )
            _log(f"  ✅ ПРИНЯТА ПОЛОСА slot#{slot_k} ({arch['name']}): PurgedVal_4W = {v1['ev_4w_pct']:+.3f}%/сут!")
        else:
            _log(f"  🛡️ Полоса {arch['name']} не прошла строгий барьер PurgedVal.")

    cur_bank = run_joint_multiband_polish(
        wave_tag=wave_tag,
        start_bank=cur_bank,
        pool=pool,
        train_wins=train_wins,
        val_wins=val_wins,
        n_gens_polish=n_gens_polish,
        seed_rng=seed_rng + 777,
        deadline_ts=deadline_ts,
        status_dict=status_dict,
    )
    end_val = pool.eval_pop([cur_bank] * pop_sz, val_wins)[0]
    return cur_bank, locked_info, end_val


def run_joint_multiband_polish(
    wave_tag: str,
    start_bank: dict[str, np.ndarray],
    pool: DualGpuWorldPool,
    train_wins: list[tuple[str, int, float, float]],
    val_wins: list[tuple[str, int, float, float]],
    n_gens_polish: int,
    seed_rng: int,
    deadline_ts: float,
    status_dict: dict,
) -> dict[str, np.ndarray]:
    active_slots = [s for s in range(32) if start_bank["res_amp"][0, s] > 1e-4]
    if not active_slots or n_gens_polish <= 0 or time.time() > deadline_ts - 240:
        return start_bank

    rng = np.random.default_rng(seed_rng)
    pop_sz = 32
    best_pol_bk = clone_bank(start_bank)
    _log(f"✨ [{wave_tag}] Совместная полировка {len(active_slots)} активных полос Баттерворта ({n_gens_polish} поколений на 2 GPU)...")

    for gp in range(n_gens_polish):
        if time.time() > deadline_ts - 150:
            break
        t0 = time.time()
        half = (pop_sz - 2) // 2
        bks = [clone_bank(best_pol_bk), clone_bank(best_pol_bk)]
        scale_p = 0.11 * (0.89 ** (gp / 5.0))
        for _ in range(half):
            b_plus = clone_bank(best_pol_bk)
            b_minus = clone_bank(best_pol_bk)
            for sl in active_slots:
                q_mask = (best_pol_bk["res_q"][sl] > 1e-4).astype(np.float32)
                q_mask[15] = 0.0  # ось инвентаря остаётся зафиксированной в 0.0!
                dc = rng.standard_normal(16).astype(np.float32) * scale_p * q_mask
                dq = np.exp(rng.standard_normal(16).astype(np.float32) * (0.55 * scale_p) * q_mask)
                ddu = rng.standard_normal(60).astype(np.float32) * (2.8 * scale_p)
                da = float(rng.standard_normal() * (0.45 * scale_p))
                dp = float(rng.standard_normal() * (1.25 * scale_p))

                b_plus["res_amp"][0, sl] = np.clip(best_pol_bk["res_amp"][0, sl] + da, 0.10, 1.45)
                b_minus["res_amp"][0, sl] = np.clip(best_pol_bk["res_amp"][0, sl] - da, 0.10, 1.45)
                b_plus["res_center"][sl] += dc
                b_minus["res_center"][sl] -= dc
                b_plus["res_center"][sl, 14] = min(float(b_plus["res_center"][sl, 14]), -0.18)
                b_minus["res_center"][sl, 14] = min(float(b_minus["res_center"][sl, 14]), -0.18)

                b_plus["res_q"][sl] = np.where(best_pol_bk["res_q"][sl] > 1e-4, np.clip(best_pol_bk["res_q"][sl] * dq, 0.25, 12.0), 0.0)
                b_minus["res_q"][sl] = np.where(best_pol_bk["res_q"][sl] > 1e-4, np.clip(best_pol_bk["res_q"][sl] / dq, 0.25, 12.0), 0.0)
                b_plus["res_q"][sl, 15] = max(8.0, float(best_pol_bk["res_q"][sl, 15]))
                b_minus["res_q"][sl, 15] = max(8.0, float(best_pol_bk["res_q"][sl, 15]))

                b_plus["res_du"][sl] = np.clip(best_pol_bk["res_du"][sl] + ddu, -18.0, 22.0)
                b_minus["res_du"][sl] = np.clip(best_pol_bk["res_du"][sl] - ddu, -18.0, 22.0)
                b_plus["res_du"][sl, 59] = np.clip(b_plus["res_du"][sl, 59], 17.5, 22.0)
                b_minus["res_du"][sl, 59] = np.clip(b_minus["res_du"][sl, 59], 17.5, 22.0)
                b_plus["res_du"][sl, 25] = np.clip(b_plus["res_du"][sl, 25], -6.0, 0.3)
                b_minus["res_du"][sl, 25] = np.clip(b_minus["res_du"][sl, 25], -6.0, 0.3)

                if best_pol_bk["res_p"][0, sl] > 0.05:
                    b_plus["res_p"][0, sl] = np.clip(best_pol_bk["res_p"][0, sl] + dp, 1.0, 5.8)
                    b_minus["res_p"][0, sl] = np.clip(best_pol_bk["res_p"][0, sl] - dp, 1.0, 5.8)
            bks.extend([b_plus, b_minus])

        pr = pool.eval_pop(bks, train_wins)
        p0 = pr[0]
        best_ci = -1
        best_gain = 0.003
        for ci in range(2, len(bks)):
            d_ev = pr[ci]["ev_4w_pct"] - p0["ev_4w_pct"]
            d_w = min(pr[ci]["ev_dec_pct"] - p0["ev_dec_pct"], pr[ci]["ev_raw_pct"] - p0["ev_raw_pct"])
            dd_ok = pr[ci]["dd_max_pct"] <= p0["dd_max_pct"] + 0.05
            if d_ev > best_gain and d_w >= -0.003 and dd_ok:
                best_gain = d_ev
                best_ci = ci

        if best_ci >= 2:
            cand_pol = clone_bank(bks[best_ci])
            vc = pool.eval_pop([best_pol_bk, cand_pol] + [best_pol_bk] * (pop_sz - 2), val_wins)
            dv = vc[1]["ev_4w_pct"] - vc[0]["ev_4w_pct"]
            if dv > 0.0015 and vc[1]["ev_dec_pct"] >= vc[0]["ev_dec_pct"] - 0.005 and vc[1]["ev_raw_pct"] >= vc[0]["ev_raw_pct"] - 0.005 and vc[1]["dd_max_pct"] <= vc[0]["dd_max_pct"] + 0.08:
                best_pol_bk = cand_pol
                _log(f"  ✨ Polish {gp + 1:02d}/{n_gens_polish} ({time.time()-t0:.1f}s): PurgedVal_4W улучшен до {vc[1]['ev_4w_pct']:+.3f}%/сут!")
        status_dict["last_gen"] = f"{wave_tag} polish {gp + 1}/{n_gens_polish}"
        status_dict["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _save_status(status_dict)

    return best_pol_bk


def build_resonant_soup(banks_dict: dict[str, dict[str, np.ndarray]]) -> dict[str, np.ndarray] | None:
    """Объединяет все уникальные активные полосы из лучших волн в единый ортогональный банк Resonant Soup."""
    collected: list[tuple[float, np.ndarray, np.ndarray, np.ndarray, float]] = []
    for _, bk in banks_dict.items():
        for s in range(30):
            amp = float(bk["res_amp"][0, s])
            if amp > 1e-4:
                cen = bk["res_center"][s]
                # Проверяем, не дублирует ли центр уже добавленную полосу:
                is_dup = False
                for _, c_prev, _, _, _ in collected:
                    if float(np.linalg.norm(cen[:15] - c_prev[:15])) < 0.12:
                        is_dup = True
                        break
                if not is_dup:
                    collected.append((amp, cen.copy(), bk["res_q"][s].copy(), bk["res_du"][s].copy(), float(bk["res_p"][0, s])))

    if len(collected) < 2:
        return None

    soup = empty_res_bank()
    scale_w = 1.0 / math.sqrt(float(len(collected))) if len(collected) > 2 else 0.85
    for idx, (amp, cen, qv, duv, pv) in enumerate(collected[:30]):
        soup["res_amp"][0, idx] = float(np.clip(amp * scale_w, 0.15, 1.35))
        soup["res_center"][idx] = cen
        soup["res_q"][idx] = qv
        soup["res_du"][idx] = duv
        soup["res_p"][0, idx] = pv
    return soup


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=4.75, help="Общий бюджет марафона в часах (по умолчанию 4.75ч с запасом на финал)")
    args = ap.parse_args()

    t_start = time.time()
    t_end = t_start + args.hours * 3600.0
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    pol_cpu = MultimodalMoEPolicyOrder3(n_groups=4, n_budgets=6, device=torch.device("cpu"))
    carrier_cpu = pol_cpu.load_initial_champion(CHAMP_V1)
    carrier_raw_ck = torch.load(CHAMP_V1, map_location="cpu", weights_only=False)

    split_info = build_dynamic_regime_split()
    cap_law = split_info["capacity_law"]
    k_max = max(6, int(cap_law["k_max_bands"]))
    min_hits = int(cap_law["min_hits_per_band"])
    min_days = int(cap_law["min_distinct_days_per_band"])

    train_blocks = [b for b in split_info["blocks"] if b["role"] == "train"]
    val_blocks = [b for b in split_info["blocks"] if b["role"] == "val"]
    all_final_blocks = split_info["blocks"] + split_info["blind_blocks"]

    train_wins = [(b["block_id"], int(b["rel_start"]), 0.0, 0.0) for b in train_blocks]
    q0_blocks = [b for b in train_blocks if b["block_id"] == "BLK_00_Q"]
    q0_win = [(q0_blocks[0]["block_id"], int(q0_blocks[0]["rel_start"]), 0.0, 0.0)] if q0_blocks else train_wins[:1]

    # Добавляем сдвинутые каузальные Train-окна редких корзин U и Q для плотного обучения:
    jit_uq = (
        list(split_info["jittered_train_starts_by_regime"].get("U", []))
        + list(split_info["jittered_train_starts_by_regime"].get("Q", []))
    )
    used_s = {int(b["rel_start"]) for b in train_blocks}
    for js in jit_uq:
        if all(abs(int(js) - bs) >= 14400 for bs in used_s):
            train_wins.append((f"JIT_UQ_{js}", int(js), 0.0, 0.0))
            used_s.add(int(js))
            if len(train_wins) >= len(train_blocks) + 2:
                break
    val_wins = [(b["block_id"], int(b["rel_start"]), 0.0, 0.0) for b in val_blocks]

    tr_basis = extract_train_basis_cpu_fast(carrier_cpu, SUBCENT_START, train_blocks)

    status = {
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "target_end_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t_end)),
        "phase": "init",
        "k_max": k_max,
        "train_windows": len(train_wins),
        "val_windows": len(val_wins),
        "waves": {},
    }
    _save_status(status)

    hall_of_fame: dict[str, dict[str, np.ndarray]] = {"H0_Baseline": empty_res_bank()}
    l95c_prev = _load_bank_from_pt(BASE_DIR / "models" / "prl" / "l95c_butterworth_best.pt")
    if l95c_prev is not None:
        hall_of_fame["L95C_Prev_Null8"] = l95c_prev

    pool = DualGpuWorldPool(SUBCENT_START, carrier_cpu)
    try:
        # ------------------------------------------------------------------
        # ВОЛНА 1 (~36% времени): Все 8 полос Баттерворта с True-Wake базисом
        # ------------------------------------------------------------------
        w1_deadline = t_start + 0.37 * (t_end - t_start)
        status["phase"] = "L96_W1_Full8"
        _save_status(status)

        w1_bk, w1_locks, w1_val = run_l96_butterworth_wave(
            wave_tag="L96_W1_Full8",
            start_bank=empty_res_bank(),
            pool=pool,
            tr_basis=tr_basis,
            train_wins=train_wins,
            q0_win=q0_win,
            val_wins=val_wins,
            k_max=min(8, k_max + 2),
            min_hits=min_hits,
            min_days=min_days,
            n_gens_band=22,
            n_gens_polish=25,
            variant=0,
            seed_rng=96101,
            deadline_ts=w1_deadline,
            status_dict=status,
        )
        save_candidate_checkpoint(
            BASE_DIR / "models" / "prl" / "l96_w1_butterworth.pt",
            carrier_raw_ck,
            w1_bk,
            "L96_W1_Full8",
            {"val_4w_pct": w1_val["ev_4w_pct"], "locks": w1_locks},
        )
        hall_of_fame["L96_W1_Full8"] = clone_bank(w1_bk)
        status["waves"]["L96_W1_Full8"] = {"val_4w_pct": round(w1_val["ev_4w_pct"], 4), "locks": w1_locks}
        _save_status(status)

        # ------------------------------------------------------------------
        # ВОЛНА 2 (~36% времени): Продолжение от лучшего банка + ортогональная ветвь Q/U
        # ------------------------------------------------------------------
        w2_deadline = t_start + 0.74 * (t_end - t_start)
        status["phase"] = "L96_W2_OrthoQU"
        _save_status(status)

        # Ветвь 2A: достраивание комплементарных полос поверх L96_W1 (или L95C_Prev_Null8, кто выше на PurgedVal)
        best_seed_bk = clone_bank(w1_bk)
        if l95c_prev is not None:
            v_chk = pool.eval_pop([w1_bk, l95c_prev] + [w1_bk] * 30, val_wins)
            if v_chk[1]["ev_4w_pct"] > v_chk[0]["ev_4w_pct"]:
                best_seed_bk = clone_bank(l95c_prev)

        w2a_deadline = t_start + 0.56 * (t_end - t_start)
        w2a_bk, w2a_locks, w2a_val = run_l96_butterworth_wave(
            wave_tag="L96_W2A_Stack",
            start_bank=best_seed_bk,
            pool=pool,
            tr_basis=tr_basis,
            train_wins=train_wins,
            q0_win=q0_win,
            val_wins=val_wins,
            k_max=min(8, k_max + 2),
            min_hits=min_hits,
            min_days=min_days,
            n_gens_band=18,
            n_gens_polish=20,
            variant=1,
            seed_rng=96202,
            deadline_ts=w2a_deadline,
            status_dict=status,
        )
        hall_of_fame["L96_W2A_Stack"] = clone_bank(w2a_bk)
        status["waves"]["L96_W2A_Stack"] = {"val_4w_pct": round(w2a_val["ev_4w_pct"], 4), "locks": w2a_locks}
        _save_status(status)

        # Ветвь 2B: независимый чистый ортогональный старт для разнообразия мод в Resonant Soup
        w2b_bk, w2b_locks, w2b_val = run_l96_butterworth_wave(
            wave_tag="L96_W2B_Ortho",
            start_bank=empty_res_bank(),
            pool=pool,
            tr_basis=tr_basis,
            train_wins=train_wins,
            q0_win=q0_win,
            val_wins=val_wins,
            k_max=min(8, k_max + 2),
            min_hits=min_hits,
            min_days=min_days,
            n_gens_band=18,
            n_gens_polish=20,
            variant=1,
            seed_rng=96303,
            deadline_ts=w2_deadline,
            status_dict=status,
        )
        save_candidate_checkpoint(
            BASE_DIR / "models" / "prl" / "l96_w2_ortho.pt",
            carrier_raw_ck,
            w2b_bk,
            "L96_W2B_Ortho",
            {"val_4w_pct": w2b_val["ev_4w_pct"], "locks": w2b_locks},
        )
        hall_of_fame["L96_W2B_Ortho"] = clone_bank(w2b_bk)
        status["waves"]["L96_W2B_Ortho"] = {"val_4w_pct": round(w2b_val["ev_4w_pct"], 4), "locks": w2b_locks}
        _save_status(status)

        # ------------------------------------------------------------------
        # ВОЛНА 3 (~16% времени): Resonant Parameter Soup + Глубокая совместная полировка
        # ------------------------------------------------------------------
        w3_deadline = t_start + 0.90 * (t_end - t_start)
        status["phase"] = "L96_W3_SoupPolish"
        _save_status(status)

        soup_sources = {k: v for k, v in hall_of_fame.items() if k != "H0_Baseline"}
        soup_raw = build_resonant_soup(soup_sources)
        if soup_raw is not None:
            soup_pol = run_joint_multiband_polish(
                wave_tag="L96_W3_ResonantSoup",
                start_bank=soup_raw,
                pool=pool,
                train_wins=train_wins,
                val_wins=val_wins,
                n_gens_polish=45,
                seed_rng=96404,
                deadline_ts=w3_deadline,
                status_dict=status,
            )
            soup_val = pool.eval_pop([soup_pol] * 32, val_wins)[0]
            save_candidate_checkpoint(
                BASE_DIR / "models" / "prl" / "l96_w3_soup.pt",
                carrier_raw_ck,
                soup_pol,
                "L96_ResonantSoup",
                {"val_4w_pct": soup_val["ev_4w_pct"]},
            )
            hall_of_fame["L96_ResonantSoup"] = clone_bank(soup_pol)
            status["waves"]["L96_ResonantSoup"] = {"val_4w_pct": round(soup_val["ev_4w_pct"], 4)}
            _save_status(status)
        else:
            # Если активна одна элитная ветвь — проводим её глубокую 45-шаговую полировку:
            best_k = max(
                (k for k in hall_of_fame if k != "H0_Baseline"),
                key=lambda kk: pool.eval_pop([hall_of_fame[kk]] * 32, val_wins)[0]["ev_4w_pct"],
                default="H0_Baseline",
            )
            if best_k != "H0_Baseline":
                deep_pol = run_joint_multiband_polish(
                    wave_tag="L96_W3_DeepPolish",
                    start_bank=hall_of_fame[best_k],
                    pool=pool,
                    train_wins=train_wins,
                    val_wins=val_wins,
                    n_gens_polish=45,
                    seed_rng=96404,
                    deadline_ts=w3_deadline,
                    status_dict=status,
                )
                dp_val = pool.eval_pop([deep_pol] * 32, val_wins)[0]
                save_candidate_checkpoint(
                    BASE_DIR / "models" / "prl" / "l96_w3_deep_polish.pt",
                    carrier_raw_ck,
                    deep_pol,
                    "L96_DeepPolish",
                    {"val_4w_pct": dp_val["ev_4w_pct"]},
                )
                hall_of_fame["L96_DeepPolish"] = clone_bank(deep_pol)
                status["waves"]["L96_DeepPolish"] = {"val_4w_pct": round(dp_val["ev_4w_pct"], 4)}
                _save_status(status)

        # ------------------------------------------------------------------
        # ФИНАЛЬНЫЙ 13-БЛОЧНЫЙ ЭКЗАМЕН (C / D / U / Q + 2 × BLIND OOS) В DEC И RAW
        # ------------------------------------------------------------------
        _log("=" * 96)
        _log("🏁 ФИНАЛЬНЫЙ 13-БЛОЧНЫЙ ЭКЗАМЕН L96 НА ОБОИХ МИРАХ DEC (GPU 0) || RAW (GPU 1)")
        status["phase"] = "final_exam"
        _save_status(status)

        exam_results = {}
        for cand_name, cand_bk in hall_of_fame.items():
            _log(f"📊 Поблочный экзамен [{cand_name}] на {len(all_final_blocks)} суточных окнах...")
            exam_results[cand_name] = run_full_block_exam(cand_bk, pool, all_final_blocks)
    finally:
        pool.close()

    base_ex = exam_results["H0_Baseline"]
    winner_name = "H0_Baseline"
    winner_score = -1e9
    dominance_table = {}

    for cand_name, ex in exam_results.items():
        if cand_name == "H0_Baseline":
            continue
        p_dec, g_dec = evaluate_per_regime_dominance(
            ex["DEC"]["regime_means_pct"],
            base_ex["DEC"]["regime_means_pct"],
            ex["DEC"]["max_dd_pct"],
            base_ex["DEC"]["max_dd_pct"],
            ex["DEC"]["regime_means_pct"]["BLIND"],
            base_ex["DEC"]["regime_means_pct"]["BLIND"],
        )
        p_raw, g_raw = evaluate_per_regime_dominance(
            ex["RAW"]["regime_means_pct"],
            base_ex["RAW"]["regime_means_pct"],
            ex["RAW"]["max_dd_pct"],
            base_ex["RAW"]["max_dd_pct"],
            ex["RAW"]["regime_means_pct"]["BLIND"],
            base_ex["RAW"]["regime_means_pct"]["BLIND"],
        )
        both_ok = bool(p_dec and p_raw)
        gain_4w = (
            0.5 * (ex["DEC"]["mean_pre_blind_ev_d"] - base_ex["DEC"]["mean_pre_blind_ev_d"])
            + 0.5 * (ex["RAW"]["mean_pre_blind_ev_d"] - base_ex["RAW"]["mean_pre_blind_ev_d"])
            + 0.5 * (g_dec["delta_blind_pct"] + g_raw["delta_blind_pct"])
        )
        dominance_table[cand_name] = {
            "both_passed": both_ok,
            "DEC": g_dec,
            "RAW": g_raw,
            "composite_gain_pct": round(gain_4w, 4),
        }
        _log(f"🔎 [{cand_name}] Gate={both_ok} | gain={gain_4w:+.4f}%/d | DEC={g_dec} | RAW={g_raw}")
        if both_ok and gain_4w > winner_score:
            winner_score = gain_4w
            winner_name = cand_name

    py = str(BASE_DIR / ".venv" / "bin" / "python")
    parity_ok = False
    promoted = False
    if winner_name != "H0_Baseline":
        win_path = BASE_DIR / "models" / "prl" / "l96_butterworth_champion.pt"
        save_candidate_checkpoint(win_path, carrier_raw_ck, hall_of_fame[winner_name], winner_name, dominance_table[winner_name])
        rc_par = subprocess.run([py, "_tools/test_order3_sim_live_parity.py", str(win_path)], cwd=str(BASE_DIR), check=False).returncode
        parity_ok = rc_par == 0
        if parity_ok:
            bak_p = BASE_DIR / "models" / "prl" / "release_champion_v1_pre_l96_bak.pt"
            if not bak_p.exists():
                shutil.copy2(CHAMP_V1, bak_p)
            shutil.copy2(win_path, CHAMP_V1)
            promoted = True
            _log(f"🏆 ПОБЕДИТЕЛЬ L96 [{winner_name}] ПРОШЁЛ ВСЕ ВОРОТА DEC+RAW+BLIND И ПАРИТЕТ 0.00e+00 -> ОБНОВЛЁН release_champion_v1.pt!")
        else:
            _log(f"⚠️ Сбой теста паритета у {winner_name} — release_champion_v1.pt НЕ изменён.")
    else:
        _log("🛡️ Ни один кандидат не превзошёл строгий порог Per-Regime Dominance одновременно в DEC и RAW — release_champion_v1.pt сохранён.")

    final_rep = {
        "total_elapsed_hours": round((time.time() - t_start) / 3600.0, 2),
        "winner": winner_name,
        "parity_verified": parity_ok,
        "promoted_to_live_champion": promoted,
        "waves": status["waves"],
        "dominance_table": dominance_table,
        "exam_results": exam_results,
    }
    FINAL_REPORT_PATH.write_text(json.dumps(final_rep, indent=2, ensure_ascii=False), encoding="utf-8")
    status["phase"] = "completed"
    status["winner"] = winner_name
    status["promoted"] = promoted
    _save_status(status)
    _log(f"🎉 5-ЧАСОВОЙ МАРАФОН L96 УСПЕШНО ЗАВЕРШЁН! Отчёт: {FINAL_REPORT_PATH}")


if __name__ == "__main__":
    main()
