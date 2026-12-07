#!/usr/bin/env python3
"""
_tools/build_l98_stationary_funnel.py
================================================================================
Урок 98 — Этап 1 (L98-Data): Строго Стационарная 6-Биржевая Воронка Данных
(Order-1 [425 инвариантных фич, 0 сырых цен!] -> Wave [6D] -> Order-2 [94D с Gate/Ourbit/L500]
-> Профильная Матрица Вторичных Выходов для Капсул M2..M6).

Аппаратная дисциплина:
  • СТРОГО 2-я видеокарта (GPU 1, CUDA_VISIBLE_DEVICES=1), GPU 0 = 0%.
  • Строгое правило Write-Once 24h (3 зоны: Train / Purge+InnerStop / Blind 24h OOS).
  • Честный OOS-аудит качества (Spearman/Pearson IC и ROC-AUC) нового стационарного
    реестра L98 против старого реестра L94 (где были сырые цены BO_bid_32_price и 66D O2)
    на всём субцентовом участке [SUBCENT_START .. N]!
================================================================================
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ["CUPY_CACHE_DIR"] = "/tmp/crypto_bot_jit/.cupy_l98"

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import xgboost as xgb
from sklearn.metrics import roc_auc_score

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(BASE_DIR / "_tools") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "_tools"))

from _tools.build_l94_write_once_ledger import (
    CLASS_VALS,
    EPOCH_STEP,
    INNER_STOP_LEN,
    KEEP_RECENT_WINS,
    O1_HORIZONS,
    O1_LEDGER_START,
    O2_ALL_NAMES,
    O2_LEDGER_START,
    SUBCENT_START,
    TRAIN_LOOKBACK,
    _prune_old_windows,
    _read_parquet_window,
    _train_o1_booster,
    _train_o2_booster,
    _train_wave_booster,
    build_24h_epochs,
)
from data_labeler import compute_single_horizon_labels
from train_order1_wave_wf import WAVE_MODEL_NAMES, precompute_wave_targets
from walkforward_order2_trainer import build_66d_features, compute_numba_targets
from walkforward_trainer import K_STAR

PARQUET_PATH = BASE_DIR / "data" / "features" / "prl_1s_features.parquet"
STAT_FEATS_PATH = BASE_DIR / "data" / "features" / "selected_features_stationary_v2.json"
CACHE_OLD = BASE_DIR / "data" / "cache"
CACHE_L98 = BASE_DIR / "data" / "cache_l98"
LOG_DIR = BASE_DIR / "logs" / "l98_funnel"

O1_L98_DIR = BASE_DIR / "models" / "prl" / "l98_o1_wf"
OW_L98_DIR = BASE_DIR / "models" / "prl" / "l98_wave_wf"
O2_L98_DIR = BASE_DIR / "models" / "prl" / "l98_o2_wf"

O2_EXTRA_10_COLS = [
    "leadlag_gate_minus_st_5s_ticks",
    "leadlag_gate_minus_st_20s_ticks",
    "leadlag_gate_minus_st_60s_ticks",
    "GATE_cvd_norm_20s",
    "GATE_ofi_norm_20s",
    "leadlag_our_minus_st_20s_ticks",
    "OUR_cvd_norm_20s",
    "ST_imbalance_top10",
    "ST_liquidity_density_decay",
    "macro_btc_ret_60s_bps",
]


def _log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def _safe_auc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    yb = (y_true[m] > 0.5).astype(np.int32)
    if len(yb) < 100 or yb.sum() < 10 or yb.sum() > len(yb) - 10:
        return 0.5
    return float(roc_auc_score(yb, y_pred[m]))


def _safe_ic(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    if m.sum() < 100:
        return 0.0
    a, b = y_true[m].astype(np.float64), y_pred[m].astype(np.float64)
    sa, sb = a.std(), b.std()
    if sa < 1e-9 or sb < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def build_94d_o2_features(
    lob_raw: dict,
    alpha56: dict,
    probs_84d: np.ndarray,
    ez_12h: np.ndarray,
    wave_6d: np.ndarray,
    extra_10d: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    """
    Строит строго каузальный 94D вход для расширенного Order-2 (100% воспроизводимый за <1 мс в order3_live_bridge.py):
      - [0..65]  : классические 66D (18D ST/BO LOB + 48D короткие горизонты O1 1s..160s);
      - [66..77] : 12D старшие горизонты O1 (320s, 600s, 900s, 1800s) -> [ez_h, p_dn_tail(p0+p1), p_up_tail(p5+p6)];
      - [78..83] : 6D запечатанные OOS прогнозы Order-1 Wave (wave_ret_300..3600s, launch_30m, top_15m);
      - [84..93] : 10D стационарные кросс-биржевые лид-лаги Gate.io / Ourbit, макро BTC и наклон глубины ST.
    """
    x66, names_66 = build_66d_features(lob_raw, alpha56)
    n = len(x66)
    ext_12 = np.zeros((n, 12), dtype=np.float32)
    ext_names = []
    ext_hs = [320, 600, 900, 1800]
    for k, h_s in enumerate(ext_hs):
        hi = 8 + k
        p7 = probs_84d[:, hi * 7 : (hi + 1) * 7].astype(np.float32)
        ext_12[:, k * 3 + 0] = ez_12h[:, hi]
        ext_12[:, k * 3 + 1] = p7[:, 0] + p7[:, 1]  # Левый хвост обвала <= -2 sigma
        ext_12[:, k * 3 + 2] = p7[:, 5] + p7[:, 6]  # Правый хвост пробоя >= +2 sigma
        ext_names.extend([f"o1_ez_{h_s}s", f"o1_pdn_{h_s}s", f"o1_pup_{h_s}s"])

    wave_names = [f"ow_{nm}" for nm in WAVE_MODEL_NAMES]
    x94 = np.hstack([x66, ext_12, wave_6d.astype(np.float32), extra_10d.astype(np.float32)])
    return x94, names_66 + ext_names + wave_names + list(O2_EXTRA_10_COLS)


def main() -> None:
    t0_all = time.time()
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    _log(f"🛡️ Этап 1 L98 стартовал строго на GPU 1: {torch.cuda.get_device_name(0)}")

    CACHE_L98.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    O1_L98_DIR.mkdir(parents=True, exist_ok=True)
    OW_L98_DIR.mkdir(parents=True, exist_ok=True)
    O2_L98_DIR.mkdir(parents=True, exist_ok=True)

    pf = pq.ParquetFile(str(PARQUET_PATH))
    total_rows = pf.metadata.num_rows
    stat_cols = json.loads(STAT_FEATS_PATH.read_text())["feature_order"]
    _log(f"📋 Загружен строго стационарный 6-биржевой список признаков: {len(stat_cols)} колонок (rows={total_rows:,}, 0 сырых цен!).")

    lbl_cols = [
        "ST_mid_price", "ST_spread", "ST_bid_1_price", "ST_ask_1_price",
        "ST_bid_1_qty", "ST_ask_1_qty", "ST_bid_2_qty", "ST_ask_2_qty",
        "ST_bids_vol_top5", "ST_asks_vol_top5", "ST_trade_vol",
        "ST_sec_since_tick", "BO_sec_since_tick", "arb_spread_zscore_20s",
    ]
    rg_meta = [pf.metadata.row_group(i) for i in range(pf.metadata.num_row_groups)]
    rg_offsets = [0]
    for m in rg_meta[:-1]:
        rg_offsets.append(rg_offsets[-1] + m.num_rows)

    lob_raw = np.load(CACHE_OLD / "rl_guard_lob_cache_600h_raw_with_self.npz", mmap_mode="r")
    b1_all = np.asarray(lob_raw["bid_p"][:, 0], dtype=np.float32)
    a1_all = np.asarray(lob_raw["ask_p"][:, 0], dtype=np.float32)

    # ==========================================================================
    # ШАГ 1: 24h WRITE-ONCE РЕЕСТР СТАЦИОНАРНОГО ORDER-1 (12H) + WAVE (6D)
    # ==========================================================================
    o1_84_l98_p = CACHE_L98 / "order1_alpha_matrix_84d.npz"
    ow_6_l98_p = CACHE_L98 / "order1_wave_matrix_6d.npz"
    gain_audit_gate = {}
    if o1_84_l98_p.exists() and ow_6_l98_p.exists() and len(np.load(o1_84_l98_p, mmap_mode="r")["expected_z_12h"]) == total_rows:
        _log("⚡ Шаг 1 уже сохранён на диске в data/cache_l98/ — мгновенная загрузка без пересчёта!")
        z84 = np.load(o1_84_l98_p)
        probs_84d = z84["probs_84d"]
        ez_12h = z84["expected_z_12h"]
        conf_12h = z84["confidence_12h"]
        bias_12h = z84["bias_12h"]
        wave_6d = np.load(ow_6_l98_p)["wave_matrix_6d"]
        epochs_o1 = build_24h_epochs(O1_LEDGER_START, total_rows)
        live_win_id = 100 + len(epochs_o1)
        alpha56_dict = {
            "probs_56d": probs_84d[:, :56],
            "expected_z_8h": ez_12h[:, :8],
            "confidence_8h": conf_12h[:, :8],
            "bias_8h": bias_12h[:, :8],
        }
    else:
        _log("=" * 88)
        _log("🔷 ШАГ 1/3: ОБУЧЕНИЕ СТАЦИОНАРНОГО 6-БИРЖЕВОГО ORDER-1 (12H) + WAVE (6D) НА GPU 1")
        _log("=" * 88)

        probs_84d = np.zeros((total_rows, 84), dtype=np.float16)
        probs_84d[:, 3::7] = 1.0
        ez_12h = np.zeros((total_rows, 12), dtype=np.float32)
        conf_12h = np.zeros((total_rows, 12), dtype=np.float32)
        bias_12h = np.zeros((total_rows, 12), dtype=np.float32)
        wave_6d = np.zeros((total_rows, 6), dtype=np.float32)

        epochs_o1 = build_24h_epochs(O1_LEDGER_START, total_rows)
        sealed_o1 = 0
        if o1_84_l98_p.exists() and ow_6_l98_p.exists():
            z84_prev = np.load(o1_84_l98_p)
            ow_prev = np.load(ow_6_l98_p)["wave_matrix_6d"]
            prev_n = int(len(z84_prev["expected_z_12h"]))
            prev_eps = build_24h_epochs(O1_LEDGER_START, prev_n)
            full_prev = [ep[2] for ep in prev_eps if (ep[2] - ep[1]) == EPOCH_STEP and ep[2] <= prev_n]
            sealed_o1 = int(max(full_prev)) if full_prev else 0
            if sealed_o1 > 0:
                probs_84d[:sealed_o1] = z84_prev["probs_84d"][:sealed_o1]
                ez_12h[:sealed_o1] = z84_prev["expected_z_12h"][:sealed_o1]
                conf_12h[:sealed_o1] = z84_prev["confidence_12h"][:sealed_o1]
                bias_12h[:sealed_o1] = z84_prev["bias_12h"][:sealed_o1]
                wave_6d[:sealed_o1] = ow_prev[:sealed_o1]
                _log(f"⚡ [Write-Once L98 O1+Wave] Скопировано {sealed_o1:,} запечатанных строк (без пересчёта истории)!")
            del z84_prev, ow_prev

        live_win_id = 100 + len(epochs_o1)
        keep_win_ids = {ep[0] + 100 for ep in epochs_o1[-KEEP_RECENT_WINS:]} | {live_win_id}

        for ep_id, s_idx, e_idx in epochs_o1:
            if e_idx <= sealed_o1:
                continue
            t_ep = time.time()
            win_num = 100 + ep_id
            purge_h = 3660
            es_end = s_idx - purge_h
            es_start = es_end - INNER_STOP_LEN
            tr_end = es_start - purge_h
            tr_start = max(172800, tr_end - TRAIN_LOOKBACK)

            X_hist, df_lbl_hist = _read_parquet_window(pf, rg_offsets, rg_meta, stat_cols, lbl_cols, tr_start, es_end)
            gap_h = ((df_lbl_hist["ST_sec_since_tick"] > 60) | (df_lbl_hist["BO_sec_since_tick"] > 60)).to_numpy()
            tr_sel = np.arange(0, tr_end - tr_start, 2, dtype=np.int64)
            tr_sel = tr_sel[~gap_h[tr_sel]]
            es_sel = np.arange(es_start - tr_start, len(X_hist), 2, dtype=np.int64)
            es_sel = es_sel[~gap_h[es_sel]]

            X_tr, X_es = X_hist[tr_sel], X_hist[es_sel]
            X_oos, _ = _read_parquet_window(pf, rg_offsets, rg_meta, stat_cols, [], s_idx, e_idx)
            d_oos = xgb.DMatrix(X_oos)

            save_this = win_num in keep_win_ids
            w1_d = O1_L98_DIR / f"win_{win_num:03d}"
            ww_d = OW_L98_DIR / f"win_{win_num:03d}"
            if save_this:
                w1_d.mkdir(parents=True, exist_ok=True)
                ww_d.mkdir(parents=True, exist_ok=True)

            tick_ep = 0.0001 if tr_end >= SUBCENT_START else 0.01
            for h_i, H in enumerate(O1_HORIZONS):
                lbl_all = compute_single_horizon_labels(df_lbl_hist, "prl", H, K_STAR[H], min_vol=0, tick_size=tick_ep, venue="ST")
                y_cls = (np.asarray(lbl_all["class_7"]) + 3).clip(0, 6).astype(np.int64)
                bst = _train_o1_booster(X_tr, y_cls[tr_sel], X_es, y_cls[es_sel], H)
                if save_this:
                    bst.save_model(str(w1_d / f"xgb_h{H}s.ubj"))
                p7 = bst.predict(d_oos).astype(np.float32)
                probs_84d[s_idx:e_idx, h_i * 7 : (h_i + 1) * 7] = p7.astype(np.float16)
                ez_12h[s_idx:e_idx, h_i] = p7 @ CLASS_VALS
                conf_12h[s_idx:e_idx, h_i] = 1.0 - p7[:, 3]
                bias_12h[s_idx:e_idx, h_i] = (p7[:, 4] + p7[:, 5] + p7[:, 6]) - (p7[:, 0] + p7[:, 1] + p7[:, 2])
                del bst, p7

            w_targs = precompute_wave_targets(b1_all[:s_idx], a1_all[:s_idx], tr_start, es_end)
            for m_i, m_nm in enumerate(WAVE_MODEL_NAMES):
                bst_w = _train_wave_booster(X_tr, w_targs[m_nm][tr_sel], X_es, w_targs[m_nm][es_sel], m_nm)
                if save_this:
                    bst_w.save_model(str(ww_d / f"{m_nm}.ubj"))
                wave_6d[s_idx:e_idx, m_i] = bst_w.predict(d_oos).astype(np.float32)
                del bst_w

            if save_this:
                meta_j = {"completed": True, "oos_range": [s_idx, e_idx], "feature_file": "selected_features_stationary_v2.json", "n_features": len(stat_cols)}
                (w1_d / f"meta_win_{win_num:03d}.json").write_text(json.dumps(meta_j, indent=2))
                (ww_d / "metrics.json").write_text(json.dumps(meta_j, indent=2))

            del X_hist, df_lbl_hist, X_tr, X_es, X_oos, d_oos, w_targs
            gc.collect()
            _log(f"  ✅ [L98 O1+Wave Ep {ep_id:02d}/{len(epochs_o1)-1}] [{s_idx:,}..{e_idx:,}] за {time.time()-t_ep:.1f}с")

        # Боевое live-окно O1+Wave:
        t_lv = time.time()
        lv_es_end = total_rows - 3660
        lv_es_start = lv_es_end - INNER_STOP_LEN
        lv_tr_end = lv_es_start - 3660
        lv_tr_start = max(SUBCENT_START, lv_tr_end - TRAIN_LOOKBACK)
        X_hl, df_hl = _read_parquet_window(pf, rg_offsets, rg_meta, stat_cols, lbl_cols, lv_tr_start, lv_es_end)
        gap_l = ((df_hl["ST_sec_since_tick"] > 60) | (df_hl["BO_sec_since_tick"] > 60)).to_numpy()
        tr_l = np.arange(0, lv_tr_end - lv_tr_start, 2, dtype=np.int64); tr_l = tr_l[~gap_l[tr_l]]
        es_l = np.arange(lv_es_start - lv_tr_start, len(X_hl), 2, dtype=np.int64); es_l = es_l[~gap_l[es_l]]
        w1_lv = O1_L98_DIR / f"win_{live_win_id:03d}"; w1_lv.mkdir(parents=True, exist_ok=True)
        ww_lv = OW_L98_DIR / f"win_{live_win_id:03d}"; ww_lv.mkdir(parents=True, exist_ok=True)
        for H in O1_HORIZONS:
            lbl_l = compute_single_horizon_labels(df_hl, "prl", H, K_STAR[H], min_vol=0, tick_size=0.0001, venue="ST")
            yc_l = (np.asarray(lbl_l["class_7"]) + 3).clip(0, 6).astype(np.int64)
            bst_l = _train_o1_booster(X_hl[tr_l], yc_l[tr_l], X_hl[es_l], yc_l[es_l], H)
            bst_l.save_model(str(w1_lv / f"xgb_h{H}s.ubj"))
            if H in (20, 320):
                sc = bst_l.get_score(importance_type="gain")
                tot_g = sum(sc.values()) + 1e-9
                gain_audit_gate[f"xgb_h{H}s"] = {
                    p: round(100.0 * sum(v for k, v in sc.items() if stat_cols[int(k[1:])].startswith(p)) / tot_g, 1)
                    for p in ("ST_", "GATE_", "OUR_", "BO_", "leadlag_", "macro_", "onchain_")
                }
            del bst_l
        wt_l = precompute_wave_targets(b1_all, a1_all, lv_tr_start, lv_es_end)
        for m_nm in WAVE_MODEL_NAMES:
            bst_wl = _train_wave_booster(X_hl[tr_l], wt_l[m_nm][tr_l], X_hl[es_l], wt_l[m_nm][es_l], m_nm)
            bst_wl.save_model(str(ww_lv / f"{m_nm}.ubj"))
            if m_nm == "wave_launch_30m":
                sc = bst_wl.get_score(importance_type="gain")
                tot_g = sum(sc.values()) + 1e-9
                gain_audit_gate[m_nm] = {
                    p: round(100.0 * sum(v for k, v in sc.items() if stat_cols[int(k[1:])].startswith(p)) / tot_g, 1)
                    for p in ("ST_", "GATE_", "OUR_", "BO_", "leadlag_", "macro_", "onchain_")
                }
            del bst_wl
        meta_lv = {"completed": True, "live_head_rows": total_rows, "feature_file": "selected_features_stationary_v2.json", "n_features": len(stat_cols)}
        (w1_lv / f"meta_win_{live_win_id:03d}.json").write_text(json.dumps(meta_lv, indent=2))
        (ww_lv / "metrics.json").write_text(json.dumps(meta_lv, indent=2))
        del X_hl, df_hl, wt_l
        gc.collect()
        _prune_old_windows(O1_L98_DIR, keep_win_ids)
        _prune_old_windows(OW_L98_DIR, keep_win_ids)
        _log(f"  🟢 Боевое стационарное окно win_{live_win_id:03d} готово за {time.time()-t_lv:.1f}с! Gain share: {gain_audit_gate}")

        alpha56_dict = {
            "probs_56d": probs_84d[:, :56],
            "expected_z_8h": ez_12h[:, :8],
            "confidence_8h": conf_12h[:, :8],
            "bias_8h": bias_12h[:, :8],
        }
        np.savez(CACHE_L98 / "order1_alpha_matrix_56d.npz", **alpha56_dict)
        np.savez(CACHE_L98 / "order1_alpha_matrix_84d.npz", probs_84d=probs_84d, expected_z_12h=ez_12h, confidence_12h=conf_12h, bias_12h=bias_12h)
        np.savez(CACHE_L98 / "order1_wave_matrix_6d.npz", wave_matrix_6d=wave_6d, model_names=np.array(WAVE_MODEL_NAMES))

    # ==========================================================================
    # ШАГ 2: РАСШИРЕННЫЙ МУЛЬТИБИРЖЕВОЙ ORDER-2 (94D -> 16 ТАРГЕТОВ)
    # ==========================================================================
    _log("=" * 88)
    _log("🔶 ШАГ 2/3: ОБУЧЕНИЕ РАСШИРЕННОГО ORDER-2 (94D С GATE/OURBIT/WAVE/TAIL-O1) НА GPU 1")
    _log("=" * 88)

    tbl_ext10 = pq.read_table(PARQUET_PATH, columns=O2_EXTRA_10_COLS)
    extra_10d = np.column_stack(
        [np.nan_to_num(tbl_ext10[c].to_numpy(zero_copy_only=False).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0) for c in O2_EXTRA_10_COLS]
    )
    del tbl_ext10

    X_94, feat_names_94 = build_94d_o2_features(lob_raw, alpha56_dict, probs_84d, ez_12h, wave_6d, extra_10d)
    oos_16d = np.zeros((total_rows, len(O2_ALL_NAMES)), dtype=np.float32)
    o2_16_l98_p = CACHE_L98 / "order2_risk_matrix_16d.npz"
    sealed_o2 = 0
    if o2_16_l98_p.exists():
        o2_prev = np.load(o2_16_l98_p)["risk_matrix_16d"]
        prev_n2 = int(len(o2_prev))
        prev_eps2 = build_24h_epochs(O2_LEDGER_START, prev_n2)
        full_prev2 = [ep[2] for ep in prev_eps2 if (ep[2] - ep[1]) == EPOCH_STEP and ep[2] <= prev_n2]
        sealed_o2 = int(max(full_prev2)) if full_prev2 else 0
        if sealed_o2 > 0:
            oos_16d[:sealed_o2] = o2_prev[:sealed_o2]
            _log(f"⚡ [Write-Once L98 O2-94D] Скопировано {sealed_o2:,} запечатанных строк (без пересчёта истории)!")
        del o2_prev

    bp1 = lob_raw["bid_p"][:, 0].astype(np.float32)
    ap1 = lob_raw["ask_p"][:, 0].astype(np.float32)
    bq1 = lob_raw["bid_q"][:, 0].astype(np.float32)
    aq1 = lob_raw["ask_q"][:, 0].astype(np.float32)
    bv = np.nan_to_num(lob_raw["buy_vol"].astype(np.float32), nan=0.0)
    sv = np.nan_to_num(lob_raw["sell_vol"].astype(np.float32), nan=0.0)
    mid = 0.5 * (bp1 + ap1)
    t_arrays = compute_numba_targets(bp1, ap1, bq1, aq1, sv, bv, mid * 0.0015, mid * 0.0030, mid * 0.0075, total_rows)
    t_dict = {nm: t_arrays[i] for i, nm in enumerate(O2_ALL_NAMES)}

    epochs_o2 = build_24h_epochs(O2_LEDGER_START, total_rows)
    keep_o2_ids = {102 + ep[0] for ep in epochs_o2[-KEEP_RECENT_WINS:]} | {live_win_id}

    for ep_id, s_idx, e_idx in epochs_o2:
        if e_idx <= sealed_o2:
            continue
        t_ep = time.time()
        win_num = 102 + ep_id
        purge_o2 = 960
        es_end = s_idx - purge_o2
        es_start = es_end - INNER_STOP_LEN
        tr_end = es_start - purge_o2
        tr_start = max(O1_LEDGER_START, tr_end - TRAIN_LOOKBACK)

        tr_idx = np.arange(tr_start, tr_end, 2, dtype=np.int64)
        es_idx = np.arange(es_start, es_end, 2, dtype=np.int64)
        X_tr, X_es = X_94[tr_idx], X_94[es_idx]
        d_oos = xgb.DMatrix(X_94[s_idx:e_idx], feature_names=feat_names_94)

        save_this = win_num in keep_o2_ids
        w2_d = O2_L98_DIR / f"win_{win_num:03d}"
        if save_this:
            w2_d.mkdir(parents=True, exist_ok=True)

        for c_i, nm in enumerate(O2_ALL_NAMES):
            bst2 = _train_o2_booster(X_tr, t_dict[nm][tr_idx], X_es, t_dict[nm][es_idx], nm, feat_names_94)
            if save_this:
                bst2.save_model(str(w2_d / f"{nm}.ubj"))
            oos_16d[s_idx:e_idx, c_i] = bst2.predict(d_oos).astype(np.float32)
            del bst2

        if save_this:
            (w2_d / f"meta_order2_win_{win_num:03d}.json").write_text(
                json.dumps({"completed": True, "oos_range": [s_idx, e_idx], "n_features": 94, "extra_cols": O2_EXTRA_10_COLS}, indent=2)
            )
        del X_tr, X_es, d_oos
        gc.collect()
        _log(f"  ✅ [L98 Order-2 94D Ep {ep_id:02d}/{len(epochs_o2)-1}] [{s_idx:,}..{e_idx:,}] за {time.time()-t_ep:.1f}с")

    # Боевое live-окно Order-2 94D:
    lv_es_e = total_rows - 960
    lv_es_s = lv_es_e - INNER_STOP_LEN
    lv_tr_e = lv_es_s - 960
    lv_tr_s = max(SUBCENT_START, lv_tr_e - TRAIN_LOOKBACK)
    tr_l2 = np.arange(lv_tr_s, lv_tr_e, 2, dtype=np.int64)
    es_l2 = np.arange(lv_es_s, lv_es_e, 2, dtype=np.int64)
    w2_lv = O2_L98_DIR / f"win_{live_win_id:03d}"; w2_lv.mkdir(parents=True, exist_ok=True)
    for nm in O2_ALL_NAMES:
        bst2_l = _train_o2_booster(X_94[tr_l2], t_dict[nm][tr_l2], X_94[es_l2], t_dict[nm][es_l2], nm, feat_names_94)
        bst2_l.save_model(str(w2_lv / f"{nm}.ubj"))
        del bst2_l
    (w2_lv / f"meta_order2_win_{live_win_id:03d}.json").write_text(json.dumps({"completed": True, "live_head_rows": total_rows, "n_features": 94}, indent=2))
    _prune_old_windows(O2_L98_DIR, keep_o2_ids)

    np.savez(CACHE_L98 / "order2_risk_matrix_11d.npz", risk_matrix_11d=oos_16d[:, :11], target_names=np.array(O2_ALL_NAMES[:11]), total_rows=total_rows)
    np.savez(CACHE_L98 / "order2_risk_matrix_16d.npz", risk_matrix_16d=oos_16d, target_names=np.array(O2_ALL_NAMES), total_rows=total_rows)

    # ==========================================================================
    # ШАГ 3: ЧЕСТНОЕ OOS-СРАВНЕНИЕ (L94 OLD vs L98 STATIONARY) + СБОРКА ВТОРИЧНОЙ МАТРИЦЫ 32D
    # ==========================================================================
    _log("=" * 88)
    _log("📊 ШАГ 3/3: СТРОГИЙ ВНЕВЫБОРОЧНЫЙ АУДИТ КАЧЕСТВА L94 (956f/66D) vs L98 (425f stat/94D)")
    _log("=" * 88)

    old_o1 = np.load(CACHE_OLD / "order1_alpha_matrix_84d.npz", mmap_mode="r")["expected_z_12h"]
    old_ow = np.load(CACHE_OLD / "order1_wave_matrix_6d.npz", mmap_mode="r")["wave_matrix_6d"]
    old_o2 = np.load(CACHE_OLD / "order2_risk_matrix_16d.npz", mmap_mode="r")["risk_matrix_16d"]

    eval_s = max(O2_LEDGER_START, SUBCENT_START)
    eval_e = total_rows - 3700
    ev_slice = slice(eval_s, eval_e, 5)  # 246k точек субцентовой эры

    o1_comp = {}
    for h_i, H in enumerate(O1_HORIZONS):
        idx_s = np.arange(eval_s, eval_e, 5, dtype=np.int64)
        ret_h = (mid[np.minimum(total_rows - 1, idx_s + H)] - mid[idx_s]) / np.maximum(mid[idx_s], 1e-4)
        ic_old = _safe_ic(ret_h, old_o1[ev_slice, h_i])
        ic_new = _safe_ic(ret_h, ez_12h[ev_slice, h_i])
        o1_comp[f"h{H}s"] = {"ic_old_l94": round(ic_old, 4), "ic_new_l98": round(ic_new, 4), "delta_ic": round(ic_new - ic_old, 4)}
        _log(f"  [Order-1 h{H:4d}s] OOS IC: L94={ic_old:+.4f} -> L98_Stat={ic_new:+.4f} (Δ={ic_new - ic_old:+.4f})")

    w_targs_eval = precompute_wave_targets(b1_all, a1_all, eval_s, eval_e)
    ow_comp = {}
    for m_i, m_nm in enumerate(WAVE_MODEL_NAMES):
        yt_w = w_targs_eval[m_nm][::5]
        if "launch" in m_nm or "top" in m_nm:
            m_old = _safe_auc(yt_w, old_ow[ev_slice, m_i])
            m_new = _safe_auc(yt_w, wave_6d[ev_slice, m_i])
            ow_comp[m_nm] = {"auc_old_l94": round(m_old, 4), "auc_new_l98": round(m_new, 4), "delta_auc": round(m_new - m_old, 4)}
            _log(f"  [Wave {m_nm:16s}] OOS AUC: L94={m_old:.4f} -> L98_Stat={m_new:.4f} (Δ={m_new - m_old:+.4f})")
        else:
            m_old = _safe_ic(yt_w, old_ow[ev_slice, m_i])
            m_new = _safe_ic(yt_w, wave_6d[ev_slice, m_i])
            ow_comp[m_nm] = {"ic_old_l94": round(m_old, 4), "ic_new_l98": round(m_new, 4), "delta_ic": round(m_new - m_old, 4)}
            _log(f"  [Wave {m_nm:16s}] OOS IC : L94={m_old:+.4f} -> L98_Stat={m_new:+.4f} (Δ={m_new - m_old:+.4f})")

    o2_comp = {}
    for c_i, nm in enumerate(O2_ALL_NAMES):
        yt_2 = t_dict[nm][ev_slice]
        if nm == "carousel_capacity":
            v_old = _safe_ic(yt_2, old_o2[ev_slice, c_i])
            v_new = _safe_ic(yt_2, oos_16d[ev_slice, c_i])
            o2_comp[nm] = {"ic_old_66d": round(v_old, 4), "ic_new_94d": round(v_new, 4), "delta": round(v_new - v_old, 4)}
            _log(f"  [Order-2 {nm:22s}] OOS IC : 66D={v_old:+.4f} -> 94D={v_new:+.4f} (Δ={v_new - v_old:+.4f})")
        else:
            v_old = _safe_auc(yt_2, old_o2[ev_slice, c_i])
            v_new = _safe_auc(yt_2, oos_16d[ev_slice, c_i])
            o2_comp[nm] = {"auc_old_66d": round(v_old, 4), "auc_new_94d": round(v_new, 4), "delta": round(v_new - v_old, 4)}
            _log(f"  [Order-2 {nm:22s}] OOS AUC: 66D={v_old:.4f} -> 94D={v_new:.4f} (Δ={v_new - v_old:+.4f})")

    # Сохраняем богатую профильную матрицу вторичных сигналов на субцентовом участке [SUBCENT_START..N] для капсул M2..M6!
    sub_sl = slice(SUBCENT_START, total_rows)
    p20 = probs_84d[sub_sl, 4 * 7 : 5 * 7].astype(np.float32)   # H=20s (idx 4)
    p80 = probs_84d[sub_sl, 6 * 7 : 7 * 7].astype(np.float32)   # H=80s (idx 6)
    p320 = probs_84d[sub_sl, 8 * 7 : 9 * 7].astype(np.float32)  # H=320s (idx 8)

    sec_names = [
        "o1_p_calm_20s", "o1_p_up_tail_20s", "o1_p_dn_tail_20s",
        "o1_p_calm_80s", "o1_p_up_tail_80s", "o1_p_dn_tail_80s",
        "o1_p_calm_320s", "o1_p_up_tail_320s", "o1_p_dn_tail_320s",
        "o1_entropy_80s",
    ] + list(WAVE_MODEL_NAMES) + list(O2_ALL_NAMES)

    ent_80 = -np.sum(p80 * np.log(np.maximum(p80, 1e-6)), axis=1)
    sec_32d = np.column_stack([
        p20[:, 3], p20[:, 5] + p20[:, 6], p20[:, 0] + p20[:, 1],
        p80[:, 3], p80[:, 5] + p80[:, 6], p80[:, 0] + p80[:, 1],
        p320[:, 3], p320[:, 5] + p320[:, 6], p320[:, 0] + p320[:, 1],
        ent_80,
        wave_6d[sub_sl],
        oos_16d[sub_sl],
    ]).astype(np.float32)

    np.savez(
        CACHE_L98 / "l98_secondary_profile_32d.npz",
        subcent_start=int(SUBCENT_START),
        feature_names=np.array(sec_names),
        sec_32d=sec_32d,
    )

    rep = {
        "elapsed_min": round((time.time() - t0_all) / 60.0, 2),
        "n_stationary_features": len(stat_cols),
        "o2_input_dim": 94,
        "gain_share_audit": gain_audit_gate,
        "order1_oos_ic_comparison": o1_comp,
        "wave_oos_comparison": ow_comp,
        "order2_oos_comparison": o2_comp,
        "secondary_profile_shape": list(sec_32d.shape),
        "secondary_profile_names": sec_names,
    }
    rep_p = LOG_DIR / "stage1_l98_funnel_audit.json"
    rep_p.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    _log(f"🎉 ЭТАП 1 L98 УСПЕШНО ЗАВЕРШЁН ЗА {rep['elapsed_min']} МИН! Отчёт: {rep_p}")


if __name__ == "__main__":
    main()
