#!/usr/bin/env python3
"""
_tools/test_order4_parity.py
================================================================================
Проверка истинного побитового паритета (0.00e+00) и CPU-латентности Order-8 Trinity:
  - Сравнивает батчевые 160D признаки `build_order4_causal_features` с пошаговым
    кольцевым буфером `Order4LiveEngine.build_step_features_160d`;
  - Сравнивает батчевый инференс полного 38D TeacherBlend (`FastXGB + DeepXGB16 +
    NumPy SwiGLUNet16`) и пошаговый `predict_38d`;
  - Сравнивает выходные котировки и решения 6 хранилищ + режим `Storm/Calm/Bull`
    с эталоном `compute_order8_trinity_step` на 300 тиках (`0.00e+00`);
  - Замеряет p50/p95/p99 CPU-латентность полного тика на CPU.
================================================================================
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import xgboost as xgb

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from _tools.order4_live_bridge import T16_TO_38, _O4_PV, Order4LiveEngine, predict_swiglu16_numpy
from _tools.order4_optimal_control_engine import SUBCENT_START, compute_order8_trinity_step, compute_order9_sovereign_step, compute_order10_apex_step
from _tools.order4_physical_forecaster import build_order4_causal_features

CACHE_DIR = BASE_DIR / "data" / "cache"


def _batch_predict_38d(eng: Order4LiveEngine, X_arr: np.ndarray) -> np.ndarray:
    dm = xgb.DMatrix(X_arr)
    pb = np.zeros((len(X_arr), 38), dtype=np.float64)
    for col_off, bst in eng.models:
        out = np.asarray(bst.predict(dm), dtype=np.float64)
        if out.ndim == 1:
            pb[:, col_off] = out
        else:
            pb[:, col_off : col_off + out.shape[1]] = out
    if eng.enable_order8 and eng.dx_models and eng.nn_weights is not None:
        dx_b = np.zeros((len(X_arr), 16), dtype=np.float64)
        for coff, bst in eng.dx_models:
            out = np.asarray(bst.predict(dm), dtype=np.float64)
            if out.ndim == 1:
                dx_b[:, coff] = out
            else:
                dx_b[:, coff : coff + out.shape[1]] = out
        nn_b = predict_swiglu16_numpy(X_arr, eng.nn_weights).astype(np.float64)
        for k, ci in enumerate(T16_TO_38):
            pb[:, ci] = 0.55 * pb[:, ci] + 0.25 * dx_b[:, k] + 0.20 * nn_b[:, k]
    return pb


def main() -> None:
    lob = np.load(CACHE_DIR / "rl_guard_lob_cache_600h.npz", mmap_mode="r")
    obs128 = np.load(CACHE_DIR / "rl_hybrid_market_obs_128d.npz", mmap_mode="r")["market_obs_128d"][SUBCENT_START:]
    l500 = np.load(CACHE_DIR / "rl_l500_safetrade_16d.npz", mmap_mode="r")["l500_ladder_16d"]
    b1 = np.asarray(lob["bid_p"][SUBCENT_START:, 0], dtype=np.float32)
    a1 = np.asarray(lob["ask_p"][SUBCENT_START:, 0], dtype=np.float32)
    sv = np.asarray(lob["sell_vol"][SUBCENT_START:], dtype=np.float32)
    bv = np.asarray(lob["buy_vol"][SUBCENT_START:], dtype=np.float32)
    mid_all = np.maximum(0.5 * (b1.astype(np.float64) + a1.astype(np.float64)), 1e-4)

    n_test = 300
    t_eval = len(b1) - 10000
    warm_s = max(0, t_eval - 44000)

    X_batch = build_order4_causal_features(
        obs128[warm_s : t_eval + n_test + 5],
        l500[warm_s : t_eval + n_test + 5],
        b1[warm_s : t_eval + n_test + 5],
        a1[warm_s : t_eval + n_test + 5],
        sv=sv[warm_s : t_eval + n_test + 5],
        bv=bv[warm_s : t_eval + n_test + 5],
    )

    eng = Order4LiveEngine()
    assert eng.enable_order10 and eng.en_queue_ev == 1 and eng.en_smart_ask == 1 and len(eng.models) == 26 and len(eng.dx_models) == 14 and eng.nn_weights is not None
    ema_ref = 0.5 * (float(b1[warm_s]) + float(a1[warm_s]))
    for m_idx in range(warm_s, t_eval):
        m_k = 0.5 * (float(b1[m_idx]) + float(a1[m_idx]))
        ema_ref = (1.0 - eng.alpha_ema) * ema_ref + eng.alpha_ema * m_k

    rel0 = t_eval - warm_s
    warm_pr_s = max(0, rel0 - 21600)
    preds_warm = _batch_predict_38d(eng, X_batch[warm_pr_s : rel0 + n_test])
    preds_hist_batch = preds_warm[:-n_test]
    preds_test_batch = preds_warm[-n_test:]

    v_cash = np.array([280.0, 150.0, 0.0, 320.0, 140.0, 130.0], dtype=np.float64)
    v_pos = np.array([0.0, 180.0, 420.0, 0.0, 0.0, 25.0], dtype=np.float64)
    v_avg = np.array([0.0, 1.54, 1.62, 0.0, 0.0, 1.50], dtype=np.float64)
    v_entry_t = np.array([0, 99500, 92000, 0, 0, 98000], dtype=np.int64)
    obq_zero = np.zeros(6, dtype=np.float64)

    # JIT warmup
    eng.warmup_history(
        b1[warm_s:t_eval], a1[warm_s:t_eval],
        obs128_hist=obs128[warm_s:t_eval], sv_hist=sv[warm_s:t_eval], bv_hist=bv[warm_s:t_eval],
        init_ema_5m=ema_ref, pred_hist=preds_hist_batch,
    )
    _ = eng.step(
        100000, float(b1[t_eval]), float(a1[t_eval]), obs128[t_eval], l500[t_eval],
        v_cash, v_pos, v_avg, v_entry_t, 28.0, sv=float(sv[t_eval]), bv=float(bv[t_eval]), obq_live=obq_zero,
    )
    eng.warmup_history(
        b1[warm_s:t_eval], a1[warm_s:t_eval],
        obs128_hist=obs128[warm_s:t_eval], sv_hist=sv[warm_s:t_eval], bv_hist=bv[warm_s:t_eval],
        init_ema_5m=ema_ref, pred_hist=preds_hist_batch,
    )

    cr_hist_buf = list(preds_hist_batch[-21600:, 23])
    pmp_hist_buf = list(preds_hist_batch[-1800:, 24])
    max_feat_err, max_pred_err, max_px_err, max_qty_err, max_veto_err = 0.0, 0.0, 0.0, 0.0, 0
    regimes_seen = set()
    lat_ms = []

    for k in range(n_test):
        idx = t_eval + k
        bi, ai = float(b1[idx]), float(a1[idx])
        svi, bvi = float(sv[idx]), float(bv[idx])
        ema_ref = (1.0 - eng.alpha_ema) * ema_ref + eng.alpha_ema * (0.5 * (bi + ai))

        t0 = time.perf_counter()
        res_live = eng.step(
            100000 + k, bi, ai, obs128[idx], l500[idx],
            v_cash, v_pos, v_avg, v_entry_t, 28.0,
            sv=svi, bv=bvi, obq_live=obq_zero,
        )
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        regimes_seen.add(eng.last_regime_id)

        max_feat_err = max(max_feat_err, float(np.max(np.abs(eng.feat_buf[0] - X_batch[rel0 + k]))))
        max_pred_err = max(max_pred_err, float(np.max(np.abs(eng.pred_buf - preds_test_batch[k]))))

        # Reference macro stats directly from ground-truth arrays + step predictions
        m_now = mid_all[idx]
        w1 = mid_all[idx - 3599 : idx + 1]
        w6 = mid_all[idx - 21599 : idx + 1]
        rng1h_ref = float((w1.max() - w1.min()) / m_now)
        rng6h_ref = float((w6.max() - w6.min()) / m_now)
        ret2h_ref = float(m_now / mid_all[idx - 7200] - 1.0)
        cr_hist_buf = (cr_hist_buf + [float(preds_test_batch[k, 23])])[-21600:]
        pmp_hist_buf = (pmp_hist_buf + [float(preds_test_batch[k, 24])])[-1800:]
        cr2h_ref = float(sum(cr_hist_buf[-7200:]) / 7200.0)
        cr6h_ref = float(sum(cr_hist_buf) / 21600.0)
        pmp30m_ref = float(sum(pmp_hist_buf) / 1800.0)
        cross_sig = 0.70 * float(obs128[idx, 103]) + 0.30 * float(obs128[idx, 12])
        imb_top5 = float(obs128[idx, 3])

        if eng.enable_order10:
            vc8 = np.array([v_cash[0], 0.0, 0.0, v_cash[1], v_cash[2], v_cash[3], v_cash[4], v_cash[5]], dtype=np.float64)
            vp8 = np.array([v_pos[0], 0.0, 0.0, v_pos[1], v_pos[2], v_pos[3], v_pos[4], v_pos[5]], dtype=np.float64)
            va8 = np.array([v_avg[0], 0.0, 0.0, v_avg[1], v_avg[2], v_avg[3], v_avg[4], v_avg[5]], dtype=np.float64)
            ve8 = np.array([v_entry_t[0], 0, 0, v_entry_t[1], v_entry_t[2], v_entry_t[3], v_entry_t[4], v_entry_t[5]], dtype=np.int64)
            r10 = compute_order10_apex_step(
                100000 + k, bi, ai, ema_ref, preds_test_batch[k], np.asarray(l500[idx], dtype=np.float64),
                cross_sig, imb_top5, rng1h_ref, rng6h_ref, cr2h_ref, cr6h_ref, ret2h_ref, pmp30m_ref,
                vc8, vp8, va8, ve8, np.zeros(8, dtype=np.float64), -1, 28.0, 0.0010, 0.0001,
                eng.drops, eng.base_tp_mins, eng.veto_crash, _O4_PV,
                eng.o6_cfg26, eng.o7_cfg26, eng.bull_cfg10,
                eng.en_smart_ask, eng.en_subtranche_v0, eng.en_slow_bleed, eng.apex_cfg17,
            )
            idx6 = np.array([0, 3, 4, 5, 6, 7], dtype=np.int64)
            res_sim = (r10[0][idx6], r10[1][idx6], r10[2][idx6], r10[3][idx6], r10[4][idx6])
        elif eng.enable_order9:
            res_sim = compute_order9_sovereign_step(
                100000 + k, bi, ai, ema_ref, preds_test_batch[k], np.asarray(l500[idx], dtype=np.float64),
                cross_sig, imb_top5, rng1h_ref, rng6h_ref, cr2h_ref, cr6h_ref, ret2h_ref, pmp30m_ref,
                v_cash, v_pos, v_avg, v_entry_t, obq_zero, -1, 28.0, 0.0010, 0.0001,
                eng.drops, eng.base_tp_mins, eng.veto_crash, _O4_PV,
                eng.o6_cfg26, eng.o7_cfg26, eng.bull_cfg10,
                eng.en_soft_regime, eng.en_vault_pool, eng.pool_v2_frac, eng.en_smart_ask,
            )
        else:
            res_sim = compute_order8_trinity_step(
                100000 + k, bi, ai, ema_ref, preds_test_batch[k], np.asarray(l500[idx], dtype=np.float64),
                cross_sig, imb_top5, rng1h_ref, rng6h_ref, cr2h_ref, cr6h_ref, ret2h_ref, pmp30m_ref,
                v_cash, v_pos, v_avg, v_entry_t, obq_zero, -1, 28.0, 0.0010, 0.0001,
                eng.drops, eng.base_tp_mins, eng.veto_crash, _O4_PV,
                eng.o6_cfg26, eng.o7_cfg26, eng.bull_cfg10, 3,
            )
        max_px_err = max(max_px_err, float(np.max(np.abs(res_live[0] - res_sim[0]))), float(np.max(np.abs(res_live[3] - res_sim[3]))))
        max_qty_err = max(max_qty_err, float(np.max(np.abs(res_live[1] - res_sim[1]))), float(np.max(np.abs(res_live[4] - res_sim[4]))))
        max_veto_err = max(max_veto_err, int(np.max(np.abs(res_live[2] - res_sim[2]))))

    p50, p95, p99 = np.percentile(lat_ms, [50, 95, 99])
    print("=" * 88)
    print("🧪 ORDER-10 APEX TRUE SIM / LIVE PARITY & LATENCY (160D -> 38D TeacherBlend -> SmartAsk + QueueEV)")
    print("=" * 88)
    print(f"  • Boosters Loaded          : Fast={len(eng.models)} DeepXGB={len(eng.dx_models)} NumPySwiGLU=3seed")
    print(f"  • Max Feature Diff (160D)  : {max_feat_err:.2e} (threshold <= 1e-6)")
    print(f"  • Max Forecast Diff (38D)  : {max_pred_err:.2e} (threshold <= 1e-5)")
    print(f"  • Max Price Diff (Sim/Live): {max_px_err:.2e}")
    print(f"  • Max Qty Diff   (Sim/Live): {max_qty_err:.2e}")
    print(f"  • Max Veto Diff  (Sim/Live): {max_veto_err} | Regimes seen={sorted(regimes_seen)}")
    print(f"  • CPU Latency p50 / p95 / p99: {p50:.3f} ms / {p95:.3f} ms / {p99:.3f} ms")
    print("=" * 88)
    assert max_feat_err <= 1e-6 and max_pred_err <= 1e-5 and max_px_err == 0.0 and max_qty_err == 0.0 and max_veto_err == 0 and p95 < 20.0

    eng._vaults_initialized = True
    eng.v_cash = np.array([250.0, 120.0, 130.0, 120.0, 110.0, 100.0], dtype=np.float64)
    eng.v_pos = np.array([72.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    eng.v_avg = np.array([1.38, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    eng.v_entry_t = np.array([1765000000, 0, 0, 0, 0, 0], dtype=np.int64)
    eng.state_path = None
    assert eng.reconcile_vault_state(971.10, 0.0, 0.0, 1765001000) == "RESET_PHANTOM_ZERO_POS"
    assert abs(float(np.sum(eng.v_pos))) == 0.0 and abs(float(np.sum(eng.v_cash)) - 971.10) <= 1e-9
    print("✅ ПОБИТОВЫЙ ПАРИТЕТ ORDER-8 TRINITY + 38D TEACHERBLEND НА 100% ПОДТВЕРЖДЁН!")


if __name__ == "__main__":
    main()
