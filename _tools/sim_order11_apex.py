#!/usr/bin/env python3
"""
_tools/sim_order11_apex.py
================================================================================
1-секундный FIFO+L500 Numba-симулятор Order-11 Apex+:
  • Поддерживает C1 (Regime-Conditioned Bid Queue-EV + Ask-Side Queue-EV & Dynamic
    Undercut), C2 (Liquidity-Aware Lot-Cap & Overflow) и C3 (Joint Polish).
  • При нулевых флагах o11_cfg12 вырождается в Order-10 Apex (diff == 0.00e+00).
================================================================================
"""
from __future__ import annotations

import numpy as np
from numba import njit

from _tools.order4_optimal_control_engine import (
    compute_order12_step,
    should_cancel_ask_order11,
    should_cancel_bid_order12,
)
from _tools.sim_order9_sovereign import _interp_q_ahead, _kpd_score
from _tools.sim_order10_apex import build_hb8, build_shares8

# [0]en_reg_qev, [1]qev_a_storm, [2]qev_a_calm, [3]qev_a_bull, [4]qev_esc_calm,
# [5]en_ask_qev, [6]ask_qev_mult, [7]rally_uc_reduce, [8]blowoff_uc_boost,
# [9]en_liq_cap, [10]liq_cap_v0_mult, [11]liq_ov_v1_share
DEFAULT_O11_CFG12 = np.array([
    0.0, 0.91835, 0.91835, 0.91835, 8.30679,
    0.0, 0.80, 0.50, 0.40,
    0.0, 0.85, 0.35,
], dtype=np.float64)

# [0]en_iceberg_v0, [1]clip_usd, [2]clip_frac, [3]en_dust_shield, [4]dust_min_wall,
# [5]en_penny_chase_lock, [6]dust_chase_max, [7]chase_max_ticks, [8]en_2t_stepin, [9]heavy_q_th
DEFAULT_O12_CFG10 = np.array([
    0.0, 85.0, 0.25, 0.0, 18.0,
    0.0, 20.0, 3.0, 0.0, 220.0,
], dtype=np.float64)


@njit(nogil=True)
def sim_order11_apex(
    b1_a, a1_a, bq1_a, aq1_a, sv_a, bv_a, obs_a, l5_a,
    rng1h_a, rng6h_a, cr2h_a, cr6h_a, ret2h_a, pmp30m_a,
    pr38, bud,
    base_sh6, base_dr6, base_tp6, base_vc6, base_hb6, base_pv,
    o6_cfg26, o7_cfg26, bull_cfg,
    en_smart_ask, en_subtranche_v0, en_slow_bleed, en_queue_ev, apex_cfg17, o11_cfg12,
    maker_fee=0.0010, tick_size=0.0001, o12_cfg10=DEFAULT_O12_CFG10,
):
    o12c = o12_cfg10
    n = len(b1_a)
    sh8 = build_shares8(base_sh6, en_subtranche_v0, float(apex_cfg17[0]), float(apex_cfg17[1]))
    hb8 = build_hb8(base_hb6)
    vc = bud * sh8
    vp = np.zeros(8); va = np.zeros(8); vet = np.zeros(8, dtype=np.int64)
    obp = np.zeros(8); obq = np.zeros(8); obqa = np.zeros(8); obqa0 = np.zeros(8); obt = np.zeros(8, dtype=np.int64); obts = np.zeros(8, dtype=np.int64)
    oap = np.zeros(8); oaq = np.zeros(8); oaqa = np.zeros(8); oaqa0 = np.zeros(8); oat = np.zeros(8, dtype=np.int64); oats = np.zeros(8, dtype=np.int64)
    ema = 0.5 * (float(b1_a[0]) + float(a1_a[0]))
    pb, pk, dd_m, rt_u, fl, cn, ta = 0.0, bud, 0.0, 0.0, 0, 0, 0
    bmn, bmx = 1e9, 0.0
    util_sum = 0.0; pos_ticks = 0; c2_until = -1

    en_reg_qev = 1 if float(o11_cfg12[0]) > 0.5 else 0
    en_ask_qev = 1 if float(o11_cfg12[5]) > 0.5 else 0
    ask_qev_mult = float(o11_cfg12[6])

    for t in range(n):
        b1, a1, bq1, aq1, sv, bv = float(b1_a[t]), float(a1_a[t]), float(bq1_a[t]), float(aq1_a[t]), float(sv_a[t]), float(bv_a[t])
        if b1 <= 1e-4 or a1 <= 1e-4:
            continue
        if b1 < bmn: bmn = b1
        if b1 > bmx: bmx = b1
        ema += (0.5 * (b1 + a1) - ema) / 279.2

        rsv = sv
        for v in range(8):
            if obq[v] > 1e-6 and obt[v] <= t:
                cr = a1 < obp[v] - 0.1 * tick_size
                if cr or (b1 <= obp[v] + 0.1 * tick_size and rsv > 0.0):
                    av = rsv + (0.12 * bq1 if cr else 0.0)
                    dr = min(obqa[v], av); obqa[v] -= dr; av -= dr; rsv = max(0.0, rsv - dr)
                    if av > 1e-6 and obqa[v] <= 1e-6:
                        fq = min(obq[v], av); ct = fq * obp[v] * (1.0 + maker_fee)
                        cash_idx = 0 if (en_subtranche_v0 == 2 and v in (0, 1, 2)) else v
                        if ct <= vc[cash_idx] + 1e-4:
                            if vp[v] < 1.95:
                                vet[v] = t
                                if v == 0 and int(o7_cfg26[19]) > 0:
                                    c2_until = t + int(o7_cfg26[19])
                            npq = vp[v] + fq; va[v] = (vp[v] * va[v] + fq * obp[v]) / npq
                            vp[v] = npq; vc[cash_idx] = max(0.0, vc[cash_idx] - ct)
                            rt_u += 0.5 * fq * obp[v]; obq[v] -= fq; rsv = max(0.0, rsv - fq); fl += 1
                            if obq[v] < 2.0 or obq[v] * obp[v] < 12.0: obq[v], obp[v] = 0.0, 0.0

        rbv = bv
        for v in range(8):
            if oaq[v] > 1e-6 and oat[v] <= t:
                cra = b1 > oap[v] + 0.1 * tick_size
                if cra or (a1 >= oap[v] - 0.1 * tick_size and rbv > 0.0):
                    av = rbv + (0.12 * aq1 if cra else 0.0)
                    dr = min(oaqa[v], av); oaqa[v] -= dr; av -= dr; rbv = max(0.0, rbv - dr)
                    if av > 1e-6 and oaqa[v] <= 1e-6:
                        fq = min(oaq[v], min(vp[v], av))
                        if fq > 1e-6:
                            rev = fq * oap[v] * (1.0 - maker_fee); pb = max(0.0, pb + (rev - fq * va[v] * (1.0 + maker_fee)))
                            cash_idx = 0 if (en_subtranche_v0 == 2 and v in (0, 1, 2)) else v
                            vc[cash_idx] += rev; vp[v] = max(0.0, vp[v] - fq); rt_u += 0.5 * fq * oap[v]; oaq[v] -= fq; rbv = max(0.0, rbv - fq); fl += 1
                            if vp[v] < 1.95: vp[v], va[v] = 0.0, 0.0
                            if oaq[v] < 2.0 or vp[v] < 2.0: oaq[v], oap[v] = 0.0, 0.0

        cs = 0.70 * float(obs_a[t, 103]) + 0.30 * float(obs_a[t, 12]); imb = float(obs_a[t, 3]); p38 = pr38[t]
        tb_p, tb_q, hv, ta_p, ta_q, regime_id, ac = compute_order12_step(
            t, b1, a1, bq1, ema, p38, l5_a[t], cs, imb,
            float(rng1h_a[t]), float(rng6h_a[t]), float(cr2h_a[t]), float(cr6h_a[t]),
            float(ret2h_a[t]), float(pmp30m_a[t]),
            vc, vp, va, vet, obq, c2_until, pb, maker_fee, tick_size,
            base_dr6, base_tp6, base_vc6, base_pv, o6_cfg26, o7_cfg26, bull_cfg,
            en_smart_ask, en_subtranche_v0, en_slow_bleed, apex_cfg17, o11_cfg12, o12c,
        )
        p_qsv = float(p38[28])
        if en_reg_qev == 1:
            qev_a_eff = float(o11_cfg12[3]) if regime_id == 2 else (float(o11_cfg12[2]) if regime_id == 1 else float(o11_cfg12[1]))
            qev_esc_eff = float(o11_cfg12[4]) if regime_id == 1 else float(apex_cfg17[16])
        else:
            qev_a_eff = float(apex_cfg17[15])
            qev_esc_eff = float(apex_cfg17[16])

        act = False
        c2_keep = (regime_id in (1, 2)) and (t <= c2_until)
        for v in range(8):
            if obq[v] > 1e-6:
                act = True
                qp = 1.0 - obqa[v] / max(10.0, obqa0[v])
                ma = float(ac[8]) if v in (0, 1, 2) else float(ac[9])
                is_v0_locked = (v == 0 and (not c2_keep) and (vp[0] * b1 >= 12.0)) or (v in (1, 2) and (vp[v] * b1 >= 12.0))
                urg, dr = should_cancel_bid_order12(
                    b1, bq1, tick_size, obp[v], tb_p[v], tb_q[v], int(hv[v]), float(t - obts[v]), ma,
                    hb8[v], float(ac[14]), float(ac[7]), float(ac[5]), float(ac[6]),
                    qp, p_qsv, v, is_v0_locked, regime_id,
                    en_slow_bleed, float(apex_cfg17[13]), en_queue_ev, qev_a_eff, qev_esc_eff, o12c,
                )
                if obp[v] >= a1 - 0.1 * tick_size:
                    urg = True
                if urg or dr:
                    obq[v], obp[v] = 0.0, 0.0; cn += 1
            if oaq[v] > 1e-6:
                act = True
                qp_ask = 1.0 - oaqa[v] / max(10.0, oaqa0[v])
                urg_a, dr_a = should_cancel_ask_order11(
                    b1, a1, tick_size, oap[v], ta_p[v], ta_q[v], vp[v], float(t - oats[v]),
                    qp_ask, en_smart_ask, en_ask_qev, ask_qev_mult,
                )
                if (int(o12c[0] + 0.5) == 2) and ((vp[v] - oaq[v]) >= 4.0) and ((t - oats[v]) >= 35):
                    dr_a = True
                if urg_a or dr_a:
                    oaq[v], oap[v] = 0.0, 0.0; cn += 1
            if obq[v] <= 1e-6 and tb_q[v] >= 2.0:
                obp[v], obq[v], obt[v], obts[v] = tb_p[v], tb_q[v], t + 1, t
                qa0 = 0.0 if tb_p[v] > b1 + 0.5 * tick_size else _interp_q_ahead(l5_a[t], max(0.0, (b1 - tb_p[v]) / b1), bq1)
                obqa[v], obqa0[v], act = qa0, qa0, True
            if oaq[v] <= 1e-6 and ta_q[v] >= 2.0:
                oap[v], oaq[v], oat[v], oats[v], act = ta_p[v], ta_q[v], t + 1, t, True
                oaqa[v], oaqa0[v] = aq1, aq1
        if act: ta += 1
        pv = np.sum(vp) * b1; eq = np.sum(vc) + pv; pk = max(pk, eq); dd_m = max(dd_m, (pk - eq) / max(1e-6, pk) * 100.0); util_sum += pv / max(1e-6, eq)
        if pv >= 12.0: pos_ticks += 1
    eeq = np.sum(vc) + np.sum(vp) * float(b1_a[n - 1]); r = _kpd_score(bud, eeq, pk, dd_m, bmn, bmx, rt_u, fl, cn, n, ta)
    return r[0], r[1], r[2], r[3], r[4], (eeq / bud - 1.0) * 100.0, dd_m, rt_u, fl, cn, r[5], (util_sum / max(1, n)) * 100.0, (pos_ticks / max(1, n)) * 100.0
