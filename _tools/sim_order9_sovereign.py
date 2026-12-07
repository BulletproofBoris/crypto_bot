import numpy as np
from numba import njit
from _tools.order4_optimal_control_engine import compute_order9_sovereign_step
from _tools.order4_physical_forecaster import CACHE_DIR, SUBCENT_START, _causal_past_min_max

SH6 = np.array([0.3167, 0.1368, 0.1485, 0.1422, 0.1333, 0.1225], dtype=np.float64)
SH6 /= SH6.sum()
DR6 = np.array([0.0, 0.01226, 0.01226 * 1.52, 0.01226 * 2.22, 0.01226 * 3.17, 0.01226 * 4.52], dtype=np.float64)
TP6 = np.array([0.00588, 0.00761, 0.01065, 0.01522, 0.02130, 0.02942], dtype=np.float64)
VC6 = np.array([0.04, 0.10, 0.13, 0.16, 0.20, 0.99], dtype=np.float64)
HB6 = np.array([0.0002, 0.0025, 0.0025, 0.0028, 0.0032, 0.0040], dtype=np.float64)
O4_PV = np.array([0.2191, 0.0, 0.243, 0.00135, 5311.0, 0.50, 0.00545, 0.14, 0.035, 0.00429, 0.64, 0.68, 0.16], np.float64)
BASE_O6_CFG = np.array([
    0.3167, 0.1368, 0.1485, 0.64205, 0.44977, 0.18603, 0.27035, 2.06325, 30.0, 173.0,
    0.04875, 0.02688, 25.61528, 50.12331, 1.80943, 0.89922, 1.0, 0.0, 1.0, 0.0,
    0.99, 0.0, 0.99, 0.99, 0.015, 0.0,
], np.float64)
O7_CALM_CFG = np.array([
    0.32755, 0.14583, 0.15184, 0.1941, 0.36572, 0.16968, 0.39445, 2.13385, 37.81957, 241.42908,
    0.065, 0.02387, 20.31298, 32.67699, 1.83719, 0.87134, 0.82924, 0.07398, 0.83937, 20.29346,
    0.72731, 0.55425, 0.61613, 0.53823, 0.02176, 0.00103,
], np.float64)
BULL_SEED = np.array([1.0, 0.012, 0.24, 1.12, 0.35, 0.38, 0.42, 0.65, 0.42, 1.0], np.float64)
T16_TO_38 = np.array([7, 8, 9, 23, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37], np.int64)


def _cmean(x: np.ndarray, w: int) -> np.ndarray:
    cs = np.empty(len(x) + 1, np.float64)
    cs[0] = 0.0
    np.cumsum(x, out=cs[1:])
    idx = np.arange(len(x))
    st = np.maximum(0, idx - w + 1)
    return ((cs[idx + 1] - cs[st]) / (idx - st + 1)).astype(np.float64)


def _fmt(r):
    return {
        "eta": round(r[0], 1), "spr": round(r[1], 0), "shld": round(r[2], 0), "wrk": round(r[3], 0),
        "que": round(r[4], 0), "ret": round(r[5], 2), "dd": round(r[6], 2), "rt_usd": round(r[7], 0),
        "fills": int(r[8]), "cnl": int(r[9]), "c_to_f": round(r[9] / max(1, r[8]), 1),
        "edge_bp": round(r[10], 1), "avg_util": round(r[11], 2), "pos_time": round(r[12], 1),
    }


def _load_world(world: str):
    lob_n = "rl_guard_lob_cache_600h_raw_with_self.npz" if world == "raw" else "rl_guard_lob_cache_600h.npz"
    obs_n = "rl_hybrid_market_obs_128d_raw_with_self.npz" if world == "raw" else "rl_hybrid_market_obs_128d.npz"
    wf = np.load(CACHE_DIR / f"order8_wf21d_{world}.npz", mmap_mode="r")
    ev = int(wf["eval_start_rel"])
    pr = np.asarray(wf["preds"], np.float64)
    ne = len(pr)
    s0 = SUBCENT_START + ev
    lob = np.load(CACHE_DIR / lob_n, mmap_mode="r")
    obs = np.load(CACHE_DIR / obs_n, mmap_mode="r")["market_obs_128d"]
    l5 = np.load(CACHE_DIR / "rl_l500_safetrade_16d.npz", mmap_mode="r")["l500_ladder_16d"]
    b1 = np.asarray(lob["bid_p"][s0:s0 + ne, 0], np.float64)
    a1 = np.asarray(lob["ask_p"][s0:s0 + ne, 0], np.float64)
    mid = np.maximum(0.5 * (b1 + a1), 1e-4)
    mn1h, mx1h = _causal_past_min_max(mid.astype(np.float32), 3600)
    rng1h = ((mx1h - mn1h) / mid).astype(np.float64)
    mn6h, mx6h = _causal_past_min_max(mid.astype(np.float32), 21600)
    rng6h = ((mx6h - mn6h) / mid).astype(np.float64)
    ret2h = np.zeros(ne, np.float64)
    ret2h[7200:] = mid[7200:] / mid[:-7200] - 1.0
    return {
        "b1": b1, "a1": a1,
        "bq1": np.asarray(lob["bid_q"][s0:s0 + ne, 0], np.float64), "aq1": np.asarray(lob["ask_q"][s0:s0 + ne, 0], np.float64),
        "sv": np.asarray(lob["sell_vol"][s0:s0 + ne], np.float64), "bv": np.asarray(lob["buy_vol"][s0:s0 + ne], np.float64),
        "obs": np.asarray(obs[s0:s0 + ne], np.float64), "l5": np.asarray(l5[ev:ev + ne], np.float64),
        "rng1h": rng1h, "rng6h": rng6h, "ret2h": ret2h, "pr": pr,
        "cr2h": _cmean(pr[:, 23], 7200), "cr6h": _cmean(pr[:, 23], 21600), "pmp30m": _cmean(pr[:, 24], 1800),
    }


def _add_blend_macro(d: dict, pr_blend: np.ndarray) -> dict:
    return {
        **d,
        "pr": pr_blend,
        "cr2h": _cmean(pr_blend[:, 23], 7200),
        "cr6h": _cmean(pr_blend[:, 23], 21600),
        "pmp30m": _cmean(pr_blend[:, 24], 1800),
    }


@njit(nogil=True)
def _kpd_score(
    budget: float, end_eq: float, peak_eq: float, max_dd_pct: float,
    b1_min: float, b1_max: float, round_trip_usd: float,
    fills_tot: int, cancels_tot: int, ticks_tot: int, ticks_active: int,
) -> tuple[float, float, float, float, float, float]:
    """Точный расчёт 4 контуров КПД как в _tools/vps_kpd_audit.py."""
    net_delta = end_eq - budget
    mkt_swing = ((b1_max - b1_min) / max(b1_min, 0.01)) * 100.0
    if round_trip_usd >= 25.0:
        edge_bp = (net_delta / round_trip_usd) * 10000.0
        eta_spr = min(1.0, max(0.0, edge_bp / 60.0))
    else:
        edge_bp = 0.0
        eta_spr = 0.0
    dd_prot = min(1.0, max(0.0, 1.0 - max_dd_pct / max(mkt_swing, 1.5)))
    eta_shld = min(1.0, max(0.0, 0.55 * dd_prot + 0.45 * 1.0))
    eta_work = min(1.0, max(0.0, float(ticks_active) / max(1, ticks_tot)))
    eta_que = min(1.0, max(0.0, (float(fills_tot) * 15.0) / max(1, cancels_tot + fills_tot)))
    eta_tot = 0.30 * eta_spr + 0.25 * eta_shld + 0.25 * eta_work + 0.20 * eta_que
    return eta_tot * 100.0, eta_spr * 100.0, eta_shld * 100.0, eta_work * 100.0, eta_que * 100.0, edge_bp


@njit(nogil=True)
def _interp_q_ahead(l5_row: np.ndarray, drop_frac: float, bq1: float) -> float:
    if drop_frac <= 0.00005:
        return bq1
    kx = np.array([0.0, 0.005, 0.01, 0.02, 0.03, 0.04, 0.06, 0.10], dtype=np.float64)
    ky = np.empty(8, dtype=np.float64)
    ky[0] = bq1
    for i in range(7):
        ky[i + 1] = max(ky[i], float(l5_row[i]))
    if drop_frac >= 0.10:
        return ky[7] * (drop_frac / 0.10)
    for i in range(7):
        if drop_frac <= kx[i + 1]:
            return ky[i] + ((drop_frac - kx[i]) / (kx[i + 1] - kx[i])) * (ky[i + 1] - ky[i])
    return ky[7]


@njit(nogil=True)
def sim_order9_sovereign(
    b1_a, a1_a, bq1_a, aq1_a, sv_a, bv_a, obs_a, l5_a,
    rng1h_a, rng6h_a, cr2h_a, cr6h_a, ret2h_a, pmp30m_a,
    pr38, bud,
    base_sh, base_dr, base_tp, base_vc, base_hb, base_pv,
    o6_cfg26, o7_cfg26, bull_cfg,
    en_soft_regime, en_vault_pool, pool_v2_frac, en_smart_ask,
    maker_fee=0.0010, tick_size=0.0001,
):
    """Exact 1Hz FIFO+L500 Numba simulator for Order-9 Sovereign (calls shared compute_order9_sovereign_step)."""
    n = len(b1_a)
    sh = base_sh.copy()
    vc = bud * sh
    vp = np.zeros(6); va = np.zeros(6); vet = np.zeros(6, dtype=np.int64)
    obp = np.zeros(6); obq = np.zeros(6); obqa = np.zeros(6); obqa0 = np.zeros(6); obt = np.zeros(6, dtype=np.int64); obts = np.zeros(6, dtype=np.int64)
    oap = np.zeros(6); oaq = np.zeros(6); oaqa = np.zeros(6); oaqa0 = np.zeros(6); oat = np.zeros(6, dtype=np.int64); oats = np.zeros(6, dtype=np.int64)
    ema = 0.5 * (float(b1_a[0]) + float(a1_a[0]))
    pb, pk, dd_m, rt_u, fl, cn, ta = 0.0, bud, 0.0, 0.0, 0, 0, 0
    bmn, bmx = 1e9, 0.0
    util_sum = 0.0; pos_ticks = 0; c2_until = -1; v0_borrowed_v2 = 0.0

    for t in range(n):
        b1, a1, bq1, aq1, sv, bv = float(b1_a[t]), float(a1_a[t]), float(bq1_a[t]), float(aq1_a[t]), float(sv_a[t]), float(bv_a[t])
        if b1 <= 1e-4 or a1 <= 1e-4:
            continue
        if b1 < bmn: bmn = b1
        if b1 > bmx: bmx = b1
        ema += (0.5 * (b1 + a1) - ema) / 279.2
        rsv = sv
        for v in range(6):
            if obq[v] > 1e-6 and obt[v] <= t:
                cr = a1 < obp[v] - 0.1 * tick_size
                if cr or (b1 <= obp[v] + 0.1 * tick_size and rsv > 0.0):
                    av = rsv + (0.12 * bq1 if cr else 0.0)
                    dr = min(obqa[v], av); obqa[v] -= dr; av -= dr; rsv = max(0.0, rsv - dr)
                    if av > 1e-6 and obqa[v] <= 1e-6:
                        fq = min(obq[v], av); ct = fq * obp[v] * (1.0 + maker_fee)
                        avail_v = vc[v] + (vc[2] if (v == 0 and en_vault_pool == 1) else 0.0)
                        if ct <= avail_v + 1e-4:
                            if vp[v] < 1.95:
                                vet[v] = t
                                if v == 0 and int(o7_cfg26[19]) > 0:
                                    c2_until = t + int(o7_cfg26[19])
                            npq = vp[v] + fq; va[v] = (vp[v] * va[v] + fq * obp[v]) / npq
                            vp[v] = npq
                            if v == 0 and en_vault_pool == 1 and ct > vc[0]:
                                need_v2 = ct - vc[0]
                                vc[0] = 0.0
                                take_v2 = min(vc[2], need_v2)
                                vc[2] = max(0.0, vc[2] - take_v2)
                                v0_borrowed_v2 += take_v2
                            else:
                                vc[v] = max(0.0, vc[v] - ct)
                            rt_u += 0.5 * fq * obp[v]; obq[v] -= fq; rsv = max(0.0, rsv - fq); fl += 1
                            if obq[v] < 2.0 or obq[v] * obp[v] < 12.0: obq[v], obp[v] = 0.0, 0.0
        rbv = bv
        for v in range(6):
            if oaq[v] > 1e-6 and oat[v] <= t:
                cra = b1 > oap[v] + 0.1 * tick_size
                if cra or (a1 >= oap[v] - 0.1 * tick_size and rbv > 0.0):
                    av = rbv + (0.12 * aq1 if cra else 0.0)
                    dr = min(oaqa[v], av); oaqa[v] -= dr; av -= dr; rbv = max(0.0, rbv - dr)
                    if av > 1e-6 and oaqa[v] <= 1e-6:
                        fq = min(oaq[v], min(vp[v], av))
                        if fq > 1e-6:
                            rev = fq * oap[v] * (1.0 - maker_fee); pb = max(0.0, pb + (rev - fq * va[v] * (1.0 + maker_fee)))
                            if v == 0 and v0_borrowed_v2 > 1e-6:
                                pay = min(rev, v0_borrowed_v2)
                                vc[2] += pay
                                v0_borrowed_v2 = max(0.0, v0_borrowed_v2 - pay)
                                vc[0] += (rev - pay)
                            else:
                                vc[v] += rev
                            vp[v] = max(0.0, vp[v] - fq); rt_u += 0.5 * fq * oap[v]; oaq[v] -= fq; rbv = max(0.0, rbv - fq); fl += 1
                            if vp[v] < 1.95: vp[v], va[v] = 0.0, 0.0
                            if oaq[v] < 2.0 or vp[v] < 2.0: oaq[v], oap[v] = 0.0, 0.0

        cs = 0.70 * float(obs_a[t, 103]) + 0.30 * float(obs_a[t, 12]); imb = float(obs_a[t, 3]); p38 = pr38[t]
        tb_p, tb_q, hv, ta_p, ta_q, regime_id, _, ac = compute_order9_sovereign_step(
            t, b1, a1, ema, p38, l5_a[t], cs, imb,
            float(rng1h_a[t]), float(rng6h_a[t]), float(cr2h_a[t]), float(cr6h_a[t]),
            float(ret2h_a[t]), float(pmp30m_a[t]),
            vc, vp, va, vet, obq, c2_until, pb, maker_fee, tick_size,
            base_dr, base_tp, base_vc, base_pv, o6_cfg26, o7_cfg26, bull_cfg,
            en_soft_regime, en_vault_pool, pool_v2_frac, en_smart_ask,
        )
        p_qsv = float(p38[28])
        act = False
        c2_keep = (regime_id in (1, 2)) and (t <= c2_until)
        for v in range(6):
            if obq[v] > 1e-6:
                act = True; qp = 1.0 - obqa[v] / max(10.0, obqa0[v])
                urg = (hv[v] == 1) or (obp[v] >= a1 - 0.1 * tick_size) or ((v == 0 and (not c2_keep)) and (vp[v] * b1 >= 12.0))
                lk = (qp >= float(ac[5])) or (p_qsv >= float(ac[6])); ma = int(ac[8]) if v == 0 else int(ac[9]); ehb = base_hb[v] * float(ac[14]) * (float(ac[7]) if lk else 1.0)
                dr = (t - obts[v] >= ma) and (tb_q[v] >= 2.0) and (abs(tb_p[v] - obp[v]) >= 0.5 * tick_size) and (abs(tb_p[v] - obp[v]) / b1 > ehb)
                if urg or dr: obq[v], obp[v] = 0.0, 0.0; cn += 1
            if oaq[v] > 1e-6:
                act = True; ra = 35
                qp_ask = 1.0 - oaqa[v] / max(10.0, oaqa0[v])
                eff_ha = 0.0055 if (en_smart_ask == 1 and qp_ask >= 0.25) else 0.0025
                if (vp[v] < 2.0) or (oap[v] <= b1 + 0.1 * tick_size) or ((t - oats[v] >= ra) and (ta_q[v] >= 2.0) and (abs(ta_p[v] - oap[v]) / a1 > eff_ha)):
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
