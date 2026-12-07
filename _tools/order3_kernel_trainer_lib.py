#!/usr/bin/env python3
"""
_tools/order3_kernel_trainer_lib.py
=============================================================================
Единая библиотека обучения и оценки ядра Order-3 (296D ZCA + L500 VolSpace, M=32 мод):
  - Операции с банком ядер (`empty_kbank_l104`, `clone_kb`, `load_kbank_from_ckpt`, `save_l105_checkpoint`)
  - Метрики перекрытия и сдвига мод (`mode_gate_profile`, `hellinger_simpson_overlap`, `compute_duty_shift_stats`)
  - Подпространство Рэлея и многогоризонтный корпус (`_fit_rayleigh_subspace`, `build_l106_multihorizon_corpus`)
  - Стратегические затравки и пул Dual-GPU (`build_strategic_l110_seed`, `L105GpuPool`, `run_capacity_matrix_exam`)
=============================================================================
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")

import numpy as np
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(BASE_DIR / "_tools") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "_tools"))

from _tools.fused_order3_clean_tick import (
    AG_DIM_ORDER3,
    EXPERT_OUT_DIM_ORDER3,
    K_MODES_ORDER3,
    K_WHITE_ORDER3,
    KERN_RANK_ORDER3,
    KERN_STATE_DIM_ORDER3,
    KERN_VOL_MODE_DIM_ORDER3,
    L110_STRAT_START,
    MAX_RES_BANDS_ORDER3,
    MEM_DIM_ORDER3,
    MKT_DIM_ORDER3,
    MOE_MLP_H_ORDER3,
    MOE_MLP_UP_DIM_ORDER3,
    MOE_OUT_DIM_ORDER3,
    M_KERN_ORDER3,
    REG_H_DIM_ORDER3,
    REG_IN_DIM_ORDER3,
    RES_PHI_DIM_ORDER3,
    ROUTER_H_DIM_ORDER3,
    ROUTER_IN_DIM_ORDER3,
    ROUTER_OUT_DIM_ORDER3,
    ROUTER_RES_H_ORDER3,
    TOTAL_DIM_ORDER3,
    _scale_mkt_44d,
)

CACHE_DIR = BASE_DIR / "data" / "cache"
L101_BAK = BASE_DIR / "models" / "prl" / "release_champion_v1.pt"
MANUAL_ORDERS_CSV = BASE_DIR / "data" / "vps_live_history" / "main_account_orders_profiled.csv"
AFFINE_ACTIVE_CHS = [0, 34, 35, 37, 38, 39, 40, 41, 42, 43, 45, 46, 49, 52, 53, 54, 56, 58]
L105_BUDGET_TIERS = (1000.0, 2000.0, 3000.0, 5000.0, 6500.0, 8000.0)
SUNK_COST_Z_COLS = (195,)
TACT_L110_CHS = (1, 13, 34, 35, 40, 44, 46, 57)
STRAT_SLOPE_ROWS = (0, 1, 2, 3, 4, 5)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def empty_kbank_l104(h0_shift: float = -100.0, vq_blend: float = 0.0) -> dict[str, np.ndarray]:
    return {
        "kern_alpha": np.full((1, M_KERN_ORDER3), -100.0, dtype=np.float32),
        "kern_p": np.ones((1, M_KERN_ORDER3), dtype=np.float32),
        "kern_proj": np.zeros((M_KERN_ORDER3, KERN_RANK_ORDER3, KERN_STATE_DIM_ORDER3), dtype=np.float32),
        "kern_mu": np.zeros((M_KERN_ORDER3, KERN_STATE_DIM_ORDER3), dtype=np.float32),
        "kern_u": np.zeros((M_KERN_ORDER3, EXPERT_OUT_DIM_ORDER3), dtype=np.float32),
        "kern_slope": np.zeros((M_KERN_ORDER3, KERN_RANK_ORDER3, EXPERT_OUT_DIM_ORDER3), dtype=np.float32),
        "kern_vol_mode": np.array([[vq_blend, h0_shift]], dtype=np.float32),
    }


def clone_kb(kb: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: v.copy() for k, v in kb.items()}


def load_kbank_from_ckpt(ck: dict) -> dict[str, np.ndarray]:
    kb = empty_kbank_l104(h0_shift=0.0, vq_blend=0.0)
    if "kern_alpha" not in ck:
        return kb
    ka = ck["kern_alpha"].detach().cpu().float().numpy().reshape(-1)
    kp = ck["kern_p"].detach().cpu().float().numpy().reshape(-1)
    kpr = ck["kern_proj"].detach().cpu().float().numpy().reshape(len(ka), KERN_RANK_ORDER3, -1)
    kmu = ck["kern_mu"].detach().cpu().float().numpy().reshape(len(ka), -1)
    ku = ck["kern_u"].detach().cpu().float().numpy().reshape(len(ka), EXPERT_OUT_DIM_ORDER3)
    d_old = kpr.shape[-1]
    n_s = min(len(ka), M_KERN_ORDER3)
    kb["kern_alpha"][0, :n_s] = ka[:n_s]
    kb["kern_p"][0, :n_s] = kp[:n_s]
    kb["kern_proj"][:n_s, :, :d_old] = kpr[:n_s]
    kb["kern_mu"][:n_s, :d_old] = kmu[:n_s]
    kb["kern_u"][:n_s] = ku[:n_s]
    if "kern_slope" in ck:
        ksl = ck["kern_slope"].detach().cpu().float().numpy().reshape(len(ka), KERN_RANK_ORDER3, EXPERT_OUT_DIM_ORDER3)
        kb["kern_slope"][:n_s] = ksl[:n_s]
    if "kern_vol_mode" in ck:
        kb["kern_vol_mode"] = ck["kern_vol_mode"].detach().cpu().float().numpy().reshape(1, -1).copy()
    return kb


def mode_gate_profile(Z_ref: np.ndarray, alpha: float, p: float, A: np.ndarray, mu: np.ndarray) -> np.ndarray:
    diff = (Z_ref - mu[None, :]) @ A.T
    d2 = np.sum(diff * diff, axis=1)
    ell = float(alpha) - 0.5 * np.power(np.maximum(d2, 1e-8), float(p))
    return 1.0 / (1.0 + np.exp(-np.clip(ell, -40.0, 40.0)))


def hellinger_simpson_overlap(w1: np.ndarray, w2: np.ndarray) -> float:
    s1 = float(np.sum(w1))
    s2 = float(np.sum(w2))
    if s1 < 1e-7 or s2 < 1e-7:
        return 0.0
    bc = float(np.sum(np.sqrt((w1 / s1) * (w2 / s2))))
    simp = float(np.sum(np.minimum(w1, w2)) / max(min(s1, s2), 1e-7))
    return max(bc, 0.80 * simp)


def save_l105_checkpoint(path: Path, raw_ck: dict, kbank: dict[str, np.ndarray], tag: str, meta: dict) -> None:
    ck = dict(raw_ck)
    ck["res_amp"] = torch.zeros((1, MAX_RES_BANDS_ORDER3), dtype=torch.float32)
    ck["res_center"] = torch.zeros((MAX_RES_BANDS_ORDER3, RES_PHI_DIM_ORDER3), dtype=torch.float32)
    ck["res_q"] = torch.ones((MAX_RES_BANDS_ORDER3, RES_PHI_DIM_ORDER3), dtype=torch.float32)
    ck["res_du"] = torch.zeros((MAX_RES_BANDS_ORDER3, EXPERT_OUT_DIM_ORDER3), dtype=torch.float32)
    ck["res_p"] = torch.zeros((1, MAX_RES_BANDS_ORDER3), dtype=torch.float32)
    for k, v in kbank.items():
        ck[k] = torch.from_numpy(v.copy()).float()
    ck["lesson"] = tag
    ck["l105_meta"] = meta
    torch.save(ck, path)


def _fit_rayleigh_subspace(
    X_in: np.ndarray,
    X_neg: np.ndarray,
    X_all: np.ndarray,
    weights_in: np.ndarray | None,
    q_frac: float,
    target_d2: float = 3.2,
) -> tuple[np.ndarray, np.ndarray]:
    """Обобщённый дискриминант Рэлея–Фишера внутри выбранного подпространства размерности D_s."""
    d_s = X_in.shape[1]
    mu_s = np.average(X_in, axis=0, weights=weights_in) if weights_in is not None else np.mean(X_in, axis=0)
    d_in = X_in - mu_s[None, :]
    S_in = (d_in.T @ d_in) / float(max(1, len(X_in))) + 0.12 * np.eye(d_s)
    L_in = np.linalg.cholesky(0.5 * (S_in + S_in.T))
    W_in = np.linalg.inv(L_in)

    d_neg = X_neg - mu_s[None, :]
    S_out = (d_neg.T @ d_neg) / float(max(1, len(X_neg))) + 0.05 * np.eye(d_s)
    M_ray = 0.5 * (W_in @ S_out @ W_in.T + (W_in @ S_out @ W_in.T).T)
    _, eigvecs = np.linalg.eigh(M_ray)
    r_take = min(KERN_RANK_ORDER3, d_s)
    top_v = eigvecs[:, -r_take:][:, ::-1]
    A_sub = (top_v.T @ W_in).astype(np.float32)

    d2_sub = np.sum(((X_all.astype(np.float32) - mu_s.astype(np.float32)[None, :]) @ A_sub.T) ** 2, axis=1)
    q_t = float(np.quantile(d2_sub, q_frac))
    scale_a = math.sqrt(target_d2 / max(q_t, 1e-4))
    return (A_sub * scale_a).astype(np.float32), mu_s.astype(np.float32)


def compute_duty_shift_stats(
    ref_pack: dict[str, np.ndarray],
    alpha: float,
    p: float,
    A: np.ndarray,
    mu: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """
    Возвращает:
      - prof_ref : профиль ворот на Z_ref (для ортогональности R_kj);
      - duty_ref : средняя доля активации (>0.20) на Z_ref;
      - shift_ratio : во сколько раз отличается частота срабатывания между эпохами
                      (early / late / unlabeled val) — детектор аномалии типа Slot #01!
    """
    prof_ref = mode_gate_profile(ref_pack["Z_ref"], alpha, p, A, mu)
    duty_ref = float((prof_ref > 0.20).mean())
    d_early = float((mode_gate_profile(ref_pack["Z_tr_early"], alpha, p, A, mu) > 0.20).mean())
    d_late = float((mode_gate_profile(ref_pack["Z_tr_late"], alpha, p, A, mu) > 0.20).mean())
    d_val = float((mode_gate_profile(ref_pack["Z_val_unlab"], alpha, p, A, mu) > 0.20).mean())
    eps_d = 0.004
    hi_d = max(d_early, d_late, d_val, eps_d)
    base_tr_d = max(0.5 * (d_early + d_late), eps_d)
    shift_ratio = max(hi_d / base_tr_d, base_tr_d / max(d_val, eps_d) if d_val > 0.002 else 1.0)
    # Нас особенно интересует опасное РАЗДУВАНИЕ моды на новых эпохах (как у Slot #01: 6.5% -> 36.8%):
    inflation_ratio = max(d_late, d_val) / base_tr_d
    return prof_ref, duty_ref, float(inflation_ratio)


def _l105_gpu_worker(gpu_id: int, world_tag: str, subcent_start: int, cmd_q: mp.Queue, res_q: mp.Queue) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["TRITON_CACHE_DIR"] = f"/tmp/crypto_bot_jit/.triton_l103_g{gpu_id}_{world_tag}"
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"/tmp/crypto_bot_jit/.inductor_l103_g{gpu_id}_{world_tag}"
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
    os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

    import torch as th
    from _tools.fused_order3_clean_tick import evaluate_order3_basket

    th.set_float32_matmul_precision("high")
    dev = th.device("cuda:0")
    l500_np = np.load(CACHE_DIR / "rl_l500_safetrade_16d.npz", mmap_mode="r")["l500_ladder_16d"]

    worlds = ("DEC", "RAW") if world_tag == "BOTH" else (world_tag,)
    tensors = {}
    for wn in worlds:
        is_r = wn == "RAW"
        lob = np.load(CACHE_DIR / ("rl_guard_lob_cache_600h_raw_with_self.npz" if is_r else "rl_guard_lob_cache_600h.npz"), mmap_mode="r")
        mkt = np.load(CACHE_DIR / ("rl_hybrid_market_obs_128d_raw_with_self.npz" if is_r else "rl_hybrid_market_obs_128d.npz"), mmap_mode="r")["market_obs_128d"]
        fk96 = np.load(CACHE_DIR / ("rl_full_knowledge_96d_raw_with_self.npz" if is_r else "rl_full_knowledge_96d.npz"), mmap_mode="r")["full_knowledge_96d"]

        n_s = min(len(fk96), len(l500_np), len(mkt) - subcent_start, len(lob["ts"]) - subcent_start)
        ts = lob["ts"][subcent_start : subcent_start + n_s]
        q0_u = int(np.datetime64("2026-11-24T17:05:00", "s").astype(np.int64))
        q1_u = int(np.datetime64("2026-11-24T18:10:00", "s").astype(np.int64))
        sv_np = np.asarray(lob["sell_vol"][subcent_start : subcent_start + n_s], dtype=np.float32).copy()
        bv_np = np.asarray(lob["buy_vol"][subcent_start : subcent_start + n_s], dtype=np.float32).copy()
        qm = (ts >= q0_u) & (ts <= q1_u)
        sv_np[qm] = 0.0
        bv_np[qm] = 0.0

        full_240 = np.concatenate(
            [
                np.asarray(mkt[subcent_start : subcent_start + n_s], dtype=np.float32),
                np.asarray(fk96[:n_s], dtype=np.float32),
                np.asarray(l500_np[:n_s], dtype=np.float32),
            ],
            axis=1,
        )
        t_dev = th.device("cpu") if world_tag == "BOTH" else dev
        tensors[wn] = {
            "mkt_g": th.from_numpy(full_240).to(dtype=th.bfloat16, device=t_dev),
            "b10_g": th.from_numpy(np.asarray(lob["bid_p"][subcent_start : subcent_start + n_s, :10], dtype=np.float32)).to(t_dev),
            "a10_g": th.from_numpy(np.asarray(lob["ask_p"][subcent_start : subcent_start + n_s, :10], dtype=np.float32)).to(t_dev),
            "bq10_g": th.from_numpy(np.asarray(lob["bid_q"][subcent_start : subcent_start + n_s, :10], dtype=np.float32)).to(t_dev),
            "aq10_g": th.from_numpy(np.asarray(lob["ask_q"][subcent_start : subcent_start + n_s, :10], dtype=np.float32)).to(t_dev),
            "sv_g": th.from_numpy(sv_np).to(t_dev),
            "bv_g": th.from_numpy(bv_np).to(t_dev),
        }
        del full_240, lob, mkt, fk96, sv_np, bv_np, ts, qm
    del l500_np
    import gc
    gc.collect()

    carrier_gpu: dict[str, th.Tensor] = {}
    calib_w = float(np.clip(float(os.environ.get("L108_CALIB_W", "0.5")), 0.0, 1.0))
    res_q.put(("READY", world_tag, th.cuda.get_device_name(0)))

    while True:
        msg = cmd_q.get()
        if msg is None or msg[0] == "STOP":
            break
        cmd = msg[0]
        if cmd == "SET_CARRIER":
            carrier_gpu = {k: v.to(dev) for k, v in msg[1].items()}
            res_q.put(("CARRIER_OK", world_tag))
        elif cmd == "EVAL":
            _, kbanks, wins, win_len, bud_tiers = msg
            cands = []
            for kb in kbanks:
                st = dict(carrier_gpu)
                st["res_amp"] = th.zeros((1, MAX_RES_BANDS_ORDER3), dtype=th.float32, device=dev)
                st["res_center"] = th.zeros((MAX_RES_BANDS_ORDER3, RES_PHI_DIM_ORDER3), dtype=th.float32, device=dev)
                st["res_q"] = th.ones((MAX_RES_BANDS_ORDER3, RES_PHI_DIM_ORDER3), dtype=th.float32, device=dev)
                st["res_du"] = th.zeros((MAX_RES_BANDS_ORDER3, EXPERT_OUT_DIM_ORDER3), dtype=th.float32, device=dev)
                st["res_p"] = th.zeros((1, MAX_RES_BANDS_ORDER3), dtype=th.float32, device=dev)
                for k_name in ("kern_alpha", "kern_p", "kern_proj", "kern_mu", "kern_u", "kern_slope", "kern_vol_mode"):
                    st[k_name] = th.from_numpy(kb[k_name]).to(dev, th.float32)
                cands.append(st)

            out_by_w = {}
            for wn, td in tensors.items():
                td_g = {tk: (tv.to(dev, non_blocking=True) if tv.device.type == "cpu" else tv) for tk, tv in td.items()}
                r_all = evaluate_order3_basket(
                    mkt_39d_all=td_g["mkt_g"], b10_all=td_g["b10_g"], a10_all=td_g["a10_g"], bq10_all=td_g["bq10_g"], aq10_all=td_g["aq10_g"],
                    sv_all=td_g["sv_g"], bv_all=td_g["bv_g"], cand_states=cands, val_windows=wins, win_len=win_len,
                    tick_sz=0.0001, device=dev, true_latency=True, pad_to_max_c=False, harsh_stress=True,
                    budget_override=bud_tiers,
                )
                if world_tag == "BOTH":
                    del td_g
                out_by_w[wn] = [
                    {
                        "ev_mix_pct": calib_w * float(rs["calib_clean_ev_pct"]) + (1.0 - calib_w) * float(rs["clean_ev_pct"]),
                        "dd_max_pct": max(float(rs["calib_dd_pct"]), float(rs["dd_pct"])),
                        "fills": float(rs["fills"]) / max(1.0, float(len(wins))),
                        "cancels": float(rs["cancels"]) / max(1.0, float(len(wins))),
                        "cnl_per_fill": float(rs.get("cnl_per_fill", 0.0)),
                        "drift_ev_pct": float(rs.get("drift_ev_pct", 0.0)),
                        "turnover_ev_pct": float(rs.get("turnover_ev_pct", 0.0)),
                        "turn_mult": float(rs.get("turn_mult", 0.0)),
                        "per_win_ev_pct": [
                            calib_w * float(c_v) + (1.0 - calib_w) * float(h_v)
                            for c_v, h_v in zip(rs.get("per_win_calib_ev_pct", []), rs.get("per_win_clean_ev_pct", []))
                        ],
                    }
                    for rs in r_all
                ]
            res_q.put(("EVAL_OK", world_tag, out_by_w))


class L105GpuPool:
    def __init__(self, subcent_start: int, carrier_cpu: dict[str, torch.Tensor], single_gpu: int = -1):
        ctx = mp.get_context("spawn")
        self.procs, self.cmd_qs, self.res_qs = [], [], []
        specs = [(single_gpu, "BOTH")] if single_gpu >= 0 else [(0, "DEC"), (1, "RAW")]
        for gid, wtag in specs:
            cq, rq = ctx.Queue(), ctx.Queue()
            p = ctx.Process(target=_l105_gpu_worker, args=(gid, wtag, subcent_start, cq, rq), daemon=True)
            p.start()
            st = rq.get(timeout=300)
            _log(f"🟢 L105 GPU Worker готов: {st[1]} на {st[2]} (Бюджеты: {L105_BUDGET_TIERS})")
            self.procs.append(p); self.cmd_qs.append(cq); self.res_qs.append(rq)
        for cq in self.cmd_qs:
            cq.put(("SET_CARRIER", {k: v.detach().cpu() for k, v in carrier_cpu.items()}))
        for rq in self.res_qs:
            rq.get(timeout=120)

    def eval_pop(
        self,
        kbanks: list[dict[str, np.ndarray]],
        wins: list[tuple[str, int, float, float]],
        win_len: int = 86400,
        bud_tiers: tuple[float, ...] | float = L105_BUDGET_TIERS,
    ) -> list[dict]:
        orig_n = len(kbanks)
        pad_kb = list(kbanks)
        if 0 < orig_n < 32:
            pad_kb = pad_kb + [pad_kb[0]] * (32 - orig_n)
        for cq in self.cmd_qs:
            cq.put(("EVAL", pad_kb, wins, win_len, bud_tiers))
        merged = {}
        for rq in self.res_qs:
            _, _, out_by_w = rq.get()
            merged.update(out_by_w)
        rd, rr = merged["DEC"][:orig_n], merged["RAW"][:orig_n]
        return [
            {
                "ev_4w_pct": 0.5 * (d["ev_mix_pct"] + r["ev_mix_pct"]),
                "ev_dec_pct": d["ev_mix_pct"],
                "ev_raw_pct": r["ev_mix_pct"],
                "dd_max_pct": max(d["dd_max_pct"], r["dd_max_pct"]),
                "dd_dec_pct": d["dd_max_pct"],
                "dd_raw_pct": r["dd_max_pct"],
                "fills": 0.5 * (d["fills"] + r["fills"]),
                "cancels": 0.5 * (d["cancels"] + r["cancels"]),
                "cnl_per_fill": 0.5 * (d["cnl_per_fill"] + r["cnl_per_fill"]),
                "drift_ev_pct": 0.5 * (d["drift_ev_pct"] + r["drift_ev_pct"]),
                "turnover_ev_pct": 0.5 * (d["turnover_ev_pct"] + r["turnover_ev_pct"]),
                "turn_mult": 0.5 * (d["turn_mult"] + r["turn_mult"]),
                "per_win_ev_pct": [0.5 * (dv + rv) for dv, rv in zip(d["per_win_ev_pct"], r["per_win_ev_pct"])],
            }
            for d, r in zip(rd, rr)
        ]

    def eval_per_block_cvar(self, kbank: dict[str, np.ndarray], val_blocks: list[dict]) -> dict:
        """Посуточный аудит всех блоков Purged Val за 1 батчевый проход GPU (использует готовый граф val_wins)!"""
        if not val_blocks:
            return {"per_block_ev": [], "min_block_ev": 0.0, "min_q_block_ev": 0.0}
        wins_v = [(b["block_id"], int(b["rel_start"]), 0.0, 0.0) for b in val_blocks]
        r0 = self.eval_pop([kbank], wins_v, win_len=86400)[0]
        per_ev = list(r0["per_win_ev_pct"])
        q_ev = [ev for ev, b in zip(per_ev, val_blocks) if b["regime"] == "Q"]
        return {
            "per_block_ev": [round(x, 4) for x in per_ev],
            "min_block_ev": float(min(per_ev)) if per_ev else 0.0,
            "min_q_block_ev": float(min(q_ev)) if q_ev else (float(min(per_ev)) if per_ev else 0.0),
        }

    def close(self) -> None:
        for cq in self.cmd_qs:
            try:
                cq.put(("STOP",))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=10)


def run_capacity_matrix_exam(
    named_kbanks: dict[str, dict[str, np.ndarray]],
    pool: L105GpuPool,
    slices: dict[str, list[tuple[str, int, float, float]]],
) -> dict:
    """Честный экзамен по всем 4 запрошенным бюджетам ($1,000 | $3,000 | $5,000 | $8,000) включая стерильный Blind OOS!"""
    names = list(named_kbanks.keys())
    kbs = [named_kbanks[nm] for nm in names]
    matrix = {}
    for bud in (1000.0, 3000.0, 5000.0, 8000.0):
        b_key = str(int(bud))
        matrix[b_key] = {}
        for sl_name, wins in slices.items():
            res = pool.eval_pop(kbs, wins, win_len=86400, bud_tiers=bud)
            matrix[b_key][sl_name] = {
                nm: {
                    "ev_pct_d": round(r["ev_4w_pct"], 3),
                    "ev_dec_pct_d": round(r["ev_dec_pct"], 3),
                    "ev_raw_pct_d": round(r["ev_raw_pct"], 3),
                    "usd_per_day": round(bud * r["ev_4w_pct"] / 100.0, 2),
                    "fills_per_day": round(r["fills"], 1),
                    "cnl_per_fill": round(r["cnl_per_fill"], 1),
                    "drift_ev_pct_d": round(r["drift_ev_pct"], 3),
                    "turnover_ev_pct_d": round(r["turnover_ev_pct"], 3),
                    "max_dd_pct": round(r["dd_max_pct"], 2),
                }
                for nm, r in zip(names, res)
            }
    return matrix


def _sliding_future_max_min(arr: np.ndarray, step_indices: np.ndarray, horizon_sec: int) -> tuple[np.ndarray, np.ndarray]:
    """Точный будущий max и min на окне [t0, t0 + horizon_sec] для массива точек step_indices."""
    n = len(step_indices)
    out_max = np.empty(n, dtype=np.float32)
    out_min = np.empty(n, dtype=np.float32)
    lim = len(arr)
    for i in range(n):
        t0 = int(step_indices[i])
        t1 = min(lim, t0 + horizon_sec)
        if t1 > t0:
            sl = arr[t0:t1]
            out_max[i] = float(np.max(sl))
            out_min[i] = float(np.min(sl))
        else:
            v = float(arr[min(t0, lim - 1)])
            out_max[i] = v
            out_min[i] = v
    return out_max, out_min


def build_l106_multihorizon_corpus(
    carrier: dict[str, torch.Tensor],
    subcent_start: int,
    train_blocks: list[dict],
    val_blocks: list[dict],
) -> tuple[dict, dict[str, np.ndarray]]:
    """
    Один раз при старте прокатывает полные 296D траектории всех блоков Train и Val (stride=10s)
    и размечает точки Train сразу на 4 горизонтах (60s, 3m, 15m, 45m) + реальном спреде стакана!
    Никакой жёсткой фиксации пула из 36 затравок — корпус хранится в RAM (~140 МБ) и позволяет
    рождать свежие остаточные затравки за ~0.15 секунды после каждого нового слота!
    """
    mkt = np.load(CACHE_DIR / "rl_hybrid_market_obs_128d.npz", mmap_mode="r")["market_obs_128d"]
    fk96 = np.load(CACHE_DIR / "rl_full_knowledge_96d.npz", mmap_mode="r")["full_knowledge_96d"]
    lob = np.load(CACHE_DIR / "rl_guard_lob_cache_600h.npz", mmap_mode="r")
    b1_sub = np.asarray(lob["bid_p"][subcent_start:, 0], dtype=np.float32)
    a1_sub = np.asarray(lob["ask_p"][subcent_start:, 0], dtype=np.float32)

    w1_mkt = carrier["w1"][:MKT_DIM_ORDER3, :].float()
    b1_tr = carrier["b1"].view(1, 384).float()
    wr1 = carrier["w_res1"].float()
    br1 = carrier["b_res1"].view(1, 128).float()
    wr2 = carrier["w_res2"].float()
    wrec = carrier["w_rec"].float()
    brec = carrier["b_rec"].view(1, 2 * MEM_DIM_ORDER3).float()

    stride = 10

    def _rollout_blocks(blocks: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z_l, blk_i_l, rel_t_l = [], [], []
        for bi_idx, b in enumerate(blocks):
            rs = int(b["rel_start"])
            raw_blk = torch.from_numpy(np.asarray(mkt[subcent_start + rs : subcent_start + rs + 86400 : stride], dtype=np.float32))
            fk_blk = np.asarray(fk96[rs : rs + len(raw_blk) * stride : stride], dtype=np.float32)
            n_t = min(len(raw_blk), len(fk_blk))
            raw_blk = raw_blk[:n_t]
            fk_blk = fk_blk[:n_t]
            zm_blk = _scale_mkt_44d(raw_blk, torch.float32)
            pre_blk = zm_blk @ w1_mkt + b1_tr

            mem = torch.zeros((1, MEM_DIM_ORDER3), dtype=torch.float32)
            mem_arr = np.zeros((n_t, MEM_DIM_ORDER3), dtype=np.float32)
            for t in range(n_t):
                pu = pre_blk[t : t + 1]
                h1 = torch.relu(pu[:, :256]) * (2.0 * torch.sigmoid(pu[:, 256:384])).repeat_interleave(2, dim=-1)
                rp = h1 @ wr1 + br1
                h2 = h1 + (torch.relu(rp[:, :64]) * (2.0 * torch.sigmoid(rp[:, 64:128]))) @ wr2
                rr = h2 @ wrec + brec
                ru = torch.tanh(rr[:, :MEM_DIM_ORDER3])
                rg1 = torch.cat(
                    [
                        torch.sigmoid(rr[:, 64:72] + 1.0), torch.sigmoid(rr[:, 72:80] + 3.8),
                        torch.sigmoid(rr[:, 80:88] + 5.2), torch.sigmoid(rr[:, 88:96] + 6.6),
                        torch.sigmoid(rr[:, 96:104] + 2.2), torch.sigmoid(rr[:, 104:112] + 4.5),
                        torch.sigmoid(rr[:, 112:120] + 7.5), torch.sigmoid(rr[:, 120:128] + 8.9),
                    ],
                    dim=-1,
                )
                rgs = torch.pow(rg1, float(stride))
                mem = rgs * mem + (1.0 - rgs) * ru
                mem_arr[t] = mem.squeeze(0).numpy()

            acct_zero = np.zeros((n_t, 8), dtype=np.float32)
            acct_zero[:, 2] = 1.0
            z_296 = np.concatenate([zm_blk.numpy(), mem_arr, acct_zero, fk_blk], axis=1).astype(np.float32)
            z_l.append(z_296)
            blk_i_l.append(np.full(n_t, bi_idx, dtype=np.int32))
            rel_t_l.append(rs + np.arange(n_t, dtype=np.int64) * stride)
        return np.concatenate(z_l, axis=0), np.concatenate(blk_i_l, axis=0), np.concatenate(rel_t_l, axis=0)

    Z_tr, blk_idx_tr, rel_t_tr = _rollout_blocks(train_blocks)
    Z_val_unlab, _, _ = _rollout_blocks(val_blocks)

    p0_bid = np.maximum(b1_sub[np.minimum(rel_t_tr, len(b1_sub) - 1)], 1e-4)
    p0_ask = np.maximum(a1_sub[np.minimum(rel_t_tr, len(a1_sub) - 1)], p0_bid)
    spread_tr = (p0_ask - p0_bid) / p0_bid

    horizons = {"60s": 60, "3m": 180, "15m": 900, "30m": 1800, "45m": 2700, "2h": 7200, "6h": 21600}
    mfe_h, mae_h = {}, {}
    for h_tag, h_sec in horizons.items():
        mx_b, mn_b = _sliding_future_max_min(b1_sub, rel_t_tr, h_sec)
        mfe_h[h_tag] = (mx_b - p0_bid) / p0_bid
        mae_h[h_tag] = (mn_b - p0_bid) / p0_bid
    # Для 60с микро-карусели также учитываем возможность закрытия об верхнюю кромку спреда Ask:
    mx_a60, _ = _sliding_future_max_min(a1_sub, rel_t_tr, 90)
    mfe_ask_90s = (mx_a60 - p0_bid) / p0_bid

    # L108: положение цены в диапазоне за прошлые 4 часа (0 = минимум, 1 = максимум) и 2-часовой тренд:
    past_start = np.maximum(rel_t_tr - 14400, 0)
    pos4h = np.zeros(len(rel_t_tr), dtype=np.float32)
    ret2h_past = np.zeros(len(rel_t_tr), dtype=np.float32)
    for i_p in range(len(rel_t_tr)):
        t1 = int(min(rel_t_tr[i_p], len(b1_sub) - 1))
        t0 = int(past_start[i_p])
        if t1 - t0 >= 60:
            sl_p = b1_sub[t0 : t1 + 1]
            lo_p, hi_p = float(sl_p.min()), float(sl_p.max())
            pos4h[i_p] = (float(b1_sub[t1]) - lo_p) / max(hi_p - lo_p, 1e-6)
            t2 = max(0, t1 - 7200)
            ret2h_past[i_p] = float(b1_sub[t1]) / max(float(b1_sub[t2]), 1e-6) - 1.0
        else:
            pos4h[i_p] = 0.5

    # L108: якоря прибыльных ручных входов пользователя (СТРОГО Train-блоки -> 0 утечки в Val/Blind):
    manual_mask = np.zeros(len(rel_t_tr), dtype=bool)
    try:
        import pandas as pd

        if MANUAL_ORDERS_CSV.exists():
            mo = pd.read_csv(MANUAL_ORDERS_CSV)
            mo = mo[(mo["side"].astype(str).str.lower() == "buy") & (mo["fut4h_max_upside_pct"] >= 2.0)]
            ts_sub_all = np.asarray(lob["ts"][subcent_start:], dtype=np.int64)
            for ts_o in pd.to_datetime(mo["ts"], utc=True):
                rel_o = int(np.searchsorted(ts_sub_all, int(ts_o.timestamp())))
                j = int(np.searchsorted(rel_t_tr, rel_o))
                for jj in (j - 1, j):
                    if 0 <= jj < len(rel_t_tr) and abs(int(rel_t_tr[jj]) - rel_o) <= 60:
                        manual_mask[max(0, jj - 3) : jj + 4] = True
    except Exception as e_mo:
        _log(f"⚠️ [ManualSwing] якоря ручных входов не загружены: {e_mo}")
    _log(f"🧷 ManualSwing: {int(manual_mask.sum())} точек Train около прибыльных ручных входов (Val/Blind исключены).")

    rng = np.random.default_rng(106001)
    idx_inv = rng.choice(len(Z_tr), size=len(Z_tr) // 2, replace=False)
    Z_inv_aug = Z_tr[idx_inv].copy()
    Z_inv_aug[:, 192] = 1.0
    Z_inv_aug[:, 193] = rng.uniform(0.08, 0.80, size=len(idx_inv)).astype(np.float32)
    Z_inv_aug[:, 194] = 1.0 - Z_inv_aug[:, 193]
    Z_inv_aug[:, 195] = rng.uniform(-0.50, 0.30, size=len(idx_inv)).astype(np.float32)
    Z_inv_aug[:, 196] = rng.uniform(0.05, 1.35, size=len(idx_inv)).astype(np.float32)

    Z_ref = np.concatenate([Z_tr[::2], Z_inv_aug[::3]], axis=0).astype(np.float32)
    half_tr = len(Z_tr) // 2
    ref_pack = {
        "Z_ref": Z_ref,
        "Z_tr_early": Z_tr[:half_tr:3].astype(np.float32),
        "Z_tr_late": Z_tr[half_tr::3].astype(np.float32),
        "Z_val_unlab": Z_val_unlab[::3].astype(np.float32),
    }

    z_mean_296 = Z_tr.mean(axis=0).astype(np.float64)
    z_std_296 = np.maximum(Z_tr.std(axis=0).astype(np.float64), 0.05)

    corpus = {
        "Z_tr": Z_tr,
        "blk_idx_tr": blk_idx_tr,
        "spread_tr": spread_tr,
        "mfe_h": mfe_h,
        "mae_h": mae_h,
        "mfe_ask_90s": mfe_ask_90s,
        "pos4h": pos4h,
        "ret2h_past": ret2h_past,
        "manual_mask": manual_mask,
        "Z_inv_aug": Z_inv_aug,
        "idx_inv": idx_inv,
        "z_mean_296": z_mean_296,
        "z_std_296": z_std_296,
    }
    return corpus, ref_pack


def compute_vacuum_weights(Z_mat: np.ndarray, kbank: dict[str, np.ndarray], active_slots: list[int]) -> np.ndarray:
    """Точная доля вакуума pi_0(z_t) при текущем ансамбле мод active_slots."""
    logits = np.full((len(Z_mat), len(active_slots)), -100.0, dtype=np.float32)
    for idx_s, s in enumerate(active_slots):
        alpha = float(kbank["kern_alpha"][0, s])
        p = float(np.clip(kbank["kern_p"][0, s], 0.25, 6.0))
        A = kbank["kern_proj"][s]
        mu = kbank["kern_mu"][s]
        diff = (Z_mat - mu[None, :]) @ A.T
        d2 = np.sum(diff * diff, axis=1)
        logits[:, idx_s] = np.clip(alpha - 0.5 * np.power(np.maximum(d2, 1e-8), p), -50.0, 50.0)
    mx = np.max(logits, axis=1, keepdims=True)
    ex = np.exp(logits - mx)
    pi = ex / np.sum(ex, axis=1, keepdims=True)
    # Слот #00 всегда первый в active_slots
    return pi[:, 0].astype(np.float64)


def compute_strat_vacuum_weights(Z: np.ndarray, kb: dict[str, np.ndarray], strat_slots: list[int]) -> np.ndarray:
    """Точный вес нейтрального стратегического вакуума pi_vac(z) в независимом симплексе #24..#31 (ell_vac = 0.0)."""
    if not strat_slots:
        return np.ones(len(Z), dtype=np.float32)
    n = len(Z)
    logits = np.zeros((n, 1 + len(strat_slots)), dtype=np.float64)
    for idx_m, s in enumerate(strat_slots):
        al = float(kb["kern_alpha"][0, s])
        pw = float(kb["kern_p"][0, s])
        proj = kb["kern_proj"][s].astype(np.float64)
        mu = kb["kern_mu"][s].astype(np.float64)
        diff = (Z.astype(np.float64) - mu[None, :]) @ proj.T
        d2 = np.sum(diff * diff, axis=1)
        logits[:, 1 + idx_m] = al - 0.5 * np.power(d2 + 1e-6, pw)
    mx = np.max(logits, axis=1, keepdims=True)
    ex = np.exp(np.clip(logits - mx, -60.0, 0.0))
    return (ex[:, 0] / np.sum(ex, axis=1)).astype(np.float32)


def build_strategic_l110_seed(
    attempt_idx: int,
    corpus: dict,
    cur_kb: dict[str, np.ndarray],
    strat_slots: list[int],
    tried_centers: list[np.ndarray],
) -> dict | None:
    """
    Генерирует остаточную стратегическую затравку в 296D (медленные каналы 80..191 + весь 6-биржевой fk96 200..295,
    БЕЗ заглядывания в acct_8d/avg_entry!) для одного из 4 семейств якоря P*(t):
      0) AnchorDip_Reversion_2h : дно 4ч диапазона с отскоком -> delta* > 0, высокая conf;
      1) AnchorPeak_MeanRev_2h  : перегретый пик диапазона -> delta* < 0 (сбор Ask без погони вверх);
      2) Waterfall_LowConf_6h   : безоткатный слив 2h/6h -> delta* < 0, drift < 0, conf -> low (сжатие C(t) и расширение W);
      3) TrendRide_Up_6h        : структурный импульс вверх -> delta* > 0, drift > 0, высокая conf.
    """
    families = (
        "AnchorDip_Reversion_2h",
        "AnchorPeak_MeanRev_2h",
        "Waterfall_LowConf_6h",
        "TrendRide_Up_6h",
    )
    family = families[attempt_idx % len(families)]
    Z_tr = corpus["Z_tr"]
    mfe = corpus["mfe_h"]
    mae = corpus["mae_h"]
    pos4h = corpus["pos4h"]
    r2p = corpus["ret2h_past"]
    z_mean = corpus["z_mean_296"]
    z_std = corpus["z_std_296"]
    cols = np.concatenate([np.arange(80, 192), np.arange(200, 296)])

    X_all = (Z_tr[:, cols].astype(np.float64) - z_mean[None, cols]) / z_std[None, cols]
    pi0_str = compute_strat_vacuum_weights(Z_tr, cur_kb, strat_slots)
    repel = np.ones(len(Z_tr), dtype=np.float32)
    if tried_centers:
        for c_vec in tried_centers[-16:]:
            d2_c = np.mean((X_all - c_vec[None, :]) ** 2, axis=1)
            repel *= (1.0 - 0.90 * np.exp(-0.5 * d2_c / 0.50)).astype(np.float32)

    u0 = np.zeros(64, dtype=np.float32)
    if family == "AnchorDip_Reversion_2h":
        pos_mask = (pos4h < 0.38) & (mfe["2h"] > 0.014) & (mae["2h"] > -0.015)
        neg_mask = (mae["2h"] < -0.024) | (pos4h > 0.72)
        edge_sc = np.maximum(0.0, mfe["2h"] + 0.80 * mae["2h"])
        u0[0], u0[1], u0[2], u0[3] = 0.22, -0.85, 0.20, 1.10
    elif family == "AnchorPeak_MeanRev_2h":
        pos_mask = (pos4h > 0.65) & (mae["2h"] < -0.012) & (mfe["2h"] < 0.010)
        neg_mask = (pos4h < 0.35) | (mfe["2h"] > 0.022)
        edge_sc = np.abs(np.minimum(0.0, mae["2h"]))
        u0[0], u0[1], u0[2], u0[3] = -0.22, -0.75, -0.15, 0.95
    elif family == "Waterfall_LowConf_6h":
        pos_mask = ((mae["2h"] < -0.020) & (mfe["2h"] < 0.006)) | ((mae["6h"] < -0.035) & (mfe["6h"] < 0.010))
        neg_mask = (mfe["2h"] > 0.015) & (mae["2h"] > -0.010)
        edge_sc = np.abs(np.minimum(0.0, mae["2h"])) + 0.5 * np.abs(np.minimum(0.0, mae["6h"]))
        u0[0], u0[1], u0[2], u0[3] = -0.35, 0.65, -0.55, -2.40
    else:  # TrendRide_Up_6h
        pos_mask = (r2p > 0.014) & (pos4h > 0.52) & (mfe["6h"] > 0.020) & (mae["2h"] > -0.012)
        neg_mask = (mae["2h"] < -0.020) | ((r2p > 0.014) & (mfe["6h"] < 0.005))
        edge_sc = np.maximum(0.0, mfe["6h"] + 1.00 * mae["2h"])
        u0[0], u0[1], u0[2], u0[3] = 0.28, -0.60, 0.45, 1.05

    w_pos = pos_mask.astype(np.float32) * (0.25 + 0.75 * pi0_str) * repel * (0.003 + edge_sc)
    pos_idx = np.where(w_pos > 1e-6)[0]
    if len(pos_idx) < 45:
        return None
    top_k = min(len(pos_idx), max(80, int(0.30 * len(pos_idx))))
    sel_pos = pos_idx[np.argsort(-w_pos[pos_idx])[:top_k]]
    neg_idx = np.where(neg_mask)[0]
    if len(neg_idx) < 80:
        neg_idx = np.where(~pos_mask)[0]

    X_neg = X_all[neg_idx[::max(1, len(neg_idx) // 5000)]]
    A_sub, mu_sub = _fit_rayleigh_subspace(
        X_all[sel_pos], X_neg, X_all[::4], w_pos[sel_pos].astype(np.float64), q_frac=0.06, target_d2=3.2
    )
    A_full = np.zeros((KERN_RANK_ORDER3, KERN_STATE_DIM_ORDER3), dtype=np.float32)
    mu_full = np.zeros(KERN_STATE_DIM_ORDER3, dtype=np.float32)
    A_full[:, cols] = A_sub.astype(np.float32) / z_std[None, cols].astype(np.float32)
    mu_full[cols] = (mu_sub.astype(np.float64) * z_std[cols] + z_mean[cols]).astype(np.float32)
    for col_z in SUNK_COST_Z_COLS:
        A_full[:, col_z] = 0.0
        mu_full[col_z] = 0.0

    tried_centers.append(mu_sub.astype(np.float32))

    # Активные блоки Train, где эта стратегическая мода реально включается:
    prof_tr = mode_gate_profile(Z_tr, 2.25, 1.25, A_full, mu_full)
    n_tr_b = int(corpus["blk_idx_tr"].max()) + 1 if len(corpus["blk_idx_tr"]) else 0
    blk_scores = []
    for bi in range(n_tr_b):
        m_b = corpus["blk_idx_tr"] == bi
        if np.any(m_b):
            blk_scores.append((float(np.mean(prof_tr[m_b] > 0.18)), bi))
    blk_scores.sort(key=lambda x: -x[0])
    active_blk_ids = [bi for _, bi in blk_scores[:4]]

    return {
        "family": family,
        "alpha": 2.25,
        "p": 1.25,
        "A": A_full,
        "mu": mu_full,
        "u": u0,
        "active_blk_ids": active_blk_ids,
    }


def _normalize_weights_order3(state: dict, dtype: torch.dtype) -> dict:
    out = {}
    w1_f = state["w1"].float()
    w1_mkt = w1_f[..., :MKT_DIM_ORDER3, :].clone()
    w1_ag = w1_f[..., MKT_DIM_ORDER3:, :]

    # Блок 3 L70..L78: Раздельная поблочная нормировка 7 групп рынка (94D Signal Stack v6 с Order-2.5 + 5m..30m Structure/CVD):
    if MKT_DIM_ORDER3 >= 96:
        grp_specs = (
            ([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 40, 41, 42, 43, 56, 57, 58, 59, 66, 67, 68, 69, 70, 71], 5.8),
            ([29, 30, 31, 32, 33, 44, 45, 46, 47, 48, 49], 6.8),
            ([34, 35, 36, 37, 38, 39, 50, 51, 52, 53, 54, 55], 7.8),
            ([60, 61, 62, 63, 64, 65], 8.2),
            ([72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83], 8.0),
            ([84, 85, 86, 87], 7.5),
            ([88, 89, 90, 91, 92, 93, 94, 95], 7.8),
        )
        w1_mkt_norm = w1_mkt.clone()
        for idxs_g, mult_g in grp_specs:
            sub_g = w1_mkt[..., idxs_g, :]
            cap_g = mult_g * math.sqrt(float(len(idxs_g)))
            nb_g = torch.linalg.vector_norm(sub_g, dim=(-2, -1), keepdim=True).clamp(min=1e-6)
            w1_mkt_norm[..., idxs_g, :] = sub_g * torch.clamp(cap_g / nb_g, max=1.0)
    elif MKT_DIM_ORDER3 >= 94:
        grp_specs = (
            ([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 40, 41, 42, 43, 56, 57, 58, 59, 66, 67, 68, 69, 70, 71], 5.8),
            ([29, 30, 31, 32, 33, 44, 45, 46, 47, 48, 49], 6.8),
            ([34, 35, 36, 37, 38, 39, 50, 51, 52, 53, 54, 55], 7.8),
            ([60, 61, 62, 63, 64, 65], 8.2),
            ([72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83], 8.0),
            ([84, 85, 86, 87], 7.5),
            ([88, 89, 90, 91, 92, 93], 7.8),
        )
        w1_mkt_norm = w1_mkt.clone()
        for idxs_g, mult_g in grp_specs:
            sub_g = w1_mkt[..., idxs_g, :]
            cap_g = mult_g * math.sqrt(float(len(idxs_g)))
            nb_g = torch.linalg.vector_norm(sub_g, dim=(-2, -1), keepdim=True).clamp(min=1e-6)
            w1_mkt_norm[..., idxs_g, :] = sub_g * torch.clamp(cap_g / nb_g, max=1.0)
    elif MKT_DIM_ORDER3 >= 88:
        grp_specs = (
            ([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 40, 41, 42, 43, 56, 57, 58, 59, 66, 67, 68, 69, 70, 71], 5.8),
            ([29, 30, 31, 32, 33, 44, 45, 46, 47, 48, 49], 6.8),
            ([34, 35, 36, 37, 38, 39, 50, 51, 52, 53, 54, 55], 7.8),
            ([60, 61, 62, 63, 64, 65], 8.2),
            ([72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83], 8.0),
            ([84, 85, 86, 87], 7.5),
        )
        w1_mkt_norm = w1_mkt.clone()
        for idxs_g, mult_g in grp_specs:
            sub_g = w1_mkt[..., idxs_g, :]
            cap_g = mult_g * math.sqrt(float(len(idxs_g)))
            nb_g = torch.linalg.vector_norm(sub_g, dim=(-2, -1), keepdim=True).clamp(min=1e-6)
            w1_mkt_norm[..., idxs_g, :] = sub_g * torch.clamp(cap_g / nb_g, max=1.0)
    elif MKT_DIM_ORDER3 >= 84:
        grp_specs = (
            ([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 40, 41, 42, 43, 56, 57, 58, 59, 66, 67, 68, 69, 70, 71], 5.8),
            ([29, 30, 31, 32, 33, 44, 45, 46, 47, 48, 49], 6.8),
            ([34, 35, 36, 37, 38, 39, 50, 51, 52, 53, 54, 55], 7.8),
            ([60, 61, 62, 63, 64, 65], 8.2),
            ([72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83], 8.0),
        )
        w1_mkt_norm = w1_mkt.clone()
        for idxs_g, mult_g in grp_specs:
            sub_g = w1_mkt[..., idxs_g, :]
            cap_g = mult_g * math.sqrt(float(len(idxs_g)))
            nb_g = torch.linalg.vector_norm(sub_g, dim=(-2, -1), keepdim=True).clamp(min=1e-6)
            w1_mkt_norm[..., idxs_g, :] = sub_g * torch.clamp(cap_g / nb_g, max=1.0)
    elif MKT_DIM_ORDER3 >= 72:
        grp_specs = (
            ([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 40, 41, 42, 43, 56, 57, 58, 59, 66, 67, 68, 69, 70, 71], 5.8),
            ([29, 30, 31, 32, 33, 44, 45, 46, 47, 48, 49], 6.8),
            ([34, 35, 36, 37, 38, 39, 50, 51, 52, 53, 54, 55], 7.8),
            ([60, 61, 62, 63, 64, 65], 8.2),
        )
        w1_mkt_norm = w1_mkt.clone()
        for idxs_g, mult_g in grp_specs:
            sub_g = w1_mkt[..., idxs_g, :]
            cap_g = mult_g * math.sqrt(float(len(idxs_g)))
            nb_g = torch.linalg.vector_norm(sub_g, dim=(-2, -1), keepdim=True).clamp(min=1e-6)
            w1_mkt_norm[..., idxs_g, :] = sub_g * torch.clamp(cap_g / nb_g, max=1.0)
    else:
        cap_mkt = 6.5 * math.sqrt(float(MKT_DIM_ORDER3))
        nb_mkt = torch.linalg.vector_norm(w1_mkt, dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        w1_mkt_norm = w1_mkt * torch.clamp(cap_mkt / nb_mkt, max=1.0)

    cap_ag = 6.5 * math.sqrt(float(AG_DIM_ORDER3))
    nb_ag = torch.linalg.vector_norm(w1_ag, dim=(-2, -1), keepdim=True).clamp(min=1e-6)
    w1_ag_norm = w1_ag * torch.clamp(cap_ag / nb_ag, max=1.0)

    out["w1"] = torch.cat([w1_mkt_norm, w1_ag_norm], dim=-2).to(dtype)
    out["b1"] = torch.clamp(state["b1"].float(), -2.2, 2.2).to(dtype)

    w2m_f = state["w2_moe"].float()
    w2m_parts = []
    for k_i in range(K_MODES_ORDER3):
        s_k, e_k = k_i * EXPERT_OUT_DIM_ORDER3, (k_i + 1) * EXPERT_OUT_DIM_ORDER3
        wk = w2m_f[..., s_k:e_k]
        nk = torch.linalg.vector_norm(wk, dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        w2m_parts.append(wk * torch.clamp(64.0 / nk, max=1.0))
    out["w2_moe"] = torch.cat(w2m_parts, dim=-1).to(dtype)
    out["b2_moe"] = torch.clamp(state["b2_moe"].float(), -12.0, 8.5).to(dtype)

    if "w_moe_up" in state:
        wmup_f = state["w_moe_up"].float().view(*state["w_moe_up"].shape[:-2], 256, K_MODES_ORDER3, 2 * MOE_MLP_H_ORDER3)
        n_mup = torch.linalg.vector_norm(wmup_f, dim=(-3, -1), keepdim=True).clamp(min=1e-6)
        out["w_moe_up"] = (wmup_f * torch.clamp(38.0 / n_mup, max=1.0)).reshape(*state["w_moe_up"].shape[:-2], 256, MOE_MLP_UP_DIM_ORDER3).to(dtype)
        out["b_moe_up"] = torch.clamp(state["b_moe_up"].float(), -2.8, 2.8).to(dtype)
        wmdn_f = state["w_moe_dn"].float().view(*state["w_moe_dn"].shape[:-3], K_MODES_ORDER3, MOE_MLP_H_ORDER3, EXPERT_OUT_DIM_ORDER3)
        n_mdn = torch.linalg.vector_norm(wmdn_f, dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        out["w_moe_dn"] = (wmdn_f * torch.clamp(24.0 / n_mdn, max=1.0)).to(dtype)

    # Раздельная нормировка прямого роутера w_gate1 (386D -> 128):
    wg1_f = state["w_gate1"].float()
    if wg1_f.shape[-2] >= 368:
        r_tot = wg1_f.shape[-2]
        mem_end = 272 + MEM_DIM_ORDER3
        wg1_base = wg1_f[..., :mem_end, :]
        wg1_wave_ext = wg1_f[..., mem_end : r_tot - 8, :]
        wg1_rec_m = wg1_f[..., r_tot - 8 : r_tot, :]
        nb_gb = torch.linalg.vector_norm(wg1_base, dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        nb_gw = torch.linalg.vector_norm(wg1_wave_ext, dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        nb_gr = torch.linalg.vector_norm(wg1_rec_m, dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        out["w_gate1"] = torch.cat(
            [
                wg1_base * torch.clamp(34.0 / nb_gb, max=1.0),
                wg1_wave_ext * torch.clamp(18.0 / nb_gw, max=1.0),
                wg1_rec_m * torch.clamp(8.5 / nb_gr, max=1.0),
            ],
            dim=-2,
        ).to(dtype)
    elif wg1_f.shape[-2] >= 362:
        wg1_base = wg1_f[..., :336, :]
        wg1_wave_ext = wg1_f[..., 336:354, :]
        wg1_rec_m = wg1_f[..., 354:362, :]
        nb_gb = torch.linalg.vector_norm(wg1_base, dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        nb_gw = torch.linalg.vector_norm(wg1_wave_ext, dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        nb_gr = torch.linalg.vector_norm(wg1_rec_m, dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        out["w_gate1"] = torch.cat(
            [
                wg1_base * torch.clamp(32.0 / nb_gb, max=1.0),
                wg1_wave_ext * torch.clamp(15.5 / nb_gw, max=1.0),
                wg1_rec_m * torch.clamp(8.5 / nb_gr, max=1.0),
            ],
            dim=-2,
        ).to(dtype)
    elif wg1_f.shape[-2] >= 358:
        wg1_base = wg1_f[..., :336, :]
        wg1_wave_ext = wg1_f[..., 336:350, :]
        wg1_rec_m = wg1_f[..., 350:358, :]
        nb_gb = torch.linalg.vector_norm(wg1_base, dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        nb_gw = torch.linalg.vector_norm(wg1_wave_ext, dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        nb_gr = torch.linalg.vector_norm(wg1_rec_m, dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        out["w_gate1"] = torch.cat(
            [
                wg1_base * torch.clamp(32.0 / nb_gb, max=1.0),
                wg1_wave_ext * torch.clamp(14.0 / nb_gw, max=1.0),
                wg1_rec_m * torch.clamp(8.5 / nb_gr, max=1.0),
            ],
            dim=-2,
        ).to(dtype)
    else:
        nw_g1 = torch.linalg.vector_norm(wg1_f, dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        out["w_gate1"] = (wg1_f * torch.clamp(30.0 / nw_g1, max=1.0)).to(dtype)

    if "w_gate_res1" in state:
        for k_gr, cap_gr in (("w_gate_res1", 26.0), ("w_gate_res2", 20.0)):
            wf_gr = state[k_gr].float()
            nw_gr = torch.linalg.vector_norm(wf_gr, dim=(-2, -1), keepdim=True).clamp(min=1e-6)
            out[k_gr] = (wf_gr * torch.clamp(cap_gr / nw_gr, max=1.0)).to(dtype)
        out["b_gate_res"] = torch.clamp(state["b_gate_res"].float(), -2.5, 2.5).to(dtype)

    for k, cap in (
        ("w_res1", 65.0),
        ("w_res2", 40.0),
        ("w_gate2", 18.0),
        ("w_rec", 42.0),
        ("w_mem2h", 20.0),
        ("w_reg1", 26.0),
        ("w_reg_res1", 24.0),
        ("w_reg_res2", 18.0),
        ("w_reg2", 14.0),
    ):
        wf = state[k].float()
        nw = torch.linalg.vector_norm(wf, dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        out[k] = (wf * torch.clamp(cap / nw, max=1.0)).to(dtype)

    out["b_res1"] = torch.clamp(state["b_res1"].float(), -2.0, 2.0).to(dtype)
    out["b_gate1"] = torch.clamp(state["b_gate1"].float(), -2.5, 2.5).to(dtype)
    bg2_f = state["b_gate2"].float()
    if bg2_f.shape[-1] >= 2 * K_MODES_ORDER3:
        out["b_gate2"] = torch.cat(
            [
                torch.clamp(bg2_f[..., :K_MODES_ORDER3], -15.0, 15.0),
                torch.clamp(bg2_f[..., K_MODES_ORDER3:], -6.0, 6.0),
            ],
            dim=-1,
        ).to(dtype)
    else:
        out["b_gate2"] = torch.clamp(bg2_f, -15.0, 15.0).to(dtype)
    out["b_rec"] = torch.clamp(state["b_rec"].float(), -2.5, 2.5).to(dtype)
    out["b_reg1_b"] = torch.clamp(state["b_reg1_b"].float(), -3.0, 3.0).to(dtype)
    out["b_reg1_a"] = torch.clamp(state["b_reg1_a"].float(), -3.0, 3.0).to(dtype)
    out["b_reg_res"] = torch.clamp(state["b_reg_res"].float(), -2.5, 2.5).to(dtype)
    out["b_reg2_b"] = torch.clamp(state["b_reg2_b"].float(), -6.0, 3.0).to(dtype)
    out["b_reg2_a"] = torch.clamp(state["b_reg2_a"].float(), -6.0, 3.0).to(dtype)
    return out


class MultimodalMoEPolicyOrder3:
    PARAM_KEYS = (
        "w1", "b1", "w_res1", "b_res1", "w_res2",
        "w2_moe", "b2_moe",
        "w_moe_up", "b_moe_up", "w_moe_dn",
        "w_gate1", "b_gate1",
        "w_gate_res1", "b_gate_res", "w_gate_res2",
        "w_gate2", "b_gate2",
        "w_rec", "b_rec", "w_mem2h",
        "w_reg1", "b_reg1_b", "b_reg1_a",
        "w_reg_res1", "b_reg_res", "w_reg_res2",
        "w_reg2", "b_reg2_b", "b_reg2_a",
    )

    def __init__(self, n_groups: int = 256, n_budgets: int = 6, device: torch.device = torch.device("cuda:0")):
        self.n_groups = n_groups
        self.n_budgets = n_budgets
        self.pop_size = n_groups * n_budgets
        self.device = device
        self.dtype = torch.float32

        self.w1 = torch.empty((n_groups, TOTAL_DIM_ORDER3, 384), dtype=self.dtype, device=device)
        self.b1 = torch.empty((n_groups, 1, 384), dtype=self.dtype, device=device)
        self.w_res1 = torch.empty((n_groups, 256, 128), dtype=self.dtype, device=device)
        self.b_res1 = torch.empty((n_groups, 1, 128), dtype=self.dtype, device=device)
        self.w_res2 = torch.empty((n_groups, 64, 256), dtype=self.dtype, device=device)

        self.w2_moe = torch.empty((n_groups, 256, MOE_OUT_DIM_ORDER3), dtype=self.dtype, device=device)
        self.b2_moe = torch.empty((n_groups, 1, MOE_OUT_DIM_ORDER3), dtype=self.dtype, device=device)
        self.w_moe_up = torch.empty((n_groups, 256, MOE_MLP_UP_DIM_ORDER3), dtype=self.dtype, device=device)
        self.b_moe_up = torch.empty((n_groups, 1, MOE_MLP_UP_DIM_ORDER3), dtype=self.dtype, device=device)
        self.w_moe_dn = torch.empty((n_groups, K_MODES_ORDER3, MOE_MLP_H_ORDER3, EXPERT_OUT_DIM_ORDER3), dtype=self.dtype, device=device)

        self.w_gate1 = torch.empty((n_groups, ROUTER_IN_DIM_ORDER3, ROUTER_H_DIM_ORDER3), dtype=self.dtype, device=device)
        self.b_gate1 = torch.empty((n_groups, 1, ROUTER_H_DIM_ORDER3), dtype=self.dtype, device=device)
        self.w_gate_res1 = torch.empty((n_groups, ROUTER_H_DIM_ORDER3, 2 * ROUTER_RES_H_ORDER3), dtype=self.dtype, device=device)
        self.b_gate_res = torch.empty((n_groups, 1, 2 * ROUTER_RES_H_ORDER3), dtype=self.dtype, device=device)
        self.w_gate_res2 = torch.empty((n_groups, ROUTER_RES_H_ORDER3, ROUTER_H_DIM_ORDER3), dtype=self.dtype, device=device)
        self.w_gate2 = torch.empty((n_groups, ROUTER_H_DIM_ORDER3, ROUTER_OUT_DIM_ORDER3), dtype=self.dtype, device=device)
        self.b_gate2 = torch.empty((n_groups, 1, ROUTER_OUT_DIM_ORDER3), dtype=self.dtype, device=device)

        self.w_rec = torch.empty((n_groups, 256, 2 * MEM_DIM_ORDER3), dtype=self.dtype, device=device)
        self.b_rec = torch.empty((n_groups, 1, 2 * MEM_DIM_ORDER3), dtype=self.dtype, device=device)
        self.w_mem2h = torch.empty((n_groups, MEM_DIM_ORDER3, 256), dtype=self.dtype, device=device)

        self.w_reg1 = torch.empty((n_groups, REG_IN_DIM_ORDER3, REG_H_DIM_ORDER3), dtype=self.dtype, device=device)
        self.b_reg1_b = torch.empty((n_groups, 1, REG_H_DIM_ORDER3), dtype=self.dtype, device=device)
        self.b_reg1_a = torch.empty((n_groups, 1, REG_H_DIM_ORDER3), dtype=self.dtype, device=device)
        self.w_reg_res1 = torch.empty((n_groups, REG_H_DIM_ORDER3, 64), dtype=self.dtype, device=device)
        self.b_reg_res = torch.empty((n_groups, 1, 64), dtype=self.dtype, device=device)
        self.w_reg_res2 = torch.empty((n_groups, 32, REG_H_DIM_ORDER3), dtype=self.dtype, device=device)
        self.w_reg2 = torch.empty((n_groups, REG_H_DIM_ORDER3, 2), dtype=self.dtype, device=device)
        self.b_reg2_b = torch.empty((n_groups, 1, 2), dtype=self.dtype, device=device)
        self.b_reg2_a = torch.empty((n_groups, 1, 2), dtype=self.dtype, device=device)

        # Кольца радиусов: 30% Fine (0.50x), 40% Core (1.00x), 30% Bold (1.85x)
        half = max(1, (self.n_groups - 2) // 2)
        n_fine = max(1, int(round(0.30 * half)))
        n_bold = max(1, int(round(0.30 * half)))
        n_core = max(0, half - n_fine - n_bold)
        rings = [0.50] * n_fine + [1.00] * n_core + [1.85] * n_bold
        self.ring_mult_half = torch.tensor(rings[:half], dtype=torch.float32, device=device)

        # 🧠 True Diagonal Adam-ES Moments (m_t, v_t) — без искажения антитетической симметрии +eps / -eps!
        self.momentum = {k: torch.zeros_like(self.__dict__[k][0]) for k in self.PARAM_KEYS}
        self.adam_m = {k: torch.zeros_like(self.__dict__[k][0], dtype=torch.float32) for k in self.PARAM_KEYS}
        self.adam_v = {k: torch.zeros_like(self.__dict__[k][0], dtype=torch.float32) for k in self.PARAM_KEYS}
        self.adam_t = 0
        self.has_momentum = False

    def update_momentum(self, prev_state: dict, new_state: dict, beta: float = 0.80) -> None:
        """Обновление вектора импульса вдоль градиента успеха для ускорения сходимости."""
        for k in self.PARAM_KEYS:
            if k not in prev_state or k not in new_state:
                continue
            if prev_state[k].shape != new_state[k].shape:
                continue
            diff = (new_state[k].to(device=self.device, dtype=self.dtype) - prev_state[k].to(device=self.device, dtype=self.dtype))
            norm = torch.linalg.norm(diff.float()).clamp(min=1e-6)
            diff_cl = diff * torch.clamp(0.20 / norm, max=1.0)
            if not self.has_momentum:
                self.momentum[k] = diff_cl
            else:
                self.momentum[k] = (beta * self.momentum[k].float() + (1.0 - beta) * diff_cl.float()).to(self.dtype)
        self.has_momentum = True

    def load_initial_champion(self, ck_path: Path) -> dict:
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        is_order3 = str(ck.get("arch_version", "")).startswith("order3")

        if (
            is_order3
            and ck["w1"].shape[0] == TOTAL_DIM_ORDER3
            and ck["w_gate1"].shape == (ROUTER_IN_DIM_ORDER3, ROUTER_H_DIM_ORDER3)
            and ck["w_reg1"].shape == (REG_IN_DIM_ORDER3, REG_H_DIM_ORDER3)
            and ck["b2_moe"].numel() == MOE_OUT_DIM_ORDER3
            and ck["b_rec"].numel() == 2 * MEM_DIM_ORDER3
            and ck["b_gate2"].numel() == ROUTER_OUT_DIM_ORDER3
            and "w_mem2h" in ck
            and "w_reg_res1" in ck
            and "w_moe_up" in ck
            and "w_gate_res1" in ck
        ):
            state = {k: ck[k].to(dtype=self.dtype, device=self.device) for k in self.PARAM_KEYS}
        else:
            # Хирургический Function-Preserving Net2Net перенос v1 -> Order-3 v2 (0.00e+00 потерь на старте!):
            gen = torch.Generator().manual_seed(20261186)
            w1_mkt = torch.zeros((MKT_DIM_ORDER3, 384), dtype=torch.float32)
            b1_vec = ck["b1"].view(1, 384).float().clone()
            if is_order3:
                old_mkt_d = max(0, min(MKT_DIM_ORDER3, int(ck["w1"].shape[0]) - AG_DIM_ORDER3))
                if old_mkt_d > 0:
                    w1_mkt[:old_mkt_d, :] = ck["w1"][:old_mkt_d, :].float()
                w1_ag = ck["w1"][ck["w1"].shape[0] - AG_DIM_ORDER3 :, :].float().clone()
                if old_mkt_d < 84 and old_mkt_d >= 72:
                    # Деликатная тёплая распайка 12 новых каналов [72..83] без сдвига рабочих порогов h1:
                    bull_dir = 0.35 * w1_mkt[38] + 0.35 * w1_mkt[39] + 0.30 * w1_mkt[61]
                    crash_dir = 0.45 * w1_mkt[31] + 0.30 * w1_mkt[30] + 0.25 * w1_mkt[65]
                    exec_dir = 0.55 * w1_mkt[48] + 0.45 * w1_mkt[46]
                    for c_b, g_b in ((72, 0.04), (73, 0.05), (74, 0.05), (75, 0.06), (78, 0.04)):
                        w1_mkt[c_b] = g_b * bull_dir
                    for c_r, g_r in ((79, 0.05), (80, 0.06), (81, 0.07)):
                        w1_mkt[c_r] = g_r * crash_dir
                    w1_mkt[82] = 0.04 * exec_dir
                    w1_mkt[83] = 0.05 * exec_dir
                if old_mkt_d < 88 and MKT_DIM_ORDER3 >= 88 and old_mkt_d >= 72:
                    # Тёплая распайка Order-2.5 [84..87]: penny_jump [84,85] -> frontrun_dir [47], buy_trap [86] -> crash_dir, sell_regret [87] -> bull_dir!
                    bull_dir88 = 0.35 * w1_mkt[38] + 0.35 * w1_mkt[39] + 0.30 * w1_mkt[61]
                    crash_dir88 = 0.45 * w1_mkt[31] + 0.30 * w1_mkt[30] + 0.25 * w1_mkt[65]
                    fr_dir88 = 0.65 * w1_mkt[47] + 0.35 * w1_mkt[44]
                    w1_mkt[84] = 0.05 * fr_dir88
                    w1_mkt[85] = 0.07 * fr_dir88
                    w1_mkt[86] = 0.09 * crash_dir88
                    w1_mkt[87] = 0.08 * bull_dir88
                if old_mkt_d < 94 and MKT_DIM_ORDER3 >= 94 and old_mkt_d >= 88:
                    # L78 Тёплая распайка 5m..30m Structure & Tape CVD [88..93]: ret_30m/twap_dev/CVD -> bull_dir, lower_highs [90] -> crash_dir!
                    bull_dir94 = 0.40 * w1_mkt[61] + 0.30 * w1_mkt[62] + 0.30 * w1_mkt[87]
                    crash_dir94 = 0.45 * w1_mkt[31] + 0.30 * w1_mkt[65] + 0.25 * w1_mkt[86]
                    w1_mkt[88] = 0.06 * bull_dir94
                    w1_mkt[89] = 0.07 * bull_dir94
                    w1_mkt[90] = 0.09 * crash_dir94
                    w1_mkt[91] = 0.05 * bull_dir94
                    w1_mkt[92] = 0.07 * bull_dir94
                    w1_mkt[93] = 0.06 * bull_dir94
                if old_mkt_d < 96 and MKT_DIM_ORDER3 >= 96 and old_mkt_d >= 94:
                    # L80 Net2Net нулевой старт 2h Exhaustion/Capitulation [94..95] (0.00e+00 паритет на старте!):
                    w1_mkt[94:96] = 0.0
                if old_mkt_d < 112 and MKT_DIM_ORDER3 >= 112 and old_mkt_d >= 96:
                    # L93 Net2Net нулевой старт Signal Stack v8 [96..111] (0.00e+00 паритет на старте!):
                    w1_mkt[96:112] = 0.0
            else:
                w1_ag = ck["w1"][370:, :].float().clone()
            w1_full = torch.cat([w1_mkt, w1_ag], dim=0)

            wg1_old = ck["w_gate1"].float()
            bg1_old = ck["b_gate1"].float().view(1, -1)
            wg1_new = torch.zeros((ROUTER_IN_DIM_ORDER3, ROUTER_H_DIM_ORDER3), dtype=torch.float32)
            wg1_new[:, min(wg1_old.shape[1], ROUTER_H_DIM_ORDER3) :] = torch.randn((ROUTER_IN_DIM_ORDER3, max(0, ROUTER_H_DIM_ORDER3 - wg1_old.shape[1])), generator=gen) * 0.012
            bg1_new = torch.zeros((1, ROUTER_H_DIM_ORDER3), dtype=torch.float32)
            old_rin, old_rh = wg1_old.shape
            ch_r = min(old_rh, ROUTER_H_DIM_ORDER3)
            bg1_new[:, :ch_r] = bg1_old[:, :ch_r]
            if old_rin == 386 and ROUTER_IN_DIM_ORDER3 == 402:
                wg1_new[:378, :ch_r] = wg1_old[:378, :ch_r]
                wg1_new[394:402, :ch_r] = wg1_old[378:386, :ch_r]
            elif old_rin == 370 and ROUTER_IN_DIM_ORDER3 == 386:
                wg1_new[:320, :ch_r] = wg1_old[:320, :ch_r]
                wg1_new[336:386, :ch_r] = wg1_old[320:370, :ch_r]
            elif old_rin == 368 and ROUTER_IN_DIM_ORDER3 == 386:
                wg1_new[:320, :ch_r] = wg1_old[:320, :ch_r]
                wg1_new[336:376, :ch_r] = wg1_old[320:360, :ch_r]
                wg1_new[378:386, :ch_r] = wg1_old[360:368, :ch_r]
            elif old_rin == 368 and ROUTER_IN_DIM_ORDER3 == 370:
                wg1_new[:360, :ch_r] = wg1_old[:360, :ch_r]
                wg1_new[362:370, :ch_r] = wg1_old[360:368, :ch_r]
            elif old_rin == 362 and ROUTER_IN_DIM_ORDER3 >= 368:
                wg1_new[:354, :ch_r] = wg1_old[:354, :ch_r]
                wg1_new[ROUTER_IN_DIM_ORDER3 - 8 : ROUTER_IN_DIM_ORDER3, :ch_r] = wg1_old[354:362, :ch_r]
                bull_rg94 = 0.50 * wg1_old[337, :ch_r] + 0.50 * wg1_old[353, :ch_r]
                crash_rg94 = 0.50 * wg1_old[329, :ch_r] + 0.50 * wg1_old[352, :ch_r]
                wg1_new[354, :ch_r] = 0.05 * bull_rg94
                wg1_new[355, :ch_r] = 0.06 * bull_rg94
                wg1_new[356, :ch_r] = 0.09 * crash_rg94
                wg1_new[357, :ch_r] = 0.05 * bull_rg94
                wg1_new[358, :ch_r] = 0.07 * bull_rg94
                wg1_new[359, :ch_r] = 0.06 * bull_rg94
            elif old_rin == 358 and ROUTER_IN_DIM_ORDER3 == 362:
                wg1_new[:350, :ch_r] = wg1_old[:350, :ch_r]
                wg1_new[354:362, :ch_r] = wg1_old[350:358, :ch_r]
                bull_rg88 = 0.50 * wg1_old[333, :ch_r] + 0.50 * wg1_old[338, :ch_r]
                crash_rg88 = 0.55 * wg1_old[329, :ch_r] + 0.45 * wg1_old[347, :ch_r]
                wg1_new[350, :ch_r] = 0.04 * wg1_old[327, :ch_r]
                wg1_new[351, :ch_r] = 0.06 * wg1_old[327, :ch_r]
                wg1_new[352, :ch_r] = 0.09 * crash_rg88
                wg1_new[353, :ch_r] = 0.08 * bull_rg88
            elif old_rin == 326 and ROUTER_IN_DIM_ORDER3 >= 358:
                wg1_new[:304, :ch_r] = wg1_old[:304, :ch_r]
                wg1_new[320:342, :ch_r] = wg1_old[304:326, :ch_r]
                bull_rg = 0.50 * wg1_old[317, :ch_r] + 0.50 * wg1_old[321, :ch_r]
                crash_rg = 0.60 * wg1_old[313, :ch_r] + 0.40 * wg1_old[325, :ch_r]
                for rr_i in (342, 343, 344, 345):
                    wg1_new[rr_i, :ch_r] = 0.05 * bull_rg
                for rr_c in (346, 347, 348):
                    wg1_new[rr_c, :ch_r] = 0.06 * crash_rg
                wg1_new[349, :ch_r] = 0.04 * wg1_old[310, :ch_r]
            else:
                cr = min(ROUTER_IN_DIM_ORDER3, old_rin)
                wg1_new[:cr, :ch_r] = wg1_old[:cr, :ch_r]

            bg2_raw = ck["b_gate2"].float().view(1, -1)
            old_k = int(ck.get("k_modes", K_MODES_ORDER3 if bg2_raw.numel() in (K_MODES_ORDER3, 2 * K_MODES_ORDER3) else bg2_raw.numel()))
            old_exp_d = int(ck["b2_moe"].numel()) // old_k
            w2m_old = ck["w2_moe"].float().view(256, old_k, old_exp_d)
            b2m_old = ck["b2_moe"].float().view(1, old_k, old_exp_d)
            wg2_old = ck["w_gate2"].float()

            w2m_new = torch.zeros((256, K_MODES_ORDER3, EXPERT_OUT_DIM_ORDER3), dtype=torch.float32)
            b2m_new = torch.zeros((1, K_MODES_ORDER3, EXPERT_OUT_DIM_ORDER3), dtype=torch.float32)
            wg2_new = torch.zeros((ROUTER_H_DIM_ORDER3, ROUTER_OUT_DIM_ORDER3), dtype=torch.float32)
            bg2_new = torch.zeros((1, ROUTER_OUT_DIM_ORDER3), dtype=torch.float32)

            ck_copy = min(old_k, K_MODES_ORDER3)
            ed_copy = min(old_exp_d, EXPERT_OUT_DIM_ORDER3)
            w2m_new[:, :ck_copy, :ed_copy] = w2m_old[:, :ck_copy, :ed_copy]
            b2m_new[:, :ck_copy, :ed_copy] = b2m_old[:, :ck_copy, :ed_copy]
            wg2_new[:min(wg2_old.shape[0], ROUTER_H_DIM_ORDER3), :min(wg2_old.shape[1], ROUTER_OUT_DIM_ORDER3)] = wg2_old[:min(wg2_old.shape[0], ROUTER_H_DIM_ORDER3), :min(wg2_old.shape[1], ROUTER_OUT_DIM_ORDER3)]
            bg2_new[:, :min(bg2_raw.numel(), ROUTER_OUT_DIM_ORDER3)] = bg2_raw[:, :min(bg2_raw.numel(), ROUTER_OUT_DIM_ORDER3)]

            if wg2_old.shape[1] <= K_MODES_ORDER3:
                # Net2Net старт Liquid-вентилей роутера [8:16]: отзывчивый старт beta0=sigmoid(+1.6)~0.83 с живой связью к h_router!
                wg2_new[:, K_MODES_ORDER3:] = torch.randn((ROUTER_H_DIM_ORDER3, K_MODES_ORDER3), generator=gen) * 0.020
                bg2_new[:, K_MODES_ORDER3:] = +1.60
            if ROUTER_H_DIM_ORDER3 > ch_r:
                wg2_new[ch_r:, :K_MODES_ORDER3] = 0.0

            if old_exp_d <= 45 and EXPERT_OUT_DIM_ORDER3 >= 48:
                b2m_new[:, :, 47] = 4.50
            if old_exp_d <= 48 and EXPERT_OUT_DIM_ORDER3 >= 50:
                b2m_new[:, :, 48:50] = -7.0
            if old_exp_d <= 50 and EXPERT_OUT_DIM_ORDER3 >= 52:
                # Net2Net старт демпфера плана Bid [50] и Ask [51]: не замораживает окна входа (alpha~0.85..0.90), но открыт для ES!
                w2m_new[:, :, 50:52] = torch.randn((256, K_MODES_ORDER3, 2), generator=gen) * 0.015
                b2m_new[:, :, 50] = +1.75
                b2m_new[:, :, 51] = +2.10
            if old_exp_d <= 52 and EXPERT_OUT_DIM_ORDER3 >= 54:
                # Net2Net старт L72 Tranche Carousel [52] и Spread Sniper [53] (-6.5 -> ~0.0015 на старте, с живым откликом к h2_ctx!):
                w2m_new[:, :, 52:54] = torch.randn((256, K_MODES_ORDER3, 2), generator=gen) * 0.020
                b2m_new[:, :, 52:54] = -6.50
            if old_exp_d <= 54 and EXPERT_OUT_DIM_ORDER3 >= 55:
                # L78 Controlled Maker Stop-Unwind [54]: тихий старт (-5.50 -> ~0.004, в Mode #4 Crash Shield -3.50 -> ~0.029) с живым градиентом ES!
                w2m_new[:, :, 54] = torch.randn((256, K_MODES_ORDER3), generator=gen) * 0.022
                b2m_new[:, :, 54] = -5.50
                b2m_new[:, 4, 54] = -3.50
            if old_exp_d <= 55 and EXPERT_OUT_DIM_ORDER3 >= 56:
                # L79 Wide-Spread Micro-Sniper [55]: старт вне мертвой зоны min_lot>=2 PRL (-1.60 в модах 0..3,5..7, -4.80 в краш-щите Mode #4)!
                w2m_new[:, :, 55] = torch.randn((256, K_MODES_ORDER3), generator=gen) * 0.035
                b2m_new[:, :, 55] = -1.60
                b2m_new[:, 4, 55] = -4.80
            if old_exp_d <= 56 and EXPERT_OUT_DIM_ORDER3 >= 58:
                # L80 Function-preserving Net2Net старт для [56] recycle_anchor_z и [57] deep_hyst_z (-12.0 -> 0.00e+00 паритет до разморозки):
                w2m_new[:, :, 56:58] = 0.0
                b2m_new[:, :, 56:58] = -12.0
            if old_exp_d <= 58 and EXPERT_OUT_DIM_ORDER3 >= 60:
                # L93 Function-preserving Net2Net старт для [58] wall_anchor_z и [59] agile_pod_z (-12.0 -> 0.00e+00 паритет до разморозки):
                w2m_new[:, :, 58:60] = 0.0
                b2m_new[:, :, 58:60] = -12.0

            w2m_flat = w2m_new.reshape(256, MOE_OUT_DIM_ORDER3)
            b2m_flat = b2m_new.reshape(1, MOE_OUT_DIM_ORDER3)

            wrec_old = ck["w_rec"].float()
            brec_old = ck["b_rec"].float().view(1, -1)
            if brec_old.numel() != 2 * MEM_DIM_ORDER3:
                old_m = brec_old.numel() // 2
                wrec_new = torch.zeros((256, 2 * MEM_DIM_ORDER3), dtype=torch.float32)
                brec_new = torch.zeros((1, 2 * MEM_DIM_ORDER3), dtype=torch.float32)
                cm_r = min(old_m, MEM_DIM_ORDER3)
                wrec_new[:, :cm_r] = wrec_old[:, :cm_r]
                wrec_new[:, MEM_DIM_ORDER3 : MEM_DIM_ORDER3 + cm_r] = wrec_old[:, old_m : old_m + cm_r]
                brec_new[:, :cm_r] = brec_old[:, :cm_r]
                brec_new[:, MEM_DIM_ORDER3 : MEM_DIM_ORDER3 + cm_r] = brec_old[:, old_m : old_m + cm_r]
                if MEM_DIM_ORDER3 > cm_r:
                    wrec_new[:, cm_r:MEM_DIM_ORDER3] = torch.randn((256, MEM_DIM_ORDER3 - cm_r), generator=gen) * 0.025
            else:
                wrec_new, brec_new = wrec_old, brec_old

            if "w_mem2h" in ck:
                wm2h_old = ck["w_mem2h"].float()
                wmem2h_new = torch.zeros((MEM_DIM_ORDER3, 256), dtype=torch.float32)
                cm2 = min(wm2h_old.shape[0], MEM_DIM_ORDER3)
                wmem2h_new[:cm2, :] = wm2h_old[:cm2, :]
            else:
                wmem2h_new = torch.zeros((MEM_DIM_ORDER3, 256), dtype=torch.float32)

            if "w_moe_up" in ck and ck["w_moe_up"].shape == (256, MOE_MLP_UP_DIM_ORDER3):
                wmup_new = ck["w_moe_up"].float()
                bmup_new = ck["b_moe_up"].float().view(1, MOE_MLP_UP_DIM_ORDER3)
                wmdn_raw = ck["w_moe_dn"].float()
                if wmdn_raw.numel() == K_MODES_ORDER3 * MOE_MLP_H_ORDER3 * EXPERT_OUT_DIM_ORDER3:
                    wmdn_new = wmdn_raw.view(K_MODES_ORDER3, MOE_MLP_H_ORDER3, EXPERT_OUT_DIM_ORDER3)
                else:
                    old_dn_ed = wmdn_raw.shape[-1]
                    wmdn_old = wmdn_raw.view(K_MODES_ORDER3, MOE_MLP_H_ORDER3, old_dn_ed)
                    wmdn_new = torch.zeros((K_MODES_ORDER3, MOE_MLP_H_ORDER3, EXPERT_OUT_DIM_ORDER3), dtype=torch.float32)
                    c_dn = min(old_dn_ed, EXPERT_OUT_DIM_ORDER3)
                    wmdn_new[:, :, :c_dn] = wmdn_old[:, :, :c_dn]
            else:
                # Живой ортогональный базис в 1-м слое + нулевой выходной слой w_moe_dn -> 0.00e+00 паритет на Gen 0 и мгновенный градиент с Gen 1!
                wmup_new = torch.randn((256, MOE_MLP_UP_DIM_ORDER3), generator=gen) * 0.055
                bmup_new = torch.zeros((1, MOE_MLP_UP_DIM_ORDER3), dtype=torch.float32)
                wmdn_new = torch.zeros((K_MODES_ORDER3, MOE_MLP_H_ORDER3, EXPERT_OUT_DIM_ORDER3), dtype=torch.float32)

            if "w_gate_res1" in ck and ck["w_gate_res1"].shape == (ROUTER_H_DIM_ORDER3, 2 * ROUTER_RES_H_ORDER3):
                wgres1_new = ck["w_gate_res1"].float()
                bgres_new = ck["b_gate_res"].float().view(1, 2 * ROUTER_RES_H_ORDER3)
                wgres2_new = ck["w_gate_res2"].float()
            else:
                wgres1_new = torch.randn((ROUTER_H_DIM_ORDER3, 2 * ROUTER_RES_H_ORDER3), generator=gen) * 0.055
                bgres_new = torch.zeros((1, 2 * ROUTER_RES_H_ORDER3), dtype=torch.float32)
                wgres2_new = torch.zeros((ROUTER_RES_H_ORDER3, ROUTER_H_DIM_ORDER3), dtype=torch.float32)

            wreg1_old = ck["w_reg1"].float()
            breg1b_old = ck["b_reg1_b"].float().view(1, -1)
            breg1a_old = ck["b_reg1_a"].float().view(1, -1)
            wreg2_old = ck["w_reg2"].float()
            if wreg1_old.shape != (REG_IN_DIM_ORDER3, REG_H_DIM_ORDER3):
                old_ri, old_rh = wreg1_old.shape
                wreg1_new = torch.zeros((REG_IN_DIM_ORDER3, REG_H_DIM_ORDER3), dtype=torch.float32)
                breg1b_new = torch.zeros((1, REG_H_DIM_ORDER3), dtype=torch.float32)
                breg1a_new = torch.zeros((1, REG_H_DIM_ORDER3), dtype=torch.float32)
                wreg2_new = torch.zeros((REG_H_DIM_ORDER3, 2), dtype=torch.float32)
                cr_h = min(old_rh, REG_H_DIM_ORDER3)
                cr_i = min(old_ri, REG_IN_DIM_ORDER3)
                wreg1_new[:cr_i, :cr_h] = wreg1_old[:cr_i, :cr_h]
                breg1b_new[:, :cr_h] = breg1b_old[:, :cr_h]
                breg1a_new[:, :cr_h] = breg1a_old[:, :cr_h]
                wreg2_new[:cr_h, :] = wreg2_old[:cr_h, :]
            else:
                wreg1_new, breg1b_new, breg1a_new, wreg2_new = wreg1_old, breg1b_old, breg1a_old, wreg2_old

            if "w_reg_res1" in ck and ck["w_reg_res1"].shape == (REG_H_DIM_ORDER3, 64):
                wregr1_new = ck["w_reg_res1"].float()
                bregr_new = ck["b_reg_res"].float().view(1, 64)
                wregr2_new = ck["w_reg_res2"].float()
            else:
                wregr1_new = torch.randn((REG_H_DIM_ORDER3, 64), generator=gen) * 0.045
                bregr_new = torch.zeros((1, 64), dtype=torch.float32)
                wregr2_new = torch.zeros((32, REG_H_DIM_ORDER3), dtype=torch.float32)  # чистый Net2Net identity старт!

            state = {
                "w1": w1_full.to(dtype=self.dtype, device=self.device),
                "b1": b1_vec.to(dtype=self.dtype, device=self.device),
                "w_res1": ck["w_res1"].to(dtype=self.dtype, device=self.device),
                "b_res1": ck["b_res1"].view(1, 128).to(dtype=self.dtype, device=self.device),
                "w_res2": ck["w_res2"].to(dtype=self.dtype, device=self.device),
                "w2_moe": w2m_flat.to(dtype=self.dtype, device=self.device),
                "b2_moe": b2m_flat.to(dtype=self.dtype, device=self.device),
                "w_moe_up": wmup_new.to(dtype=self.dtype, device=self.device),
                "b_moe_up": bmup_new.to(dtype=self.dtype, device=self.device),
                "w_moe_dn": wmdn_new.to(dtype=self.dtype, device=self.device),
                "w_gate1": wg1_new.to(dtype=self.dtype, device=self.device),
                "b_gate1": bg1_new.to(dtype=self.dtype, device=self.device),
                "w_gate_res1": wgres1_new.to(dtype=self.dtype, device=self.device),
                "b_gate_res": bgres_new.to(dtype=self.dtype, device=self.device),
                "w_gate_res2": wgres2_new.to(dtype=self.dtype, device=self.device),
                "w_gate2": wg2_new.to(dtype=self.dtype, device=self.device),
                "b_gate2": bg2_new.to(dtype=self.dtype, device=self.device),
                "w_rec": wrec_new.to(dtype=self.dtype, device=self.device),
                "b_rec": brec_new.to(dtype=self.dtype, device=self.device),
                "w_mem2h": wmem2h_new.to(dtype=self.dtype, device=self.device),
                "w_reg1": wreg1_new.to(dtype=self.dtype, device=self.device),
                "b_reg1_b": breg1b_new.to(dtype=self.dtype, device=self.device),
                "b_reg1_a": breg1a_new.to(dtype=self.dtype, device=self.device),
                "w_reg_res1": wregr1_new.to(dtype=self.dtype, device=self.device),
                "b_reg_res": bregr_new.to(dtype=self.dtype, device=self.device),
                "w_reg_res2": wregr2_new.to(dtype=self.dtype, device=self.device),
                "w_reg2": wreg2_new.to(dtype=self.dtype, device=self.device),
                "b_reg2_b": ck["b_reg2_b"].view(1, 2).to(dtype=self.dtype, device=self.device),
                "b_reg2_a": ck["b_reg2_a"].view(1, 2).to(dtype=self.dtype, device=self.device),
            }

        state = _normalize_weights_order3(state, self.dtype)
        if "res_amp" in ck:
            for rk in ("res_amp", "res_center", "res_q", "res_du", "res_p"):
                if rk in ck:
                    state[rk] = ck[rk].float().to(device=self.device)
        cpu_st = {k: v.detach().cpu().clone() for k, v in state.items()}
        return cpu_st

    def sample_population(
        self,
        center_state: dict,
        stage: str = "explore",
        sigma_scale: float = 1.0,
        alt_elite_state: dict | None = None,
        lesson_stage: str = "l80_wick",
    ) -> None:
        base_gpu = {k: v.to(device=self.device, dtype=self.dtype) for k, v in center_state.items()}
        alt_gpu = {k: v.to(device=self.device, dtype=self.dtype) for k, v in alt_elite_state.items()} if alt_elite_state is not None else base_gpu

        for k in self.PARAM_KEYS:
            self.__dict__[k][0].copy_(base_gpu[k])
            self.__dict__[k][1].copy_(alt_gpu[k])

        half = (self.n_groups - 2) // 2
        is_zoom = stage in ("zoom1", "zoom2")
        ring_h = (torch.clamp(self.ring_mult_half, max=1.25) * 0.85) if is_zoom else self.ring_mult_half
        sig_trunk = 0.0055 * float(sigma_scale)

        def _anti_ring(shape: tuple[int, ...], scale_f: float, low_rank: int = 0) -> torch.Tensor:
            # Гибридный Low-Rank (70%) + Isotropic (30%) антитетический шум +eps / -eps: кратно повышает SNR OpenAI-ES на больших матрицах!
            r_view = ring_h.view((half,) + (1,) * len(shape))
            if low_rank > 0 and len(shape) == 2 and min(shape) > 2 * low_rank:
                d_in, d_out = shape
                u_lr = torch.randn((half, d_in, low_rank), device=self.device, dtype=torch.float32)
                v_lr = torch.randn((half, low_rank, d_out), device=self.device, dtype=torch.float32)
                lr_part = torch.bmm(u_lr, v_lr) / math.sqrt(float(low_rank))
                iso_part = torch.randn((half, d_in, d_out), device=self.device, dtype=torch.float32)
                raw_eps = 0.8366 * lr_part + 0.5477 * iso_part  # 0.8366^2 + 0.5477^2 = 0.70 + 0.30 = 1.0 (единичная дисперсия!)
                eps = raw_eps * (scale_f * r_view)
            else:
                eps = torch.randn((half, *shape), device=self.device, dtype=torch.float32) * (scale_f * r_view)
            return torch.stack([eps, -eps], dim=1).reshape(2 * half, *shape)

        dw1 = _anti_ring((TOTAL_DIM_ORDER3, 384), sig_trunk, low_rank=16).to(self.dtype)
        dw1[:, 0:1, :] *= 2.40
        dw1[:, 1:12, :] *= 1.35
        dw1[:, 12:22, :] *= (5.50 if lesson_stage == "l80_wick" else 2.60)  # Межбиржевой гвард BigONE G [12..21] для фильтрации фитилей!
        dw1[:, 22:32, :] *= 1.35
        dw1[:, 32:40, :] *= 3.00  # ускоренное обучение Order-1 (1s..160s) на фоне 15% anti-spoof LOB Dropout!
        dw1[:, 40:60, :] *= 2.20
        if MKT_DIM_ORDER3 > 60:
            hi_88 = min(88, MKT_DIM_ORDER3)
            dw1[:, 60:hi_88, :] *= 4.20  # ускоренное подключение 12D Wave Radar + Order-2.5!
        if MKT_DIM_ORDER3 > 88:
            hi_94 = min(94, MKT_DIM_ORDER3)
            dw1[:, 88:hi_94, :] *= 6.50  # форсированная распайка 30m Struct/CVD [88..93]!
        if MKT_DIM_ORDER3 >= 96:
            dw1[:, 94:96, :] *= (6.50 if lesson_stage in ("l82_up_carry_f", "l85_joint") else 0.50)
        dw1[:, MKT_DIM_ORDER3:, :] *= 0.90

        self.w1[2 : 2 + 2 * half].copy_(base_gpu["w1"].unsqueeze(0) + dw1)
        self.b1[2 : 2 + 2 * half].copy_(base_gpu["b1"].unsqueeze(0) + _anti_ring((1, 384), sig_trunk * 0.6).to(self.dtype))

        self.w_res1[2 : 2 + 2 * half].copy_(base_gpu["w_res1"].unsqueeze(0) + _anti_ring((256, 128), sig_trunk, low_rank=12).to(self.dtype))
        self.b_res1[2 : 2 + 2 * half].copy_(base_gpu["b_res1"].unsqueeze(0) + _anti_ring((1, 128), sig_trunk * 0.5).to(self.dtype))
        self.w_res2[2 : 2 + 2 * half].copy_(base_gpu["w_res2"].unsqueeze(0) + _anti_ring((64, 256), sig_trunk, low_rank=12).to(self.dtype))

        moe_sig = 0.0085 * float(sigma_scale)
        dw2m = _anti_ring((256, MOE_OUT_DIM_ORDER3), moe_sig, low_rank=16)
        db2m = _anti_ring((1, MOE_OUT_DIM_ORDER3), moe_sig * 1.35)
        if EXPERT_OUT_DIM_ORDER3 >= 50:
            dw2m_v = dw2m.view(-1, 256, K_MODES_ORDER3, EXPERT_OUT_DIM_ORDER3)
            db2m_v = db2m.view(-1, 1, K_MODES_ORDER3, EXPERT_OUT_DIM_ORDER3)
            dw2m_v[:, :, :7, 25] *= 0.15
            db2m_v[:, :, :7, 25] *= 0.15
            dw2m_v[:, :, :, 0] *= 2.80
            db2m_v[:, :, :, 0] *= 3.20
            dw2m_v[:, :, :, 34] *= 3.20     # концентрация слотов tau_b [34]
            db2m_v[:, :, :, 34] *= 3.60
            dw2m_v[:, :, :, 38:45] *= 3.40  # глубина фитилей retreat/span/gamma + разгрузка skew/z42/inside_a/max_share!
            db2m_v[:, :, :, 38:45] *= 3.80
            if EXPERT_OUT_DIM_ORDER3 >= 52:
                dw2m_v[:, :, :, 50:52] *= 2.40
                db2m_v[:, :, :, 50:52] *= 2.80
            if EXPERT_OUT_DIM_ORDER3 >= 55:
                dw2m_v[:, :, :, 54] *= 4.80     # Controlled Maker Stop-Unwind [54]!
                db2m_v[:, :, :, 54] *= 5.60
            if EXPERT_OUT_DIM_ORDER3 >= 58:
                dw2m_v[:, :, :, 57] *= 4.50     # T0.4 Гистерезис глубоких заявок [57]!
                db2m_v[:, :, :, 57] *= 5.20
                if lesson_stage in ("l82_up_carry_f", "l85_joint"):
                    dw2m_v[:, :, :, 48:50] *= 3.80  # u_taker_buy [48] + wave_hold [49]
                    db2m_v[:, :, :, 48:50] *= 4.40
                    dw2m_v[:, :, :, 56] *= 5.50     # T0.6 Якорь рециклинга всплесков вверх [56]!
                    db2m_v[:, :, :, 56] *= 6.20
                else:
                    # В L80/L81 замораживаем импульсный тейкер [48], микро-снайпер [55] (до живого замера D4!) и рециклинг [56]:
                    dw2m_v[:, :, :, 48] = 0.0; db2m_v[:, :, :, 48] = 0.0
                    dw2m_v[:, :, :, 49] *= 0.25; db2m_v[:, :, :, 49] *= 0.25
                    dw2m_v[:, :, :, 53] = 0.0; db2m_v[:, :, :, 53] = 0.0
                    dw2m_v[:, :, :, 55:57] = 0.0; db2m_v[:, :, :, 55:57] = 0.0
                if lesson_stage in ("l82_up_carry_f", "l85_joint"):
                    dw2m_v[:, :, :, 48] = 0.0; db2m_v[:, :, :, 48] = 0.0  # запрет импульсного тейкера
                    dw2m_v[:, :, :, 55] = 0.0; db2m_v[:, :, :, 55] = 0.0  # D4: скальп [55] выключен до живой калибровки!
        self.w2_moe[2 : 2 + 2 * half].copy_(base_gpu["w2_moe"].unsqueeze(0) + dw2m.to(self.dtype))
        self.b2_moe[2 : 2 + 2 * half].copy_(base_gpu["b2_moe"].unsqueeze(0) + db2m.to(self.dtype))
        dw_mup = _anti_ring((256, MOE_MLP_UP_DIM_ORDER3), moe_sig * 1.45, low_rank=16).to(self.dtype)
        db_mup = _anti_ring((1, MOE_MLP_UP_DIM_ORDER3), moe_sig * 1.15).to(self.dtype)
        dw_mdn = _anti_ring((K_MODES_ORDER3, MOE_MLP_H_ORDER3, EXPERT_OUT_DIM_ORDER3), moe_sig * 1.85).to(self.dtype)
        self.w_moe_up[2 : 2 + 2 * half].copy_(base_gpu["w_moe_up"].unsqueeze(0) + dw_mup)
        self.b_moe_up[2 : 2 + 2 * half].copy_(base_gpu["b_moe_up"].unsqueeze(0) + db_mup)
        self.w_moe_dn[2 : 2 + 2 * half].copy_(base_gpu["w_moe_dn"].unsqueeze(0) + dw_mdn)

        gate_mult = 2.60 if lesson_stage in ("l81_risk_off", "l85_joint") else (1.35 if lesson_stage == "l82_up_carry_f" else 0.65)
        dw_g1 = _anti_ring((ROUTER_IN_DIM_ORDER3, ROUTER_H_DIM_ORDER3), moe_sig * 1.85 * gate_mult, low_rank=12).to(self.dtype)
        dw_g1[:, 272 : 272 + MEM_DIM_ORDER3, :] *= 2.60  # 64D многомасштабная память в роутере
        dw_g1[:, 272 + MEM_DIM_ORDER3 :, :] *= 4.20      # прямые сигналы (Wave + O1 + O2 + O2.5 + Struct/CVD) + 8D prev_g_mode!
        if ROUTER_IN_DIM_ORDER3 >= 370:
            dw_g1[:, ROUTER_IN_DIM_ORDER3 - 16 : ROUTER_IN_DIM_ORDER3 - 8, :] *= 1.55
        self.w_gate1[2 : 2 + 2 * half].copy_(base_gpu["w_gate1"].unsqueeze(0) + dw_g1)
        self.b_gate1[2 : 2 + 2 * half].copy_(base_gpu["b_gate1"].unsqueeze(0) + _anti_ring((1, ROUTER_H_DIM_ORDER3), moe_sig * 1.35 * gate_mult).to(self.dtype))
        self.w_gate_res1[2 : 2 + 2 * half].copy_(base_gpu["w_gate_res1"].unsqueeze(0) + _anti_ring((ROUTER_H_DIM_ORDER3, 2 * ROUTER_RES_H_ORDER3), moe_sig * 1.75 * gate_mult, low_rank=12).to(self.dtype))
        self.b_gate_res[2 : 2 + 2 * half].copy_(base_gpu["b_gate_res"].unsqueeze(0) + _anti_ring((1, 2 * ROUTER_RES_H_ORDER3), moe_sig * 1.15 * gate_mult).to(self.dtype))
        self.w_gate_res2[2 : 2 + 2 * half].copy_(base_gpu["w_gate_res2"].unsqueeze(0) + _anti_ring((ROUTER_RES_H_ORDER3, ROUTER_H_DIM_ORDER3), moe_sig * 2.10 * gate_mult, low_rank=12).to(self.dtype))
        dw_g2 = _anti_ring((ROUTER_H_DIM_ORDER3, ROUTER_OUT_DIM_ORDER3), moe_sig * 2.00 * gate_mult)
        db_g2 = _anti_ring((1, ROUTER_OUT_DIM_ORDER3), moe_sig * 1.40 * gate_mult)
        dw_g2[:, :, K_MODES_ORDER3:] *= 2.20
        db_g2[:, :, K_MODES_ORDER3:] *= 2.50
        self.w_gate2[2 : 2 + 2 * half].copy_(base_gpu["w_gate2"].unsqueeze(0) + dw_g2.to(self.dtype))
        self.b_gate2[2 : 2 + 2 * half].copy_(base_gpu["b_gate2"].unsqueeze(0) + db_g2.to(self.dtype))

        dw_rec = _anti_ring((256, 2 * MEM_DIM_ORDER3), sig_trunk * 1.10, low_rank=12)
        dw_rec[:, 16:48] *= 2.40
        self.w_rec[2 : 2 + 2 * half].copy_(base_gpu["w_rec"].unsqueeze(0) + dw_rec.to(self.dtype))
        self.b_rec[2 : 2 + 2 * half].copy_(base_gpu["b_rec"].unsqueeze(0) + _anti_ring((1, 2 * MEM_DIM_ORDER3), sig_trunk * 0.5).to(self.dtype))
        self.w_mem2h[2 : 2 + 2 * half].copy_(base_gpu["w_mem2h"].unsqueeze(0) + _anti_ring((MEM_DIM_ORDER3, 256), sig_trunk * 2.50, low_rank=10).to(self.dtype))

        reg_mult = 2.00 if lesson_stage in ("l81_risk_off", "l85_joint") else 0.75
        bias_reg_sig = 0.040 * float(sigma_scale) * reg_mult
        dw_reg1 = _anti_ring((REG_IN_DIM_ORDER3, REG_H_DIM_ORDER3), sig_trunk * 1.75 * reg_mult)
        dw_reg1[:, 20:28, :] *= 2.80
        self.w_reg1[2 : 2 + 2 * half].copy_(base_gpu["w_reg1"].unsqueeze(0) + dw_reg1.to(self.dtype))
        self.b_reg1_b[2 : 2 + 2 * half].copy_(base_gpu["b_reg1_b"].unsqueeze(0) + _anti_ring((1, REG_H_DIM_ORDER3), sig_trunk * 1.10 * reg_mult).to(self.dtype))
        self.b_reg1_a[2 : 2 + 2 * half].copy_(base_gpu["b_reg1_a"].unsqueeze(0) + _anti_ring((1, REG_H_DIM_ORDER3), sig_trunk * 1.10 * reg_mult).to(self.dtype))
        self.w_reg_res1[2 : 2 + 2 * half].copy_(base_gpu["w_reg_res1"].unsqueeze(0) + _anti_ring((REG_H_DIM_ORDER3, 64), sig_trunk * 2.20 * reg_mult).to(self.dtype))
        self.b_reg_res[2 : 2 + 2 * half].copy_(base_gpu["b_reg_res"].unsqueeze(0) + _anti_ring((1, 64), sig_trunk * 1.10 * reg_mult).to(self.dtype))
        self.w_reg_res2[2 : 2 + 2 * half].copy_(base_gpu["w_reg_res2"].unsqueeze(0) + _anti_ring((32, REG_H_DIM_ORDER3), sig_trunk * 2.20 * reg_mult).to(self.dtype))
        self.w_reg2[2 : 2 + 2 * half].copy_(base_gpu["w_reg2"].unsqueeze(0) + _anti_ring((REG_H_DIM_ORDER3, 2), sig_trunk * 1.60 * reg_mult).to(self.dtype))
        self.b_reg2_b[2 : 2 + 2 * half].copy_(base_gpu["b_reg2_b"].unsqueeze(0) + _anti_ring((1, 2), bias_reg_sig).to(self.dtype))
        self.b_reg2_a[2 : 2 + 2 * half].copy_(base_gpu["b_reg2_a"].unsqueeze(0) + _anti_ring((1, 2), bias_reg_sig).to(self.dtype))

    def get_candidate_states(self) -> list[dict]:
        out = []
        for gi in range(self.n_groups):
            out.append({k: self.__dict__[k][gi].clone() for k in self.PARAM_KEYS})
        return out

    def build_openai_es_candidates(self, center_state: dict, tr_geos: np.ndarray, lr_scales: tuple[float, ...] = (0.45, 0.90, 1.45)) -> list[dict]:
        """
        Centered-Rank OpenAI-ES: агрегирует антитетичный градиент по всем (n_groups - 2)/2 парам (+eps / -eps)
        и строит синтетические градиентные точки с разными масштабами шага обучения.
        """
        half = (self.n_groups - 2) // 2
        if half < 4 or len(tr_geos) < 2 + 2 * half:
            return []
        pair_scores = tr_geos[2 : 2 + 2 * half]
        n_m = len(pair_scores)
        order = np.argsort(pair_scores)
        ranks = np.empty(n_m, dtype=np.float32)
        ranks[order] = np.arange(n_m, dtype=np.float32)
        u_centered = (ranks / max(1.0, float(n_m - 1))) - 0.5  # [-0.5, +0.5]
        w_pair = torch.from_numpy(u_centered[0::2] - u_centered[1::2]).to(device=self.device, dtype=torch.float32)
        inv_norm = 1.0 / math.sqrt(float(half))

        grad_step: dict[str, torch.Tensor] = {}
        adam_step: dict[str, torch.Tensor] = {}
        self.adam_t += 1
        b1_ad, b2_ad = 0.82, 0.96
        bc1 = 1.0 - (b1_ad ** self.adam_t)
        bc2 = 1.0 - (b2_ad ** self.adam_t)

        for k in self.PARAM_KEYS:
            p_all = self.__dict__[k][2 : 2 + 2 * half].float()
            p_plus = p_all[0::2]
            p_minus = p_all[1::2]
            eps_k = 0.5 * (p_plus - p_minus)
            w_view = w_pair.view((half,) + (1,) * (eps_k.ndim - 1))
            g_k = (w_view * eps_k).sum(dim=0) * inv_norm
            grad_step[k] = g_k

            self.adam_m[k] = b1_ad * self.adam_m[k] + (1.0 - b1_ad) * g_k
            self.adam_v[k] = b2_ad * self.adam_v[k] + (1.0 - b2_ad) * (g_k * g_k)
            m_hat = self.adam_m[k] / bc1
            v_hat = self.adam_v[k] / bc2
            raw_ad = m_hat / (torch.sqrt(v_hat) + 1e-6)
            # Масштабируем диагональный шаг Adam к физическому RMS градиента слоя g_k:
            rms_g = torch.sqrt(torch.mean(g_k * g_k) + 1e-12)
            rms_a = torch.sqrt(torch.mean(raw_ad * raw_ad) + 1e-12)
            adam_step[k] = raw_ad * (rms_g / rms_a)

        es_cands = []
        for lr_s in lr_scales:
            raw_st = {
                k: (center_state[k].to(device=self.device, dtype=torch.float32) + float(lr_s) * grad_step[k])
                for k in self.PARAM_KEYS
            }
            norm_st = _normalize_weights_order3(raw_st, self.dtype)
            es_cands.append({k: v.clone() for k, v in norm_st.items()})
        for lr_a in (0.55, 1.10, 1.80):
            ad_st = {
                k: (center_state[k].to(device=self.device, dtype=torch.float32) + float(lr_a) * adam_step[k])
                for k in self.PARAM_KEYS
            }
            norm_ad = _normalize_weights_order3(ad_st, self.dtype)
            es_cands.append({k: v.clone() for k, v in norm_ad.items()})
        return es_cands
