#!/usr/bin/env python3
"""
_tools/build_order10_event_seq_dual_gpu.py
================================================================================
Этап 2 Order-10 Apex: Событийная модальность + Строгая каузальная калибровка:
  • Event Stream Tokenizer (K=32 ненулевых рыночных событий x 24 канала, с
    возрастом события t - tau и межсобытийным временем Hawkes dt);
  • EventSeqNet16: Dual-branch (SwiGLU-160 + Causal Dilated GLU-Conv1d +
    Last-Query Attention Pooling) с отключённым TF32;
  • Точный Pinball Quantile Loss [0.15, 0.50, 0.85] для Q15/Q50/Q85 и
    BCEWithLogitsLoss для 13 вероятностей;
  • Purged Validation Platt Calibration на изолированном окне перед OOS;
  • Pure-NumPy инференс `predict_eventseq16_numpy` (max_diff PyTorch vs NumPy < 1e-6);
  • Dual-GPU параллельное обучение на 21 сутках (DEC + RAW) и сборка
    живого 3-сидового пакета `o10_eventseq16_3seed.npz`.
================================================================================
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from numba import njit
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from _tools.build_order8_wf21d_dual_gpu import build_order8_targets
from _tools.order4_physical_forecaster import CACHE_DIR, DAY_SEC, SUBCENT_START, build_order4_causal_features

K_EV = 32
D_EV = 24
OBS_EV_IDX = np.array([103, 12, 3, 1, 9, 11, 18], dtype=np.int64)
X160_EV_IDX = np.array([128, 130, 132, 136, 148, 152], dtype=np.int64)
LIVE_HEAD_DIR = BASE_DIR / "models" / "prl" / "order4_forecaster" / "live_head"


@njit(nogil=True)
def build_event_table_numba(
    b1: np.ndarray, a1: np.ndarray, bq1: np.ndarray, aq1: np.ndarray,
    sv: np.ndarray, bv: np.ndarray, obs128: np.ndarray, X160: np.ndarray,
):
    n = len(b1)
    is_ev = np.zeros(n, dtype=np.int8)
    is_ev[0] = 1
    m_ev = 1
    for t in range(1, n):
        if (
            sv[t] > 0.0 or bv[t] > 0.0
            or abs(b1[t] - b1[t - 1]) > 1e-6
            or abs(a1[t] - a1[t - 1]) > 1e-6
            or abs(bq1[t] - bq1[t - 1]) > 5.0
            or abs(aq1[t] - aq1[t - 1]) > 5.0
            or abs(float(obs128[t, 103]) - float(obs128[t - 1, 103])) > 0.0015
        ):
            is_ev[t] = 1
            m_ev += 1

    ev_pos = np.empty(m_ev, dtype=np.int64)
    t_to_ptr = np.empty(n, dtype=np.int64)
    ev_mid = np.empty(m_ev, dtype=np.float32)
    ev_feat_static = np.zeros((m_ev, D_EV), dtype=np.float32)

    cur = 0
    for t in range(n):
        if is_ev[t] == 1:
            ev_pos[cur] = t
            b_v = max(1e-4, float(b1[t]))
            a_v = max(b_v + 1e-4, float(a1[t]))
            m_v = 0.5 * (b_v + a_v)
            ev_mid[cur] = m_v
            if cur > 0:
                prev_m = max(1e-4, float(ev_mid[cur - 1]))
                ret_ev = np.log(m_v / prev_m) * 100.0
                dt_prev = np.log1p(float(max(0, t - ev_pos[cur - 1])))
            else:
                ret_ev = 0.0
                dt_prev = 0.0
            ev_feat_static[cur, 1] = min(5.0, max(-5.0, ret_ev))
            ev_feat_static[cur, 2] = min(50.0, max(0.0, (a_v - b_v) / m_v * 1000.0))
            sv_t = max(0.0, float(sv[t]))
            bv_t = max(0.0, float(bv[t]))
            bq_t = max(0.0, float(bq1[t]))
            aq_t = max(0.0, float(aq1[t]))
            ev_feat_static[cur, 3] = np.log1p(sv_t)
            ev_feat_static[cur, 4] = np.log1p(bv_t)
            ev_feat_static[cur, 5] = (bv_t - sv_t) / (bv_t + sv_t + 10.0)
            ev_feat_static[cur, 6] = np.log1p(bq_t)
            ev_feat_static[cur, 7] = np.log1p(aq_t)
            ev_feat_static[cur, 8] = (bq_t - aq_t) / (bq_t + aq_t + 10.0)
            for k in range(7):
                ev_feat_static[cur, 9 + k] = float(obs128[t, OBS_EV_IDX[k]])
            for k in range(6):
                ev_feat_static[cur, 16 + k] = float(X160[t, X160_EV_IDX[k]])
            ev_feat_static[cur, 23] = dt_prev
            t_to_ptr[t] = cur
            cur += 1
        else:
            t_to_ptr[t] = cur - 1
    return ev_pos, t_to_ptr, ev_mid, ev_feat_static


def gather_event_batch(
    indices: np.ndarray,
    ev_pos: np.ndarray,
    t_to_ptr: np.ndarray,
    ev_mid: np.ndarray,
    ev_feat_static: np.ndarray,
    mid_all: np.ndarray,
    ev_mu: np.ndarray,
    ev_sd: np.ndarray,
) -> np.ndarray:
    ptrs = t_to_ptr[indices]
    offs = np.arange(-(K_EV - 1), 1, dtype=np.int64)[None, :]
    ev_ids = np.maximum(0, ptrs[:, None] + offs)
    E = ev_feat_static[ev_ids].copy()  # (B, 32, 24)
    cur_mid = np.maximum(1e-4, mid_all[indices])[:, None]
    E[:, :, 0] = np.clip(np.log(np.maximum(1e-4, ev_mid[ev_ids]) / cur_mid) * 100.0, -8.0, 8.0)
    dt_cur = np.maximum(0, indices[:, None] - ev_pos[ev_ids])
    E[:, :, 22] = np.log1p(dt_cur.astype(np.float32))
    return ((E - ev_mu) / ev_sd).astype(np.float32)


class CausalGLUConv1d(nn.Module):
    def __init__(self, c_in: int, c_out: int, dilation: int) -> None:
        super().__init__()
        self.pad = 2 * dilation
        self.conv = nn.Conv1d(c_in, 2 * c_out, kernel_size=3, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xp = F.pad(x, (self.pad, 0))
        uv = self.conv(xp)
        u, v = uv.chunk(2, dim=1)
        return u * torch.sigmoid(v)


class EventSeqNet16(nn.Module):
    """Гибридная сеть: (SwiGLU по X160) + (Causal GLU-Conv по K=32 событиям + Last-Query Attention)."""

    def __init__(self, d_x: int = 160, d_ev: int = D_EV, h_x: int = 192, h_ev: int = 64, d_out: int = 16) -> None:
        super().__init__()
        self.x_in = nn.Linear(d_x, h_x)
        self.x_ln0 = nn.LayerNorm(h_x)
        self.g1 = nn.Linear(h_x, h_x); self.v1 = nn.Linear(h_x, h_x); self.n1 = nn.LayerNorm(h_x)
        self.g2 = nn.Linear(h_x, h_x); self.v2 = nn.Linear(h_x, h_x); self.n2 = nn.LayerNorm(h_x)

        self.ev_in = nn.Linear(d_ev, h_ev)
        self.ev_ln0 = nn.LayerNorm(h_ev)
        self.c1 = CausalGLUConv1d(h_ev, h_ev, dilation=1)
        self.c2 = CausalGLUConv1d(h_ev, h_ev, dilation=3)
        self.ev_ln_out = nn.LayerNorm(h_ev)

        self.q_proj = nn.Linear(h_x, h_ev)
        self.k_proj = nn.Linear(h_ev, h_ev)
        self.v_proj = nn.Linear(h_ev, h_ev)

        self.drop = nn.Dropout(0.12)
        self.fuse_fc = nn.Linear(h_x + 2 * h_ev, h_x)
        self.fuse_ln = nn.LayerNorm(h_x)
        self.head = nn.Linear(h_x, d_out)

    def forward(self, x160: torch.Tensor, e_seq: torch.Tensor) -> torch.Tensor:
        hx = F.silu(self.x_ln0(self.x_in(x160)))
        hx = self.n1(hx + self.drop(F.silu(self.g1(hx)) * self.v1(hx)))
        hx = self.n2(hx + self.drop(F.silu(self.g2(hx)) * self.v2(hx)))

        he = F.silu(self.ev_ln0(self.ev_in(e_seq)))  # (B, 32, 64)
        hec = he.transpose(1, 2)  # (B, 64, 32)
        hec = hec + self.c1(hec)
        hec = hec + self.c2(hec)
        hev = self.ev_ln_out(hec.transpose(1, 2))  # (B, 32, 64)

        q = self.q_proj(hx)  # (B, 64)
        k = self.k_proj(hev)  # (B, 32, 64)
        v = self.v_proj(hev)  # (B, 32, 64)
        scores = (q[:, None, :] * k).sum(dim=-1) / 8.0
        attn = torch.softmax(scores, dim=-1)
        ctx = (attn[:, :, None] * v).sum(dim=1)
        last_ev = hev[:, -1, :]

        zf = F.silu(self.fuse_ln(self.fuse_fc(torch.cat([hx, ctx, last_ev], dim=-1))))
        return self.head(self.drop(zf))


def _causal_glu_conv1d_numpy(x: np.ndarray, w: np.ndarray, b: np.ndarray, dilation: int) -> np.ndarray:
    # x: (B, C, L), w: (2C, C, 3)
    B, C, L = x.shape
    pad = 2 * dilation
    xp = np.pad(x, ((0, 0), (0, 0), (pad, 0)), mode="constant")
    s0 = xp[:, :, :L]
    s1 = xp[:, :, dilation : dilation + L]
    s2 = xp[:, :, 2 * dilation : 2 * dilation + L]
    uv = (
        np.einsum("oi,bit->bot", w[:, :, 0], s0)
        + np.einsum("oi,bit->bot", w[:, :, 1], s1)
        + np.einsum("oi,bit->bot", w[:, :, 2], s2)
        + b[None, :, None]
    )
    u = uv[:, :C, :]
    v = uv[:, C:, :]
    return u * (np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(v, -40.0, 40.0))))


def predict_eventseq16_raw_numpy(X_160_norm: np.ndarray, E_seq_norm: np.ndarray, npz_data: dict, s_idx: int) -> np.ndarray:
    """Чистый NumPy-прогон одного сида EventSeqNet16 до калибровки -> сырые логиты/значения (B, 16)."""
    def _ln(z: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
        m = z.mean(axis=-1, keepdims=True)
        v = ((z - m) ** 2).mean(axis=-1, keepdims=True)
        return ((z - m) / np.sqrt(v + np.float32(1e-5))) * w + b

    def _silu(z: np.ndarray) -> np.ndarray:
        return z / (np.float32(1.0) + np.exp(-np.clip(z, -40.0, 40.0)))

    p = f"s{s_idx}_"
    hx = _silu(_ln(X_160_norm @ npz_data[p + "x_in_w"].T + npz_data[p + "x_in_b"], npz_data[p + "x_ln0_w"], npz_data[p + "x_ln0_b"]))
    hx = _ln(hx + _silu(hx @ npz_data[p + "g1_w"].T + npz_data[p + "g1_b"]) * (hx @ npz_data[p + "v1_w"].T + npz_data[p + "v1_b"]), npz_data[p + "n1_w"], npz_data[p + "n1_b"])
    hx = _ln(hx + _silu(hx @ npz_data[p + "g2_w"].T + npz_data[p + "g2_b"]) * (hx @ npz_data[p + "v2_w"].T + npz_data[p + "v2_b"]), npz_data[p + "n2_w"], npz_data[p + "n2_b"])

    he = _silu(_ln(E_seq_norm @ npz_data[p + "ev_in_w"].T + npz_data[p + "ev_in_b"], npz_data[p + "ev_ln0_w"], npz_data[p + "ev_ln0_b"]))
    hec = he.transpose(0, 2, 1)
    hec = hec + _causal_glu_conv1d_numpy(hec, npz_data[p + "c1_w"], npz_data[p + "c1_b"], 1)
    hec = hec + _causal_glu_conv1d_numpy(hec, npz_data[p + "c2_w"], npz_data[p + "c2_b"], 3)
    hev = _ln(hec.transpose(0, 2, 1), npz_data[p + "ev_ln_out_w"], npz_data[p + "ev_ln_out_b"])

    q = hx @ npz_data[p + "q_w"].T + npz_data[p + "q_b"]
    k = hev @ npz_data[p + "k_w"].T + npz_data[p + "k_b"]
    v = hev @ npz_data[p + "v_w"].T + npz_data[p + "v_b"]
    scores = (q[:, None, :] * k).sum(axis=-1) / np.float32(8.0)
    scores -= scores.max(axis=-1, keepdims=True)
    exp_s = np.exp(scores)
    attn = exp_s / exp_s.sum(axis=-1, keepdims=True)
    ctx = (attn[:, :, None] * v).sum(axis=1)
    last_ev = hev[:, -1, :]

    zf = _silu(_ln(np.concatenate([hx, ctx, last_ev], axis=-1) @ npz_data[p + "fuse_fc_w"].T + npz_data[p + "fuse_fc_b"], npz_data[p + "fuse_ln_w"], npz_data[p + "fuse_ln_b"]))
    return zf @ npz_data[p + "head_w"].T + npz_data[p + "head_b"]


def apply_calibration_numpy(raw_avg: np.ndarray, cal_scale: np.ndarray, cal_bias: np.ndarray) -> np.ndarray:
    out = np.empty_like(raw_avg, dtype=np.float32)
    out[:, :3] = (raw_avg[:, :3] + cal_bias[:3]) / np.float32(100.0)
    z_prob = np.clip(raw_avg[:, 3:] * cal_scale[3:] + cal_bias[3:], -40.0, 40.0)
    out[:, 3:] = np.float32(1.0) / (np.float32(1.0) + np.exp(-z_prob))
    return out


def predict_eventseq16_numpy(X_160: np.ndarray, E_seq_32x24: np.ndarray, npz_data: dict) -> np.ndarray:
    """Полный калиброванный pure-NumPy инференс ансамбля EventSeqNet16 на CPU."""
    x_norm = np.clip((X_160.astype(np.float32) - npz_data["x_mu"]) / npz_data["x_sd"], -10.0, 10.0).astype(np.float32)
    e_norm = ((E_seq_32x24.astype(np.float32) - npz_data["ev_mu"]) / npz_data["ev_sd"]).astype(np.float32)
    n_seeds = int(npz_data["n_seeds"])
    raw_acc = np.zeros((x_norm.shape[0], 16), dtype=np.float32)
    for s in range(n_seeds):
        raw_acc += predict_eventseq16_raw_numpy(x_norm, e_norm, npz_data, s) / np.float32(n_seeds)
    return apply_calibration_numpy(raw_acc, npz_data["cal_scale"], npz_data["cal_bias"])


def _export_pack(models: list[EventSeqNet16], x_mu, x_sd, ev_mu, ev_sd, cal_scale, cal_bias) -> dict[str, np.ndarray]:
    pack: dict[str, np.ndarray] = {
        "x_mu": x_mu.astype(np.float32), "x_sd": x_sd.astype(np.float32),
        "ev_mu": ev_mu.astype(np.float32), "ev_sd": ev_sd.astype(np.float32),
        "cal_scale": cal_scale.astype(np.float32), "cal_bias": cal_bias.astype(np.float32),
        "n_seeds": np.array(len(models), dtype=np.int64),
    }
    for s, mdl in enumerate(models):
        p = f"s{s}_"
        sd = mdl.state_dict()
        mapping = {
            "x_in_w": "x_in.weight", "x_in_b": "x_in.bias", "x_ln0_w": "x_ln0.weight", "x_ln0_b": "x_ln0.bias",
            "g1_w": "g1.weight", "g1_b": "g1.bias", "v1_w": "v1.weight", "v1_b": "v1.bias", "n1_w": "n1.weight", "n1_b": "n1.bias",
            "g2_w": "g2.weight", "g2_b": "g2.bias", "v2_w": "v2.weight", "v2_b": "v2.bias", "n2_w": "n2.weight", "n2_b": "n2.bias",
            "ev_in_w": "ev_in.weight", "ev_in_b": "ev_in.bias", "ev_ln0_w": "ev_ln0.weight", "ev_ln0_b": "ev_ln0.bias",
            "c1_w": "c1.conv.weight", "c1_b": "c1.conv.bias", "c2_w": "c2.conv.weight", "c2_b": "c2.conv.bias",
            "ev_ln_out_w": "ev_ln_out.weight", "ev_ln_out_b": "ev_ln_out.bias",
            "q_w": "q_proj.weight", "q_b": "q_proj.bias", "k_w": "k_proj.weight", "k_b": "k_proj.bias",
            "v_w": "v_proj.weight", "v_b": "v_proj.bias",
            "fuse_fc_w": "fuse_fc.weight", "fuse_fc_b": "fuse_fc.bias", "fuse_ln_w": "fuse_ln.weight", "fuse_ln_b": "fuse_ln.bias",
            "head_w": "head.weight", "head_b": "head.bias",
        }
        for k_out, k_sd in mapping.items():
            pack[p + k_out] = sd[k_sd].detach().cpu().numpy().astype(np.float32)
    return pack


def _fit_fold_and_calibrate(
    X: np.ndarray, Y: np.ndarray, mid_all: np.ndarray,
    ev_pos: np.ndarray, t_to_ptr: np.ndarray, ev_mid: np.ndarray, ev_feat_static: np.ndarray,
    tr_start: int, tr_end_purged: int, stride: int = 8, n_seeds: int = 3, epochs: int = 12,
    tag: str = "fold",
):
    idx_all = np.arange(tr_start, tr_end_purged, stride, dtype=np.int64)
    # 88% обучение весов, 1800s (225 шагов при stride=8) строгий purge, ~12% Purged Val для Platt-калибровки!
    n_tot = len(idx_all)
    n_tr = max(256, int(n_tot * 0.86))
    purge_steps = max(1, 1800 // stride)
    idx_tr = idx_all[:n_tr]
    idx_va = idx_all[min(n_tot - 64, n_tr + purge_steps):]

    x_mu = X[idx_tr].mean(axis=0, keepdims=True).astype(np.float32)
    x_sd = np.maximum(1e-4, X[idx_tr].std(axis=0, keepdims=True)).astype(np.float32)
    X_norm = np.clip((X - x_mu) / x_sd, -10.0, 10.0).astype(np.float32)

    samp_e = gather_event_batch(idx_tr[::4], ev_pos, t_to_ptr, ev_mid, ev_feat_static, mid_all, np.zeros(D_EV, np.float32), np.ones(D_EV, np.float32))
    ev_mu = samp_e.mean(axis=(0, 1), keepdims=True).astype(np.float32)
    ev_sd = np.maximum(1e-4, samp_e.std(axis=(0, 1), keepdims=True)).astype(np.float32)

    q_alphas = torch.tensor([0.15, 0.50, 0.85], device="cuda", dtype=torch.float32)[None, :]
    y_t_all = torch.from_numpy(Y).cuda()
    x_t_all = torch.from_numpy(X_norm).cuda()

    models: list[EventSeqNet16] = []
    rng_np = np.random.default_rng(1010)
    bs = 768
    for s_i in range(n_seeds):
        torch.manual_seed(1010 + s_i * 77)
        mdl = EventSeqNet16().cuda()
        opt = torch.optim.AdamW(mdl.parameters(), lr=1.2e-3, weight_decay=2.5e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        for _ in range(epochs):
            mdl.train()
            perm = idx_tr[rng_np.permutation(len(idx_tr))]
            for b0 in range(0, len(perm), bs):
                bi = perm[b0 : b0 + bs]
                e_np = gather_event_batch(bi, ev_pos, t_to_ptr, ev_mid, ev_feat_static, mid_all, ev_mu, ev_sd)
                xb = x_t_all[torch.from_numpy(bi).cuda()]
                eb = torch.from_numpy(e_np).cuda()
                yb = y_t_all[torch.from_numpy(bi).cuda()]
                opt.zero_grad(set_to_none=True)
                pr = mdl(xb, eb)
                # Точный Pinball loss на [Q15, Q50, Q85] + BCEWithLogits на 13 вероятностях
                err_q = yb[:, :3] - pr[:, :3]
                loss_q = torch.maximum(q_alphas * err_q, (q_alphas - 1.0) * err_q).mean()
                loss_b = F.binary_cross_entropy_with_logits(pr[:, 3:], yb[:, 3:])
                loss = loss_q + loss_b
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                opt.step()
            sch.step()
        mdl.eval()
        models.append(mdl)

    # Purged Val Platt Calibration (на чистом окне между Train и OOS)
    va_raw_acc = np.zeros((len(idx_va), 16), dtype=np.float64)
    with torch.no_grad():
        for b0 in range(0, len(idx_va), 2048):
            bi = idx_va[b0 : b0 + 2048]
            e_np = gather_event_batch(bi, ev_pos, t_to_ptr, ev_mid, ev_feat_static, mid_all, ev_mu, ev_sd)
            xb = x_t_all[torch.from_numpy(bi).cuda()]
            eb = torch.from_numpy(e_np).cuda()
            acc = np.zeros((len(bi), 16), dtype=np.float64)
            for mdl in models:
                acc += mdl(xb, eb).cpu().numpy().astype(np.float64) / float(n_seeds)
            va_raw_acc[b0 : b0 + len(bi)] = acc

    y_va = Y[idx_va].astype(np.float64)
    cal_scale = np.ones(16, dtype=np.float32)
    cal_bias = np.zeros(16, dtype=np.float32)
    # 1) Quantile intercept shift на Purged Val (чтобы эмпирическая частота <= Q_alpha равнялась alpha)
    for qi, alpha in enumerate((0.15, 0.50, 0.85)):
        cal_bias[qi] = float(np.quantile(y_va[:, qi] - va_raw_acc[:, qi], alpha))
    # 2) Platt scaling на 13 вероятностных логитах
    for c in range(3, 16):
        z = np.clip(va_raw_acc[:, c], -20.0, 20.0)
        yt = y_va[:, c]
        pos_rate = float(yt.mean())
        if pos_rate < 0.002 or pos_rate > 0.998:
            continue
        zt = torch.tensor(z, device="cuda", dtype=torch.float64)
        ytt = torch.tensor(yt, device="cuda", dtype=torch.float64)
        a_p = torch.tensor(1.0, device="cuda", dtype=torch.float64, requires_grad=True)
        b_p = torch.tensor(0.0, device="cuda", dtype=torch.float64, requires_grad=True)
        opt_c = torch.optim.Adam([a_p, b_p], lr=0.05)
        for _ in range(90):
            opt_c.zero_grad()
            lc = torch.clamp(a_p, 0.55, 1.85) * zt + torch.clamp(b_p, -2.5, 2.5)
            loss_c = F.binary_cross_entropy_with_logits(lc, ytt)
            loss_c.backward()
            opt_c.step()
        cal_scale[c] = float(torch.clamp(a_p, 0.55, 1.85).item())
        cal_bias[c] = float(torch.clamp(b_p, -2.5, 2.5).item())

    return models, X_norm, x_mu, x_sd, ev_mu, ev_sd, cal_scale, cal_bias


def _load_world_raw_arrays(world: str, n_days: int = 21):
    lob_n = "rl_guard_lob_cache_600h_raw_with_self.npz" if world == "raw" else "rl_guard_lob_cache_600h.npz"
    obs_n = "rl_hybrid_market_obs_128d_raw_with_self.npz" if world == "raw" else "rl_hybrid_market_obs_128d.npz"
    lob = np.load(CACHE_DIR / lob_n, mmap_mode="r")
    obs128 = np.load(CACHE_DIR / obs_n, mmap_mode="r")["market_obs_128d"][SUBCENT_START:]
    l500 = np.load(CACHE_DIR / "rl_l500_safetrade_16d.npz", mmap_mode="r")["l500_ladder_16d"]
    n = min(len(lob["bid_p"]) - SUBCENT_START, len(obs128), len(l500))
    b1 = np.asarray(lob["bid_p"][SUBCENT_START : SUBCENT_START + n, 0], dtype=np.float32)
    a1 = np.asarray(lob["ask_p"][SUBCENT_START : SUBCENT_START + n, 0], dtype=np.float32)
    bq1 = np.asarray(lob["bid_q"][SUBCENT_START : SUBCENT_START + n, 0], dtype=np.float32)
    aq1 = np.asarray(lob["ask_q"][SUBCENT_START : SUBCENT_START + n, 0], dtype=np.float32)
    sv = np.asarray(lob["sell_vol"][SUBCENT_START : SUBCENT_START + n], dtype=np.float32)
    bv = np.asarray(lob["buy_vol"][SUBCENT_START : SUBCENT_START + n], dtype=np.float32)
    obs_n_arr = np.asarray(obs128[:n], dtype=np.float32)
    X = build_order4_causal_features(obs_n_arr, l500[:n], b1, a1, sv=sv, bv=bv)
    tg = build_order8_targets(b1, a1, bq1, sv, bv)
    Y = np.stack([
        tg["ret_900s"] * 100.0, tg["ret_900s"] * 100.0, tg["ret_900s"] * 100.0, tg["crash_900s"],
        tg["fill_b0"], tg["edge_pos"], tg["qsurv"], tg["p_knife_180s"],
        tg["p_adverse_fill_60s"], tg["p_carousel_win"], tg["p_dip35_win"], tg["p_dip80_win"],
        tg["p_bull_surge_900s"], tg["p_bull_pullback_win"], tg["p_rally_cont_300s"], tg["p_blowoff_top_300s"],
    ], axis=1).astype(np.float32)
    ev_pos, t_to_ptr, ev_mid, ev_feat_static = build_event_table_numba(b1, a1, bq1, aq1, sv, bv, obs_n_arr, X)
    mid_all = np.maximum(1e-4, 0.5 * (b1 + a1)).astype(np.float32)
    return X, Y, mid_all, ev_pos, t_to_ptr, ev_mid, ev_feat_static, n, n - n_days * DAY_SEC


def run_worker(world: str, day_start: int, day_end: int, out_part: Path) -> None:
    t0 = time.perf_counter()
    X, Y, mid_all, ev_pos, t_to_ptr, ev_mid, ev_feat_static, n, eval_start = _load_world_raw_arrays(world)
    n_folds = day_end - day_start
    preds = np.zeros((n_folds * DAY_SEC, 16), dtype=np.float32)

    for k, d_i in enumerate(range(day_start, day_end)):
        oos_s = eval_start + d_i * DAY_SEC
        oos_e = oos_s + DAY_SEC
        tr_start = max(14400, oos_s - 10 * DAY_SEC)
        tr_end = oos_s - 1860
        models, X_norm, x_mu, x_sd, ev_mu, ev_sd, cal_s, cal_b = _fit_fold_and_calibrate(
            X, Y, mid_all, ev_pos, t_to_ptr, ev_mid, ev_feat_static, tr_start, tr_end, tag=f"{world}_d{d_i}"
        )
        # OOS предсказание батчами по 4096
        oos_idx = np.arange(oos_s, oos_e, dtype=np.int64)
        out_day = np.zeros((DAY_SEC, 16), dtype=np.float32)
        x_t = torch.from_numpy(X_norm).cuda()
        with torch.no_grad():
            for b0 in range(0, len(oos_idx), 4096):
                bi = oos_idx[b0 : b0 + 4096]
                e_np = gather_event_batch(bi, ev_pos, t_to_ptr, ev_mid, ev_feat_static, mid_all, ev_mu, ev_sd)
                xb = x_t[torch.from_numpy(bi).cuda()]
                eb = torch.from_numpy(e_np).cuda()
                raw_acc = np.zeros((len(bi), 16), dtype=np.float32)
                for mdl in models:
                    raw_acc += mdl(xb, eb).cpu().numpy().astype(np.float32) / float(len(models))
                out_day[b0 : b0 + len(bi)] = apply_calibration_numpy(raw_acc, cal_s, cal_b)
        preds[k * DAY_SEC : (k + 1) * DAY_SEC] = out_day

        # Проверка паритета PyTorch vs NumPy на первом фолде
        if k == 0:
            pack = _export_pack(models, x_mu, x_sd, ev_mu, ev_sd, cal_s, cal_b)
            chk_idx = oos_idx[:128]
            e_chk = gather_event_batch(chk_idx, ev_pos, t_to_ptr, ev_mid, ev_feat_static, mid_all, np.zeros(D_EV, np.float32), np.ones(D_EV, np.float32))
            p_np = predict_eventseq16_numpy(X[chk_idx], e_chk, pack)
            md = float(np.max(np.abs(p_np - out_day[:128])))
            assert md < 1e-5, f"EventSeq PyTorch vs NumPy mismatch: {md}"
            print(f"  [{world.upper()} d{d_i}] crash_mean={out_day[:,3].mean():.4f} (true={Y[oos_s:oos_e,3].mean():.4f}) | PyTorch==NumPy max_diff={md:.2e}", flush=True)
        else:
            print(f"  [{world.upper()} d{d_i}] crash_mean={out_day[:,3].mean():.4f} (true={Y[oos_s:oos_e,3].mean():.4f})", flush=True)

    tmp = out_part.with_suffix(".tmp.npz")
    np.savez(tmp, preds=preds, eval_start_rel=np.int64(eval_start))
    tmp.replace(out_part)
    print(f"  [WORKER {world} {day_start}..{day_end-1}] DONE in {(time.perf_counter()-t0)/60:.2f}m", flush=True)


def train_live_head_pack() -> None:
    t0 = time.perf_counter()
    print("[LIVE HEAD] Training 3-seed Calibrated EventSeqNet16 on latest 10d (DEC)...", flush=True)
    X, Y, mid_all, ev_pos, t_to_ptr, ev_mid, ev_feat_static, n, _ = _load_world_raw_arrays("dec")
    tr_end = n - 1860
    tr_start = max(14400, n - 10 * DAY_SEC)
    models, X_norm, x_mu, x_sd, ev_mu, ev_sd, cal_s, cal_b = _fit_fold_and_calibrate(
        X, Y, mid_all, ev_pos, t_to_ptr, ev_mid, ev_feat_static, tr_start, tr_end, stride=6, n_seeds=3, epochs=14, tag="live"
    )
    pack = _export_pack(models, x_mu, x_sd, ev_mu, ev_sd, cal_s, cal_b)
    chk_idx = np.arange(n - 256, n, dtype=np.int64)
    e_raw = gather_event_batch(chk_idx, ev_pos, t_to_ptr, ev_mid, ev_feat_static, mid_all, np.zeros(D_EV, np.float32), np.ones(D_EV, np.float32))
    p_np = predict_eventseq16_numpy(X[chk_idx], e_raw, pack)
    with torch.no_grad():
        e_norm = gather_event_batch(chk_idx, ev_pos, t_to_ptr, ev_mid, ev_feat_static, mid_all, ev_mu, ev_sd)
        xb = torch.from_numpy(X_norm[chk_idx]).cuda()
        eb = torch.from_numpy(e_norm).cuda()
        raw_acc = np.zeros((len(chk_idx), 16), dtype=np.float32)
        for mdl in models:
            raw_acc += mdl(xb, eb).cpu().numpy().astype(np.float32) / float(len(models))
        p_pt = apply_calibration_numpy(raw_acc, cal_s, cal_b)
    md = float(np.max(np.abs(p_np - p_pt)))
    assert md < 1e-5, f"Live EventSeq PyTorch vs NumPy mismatch: {md}"
    out_p = LIVE_HEAD_DIR / "o10_eventseq16_3seed.npz"
    tmp_p = out_p.with_name(out_p.stem + "_tmp.npz")
    np.savez(tmp_p, **pack)
    tmp_p.replace(out_p)
    print(f"[LIVE HEAD] Saved {out_p} | PyTorch==NumPy max_diff={md:.2e} | elapsed={(time.perf_counter()-t0)/60:.2f}m", flush=True)


def run_master() -> None:
    t0 = time.perf_counter()
    for world in ("dec", "raw"):
        p0 = CACHE_DIR / f"_tmp_evseq_{world}_g0.npz"
        p1 = CACHE_DIR / f"_tmp_evseq_{world}_g1.npz"
        env0 = {**os.environ, "CUDA_VISIBLE_DEVICES": "0"}
        env1 = {**os.environ, "CUDA_VISIBLE_DEVICES": "1"}
        c0 = [sys.executable, "-u", __file__, "--worker", "--world", world, "--day-start", "0", "--day-end", "11", "--out", str(p0)]
        c1 = [sys.executable, "-u", __file__, "--worker", "--world", world, "--day-start", "11", "--day-end", "21", "--out", str(p1)]
        pr0 = subprocess.Popen(c0, env=env0)
        pr1 = subprocess.Popen(c1, env=env1)
        rc0, rc1 = pr0.wait(), pr1.wait()
        if rc0 != 0 or rc1 != 0:
            raise RuntimeError(f"EventSeq worker failed for {world}: rc0={rc0}, rc1={rc1}")
        d0, d1 = np.load(p0), np.load(p1)
        preds = np.concatenate([d0["preds"], d1["preds"]], axis=0)
        out = CACHE_DIR / f"order10_eventseq16_21d_{world}.npz"
        tmp = out.with_suffix(".tmp.npz")
        np.savez(tmp, preds=preds, eval_start_rel=d0["eval_start_rel"])
        tmp.replace(out)
        p0.unlink(missing_ok=True); p1.unlink(missing_ok=True)
        print(f"[MASTER] Merged {out} shape={preds.shape}", flush=True)

    # Финальный live-пакет обучаем на GPU 0
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    train_live_head_pack()
    print(f"[Order-10 EventSeqNet16 ALL DONE in {(time.perf_counter()-t0)/60:.2f}m]", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--live-only", action="store_true")
    ap.add_argument("--world", default="dec")
    ap.add_argument("--day-start", type=int, default=0)
    ap.add_argument("--day-end", type=int, default=21)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if args.live_only:
        train_live_head_pack()
    elif args.worker:
        run_worker(args.world, args.day_start, args.day_end, Path(args.out))
    else:
        run_master()
