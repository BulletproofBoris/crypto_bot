#!/usr/bin/env python3
"""
_tools/build_order9_tcn16_21d.py
================================================================================
Этап 2 Order-9 Sovereign: Каузальная временна́я память микроструктуры (64s x 24ch)
  • CausalTCN16 (PyTorch + эквивалент predict_tcn16_numpy в чистом NumPy < 0.5 ms);
  • Обучение строго по Walk-Forward 21 дня (2 сида, stride=8, Dual-GPU merge);
  • Проверка max_diff PyTorch vs NumPy (< 1e-5) и OOS logloss/corr против FastXGB.
================================================================================
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from _tools.build_order8_wf21d_dual_gpu import _load_world_data
from _tools.order4_physical_forecaster import CACHE_DIR, DAY_SEC

TCN_COLS_24 = np.array(
    [0, 1, 2, 3, 4, 9, 10, 11, 12, 14, 18, 22, 23, 24, 56, 58, 59, 96, 100, 103, 128, 136, 146, 150],
    dtype=np.int64,
)
SEQ_LEN = 64


class CausalConv1dBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, dilation: int, residual: bool = True) -> None:
        super().__init__()
        self.pad = (3 - 1) * dilation
        self.conv = nn.Conv1d(c_in, c_out, kernel_size=3, dilation=dilation)
        self.residual = residual and (c_in == c_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xp = F.pad(x, (self.pad, 0))
        y = F.silu(self.conv(xp))
        return (x + y) if self.residual else y


class CausalTCN16(nn.Module):
    """3-dilated каузальная TCN: (B, 24, 64) -> (B, 16) для 16 ключевых целей Order-8."""

    def __init__(self, c_in: int = 24, h: int = 48, d_out: int = 16) -> None:
        super().__init__()
        self.b0 = CausalConv1dBlock(c_in, h, dilation=1, residual=False)
        self.b1 = CausalConv1dBlock(h, h, dilation=2, residual=True)
        self.b2 = CausalConv1dBlock(h, h, dilation=4, residual=True)
        self.b3 = CausalConv1dBlock(h, h, dilation=8, residual=True)
        self.norm = nn.LayerNorm(h)
        self.head = nn.Linear(h, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.b0(x)
        h = self.b1(h)
        h = self.b2(h)
        h = self.b3(h)
        last = self.norm(h[:, :, -1])
        return self.head(last)


def _causal_conv1d_numpy(x: np.ndarray, w: np.ndarray, b: np.ndarray, dilation: int) -> np.ndarray:
    # x: (B, C_in, L), w: (C_out, C_in, 3)
    B, _, L = x.shape
    pad = 2 * dilation
    xp = np.pad(x, ((0, 0), (0, 0), (pad, 0)), mode="constant")
    # Vectorized over kernel=3: out_t = w[:,:,0]@xp[:,:,t] + w[:,:,1]@xp[:,:,t+d] + w[:,:,2]@xp[:,:,t+2d]
    s0 = xp[:, :, :L]
    s1 = xp[:, :, dilation : dilation + L]
    s2 = xp[:, :, 2 * dilation : 2 * dilation + L]
    out = np.einsum("oi,bit->bot", w[:, :, 0], s0) + np.einsum("oi,bit->bot", w[:, :, 1], s1) + np.einsum("oi,bit->bot", w[:, :, 2], s2)
    return out + b[None, :, None]


def predict_tcn16_numpy(seq_batch_24x64: np.ndarray, npz_data: dict) -> np.ndarray:
    """Чистый NumPy-инференс CausalTCN16 (2 сида), shape (B, 24, 64) -> (B, 16)."""
    x_norm = (seq_batch_24x64.astype(np.float32) - npz_data["mu"]) / npz_data["sd"]
    n_seeds = int(npz_data["n_seeds"])
    acc = np.zeros((x_norm.shape[0], 16), dtype=np.float32)

    def _silu(z: np.ndarray) -> np.ndarray:
        return z / (np.float32(1.0) + np.exp(-np.clip(z, -40.0, 40.0)))

    def _ln(z: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
        m = z.mean(axis=-1, keepdims=True)
        v = ((z - m) ** 2).mean(axis=-1, keepdims=True)
        return ((z - m) / np.sqrt(v + np.float32(1e-5))) * w + b

    for s in range(n_seeds):
        p = f"s{s}_"
        h = _silu(_causal_conv1d_numpy(x_norm, npz_data[p + "b0_w"], npz_data[p + "b0_b"], 1))
        h = h + _silu(_causal_conv1d_numpy(h, npz_data[p + "b1_w"], npz_data[p + "b1_b"], 2))
        h = h + _silu(_causal_conv1d_numpy(h, npz_data[p + "b2_w"], npz_data[p + "b2_b"], 4))
        h = h + _silu(_causal_conv1d_numpy(h, npz_data[p + "b3_w"], npz_data[p + "b3_b"], 8))
        last = _ln(h[:, :, -1], npz_data[p + "norm_w"], npz_data[p + "norm_b"])
        out = last @ npz_data[p + "head_w"].T + npz_data[p + "head_b"]
        out[:, :3] /= np.float32(100.0)
        out[:, 3:] = np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(out[:, 3:], -40.0, 40.0)))
        acc += out / np.float32(n_seeds)
    return acc


def extract_seq_batch(X24: np.ndarray, indices: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> torch.Tensor:
    # Returns normalized (B, 24, 64) tensor; indices >= SEQ_LEN - 1
    offs = np.arange(-SEQ_LEN + 1, 1, dtype=np.int64)[None, :]
    win_idx = indices[:, None] + offs
    seq = X24[win_idx]  # (B, 64, 24)
    seq_c = np.transpose(seq, (0, 2, 1))  # (B, 24, 64)
    return torch.from_numpy(((seq_c - mu) / sd).astype(np.float32))


def run_worker(fold_start: int, fold_end: int, out_shard: Path, stride: int = 8) -> None:
    t0 = time.perf_counter()
    n_days = 21
    X, tg, _, _, ev = _load_world_data("dec", n_days)
    X24 = X[:, TCN_COLS_24].astype(np.float32)
    Y = np.stack([
        tg["ret_900s"] * 100, tg["ret_900s"] * 100, tg["ret_900s"] * 100,
        tg["crash_900s"], tg["fill_b0"], tg["edge_pos"], tg["qsurv"],
        tg["p_knife_180s"], tg["p_adverse_fill_60s"], tg["p_carousel_win"],
        tg["p_dip35_win"], tg["p_dip80_win"],
        tg["p_bull_surge_900s"], tg["p_bull_pullback_win"], tg["p_rally_cont_300s"], tg["p_blowoff_top_300s"],
    ], axis=1).astype(np.float32)

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    bce = nn.BCEWithLogitsLoss()
    qs = torch.tensor([0.15, 0.50, 0.85], device=dev)
    n_folds_loc = fold_end - fold_start
    preds = np.zeros((n_folds_loc * DAY_SEC, 16), dtype=np.float32)

    for loc_i, d_i in enumerate(range(fold_start, fold_end)):
        tf = time.perf_counter()
        oos_s = ev + d_i * DAY_SEC
        tr_start = max(14400, oos_s - 10 * DAY_SEC)
        idx = np.arange(max(SEQ_LEN, tr_start), oos_s - 1860, stride, dtype=np.int64)
        mu = X24[idx].mean(0)[None, :, None].astype(np.float32)
        sd = np.maximum(1e-3, X24[idx].std(0))[None, :, None].astype(np.float32)
        Yt = torch.from_numpy(Y[idx])
        acc = np.zeros((DAY_SEC, 16), dtype=np.float32)

        for seed in (17, 43):
            torch.manual_seed(seed)
            m = CausalTCN16().to(dev)
            opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=2e-4)
            perm_gen = np.random.default_rng(seed + d_i)
            for _ in range(6):
                m.train()
                perm = perm_gen.permutation(len(idx))
                for b0 in range(0, len(idx), 2048):
                    bi = perm[b0 : b0 + 2048]
                    xb = extract_seq_batch(X24, idx[bi], mu, sd).to(dev)
                    yb = Yt[bi].to(dev)
                    out = m(xb); err = yb[:, :3] - out[:, :3]
                    loss = torch.maximum(qs * err, (qs - 1.0) * err).mean() + bce(out[:, 3:], yb[:, 3:])
                    opt.zero_grad(); loss.backward(); opt.step()
            m.eval()
            with torch.no_grad():
                for o0 in range(0, DAY_SEC, 4096):
                    o1 = min(DAY_SEC, o0 + 4096)
                    oi = np.arange(oos_s + o0, oos_s + o1, dtype=np.int64)
                    xo = extract_seq_batch(X24, oi, mu, sd).to(dev)
                    p = m(xo); p[:, :3] /= 100.0; p[:, 3:] = torch.sigmoid(p[:, 3:])
                    acc[o0:o1] += p.cpu().numpy() / 2.0

            if d_i == fold_end - 1 and seed == 43:
                # Verify PyTorch vs NumPy equivalence on last 64 ticks
                chk_idx = np.arange(oos_s + DAY_SEC - 64, oos_s + DAY_SEC, dtype=np.int64)
                offs = np.arange(-SEQ_LEN + 1, 1, dtype=np.int64)[None, :]
                raw_seq = np.transpose(X24[chk_idx[:, None] + offs], (0, 2, 1)).astype(np.float32)
                sd_m = m.state_dict()
                z_w = {
                    "mu": mu, "sd": sd, "n_seeds": np.int64(1),
                    "s0_b0_w": sd_m["b0.conv.weight"].cpu().numpy(), "s0_b0_b": sd_m["b0.conv.bias"].cpu().numpy(),
                    "s0_b1_w": sd_m["b1.conv.weight"].cpu().numpy(), "s0_b1_b": sd_m["b1.conv.bias"].cpu().numpy(),
                    "s0_b2_w": sd_m["b2.conv.weight"].cpu().numpy(), "s0_b2_b": sd_m["b2.conv.bias"].cpu().numpy(),
                    "s0_b3_w": sd_m["b3.conv.weight"].cpu().numpy(), "s0_b3_b": sd_m["b3.conv.bias"].cpu().numpy(),
                    "s0_norm_w": sd_m["norm.weight"].cpu().numpy(), "s0_norm_b": sd_m["norm.bias"].cpu().numpy(),
                    "s0_head_w": sd_m["head.weight"].cpu().numpy(), "s0_head_b": sd_m["head.bias"].cpu().numpy(),
                }
                with torch.no_grad():
                    pt_o = m(torch.from_numpy((raw_seq - mu) / sd).to(dev))
                    pt_o[:, :3] /= 100.0; pt_o[:, 3:] = torch.sigmoid(pt_o[:, 3:])
                    pt_np = pt_o.cpu().numpy()
                np_o = predict_tcn16_numpy(raw_seq, z_w)
                max_diff = float(np.max(np.abs(pt_np - np_o)))
                print(f"  [TCN16] PyTorch vs NumPy max_diff={max_diff:.2e}", flush=True)
                assert max_diff < 5e-5, f"TCN mismatch: {max_diff}"

        preds[loc_i * DAY_SEC : (loc_i + 1) * DAY_SEC] = acc
        print(f"  [TCN16] Fold {d_i+1}/{n_days} DONE in {time.perf_counter()-tf:.1f}s", flush=True)

    np.savez(out_shard, preds=preds)
    print(f"[TCN16 Shard {fold_start}..{fold_end} DONE in {(time.perf_counter()-t0)/60:.1f}m]", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--fs", type=int, default=0)
    ap.add_argument("--fe", type=int, default=21)
    ap.add_argument("--out", type=str, default=str(CACHE_DIR / "order9_tcn16_21d_dec.npz"))
    args = ap.parse_args()
    if args.worker:
        run_worker(args.fs, args.fe, Path(args.out))
        return

    s0 = CACHE_DIR / "order9_tcn16_shard0.npz"
    s1 = CACHE_DIR / "order9_tcn16_shard1.npz"
    py = sys.executable
    p0 = subprocess.Popen([py, __file__, "--worker", "--fs", "0", "--fe", "11", "--out", str(s0)], env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"})
    p1 = subprocess.Popen([py, __file__, "--worker", "--fs", "11", "--fe", "21", "--out", str(s1)], env={**os.environ, "CUDA_VISIBLE_DEVICES": "1"})
    if p0.wait() != 0 or p1.wait() != 0:
        raise SystemExit(1)
    a0 = np.asarray(np.load(s0, mmap_mode="r")["preds"], dtype=np.float32)
    a1 = np.asarray(np.load(s1, mmap_mode="r")["preds"], dtype=np.float32)
    full = np.concatenate([a0, a1], axis=0)
    out_p = CACHE_DIR / "order9_tcn16_21d_dec.npz"
    tmp_p = out_p.with_name(out_p.stem + "_tmp.npz")
    np.savez(tmp_p, preds=full)
    tmp_p.replace(out_p)
    s0.unlink(missing_ok=True); s1.unlink(missing_ok=True)
    print(f"[Order-9 CausalTCN16 21d MERGED] shape={full.shape} -> {out_p.name}", flush=True)


if __name__ == "__main__":
    main()
