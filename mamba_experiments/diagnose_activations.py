"""
Diagnostic: distribution of post-encoder activations on REAL CAPTURE-24 data.

Hypothesis: NaN after epoch 1 comes from rare extreme-activation windows
(specific participants / movement regimes) pushing Mamba's selective scan
into exp()-overflow. This script feeds all training sequences through the
(frozen) encoder + projection + LayerNorm and reports per-participant and
per-batch activation stats, so we can see whether the distribution has
fat-tail outliers that a warmup/lower-lr would survive but bf16 Mamba
would not.

Output: /path/to/data/logs/mamba_activation_diag.csv
        /path/to/data/logs/mamba_activation_diag.log
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from mamba_har import WindowEncoder
from train_mamba import SeqDataset, encode_labels


def main():
    datadir = '/path/to/data/mamba_data'
    logdir = '/path/to/data/logs'
    os.makedirs(logdir, exist_ok=True)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'device: {device}', flush=True)

    X = np.load(os.path.join(datadir, 'X_seq.npy'), mmap_mode='r')
    P = np.load(os.path.join(datadir, 'P_seq.npy'), allow_pickle=True)
    Y_str = np.load(os.path.join(datadir, 'Y_seq_Walmsley2020.npy'),
                    allow_pickle=True)
    classes = sorted(np.unique(Y_str).tolist())
    y_int_seq = encode_labels(Y_str, classes)
    print(f'X: {X.shape}  Y: {Y_str.shape}  P: {P.shape}', flush=True)

    train_ids = [f'P{i:03d}' for i in range(1, 101)]
    train_idx = np.where(np.isin(P, train_ids))[0]
    print(f'train sequences: {len(train_idx)}', flush=True)

    dataset = SeqDataset(X, y_int_seq, train_idx)
    loader = DataLoader(dataset, batch_size=8, shuffle=False,
                        num_workers=4, pin_memory=True)

    # Build only the encoder (WindowEncoder = harnet10 + proj 1024->128 + LN).
    # Put it in eval mode so BN uses frozen running stats, same as training.
    enc = WindowEncoder(d_model=128, freeze_encoder=True).to(device).eval()

    rows = []
    t0 = time.time()
    with torch.no_grad():
        for bi, (x, _y) in enumerate(loader):
            B, S, C, T = x.shape
            pid_slice = P[train_idx[bi*8:bi*8+B]]
            x = x.to(device, non_blocking=True)
            x_flat = x.reshape(B * S, C, T)
            h = enc(x_flat).view(B, S, -1)     # (B, S, 128)
            absh = h.abs()
            rows.append({
                'batch': bi,
                'pid_first': str(pid_slice[0]),
                'pid_last': str(pid_slice[-1]),
                'mean': float(h.mean().item()),
                'std': float(h.std().item()),
                'abs_max': float(absh.max().item()),
                'abs_p99': float(torch.quantile(absh.flatten(), 0.99).item()),
                'abs_p999': float(torch.quantile(absh.flatten(), 0.999).item()),
                'any_nan': bool(torch.isnan(h).any().item()),
                'any_inf': bool(torch.isinf(h).any().item()),
            })
            if bi % 50 == 0:
                print(f'  batch {bi}/{len(loader)}  '
                      f'abs_max={rows[-1]["abs_max"]:.2f}  '
                      f'p99={rows[-1]["abs_p99"]:.2f}  '
                      f'nan={rows[-1]["any_nan"]}  '
                      f'inf={rows[-1]["any_inf"]}  '
                      f'elapsed={time.time()-t0:.0f}s', flush=True)

    df = pd.DataFrame(rows)
    out = os.path.join(logdir, 'mamba_activation_diag.csv')
    df.to_csv(out, index=False)
    print(f'\nSaved to {out}', flush=True)

    # Summary
    print('\n=== SUMMARY (post-encoder + LN activations over train set) ===', flush=True)
    print(f'  n_batches: {len(df)}', flush=True)
    print(f'  any NaN in any batch: {df["any_nan"].any()}', flush=True)
    print(f'  any Inf in any batch: {df["any_inf"].any()}', flush=True)
    print(f'  abs_max overall:  median={df["abs_max"].median():.3f}  '
          f'p95={df["abs_max"].quantile(0.95):.3f}  '
          f'max={df["abs_max"].max():.3f}', flush=True)
    print(f'  abs_p999 overall: median={df["abs_p999"].median():.3f}  '
          f'p95={df["abs_p999"].quantile(0.95):.3f}  '
          f'max={df["abs_p999"].max():.3f}', flush=True)
    worst = df.nlargest(5, 'abs_max')[['batch', 'pid_first', 'pid_last',
                                      'abs_max', 'abs_p99', 'abs_p999']]
    print('\n  top-5 batches by abs_max:', flush=True)
    print(worst.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
