"""
Shuffle-diagnostic for Mamba: does the trained model actually use sequence
context, or is it operating as an expensive per-window classifier?

Loads trained Mamba weights, runs two inference passes on held-out test:
  (a) normal-order  — current bacc = 0.7552
  (b) shuffled      — shuffle the 60 windows along the S axis per sequence

Interpretation:
  - If (b) << (a)  → Mamba IS using context. Further sequence-model tuning
    (warmup, d_model, more epochs) can raise the ceiling.
  - If (b) ≈ (a)   → Mamba is effectively per-window. Architectural fixes
    won't help until input representation is fixed (per-window z-score
    destroys absolute intensity; non-overlapping sequences under-sample).

Uses a fixed seed for the shuffle so the result is reproducible.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import balanced_accuracy_score, f1_score

sys.path.insert(0, os.path.dirname(__file__))
from mamba_har import MambaHAR
from train_mamba import SeqDataset, encode_labels


def run_inference(model, loader, device, shuffle_within_seq=False, seed=42):
    model.eval()
    all_probs = []
    rng = np.random.default_rng(seed)
    with torch.no_grad():
        for x, _y in loader:
            if shuffle_within_seq:
                # x: (B, S, C, T). Permute along S axis independently per batch item.
                B, S = x.shape[:2]
                for bi in range(B):
                    perm = rng.permutation(S)
                    x[bi] = x[bi][perm]
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16,
                                    enabled=torch.cuda.is_available()):
                logits = model(x)
            p = torch.softmax(logits.float(), dim=-1)
            all_probs.append(p.cpu().numpy())
    return np.concatenate(all_probs, axis=0)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--tag', default='',
                        help='model tag suffix (empty → baseline per_window model)')
    parser.add_argument('--norm_mode', default='per_window',
                        choices=['per_window', 'per_participant', 'raw'])
    args = parser.parse_args()

    # Assumes CUDA_DEVICE_ORDER=PCI_BUS_ID + CUDA_VISIBLE_DEVICES=<physical>
    # is set by the launcher (see memory: reference_gpu_numbering.md).
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'device: {device}  tag={args.tag!r}  norm_mode={args.norm_mode}', flush=True)

    datadir = '/path/to/data/mamba_data'
    stem = 'mamba_Walmsley2020' if not args.tag else f'mamba_Walmsley2020_{args.tag}'
    ckpt = f'/path/to/data/mamba_experiments/{stem}_model.pt'

    X = np.load(os.path.join(datadir, 'X_seq.npy'), mmap_mode='r')
    P = np.load(os.path.join(datadir, 'P_seq.npy'), allow_pickle=True)
    Y_str = np.load(os.path.join(datadir, 'Y_seq_Walmsley2020.npy'), allow_pickle=True)
    classes = sorted(np.unique(Y_str).tolist())
    y_int_seq = encode_labels(Y_str, classes)

    train_ids = [f'P{i:03d}' for i in range(1, 101)]
    test_idx = np.where(~np.isin(P, train_ids))[0]
    print(f'test sequences: {len(test_idx)}', flush=True)

    model = MambaHAR(num_classes=len(classes), d_model=128,
                     n_layers=4, freeze_encoder=True).to(device)
    state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state)
    print(f'loaded ckpt from {ckpt}', flush=True)

    # Dataset with optional per-participant normalization to match training.
    pid_to_mean, pid_to_std, global_mean, global_std = {}, {}, None, None
    if args.norm_mode == 'per_participant':
        stats = np.load(os.path.join(datadir, 'participant_stats.npz'),
                        allow_pickle=True)
        pids_stats = stats['pids']
        means = stats['means']
        stds = stats['stds']
        pid_to_mean = {str(p): means[i] for i, p in enumerate(pids_stats)}
        pid_to_std = {str(p): stds[i] for i, p in enumerate(pids_stats)}
        global_mean = stats['global_mean']
        global_std = stats['global_std']

    test_set = SeqDataset(X, y_int_seq, test_idx, norm_mode=args.norm_mode,
                          pid_per_seq=P, pid_to_mean=pid_to_mean,
                          pid_to_std=pid_to_std, global_mean=global_mean,
                          global_std=global_std)
    loader = DataLoader(test_set, batch_size=16, shuffle=False,
                        num_workers=4, pin_memory=True)

    y_true_flat = y_int_seq[test_idx].reshape(-1)

    for label, shuffle in [('normal', False), ('shuffled', True)]:
        probs = run_inference(model, loader, device, shuffle_within_seq=shuffle)
        pred_flat = probs.argmax(-1).reshape(-1)
        bacc = balanced_accuracy_score(y_true_flat, pred_flat)
        mF1 = f1_score(y_true_flat, pred_flat, average='macro')
        print(f'\n[{label}]  bacc={bacc:.4f}  macroF1={mF1:.4f}', flush=True)


if __name__ == '__main__':
    main()
