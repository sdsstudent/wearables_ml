"""
First MambaHAR training loop on CAPTURE-24 Walmsley2020.

Loads prepared sequences from /path/to/data/mamba_data/ and trains the
MambaHAR scaffold (harnet10 encoder frozen + Mamba sequence block + per-
position classifier head). Evaluates on P101-P151 held-out with the same
metrics used throughout the summative (balanced accuracy, macro F1).

Default run: Walmsley2020, 10 epochs, batch 8 sequences (60 windows each).

Output: /path/to/data/mamba_experiments/
  mamba_<annot>_model.pt
  mamba_<annot>_proba_holdout.npy    (N_test_windows, n_classes)
  mamba_<annot>_classes.npy
  mamba_<annot>_pred_holdout.npy
  mamba_<annot>_train_log.csv
"""
from __future__ import annotations

import argparse
import gc
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import balanced_accuracy_score, f1_score

sys.path.insert(0, os.path.dirname(__file__))
from mamba_har import MambaHAR, HAS_MAMBA


class SeqDataset(Dataset):
    """Wraps pre-chunked (N, S, 3, 300) X + (N, S) Y arrays.

    Two storage layouts are supported:
      - Direct: X is (N, S, 3, 300), accessed by row.
      - Flat + index: X_flat is (M, 3, 300) and seq_idx_flat is (N, S) into
        X_flat. Activated when seq_idx_flat is passed. Used for overlapping
        sequences (avoids storing redundant copies of shared windows).

    norm_mode:
      'per_window'      — z-score each 10s window independently (destroys
                          cross-window intensity contrast).
      'per_participant' — z-score by that participant's mean/std (preserves
                          sleep-vs-MVPA amplitude; controls for wrist
                          orientation and sensor calibration).
      'raw'             — no normalisation.
    """

    def __init__(self, X_mmap, y_int_seq, idx, norm_mode='per_window',
                 pid_per_seq=None, pid_to_mean=None, pid_to_std=None,
                 global_mean=None, global_std=None,
                 seq_idx_flat=None):
        self.X = X_mmap
        self.y = y_int_seq.astype(np.int64)
        self.idx = np.asarray(idx)
        self.norm_mode = norm_mode
        self.seq_idx_flat = seq_idx_flat    # (N, S) int if overlap mode else None
        if norm_mode == 'per_participant':
            assert pid_per_seq is not None and pid_to_mean is not None
            self.pid_per_seq = pid_per_seq
            self.pid_to_mean = pid_to_mean
            self.pid_to_std = pid_to_std
            self.global_mean = global_mean
            self.global_std = global_std

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        row = self.idx[i]
        if self.seq_idx_flat is not None:
            # Overlap mode: fetch each window from flat X via seq_idx row.
            flat_rows = self.seq_idx_flat[row]              # (S,) int
            x = np.asarray(self.X[flat_rows]).astype(np.float32)   # (S, 3, 300)
        else:
            x = np.asarray(self.X[row]).astype(np.float32) # (S, 3, 300)
        if self.norm_mode == 'per_window':
            x = (x - x.mean(axis=-1, keepdims=True)) / (x.std(axis=-1, keepdims=True) + 1e-6)
        elif self.norm_mode == 'per_participant':
            pid = self.pid_per_seq[row]
            mu = self.pid_to_mean.get(pid, self.global_mean)    # (3,)
            sd = self.pid_to_std.get(pid, self.global_std)      # (3,)
            x = (x - mu[None, :, None]) / (sd[None, :, None] + 1e-6)
        elif self.norm_mode == 'raw':
            pass
        else:
            raise ValueError(f'unknown norm_mode: {self.norm_mode}')
        y = self.y[row]
        return x, y


def encode_labels(y_str_seq, classes):
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    flat = np.asarray([cls_to_idx[c] for c in y_str_seq.reshape(-1)], dtype=np.int64)
    return flat.reshape(y_str_seq.shape)


def eval_predictions(model, loader, device, n_classes):
    """Run model on all sequences, return (N_windows,) predicted class + probs."""
    model.eval()
    all_probs = []
    use_amp = torch.cuda.is_available()
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
                logits = model(x)
            p = torch.softmax(logits.float(), dim=-1)
            all_probs.append(p.cpu().numpy())
    probs = np.concatenate(all_probs, axis=0)          # (N, S, C)
    return probs


def main(annot, epochs, batch_size, lr, d_model, n_layers, device_idx,
         datadir, outdir, freeze_encoder, num_workers, norm_mode, tag):
    os.makedirs(outdir, exist_ok=True)
    device = torch.device(f'cuda:{device_idx}' if torch.cuda.is_available() else 'cpu')
    print(f'device: {device} {torch.cuda.get_device_name(device) if torch.cuda.is_available() else ""}',
          flush=True)
    print(f'mamba-ssm available: {HAS_MAMBA}', flush=True)

    # Detect overlap mode: datadir has seq_idx.npy but no X_seq.npy
    overlap_mode = (os.path.exists(os.path.join(datadir, 'seq_idx.npy')) and
                    not os.path.exists(os.path.join(datadir, 'X_seq.npy')))
    if overlap_mode:
        import json as _json
        meta = _json.load(open(os.path.join(datadir, 'meta.json')))
        src_dir = meta['src_dir']
        # Load source X_seq, reshape to flat (M, 3, 300) for index-based access
        X_src = np.load(os.path.join(src_dir, 'X_seq.npy'), mmap_mode='r')
        X = X_src.reshape(-1, X_src.shape[-2], X_src.shape[-1])
        seq_idx_flat = np.load(os.path.join(datadir, 'seq_idx.npy'))
        P = np.load(os.path.join(datadir, 'P_seq.npy'), allow_pickle=True)
        Y_str = np.load(os.path.join(datadir, f'Y_seq_{annot}.npy'), allow_pickle=True)
        print(f'[overlap mode] X_flat: {X.shape}  seq_idx: {seq_idx_flat.shape}  '
              f'P_seq: {P.shape}  src={src_dir}', flush=True)
    else:
        X = np.load(os.path.join(datadir, 'X_seq.npy'), mmap_mode='r')
        seq_idx_flat = None
        P = np.load(os.path.join(datadir, 'P_seq.npy'), allow_pickle=True)
        Y_str = np.load(os.path.join(datadir, f'Y_seq_{annot}.npy'), allow_pickle=True)
        print(f'X_seq: {X.shape}  Y_seq: {Y_str.shape}  P_seq: {P.shape}', flush=True)

    classes = sorted(np.unique(Y_str).tolist())
    y_int_seq = encode_labels(Y_str, classes)
    print(f'classes: {classes}', flush=True)

    train_ids = [f'P{i:03d}' for i in range(1, 101)]
    train_mask = np.isin(P, train_ids)
    train_idx = np.where(train_mask)[0]
    test_idx = np.where(~train_mask)[0]
    print(f'train sequences: {len(train_idx)}  test sequences: {len(test_idx)}', flush=True)

    # Optional per-participant normalisation stats. In overlap mode, fall back
    # to the source mamba_data dir for participant_stats.npz.
    pid_to_mean, pid_to_std, global_mean, global_std = {}, {}, None, None
    if norm_mode == 'per_participant':
        stats_dir = datadir
        stats_path = os.path.join(stats_dir, 'participant_stats.npz')
        if not os.path.exists(stats_path) and overlap_mode:
            import json as _json2
            meta2 = _json2.load(open(os.path.join(datadir, 'meta.json')))
            stats_dir = meta2['src_dir']
            stats_path = os.path.join(stats_dir, 'participant_stats.npz')
        stats = np.load(stats_path, allow_pickle=True)
        pids_stats = stats['pids']
        means = stats['means']
        stds = stats['stds']
        pid_to_mean = {str(p): means[i] for i, p in enumerate(pids_stats)}
        pid_to_std = {str(p): stds[i] for i, p in enumerate(pids_stats)}
        global_mean = stats['global_mean']
        global_std = stats['global_std']
        print(f'[norm_mode=per_participant] loaded stats for {len(pid_to_mean)} '
              f'participants from {stats_dir}', flush=True)

    def make_ds(idx):
        return SeqDataset(X, y_int_seq, idx, norm_mode=norm_mode,
                          pid_per_seq=P, pid_to_mean=pid_to_mean,
                          pid_to_std=pid_to_std, global_mean=global_mean,
                          global_std=global_std, seq_idx_flat=seq_idx_flat)

    train_set = make_ds(train_idx)
    test_set = make_ds(test_idx)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True,
                              persistent_workers=num_workers > 0, drop_last=False)
    test_loader = DataLoader(test_set, batch_size=batch_size * 2, shuffle=False,
                             num_workers=num_workers, pin_memory=True,
                             persistent_workers=num_workers > 0, drop_last=False)

    model = MambaHAR(num_classes=len(classes), d_model=d_model,
                     n_layers=n_layers, freeze_encoder=freeze_encoder).to(device)
    print(f'model kind: {model.block_kind}', flush=True)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f'trainable params: {n_trainable:,} / total {n_total:,}', flush=True)

    optim = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                              lr=lr, weight_decay=1e-4)
    # Linear warmup for the first `warmup_steps` optimizer steps, then constant.
    # Addresses Mamba's sensitivity to large initial updates on the selective-scan
    # state — without warmup, step 1 of epoch 2 can kick the state into overflow.
    warmup_steps = 500
    def lr_lambda(step):
        return min(1.0, (step + 1) / warmup_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda=lr_lambda)
    loss_fn = nn.CrossEntropyLoss()
    # Mixed precision: bf16 is safer than fp16 for Mamba (wider dynamic range,
    # no gradient scaler needed, avoids selective-scan overflow). L40S/A100
    # both support bf16 natively.
    use_amp = torch.cuda.is_available()
    amp_dtype = torch.bfloat16

    log = []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        total_loss, n_samples, n_skipped = 0.0, 0, 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)                  # (B, S)
            optim.zero_grad()
            with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
                logits = model(x)                                # (B, S, C)
                loss = loss_fn(logits.reshape(-1, len(classes)), y.reshape(-1))
            if not torch.isfinite(loss):
                n_skipped += 1
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optim.step()
            sched.step()
            B = y.shape[0]
            total_loss += loss.item() * B
            n_samples += B
        avg_loss = total_loss / max(n_samples, 1)
        log.append({'epoch': ep, 'loss': avg_loss, 'skipped': n_skipped,
                    'elapsed': time.time() - t0})
        print(f'  epoch {ep}/{epochs}  loss={avg_loss:.4f}  '
              f'skipped={n_skipped}  elapsed={time.time()-t0:.0f}s',
              flush=True)

    # Held-out evaluation
    print('\nPredicting on held-out…', flush=True)
    probs = eval_predictions(model, test_loader, device, len(classes))  # (N_test, S, C)
    preds = probs.argmax(axis=-1)                                       # (N_test, S)
    y_true = y_int_seq[test_idx]                                        # (N_test, S)

    # Flatten across all test windows
    flat_true = y_true.reshape(-1)
    flat_pred = preds.reshape(-1)
    flat_probs = probs.reshape(-1, len(classes))
    bacc = balanced_accuracy_score(flat_true, flat_pred)
    mF1 = f1_score(flat_true, flat_pred, average='macro')
    print(f'held-out ({annot}, {len(flat_true):,} windows): bacc={bacc:.4f}  macroF1={mF1:.4f}',
          flush=True)

    # Save artefacts. When `tag` is non-empty the filenames embed it so that
    # multiple configurations can coexist in the same outdir (e.g. per_participant
    # vs per_window baselines) without overwriting each other.
    stem = f'mamba_{annot}' if not tag else f'mamba_{annot}_{tag}'
    torch.save(model.state_dict(), os.path.join(outdir, f'{stem}_model.pt'))
    np.save(os.path.join(outdir, f'{stem}_proba_holdout.npy'), flat_probs)
    np.save(os.path.join(outdir, f'{stem}_pred_holdout.npy'),
            np.asarray(classes)[flat_pred])
    np.save(os.path.join(outdir, f'{stem}_classes.npy'),
            np.asarray(classes, dtype=object))
    pd.DataFrame(log).to_csv(os.path.join(outdir, f'{stem}_train_log.csv'),
                             index=False)
    print(f'Saved to {outdir}', flush=True)

    del model, train_loader, test_loader
    torch.cuda.empty_cache()
    gc.collect()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--annot', default='Walmsley2020')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--d_model', type=int, default=128)
    parser.add_argument('--n_layers', type=int, default=4)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--datadir', default='/path/to/data/mamba_data')
    parser.add_argument('--outdir', default='/path/to/data/mamba_experiments')
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--freeze_encoder', action='store_true', default=True)
    parser.add_argument('--unfreeze_encoder', dest='freeze_encoder', action='store_false')
    parser.add_argument('--norm_mode', default='per_window',
                        choices=['per_window', 'per_participant', 'raw'])
    parser.add_argument('--tag', default='',
                        help='suffix for output filenames (leave empty for default)')
    args = parser.parse_args()
    main(args.annot, args.epochs, args.batch_size, args.lr, args.d_model,
         args.n_layers, args.device, args.datadir, args.outdir,
         args.freeze_encoder, args.num_workers, args.norm_mode, args.tag)
