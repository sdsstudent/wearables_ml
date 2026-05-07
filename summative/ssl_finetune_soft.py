"""
SSL fine-tune with temporal label smoothing at boundary zones.

New arm: 'boundary_soft' —
  - Windows with distance_to_boundary > 20s  → hard label (one-hot)
  - Windows with distance_to_boundary ≤ 20s  → soft label, 0.5 on own class,
    0.5 on the class on the other side of the nearest boundary

This directly addresses the geometric displacement mechanism (§4.2): in the
uncertainty zone around each annotated boundary, the true class could be
either the pre-transition or post-transition activity. Instead of committing
to either (hard label would be wrong for the displaced half of the zone),
soften to a 50/50 mixture. No heuristic about displacement direction — the
mixture hedges symmetrically.

Trained on SSL harnet10 with cross-entropy against soft targets (KL-style).

This script writes to /path/to/data/intervention/ssl_boundary_soft_*.npy
alongside existing arms, so bootstrap_eval.py can include it.
"""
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
from scipy.signal import resample_poly

sys.path.insert(0, os.path.dirname(__file__))
from flag_analysis_utils import load_analysis_df  # noqa: E402


WALMSLEY_CLASSES = ['light', 'moderate-vigorous', 'sedentary', 'sleep']


def downsample_100_to_30hz(x):
    return resample_poly(x, up=3, down=10, axis=0)


class SoftLabelDataset(Dataset):
    def __init__(self, X_mmap, idx, soft_labels, weights):
        self.X = X_mmap
        self.idx = idx
        self.soft = soft_labels.astype(np.float32)
        self.w = weights.astype(np.float32)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        row = self.idx[i]
        x = np.asarray(self.X[row])
        x = downsample_100_to_30hz(x)
        x = (x - x.mean(axis=0, keepdims=True)) / (x.std(axis=0, keepdims=True) + 1e-6)
        x = x.T.astype(np.float32)
        return x, self.soft[i], self.w[i]


def build_boundary_soft_labels(y_int, distance, P, n_classes, zone_sec=20.0):
    """Soft labels for boundary zones. Returns (n, n_classes) float matrix."""
    n = len(y_int)
    soft = np.zeros((n, n_classes), dtype=np.float32)

    # Hard labels first
    soft[np.arange(n), y_int] = 1.0

    zone = distance <= zone_sec
    zone_idx = np.where(zone)[0]
    print(f'  boundary zone (≤ {zone_sec}s): {len(zone_idx):,} / {n:,} '
          f'({100*len(zone_idx)/n:.1f}% of train)', flush=True)

    scan_radius = 5  # windows
    blended = 0
    for i in zone_idx:
        my_class = y_int[i]
        pid = P[i]

        right_class = None
        for j in range(i + 1, min(i + 1 + scan_radius, n)):
            if P[j] != pid:
                break
            if y_int[j] != my_class:
                right_class = (y_int[j], j - i)
                break

        left_class = None
        for j in range(i - 1, max(i - 1 - scan_radius, -1), -1):
            if P[j] != pid:
                break
            if y_int[j] != my_class:
                left_class = (y_int[j], i - j)
                break

        other = None
        if right_class and left_class:
            other = right_class[0] if right_class[1] <= left_class[1] else left_class[0]
        elif right_class:
            other = right_class[0]
        elif left_class:
            other = left_class[0]

        if other is not None and other != my_class:
            soft[i, :] = 0.0
            soft[i, my_class] = 0.5
            soft[i, other] = 0.5
            blended += 1

    print(f'  boundary-zone windows with non-own class neighbour: {blended:,} '
          f'({100*blended/n:.2f}% of train windows softened)', flush=True)

    return soft


def load_harnet10(device, num_classes):
    model = torch.hub.load(
        'OxWearables/ssl-wearables', 'harnet10',
        class_num=num_classes, pretrained=True, trust_repo=True,
    )
    return model.to(device)


def train_one_epoch(model, loader, optim, device):
    model.train()
    total_loss = 0.0
    total_w = 0.0
    for x, soft_y, w in loader:
        x = x.to(device, non_blocking=True)
        soft_y = soft_y.to(device, non_blocking=True)
        w = w.to(device, non_blocking=True)
        optim.zero_grad()
        logits = model(x)
        log_probs = torch.log_softmax(logits, dim=1)
        per_sample = -(soft_y * log_probs).sum(dim=1)
        w_sum = w.sum()
        loss = (per_sample * w).sum() / (w_sum + 1e-8)
        loss.backward()
        optim.step()
        total_loss += loss.item() * w_sum.item()
        total_w += w_sum.item()
    return total_loss / max(total_w, 1)


@torch.no_grad()
def predict(model, X_mmap, idx, device, batch_size=512, num_classes=4):
    model.eval()
    probs = np.zeros((len(idx), num_classes), dtype=np.float32)
    for start in range(0, len(idx), batch_size):
        rows = idx[start:start + batch_size]
        x = np.stack([downsample_100_to_30hz(np.asarray(X_mmap[r])) for r in rows]).astype(np.float32)
        x = (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-6)
        x = np.transpose(x, (0, 2, 1))
        x = torch.from_numpy(x).to(device)
        logits = model(x)
        probs[start:start + batch_size] = torch.softmax(logits, dim=1).cpu().numpy()
    return probs


def main(annot, epochs, batch_size, lr, n_jobs, device_idx, zone_sec, arm_name):
    device = torch.device(f'cuda:{device_idx}' if torch.cuda.is_available() else 'cpu')
    print(f'device: {device}', flush=True)

    datadir = '/path/to/data/prepared_data'
    intdir = '/path/to/data/intervention'
    os.makedirs(intdir, exist_ok=True)

    out_path = os.path.join(intdir, f'ssl_{arm_name}_proba_{annot}.npy')
    if os.path.exists(out_path):
        print(f'[{arm_name}] SKIP (already saved at {out_path})', flush=True)
        return

    df_all = load_analysis_df(annot=annot)
    train_ids = [f'P{i:03d}' for i in range(1, 101)]
    df_train = df_all[df_all['participant'].isin(train_ids)].reset_index(drop=True)

    X = np.load(os.path.join(datadir, 'X.npy'), mmap_mode='r')
    P = np.load(os.path.join(datadir, 'P.npy'))
    y_str = np.load(os.path.join(datadir, f'Y_{annot}.npy'), allow_pickle=True)
    distance = np.load(os.path.join(datadir, 'window_distance_to_boundary.npy'))

    classes = WALMSLEY_CLASSES if annot == 'Walmsley2020' else sorted(np.unique(y_str).tolist())
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_int = np.asarray([cls_to_idx[c] for c in y_str], dtype=np.int64)

    train_mask = np.isin(P, train_ids)
    test_mask = ~train_mask
    train_idx = np.where(train_mask)[0]
    test_idx = np.where(test_mask)[0]

    print(f'[setup] train {len(train_idx):,}  test {len(test_idx):,}  classes {classes}',
          flush=True)

    t0 = time.time()
    print(f'[{arm_name}] building soft labels (zone ≤ {zone_sec}s)…', flush=True)
    soft = build_boundary_soft_labels(
        y_int[train_idx], distance[train_idx], P[train_idx],
        n_classes=len(classes), zone_sec=zone_sec,
    )
    weights = np.ones(len(train_idx), dtype=np.float32)

    train_set = SoftLabelDataset(X, train_idx, soft, weights)
    loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=n_jobs, pin_memory=True, persistent_workers=True,
    )

    model = load_harnet10(device, num_classes=len(classes))
    optim = torch.optim.Adam(model.parameters(), lr=lr)

    for ep in range(epochs):
        ep_loss = train_one_epoch(model, loader, optim, device)
        print(f'  epoch {ep+1}/{epochs}  loss={ep_loss:.4f}  elapsed={time.time()-t0:.0f}s',
              flush=True)

    ckpt = os.path.join(intdir, f'ssl_{arm_name}_model_{annot}.pt')
    torch.save(model.state_dict(), ckpt)

    print(f'[{arm_name}] predicting…', flush=True)
    proba = predict(model, X, test_idx, device, num_classes=len(classes))
    np.save(out_path, proba)
    np.save(os.path.join(intdir, f'ssl_{arm_name}_classes_{annot}.npy'),
            np.asarray(classes, dtype=object))

    y_test = y_str[test_idx]
    pred = np.asarray(classes)[proba.argmax(1)]
    b = balanced_accuracy_score(y_test, pred)
    f = f1_score(y_test, pred, average='macro')
    print(f'[{arm_name}] done in {time.time()-t0:.0f}s  bacc={b:.4f}  macroF1={f:.4f}',
          flush=True)

    del model, optim, loader, train_set
    torch.cuda.empty_cache()
    gc.collect()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--annot', default='Walmsley2020')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--n_jobs', type=int, default=8)
    parser.add_argument('--device', type=int, default=3)
    parser.add_argument('--zone_sec', type=float, default=20.0)
    parser.add_argument('--arm_name', default='boundary_soft')
    args = parser.parse_args()
    main(args.annot, args.epochs, args.batch_size, args.lr,
         args.n_jobs, args.device, args.zone_sec, args.arm_name)
