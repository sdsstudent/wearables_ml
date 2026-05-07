"""
SSL fine-tune harnet10 on CAPTURE-24 for intervention arms.

harnet10: 10-layer 1D ResNet pretrained via SSL on 700k person-days of UK
Biobank accelerometer data (Yuan et al. 2024). Loaded via torch.hub. Input
shape (batch, 3, 1000) — three axes, 10s window at 100Hz.

This script fine-tunes harnet10 end-to-end on P001-P100 with per-window
sample weights (or modified labels for relabel arms), then saves held-out
predictions for P101-P151.

Mirrors the arms of summative/intervention.py but uses CNN instead of RF/XGB.
Intended subset of arms (not all 12):
  baseline, reweight_exp30, reweight_exp300, relabel_consensus, filter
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


def downsample_100_to_30hz(x_1000x3):
    """Input (1000, 3) at 100Hz → (300, 3) at 30Hz via polyphase resampling."""
    return resample_poly(x_1000x3, up=3, down=10, axis=0)

sys.path.insert(0, os.path.dirname(__file__))


WALMSLEY_CLASSES = ['light', 'moderate-vigorous', 'sedentary', 'sleep']


class AccelDataset(Dataset):
    """Loads from memory-mapped X.npy by row. Returns (x [3,1000], y int64, w float32)."""

    def __init__(self, X_mmap, idx, y, w):
        self.X = X_mmap
        self.idx = idx
        self.y = y.astype(np.int64)
        self.w = w.astype(np.float32)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        row = self.idx[i]
        x = np.asarray(self.X[row])  # (1000, 3) at 100Hz
        x = downsample_100_to_30hz(x)  # (300, 3) at 30Hz per harnet10 spec
        x = (x - x.mean(axis=0, keepdims=True)) / (x.std(axis=0, keepdims=True) + 1e-6)
        x = x.T.astype(np.float32)  # (300, 3) -> (3, 300)
        return x, self.y[i], self.w[i]


def load_harnet10(device, class_num=4):
    model = torch.hub.load(
        'OxWearables/ssl-wearables', 'harnet10',
        class_num=class_num, pretrained=True, trust_repo=True,
    )
    return model.to(device)


def build_arm_weights_and_labels(df_train, y_int, arm, classes,
                                 ssl_flag=None, ssl_proba=None, tau=30.0):
    """Return (sample_weight [N float32], y_int_override [N int64] or None).

    ssl_flag / ssl_proba: optional SSL-cleanlab artifacts, required for the new
    SSL-based arms (filter_ssl, relabel_ssl_self, relabel_triple). These are
    ordered to match df_train rows 1:1.
    """
    n = len(df_train)
    rf_flag = df_train['rf_flag'].to_numpy()
    xgb_flag = df_train['xgb_flag'].to_numpy()
    rf_pred = df_train['rf_pred'].astype(object).to_numpy()
    xgb_pred = df_train['xgb_pred'].astype(object).to_numpy()
    rf_conf = df_train['rf_conf'].to_numpy()
    distance = df_train['distance'].to_numpy()
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    classes_arr = np.asarray(classes, dtype=object)

    if arm == 'baseline':
        return np.ones(n, dtype=np.float32), None
    if arm == 'filter':
        return np.where(rf_flag, 0.0, 1.0).astype(np.float32), None
    if arm.startswith('reweight_exp'):
        tau_s = int(arm.replace('reweight_exp', ''))
        w = 1.0 - np.exp(-distance / tau_s)
        return w.astype(np.float32), None
    if arm == 'relabel_consensus':
        mask = rf_flag & xgb_flag & (rf_pred == xgb_pred) & (rf_conf > 0.6)
        y_new = y_int.copy()
        y_new[mask] = np.asarray([cls_to_idx[c] for c in rf_pred[mask]], dtype=np.int64)
        return np.ones(n, dtype=np.float32), y_new
    if arm == 'relabel_full':
        y_new = y_int.copy()
        y_new[rf_flag] = np.asarray([cls_to_idx[c] for c in rf_pred[rf_flag]], dtype=np.int64)
        return np.ones(n, dtype=np.float32), y_new

    # --- New SSL-based arms (2026-04-23). Require ssl_flag + ssl_proba. ---
    if arm == 'filter_ssl':
        assert ssl_flag is not None, 'filter_ssl requires ssl_flag'
        return np.where(ssl_flag, 0.0, 1.0).astype(np.float32), None
    if arm == 'relabel_ssl_self':
        # For every ssl-flagged window, replace label with argmax of ssl_proba
        # excluding the currently-labeled class (cleanlab-standard suggestion).
        assert ssl_flag is not None and ssl_proba is not None, \
            'relabel_ssl_self requires ssl_flag and ssl_proba'
        y_new = y_int.copy()
        idx = np.where(ssl_flag)[0]
        masked = ssl_proba[idx].copy()
        masked[np.arange(len(idx)), y_int[idx]] = -np.inf
        new_label = masked.argmax(axis=1)
        y_new[idx] = new_label.astype(np.int64)
        return np.ones(n, dtype=np.float32), y_new
    if arm == 'relabel_triple':
        # True triple intersection ssl∩rf∩xgb → majority vote of 3 preds.
        # Tie-break (all three distinct = 3-way tie) → rf_pred for determinism.
        assert ssl_flag is not None and ssl_proba is not None, \
            'relabel_triple requires ssl_flag and ssl_proba'
        ssl_pred = classes_arr[ssl_proba.argmax(axis=1)]
        mask = ssl_flag & rf_flag & xgb_flag
        idx = np.where(mask)[0]
        # majority vote across (rf_pred[i], xgb_pred[i], ssl_pred[i])
        votes = np.stack([rf_pred[idx], xgb_pred[idx], ssl_pred[idx]], axis=1)
        out = np.empty(len(idx), dtype=object)
        for k, row in enumerate(votes):
            u, c = np.unique(row, return_counts=True)
            if c.max() >= 2:
                out[k] = u[c.argmax()]
            else:
                out[k] = row[0]  # 3-way tie → rf_pred
        y_new = y_int.copy()
        y_new[idx] = np.asarray([cls_to_idx[c] for c in out], dtype=np.int64)
        return np.ones(n, dtype=np.float32), y_new

    raise ValueError(f'unknown arm: {arm}')


def train_one_epoch(model, loader, optim, loss_fn, device):
    model.train()
    total = 0.0
    n_samples = 0
    for x, y, w in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        w = w.to(device, non_blocking=True)
        optim.zero_grad()
        logits = model(x)
        per_sample = loss_fn(logits, y)
        w_sum = w.sum()
        if w_sum.item() == 0:
            continue
        loss = (per_sample * w).sum() / w_sum
        loss.backward()
        optim.step()
        total += loss.item() * w_sum.item()
        n_samples += w_sum.item()
    return total / max(n_samples, 1)


@torch.no_grad()
def predict(model, X_mmap, idx, device, batch_size=512, num_classes=4):
    model.eval()
    probs = np.zeros((len(idx), num_classes), dtype=np.float32)
    for start in range(0, len(idx), batch_size):
        rows = idx[start:start + batch_size]
        x = np.stack([downsample_100_to_30hz(np.asarray(X_mmap[r])) for r in rows]).astype(np.float32)
        x = (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-6)
        x = np.transpose(x, (0, 2, 1))  # (B, 300, 3) -> (B, 3, 300)
        x = torch.from_numpy(x).to(device)
        logits = model(x)
        probs[start:start + batch_size] = torch.softmax(logits, dim=1).cpu().numpy()
    return probs


def main(annot, arms, epochs, batch_size, lr, n_jobs, out_intdir, tau, device_idx):
    device = torch.device(f'cuda:{device_idx}' if torch.cuda.is_available() else 'cpu')
    print(f'device: {device}, {torch.cuda.get_device_name(device_idx) if torch.cuda.is_available() else ""}',
          flush=True)

    datadir = '/path/to/data/prepared_data'

    from flag_analysis_utils import load_analysis_df
    df_all = load_analysis_df(annot=annot)
    train_ids = [f'P{i:03d}' for i in range(1, 101)]
    df_train = df_all[df_all['participant'].isin(train_ids)].reset_index(drop=True)

    # Load SSL cleanlab artifacts for the new SSL-based arms (filter_ssl,
    # relabel_ssl_self, relabel_triple). Aligned 1:1 with df_train rows.
    flagdir = '/path/to/data/cleanlab_flags'
    oofdir = '/path/to/data/oof_probs'
    ssl_flag = np.load(os.path.join(flagdir, f'ssl_flags_{annot}.npy')).astype(bool)
    ssl_proba = np.load(os.path.join(oofdir, f'ssl_oof_proba_{annot}.npy'))
    assert len(ssl_flag) == len(df_train) == len(ssl_proba), (
        f'alignment failed: ssl_flag={len(ssl_flag)} df_train={len(df_train)} '
        f'ssl_proba={len(ssl_proba)}'
    )
    print(f'[setup] ssl_flag loaded: {ssl_flag.sum():,} flags ({ssl_flag.mean()*100:.2f}%)',
          flush=True)

    X = np.load(os.path.join(datadir, 'X.npy'), mmap_mode='r')
    P = np.load(os.path.join(datadir, 'P.npy'))
    y_str = np.load(os.path.join(datadir, f'Y_{annot}.npy'), allow_pickle=True)

    classes = WALMSLEY_CLASSES if annot == 'Walmsley2020' else sorted(np.unique(y_str).tolist())
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_int = np.asarray([cls_to_idx[c] for c in y_str], dtype=np.int64)

    train_mask = np.isin(P, train_ids)
    test_mask = ~train_mask
    train_idx = np.where(train_mask)[0]
    test_idx = np.where(test_mask)[0]

    print(f'[setup] train_idx {len(train_idx):,}  test_idx {len(test_idx):,}  classes {classes}',
          flush=True)

    os.makedirs(out_intdir, exist_ok=True)
    np.save(os.path.join(out_intdir, f'ssl_y_true_holdout_{annot}.npy'),
            y_str[test_idx])
    np.save(os.path.join(out_intdir, f'ssl_P_holdout_{annot}.npy'), P[test_idx])

    for arm in arms:
        out_path = os.path.join(out_intdir, f'ssl_{arm}_proba_{annot}.npy')
        if os.path.exists(out_path):
            print(f'[ssl.{arm}] SKIP (already saved)', flush=True)
            continue

        t0 = time.time()
        print(f'\n[ssl.{arm}] building arm weights/labels…', flush=True)
        w, y_override = build_arm_weights_and_labels(
            df_train, y_int[train_idx], arm, classes,
            ssl_flag=ssl_flag, ssl_proba=ssl_proba, tau=tau,
        )
        y_for_train = y_override if y_override is not None else y_int[train_idx]

        train_set = AccelDataset(X, train_idx, y_for_train, w)
        loader = DataLoader(
            train_set, batch_size=batch_size, shuffle=True,
            num_workers=n_jobs, pin_memory=True, persistent_workers=True,
            drop_last=False,
        )

        model = load_harnet10(device, class_num=len(classes))
        optim = torch.optim.Adam(model.parameters(), lr=lr)
        loss_fn = nn.CrossEntropyLoss(reduction='none')

        for ep in range(epochs):
            ep_loss = train_one_epoch(model, loader, optim, loss_fn, device)
            print(f'  epoch {ep+1}/{epochs}  loss={ep_loss:.4f}  elapsed={time.time()-t0:.0f}s',
                  flush=True)

        model_ckpt = os.path.join(out_intdir, f'ssl_{arm}_model_{annot}.pt')
        torch.save(model.state_dict(), model_ckpt)
        print(f'[ssl.{arm}] saved checkpoint', flush=True)
        print(f'[ssl.{arm}] predicting on held-out…', flush=True)
        proba = predict(model, X, test_idx, device,
                        batch_size=batch_size*2, num_classes=len(classes))
        np.save(out_path, proba)
        np.save(os.path.join(out_intdir, f'ssl_{arm}_classes_{annot}.npy'),
                np.asarray(classes, dtype=object))

        y_test = y_str[test_idx]
        pred = np.asarray(classes)[proba.argmax(1)]
        b = balanced_accuracy_score(y_test, pred)
        f = f1_score(y_test, pred, average='macro')
        print(f'[ssl.{arm}] done in {time.time()-t0:.0f}s  bacc={b:.4f}  macroF1={f:.4f}',
              flush=True)

        del model, optim, loader, train_set
        torch.cuda.empty_cache()
        gc.collect()

    print('\n[ALL DONE]', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--annot', default='Walmsley2020')
    parser.add_argument('--arms',
                        default='baseline,reweight_exp30,reweight_exp300,relabel_consensus,filter')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--n_jobs', type=int, default=8)
    parser.add_argument('--out_intdir', default='/path/to/data/intervention')
    parser.add_argument('--tau', type=float, default=30.0)
    parser.add_argument('--device', type=int, default=2)
    args = parser.parse_args()
    main(args.annot, args.arms.split(','), args.epochs, args.batch_size,
         args.lr, args.n_jobs, args.out_intdir, args.tau, args.device)
