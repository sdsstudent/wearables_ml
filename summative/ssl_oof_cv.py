"""
Generate SSL harnet10 out-of-fold predictions on P001-P100 via 5-fold
GroupKFold by participant.

Output format matches /path/to/data/oof_probs/ so the existing cleanlab
pipeline (run_cleanlab.py) can consume SSL OOF probs interchangeably with
RF/XGB OOF probs:

    ssl_oof_proba_Walmsley2020.npy     (N_train, n_classes) softmax
    ssl_oof_classes_Walmsley2020.npy   (n_classes,) ordered
    ssl_oof_y_true_Walmsley2020.npy    (N_train,) string labels
    ssl_oof_P_Walmsley2020.npy         (N_train,) participant ids

Reuses helpers from ssl_finetune.py (downsample_100_to_30hz, AccelDataset,
load_harnet10, train_one_epoch, predict).

Purpose: cross-architecture cleanlab agreement on the SAME training windows
already flagged by RF/XGB — tests whether the label-noise signal survives
a representation shift from hand-crafted features to raw-signal CNN.
"""
import argparse
import gc
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from ssl_finetune import (  # noqa: E402
    AccelDataset, WALMSLEY_CLASSES, load_harnet10, predict, train_one_epoch,
)


def main(annot, n_splits, epochs, batch_size, lr, n_jobs, device_idx,
         datadir, outdir):
    device = torch.device(f'cuda:{device_idx}' if torch.cuda.is_available() else 'cpu')
    print(f'device: {device}', flush=True)
    if torch.cuda.is_available():
        print(f'  {torch.cuda.get_device_name(device_idx)}', flush=True)

    X = np.load(os.path.join(datadir, 'X.npy'), mmap_mode='r')
    P = np.load(os.path.join(datadir, 'P.npy'))
    y_str = np.load(os.path.join(datadir, f'Y_{annot}.npy'), allow_pickle=True)

    classes = (WALMSLEY_CLASSES if annot == 'Walmsley2020'
               else sorted(np.unique(y_str).tolist()))
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_int = np.asarray([cls_to_idx[c] for c in y_str], dtype=np.int64)

    train_ids = [f'P{i:03d}' for i in range(1, 101)]
    train_mask = np.isin(P, train_ids)
    train_idx = np.where(train_mask)[0]
    print(f'[setup] {len(train_idx):,} train windows from {len(train_ids)} '
          f'participants, classes {classes}', flush=True)

    y_tr = y_str[train_idx]
    P_tr = P[train_idx]

    oof_proba = np.zeros((len(train_idx), len(classes)), dtype=np.float32)

    gkf = GroupKFold(n_splits=n_splits)
    t_total = time.time()

    for fold, (tr_rel, te_rel) in enumerate(gkf.split(train_idx, y_tr, P_tr), 1):
        t0 = time.time()
        tr_abs = train_idx[tr_rel]
        te_abs = train_idx[te_rel]
        tr_pids = np.unique(P[tr_abs])
        te_pids = np.unique(P[te_abs])
        print(f'\n[fold {fold}/{n_splits}] train {len(tr_abs):,} windows '
              f'({len(tr_pids)} pids), held-out {len(te_abs):,} '
              f'({len(te_pids)} pids)', flush=True)

        w = np.ones(len(tr_abs), dtype=np.float32)
        train_set = AccelDataset(X, tr_abs, y_int[tr_abs], w)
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
            print(f'  epoch {ep+1}/{epochs}  loss={ep_loss:.4f}  '
                  f'elapsed={time.time()-t0:.0f}s', flush=True)

        print(f'[fold {fold}] predicting on {len(te_abs):,} held-out…',
              flush=True)
        proba = predict(model, X, te_abs, device,
                        batch_size=batch_size*2, num_classes=len(classes))
        oof_proba[te_rel] = proba

        fold_pred = np.asarray(classes)[proba.argmax(1)]
        from sklearn.metrics import balanced_accuracy_score, f1_score
        b = balanced_accuracy_score(y_str[te_abs], fold_pred)
        f = f1_score(y_str[te_abs], fold_pred, average='macro')
        print(f'[fold {fold}] done in {time.time()-t0:.0f}s  '
              f'bacc={b:.4f}  macroF1={f:.4f}', flush=True)

        del model, optim, loader, train_set
        torch.cuda.empty_cache()
        gc.collect()

    # Aggregate OOF metrics
    from sklearn.metrics import balanced_accuracy_score, f1_score
    oof_pred = np.asarray(classes)[oof_proba.argmax(1)]
    bacc = balanced_accuracy_score(y_tr, oof_pred)
    mF1 = f1_score(y_tr, oof_pred, average='macro')
    print(f'\n=== OOF ({annot}) ===')
    print(f'balanced_accuracy = {bacc:.4f}')
    print(f'macro_f1          = {mF1:.4f}')
    print(f'total elapsed     = {time.time()-t_total:.0f}s')

    os.makedirs(outdir, exist_ok=True)
    np.save(os.path.join(outdir, f'ssl_oof_proba_{annot}.npy'), oof_proba)
    np.save(os.path.join(outdir, f'ssl_oof_classes_{annot}.npy'),
            np.asarray(classes, dtype=object))
    np.save(os.path.join(outdir, f'ssl_oof_y_true_{annot}.npy'), y_tr)
    np.save(os.path.join(outdir, f'ssl_oof_P_{annot}.npy'), P_tr)
    print(f'Saved OOF artefacts to {outdir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--annot', default='Walmsley2020')
    parser.add_argument('--n_splits', type=int, default=5)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--n_jobs', type=int, default=8)
    parser.add_argument('--device', type=int, default=3)
    parser.add_argument('--datadir', default='/path/to/data/prepared_data')
    parser.add_argument('--outdir', default='/path/to/data/oof_probs')
    args = parser.parse_args()
    main(args.annot, args.n_splits, args.epochs, args.batch_size, args.lr,
         args.n_jobs, args.device, args.datadir, args.outdir)
