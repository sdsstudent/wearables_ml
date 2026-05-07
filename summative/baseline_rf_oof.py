"""
Baseline Random Forest with participant-level GroupKFold → OOF probabilities.

Needed for cleanlab (requires out-of-fold predict_proba). Repo's benchmark.py
does a single train/test split (not fold-wise OOF), so we implement our own.

Split follows Chan 2024: P001-P100 train, P101-P151 held-out (not touched here).
Within P001-P100: GroupKFold(5) by participant → per-window OOF proba.

RF params = repo defaults (rf.py:12-20): BalancedRandomForestClassifier,
n_estimators=3000, max_features='sqrt', random_state=42. Sleep NOT excluded —
filter at analysis time.
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'capture24'))
from rf import load_rf  # noqa: E402


def train_mask(P):
    """Return boolean mask selecting P001-P100."""
    train_ids = [f'P{i:03d}' for i in range(1, 101)]
    return np.isin(P, train_ids)


def oof_probs(X, y, groups, n_splits=5, n_jobs=128):
    """Compute out-of-fold predict_proba via GroupKFold."""
    gkf = GroupKFold(n_splits=n_splits)
    classes = np.unique(y)
    n = len(y)
    proba = np.zeros((n, len(classes)), dtype=np.float32)
    class_to_idx = {c: i for i, c in enumerate(classes)}

    for fold, (tr_idx, te_idx) in enumerate(gkf.split(X, y, groups), 1):
        t0 = time.time()
        held_out_pids = np.unique(groups[te_idx])
        print(f"[fold {fold}/{n_splits}] train={len(tr_idx)} test={len(te_idx)} "
              f"held_out={len(held_out_pids)} pids", flush=True)
        clf = load_rf(n_jobs=n_jobs, oob_score=False)
        clf.fit(X[tr_idx], y[tr_idx])
        fold_proba = clf.predict_proba(X[te_idx])
        for i, c in enumerate(clf.classes_):
            proba[te_idx, class_to_idx[c]] = fold_proba[:, i]
        preds = clf.classes_[fold_proba.argmax(axis=1)]
        fold_bacc = balanced_accuracy_score(y[te_idx], preds)
        fold_f1 = f1_score(y[te_idx], preds, average='macro')
        print(f"[fold {fold}] bacc={fold_bacc:.3f} macroF1={fold_f1:.3f} "
              f"elapsed={time.time() - t0:.0f}s", flush=True)

    return proba, classes


def main(datadir, outdir, annot, n_jobs):
    print(f"Loading {datadir}", flush=True)
    X = pd.read_pickle(os.path.join(datadir, 'X_feats.pkl')).values
    P = np.load(os.path.join(datadir, 'P.npy'))
    y = np.load(os.path.join(datadir, f'Y_{annot}.npy'), allow_pickle=True)

    print(f"Total windows: {len(y)}, unique participants: {len(np.unique(P))}", flush=True)

    mask = train_mask(P)
    X_tr, y_tr, P_tr = X[mask], y[mask], P[mask]
    print(f"Train subset (P001-P100): {len(y_tr)} windows, {len(np.unique(P_tr))} pids", flush=True)
    print(f"Class distribution: {pd.Series(y_tr).value_counts().to_dict()}", flush=True)

    proba, classes = oof_probs(X_tr, y_tr, P_tr, n_splits=5, n_jobs=n_jobs)

    preds = classes[proba.argmax(axis=1)]
    bacc = balanced_accuracy_score(y_tr, preds)
    f1 = f1_score(y_tr, preds, average='macro')
    print(f"\n=== OOF ({annot}) ===", flush=True)
    print(f"balanced_accuracy = {bacc:.4f}", flush=True)
    print(f"macro_f1          = {f1:.4f}", flush=True)

    os.makedirs(outdir, exist_ok=True)
    np.save(os.path.join(outdir, f'rf_oof_proba_{annot}.npy'), proba)
    np.save(os.path.join(outdir, f'rf_oof_classes_{annot}.npy'), classes)
    np.save(os.path.join(outdir, f'rf_oof_y_true_{annot}.npy'), y_tr)
    np.save(os.path.join(outdir, f'rf_oof_P_{annot}.npy'), P_tr)
    mask_path = os.path.join(outdir, 'train_mask.npy')
    if not os.path.exists(mask_path):
        np.save(mask_path, mask)
    print(f"Saved to {outdir}", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--datadir', default='/path/to/data/prepared_data')
    parser.add_argument('--outdir', default='/path/to/data/oof_probs')
    parser.add_argument('--annot', default='Walmsley2020',
                        choices=['Walmsley2020', 'Willetts2018', 'WillettsSpecific2018'])
    parser.add_argument('--n_jobs', type=int, default=128)
    args = parser.parse_args()
    main(args.datadir, args.outdir, args.annot, args.n_jobs)
