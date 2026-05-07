"""
Baseline XGBoost with participant-level GroupKFold → OOF probabilities.

Mirrors summative/baseline_rf_oof.py but uses XGBoost. Split: P001-P100 train
(inner GroupKFold 5), P101-P151 held-out (untouched).

XGB params = repo defaults (capture24/xgb.py:15-24): n_estimators=250,
learning_rate=0.1, max_depth=3, subsample=0.8, colsample_bytree=0.8, seed=42.

Deviation from repo's default fit: we pass sample_weight='balanced' (via
sklearn.utils.class_weight.compute_sample_weight). Repo's XGBoostClassifierWrapper.fit
does not weight. Rationale: matches BalancedRF behaviour for fair comparison,
and unweighted XGB assigns ~0 proba to MVPA (4%), making cleanlab uninformative
on minority class. This mirrors what xgb.py:73 does in its optimise() pathway.
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'capture24'))
from xgb import load_xgb  # noqa: E402


def train_mask(P):
    train_ids = [f'P{i:03d}' for i in range(1, 101)]
    return np.isin(P, train_ids)


def oof_probs(X, y, groups, n_splits=5, n_jobs=128):
    gkf = GroupKFold(n_splits=n_splits)
    le = LabelEncoder().fit(y)
    classes = le.classes_
    n = len(y)
    proba = np.zeros((n, len(classes)), dtype=np.float32)

    for fold, (tr_idx, te_idx) in enumerate(gkf.split(X, y, groups), 1):
        t0 = time.time()
        held_out_pids = np.unique(groups[te_idx])
        print(f"[fold {fold}/{n_splits}] train={len(tr_idx)} test={len(te_idx)} "
              f"held_out={len(held_out_pids)} pids", flush=True)

        y_tr_enc = le.transform(y[tr_idx])
        sw = compute_sample_weight('balanced', y[tr_idx])

        clf = load_xgb(n_jobs=n_jobs)
        clf.fit(X[tr_idx], y_tr_enc, sample_weight=sw)

        fold_proba = clf.predict_proba(X[te_idx])
        proba[te_idx] = fold_proba

        preds = le.inverse_transform(fold_proba.argmax(axis=1))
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
    print(f"\n=== XGB OOF ({annot}) ===", flush=True)
    print(f"balanced_accuracy = {bacc:.4f}", flush=True)
    print(f"macro_f1          = {f1:.4f}", flush=True)

    os.makedirs(outdir, exist_ok=True)
    np.save(os.path.join(outdir, f'xgb_oof_proba_{annot}.npy'), proba)
    np.save(os.path.join(outdir, f'xgb_oof_classes_{annot}.npy'), classes)
    np.save(os.path.join(outdir, f'xgb_oof_y_true_{annot}.npy'), y_tr)
    np.save(os.path.join(outdir, f'xgb_oof_P_{annot}.npy'), P_tr)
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
