"""
Post-training pipeline for S 4.4 cross-architecture consistency analysis.

Inputs:
  /path/to/data/oof_probs/ssl_oof_proba_<annot>.npy   (from ssl_oof_cv.py)
  /path/to/data/oof_probs/rf_oof_proba_<annot>.npy    (from baseline_rf_oof.py)
  /path/to/data/oof_probs/xgb_oof_proba_<annot>.npy   (from baseline_xgb_oof.py)
  /path/to/data/cleanlab_flags/{rf,xgb}_flags_<annot>.npy (from run_cleanlab.py)

Pipeline:
  1. Load SSL OOF softmax probs.
  2. Temperature-scale by minimising cross-entropy NLL against OOF labels
     (one scalar T, scipy.optimize). Report ECE before/after.
  3. Run cleanlab.filter.find_label_issues on calibrated probs.
  4. Compute pairwise Jaccard (SSL-RF, SSL-XGB, SSL vs RF cap XGB) and
     the triple intersection size.
  5. Per-class flag rates for SSL vs RF vs XGB.
  6. Save ssl_flags_<annot>.npy + ssl_flag_summary.csv.

Usage:
  python ssl_cleanlab_compare.py --annot Walmsley2020
"""
import argparse
import os

import numpy as np
import pandas as pd
from cleanlab.filter import find_label_issues
from scipy.optimize import minimize_scalar


def load_oof(oof_dir, model, annot):
    proba = np.load(os.path.join(oof_dir, f'{model}_oof_proba_{annot}.npy'))
    classes = np.load(os.path.join(oof_dir, f'{model}_oof_classes_{annot}.npy'),
                      allow_pickle=True)
    y_true = np.load(os.path.join(oof_dir, f'{model}_oof_y_true_{annot}.npy'),
                     allow_pickle=True)
    return proba, list(classes), y_true


def encode_labels(y_str, classes):
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    return np.array([cls_to_idx[y] for y in y_str], dtype=np.int64)


def ece(proba, y_int, n_bins=15):
    """Expected Calibration Error of argmax-confidence against argmax-correctness."""
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    correct = (pred == y_int).astype(np.float64)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.digitize(conf, edges[1:-1])
    total = 0.0
    n = len(conf)
    for b in range(n_bins):
        m = (idx == b)
        if not m.any():
            continue
        total += abs(correct[m].mean() - conf[m].mean()) * m.sum() / n
    return total


def temperature_scale(proba, y_int):
    """Fit scalar T > 0 minimising NLL on softmax(logits / T).

    Uses logits := log(proba + eps). Since inputs are already normalised
    softmax outputs, recovering logits up to an additive constant is
    sufficient — that constant cancels in the softmax.
    """
    eps = 1e-12
    logits = np.log(np.clip(proba, eps, 1.0))  # (N, C), additive const ok

    def nll(T):
        T = float(T)
        if T <= 0:
            return 1e12
        # logsumexp trick
        scaled = logits / T
        m = scaled.max(axis=1, keepdims=True)
        lse = m.squeeze() + np.log(np.exp(scaled - m).sum(axis=1))
        log_probs_true = scaled[np.arange(len(y_int)), y_int] - lse
        return -log_probs_true.mean()

    res = minimize_scalar(nll, bounds=(0.05, 10.0), method='bounded',
                          options={'xatol': 1e-3})
    T = float(res.x)
    scaled = logits / T
    m = scaled.max(axis=1, keepdims=True)
    calibrated = np.exp(scaled - m)
    calibrated = calibrated / calibrated.sum(axis=1, keepdims=True)
    return calibrated.astype(np.float32), T, res.fun


def jaccard(a, b):
    a = a.astype(bool)
    b = b.astype(bool)
    union = (a | b).sum()
    return (a & b).sum() / union if union else float('nan')


def per_class_rates(flags, y_true, classes):
    df = pd.DataFrame({'y': y_true, 'flag': flags})
    out = df.groupby('y')['flag'].agg(['sum', 'count', 'mean']).reset_index()
    out.columns = ['class', 'n_flagged', 'n_total', 'flag_rate']
    out['class'] = pd.Categorical(out['class'], categories=classes, ordered=True)
    return out.sort_values('class').reset_index(drop=True)


def main(oof_dir, flags_dir, annot, n_jobs):
    print(f'=== SSL OOF cleanlab — {annot} ===\n', flush=True)

    ssl_proba, ssl_classes, ssl_y = load_oof(oof_dir, 'ssl', annot)
    rf_proba,  rf_classes,  rf_y  = load_oof(oof_dir, 'rf',  annot)
    xgb_proba, xgb_classes, xgb_y = load_oof(oof_dir, 'xgb', annot)

    # Sanity: SSL OOF must be aligned with RF/XGB OOF (same participant-level
    # GroupKFold order, same windows). We don't assume SSL's class order matches
    # (SSL uses WALMSLEY_CLASSES ordering; RF/XGB use sorted(unique)).
    assert len(ssl_y) == len(rf_y) == len(xgb_y), 'OOF length mismatch'
    if not np.array_equal(ssl_y, rf_y):
        print('[warn] SSL and RF OOF y_true differ element-wise — '
              'will align via classes dict.')
    assert np.array_equal(rf_y, xgb_y), 'RF/XGB y_true mismatch'

    # Reorder SSL columns to match RF/XGB class ordering for comparability
    if ssl_classes != rf_classes:
        col_map = [ssl_classes.index(c) for c in rf_classes]
        ssl_proba = ssl_proba[:, col_map]
        ssl_classes = rf_classes

    y_int = encode_labels(rf_y, rf_classes)

    # --- Calibration diagnostic ---
    ece_raw = ece(ssl_proba, y_int)
    cal_proba, T, final_nll = temperature_scale(ssl_proba, y_int)
    ece_cal = ece(cal_proba, y_int)
    print(f'Temperature scaling: T={T:.3f}  NLL={final_nll:.4f}')
    print(f'ECE  raw → calibrated: {ece_raw:.4f} → {ece_cal:.4f}')

    # --- Cleanlab on calibrated SSL probs ---
    print('\nRunning cleanlab on calibrated SSL probs…', flush=True)
    ssl_flags = find_label_issues(
        labels=y_int, pred_probs=cal_proba,
        return_indices_ranked_by=None, n_jobs=n_jobs,
    )
    ssl_flags = (ssl_flags.astype(bool)
                 if ssl_flags.dtype == bool
                 else np.asarray(ssl_flags, dtype=bool))

    print(f'SSL cleanlab flag rate: {ssl_flags.mean():.4f}  '
          f'({ssl_flags.sum():,}/{len(ssl_flags):,})')

    # --- Load RF/XGB flags (precomputed) ---
    rf_flags = np.load(os.path.join(flags_dir, f'rf_flags_{annot}.npy'))
    xgb_flags = np.load(os.path.join(flags_dir, f'xgb_flags_{annot}.npy'))
    joint_rf_xgb = rf_flags & xgb_flags
    print(f'RF  flag rate: {rf_flags.mean():.4f}  ({rf_flags.sum():,})')
    print(f'XGB flag rate: {xgb_flags.mean():.4f}  ({xgb_flags.sum():,})')
    print(f'RF cap XGB:    {joint_rf_xgb.mean():.4f}  ({joint_rf_xgb.sum():,})')

    # --- Jaccard overlaps ---
    j_rf = jaccard(ssl_flags, rf_flags)
    j_xgb = jaccard(ssl_flags, xgb_flags)
    j_joint = jaccard(ssl_flags, joint_rf_xgb)
    triple = ssl_flags & rf_flags & xgb_flags
    union3 = ssl_flags | rf_flags | xgb_flags
    j_rf_xgb = jaccard(rf_flags, xgb_flags)  # existing baseline

    print(f'\n--- Jaccard overlap ---')
    print(f'RF  vs XGB (existing baseline): {j_rf_xgb:.3f}')
    print(f'SSL vs RF:                      {j_rf:.3f}')
    print(f'SSL vs XGB:                     {j_xgb:.3f}')
    print(f'SSL vs (RF cap XGB):            {j_joint:.3f}')
    print(f'Triple intersection size:       {triple.sum():,}  '
          f'({triple.mean():.4f} of N)')
    print(f'Triple union size:              {union3.sum():,}  '
          f'({union3.mean():.4f} of N)')

    # --- Per-class flag rates ---
    print(f'\n--- Per-class flag rate ---')
    per_ssl = per_class_rates(ssl_flags, rf_y, rf_classes)
    per_rf = per_class_rates(rf_flags, rf_y, rf_classes)
    per_xgb = per_class_rates(xgb_flags, rf_y, rf_classes)
    merged = (per_ssl[['class', 'flag_rate']]
              .rename(columns={'flag_rate': 'ssl'})
              .merge(per_rf[['class', 'flag_rate']]
                     .rename(columns={'flag_rate': 'rf'}), on='class')
              .merge(per_xgb[['class', 'flag_rate']]
                     .rename(columns={'flag_rate': 'xgb'}), on='class'))
    print(merged.to_string(index=False))

    # --- Save artefacts ---
    np.save(os.path.join(flags_dir, f'ssl_flags_{annot}.npy'), ssl_flags)
    summary = pd.DataFrame([{
        'annot': annot,
        'T': T,
        'ece_raw': ece_raw,
        'ece_cal': ece_cal,
        'ssl_flag_rate': float(ssl_flags.mean()),
        'rf_flag_rate':  float(rf_flags.mean()),
        'xgb_flag_rate': float(xgb_flags.mean()),
        'j_rf_xgb':      j_rf_xgb,
        'j_ssl_rf':      j_rf,
        'j_ssl_xgb':     j_xgb,
        'j_ssl_rf_xgb':  j_joint,
        'triple_size':   int(triple.sum()),
        'triple_rate':   float(triple.mean()),
        'union_size':    int(union3.sum()),
        'n':             len(ssl_flags),
    }])
    out_csv = os.path.join(flags_dir, f'ssl_flag_summary_{annot}.csv')
    summary.to_csv(out_csv, index=False)
    merged.to_csv(os.path.join(flags_dir, f'per_class_flag_rate_{annot}.csv'),
                  index=False)
    print(f'\nSaved: ssl_flags_{annot}.npy, ssl_flag_summary_{annot}.csv, '
          f'per_class_flag_rate_{annot}.csv')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--oof_dir', default='/path/to/data/oof_probs')
    p.add_argument('--flags_dir', default='/path/to/data/cleanlab_flags')
    p.add_argument('--annot', default='Walmsley2020')
    p.add_argument('--n_jobs', type=int, default=32)
    a = p.parse_args()
    main(a.oof_dir, a.flags_dir, a.annot, a.n_jobs)
