"""
Per-class bootstrap CIs for the S 4.4 mechanism table.

For each classifier x arm, compute per-class (precision, recall, F1) point
estimate and 95 pct CI under the SAME participant-level resampling used in
bootstrap_eval.py, then compute PAIRED delta vs baseline (same pid draw).

Shape of output CSV: one row per (classifier, arm, class, metric) with
mean / ci_low / ci_high / delta_mean / delta_ci_low / delta_ci_high.

Intended consumer: the mechanism-validation table in S 4.4
(currently Walmsley SSL relabel_consensus vs SSL baseline point estimates,
draft.txt:546-551). This script also works for Willetts2018 via --annot.
"""
import argparse
import os
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from bootstrap_eval import ARMS_BY_CLF, load_arm


def per_class_scores(y_true, y_pred, classes):
    """Return dict {class: {precision, recall, f1}} aligned to `classes`."""
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, average=None, zero_division=0)
    out = {}
    for i, c in enumerate(classes):
        out[c] = {'precision': float(p[i]), 'recall': float(r[i]), 'f1': float(f[i])}
    return out


def run_bootstrap(y_true, pred_by_arm, classes, P, n_iter=100, seed=42):
    rng = np.random.default_rng(seed)
    unique_pids = np.unique(P)
    pid_to_idx = {pid: np.where(P == pid)[0] for pid in unique_pids}

    arm_scores = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    arm_deltas = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    for it in range(n_iter):
        resample = rng.choice(unique_pids, size=len(unique_pids), replace=True)
        idx = np.concatenate([pid_to_idx[pid] for pid in resample])
        y_b = y_true[idx]

        base = per_class_scores(y_b, pred_by_arm['baseline'][idx], classes)

        for arm, pred in pred_by_arm.items():
            arm_score = per_class_scores(y_b, pred[idx], classes)
            for cls in classes:
                for m in ('precision', 'recall', 'f1'):
                    s = arm_score[cls][m]
                    arm_scores[arm][cls][m].append(s)
                    arm_deltas[arm][cls][m].append(s - base[cls][m])

    return arm_scores, arm_deltas


def summarise(arm_scores, arm_deltas, classifier, classes, arms):
    rows = []
    for arm in arms:
        for cls in classes:
            for metric in ('precision', 'recall', 'f1'):
                v = np.asarray(arm_scores[arm][cls][metric])
                d = np.asarray(arm_deltas[arm][cls][metric])
                rows.append({
                    'classifier': classifier,
                    'arm': arm,
                    'class': cls,
                    'metric': metric,
                    'mean': v.mean(),
                    'ci_low': np.percentile(v, 2.5),
                    'ci_high': np.percentile(v, 97.5),
                    'delta_mean': d.mean(),
                    'delta_ci_low': np.percentile(d, 2.5),
                    'delta_ci_high': np.percentile(d, 97.5),
                    'p_better_than_baseline_one_sided': float((d > 0).mean()),
                    'n_iter': len(v),
                })
    return pd.DataFrame(rows)


def main(intdir, annot, n_iter, seed, classifiers):
    y_path = os.path.join(intdir, f'y_true_holdout_{annot}.npy')
    p_path = os.path.join(intdir, f'P_holdout_{annot}.npy')
    if not os.path.exists(y_path):
        y_path = os.path.join(intdir, f'ssl_y_true_holdout_{annot}.npy')
        p_path = os.path.join(intdir, f'ssl_P_holdout_{annot}.npy')
    y_true = np.load(y_path, allow_pickle=True)
    P = np.load(p_path, allow_pickle=True)
    print(f'Held-out: {len(y_true):,} windows from {len(np.unique(P))} pids', flush=True)

    all_rows = []
    for clf in classifiers:
        print(f'\n=== {clf.upper()} ===', flush=True)
        pred_by_arm = {}
        classes_ref = None
        for arm in ARMS_BY_CLF[clf]:
            try:
                pred, classes = load_arm(intdir, clf, arm, annot)
            except FileNotFoundError:
                print(f'  skip arm {arm} — file missing')
                continue
            if classes_ref is None:
                classes_ref = list(classes)
            else:
                assert list(classes) == classes_ref, f'class mismatch for {arm}'
            assert len(pred) == len(y_true)
            pred_by_arm[arm] = pred

        if 'baseline' not in pred_by_arm:
            print(f'  no baseline for {clf} — skipping')
            continue

        arm_scores, arm_deltas = run_bootstrap(
            y_true, pred_by_arm, classes_ref, P, n_iter=n_iter, seed=seed)
        summary = summarise(arm_scores, arm_deltas, clf, classes_ref,
                            list(pred_by_arm.keys()))
        all_rows.append(summary)

        print(f'\n{clf.upper()} — per-class F1 deltas vs baseline (non-baseline arms):')
        non_base = summary[(summary['metric'] == 'f1') & (summary['arm'] != 'baseline')]
        print(non_base.assign(
            delta=lambda d: d.apply(
                lambda r: f'{r["delta_mean"]:+.4f} [{r["delta_ci_low"]:+.4f}, '
                          f'{r["delta_ci_high"]:+.4f}]', axis=1),
        )[['arm', 'class', 'delta']].to_string(index=False))

    out = pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()
    out_path = os.path.join(intdir, f'per_class_bootstrap_{annot}.csv')
    out.to_csv(out_path, index=False)
    print(f'\nSaved {out_path}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--intdir', default='/path/to/data/intervention')
    parser.add_argument('--annot', default='Walmsley2020')
    parser.add_argument('--n_iter', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--classifiers', default='rf,xgb,ssl')
    args = parser.parse_args()
    main(args.intdir, args.annot, args.n_iter, args.seed,
         args.classifiers.split(','))
