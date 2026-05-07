"""
Bootstrap evaluation on P101-P151 held-out set for all intervention arms.

Participant-level resampling: draw 51 pids with replacement 100 times; for
each resample pool all windows of the drawn pids (duplicates included) and
compute balanced accuracy, macro F1, Cohen's kappa, MCC. Output 95% CI via
2.5/97.5 percentile.

For each arm we also compute a PAIRED bootstrap delta against baseline —
on each resample iteration we use the SAME pid draw for both arms and
record (arm_metric - baseline_metric). This gives tighter CIs on the
improvement claim than independent CIs.

Outputs a tidy CSV at /path/to/data/intervention/bootstrap_summary.csv.
"""
import argparse
import os
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    matthews_corrcoef,
)


ARMS_BY_CLF = {
    'rf': (
        'baseline', 'filter',
        'reweight_exp30', 'reweight_exp60', 'reweight_exp90',
        'reweight_exp180', 'reweight_exp300',
        'reweight_sigmoid', 'reweight_cutoff60', 'reweight_class_specific',
        'relabel_consensus', 'relabel_full',
    ),
    'xgb': (
        'baseline', 'filter',
        'reweight_exp30', 'reweight_exp60', 'reweight_exp90',
        'reweight_exp180', 'reweight_exp300',
        'reweight_sigmoid', 'reweight_cutoff60', 'reweight_class_specific',
        'relabel_consensus', 'relabel_full',
    ),
    'ssl': (
        'baseline', 'filter',
        'reweight_exp30', 'reweight_exp300',
        'relabel_consensus',
        # New SSL-cleanlab-based arms (2026-04-23)
        'filter_ssl', 'relabel_ssl_self', 'relabel_triple',
    ),
}
METRICS = {
    'balanced_accuracy': lambda y, p: balanced_accuracy_score(y, p),
    'macro_f1':          lambda y, p: f1_score(y, p, average='macro'),
    'cohen_kappa':       lambda y, p: cohen_kappa_score(y, p),
    'mcc':               lambda y, p: matthews_corrcoef(y, p),
}


def load_arm(intdir, classifier, arm, annot):
    proba = np.load(os.path.join(intdir, f'{classifier}_{arm}_proba_{annot}.npy'))
    classes = np.load(os.path.join(intdir, f'{classifier}_{arm}_classes_{annot}.npy'),
                      allow_pickle=True)
    return classes[proba.argmax(axis=1)], classes


def bootstrap_metrics(y_true, pred_by_arm, P, n_iter=100, seed=42):
    """Return (arm_results, paired_deltas) using paired participant-level bootstrap.

    arm_results[arm][metric] = array of n_iter scores.
    paired_deltas[arm][metric] = array of (arm_metric - baseline_metric) per iter.
    """
    rng = np.random.default_rng(seed)
    unique_pids = np.unique(P)

    pid_to_idx = {pid: np.where(P == pid)[0] for pid in unique_pids}

    arm_results = defaultdict(lambda: defaultdict(list))
    paired_deltas = defaultdict(lambda: defaultdict(list))

    for it in range(n_iter):
        resample = rng.choice(unique_pids, size=len(unique_pids), replace=True)
        idx = np.concatenate([pid_to_idx[pid] for pid in resample])
        y_b = y_true[idx]

        base_scores = {}
        for metric_name, metric_fn in METRICS.items():
            base_scores[metric_name] = metric_fn(y_b, pred_by_arm['baseline'][idx])

        for arm in list(pred_by_arm.keys()):
            for metric_name, metric_fn in METRICS.items():
                s = metric_fn(y_b, pred_by_arm[arm][idx])
                arm_results[arm][metric_name].append(s)
                paired_deltas[arm][metric_name].append(s - base_scores[metric_name])

    return arm_results, paired_deltas


def summarise(arm_results, paired_deltas, classifier):
    rows = []
    arms = ARMS_BY_CLF[classifier]
    for arm in arms:
        for metric in METRICS:
            v = np.asarray(arm_results[arm][metric])
            d = np.asarray(paired_deltas[arm][metric])
            rows.append({
                'classifier': classifier,
                'arm': arm,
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
        # fallback: annotations (e.g. Willetts2018) where only SSL pipeline was run
        y_path = os.path.join(intdir, f'ssl_y_true_holdout_{annot}.npy')
        p_path = os.path.join(intdir, f'ssl_P_holdout_{annot}.npy')
    y_true = np.load(y_path, allow_pickle=True)
    P = np.load(p_path, allow_pickle=True)
    print(f'Held-out: {len(y_true):,} windows from {len(np.unique(P))} participants', flush=True)

    all_summaries = []
    for clf in classifiers:
        print(f'\n=== {clf.upper()} ===', flush=True)
        pred_by_arm = {}
        for arm in ARMS_BY_CLF[clf]:
            pred, classes = load_arm(intdir, clf, arm, annot)
            assert len(pred) == len(y_true)
            pred_by_arm[arm] = pred

        arm_results, paired_deltas = bootstrap_metrics(
            y_true, pred_by_arm, P, n_iter=n_iter, seed=seed)
        summary = summarise(arm_results, paired_deltas, clf)
        all_summaries.append(summary)

        print(f'\n{clf.upper()} — headline (mean with 95% CI):')
        print(
            summary.assign(
                score=lambda d: d.apply(
                    lambda r: f'{r["mean"]:.4f} [{r["ci_low"]:.4f},{r["ci_high"]:.4f}]',
                    axis=1),
                delta=lambda d: d.apply(
                    lambda r: f'{r["delta_mean"]:+.4f} [{r["delta_ci_low"]:+.4f},{r["delta_ci_high"]:+.4f}]'
                              if r['arm'] != 'baseline' else '—',
                    axis=1),
            )[['arm', 'metric', 'score', 'delta', 'p_better_than_baseline_one_sided']]
              .to_string(index=False))

    out = pd.concat(all_summaries, ignore_index=True)
    out_path = os.path.join(intdir, f'bootstrap_summary_{annot}.csv')
    out.to_csv(out_path, index=False)
    print(f'\nSaved {out_path}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--intdir', default='/path/to/data/intervention')
    parser.add_argument('--annot', default='Walmsley2020')
    parser.add_argument('--n_iter', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--classifiers', default='rf,xgb')
    args = parser.parse_args()
    main(args.intdir, args.annot, args.n_iter, args.seed,
         args.classifiers.split(','))
