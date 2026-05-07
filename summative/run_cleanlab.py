"""
Apply cleanlab.filter.find_label_issues on OOF probabilities from baseline
RF and XGBoost, for both annotation schemes (Willetts2018 primary, Walmsley2020
sensitivity).

Outputs boolean flag array per (classifier, annotation) plus a diagnostic
summary: overall flag rate, per-class flag rate, and Jaccard overlap between
RF and XGB flag sets (expected 60-80% per plan.md:20).

Assumes OOF outputs from summative/baseline_rf_oof.py and baseline_xgb_oof.py
already exist in /path/to/data/oof_probs/.
"""
import argparse
import os

import numpy as np
import pandas as pd
from cleanlab.filter import find_label_issues


def load_oof(oof_dir, model, annot):
    proba = np.load(os.path.join(oof_dir, f'{model}_oof_proba_{annot}.npy'))
    classes = np.load(os.path.join(oof_dir, f'{model}_oof_classes_{annot}.npy'), allow_pickle=True)
    y_true = np.load(os.path.join(oof_dir, f'{model}_oof_y_true_{annot}.npy'), allow_pickle=True)
    P = np.load(os.path.join(oof_dir, f'{model}_oof_P_{annot}.npy'), allow_pickle=True)
    return proba, classes, y_true, P


def run_cleanlab(proba, classes, y_true, n_jobs=64):
    """Encode string labels → int, run find_label_issues, return bool flags."""
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_enc = np.array([cls_to_idx[y] for y in y_true], dtype=np.int64)
    flags = find_label_issues(
        labels=y_enc,
        pred_probs=proba,
        return_indices_ranked_by=None,
        n_jobs=n_jobs,
    )
    return flags.astype(bool) if flags.dtype == bool else np.asarray(flags, dtype=bool)


def diagnostics(flags, y_true, name):
    n = len(flags)
    rate = flags.mean()
    print(f"\n--- {name} ---")
    print(f"flag rate overall: {rate:.4f}  ({flags.sum()}/{n})")
    df = pd.DataFrame({'y': y_true, 'flag': flags})
    per_class = df.groupby('y')['flag'].agg(['sum', 'count', 'mean']).sort_values('mean', ascending=False)
    per_class.columns = ['n_flagged', 'n_total', 'flag_rate']
    print(per_class.to_string())
    return rate, per_class


def jaccard(a, b):
    inter = (a & b).sum()
    union = (a | b).sum()
    return inter / union if union else float('nan')


def main(oof_dir, out_dir, annots):
    os.makedirs(out_dir, exist_ok=True)
    summary = []

    for annot in annots:
        print(f"\n================ {annot} ================")
        rf_proba, rf_classes, rf_y, rf_P = load_oof(oof_dir, 'rf', annot)
        xgb_proba, xgb_classes, xgb_y, xgb_P = load_oof(oof_dir, 'xgb', annot)

        # sanity: y_true and P aligned across classifiers (same GroupKFold grouping)
        assert np.array_equal(rf_y, xgb_y), f"y_true mismatch for {annot}"
        assert np.array_equal(rf_P, xgb_P), f"P mismatch for {annot}"
        assert list(rf_classes) == list(xgb_classes), f"classes mismatch for {annot}"

        print(f"windows: {len(rf_y)}, classes: {list(rf_classes)}")

        print("Running cleanlab on RF OOF…", flush=True)
        rf_flags = run_cleanlab(rf_proba, rf_classes, rf_y)
        print("Running cleanlab on XGB OOF…", flush=True)
        xgb_flags = run_cleanlab(xgb_proba, xgb_classes, xgb_y)

        rf_rate, rf_per = diagnostics(rf_flags, rf_y, f'RF {annot}')
        xgb_rate, xgb_per = diagnostics(xgb_flags, xgb_y, f'XGB {annot}')

        jac = jaccard(rf_flags, xgb_flags)
        overlap_count = (rf_flags & xgb_flags).sum()
        print(f"\nRF∩XGB Jaccard = {jac:.3f}  ({overlap_count} windows flagged by both)")

        np.save(os.path.join(out_dir, f'rf_flags_{annot}.npy'), rf_flags)
        np.save(os.path.join(out_dir, f'xgb_flags_{annot}.npy'), xgb_flags)
        summary.append({
            'annot': annot,
            'rf_flag_rate': rf_rate,
            'xgb_flag_rate': xgb_rate,
            'jaccard': jac,
            'n_windows': len(rf_y),
        })

    print("\n================ SUMMARY ================")
    print(pd.DataFrame(summary).to_string(index=False))
    pd.DataFrame(summary).to_csv(os.path.join(out_dir, 'flag_summary.csv'), index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--oof_dir', default='/path/to/data/oof_probs')
    parser.add_argument('--out_dir', default='/path/to/data/cleanlab_flags')
    parser.add_argument('--annots', default='Willetts2018,Walmsley2020')
    args = parser.parse_args()
    main(args.oof_dir, args.out_dir, args.annots.split(','))
