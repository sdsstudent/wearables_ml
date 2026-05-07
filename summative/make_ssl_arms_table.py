"""
Produce the extended SSL arms comparison table with bootstrap CIs.

Reads per-arm held-out predictions plus the bootstrap_summary_Walmsley2020.csv
produced by bootstrap_eval.py (100-iter participant-level resampling). Emits
a point-estimate + CI markdown + CSV ready for the summative draft.

Output:
  summative/tables/table_T5_new_ssl_arms.csv
  summative/tables/table_T5_new_ssl_arms.md
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score


def main():
    intdir = '/path/to/data/intervention'
    outdir = '/path/to/repo/summative/tables'
    os.makedirs(outdir, exist_ok=True)
    annot = 'Walmsley2020'

    y_true = np.load(os.path.join(intdir, f'ssl_y_true_holdout_{annot}.npy'),
                     allow_pickle=True)

    arms = [
        ('baseline',             'baseline (no intervention)',        '—'),
        ('filter',               'filter (rf_flags)',                 '19.2% dropped'),
        ('relabel_consensus',    'relabel rf∩xgb → RF_pred',          '~9% relabelled'),
        ('filter_ssl',           'filter (ssl_flags)',                '11.7% dropped'),
        ('relabel_ssl_self',     'relabel ssl_flags → SSL top-2',     '11.7% relabelled'),
        ('relabel_triple',       'relabel ssl∩rf∩xgb → majority vote','7.5% relabelled'),
    ]

    # Load bootstrap CI (paired against baseline)
    boot = pd.read_csv(os.path.join(intdir, f'bootstrap_summary_{annot}.csv'))
    boot = boot[boot['classifier'] == 'ssl']

    def ci(arm, metric, col_lo, col_hi):
        r = boot[(boot['arm'] == arm) & (boot['metric'] == metric)]
        if r.empty:
            return None, None
        return r[col_lo].iloc[0], r[col_hi].iloc[0]

    rows = []
    for key, label, note in arms:
        path = os.path.join(intdir, f'ssl_{key}_proba_{annot}.npy')
        cls_path = os.path.join(intdir, f'ssl_{key}_classes_{annot}.npy')
        if not os.path.exists(path):
            print(f'  missing: {path}', flush=True)
            continue
        proba = np.load(path)
        classes = np.load(cls_path, allow_pickle=True)
        pred = classes[proba.argmax(1)]
        bacc = balanced_accuracy_score(y_true, pred)
        mF1 = f1_score(y_true, pred, average='macro')

        dbacc_lo, dbacc_hi = ci(key, 'balanced_accuracy',
                                'delta_ci_low', 'delta_ci_high')
        dmf1_lo, dmf1_hi = ci(key, 'macro_f1',
                              'delta_ci_low', 'delta_ci_high')

        rows.append({
            'arm': key,
            'description': label,
            'train_set_change': note,
            'bacc': bacc,
            'macroF1': mF1,
            'dbacc_pp': (bacc - rows[0]['bacc']) * 100 if rows else 0.0,
            'dbacc_ci_low_pp':  dbacc_lo * 100 if dbacc_lo is not None else None,
            'dbacc_ci_high_pp': dbacc_hi * 100 if dbacc_hi is not None else None,
            'dmF1_pp':  (mF1 - rows[0]['macroF1']) * 100 if rows else 0.0,
            'dmF1_ci_low_pp':  dmf1_lo * 100 if dmf1_lo is not None else None,
            'dmF1_ci_high_pp': dmf1_hi * 100 if dmf1_hi is not None else None,
        })

    df = pd.DataFrame(rows)

    csv_path = os.path.join(outdir, 'table_T5_new_ssl_arms.csv')
    df.to_csv(csv_path, index=False)

    md = ['| arm | description | train change | bacc | Δbacc (95% CI) | macroF1 | ΔmF1 (95% CI) |',
          '|---|---|---|---:|---:|---:|---:|']
    for _, r in df.iterrows():
        if r['arm'] == 'baseline':
            md.append(f"| {r['arm']} | {r['description']} | {r['train_set_change']} | "
                      f"{r['bacc']:.4f} | — | {r['macroF1']:.4f} | — |")
        else:
            bci = (f"+{r['dbacc_pp']:.2f} pp "
                   f"[{r['dbacc_ci_low_pp']:+.2f}, {r['dbacc_ci_high_pp']:+.2f}]"
                   if r['dbacc_pp'] >= 0 else
                   f"{r['dbacc_pp']:.2f} pp "
                   f"[{r['dbacc_ci_low_pp']:+.2f}, {r['dbacc_ci_high_pp']:+.2f}]")
            fci = (f"+{r['dmF1_pp']:.2f} pp "
                   f"[{r['dmF1_ci_low_pp']:+.2f}, {r['dmF1_ci_high_pp']:+.2f}]"
                   if r['dmF1_pp'] >= 0 else
                   f"{r['dmF1_pp']:.2f} pp "
                   f"[{r['dmF1_ci_low_pp']:+.2f}, {r['dmF1_ci_high_pp']:+.2f}]")
            md.append(f"| {r['arm']} | {r['description']} | {r['train_set_change']} | "
                      f"{r['bacc']:.4f} | {bci} | {r['macroF1']:.4f} | {fci} |")
    md_path = os.path.join(outdir, 'table_T5_new_ssl_arms.md')
    with open(md_path, 'w') as f:
        f.write('\n'.join(md) + '\n')

    pd.set_option('display.width', 180)
    pd.set_option('display.max_columns', 20)
    print(df.to_string(index=False, float_format='%.4f'), flush=True)
    print(f'\nSaved CSV:  {csv_path}', flush=True)
    print(f'Saved MD:   {md_path}', flush=True)


if __name__ == '__main__':
    main()
