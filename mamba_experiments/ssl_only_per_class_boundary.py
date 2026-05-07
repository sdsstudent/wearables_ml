"""
Per-class version of ssl_only_boundary_check.py.

For each Walmsley2020 class, compute how close SSL-only (vs tree-only, vs
triple, vs unflagged) flags are to segment boundaries. Motivation: if photo-
grid 30s sampling predominantly drops short MVPA bursts, then SSL-only MVPA
flags should concentrate near boundaries MORE than SSL-only light/sedentary.

Output: /path/to/data/logs/ssl_only_per_class_boundary.csv
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd


def main():
    prepdir = '/path/to/data/prepared_data'
    flagdir = '/path/to/data/cleanlab_flags'
    outdir = '/path/to/data/logs'
    os.makedirs(outdir, exist_ok=True)

    P = np.load(os.path.join(prepdir, 'P.npy'), allow_pickle=True)
    Y = np.load(os.path.join(prepdir, 'Y_Walmsley2020.npy'), allow_pickle=True)
    d2b = np.load(os.path.join(prepdir, 'window_distance_to_boundary.npy'))
    is_trans = np.load(os.path.join(prepdir, 'window_is_transition_Walmsley2020.npy'))
    ssl = np.load(os.path.join(flagdir, 'ssl_flags_Walmsley2020.npy'))
    rf = np.load(os.path.join(flagdir, 'rf_flags_Walmsley2020.npy'))
    xgb = np.load(os.path.join(flagdir, 'xgb_flags_Walmsley2020.npy'))

    # Restrict to train participants (SSL OOF domain)
    train_ids = [f'P{i:03d}' for i in range(1, 101)]
    train_mask = np.isin(P, train_ids)
    Y_t = Y[train_mask]
    d2b_t = d2b[train_mask]
    trans_t = is_trans[train_mask]
    # flag arrays already train-only (verified in ssl_only_boundary_check)
    assert len(ssl) == train_mask.sum(), f'len(ssl)={len(ssl)} train={train_mask.sum()}'

    any_tree = rf | xgb
    subsets = {
        'triple':    ssl & rf & xgb,
        'ssl_only':  ssl & ~any_tree,
        'tree_only': any_tree & ~ssl,
        'unflagged': ~ssl & ~any_tree,
    }
    classes = sorted(np.unique(Y_t).tolist())

    rows = []
    for cls in classes:
        cls_mask = Y_t == cls
        for sname, smask in subsets.items():
            m = cls_mask & smask
            if m.sum() == 0:
                continue
            rows.append({
                'class': cls,
                'subset': sname,
                'n': int(m.sum()),
                'pct_of_class': float(m.sum() / cls_mask.sum() * 100),
                'd2b_mean': float(d2b_t[m].mean()),
                'd2b_median': float(np.median(d2b_t[m])),
                'is_transition_rate': float(trans_t[m].mean()),
            })
    df = pd.DataFrame(rows)

    out = os.path.join(outdir, 'ssl_only_per_class_boundary.csv')
    df.to_csv(out, index=False)
    print(f'Saved to {out}\n', flush=True)

    # Pretty print pivot
    print('=== distance_to_boundary median (seconds) by class × subset ===',
          flush=True)
    piv_d = df.pivot(index='class', columns='subset', values='d2b_median')
    print(piv_d.to_string(float_format='%.0f'), flush=True)

    print('\n=== is_transition_rate (%) by class × subset ===', flush=True)
    piv_t = df.pivot(index='class', columns='subset',
                     values='is_transition_rate') * 100
    print(piv_t.to_string(float_format='%.2f'), flush=True)

    print('\n=== SSL-only enrichment vs unflagged (same class) ===', flush=True)
    enrich = []
    for cls in classes:
        unf = df[(df['class'] == cls) & (df['subset'] == 'unflagged')]
        so = df[(df['class'] == cls) & (df['subset'] == 'ssl_only')]
        if len(unf) and len(so):
            enrich.append({
                'class': cls,
                'd2b_ratio': so['d2b_mean'].iloc[0] / unf['d2b_mean'].iloc[0],
                'trans_ratio': (so['is_transition_rate'].iloc[0] /
                                max(unf['is_transition_rate'].iloc[0], 1e-12)),
                'n_ssl_only': int(so['n'].iloc[0]),
            })
    e = pd.DataFrame(enrich)
    print(e.to_string(index=False, float_format='%.3f'), flush=True)


if __name__ == '__main__':
    main()
