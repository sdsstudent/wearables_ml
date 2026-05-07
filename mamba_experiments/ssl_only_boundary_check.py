"""
Hypothesis test: SSL-only cleanlab flags concentrate near segment boundaries
(displacement noise), while tree-only flags are distributed more uniformly.

Splits training windows (P001-P100 per summative split) into four disjoint
subsets by flag pattern and compares their distance_to_boundary and
is_transition rates.

Subsets:
  triple    : ssl & rf & xgb
  ssl_only  : ssl & ~rf & ~xgb
  tree_only : (rf | xgb) & ~ssl
  unflagged : ~ssl & ~rf & ~xgb

Output: prints a summary table + saves CSV to /path/to/data/logs/.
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
    d2b = np.load(os.path.join(prepdir, 'window_distance_to_boundary.npy'))
    is_trans = np.load(os.path.join(prepdir, 'window_is_transition_Walmsley2020.npy'))

    ssl = np.load(os.path.join(flagdir, 'ssl_flags_Walmsley2020.npy'))
    rf = np.load(os.path.join(flagdir, 'rf_flags_Walmsley2020.npy'))
    xgb = np.load(os.path.join(flagdir, 'xgb_flags_Walmsley2020.npy'))

    # Guard: SSL OOF covers train participants P001-P100 only. Restrict to that set.
    train_ids = [f'P{i:03d}' for i in range(1, 101)]
    train_mask = np.isin(P, train_ids)
    print(f'total windows: {len(P):,}  train windows: {train_mask.sum():,}',
          flush=True)
    print(f'flag arrays: ssl={ssl.shape} rf={rf.shape} xgb={xgb.shape}', flush=True)
    print(f'd2b shape: {d2b.shape}  is_trans shape: {is_trans.shape}', flush=True)

    # If flag arrays are train-only (P001-P100), they should have length = train_mask.sum()
    # If they are full-length (all participants), they should have length = len(P).
    if len(ssl) == train_mask.sum():
        mode = 'train_only_flags'
        d2b_t = d2b[train_mask]
        trans_t = is_trans[train_mask]
    elif len(ssl) == len(P):
        mode = 'full_flags'
        d2b_t = d2b
        trans_t = is_trans
        # we only care about train windows for this analysis (SSL OOF domain)
        ssl, rf, xgb = ssl[train_mask], rf[train_mask], xgb[train_mask]
        d2b_t, trans_t = d2b_t[train_mask], trans_t[train_mask]
    else:
        raise RuntimeError(f'unexpected flag length {len(ssl)}')
    print(f'flag mode: {mode}', flush=True)

    # Subsets (must be boolean arrays of the same length)
    any_tree = rf | xgb
    triple = ssl & rf & xgb
    ssl_only = ssl & ~any_tree
    tree_only = any_tree & ~ssl
    unflagged = ~ssl & ~any_tree

    N = len(ssl)
    print(f'\n=== flag subset sizes (on train windows, {N:,} total) ===',
          flush=True)
    for name, mask in [('triple', triple), ('ssl_only', ssl_only),
                       ('tree_only', tree_only), ('unflagged', unflagged)]:
        print(f'  {name:10s}: {mask.sum():>8,} ({mask.mean()*100:5.2f}%)', flush=True)

    # Per-subset stats on distance_to_boundary and is_transition
    rows = []
    for name, mask in [('triple', triple), ('ssl_only', ssl_only),
                       ('tree_only', tree_only), ('unflagged', unflagged)]:
        if mask.sum() == 0:
            continue
        d = d2b_t[mask]
        t = trans_t[mask]
        rows.append({
            'subset': name,
            'n': int(mask.sum()),
            'pct_of_train': float(mask.mean() * 100),
            'd2b_mean': float(d.mean()),
            'd2b_median': float(np.median(d)),
            'd2b_p25': float(np.quantile(d, 0.25)),
            'd2b_p75': float(np.quantile(d, 0.75)),
            'is_transition_rate': float(t.mean()),
        })
    df = pd.DataFrame(rows)
    print('\n=== distance_to_boundary / is_transition by flag subset ===',
          flush=True)
    print(df.to_string(index=False), flush=True)

    out = os.path.join(outdir, 'ssl_only_boundary_check.csv')
    df.to_csv(out, index=False)
    print(f'\nSaved to {out}', flush=True)

    # Quick sanity: ratio SSL-only / unflagged for boundary metrics
    print('\n=== relative enrichment vs unflagged ===', flush=True)
    unf = df.loc[df['subset'] == 'unflagged'].iloc[0]
    for name in ['triple', 'ssl_only', 'tree_only']:
        r = df.loc[df['subset'] == name].iloc[0]
        d_ratio = r['d2b_mean'] / unf['d2b_mean']
        t_ratio = (r['is_transition_rate'] /
                   max(unf['is_transition_rate'], 1e-12))
        print(f'  {name:10s}: d2b_mean ratio={d_ratio:.3f}  '
              f'is_transition ratio={t_ratio:.3f}', flush=True)

    # A one-sided sanity check: fraction of each subset at distance <= 1 (touches boundary)
    print('\n=== fraction at distance_to_boundary <= 1 ===', flush=True)
    for name, mask in [('triple', triple), ('ssl_only', ssl_only),
                       ('tree_only', tree_only), ('unflagged', unflagged)]:
        if mask.sum() == 0:
            continue
        frac = (d2b_t[mask] <= 1).mean()
        print(f'  {name:10s}: {frac*100:5.2f}%', flush=True)


if __name__ == '__main__':
    main()
