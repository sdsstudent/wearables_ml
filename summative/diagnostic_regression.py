"""
Diagnostic logistic regression: does cleanlab's per-window flag probability
decrease with distance to the nearest annotation boundary?

Model:
    logit P(flag_i) = β0 + β1 · log1p(distance_i)
                        + β2 · is_transition_i
                        + γ · class_FE
                        + α · participant_FE
                        + ε
with cluster-robust standard errors by participant.

Rationale for specification:
  - log1p(distance): mechanism is photo-proximity uncertainty that decays
    nonlinearly with seconds from boundary; log captures the "near-boundary
    effect is larger per unit distance when you're close" intuition.
  - class_FE: mandatory per §4.2 obs A (bicycling 1% prevalence yet 13%
    flag rate, vs sit-stand 40% / 20%) — flag rate tracks class
    distinguishability, not prevalence, so class must be controlled.
  - participant_FE: absorb stable per-participant labeler-consistency /
    activity-mix / sensor-wear heterogeneity.
  - cluster-robust SE by participant: the unit of independent observation
    is a participant-day; windows within a participant are not iid.

Main spec: RF flags × Walmsley × non-sleep (primary). Sensitivity: all
other (classifier, annotation, sleep-inclusion) combinations.

Writes a tidy results table to /path/to/data/regression_results/.
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import statsmodels.api as sm


ANNOT_CLASSES = {
    'Walmsley2020': ['light', 'moderate-vigorous', 'sedentary', 'sleep'],
    'Willetts2018': ['bicycling', 'mixed', 'sit-stand', 'sleep', 'vehicle', 'walking'],
}
SLEEP_LABELS = {'sleep'}


def load_for_spec(datadir, oofdir, flagdir, annot, classifier):
    P = np.load(os.path.join(datadir, 'P.npy'))
    dist = np.load(os.path.join(datadir, 'window_distance_to_boundary.npy'))
    is_trans = np.load(os.path.join(datadir, f'window_is_transition_{annot}.npy'))

    train_ids = [f'P{i:03d}' for i in range(1, 101)]
    mask_train = np.isin(P, train_ids)

    y_flag = np.load(os.path.join(flagdir, f'{classifier}_flags_{annot}.npy'))
    y_label = np.load(os.path.join(oofdir, f'{classifier}_oof_y_true_{annot}.npy'),
                      allow_pickle=True)
    y_P = np.load(os.path.join(oofdir, f'{classifier}_oof_P_{annot}.npy'),
                  allow_pickle=True)

    assert len(y_flag) == mask_train.sum(), \
        f'flag length {len(y_flag)} != train subset size {mask_train.sum()}'

    df = pd.DataFrame({
        'flag': y_flag.astype(int),
        'distance': dist[mask_train],
        'is_transition': is_trans[mask_train].astype(int),
        'class': y_label,
        'participant': y_P,
    })
    df['log1p_distance'] = np.log1p(df['distance'])
    return df


def fit_spec(df, exclude_sleep=True, name=''):
    sub = df[df['class'] != 'sleep'].copy() if exclude_sleep else df.copy()

    sub['class'] = pd.Categorical(sub['class'])
    sub['participant'] = pd.Categorical(sub['participant'])

    X = pd.get_dummies(sub[['class', 'participant']], drop_first=True, dtype=float)
    X['log1p_distance'] = sub['log1p_distance'].values
    X['is_transition'] = sub['is_transition'].values
    X = sm.add_constant(X, has_constant='add')
    y = sub['flag'].values

    t0 = time.time()
    model = sm.Logit(y, X)
    res = model.fit(
        disp=False,
        method='lbfgs',
        maxiter=200,
        cov_type='cluster',
        cov_kwds={'groups': sub['participant'].cat.codes.values},
    )
    elapsed = time.time() - t0

    print(f"\n=== {name} ===  n={len(sub):,}  time={elapsed:.1f}s")
    print(f"  log-likelihood = {res.llf:.1f}")
    print(f"  McFadden pseudo-R² = {1 - res.llf / res.llnull:.4f}")
    print(f"  overall flag rate = {y.mean():.4f}")

    focal = [c for c in X.columns if c in ('log1p_distance', 'is_transition') or c.startswith('class_')]
    table = pd.DataFrame({
        'coef': res.params,
        'se': res.bse,
        'z': res.tvalues,
        'p': res.pvalues,
        'ci_low': res.conf_int()[0],
        'ci_high': res.conf_int()[1],
    }).loc[focal]
    table['odds_ratio'] = np.exp(table['coef'])
    table['or_ci_low'] = np.exp(table['ci_low'])
    table['or_ci_high'] = np.exp(table['ci_high'])

    print(table.round(4).to_string())

    b = res.params['log1p_distance']
    se = res.bse['log1p_distance']
    print(f"\n  β_log1p_distance = {b:.4f} (SE {se:.4f}, p = {res.pvalues['log1p_distance']:.2e})")
    print(f"  OR per doubling of distance = {np.exp(b * np.log(2)):.4f}")

    return table, res


def marginal_at_distances(res, df, classifier, annot, distances=(0, 10, 30, 60, 180, 600)):
    """Predicted P(flag) at specified distances, holding class at mode,
    participant at a specific pid (P050), is_transition=0."""
    ref_class = df['class'].mode().iloc[0]
    ref_pid = 'P050'
    out = []
    for d in distances:
        sub = df[(df['class'] == ref_class) & (df['participant'] == ref_pid)].head(1).copy()
        if len(sub) == 0:
            continue
        sub['distance'] = d
        sub['log1p_distance'] = np.log1p(d)
        sub['is_transition'] = 0
        sub['class'] = pd.Categorical(sub['class'], categories=df['class'].unique())
        sub['participant'] = pd.Categorical(sub['participant'], categories=df['participant'].unique())
        X = pd.get_dummies(sub[['class', 'participant']], drop_first=True, dtype=float)
        X['log1p_distance'] = sub['log1p_distance'].values
        X['is_transition'] = sub['is_transition'].values
        X = sm.add_constant(X, has_constant='add')
        for col in res.params.index:
            if col not in X.columns:
                X[col] = 0.0
        X = X[res.params.index]
        p = float(np.asarray(res.predict(X))[0])
        out.append({'distance_s': d, 'p_flag': p, 'ref_class': ref_class, 'ref_pid': ref_pid})
    return pd.DataFrame(out)


def main(datadir, oofdir, flagdir, outdir):
    os.makedirs(outdir, exist_ok=True)
    specs = []
    all_coef = []
    all_marg = []

    for annot in ('Walmsley2020', 'Willetts2018'):
        for classifier in ('rf', 'xgb'):
            df = load_for_spec(datadir, oofdir, flagdir, annot, classifier)
            for exclude_sleep in (True, False):
                tag = 'nonsleep' if exclude_sleep else 'all'
                name = f'{classifier.upper()} × {annot} × {tag}'
                table, res = fit_spec(df, exclude_sleep=exclude_sleep, name=name)
                table['spec'] = name
                table['term'] = table.index
                all_coef.append(table.reset_index(drop=True))

                m = marginal_at_distances(res, df if not exclude_sleep
                                          else df[df['class'] != 'sleep'],
                                          classifier, annot)
                m['spec'] = name
                all_marg.append(m)

                specs.append({
                    'classifier': classifier,
                    'annot': annot,
                    'sleep_included': not exclude_sleep,
                    'n': int(res.nobs),
                    'flag_rate': float(df[df['class'] != 'sleep']['flag'].mean()
                                       if exclude_sleep else df['flag'].mean()),
                    'log1p_distance_coef': float(res.params['log1p_distance']),
                    'log1p_distance_se': float(res.bse['log1p_distance']),
                    'log1p_distance_p': float(res.pvalues['log1p_distance']),
                    'is_transition_coef': float(res.params['is_transition']),
                    'is_transition_se': float(res.bse['is_transition']),
                    'is_transition_p': float(res.pvalues['is_transition']),
                    'mcfadden_r2': float(1 - res.llf / res.llnull),
                    'llf': float(res.llf),
                })

    summary = pd.DataFrame(specs)
    summary.to_csv(os.path.join(outdir, 'regression_summary.csv'), index=False)
    pd.concat(all_coef, ignore_index=True).to_csv(
        os.path.join(outdir, 'regression_coefficients.csv'), index=False)
    pd.concat(all_marg, ignore_index=True).to_csv(
        os.path.join(outdir, 'regression_marginals.csv'), index=False)

    print('\n================ HEADLINE SUMMARY ================')
    cols = ['classifier', 'annot', 'sleep_included', 'n',
            'log1p_distance_coef', 'log1p_distance_p',
            'is_transition_coef', 'mcfadden_r2']
    print(summary[cols].round(4).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--datadir', default='/path/to/data/prepared_data')
    parser.add_argument('--oofdir', default='/path/to/data/oof_probs')
    parser.add_argument('--flagdir', default='/path/to/data/cleanlab_flags')
    parser.add_argument('--outdir', default='/path/to/data/regression_results')
    args = parser.parse_args()
    main(args.datadir, args.oofdir, args.flagdir, args.outdir)
