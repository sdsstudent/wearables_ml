"""
Level 3 intervention: train 5 arms × classifier on P001-P100, predict on
P101-P151, save predictions. Arms (plan.md §Level 3, 2026-04-22):

  1. baseline         — w=1
  2. filter           — w=0 if cleanlab flag else 1
  3. reweight_exp30   — w = 1 - exp(-distance / 30s)   [main]
  4. relabel_consensus— y'=RF_pred if (RF_flag ∧ XGB_flag ∧ RF_pred==XGB_pred
                        ∧ RF_conf>0.6); else y.  w=1
  5. relabel_full     — y'=RF_pred if RF_flag else y.  w=1

Held-out labels are the ORIGINAL CAPTURE-24 labels (never relabelled). Any
relabelling is training-side only, which is the standard cleanlab pattern
and avoids evaluation leakage.

XGB composes arm sample_weight with class-balanced weight (per §3.2 decision).
RF uses BalancedRandomForestClassifier which does per-tree class balancing
already; we pass sample_weight as an additional factor.
"""
import argparse
import gc
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'capture24'))

from flag_analysis_utils import load_analysis_df  # noqa: E402
from rf import load_rf  # noqa: E402
from xgb import load_xgb  # noqa: E402


def build_arms(df, tau=30.0):
    """Given a df at train-row granularity, return dict arm_name → (w, y_override).
    y_override is None if labels are unchanged, else an ndarray of strings."""
    n = len(df)
    y_orig = df['class'].astype(object).to_numpy()
    rf_flag = df['rf_flag'].to_numpy()
    xgb_flag = df['xgb_flag'].to_numpy()
    rf_pred = df['rf_pred'].astype(object).to_numpy()
    xgb_pred = df['xgb_pred'].astype(object).to_numpy()
    rf_conf = df['rf_conf'].to_numpy()
    distance = df['distance'].to_numpy()

    arms = {}

    arms['baseline'] = (np.ones(n, dtype=np.float32), None)

    w_filter = np.where(rf_flag, 0.0, 1.0).astype(np.float32)
    arms['filter'] = (w_filter, None)

    # exponential reweighting with various τ
    for tau_val in (30, 60, 90, 180, 300):
        w = (1.0 - np.exp(-distance / tau_val)).astype(np.float32)
        key = f'reweight_exp{tau_val}'
        arms[key] = (w, None)

    # sigmoid: sharp transition around 30s, width 10s
    w_sig = (1.0 / (1.0 + np.exp(-(distance - 30) / 10))).astype(np.float32)
    arms['reweight_sigmoid'] = (w_sig, None)

    # binary cut-off at 60s: half weight for near, full for far
    w_cut = np.where(distance < 60, 0.5, 1.0).astype(np.float32)
    arms['reweight_cutoff60'] = (w_cut, None)

    # class-specific τ (variant C): τ=30 for sedentary+MVPA, ∞ for light+sleep
    classes_with_tau = {'sedentary', 'moderate-vigorous'}
    w_class = np.ones(n, dtype=np.float32)
    mask_tau = np.isin(y_orig, list(classes_with_tau))
    w_class[mask_tau] = 1.0 - np.exp(-distance[mask_tau] / 30.0)
    arms['reweight_class_specific'] = (w_class, None)

    consensus_mask = rf_flag & xgb_flag & (rf_pred == xgb_pred) & (rf_conf > 0.6)
    y_cons = y_orig.copy()
    y_cons[consensus_mask] = rf_pred[consensus_mask]
    arms['relabel_consensus'] = (np.ones(n, dtype=np.float32), y_cons)

    y_full = y_orig.copy()
    y_full[rf_flag] = rf_pred[rf_flag]
    arms['relabel_full'] = (np.ones(n, dtype=np.float32), y_full)

    return arms, {
        'n_filter_dropped': int(rf_flag.sum()),
        'n_consensus_relabelled': int(consensus_mask.sum()),
        'n_full_relabelled': int(rf_flag.sum()),
    }


def train_rf(X, y, w, n_jobs):
    """BalancedRandomForest with sample_weight."""
    model = load_rf(n_jobs=n_jobs, oob_score=False)
    if w is not None and not np.allclose(w, 1.0):
        model.fit(X, y, sample_weight=w)
    else:
        model.fit(X, y)
    return model


def train_xgb(X, y, w, n_jobs):
    """XGBoost, composing arm weight with class-balanced (per §3.2)."""
    le = LabelEncoder().fit(y)
    y_enc = le.transform(y)
    balanced = compute_sample_weight('balanced', y)
    w_final = (balanced if w is None else w * balanced).astype(np.float32)
    model = load_xgb(n_jobs=n_jobs)
    model.fit(X, y_enc, sample_weight=w_final)
    return model, le


def predict_rf(model, X):
    return model.predict_proba(X), np.asarray(model.classes_, dtype=object)


def predict_xgb(model, le, X):
    return model.predict_proba(X), np.asarray(le.classes_, dtype=object)


def main(annot, datadir, out_intdir, n_jobs, tau, classifiers):
    os.makedirs(out_intdir, exist_ok=True)

    df_all = load_analysis_df(annot=annot)

    train_ids = [f'P{i:03d}' for i in range(1, 101)]
    mask_train_df = df_all['participant'].isin(train_ids).to_numpy()
    df_train = df_all.loc[mask_train_df].reset_index(drop=True)
    print(f'[setup] {annot}: train rows in df = {len(df_train):,} (expected 626,314)', flush=True)

    X_feats = pd.read_pickle(os.path.join(datadir, 'X_feats.pkl')).values.astype(np.float32)
    P_all = np.load(os.path.join(datadir, 'P.npy'))
    y_all = np.load(os.path.join(datadir, f'Y_{annot}.npy'), allow_pickle=True)
    train_mask = np.isin(P_all, train_ids)
    test_mask = ~train_mask

    X_train = X_feats[train_mask]
    X_test = X_feats[test_mask]
    y_train_orig = y_all[train_mask]
    y_test = y_all[test_mask]
    P_test = P_all[test_mask]
    print(f'[setup] X_train {X_train.shape}, X_test {X_test.shape}', flush=True)

    assert len(X_train) == len(df_train), \
        f'row-count mismatch X_train={len(X_train)} df_train={len(df_train)}'
    assert np.array_equal(df_train['class'].astype(object).to_numpy(), y_train_orig), \
        'df row order does not match X_train row order'

    arms, arm_info = build_arms(df_train, tau=tau)
    print(f'[arms] n_filter_dropped={arm_info["n_filter_dropped"]:,} '
          f'n_consensus_relabelled={arm_info["n_consensus_relabelled"]:,} '
          f'n_full_relabelled={arm_info["n_full_relabelled"]:,}', flush=True)

    np.save(os.path.join(out_intdir, f'y_true_holdout_{annot}.npy'), y_test)
    np.save(os.path.join(out_intdir, f'P_holdout_{annot}.npy'), P_test)

    for clf_name in classifiers:
        for arm_name, (w, y_override) in arms.items():
            tag = f'{clf_name}.{arm_name}'
            out_path = os.path.join(out_intdir, f'{clf_name}_{arm_name}_proba_{annot}.npy')
            if os.path.exists(out_path):
                print(f'[{tag}] SKIP (already saved)', flush=True)
                continue
            t0 = time.time()
            y_for_fit = y_train_orig if y_override is None else y_override
            print(f'\n[{tag}] training…', flush=True)
            if clf_name == 'rf':
                model = train_rf(X_train, y_for_fit, w, n_jobs=n_jobs)
                proba, classes = predict_rf(model, X_test)
            elif clf_name == 'xgb':
                model, le = train_xgb(X_train, y_for_fit, w, n_jobs=n_jobs)
                proba, classes = predict_xgb(model, le, X_test)
            else:
                raise ValueError(clf_name)

            elapsed = time.time() - t0
            np.save(os.path.join(out_intdir, f'{clf_name}_{arm_name}_proba_{annot}.npy'), proba)
            np.save(os.path.join(out_intdir, f'{clf_name}_{arm_name}_classes_{annot}.npy'), classes)
            print(f'[{tag}] done in {elapsed:.0f}s, saved proba {proba.shape}', flush=True)

            del model
            if clf_name == 'xgb':
                del le
            gc.collect()

    print('\n[ALL DONE]', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--annot', default='Walmsley2020',
                        choices=['Walmsley2020', 'Willetts2018'])
    parser.add_argument('--datadir', default='/path/to/data/prepared_data')
    parser.add_argument('--outdir', default='/path/to/data/intervention')
    parser.add_argument('--n_jobs', type=int, default=64)
    parser.add_argument('--tau', type=float, default=30.0)
    parser.add_argument('--classifiers', default='rf,xgb')
    args = parser.parse_args()
    main(args.annot, args.datadir, args.outdir, args.n_jobs, args.tau,
         args.classifiers.split(','))
