"""
Evaluate the two new RF-with-HMM-flag arms (filter_hmm, relabel_consensus_hmm)
against:
  - RF baseline                         (current Table 2 anchor)
  - RF + filter (raw RF flags)          (current best raw-flag filter)
  - RF + relabel_consensus (raw flags)  (current best raw-flag relabel)

Two passes:
  1. Raw held-out predictions: bootstrap CIs on bAcc / mF1, paired deltas vs
     RF baseline.
  2. + HMM smoothing on top: report point estimates of bAcc/mF1 (HMM fit on
     P001-P100 RF OOF, applied per-participant to held-out arm predictions).
"""
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'capture24'))
from hmm import HMM  # noqa: E402

ANNOT = 'Walmsley2020'
INTDIR = '/path/to/data/intervention'
OOFDIR = '/path/to/data/oof_probs'
ARMS = [
    ('rf', 'baseline'),
    ('rf', 'filter'),
    ('rf', 'relabel_consensus'),
    ('rf', 'filter_hmm'),
    ('rf', 'relabel_consensus_hmm'),
]


def load_pred(clf, arm):
    proba = np.load(os.path.join(INTDIR, f'{clf}_{arm}_proba_{ANNOT}.npy'))
    classes = np.load(os.path.join(INTDIR, f'{clf}_{arm}_classes_{ANNOT}.npy'),
                      allow_pickle=True)
    return classes[proba.argmax(axis=1)]


def bootstrap_paired(y_true, P, preds, n_iter=100, seed=42):
    rng = np.random.default_rng(seed)
    unique_pids = np.unique(P)
    pid_to_idx = {pid: np.where(P == pid)[0] for pid in unique_pids}

    results = defaultdict(lambda: defaultdict(list))
    deltas = defaultdict(lambda: defaultdict(list))
    base_key = ('rf', 'baseline')
    for _ in range(n_iter):
        sample = rng.choice(unique_pids, size=len(unique_pids), replace=True)
        idx = np.concatenate([pid_to_idx[p] for p in sample])
        y_b = y_true[idx]
        base_b = balanced_accuracy_score(y_b, preds[base_key][idx])
        base_f = f1_score(y_b, preds[base_key][idx], average='macro')
        for k, p in preds.items():
            b = balanced_accuracy_score(y_b, p[idx])
            f = f1_score(y_b, p[idx], average='macro')
            results[k]['bacc'].append(b)
            results[k]['mf1'].append(f)
            deltas[k]['bacc'].append(b - base_b)
            deltas[k]['mf1'].append(f - base_f)
    return results, deltas


def fit_chan_hmm():
    proba = np.load(os.path.join(OOFDIR, f'rf_oof_proba_{ANNOT}.npy'))
    y_tr = np.load(os.path.join(OOFDIR, f'rf_oof_y_true_{ANNOT}.npy'),
                   allow_pickle=True)
    P_tr = np.load(os.path.join(OOFDIR, f'rf_oof_P_{ANNOT}.npy'),
                   allow_pickle=True)
    hmm = HMM()
    hmm.fit(proba, y_tr, groups=P_tr)
    return hmm


def main():
    y_test = np.load(os.path.join(INTDIR, f'y_true_holdout_{ANNOT}.npy'),
                     allow_pickle=True)
    P_test = np.load(os.path.join(INTDIR, f'P_holdout_{ANNOT}.npy'),
                     allow_pickle=True)

    preds = {(c, a): load_pred(c, a) for c, a in ARMS}

    print('=' * 72)
    print('Held-out raw scores (point estimates):')
    print('=' * 72)
    for k, p in preds.items():
        b = balanced_accuracy_score(y_test, p)
        f = f1_score(y_test, p, average='macro')
        print(f'  {k[0]} {k[1]:25s}  bacc={b:.4f}  mF1={f:.4f}')

    print('\n' + '=' * 72)
    print('Paired participant bootstrap (n_iter=100) vs rf.baseline:')
    print('=' * 72)
    results, deltas = bootstrap_paired(y_test, P_test, preds, n_iter=100)

    rows = []
    for k in preds:
        bacc_arr = np.array(results[k]['bacc'])
        mf1_arr = np.array(results[k]['mf1'])
        d_b = np.array(deltas[k]['bacc'])
        d_f = np.array(deltas[k]['mf1'])
        rows.append({
            'classifier': k[0],
            'arm': k[1],
            'bacc_mean': bacc_arr.mean(),
            'bacc_lo': np.percentile(bacc_arr, 2.5),
            'bacc_hi': np.percentile(bacc_arr, 97.5),
            'mf1_mean': mf1_arr.mean(),
            'mf1_lo': np.percentile(mf1_arr, 2.5),
            'mf1_hi': np.percentile(mf1_arr, 97.5),
            'dbacc_mean': d_b.mean(),
            'dbacc_lo': np.percentile(d_b, 2.5),
            'dbacc_hi': np.percentile(d_b, 97.5),
            'dmf1_mean': d_f.mean(),
            'dmf1_lo': np.percentile(d_f, 2.5),
            'dmf1_hi': np.percentile(d_f, 97.5),
            'p_better_bacc': float((d_b > 0).mean()),
            'p_better_mf1': float((d_f > 0).mean()),
        })
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format='%.4f'))
    df.to_csv(os.path.join(INTDIR, 'hmm_flag_arms_bootstrap.csv'), index=False)
    print(f'\nsaved {INTDIR}/hmm_flag_arms_bootstrap.csv')

    print('\n' + '=' * 72)
    print('+ HMM smoothing on each arm (point estimates):')
    print('=' * 72)
    print('fitting HMM…', flush=True)
    hmm = fit_chan_hmm()
    rows_hmm = []
    for k, p in preds.items():
        p_hmm = hmm.predict(p, groups=P_test)
        b = balanced_accuracy_score(y_test, p_hmm)
        f = f1_score(y_test, p_hmm, average='macro')
        b_raw = balanced_accuracy_score(y_test, p)
        f_raw = f1_score(y_test, p, average='macro')
        rows_hmm.append({
            'classifier': k[0],
            'arm': k[1],
            'raw_bacc': b_raw, 'hmm_bacc': b, 'dbacc_pp': (b - b_raw) * 100,
            'raw_mf1': f_raw, 'hmm_mf1': f, 'dmf1_pp': (f - f_raw) * 100,
        })
        print(f'  {k[0]} {k[1]:25s}  '
              f'raw bacc={b_raw:.4f} mF1={f_raw:.4f}  '
              f'+HMM bacc={b:.4f} mF1={f:.4f}  '
              f'(+{(b - b_raw) * 100:.2f}pp / +{(f - f_raw) * 100:.2f}pp)')
    df_hmm = pd.DataFrame(rows_hmm)
    df_hmm.to_csv(os.path.join(INTDIR, 'hmm_flag_arms_hmm_composed.csv'),
                  index=False)
    print(f'\nsaved {INTDIR}/hmm_flag_arms_hmm_composed.csv')


if __name__ == '__main__':
    main()
