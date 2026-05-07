"""
Apply HMM post-processing to saved held-out predictions.

Protocol:
  - Fit HMM transition matrix from training-set true-label sequences
    (Y_Walmsley on P001-P100). Classifier-independent.
  - Fit HMM emission matrix from RF OOF predictions on P001-P100 vs true
    Y_Walmsley. This calibrates P(observed_class | true_class) on RF
    behaviour. Used as a shared emission approximation for all classifiers.
  - Apply Viterbi decoding to held-out predictions from each arm, then
    evaluate.

Caveat for SSL: emission is calibrated on RF, not SSL. The HMM's smoothing
effect is therefore not exact for SSL but is a reasonable approximation —
RF and SSL have similar per-class confusion structure on CAPTURE-24 (see
§4.2). Documented as limitation in §5.2.

Uses capture24/hmm.py directly (bidirectional HMM with Viterbi decoding).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    matthews_corrcoef,
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'capture24'))
from hmm import HMM  # noqa: E402


ANNOT = 'Walmsley2020'
DATADIR = '/path/to/data/prepared_data'
INTDIR = '/path/to/data/intervention'
OOFDIR = '/path/to/data/oof_probs'
ARMS = ['baseline', 'filter', 'reweight_exp30', 'relabel_consensus', 'relabel_full']


def fit_hmm():
    """Fit HMM from training-set Y_true + RF OOF predicted probabilities.

    Uses the OOF files' own index (rf_oof_*_{ANNOT}.npy) rather than
    prepared_data/P.npy, because OOF arrays are aligned to labelled train
    windows only (626k rows) and not to the full 934k prepared X.npy.

    Passes proba (2D) directly to HMM.fit because capture24/hmm.py's 1D
    branch incorrectly vstacks one-hots (wrong emission shape).
    """
    Y_tr = np.load(os.path.join(OOFDIR, f'rf_oof_y_true_{ANNOT}.npy'),
                   allow_pickle=True)
    P_tr = np.load(os.path.join(OOFDIR, f'rf_oof_P_{ANNOT}.npy'),
                   allow_pickle=True)
    proba = np.load(os.path.join(OOFDIR, f'rf_oof_proba_{ANNOT}.npy'))

    hmm = HMM()
    hmm.fit(proba, Y_tr, groups=P_tr)
    print(f'HMM fit: {len(hmm.labels)} classes = {list(hmm.labels)}')
    print(f'  transition matrix (rows = from, cols = to):')
    print(pd.DataFrame(hmm.transmat,
                       index=hmm.labels, columns=hmm.labels).round(3).to_string())
    return hmm


def evaluate(y_true, y_pred, name):
    return {
        'arm': name,
        'bacc': balanced_accuracy_score(y_true, y_pred),
        'macroF1': f1_score(y_true, y_pred, average='macro', zero_division=0),
        'kappa': cohen_kappa_score(y_true, y_pred),
        'mcc': matthews_corrcoef(y_true, y_pred),
    }


def main(classifiers, outdir):
    os.makedirs(outdir, exist_ok=True)
    hmm = fit_hmm()

    y_test = np.load(os.path.join(INTDIR, f'y_true_holdout_{ANNOT}.npy'),
                     allow_pickle=True)
    P_test = np.load(os.path.join(INTDIR, f'P_holdout_{ANNOT}.npy'),
                     allow_pickle=True)

    results = []
    for clf in classifiers:
        for arm in ARMS:
            proba_path = os.path.join(INTDIR, f'{clf}_{arm}_proba_{ANNOT}.npy')
            if not os.path.exists(proba_path):
                continue
            proba = np.load(proba_path)
            classes = np.load(os.path.join(INTDIR,
                                           f'{clf}_{arm}_classes_{ANNOT}.npy'),
                              allow_pickle=True)
            pred = classes[proba.argmax(1)]

            raw_metrics = evaluate(y_test, pred, f'{clf}_{arm}_raw')
            raw_metrics['classifier'] = clf
            raw_metrics['base_arm'] = arm
            raw_metrics['hmm'] = False

            pred_hmm = hmm.predict(pred, groups=P_test)
            hmm_metrics = evaluate(y_test, pred_hmm, f'{clf}_{arm}_hmm')
            hmm_metrics['classifier'] = clf
            hmm_metrics['base_arm'] = arm
            hmm_metrics['hmm'] = True

            results.append(raw_metrics)
            results.append(hmm_metrics)
            print(
                f'{clf} {arm:22s}: '
                f'raw bacc={raw_metrics["bacc"]:.4f} macroF1={raw_metrics["macroF1"]:.4f}  '
                f'+HMM bacc={hmm_metrics["bacc"]:.4f} macroF1={hmm_metrics["macroF1"]:.4f}  '
                f'Δbacc={hmm_metrics["bacc"]-raw_metrics["bacc"]:+.4f}  '
                f'ΔF1={hmm_metrics["macroF1"]-raw_metrics["macroF1"]:+.4f}',
                flush=True,
            )

            np.save(os.path.join(outdir, f'{clf}_{arm}_hmm_pred_{ANNOT}.npy'),
                    pred_hmm)

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(outdir, f'hmm_summary_{ANNOT}.csv'), index=False)
    print(f'\nSaved {outdir}/hmm_summary_{ANNOT}.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--classifiers', default='rf,xgb,ssl')
    parser.add_argument('--outdir', default='/path/to/data/intervention/hmm')
    args = parser.parse_args()
    main(args.classifiers.split(','), args.outdir)
