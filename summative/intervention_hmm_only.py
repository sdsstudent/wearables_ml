"""
Additional arm: relabel ALL HMM-flagged windows to HMM_argmax, no XGB gate.
Analog of `relabel_full` but driven by HMM-cleanlab flags.

  y_orig[hmm_flag] := hmm_argmax[hmm_flag]
"""
import gc
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'capture24'))

from intervention import train_rf, predict_rf  # noqa: E402

ANNOT = 'Walmsley2020'
DATADIR = '/path/to/data/prepared_data'
OOFDIR = '/path/to/data/oof_probs'
FLAGDIR = '/path/to/data/cleanlab_flags'
OUTDIR = '/path/to/data/intervention'


def main():
    X_feats = pd.read_pickle(os.path.join(DATADIR, 'X_feats.pkl')).values.astype(np.float32)
    P_all = np.load(os.path.join(DATADIR, 'P.npy'))
    y_all = np.load(os.path.join(DATADIR, f'Y_{ANNOT}.npy'), allow_pickle=True)
    train_ids = [f'P{i:03d}' for i in range(1, 101)]
    train_mask = np.isin(P_all, train_ids)
    test_mask = ~train_mask

    X_train = X_feats[train_mask]
    y_train = y_all[train_mask]
    X_test = X_feats[test_mask]

    classes = np.load(os.path.join(OOFDIR, f'rf_oof_classes_{ANNOT}.npy'),
                      allow_pickle=True)
    hmm_flags = np.load(os.path.join(FLAGDIR, f'rf_hmm_flags_{ANNOT}.npy'))
    hmm_post = np.load(os.path.join(OOFDIR, f'rf_hmm_posteriors_{ANNOT}.npy'))
    hmm_pred = classes[hmm_post.argmax(1)]

    y_new = y_train.copy().astype(object)
    y_new[hmm_flags] = hmm_pred[hmm_flags]
    print(f'relabel_hmm_only: relabel {hmm_flags.sum():,} '
          f'({hmm_flags.mean() * 100:.2f}% of train)')

    df_diag = pd.DataFrame({
        'orig': y_train[hmm_flags],
        'new': hmm_pred[hmm_flags],
    })
    print('\nrelabel direction (orig → new):')
    print(df_diag.value_counts().to_string())

    arm = 'relabel_hmm_only'
    out_path = os.path.join(OUTDIR, f'rf_{arm}_proba_{ANNOT}.npy')
    if os.path.exists(out_path):
        print(f'\nSKIP, exists at {out_path}')
        return

    w = np.ones(len(X_train), dtype=np.float32)
    t0 = time.time()
    print(f'\ntraining rf.{arm}…', flush=True)
    model = train_rf(X_train, y_new, w, n_jobs=64)
    proba, classes_out = predict_rf(model, X_test)
    np.save(out_path, proba)
    np.save(out_path.replace('proba', 'classes'), classes_out)
    print(f'done in {time.time() - t0:.0f}s, saved {proba.shape}', flush=True)
    del model
    gc.collect()


if __name__ == '__main__':
    main()
