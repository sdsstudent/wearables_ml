"""
RF retraining with cleanlab flags computed on HMM-smoothed posteriors
(reviewer's pt 3, side experiment).

Replaces raw-RF cleanlab flags with HMM-cleanlab flags in the two arms that
moved the needle in the main study:

  * filter_hmm           — drop HMM-flagged windows (analog of `filter`)
  * relabel_consensus_hmm — relabel iff (HMM_flag ∧ XGB_flag ∧
                            HMM_argmax == XGB_argmax ∧ HMM_conf > 0.6),
                            new label = HMM_argmax (analog of
                            `relabel_consensus`, with HMM playing the role
                            of RF as the noise model).

XGB-side flag and argmax stay raw (they parameterise the consensus gate;
HMM-on-XGB is a separate experiment if anyone cares).

Outputs to /path/to/data/intervention/ alongside the existing arms so that
build_paper_tables / bootstrap_eval can pick them up unchanged.
"""
import argparse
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


def main(n_jobs):
    os.makedirs(OUTDIR, exist_ok=True)

    print('[load] features and labels…', flush=True)
    X_feats = pd.read_pickle(os.path.join(DATADIR, 'X_feats.pkl')).values.astype(np.float32)
    P_all = np.load(os.path.join(DATADIR, 'P.npy'))
    y_all = np.load(os.path.join(DATADIR, f'Y_{ANNOT}.npy'), allow_pickle=True)
    train_ids = [f'P{i:03d}' for i in range(1, 101)]
    train_mask = np.isin(P_all, train_ids)
    test_mask = ~train_mask

    X_train = X_feats[train_mask]
    y_train_orig = y_all[train_mask]
    X_test = X_feats[test_mask]
    y_test = y_all[test_mask]
    P_test = P_all[test_mask]
    print(f'[load] X_train {X_train.shape}, X_test {X_test.shape}', flush=True)

    print('[load] OOF + flags…', flush=True)
    classes_oof = np.load(os.path.join(OOFDIR, f'rf_oof_classes_{ANNOT}.npy'),
                          allow_pickle=True)
    y_oof = np.load(os.path.join(OOFDIR, f'rf_oof_y_true_{ANNOT}.npy'),
                    allow_pickle=True)

    # Verify OOF row order matches X_train row order (they should — both are
    # the labelled subset over P001-P100 in P-sorted order).
    assert len(y_oof) == len(X_train), \
        f'oof rows {len(y_oof)} != X_train rows {len(X_train)}'
    assert np.array_equal(y_oof, y_train_orig), \
        'OOF y_true does not match X_train labels — row order mismatch'

    hmm_flags = np.load(os.path.join(FLAGDIR, f'rf_hmm_flags_{ANNOT}.npy'))
    hmm_post = np.load(os.path.join(OOFDIR, f'rf_hmm_posteriors_{ANNOT}.npy'))
    hmm_pred = classes_oof[hmm_post.argmax(1)]
    hmm_conf = hmm_post.max(1)

    xgb_flags = np.load(os.path.join(FLAGDIR, f'xgb_flags_{ANNOT}.npy'))
    xgb_proba = np.load(os.path.join(OOFDIR, f'xgb_oof_proba_{ANNOT}.npy'))
    xgb_classes = np.load(os.path.join(OOFDIR, f'xgb_oof_classes_{ANNOT}.npy'),
                          allow_pickle=True)
    assert list(xgb_classes) == list(classes_oof), 'class order mismatch'
    xgb_pred = xgb_classes[xgb_proba.argmax(1)]

    n = len(X_train)
    arms = {}

    # filter_hmm
    w_filter = np.where(hmm_flags, 0.0, 1.0).astype(np.float32)
    arms['filter_hmm'] = (w_filter, None)

    # relabel_consensus_hmm
    cons_mask = hmm_flags & xgb_flags & (hmm_pred == xgb_pred) & (hmm_conf > 0.6)
    y_cons = y_train_orig.copy().astype(object)
    y_cons[cons_mask] = hmm_pred[cons_mask]
    arms['relabel_consensus_hmm'] = (np.ones(n, dtype=np.float32), y_cons)

    print(f'[arms] filter_hmm: drop {hmm_flags.sum():,} '
          f'({hmm_flags.mean() * 100:.2f}% of train)')
    print(f'[arms] relabel_consensus_hmm: relabel {cons_mask.sum():,} '
          f'({cons_mask.mean() * 100:.2f}% of train)')

    # By-class breakdown of consensus mask, useful for diagnostics
    print('\n[arms] relabel_consensus_hmm — relabel direction (orig → new):')
    df_diag = pd.DataFrame({
        'orig': y_train_orig[cons_mask],
        'new': hmm_pred[cons_mask],
    })
    print(df_diag.value_counts().to_string())

    for arm_name, (w, y_override) in arms.items():
        out_path = os.path.join(OUTDIR, f'rf_{arm_name}_proba_{ANNOT}.npy')
        if os.path.exists(out_path):
            print(f'\n[rf.{arm_name}] SKIP (already saved at {out_path})', flush=True)
            continue
        y_for_fit = y_train_orig if y_override is None else y_override
        t0 = time.time()
        print(f'\n[rf.{arm_name}] training (n_jobs={n_jobs})…', flush=True)
        model = train_rf(X_train, y_for_fit, w, n_jobs=n_jobs)
        proba, classes = predict_rf(model, X_test)
        np.save(out_path, proba)
        np.save(out_path.replace('proba', 'classes'), classes)
        elapsed = time.time() - t0
        print(f'[rf.{arm_name}] done in {elapsed:.0f}s, saved proba {proba.shape}',
              flush=True)
        del model
        gc.collect()

    print('\n[ALL DONE]', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_jobs', type=int, default=64)
    args = parser.parse_args()
    main(args.n_jobs)
