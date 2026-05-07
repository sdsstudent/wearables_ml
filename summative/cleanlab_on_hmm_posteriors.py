"""
Side experiment requested by external reviewer:
  use HMM-smoothed posteriors as cleanlab input, instead of raw OOF probas.

Pipeline:
  1. Load RF OOF probabilities + true labels + participant IDs (P001-P100,
     Walmsley2020).
  2. Fit Chan-style HMM (transition from y_true sequences, emission from
     RF OOF predicted-class vs y_true).
  3. Per participant, run forward-backward over the discrete observation
     sequence (argmax of OOF) using fitted (prior, emission, transition).
     This yields proper marginal posteriors P(state_t | obs_1:T) — distinct
     from Viterbi max-path probabilities returned by capture24/hmm.py's
     predict_proba.
  4. Pass smoothed posteriors to cleanlab.find_label_issues.
  5. Compare with the raw-RF cleanlab flag set: rate, per-class rate,
     Jaccard, agreement matrix.

This is an analysis-only run (no retraining); output goes to
/path/to/data/cleanlab_flags/rf_hmm_*.npy plus a printed summary.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from cleanlab.filter import find_label_issues

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'capture24'))
from hmm import HMM  # noqa: E402

ANNOT = 'Walmsley2020'
OOFDIR = '/path/to/data/oof_probs'
FLAGDIR = '/path/to/data/cleanlab_flags'
LOG_EPS = 1e-16


def forward_backward(obs_idx, log_prior, log_emit, log_trans):
    """Per-participant FB. obs_idx: (T,) int into hmm labels. Returns gamma (T, K)."""
    T = len(obs_idx)
    K = len(log_prior)
    if T == 0:
        return np.zeros((0, K))

    log_alpha = np.empty((T, K))
    log_beta = np.empty((T, K))

    log_alpha[0] = log_prior + log_emit[:, obs_idx[0]]
    for t in range(1, T):
        # log_alpha[t, j] = log_emit[j, obs_t] + logsumexp_i(log_alpha[t-1, i] + log_trans[i, j])
        log_alpha[t] = log_emit[:, obs_idx[t]] + logsumexp(
            log_alpha[t - 1][:, None] + log_trans, axis=0
        )

    log_beta[T - 1] = 0.0
    for t in range(T - 2, -1, -1):
        # log_beta[t, i] = logsumexp_j(log_trans[i, j] + log_emit[j, obs_{t+1}] + log_beta[t+1, j])
        log_beta[t] = logsumexp(
            log_trans + (log_emit[:, obs_idx[t + 1]] + log_beta[t + 1])[None, :],
            axis=1,
        )

    log_gamma = log_alpha + log_beta
    log_gamma -= logsumexp(log_gamma, axis=1, keepdims=True)
    return np.exp(log_gamma)


def main():
    proba = np.load(os.path.join(OOFDIR, f'rf_oof_proba_{ANNOT}.npy'))
    classes = np.load(os.path.join(OOFDIR, f'rf_oof_classes_{ANNOT}.npy'),
                      allow_pickle=True)
    y_true = np.load(os.path.join(OOFDIR, f'rf_oof_y_true_{ANNOT}.npy'),
                     allow_pickle=True)
    P = np.load(os.path.join(OOFDIR, f'rf_oof_P_{ANNOT}.npy'),
                allow_pickle=True)

    print(f'N={len(y_true):,}  classes={list(classes)}  n_participants={len(np.unique(P))}')

    hmm = HMM()
    hmm.fit(proba, y_true, groups=P)
    assert list(hmm.labels) == list(classes), 'label/class ordering mismatch'

    print('\nHMM transition matrix (rows = from, cols = to):')
    print(pd.DataFrame(hmm.transmat, index=hmm.labels, columns=hmm.labels)
          .round(3).to_string())
    print('\nHMM emission matrix (rows = true, cols = observed):')
    print(pd.DataFrame(hmm.emissionprob, index=hmm.labels, columns=hmm.labels)
          .round(3).to_string())

    pred_str = classes[proba.argmax(1)]
    obs_idx = np.where(pred_str.reshape(-1, 1) == hmm.labels)[1].astype(np.int64)

    log_prior = np.log(hmm.startprob + LOG_EPS)
    log_emit = np.log(hmm.emissionprob + LOG_EPS)
    log_trans = np.log(hmm.transmat + LOG_EPS)

    posteriors = np.zeros_like(proba)
    print('\nForward-backward per participant…', flush=True)
    for i, p in enumerate(np.unique(P)):
        mask = (P == p)
        posteriors[mask] = forward_backward(obs_idx[mask],
                                            log_prior, log_emit, log_trans)
        if (i + 1) % 20 == 0:
            print(f'  {i + 1}/{len(np.unique(P))}', flush=True)

    np.save(os.path.join(OOFDIR, f'rf_hmm_posteriors_{ANNOT}.npy'), posteriors)
    print(f'saved posteriors to {OOFDIR}/rf_hmm_posteriors_{ANNOT}.npy '
          f'shape={posteriors.shape}')

    # Distribution of posterior max-prob, vs raw RF max-prob
    print(f'\nraw  proba max-prob mean={proba.max(1).mean():.4f}  '
          f'argmax-acc-vs-y_true={(classes[proba.argmax(1)] == y_true).mean():.4f}')
    print(f'HMM  post  max-prob mean={posteriors.max(1).mean():.4f}  '
          f'argmax-acc-vs-y_true={(classes[posteriors.argmax(1)] == y_true).mean():.4f}')

    # Cleanlab on HMM-smoothed posteriors
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_enc = np.array([cls_to_idx[y] for y in y_true], dtype=np.int64)

    print('\nRunning cleanlab.find_label_issues on HMM posteriors…', flush=True)
    flags_hmm = find_label_issues(
        labels=y_enc, pred_probs=posteriors,
        return_indices_ranked_by=None, n_jobs=64,
    )
    flags_hmm = np.asarray(flags_hmm, dtype=bool)
    np.save(os.path.join(FLAGDIR, f'rf_hmm_flags_{ANNOT}.npy'), flags_hmm)

    # Compare with raw-RF flags
    flags_raw = np.load(os.path.join(FLAGDIR, f'rf_flags_{ANNOT}.npy'))

    print('\n=================== flag comparison ===================')
    print(f'raw-RF cleanlab flag rate: {flags_raw.mean():.4f} ({flags_raw.sum():,})')
    print(f'HMM-RF cleanlab flag rate: {flags_hmm.mean():.4f} ({flags_hmm.sum():,})')
    inter = (flags_raw & flags_hmm).sum()
    union = (flags_raw | flags_hmm).sum()
    print(f'Jaccard(raw, hmm) = {inter / union:.4f}  '
          f'(both: {inter:,} | only raw: {(flags_raw & ~flags_hmm).sum():,} | '
          f'only hmm: {(~flags_raw & flags_hmm).sum():,})')

    print('\nper-class flag rate:')
    for cls in classes:
        m = (y_true == cls)
        print(f'  {cls:18s}  raw={flags_raw[m].mean():.4f}  '
              f'hmm={flags_hmm[m].mean():.4f}  '
              f'only_raw={(flags_raw[m] & ~flags_hmm[m]).sum():>6,}  '
              f'only_hmm={(~flags_raw[m] & flags_hmm[m]).sum():>6,}')

    # Sanity: HMM posteriors ought to be more peaked → cleanlab may flag more
    # confidently. Also, near boundaries HMM smooths the proba toward neighbours,
    # so windows whose label disagrees with smoothed neighbours should now flag
    # while previously-borderline raw-RF flags may de-flag.

    summary = {
        'flag_rate_raw': float(flags_raw.mean()),
        'flag_rate_hmm': float(flags_hmm.mean()),
        'n_raw': int(flags_raw.sum()),
        'n_hmm': int(flags_hmm.sum()),
        'jaccard_raw_hmm': float(inter / union),
        'n_both': int(inter),
        'n_only_raw': int((flags_raw & ~flags_hmm).sum()),
        'n_only_hmm': int((~flags_raw & flags_hmm).sum()),
    }
    pd.Series(summary).to_csv(
        os.path.join(FLAGDIR, f'rf_hmm_vs_raw_summary_{ANNOT}.csv'),
        header=['value'])
    print(f'\nsaved summary to {FLAGDIR}/rf_hmm_vs_raw_summary_{ANNOT}.csv')


if __name__ == '__main__':
    main()
