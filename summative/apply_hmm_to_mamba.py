"""
Apply the same HMM post-processing used elsewhere in this paper to the Mamba
held-out per-window probabilities, to test whether HMM smoothing adds anything
on top of the sequence-aware backbone.
"""
import os
import sys
import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score

sys.path.insert(0, '/path/to/repo/capture24')
from hmm import HMM

ANNOT = 'Walmsley2020'
OOFDIR = '/path/to/data/oof_probs'
MAMBADIR = '/path/to/data/mamba_experiments'
SEQDIR = '/path/to/data/mamba_data'


def fit_hmm():
    Y_tr = np.load(os.path.join(OOFDIR, f'rf_oof_y_true_{ANNOT}.npy'), allow_pickle=True)
    P_tr = np.load(os.path.join(OOFDIR, f'rf_oof_P_{ANNOT}.npy'), allow_pickle=True)
    proba = np.load(os.path.join(OOFDIR, f'rf_oof_proba_{ANNOT}.npy'))
    h = HMM()
    h.fit(proba, Y_tr, groups=P_tr)
    return h


def evaluate(stem, proba_path, classes_path):
    proba = np.load(proba_path)
    classes = np.load(classes_path, allow_pickle=True)
    Y_seq = np.load(os.path.join(SEQDIR, f'Y_seq_{ANNOT}.npy'), allow_pickle=True)
    P_seq = np.load(os.path.join(SEQDIR, 'P_seq.npy'), allow_pickle=True)

    test_pids = [f'P{i:03d}' for i in range(101, 152)]
    test_seq_mask = np.isin(P_seq, test_pids)
    Y_test_2d = Y_seq[test_seq_mask]
    y_true = Y_test_2d.reshape(-1)
    n_seq, seq_len = Y_test_2d.shape
    P_test_per_window = np.repeat(P_seq[test_seq_mask], seq_len)

    pred_raw = classes[proba.argmax(axis=1)]
    bacc_raw = balanced_accuracy_score(y_true, pred_raw)
    mF1_raw = f1_score(y_true, pred_raw, average='macro', zero_division=0)

    pred_hmm = hmm.predict(pred_raw, groups=P_test_per_window)
    bacc_hmm = balanced_accuracy_score(y_true, pred_hmm)
    mF1_hmm = f1_score(y_true, pred_hmm, average='macro', zero_division=0)

    print(f'{stem:55s} raw bacc={bacc_raw:.4f} mF1={mF1_raw:.4f}  '
          f'+HMM bacc={bacc_hmm:.4f} mF1={mF1_hmm:.4f}  '
          f'Δbacc={(bacc_hmm-bacc_raw)*100:+.2f} pp  ΔmF1={(mF1_hmm-mF1_raw)*100:+.2f} pp')

    out_dir = '/path/to/data/intervention/hmm'
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, f'{stem}_hmm_pred_{ANNOT}.npy'), pred_hmm)


hmm = fit_hmm()
print()

evaluate('mamba_pnorm',
         os.path.join(MAMBADIR, f'mamba_{ANNOT}_pnorm_proba_holdout.npy'),
         os.path.join(MAMBADIR, f'mamba_{ANNOT}_pnorm_classes.npy'))

evaluate('mamba_relabelcons_pnorm',
         os.path.join(MAMBADIR, f'mamba_{ANNOT}_relabelcons_pnorm_relabelcons_proba_holdout.npy'),
         os.path.join(MAMBADIR, f'mamba_{ANNOT}_relabelcons_pnorm_relabelcons_classes.npy'))
