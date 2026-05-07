"""
Construct per-window Walmsley2020 labels under the relabel_consensus rule.

For train participants P001-P100, replace the original label with rf_pred
when (rf_flag AND xgb_flag AND rf_pred == xgb_pred AND rf_conf > 0.6).
Held-out P101-P151 labels are kept untouched (they are eval ground truth).

Output:  /path/to/data/prepared_data/Y_Walmsley2020_relabelcons.npy
         (full-length object array, same shape as Y_Walmsley2020.npy)
"""
import os
import numpy as np

DATADIR = '/path/to/data/prepared_data'
OOFDIR = '/path/to/data/oof_probs'
FLAGDIR = '/path/to/data/cleanlab_flags'
ANNOT = 'Walmsley2020'
OUT = f'Y_{ANNOT}_relabelcons.npy'
CONF_THRESHOLD = 0.6


def main():
    Y_full = np.load(os.path.join(DATADIR, f'Y_{ANNOT}.npy'), allow_pickle=True)
    P_full = np.load(os.path.join(DATADIR, 'P.npy'))
    print(f'Y_full: {Y_full.shape}, P_full: {P_full.shape}')

    train_ids = [f'P{i:03d}' for i in range(1, 101)]
    train_mask = np.isin(P_full, train_ids)
    print(f'train mask: {train_mask.sum():,} windows')

    # OOF predictions on train (5-fold GroupKFold by participant)
    classes = np.load(os.path.join(OOFDIR, f'rf_oof_classes_{ANNOT}.npy'),
                      allow_pickle=True)
    rf_proba = np.load(os.path.join(OOFDIR, f'rf_oof_proba_{ANNOT}.npy'))
    xgb_proba = np.load(os.path.join(OOFDIR, f'xgb_oof_proba_{ANNOT}.npy'))
    rf_pred = classes[rf_proba.argmax(axis=1)]
    xgb_pred = classes[xgb_proba.argmax(axis=1)]
    rf_conf = rf_proba.max(axis=1)
    rf_flag = np.load(os.path.join(FLAGDIR, f'rf_flags_{ANNOT}.npy')).astype(bool)
    xgb_flag = np.load(os.path.join(FLAGDIR, f'xgb_flags_{ANNOT}.npy')).astype(bool)
    print(f'OOF size: {len(rf_pred):,}; flags rf={rf_flag.sum():,} xgb={xgb_flag.sum():,}')

    # Sanity: OOF order must match Y_full[train_mask] order
    y_oof_truth = np.load(os.path.join(OOFDIR, f'rf_oof_y_true_{ANNOT}.npy'),
                          allow_pickle=True)
    y_train_natural = Y_full[train_mask]
    assert len(y_oof_truth) == len(y_train_natural) == len(rf_pred), \
        f'length mismatch: oof_truth={len(y_oof_truth)} natural={len(y_train_natural)} pred={len(rf_pred)}'
    assert np.array_equal(y_oof_truth, y_train_natural), \
        'OOF row order != Y_full[train_mask] row order — alignment by P+window needed'
    print('OOF order matches Y_full[train_mask]')

    # consensus rule
    consensus = rf_flag & xgb_flag & (rf_pred == xgb_pred) & (rf_conf > CONF_THRESHOLD)
    n_cons = int(consensus.sum())
    print(f'consensus_mask: {n_cons:,} windows '
          f'({100 * n_cons / consensus.size:.2f}% of train)')

    # build new Y: copy original, overwrite consensus on train
    Y_new = Y_full.copy()
    y_train_new = y_train_natural.copy()
    y_train_new[consensus] = rf_pred[consensus]
    Y_new[train_mask] = y_train_new

    n_diff = int((Y_new != Y_full).sum())
    n_diff_train = int(((Y_new != Y_full) & train_mask).sum())
    print(f'changed labels: total={n_diff:,} train={n_diff_train:,}')
    assert n_diff == n_diff_train == n_cons, \
        'unexpected change pattern — held-out should be untouched'

    # report class shift
    print('\noriginal train class distribution:')
    for c, n in zip(*np.unique(y_train_natural, return_counts=True)):
        print(f'  {c}: {n:,}')
    print('relabel_consensus train class distribution:')
    for c, n in zip(*np.unique(y_train_new, return_counts=True)):
        print(f'  {c}: {n:,}')

    out_path = os.path.join(DATADIR, OUT)
    np.save(out_path, Y_new)
    print(f'\nsaved: {out_path}')


if __name__ == '__main__':
    main()
