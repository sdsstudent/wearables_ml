"""
Compute per-participant mean/std over training data for Mamba fix #1.

Output: /path/to/data/mamba_data/participant_stats.npz
  keys:
    pids    — list of participant IDs, sorted
    means   — (n_pids, 3) mean per axis
    stds    — (n_pids, 3) std per axis
    global_mean, global_std — fallback for unseen (test) participants

Philosophy: match ssl-wearables preprocessing as much as reasonable while
preserving cross-window relative intensity. Per-participant z-score removes
device-calibration / wrist-orientation differences without destroying the
sleep-vs-MVPA amplitude contrast that per-window z-score annihilated.
"""
import os
import numpy as np


def main():
    datadir = '/path/to/data/mamba_data'
    X = np.load(os.path.join(datadir, 'X_seq.npy'), mmap_mode='r')
    P = np.load(os.path.join(datadir, 'P_seq.npy'), allow_pickle=True)
    print(f'X_seq: {X.shape}  P_seq: {P.shape}', flush=True)

    # Use all participants (train AND test) — each participant's stats are
    # computed within-participant, so there's no cross-contamination. Saves
    # test sequences from having to fall back to global stats.
    pids = sorted(np.unique(P).tolist())
    print(f'{len(pids)} participants', flush=True)

    means = np.zeros((len(pids), 3), dtype=np.float32)
    stds = np.zeros((len(pids), 3), dtype=np.float32)

    # Streaming stats: for each participant, load their sequences batched.
    for i, pid in enumerate(pids):
        idx = np.where(P == pid)[0]
        sum_ = np.zeros(3, dtype=np.float64)
        sum2 = np.zeros(3, dtype=np.float64)
        count = 0
        for row in idx:
            x = np.asarray(X[row])   # (60, 3, 300)
            # axis order: (S, C, T). Flatten S and T, keep C.
            xx = x.transpose(1, 0, 2).reshape(3, -1).astype(np.float64)
            sum_ += xx.sum(axis=1)
            sum2 += (xx ** 2).sum(axis=1)
            count += xx.shape[1]
        mu = sum_ / count
        var = (sum2 / count) - mu ** 2
        var = np.maximum(var, 1e-8)
        means[i] = mu.astype(np.float32)
        stds[i] = np.sqrt(var).astype(np.float32)
        if i < 3 or i % 25 == 0:
            print(f'  [{i:3d}/{len(pids)}] {pid}  mu={mu}  sigma={np.sqrt(var)}',
                  flush=True)

    # Global stats for reference / sanity
    global_mean = means.mean(axis=0)
    global_std = stds.mean(axis=0)
    print(f'\nglobal mean: {global_mean}', flush=True)
    print(f'global std:  {global_std}', flush=True)
    print(f'per-participant std range: '
          f'{stds.min():.4f} to {stds.max():.4f}', flush=True)

    out = os.path.join(datadir, 'participant_stats.npz')
    np.savez(out,
             pids=np.asarray(pids, dtype=object),
             means=means, stds=stds,
             global_mean=global_mean.astype(np.float32),
             global_std=global_std.astype(np.float32))
    print(f'\nSaved to {out}', flush=True)


if __name__ == '__main__':
    main()
