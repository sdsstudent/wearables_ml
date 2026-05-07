"""
Turn window-level CAPTURE-24 data into fixed-length window-sequences for Mamba.

Input:  /path/to/data/prepared_data/{X.npy, Y_*.npy, P.npy, T.npy}
Output:
  X_seq.npy                    (n_seq, seq_len, 3, 300) float32, 30 Hz
  P_seq.npy                    (n_seq,) object
  T_seq.npy                    (n_seq, seq_len) (epoch time per window, if T.npy exists)
  Y_seq_<annot>.npy            (n_seq, seq_len) object
  meta.json

Non-overlapping chunks of length `seq_len` windows within a single participant
(sequences never cross participant boundaries). Leftover windows at the end of
each participant's recording are dropped.

X_seq is annotation-agnostic — computed once and reused across annotations for
efficiency. Only Y_seq_<annot> depends on the label set. Uses memmap output so
peak RAM stays small regardless of total sequence count.

No normalisation here; the training script normalises at load time.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from scipy.signal import resample_poly


def downsample_100_to_30hz(x_1000x3):
    """100 Hz -> 30 Hz polyphase resample. Input (1000, 3), output (300, 3)."""
    return resample_poly(x_1000x3, up=3, down=10, axis=0)


def chunk_indices_by_pid(P, seq_len, stride=None):
    """Return (seq_idx matrix of shape (n_seq, seq_len), pid_per_seq, leftover_by_pid).

    Windows stay in the order they appear in P (assumed chronological per
    participant from upstream prepare_data.py).

    stride controls the step between successive sequence starts. stride==seq_len
    gives non-overlapping chunks (original behaviour). stride<seq_len produces
    overlapping sequences (data augmentation). Sequences never cross participant
    boundaries.
    """
    if stride is None:
        stride = seq_len
    unique_pids = np.unique(P)
    seq_rows = []
    pid_per_seq = []
    leftover = {}
    for pid in unique_pids:
        idx = np.where(P == pid)[0]
        n = len(idx)
        # how many sequences fit with this stride
        if n < seq_len:
            n_seqs = 0
        else:
            n_seqs = (n - seq_len) // stride + 1
        # leftover = windows that never appear as the start of a sequence AND
        # whose last reachable start is before end-of-recording
        last_covered_end = (n_seqs - 1) * stride + seq_len if n_seqs > 0 else 0
        leftover[str(pid)] = int(max(0, n - last_covered_end))
        for k in range(n_seqs):
            start = k * stride
            seg = idx[start:start + seq_len]
            seq_rows.append(seg)
            pid_per_seq.append(pid)
    if not seq_rows:
        return np.empty((0, seq_len), dtype=np.int64), np.empty(0), leftover
    return np.stack(seq_rows), np.asarray(pid_per_seq), leftover


def build_X_seq(X_mmap, seq_idx, out_path):
    n_seq, seq_len = seq_idx.shape
    shape = (n_seq, seq_len, 3, 300)
    mm = np.lib.format.open_memmap(out_path, mode='w+', dtype=np.float32, shape=shape)
    t0 = time.time()
    for si in range(n_seq):
        for pi in range(seq_len):
            row = int(seq_idx[si, pi])
            x = np.asarray(X_mmap[row])             # (1000, 3) at 100 Hz
            x = downsample_100_to_30hz(x)           # (300, 3) at 30 Hz
            mm[si, pi] = x.T.astype(np.float32)     # (3, 300)
        if (si + 1) % 500 == 0 or si == n_seq - 1:
            elapsed = time.time() - t0
            rate = (si + 1) / max(elapsed, 1e-6)
            eta = (n_seq - si - 1) / max(rate, 1e-6)
            print(f'  [X_seq] {si+1:,}/{n_seq:,}  '
                  f'elapsed={elapsed:.0f}s rate={rate:.1f}/s eta={eta:.0f}s',
                  flush=True)
    mm.flush()
    del mm


def build_Y_seq(y, seq_idx, out_path):
    y_seq = y[seq_idx]                    # object dtype preserved
    np.save(out_path, y_seq)


def build_T_seq(T, seq_idx, out_path):
    np.save(out_path, T[seq_idx])


def main(datadir, outdir, seq_len, annots, stride=None):
    os.makedirs(outdir, exist_ok=True)
    X = np.load(os.path.join(datadir, 'X.npy'), mmap_mode='r')
    P = np.load(os.path.join(datadir, 'P.npy'))
    print(f'Input: {X.shape[0]:,} windows at {X.shape[1]}Hz over '
          f'{len(np.unique(P))} participants  stride={stride or seq_len}')

    seq_idx, pid_per_seq, leftover = chunk_indices_by_pid(P, seq_len, stride)
    n_seq = len(seq_idx)
    total_dropped = sum(leftover.values())
    print(f'Chunking seq_len={seq_len}: {n_seq:,} sequences, '
          f'dropped {total_dropped} leftover windows '
          f'({total_dropped / len(P) * 100:.2f}%)')

    np.save(os.path.join(outdir, 'P_seq.npy'), pid_per_seq)

    x_path = os.path.join(outdir, 'X_seq.npy')
    if os.path.exists(x_path):
        print(f'X_seq.npy exists, skipping rebuild. Delete to rebuild.')
    else:
        build_X_seq(X, seq_idx, x_path)

    T_path = os.path.join(datadir, 'T.npy')
    if os.path.exists(T_path):
        T = np.load(T_path, allow_pickle=True)
        build_T_seq(T, seq_idx, os.path.join(outdir, 'T_seq.npy'))
        print(f'  T_seq.npy written')

    for annot in annots:
        y_path = os.path.join(datadir, f'Y_{annot}.npy')
        if not os.path.exists(y_path):
            print(f'  skip {annot}: {y_path} missing')
            continue
        y = np.load(y_path, allow_pickle=True)
        build_Y_seq(y, seq_idx, os.path.join(outdir, f'Y_seq_{annot}.npy'))
        print(f'  Y_seq_{annot}.npy written  classes={sorted(np.unique(y).tolist())}')

    meta = {
        'seq_len': seq_len,
        'n_sequences': int(n_seq),
        'n_source_windows': int(len(P)),
        'leftover_by_pid': leftover,
        'annotations': annots,
        'source_mtime': os.path.getmtime(os.path.join(datadir, 'X.npy')),
    }
    with open(os.path.join(outdir, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=2, default=str)
    print(f'Saved meta.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--datadir', default='/path/to/data/prepared_data')
    parser.add_argument('--outdir', default='/path/to/data/mamba_data')
    parser.add_argument('--seq_len', type=int, default=60, help='windows per sequence')
    parser.add_argument('--stride', type=int, default=None,
                        help='step between sequence starts (default = seq_len = non-overlapping)')
    parser.add_argument('--annots', default='Walmsley2020,Willetts2018')
    args = parser.parse_args()
    main(args.datadir, args.outdir, args.seq_len, args.annots.split(','),
         stride=args.stride)
