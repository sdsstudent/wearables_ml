"""
Build overlapping-sequence metadata WITHOUT regenerating the big X tensor.

Reuses the existing /path/to/data/mamba_data/X_seq.npy (15506, 60, 3, 300) as
a flat pool of 930,360 downsampled 30 Hz windows arranged in participant-
contiguous order. Generates a new (n_new_seqs, seq_len) index matrix into that
flat view for arbitrary stride + seq_len.

Output: /path/to/data/mamba_data_s{stride}/
    seq_idx.npy     (n_seq, seq_len)    int32, indices into X_seq flat (0..930359)
    P_seq.npy       (n_seq,)            object, participant per sequence
    Y_seq_<annot>.npy  (n_seq, seq_len) object, labels per window
    meta.json

The training script must know to read X from the ORIGINAL mamba_data/X_seq.npy
via the flat view + seq_idx.

Usage:
  python make_overlap_metadata.py --stride 10 --seq_len 60
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src_dir', default='/path/to/data/mamba_data')
    parser.add_argument('--dst_dir', default=None,
                        help='default: <src>_s<stride>')
    parser.add_argument('--seq_len', type=int, default=60)
    parser.add_argument('--stride', type=int, default=10)
    parser.add_argument('--annots', default='Walmsley2020,Willetts2018')
    args = parser.parse_args()

    dst = args.dst_dir or f'/path/to/data/mamba_data_s{args.stride}'
    os.makedirs(dst, exist_ok=True)

    # Load source sequence data. X_seq is (n_src, src_seq_len, 3, 300). We view
    # its first two dims as a flat list of windows: flat_i = src_seq_i * src_seq_len + pos_i.
    X_seq_path = os.path.join(args.src_dir, 'X_seq.npy')
    P_seq = np.load(os.path.join(args.src_dir, 'P_seq.npy'), allow_pickle=True)
    meta_src = json.load(open(os.path.join(args.src_dir, 'meta.json')))
    src_seq_len = int(meta_src['seq_len'])
    n_src_seq = len(P_seq)
    n_flat = n_src_seq * src_seq_len
    print(f'source: {n_src_seq:,} seq × {src_seq_len} = {n_flat:,} flat windows',
          flush=True)

    # Flat participant assignment: each source sequence contributes src_seq_len
    # contiguous windows of the same participant.
    P_flat = np.repeat(P_seq, src_seq_len)
    assert len(P_flat) == n_flat

    # Per-participant contiguous ranges in the flat array
    unique_pids = []
    pid_starts = {}
    prev_pid = None
    for i, pid in enumerate(P_flat):
        if pid != prev_pid:
            unique_pids.append(pid)
            pid_starts[pid] = i
            prev_pid = pid
    pid_ends = {}
    for i in range(len(unique_pids)):
        start = pid_starts[unique_pids[i]]
        end = pid_starts[unique_pids[i + 1]] if i + 1 < len(unique_pids) else n_flat
        pid_ends[unique_pids[i]] = end

    # Build new seq_idx with arbitrary stride, within each participant.
    seq_rows = []
    pid_per_seq = []
    per_pid_counts = {}
    for pid in unique_pids:
        start = pid_starts[pid]
        end = pid_ends[pid]
        n = end - start
        if n < args.seq_len:
            per_pid_counts[str(pid)] = 0
            continue
        n_seqs = (n - args.seq_len) // args.stride + 1
        per_pid_counts[str(pid)] = int(n_seqs)
        for k in range(n_seqs):
            s = start + k * args.stride
            seq_rows.append(np.arange(s, s + args.seq_len, dtype=np.int32))
            pid_per_seq.append(pid)

    seq_idx = np.stack(seq_rows)
    pid_per_seq = np.asarray(pid_per_seq)
    n_seq = len(seq_idx)
    print(f'new seq_idx: {seq_idx.shape}  dtype={seq_idx.dtype}  '
          f'({seq_idx.nbytes / 1e6:.1f} MB)', flush=True)

    np.save(os.path.join(dst, 'seq_idx.npy'), seq_idx)
    np.save(os.path.join(dst, 'P_seq.npy'), pid_per_seq)

    # Y_seq for each annotation: lookup into the flat labels
    for annot in args.annots.split(','):
        src_y = os.path.join(args.src_dir, f'Y_seq_{annot}.npy')
        if not os.path.exists(src_y):
            print(f'  skip {annot}: {src_y} missing', flush=True)
            continue
        Y_src = np.load(src_y, allow_pickle=True)   # (n_src, src_seq_len)
        Y_flat = Y_src.reshape(-1)
        Y_new = Y_flat[seq_idx]                      # (n_seq, seq_len)
        np.save(os.path.join(dst, f'Y_seq_{annot}.npy'), Y_new)
        print(f'  Y_seq_{annot}: {Y_new.shape}  saved', flush=True)

    meta = {
        'seq_len': args.seq_len,
        'stride': args.stride,
        'n_sequences': n_seq,
        'n_flat_windows': n_flat,
        'src_dir': args.src_dir,
        'per_pid_sequence_count': per_pid_counts,
        'annotations': args.annots.split(','),
    }
    with open(os.path.join(dst, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=2, default=str)
    print(f'\nSaved metadata to {dst}', flush=True)
    print(f'  {n_seq:,} sequences of length {args.seq_len} at stride {args.stride}',
          flush=True)


if __name__ == '__main__':
    main()
