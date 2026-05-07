"""
Compute per-window features used by the diagnostic regression:

- distance_to_boundary (seconds): from window centre to nearest annotation
  boundary in the participant's raw 100Hz CSV. Boundaries = any annotation
  string change (including transitions to/from camera-off NaN), per
  boundary_analysis.find_annotation_boundaries.

- is_transition (bool): True iff this window's raw-annotation mode (Y_anno)
  differs from either neighbour window in the same participant. Used as a
  robustness alternative to distance_to_boundary.

Computed for ALL 934,762 windows (not just train) — we may reuse on held-out
later. Parallelised per-participant with joblib.

Outputs to /path/to/data/prepared_data/:
  window_distance_to_boundary.npy (float32)
  window_is_transition.npy        (bool)
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm.auto import tqdm

sys.path.insert(0, os.path.dirname(__file__))
from boundary_analysis import find_annotation_boundaries, load_participant  # noqa: E402


def windows_for_participant(pid, T, P, win_half_sec):
    """Return boolean mask selecting windows for this participant and their
    centre times (in ns since epoch)."""
    mask = P == pid
    starts_ns = T[mask].astype('datetime64[ns]').astype('int64')
    centres_ns = starts_ns + int(win_half_sec * 1e9)
    return mask, centres_ns


def per_participant_distance(pid, T, P, winsec, data_dir):
    """For one participant: return (indices_into_T, distance_array)."""
    mask = P == pid
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return idx, np.array([], dtype=np.float32)

    df = load_participant(pid, data_dir=data_dir)
    boundaries = find_annotation_boundaries(df)
    b_ns = boundaries.values.astype('datetime64[ns]').astype('int64')

    if len(b_ns) == 0:
        return idx, np.full(len(idx), np.nan, dtype=np.float32)

    b_ns.sort()

    starts_ns = T[idx].astype('datetime64[ns]').astype('int64')
    centres_ns = starts_ns + int((winsec / 2) * 1e9)

    pos = np.searchsorted(b_ns, centres_ns)
    left_pos = np.clip(pos - 1, 0, len(b_ns) - 1)
    right_pos = np.clip(pos, 0, len(b_ns) - 1)

    dist_left = np.abs(centres_ns - b_ns[left_pos])
    dist_right = np.abs(b_ns[right_pos] - centres_ns)
    dist_ns = np.minimum(dist_left, dist_right)

    return idx, (dist_ns / 1e9).astype(np.float32)


def compute_is_transition(Y_anno, P):
    """Window is transition iff its label differs from either neighbour window
    within the same participant. Participant boundaries do not count."""
    n = len(Y_anno)
    diff_prev = np.zeros(n, dtype=bool)
    diff_next = np.zeros(n, dtype=bool)
    diff_prev[1:] = (Y_anno[1:] != Y_anno[:-1]) & (P[1:] == P[:-1])
    diff_next[:-1] = (Y_anno[:-1] != Y_anno[1:]) & (P[:-1] == P[1:])
    return diff_prev | diff_next


def main(datadir, capture24_datadir, winsec, n_jobs):
    T = np.load(os.path.join(datadir, 'T.npy'))
    P = np.load(os.path.join(datadir, 'P.npy'))
    Y_anno = np.load(os.path.join(datadir, 'Y_anno.npy'), allow_pickle=True)
    print(f"Loaded {len(T)} windows across {len(np.unique(P))} participants", flush=True)

    pids = sorted(np.unique(P).tolist())

    results = Parallel(n_jobs=n_jobs)(
        delayed(per_participant_distance)(pid, T, P, winsec, capture24_datadir)
        for pid in tqdm(pids, desc="distance_to_boundary per participant")
    )

    distance = np.full(len(T), np.nan, dtype=np.float32)
    for idx, dist in results:
        distance[idx] = dist
    n_nan = int(np.isnan(distance).sum())
    print(f"distance_to_boundary: {n_nan} NaNs (participants with no boundaries)", flush=True)
    print(f"distance summary: min={np.nanmin(distance):.2f}s "
          f"median={np.nanmedian(distance):.2f}s "
          f"mean={np.nanmean(distance):.2f}s "
          f"max={np.nanmax(distance):.2f}s", flush=True)

    np.save(os.path.join(datadir, 'window_distance_to_boundary.npy'), distance)

    for annot in ('Walmsley2020', 'Willetts2018'):
        y_path = os.path.join(datadir, f'Y_{annot}.npy')
        if not os.path.exists(y_path):
            continue
        y = np.load(y_path, allow_pickle=True)
        is_trans = compute_is_transition(y, P)
        print(f"is_transition ({annot}) rate: {is_trans.mean():.4f} "
              f"({is_trans.sum()}/{len(is_trans)})", flush=True)
        np.save(os.path.join(datadir, f'window_is_transition_{annot}.npy'), is_trans)

    print(f"Saved to {datadir}", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--datadir', default='/path/to/data/prepared_data')
    parser.add_argument('--capture24_datadir', default='/path/to/data/capture24_data')
    parser.add_argument('--winsec', type=int, default=10)
    parser.add_argument('--n_jobs', type=int, default=128)
    args = parser.parse_args()
    main(args.datadir, args.capture24_datadir, args.winsec, args.n_jobs)
