"""
Empirical description of CAPTURE-24 annotation boundaries.

CAPTURE-24 participants wore an Autographer that fires based on sensor
triggers roughly once every 20-40 seconds (NOT a fixed 20s interval).
Annotators labelled each photo, so annotation changes in the raw 100Hz
CSV correspond to photo moments where the activity label changed from
the previous photo. We therefore expect inter-change intervals in the
raw data to fall primarily in the range [20, 40] seconds, or at
short multiples thereof when runs of same-labelled photos sit between
distinct labels. This module loads one participant, enumerates all
annotation changes (including to/from camera-off periods), and
characterises the interval distribution.
"""

from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "capture24_data"


def load_participant(pid, data_dir=DATA_DIR):
    """Load one CAPTURE-24 participant CSV (time + annotation only)."""
    path = Path(data_dir) / f"{pid}.csv.gz"
    df = pd.read_csv(
        path,
        usecols=["time", "annotation"],
        parse_dates=["time"],
        dtype={"annotation": str},
        low_memory=False,
    )
    return df


def find_annotation_boundaries(df, include_nan_transitions=True):
    """Timestamps where annotation changes.

    By default (`include_nan_transitions=True`), every change in the
    annotation string is a boundary — including transitions to/from
    NaN (camera-off epochs). This is the right default for CAPTURE-24
    where most activity transitions are separated by a NaN gap
    (camera off while participant moves between activities).

    Set `include_nan_transitions=False` to restrict to boundaries where
    both the current and the previous row carry a labeled annotation
    (rare in CAPTURE-24; camera-on periods are usually long within one
    activity).
    """
    ann = df["annotation"]
    prev = ann.shift()
    if include_nan_transitions:
        ann_f = ann.fillna("__NA__")
        prev_f = prev.fillna("__NA__")
        mask = ann_f.ne(prev_f)
    else:
        mask = ann.notna() & prev.notna() & ann.ne(prev)
    mask.iloc[0] = False
    return df.loc[mask, "time"].reset_index(drop=True)


def labeled_fraction(df):
    """Fraction of rows carrying a non-NaN annotation."""
    return float(df["annotation"].notna().mean())


def interval_stats(boundary_times):
    """Summary stats on intervals between consecutive annotation changes.

    Reports:
    - Basic location stats (min/median/mean/max in seconds)
    - Fraction of intervals falling inside [20, 40]s (single-photo gaps
      — adjacent photos with different labels)
    - Fraction inside [20, 80]s (up to ~2x — adjacent or near-adjacent
      photos with a short same-label run between)
    """
    diffs = boundary_times.diff().dropna()
    secs = diffs.dt.total_seconds().values
    if len(secs) == 0:
        return {
            "n_boundaries": int(len(boundary_times)),
            "n_intervals": 0,
            "min_s": float("nan"),
            "median_s": float("nan"),
            "mean_s": float("nan"),
            "max_s": float("nan"),
            "frac_in_20_40": float("nan"),
            "frac_in_20_80": float("nan"),
            "intervals_s": secs,
        }
    return {
        "n_boundaries": int(len(boundary_times)),
        "n_intervals": int(len(secs)),
        "min_s": float(np.min(secs)),
        "median_s": float(np.median(secs)),
        "mean_s": float(np.mean(secs)),
        "max_s": float(np.max(secs)),
        "frac_in_20_40": float(((secs >= 20) & (secs <= 40)).mean()),
        "frac_in_20_80": float(((secs >= 20) & (secs <= 80)).mean()),
        "intervals_s": secs,
    }


def print_summary(pid, df, stats):
    print(f"Participant: {pid}")
    print(f"  Recording span : {df['time'].max() - df['time'].min()}")
    print(f"  Total rows     : {len(df):,}")
    print(f"  Labeled frac   : {labeled_fraction(df):.3f}")
    print(f"  Boundaries     : {stats['n_boundaries']}")
    print(f"  Intervals      : {stats['n_intervals']}")
    if stats["n_intervals"] > 0:
        print(f"  Interval (s)   : min={stats['min_s']:.2f}  median={stats['median_s']:.2f}  "
              f"mean={stats['mean_s']:.2f}  max={stats['max_s']:.2f}")
        print(f"  Fraction in [20, 40]s (single photo gap)    : {stats['frac_in_20_40']:.3f}")
        print(f"  Fraction in [20, 80]s (up to ~2x photo gap) : {stats['frac_in_20_80']:.3f}")


def run(pid="P001"):
    df = load_participant(pid)
    boundaries = find_annotation_boundaries(df)
    stats = interval_stats(boundaries)
    print_summary(pid, df, stats)
    return df, boundaries, stats


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pid", nargs="?", default="P001")
    args = parser.parse_args()
    run(args.pid)
