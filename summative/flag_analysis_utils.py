"""
Helpers for the flag-analysis notebook: load per-window artefacts into one
tidy DataFrame so analysis cells can stay focused on slicing, not IO.

Artefacts loaded (for the P001-P100 train subset):
  - raw annotation label (y_true) from OOF save
  - RF + XGB predicted class (argmax of predict_proba)
  - RF + XGB cleanlab flags (boolean)
  - distance_to_boundary (seconds, from camera-level raw annotation changes)
  - is_transition (boolean, adjacent window has different mapped label)
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd


def load_analysis_df(
    annot: str = 'Walmsley2020',
    datadir: str = '/path/to/data/prepared_data',
    oofdir: str = '/path/to/data/oof_probs',
    flagdir: str = '/path/to/data/cleanlab_flags',
) -> pd.DataFrame:
    """Per-window train-set DataFrame with labels, predictions, flags, features."""
    P_all = np.load(os.path.join(datadir, 'P.npy'))
    train_ids = [f'P{i:03d}' for i in range(1, 101)]
    mask = np.isin(P_all, train_ids)

    y_true = np.load(os.path.join(oofdir, f'rf_oof_y_true_{annot}.npy'), allow_pickle=True)
    P_tr = np.load(os.path.join(oofdir, f'rf_oof_P_{annot}.npy'), allow_pickle=True)
    classes_rf = np.load(os.path.join(oofdir, f'rf_oof_classes_{annot}.npy'), allow_pickle=True)
    classes_xgb = np.load(os.path.join(oofdir, f'xgb_oof_classes_{annot}.npy'), allow_pickle=True)
    assert list(classes_rf) == list(classes_xgb), 'class order mismatch'

    rf_proba = np.load(os.path.join(oofdir, f'rf_oof_proba_{annot}.npy'))
    xgb_proba = np.load(os.path.join(oofdir, f'xgb_oof_proba_{annot}.npy'))
    rf_pred = classes_rf[rf_proba.argmax(axis=1)]
    xgb_pred = classes_rf[xgb_proba.argmax(axis=1)]
    rf_conf = rf_proba.max(axis=1)
    xgb_conf = xgb_proba.max(axis=1)

    rf_flag = np.load(os.path.join(flagdir, f'rf_flags_{annot}.npy'))
    xgb_flag = np.load(os.path.join(flagdir, f'xgb_flags_{annot}.npy'))

    dist = np.load(os.path.join(datadir, 'window_distance_to_boundary.npy'))[mask]
    is_trans = np.load(os.path.join(datadir, f'window_is_transition_{annot}.npy'))[mask]

    df = pd.DataFrame({
        'participant': P_tr,
        'class': pd.Categorical(y_true, categories=list(classes_rf)),
        'distance': dist,
        'log1p_distance': np.log1p(dist),
        'is_transition': is_trans,
        'rf_pred': pd.Categorical(rf_pred, categories=list(classes_rf)),
        'xgb_pred': pd.Categorical(xgb_pred, categories=list(classes_rf)),
        'rf_conf': rf_conf,
        'xgb_conf': xgb_conf,
        'rf_flag': rf_flag.astype(bool),
        'xgb_flag': xgb_flag.astype(bool),
    })
    df['either_flag'] = df['rf_flag'] | df['xgb_flag']
    df['both_flag'] = df['rf_flag'] & df['xgb_flag']
    df['rf_agrees_label'] = df['rf_pred'].values == df['class'].values
    df['xgb_agrees_label'] = df['xgb_pred'].values == df['class'].values
    return df


def distance_bin(dist, edges=(0, 10, 30, 60, 180, 600, 3600, np.inf)):
    """Bucket distance in seconds with log-spaced edges, return pd.Categorical."""
    labels = []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        if np.isinf(hi):
            labels.append(f'{int(lo)}s+')
        else:
            labels.append(f'{int(lo)}-{int(hi)}s')
    return pd.cut(dist, bins=list(edges), labels=labels, include_lowest=True)
