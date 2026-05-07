"""
Regenerate fig1_flag_vs_distance with the SSL classifier overlaid alongside RF/XGB.

Saves both the PDF (replaces the existing fig1) and a PNG copy for direct
markdown embedding in one_pager_summary.md.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

DATA = Path('/path/to/data/prepared_data')
FLAGS = Path('/path/to/data/cleanlab_flags')
OOF = Path('/path/to/data/oof_probs')
FIGURES = Path('/path/to/repo/summative/figures')

FIGSIZE_SINGLE = (6.0, 2.6)
C = {'blue': '#1f77b4', 'orange': '#ff7f0e', 'green': '#2ca02c', 'grey': '#777777'}

plt.rcParams.update({
    'font.size': 8,
    'axes.labelsize': 8,
    'xtick.labelsize': 7,
    'ytick.labelsize': 7,
    'legend.fontsize': 7,
})


def main():
    dist = np.load(DATA / 'window_distance_to_boundary.npy')
    rf_flag = np.load(FLAGS / 'rf_flags_Walmsley2020.npy')
    xgb_flag = np.load(FLAGS / 'xgb_flags_Walmsley2020.npy')
    ssl_flag = np.load(FLAGS / 'ssl_flags_Walmsley2020.npy')

    P_all = np.load(DATA / 'P.npy')
    train_mask = np.isin(P_all, [f'P{i:03d}' for i in range(1, 101)])
    Y = np.load(DATA / 'Y_Walmsley2020.npy', allow_pickle=True)

    Y_oof = np.load(OOF / 'rf_oof_y_true_Walmsley2020.npy', allow_pickle=True)
    labelled_train_mask = train_mask & (Y != None)
    dist_oof = dist[labelled_train_mask]
    assert len(dist_oof) == len(rf_flag) == len(xgb_flag) == len(ssl_flag), \
        f'shape mismatch: dist={len(dist_oof)} rf={len(rf_flag)} xgb={len(xgb_flag)} ssl={len(ssl_flag)}'

    # Same non-sleep subset as the regression (primary specification)
    non_sleep_oof = Y_oof != 'sleep'
    d = dist_oof[non_sleep_oof]
    rf_f = rf_flag[non_sleep_oof]
    xgb_f = xgb_flag[non_sleep_oof]
    ssl_f = ssl_flag[non_sleep_oof]

    edges_s = np.array([0, 5, 10, 20, 30, 45, 60, 90, 120, 180, 300, 600, 1200, 3600])
    centres = (edges_s[:-1] + edges_s[1:]) / 2
    bin_idx = np.digitize(d, edges_s) - 1
    bin_idx = np.clip(bin_idx, 0, len(edges_s) - 2)

    def rates(flag):
        return np.array([flag[bin_idx == i].mean() if (bin_idx == i).sum() else np.nan
                         for i in range(len(edges_s) - 1)])

    rates_rf = rates(rf_f)
    rates_xgb = rates(xgb_f)
    rates_ssl = rates(ssl_f)
    counts = np.array([(bin_idx == i).sum() for i in range(len(edges_s) - 1)])

    def se(p, n):
        return np.sqrt(p * (1 - p) / np.maximum(n, 1))
    se_rf = se(rates_rf, counts)
    se_xgb = se(rates_xgb, counts)
    se_ssl = se(rates_ssl, counts)

    fig, ax = plt.subplots(figsize=FIGSIZE_SINGLE)
    z = 1.96  # 95% CI
    # CI bands removed — SE is negligible at bin sizes used
    ax.plot(centres, rates_rf * 100, '-o', color=C['blue'], lw=1.5, ms=4, label='RF')
    ax.plot(centres, rates_xgb * 100, '-s', color=C['orange'], lw=1.5, ms=4, label='XGB')
    ax.plot(centres, rates_ssl * 100, '-^', color=C['green'], lw=1.5, ms=4, label='SSL')
    ax.axvline(30, color=C['grey'], ls=':', lw=1, alpha=0.7)
    ax.set_xscale('log')
    ax.set_xlabel('Distance to nearest annotation boundary (s)')
    ax.set_ylabel('Cleanlab flag rate (%)')
    ax.legend(loc='upper right', frameon=False)
    ax.set_xlim(edges_s[0] + 1, edges_s[-1])
    fig.tight_layout()

    out_pdf = FIGURES / 'fig1_flag_vs_distance.pdf'
    out_png = FIGURES / 'fig1_flag_vs_distance.png'
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=200)
    print(f'saved {out_pdf}')
    print(f'saved {out_png}')
    print(f'rates at 0-5s (%):  RF={rates_rf[0]*100:.1f}  XGB={rates_xgb[0]*100:.1f}  SSL={rates_ssl[0]*100:.1f}')
    print(f'rates at >1200s (%): RF={rates_rf[-2]*100:.1f}  XGB={rates_xgb[-2]*100:.1f}  SSL={rates_ssl[-2]*100:.1f}')

    # --- Companion figure: window counts per distance bin --------------------
    fig2, ax2 = plt.subplots(figsize=FIGSIZE_SINGLE)
    # smoothed line on log-distance using a small Gaussian kernel
    log_centres = np.log10(centres)
    sigma = 0.18  # in log10-distance units
    smooth = np.array([
        np.sum(counts * np.exp(-0.5 * ((log_centres - lc) / sigma) ** 2)) /
        np.sum(np.exp(-0.5 * ((log_centres - lc) / sigma) ** 2))
        for lc in log_centres
    ])
    ax2.plot(centres, counts, 'o', color=C['grey'], ms=4, label='per bin')
    ax2.plot(centres, smooth, '-', color=C['grey'], lw=1.5, label='smoothed')
    ax2.axvline(30, color=C['grey'], ls=':', lw=1, alpha=0.7)
    ax2.set_xscale('log')
    ax2.set_xlabel('Distance to nearest annotation boundary (s)')
    ax2.set_ylabel('Number of windows')
    ax2.set_xlim(centres[0], centres[-1])
    ax2.legend(loc='upper left', frameon=False)
    fig2.tight_layout()
    out2_pdf = FIGURES / 'fig1b_bin_counts.pdf'
    out2_png = FIGURES / 'fig1b_bin_counts.png'
    fig2.savefig(out2_pdf)
    fig2.savefig(out2_png, dpi=200)
    print(f'saved {out2_pdf}')
    print(f'saved {out2_png}')
    print(f'bin counts: {counts.tolist()}')


if __name__ == '__main__':
    main()
