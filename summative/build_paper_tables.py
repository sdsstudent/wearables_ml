"""
Build canonical paper tables from existing results CSVs/OOF probs.

Outputs tables/ (CSV + booktabs LaTeX) consumed directly by the draft:
  T1 — baseline OOF sanity: RF/XGB x {Walmsley, Willetts} bacc / macroF1
  T2 — headline intervention (S 4.4): main arms across RF/XGB/SSL w/ 95 pct CIs
  T3 — extended RF/XGB sensitivity arms (Appendix A1): tau sweep + cutoff/sigmoid
  T4 — HMM composition (S 4.5): raw vs +HMM across classifier x arm, + Chan 2024

Reads from:
  /path/to/data/oof_probs/            (T1)
  /path/to/data/intervention/bootstrap_summary_Walmsley2020.csv  (T2, T3)
  /path/to/data/intervention/hmm/hmm_summary_Walmsley2020.csv    (T4)

Chan 2024 held-out P101-P151 Walmsley2020 published metrics are hardcoded
from draft.txt:782-785 for the T4 side-by-side.
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score


CLF_LABEL = {'rf': 'RF', 'xgb': 'XGB', 'ssl': 'SSL'}
ARM_LABEL = {
    'baseline': 'baseline',
    'filter': 'filter',
    'reweight_exp30': 'reweight exp-30',
    'reweight_exp60': 'reweight exp-60',
    'reweight_exp90': 'reweight exp-90',
    'reweight_exp180': 'reweight exp-180',
    'reweight_exp300': 'reweight exp-300',
    'reweight_cutoff60': 'reweight cutoff-60',
    'reweight_sigmoid': 'reweight sigmoid',
    'reweight_class_specific': 'reweight class-specific',
    'relabel_consensus': 'relabel consensus',
    'relabel_full': 'relabel full',
}

HEADLINE_ARMS = {
    'rf':  ['baseline', 'filter', 'reweight_exp30', 'relabel_consensus', 'relabel_full'],
    'xgb': ['baseline', 'filter', 'reweight_exp30', 'relabel_consensus', 'relabel_full'],
    'ssl': ['baseline', 'reweight_exp30', 'reweight_exp300', 'filter', 'relabel_consensus'],
}
WILLETTS_SSL_ARMS = ['baseline', 'reweight_exp30', 'reweight_exp300', 'filter', 'relabel_consensus']
EXTENDED_ARMS = [
    'reweight_exp60', 'reweight_exp90', 'reweight_exp180', 'reweight_exp300',
    'reweight_cutoff60', 'reweight_sigmoid', 'reweight_class_specific',
]

# Chan et al. 2024, Sci Data, Table 2 (Walmsley2020 held-out P101-P151)
CHAN_2024 = {
    ('rf',  False): (0.721, 0.706),
    ('xgb', False): (0.672, 0.694),
    ('rf',  True):  (0.810, 0.811),
    ('xgb', True):  (0.798, 0.805),
}


# ---------- formatting helpers ----------

def fmt_metric_ci(mean, lo, hi, decimals=3):
    return f"{mean:.{decimals}f} [{lo:.{decimals}f}, {hi:.{decimals}f}]"


def fmt_delta_pp(mean, lo, hi):
    """Delta in percentage points with signed CI, marked by CI-excludes-zero."""
    return f"{mean*100:+.2f} [{lo*100:+.2f}, {hi*100:+.2f}]"


def sig_marker(lo, hi, direction):
    """'*' if CI strictly excludes 0 in favoured direction, '^' if against, else ''."""
    if direction == 'gain' and lo > 0:
        return '*'
    if direction == 'gain' and hi < 0:
        return '^'
    return ''


# ---------- T1: baseline OOF sanity ----------

def build_t1(oof_dir):
    rows = []
    for clf in ('rf', 'xgb'):
        for annot in ('Walmsley2020', 'Willetts2018'):
            proba = np.load(os.path.join(oof_dir, f'{clf}_oof_proba_{annot}.npy'))
            classes = np.load(os.path.join(oof_dir, f'{clf}_oof_classes_{annot}.npy'),
                              allow_pickle=True)
            y_true = np.load(os.path.join(oof_dir, f'{clf}_oof_y_true_{annot}.npy'),
                             allow_pickle=True)
            y_pred = classes[proba.argmax(axis=1)]
            bacc = balanced_accuracy_score(y_true, y_pred)
            mF1 = f1_score(y_true, y_pred, average='macro')
            rows.append({
                'classifier': CLF_LABEL[clf],
                'annotation': annot,
                'n_windows': len(y_true),
                'n_classes': len(classes),
                'balanced_accuracy': round(bacc, 4),
                'macro_f1': round(mF1, 4),
            })
    return pd.DataFrame(rows)


def t1_to_latex(df):
    lines = [
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Classifier & Annotation & $n$ windows & Balanced acc. & Macro $F_1$ \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"{r['classifier']} & {r['annotation']} & "
            f"{r['n_windows']:,} & {r['balanced_accuracy']:.3f} & {r['macro_f1']:.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return '\n'.join(lines)


# ---------- bootstrap wide helper (T2 / T3) ----------

def _wide_arms(boot_df, clf, arms):
    """Wide per-(classifier, arm) rows with bacc / mF1 point+CI and deltas."""
    rows = []
    for arm in arms:
        sub = boot_df[(boot_df['classifier'] == clf) & (boot_df['arm'] == arm)]
        if sub.empty:
            continue
        bacc = sub[sub['metric'] == 'balanced_accuracy'].iloc[0]
        mf1 = sub[sub['metric'] == 'macro_f1'].iloc[0]
        rows.append({
            'classifier': CLF_LABEL[clf],
            'arm': ARM_LABEL.get(arm, arm),
            'bacc_mean': bacc['mean'],
            'bacc_ci_low': bacc['ci_low'],
            'bacc_ci_high': bacc['ci_high'],
            'dbacc_mean': bacc['delta_mean'],
            'dbacc_ci_low': bacc['delta_ci_low'],
            'dbacc_ci_high': bacc['delta_ci_high'],
            'mf1_mean': mf1['mean'],
            'mf1_ci_low': mf1['ci_low'],
            'mf1_ci_high': mf1['ci_high'],
            'dmf1_mean': mf1['delta_mean'],
            'dmf1_ci_low': mf1['delta_ci_low'],
            'dmf1_ci_high': mf1['delta_ci_high'],
            'is_baseline': arm == 'baseline',
        })
    return rows


def boot_rows_to_latex(rows, caption_arms):
    """Render wide rows as a classifier-grouped booktabs tabular."""
    lines = [
        r"\begin{tabular}{llllll}",
        r"\toprule",
        r"Clf & Arm & Balanced acc. [95\% CI] & $\Delta$ bacc (pp) & "
        r"Macro $F_1$ [95\% CI] & $\Delta$ $F_1$ (pp) \\",
    ]
    prev_clf = None
    for r in rows:
        if r['classifier'] != prev_clf:
            lines.append(r"\midrule")
            prev_clf = r['classifier']
        if r['is_baseline']:
            dbacc_str = '---'
            dmf1_str = '---'
        else:
            sb = sig_marker(r['dbacc_ci_low'], r['dbacc_ci_high'], 'gain')
            sf = sig_marker(r['dmf1_ci_low'], r['dmf1_ci_high'], 'gain')
            dbacc_str = fmt_delta_pp(r['dbacc_mean'], r['dbacc_ci_low'], r['dbacc_ci_high'])
            if sb:
                dbacc_str += ' ' + sb
            dmf1_str = fmt_delta_pp(r['dmf1_mean'], r['dmf1_ci_low'], r['dmf1_ci_high'])
            if sf:
                dmf1_str += ' ' + sf
        lines.append(
            f"{r['classifier']} & {r['arm']} & "
            f"{fmt_metric_ci(r['bacc_mean'], r['bacc_ci_low'], r['bacc_ci_high'])} & "
            f"{dbacc_str} & "
            f"{fmt_metric_ci(r['mf1_mean'], r['mf1_ci_low'], r['mf1_ci_high'])} & "
            f"{dmf1_str} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\multicolumn{6}{l}{\footnotesize{* = $\Delta$ CI excludes zero (gain);"
        r"\hspace{1ex}\^{} = CI excludes zero (regression).}} \\",
        r"\end{tabular}",
    ]
    return '\n'.join(lines)


# ---------- T2: headline intervention ----------

def build_t2(boot_df):
    rows = []
    for clf in ('rf', 'xgb', 'ssl'):
        rows += _wide_arms(boot_df, clf, HEADLINE_ARMS[clf])
    return pd.DataFrame(rows), boot_rows_to_latex(rows, 'headline')


# ---------- T3: extended sensitivity arms ----------

def build_t3(boot_df):
    rows = []
    for clf in ('rf', 'xgb'):
        rows += _wide_arms(boot_df, clf, ['baseline'] + EXTENDED_ARMS)
    return pd.DataFrame(rows), boot_rows_to_latex(rows, 'extended')


# ---------- T4: HMM composition + Chan 2024 ----------

def build_t4(hmm_df):
    """Wide: classifier x arm, with raw and +HMM columns; plus Chan 2024 rows."""
    rows = []
    # parse hmm_df: arm format "<clf>_<arm>_<raw|hmm>"
    hmm_df = hmm_df.copy()
    hmm_df['is_hmm'] = hmm_df['hmm'].astype(bool)
    for clf in ('rf', 'xgb', 'ssl'):
        clf_df = hmm_df[hmm_df['classifier'] == clf]
        arms = sorted(set(clf_df['base_arm']))
        arm_order = [a for a in ['baseline', 'filter', 'reweight_exp30',
                                 'relabel_consensus', 'relabel_full'] if a in arms]
        for arm in arm_order:
            raw = clf_df[(clf_df['base_arm'] == arm) & (~clf_df['is_hmm'])]
            hmm = clf_df[(clf_df['base_arm'] == arm) & (clf_df['is_hmm'])]
            if raw.empty or hmm.empty:
                continue
            raw_r = raw.iloc[0]
            hmm_r = hmm.iloc[0]
            rows.append({
                'classifier': CLF_LABEL[clf],
                'arm': ARM_LABEL.get(arm, arm),
                'raw_bacc': round(raw_r['bacc'], 4),
                'hmm_bacc': round(hmm_r['bacc'], 4),
                'dbacc_pp': round((hmm_r['bacc'] - raw_r['bacc']) * 100, 2),
                'raw_mf1': round(raw_r['macroF1'], 4),
                'hmm_mf1': round(hmm_r['macroF1'], 4),
                'dmf1_pp': round((hmm_r['macroF1'] - raw_r['macroF1']) * 100, 2),
                'source': 'ours',
            })
    # Chan reference rows
    for clf in ('rf', 'xgb'):
        raw_b, raw_f = CHAN_2024[(clf, False)]
        hmm_b, hmm_f = CHAN_2024[(clf, True)]
        rows.append({
            'classifier': CLF_LABEL[clf] + ' (Chan 2024)',
            'arm': 'baseline',
            'raw_bacc': raw_b, 'hmm_bacc': hmm_b,
            'dbacc_pp': round((hmm_b - raw_b) * 100, 2),
            'raw_mf1': raw_f, 'hmm_mf1': hmm_f,
            'dmf1_pp': round((hmm_f - raw_f) * 100, 2),
            'source': 'Chan 2024',
        })
    df = pd.DataFrame(rows)
    return df, t4_to_latex(df)


def t4_to_latex(df):
    lines = [
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r" & & \multicolumn{3}{c}{Balanced acc.} & \multicolumn{3}{c}{Macro $F_1$} \\",
        r"\cmidrule(lr){3-5} \cmidrule(lr){6-8}",
        r"Clf & Arm & raw & +HMM & $\Delta$ (pp) & raw & +HMM & $\Delta$ (pp) \\",
    ]
    prev_clf = None
    for _, r in df.iterrows():
        if r['classifier'] != prev_clf:
            lines.append(r"\midrule")
            prev_clf = r['classifier']
        lines.append(
            f"{r['classifier']} & {r['arm']} & "
            f"{r['raw_bacc']:.3f} & {r['hmm_bacc']:.3f} & {r['dbacc_pp']:+.2f} & "
            f"{r['raw_mf1']:.3f} & {r['hmm_mf1']:.3f} & {r['dmf1_pp']:+.2f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return '\n'.join(lines)


# ---------- main ----------

def main(oof_dir, intdir, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    print('[T1] baseline OOF sanity')
    t1 = build_t1(oof_dir)
    t1.to_csv(os.path.join(out_dir, 'table_T1_baseline_oof.csv'), index=False)
    with open(os.path.join(out_dir, 'table_T1_baseline_oof.tex'), 'w') as f:
        f.write(t1_to_latex(t1) + '\n')
    print(t1.to_string(index=False))

    boot = pd.read_csv(os.path.join(intdir, 'bootstrap_summary_Walmsley2020.csv'))

    print('\n[T2] headline intervention')
    t2, t2_tex = build_t2(boot)
    t2.to_csv(os.path.join(out_dir, 'table_T2_headline_intervention.csv'), index=False)
    with open(os.path.join(out_dir, 'table_T2_headline_intervention.tex'), 'w') as f:
        f.write(t2_tex + '\n')
    print(t2[['classifier', 'arm', 'bacc_mean', 'dbacc_mean', 'mf1_mean', 'dmf1_mean']]
          .to_string(index=False))

    print('\n[T2b] Willetts2018 SSL sensitivity')
    boot_wil_path = os.path.join(intdir, 'bootstrap_summary_Willetts2018.csv')
    if os.path.exists(boot_wil_path):
        boot_wil = pd.read_csv(boot_wil_path)
        wil_rows = _wide_arms(boot_wil, 'ssl', WILLETTS_SSL_ARMS)
        t2b = pd.DataFrame(wil_rows)
        t2b.to_csv(os.path.join(out_dir, 'table_T2b_ssl_willetts.csv'), index=False)
        with open(os.path.join(out_dir, 'table_T2b_ssl_willetts.tex'), 'w') as f:
            f.write(boot_rows_to_latex(wil_rows, 'willetts') + '\n')
        print(t2b[['classifier', 'arm', 'bacc_mean', 'dbacc_mean', 'mf1_mean', 'dmf1_mean']]
              .to_string(index=False))
    else:
        print(f'  skip — no {boot_wil_path}')

    print('\n[T3] extended RF/XGB sensitivity arms')
    t3, t3_tex = build_t3(boot)
    t3.to_csv(os.path.join(out_dir, 'table_T3_extended_arms.csv'), index=False)
    with open(os.path.join(out_dir, 'table_T3_extended_arms.tex'), 'w') as f:
        f.write(t3_tex + '\n')
    print(t3[['classifier', 'arm', 'bacc_mean', 'dbacc_mean', 'mf1_mean', 'dmf1_mean']]
          .to_string(index=False))

    print('\n[T4] HMM composition + Chan 2024')
    hmm = pd.read_csv(os.path.join(intdir, 'hmm', 'hmm_summary_Walmsley2020.csv'))
    t4, t4_tex = build_t4(hmm)
    t4.to_csv(os.path.join(out_dir, 'table_T4_hmm_composition.csv'), index=False)
    with open(os.path.join(out_dir, 'table_T4_hmm_composition.tex'), 'w') as f:
        f.write(t4_tex + '\n')
    print(t4.to_string(index=False))

    print(f'\nWrote 4 tables (CSV + TEX) to {out_dir}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--oof_dir', default='/path/to/data/oof_probs')
    p.add_argument('--intdir', default='/path/to/data/intervention')
    p.add_argument('--out_dir',
                   default='/path/to/repo/summative/tables')
    a = p.parse_args()
    main(a.oof_dir, a.intdir, a.out_dir)
