# Label-noise audit and noise-aware training on CAPTURE-24

Code and scripts supporting the summative paper *"Structured Label Noise in
CAPTURE-24: Diagnosis and Correction"*. All code is in Python 3.10.

The pipeline does three things:

1. **Identify** label noise on CAPTURE-24 via confident learning (cleanlab)
   run on out-of-fold (OOF) predictions from a Random Forest and an XGBoost
   classifier trained on hand-crafted window features.
2. **Characterise** the noise structurally: per-class rates, temporal
   clustering (runs of adjacent flagged windows), intensity-ladder adjacency
   of the proposed alternative labels, and a diagnostic logistic regression
   of flag probability on distance to the nearest annotation boundary.
3. **Correct** the noise at training time via five interventions (filter,
   distance-based reweighting, consensus relabelling, full relabelling, and
   a class-specific reweighting ablation), evaluated on the held-out
   P101-P151 split for Random Forest, XGBoost, and a self-supervised CNN
   (harnet10, fine-tuned from the OxWearables `ssl-wearables` checkpoint).
   HMM post-processing is applied on top of every classifier-arm pair for a
   sequence-level composition analysis.

---

## 1. Environment

The repository `capture24/` is the Walmsley/Willetts/Chan CAPTURE-24
benchmark code; it provides the feature extraction, the
`BalancedRandomForestClassifier` configuration, the `XGBClassifier`
configuration, the bidirectional HMM, and the canonical P001-P100 /
P101-P151 participant split.

```bash
# create conda env from the upstream benchmark spec
cd capture24
conda env create -f environment.yml        # env name: benchmark
conda activate benchmark

# extras used by this summative
pip install cleanlab statsmodels seaborn
# SSL fine-tuning uses torch.hub to load OxWearables/ssl-wearables
```

Python 3.10, `sklearn` 1.1.1, `pandas` 2.0.3, `cleanlab` ≥ 2.6,
`xgboost` 1.7, `torch` 2.x, `statsmodels` 0.14, `imbalanced-learn` 0.10.
GPU optional, required only for `ssl_finetune.py` (harnet10 fine-tuning).

---

## 2. Data paths

The raw CAPTURE-24 dataset is the published release at
`capture24/data/` (symlinked from `capture24_data/`, 6.5 GB).

Derived artefacts (windowed arrays, OOF probabilities, cleanlab flags,
held-out predictions, bootstrap summaries, HMM outputs) live on the shared
SSD at `/path/to/data/`. All scripts default to these paths via
`argparse`; override with `--datadir`, `--oof_dir`, `--intdir` flags.

```
/path/to/data/
├── prepared_data/         # X.npy (raw windows), X_feats.pkl, P.npy, Y_*.npy
├── oof_probs/             # rf_/xgb_oof_proba_*.npy, y_true, P, classes
├── cleanlab_flags/        # rf_/xgb_flags_*.npy, flag_summary.csv
├── intervention/          # <clf>_<arm>_proba_<annot>.npy, bootstrap_summary_*.csv
│   └── hmm/               # *_hmm_pred_*.npy, hmm_summary_*.csv
└── regression_results/    # regression_coefficients/marginals/summary.csv
```

---

## 3. Reproduction pipeline

Ordered top-to-bottom. Later stages depend on earlier artefacts.

```bash
# === Feature extraction and windowing (one-off; capture24 package) ===
cd capture24 && python prepare_data.py --datadir data --outdir /path/to/data/prepared_data

# === Stage 1: baseline OOF + cleanlab ===
cd ../summative
python baseline_rf_oof.py  --annot Walmsley2020
python baseline_rf_oof.py  --annot Willetts2018
python baseline_xgb_oof.py --annot Walmsley2020
python baseline_xgb_oof.py --annot Willetts2018
python run_cleanlab.py                      # writes cleanlab_flags/

# === Stage 2: distance-to-boundary features + regression ===
python compute_window_features.py           # adds distance, is_transition
python diagnostic_regression.py             # 8 specifications, cluster-robust SE

# === Stage 3: interventions on held-out P101-P151 ===
python intervention.py --annot Walmsley2020 \
    --arms baseline,filter,reweight_exp30,relabel_consensus,relabel_full
python intervention.py --annot Walmsley2020 \
    --arms reweight_exp60,reweight_exp90,reweight_exp180,reweight_exp300,\
reweight_cutoff60,reweight_sigmoid,reweight_class_specific
python ssl_finetune.py --annot Walmsley2020 --device 2 \
    --arms baseline,reweight_exp30,reweight_exp300,filter,relabel_consensus
python ssl_finetune.py --annot Willetts2018 --device 2

# === Stage 4: HMM post-processing + bootstrap evaluation ===
python apply_hmm.py --classifiers rf,xgb,ssl
python bootstrap_eval.py --annot Walmsley2020 --n_iter 100

# === Stage 5: paper artefacts ===
python build_paper_tables.py                # tables/table_T{1..4}_*.{csv,tex}
jupyter nbconvert --execute 03_figures.ipynb   # figures/fig{1..7}_*.pdf
```

Approximate wall-clock on the shared server (128-core CPU, 1× A100 80 GB):
RF OOF ≈ 20 min each annotation; XGB OOF ≈ 15 min; cleanlab ≈ 5 min;
intervention RF/XGB 5-arm set ≈ 45 min; SSL 5-arm set ≈ 2.5 h on GPU;
HMM ≈ 10 min; bootstrap ≈ 8 min per annotation.

---

## 4. File layout

```
summative/
├── README.md                         # this file
├── baseline_rf_oof.py                # RF OOF via 5-fold GroupKFold on P001-P100
├── baseline_xgb_oof.py               # XGB OOF (balanced sample weights)
├── run_cleanlab.py                   # cleanlab.find_label_issues on OOF probs
├── boundary_analysis.py              # annotation-boundary geometry per participant
├── compute_window_features.py        # distance_to_boundary, is_transition
├── flag_analysis_utils.py            # load_analysis_df, distance binning helpers
├── diagnostic_regression.py          # logit P(flag) ~ log1p(distance) + class FE + participant FE
├── intervention.py                   # RF/XGB 5-arm training, held-out predictions
├── ssl_finetune.py                   # harnet10 fine-tuning, 5 arms, held-out predictions
├── ssl_finetune_soft.py              # SSL boundary_soft ablation (temporal label smoothing)
├── apply_hmm.py                      # bidirectional HMM post-processing
├── bootstrap_eval.py                 # participant-level bootstrap CIs (100 iter, paired delta)
├── build_paper_tables.py             # CSV + booktabs LaTeX for Tables T1-T4
├── 01_p001_boundary_check.ipynb      # sanity check: photo cadence per participant
├── 02_flag_analysis.ipynb            # noise characterisation: runs, swaps, per-class
├── 03_figures.ipynb                  # Figures 1-7 for the paper
├── figures/                          # PDF output
└── tables/                           # CSV + TEX output
```

---

## 5. Outputs that feed the paper

| Paper element            | Generated by                       | File on disk                                |
|--------------------------|------------------------------------|---------------------------------------------|
| Table T1 (§4.1)          | `build_paper_tables.py`            | `tables/table_T1_baseline_oof.{csv,tex}`    |
| Table T2 (§4.4 headline) | `build_paper_tables.py`            | `tables/table_T2_headline_intervention.{csv,tex}` |
| Table T3 (Appendix A1)   | `build_paper_tables.py`            | `tables/table_T3_extended_arms.{csv,tex}`   |
| Table T4 (§4.5 HMM)      | `build_paper_tables.py`            | `tables/table_T4_hmm_composition.{csv,tex}` |
| Fig 1 — flag vs distance | `03_figures.ipynb`                 | `figures/fig1_flag_vs_distance.pdf`         |
| Fig 2 — per-class F1 SSL | `03_figures.ipynb`                 | `figures/fig2_ssl_per_class_f1.pdf`         |
| Fig 3 — swap heatmap     | `03_figures.ipynb`                 | `figures/fig3_swap_heatmap.pdf`             |
| Fig 4 — distance hist    | `03_figures.ipynb`                 | `figures/fig4_distance_histogram.pdf`       |
| Fig 5 — per-participant  | `03_figures.ipynb`                 | `figures/fig5_per_participant_gain.pdf`     |
| Fig 6 — age-band gain    | `03_figures.ipynb`                 | `figures/fig6_age_band_gain.pdf`            |
| Fig 7 — HMM composition  | `03_figures.ipynb`                 | `figures/fig7_hmm_composition.pdf`          |

---

## 6. AI declaration

*(placeholder — complete before submission per course template)*

The author used an AI coding assistant (Claude Code / Anthropic Claude
Opus) during development for: exploratory code generation of pipeline
scaffolding (`baseline_rf_oof.py`, `run_cleanlab.py`,
`bootstrap_eval.py`), LaTeX table templating, and literature-finding
queries. All experimental design decisions, choice of metrics,
mechanistic interpretations, and paper-writing were carried out by the
author. All generated code was reviewed, edited, and tested before
inclusion.
