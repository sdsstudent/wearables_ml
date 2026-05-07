# Code appendix — Structured Label Noise in CAPTURE-24

Code accompanying the AML summative paper. Submitted as the code appendix.

## Structure

- `summative/` — main analysis pipeline (cleanlab flagging, boundary
  diagnostics, intervention arms, figures, tables).
- `capture24/` — fork of OxWearables/capture24 (Chan et al. 2024), included
  verbatim under its original licence (`capture24/LICENSE.md`) for feature
  extraction, RF/XGB configuration, and HMM post-processing.
- `mamba_experiments/` — sequence-aware ablation referenced in Appendix A.3.

## Data

CAPTURE-24 is not redistributed; obtain from the original authors
(<https://ora.ox.ac.uk/objects/uuid:99d7c092-d865-4a19-b096-cc16440cd001>).
All data paths in code are anonymised to `/path/to/data/...` placeholders;
point them at your local copy. The harnet10 SSL checkpoint is loaded via
`torch.hub.load("OxWearables/ssl-wearables", "harnet10", ...)`.

## Pipeline

1. **OOF probabilities**: `compute_window_features.py`, `baseline_rf_oof.py`,
   `baseline_xgb_oof.py`, `ssl_oof_cv.py`.
2. **Flag analysis**: `run_cleanlab.py`, `boundary_analysis.py`,
   `diagnostic_regression.py`, `02_flag_analysis.ipynb`.
3. **Interventions + HMM**: `intervention.py`, `ssl_finetune*.py`,
   `apply_hmm*.py`, `intervention_hmm_*.py`, `bootstrap_eval.py`,
   `build_paper_tables.py`, `03_figures.ipynb`.

Mamba ablation (Appendix A.3): `mamba_experiments/prepare_sequences.py`
→ `train_mamba.py` → `shuffle_diagnostic.py`.

## Reproducibility

Python 3.10, CUDA 11.8; environment in `capture24/environment.yml` plus
`cleanlab`, `mamba-ssm` (ablation only). Held-out split = P101-P151 per
Chan et al.; GroupKFold by participant for OOF; 100-iter participant-level
bootstrap CIs. Random seeds pinned in each script.
