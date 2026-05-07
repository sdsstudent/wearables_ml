| arm | description | train change | bacc | Δbacc (95% CI) | macroF1 | ΔmF1 (95% CI) |
|---|---|---|---:|---:|---:|---:|
| baseline | baseline (no intervention) | — | 0.7192 | — | 0.7414 | — |
| filter | filter (rf_flags) | 19.2% dropped | 0.7541 | +3.49 pp [+2.16, +4.89] | 0.7607 | +1.93 pp [+0.19, +3.30] |
| relabel_consensus | relabel rf∩xgb → RF_pred | ~9% relabelled | 0.7581 | +3.89 pp [+2.25, +5.49] | 0.7667 | +2.53 pp [+1.03, +3.89] |
| filter_ssl | filter (ssl_flags) | 11.7% dropped | 0.6431 | -7.61 pp [-8.83, -6.11] | 0.6696 | -7.18 pp [-8.83, -5.35] |
| relabel_ssl_self | relabel ssl_flags → SSL top-2 | 11.7% relabelled | 0.7440 | +2.48 pp [+1.44, +3.73] | 0.7566 | +1.52 pp [+0.45, +2.87] |
| relabel_triple | relabel ssl∩rf∩xgb → majority vote | 7.5% relabelled | 0.7553 | +3.61 pp [+2.45, +4.95] | 0.7637 | +2.23 pp [+0.96, +3.64] |
