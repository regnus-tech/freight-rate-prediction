# Validation results

Metrics on clean labels (corrupted labels excluded from test).

| Model | Fold | MAE ($) | RMSE ($) | MAPE | R² | Bias |
|---|---|---|---|---|---|---|
| Ridge (log-rate), all features | A | 47.52 | 69.10 | 2.03% | 0.9976 | +0.26% |
| Ridge (log-rate), all features | B | 54.83 | 78.45 | 2.38% | 0.9966 | +1.50% |
| GBM, no calendar features | A | 47.93 | 79.71 | 1.88% | 0.9968 | -1.14% |
| GBM, no calendar features | B | 71.36 | 98.83 | 3.20% | 0.9947 | -2.18% |
| GBM + calendar, unconstrained | A | 58.42 | 89.13 | 2.48% | 0.9960 | -1.58% |
| GBM + calendar, unconstrained | B | 56.71 | 82.96 | 2.64% | 0.9963 | -0.90% |
| GBM + calendar, additive (chosen) | A | 45.97 | 75.11 | 1.81% | 0.9971 | -0.99% |
| GBM + calendar, additive (chosen) | B | 46.62 | 71.35 | 2.08% | 0.9972 | -0.08% |

City-holdout (8 unseen cities, 3 repeats) mean MAPE: 1.54%

Label outliers flagged: 677 of 48000 (1.41%)
