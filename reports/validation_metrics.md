# Validation results

Metrics on clean labels (corrupted labels excluded from test).

| Model | Fold | MAE ($) | RMSE ($) | MAPE | R² | Bias |
|---|---|---|---|---|---|---|
| Ridge (log-rate), all features | A | 47.72 | 69.38 | 2.03% | 0.9976 | +0.14% |
| Ridge (log-rate), all features | B | 56.36 | 80.47 | 2.43% | 0.9965 | +1.54% |
| GBM, no calendar features | A | 61.82 | 92.61 | 2.54% | 0.9956 | -1.96% |
| GBM, no calendar features | B | 96.37 | 134.23 | 4.03% | 0.9902 | -3.89% |
| GBM + calendar, unconstrained | A | 50.25 | 72.40 | 2.11% | 0.9973 | -1.51% |
| GBM + calendar, unconstrained | B | 36.87 | 52.66 | 1.63% | 0.9985 | -0.80% |
| GBM + calendar, additive, with quote_signal | A | 45.97 | 75.11 | 1.81% | 0.9971 | -0.99% |
| GBM + calendar, additive, with quote_signal | B | 46.62 | 71.35 | 2.08% | 0.9972 | -0.08% |
| GBM + calendar, additive (chosen) | A | 42.18 | 62.50 | 1.75% | 0.9980 | -0.82% |
| GBM + calendar, additive (chosen) | B | 36.32 | 53.50 | 1.59% | 0.9984 | -0.10% |

City-holdout (8 unseen cities, 3 repeats) mean MAPE: 1.74%

Label outliers flagged: 677 of 48000 (1.41%)

## Why quote_signal is excluded

Correlation of quote_signal with log(distance), by month:

| 2025-01 | 2025-02 | 2025-03 | 2025-04 | 2025-05 | 2025-06 | 2025-07 | 2025-08 | 2025-09 | 2025-10 | 2025-11 | 2025-12 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| -0.82 | -0.82 | -0.79 | +0.81 | +0.82 | -0.80 | +0.81 | +0.02 | -0.80 | +0.82 | +0.01 | +0.01 |

Walk-forward MAPE with and without it:

| Train through month | Test months | With | Without |
|---|---|---|---|
| 3 | 4-5 | 10.56% | 3.00% |
| 4 | 5-6 | 1.81% | 1.75% |
| 5 | 6-7 | 2.07% | 1.98% |
| 6 | 7-8 | 2.73% | 2.08% |
| 7 | 8-9 | 2.08% | 1.59% |
| 8 | 9-10 | 2.06% | 2.25% |
| 9 | 10 | 2.64% | 2.77% |
| 7 | 8 | 2.85% | 1.47% |
