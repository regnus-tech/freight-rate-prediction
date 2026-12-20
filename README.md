# Freight Rate Prediction

Predicts `posted_rate` for truckload freight. The model is a gradient-boosted tree ensemble (scikit-learn
`HistGradientBoostingRegressor`) trained on log-rate. Its calendar effects are kept additive, so it can
extrapolate the quarter-end rate ramp into November–December.

Full write-up: [`reports/Freight_Rate_Report.pdf`](reports/Freight_Rate_Report.pdf) (DOCX alongside).

## Results (forward-chaining backtests, clean labels)

| Fold | Train | Test | MAE | MAPE | Bias |
|---|---|---|---|---|---|
| A | Jan–Apr 2025 | May–Jun 2025 | $42.2 | 1.75% | −0.82% |
| B | Jan–Jul 2025 | Aug–Sep 2025 | $36.3 | 1.59% | −0.10% |

City-holdout check (8 cities never seen in training, 3 repeats): 1.74% MAPE.
Full comparison against the baselines: [`reports/validation_metrics.md`](reports/validation_metrics.md).

## Run it

Requires Python 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt

python validate.py        # backtests + other checks -> reports/validation_metrics.{md,json}   (a few min)
python train_predict.py   # final fit -> validation_predictions.csv, fills data/december_chart_inputs.csv
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

### Interactive dashboard

```bash
streamlit run app.py      # after the two scripts above; opens http://localhost:8501
```

It has four tabs:
- **Data explorer:** rate vs distance with the corrupted labels marked, the quarter-end calendar effect, `market_index` over time, and the data-quality table
- **Validation:** the backtest model comparison, why `quote_signal` is excluded, predicted vs actual, and error by equipment, distance and month
- **Predict a load:** pick any lane, equipment, weight and date to get a live prediction, plotted across 2025 against that lane's historical loads
- **Final predictions:** a map of the validation lanes with unseen cities highlighted, the distribution of the 12,000 predictions, the December chart, and a load_id lookup

`score.py` is the provided scorer, unchanged. It writes `scorer_results/candidate_december.png`.
`train_predict.py` fills the `predicted_rate` column of `data/december_chart_inputs.csv` in place, as the task asks.
Every run is deterministic (`random_state=42`).

To rebuild the report (optional; needs Node and `npm install docx`): `node reports/make_report.js . reports/Freight_Rate_Report.docx`.

## Layout

```
data/                     input CSVs (december_chart_inputs.csv is filled by train_predict.py)
src/features.py           cleaning + feature engineering
src/model.py              model definition, label-noise filter, metrics
validate.py               validation design and model comparison
train_predict.py          final training and both prediction files (+ dashboard artifacts in models/)
app.py                    Streamlit dashboard
score.py                  provided scorer
validation_predictions.csv
reports/                  report, metrics, figures
scorer_results/           candidate_december.png
```

## Approach in brief

- **Split:** train is Jan–Oct and the target is Nov–Dec, so I validate with forward-chaining folds that match that
  shape: train through month 1 of a quarter, test months 2–3 through quarter end. Random K-fold would leak future
  market state into training.
- **Data quality:**
  - 677 corrupted labels (1.4%, at ~0.2–0.45× or ~2–5× the expected rate) are removed using an out-of-fold residual filter.
  - Negative weights are treated as sign errors and made positive.
  - Missing `market_index` is filled with the same-day mean, since it is a daily market level.
  - Missing weights are handled natively by the model.
- **Features:**
  - log distance, equipment, weight, `market_index`
  - pickup/delivery coordinates, haversine distance, circuity, bearing. Coordinates rather than city IDs, because 8 validation cities are unseen.
  - quarter, days to quarter end
- **`quote_signal` is left out on purpose.** Its correlation with log distance flips between about −0.8 and +0.8 from month to
  month in training and is about 0 in Nov–Dec, so a model would learn a link that doesn't hold where it predicts. August is
  the only training month that looks like Nov–Dec: there, MAPE is 2.85% with it and 1.47% without. Across seven walk-forward
  windows, dropping it helped in five and cost 0.1–0.2 points in the two that test on October.
- **Model:** HistGradientBoosting on log(rate) with interaction constraints: {load + market}, {quarter}, {days to quarter end}.
- **December chart:** route and load are fixed. Coordinates come from a city lookup, and `market_index`
  from same-day means of `validation.csv` (inputs only).
