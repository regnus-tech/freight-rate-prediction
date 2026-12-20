"""Validation experiments on data/train_test.csv.

Split design. The final task trains on Jan-Oct 2025 and predicts Nov-Dec 2025:
a 2-month forward horizon that starts in month 2 of a quarter and spans a
quarter end. Random K-fold would leak future market conditions, so the main
evaluation uses forward-chaining backtests that copy that shape exactly:

    fold A: train Jan-Apr  -> test May-Jun   (Q2 months 2-3, ends at quarter end)
    fold B: train Jan-Jul  -> test Aug-Sep   (Q3 months 2-3, ends at quarter end)

A second check holds out whole cities (validation.csv has 8 cities never seen in
training) to confirm the model generalises from coordinates, not city identity.

A third check justifies leaving out quote_signal: its link to distance is unstable
over time, and walk-forward tests compare the model with and without it.

Writes reports/validation_metrics.json and reports/validation_metrics.md.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import EXCLUDED_FEATURE, FEATURES, LOAD_FEATURES, add_features, clean, daily_market_context
from src.model import SEED, flag_label_outliers, make_gbm, make_linear_baseline, metrics

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
REPORTS = ROOT / "reports"

FOLDS = {
    "A: train Jan-Apr -> test May-Jun": ("2025-05-01", "2025-06-30"),
    "B: train Jan-Jul -> test Aug-Sep": ("2025-08-01", "2025-09-30"),
}

WITH_EXCLUDED = FEATURES + [EXCLUDED_FEATURE]

CANDIDATES = {
    "Ridge (log-rate), all features": lambda: (make_linear_baseline(FEATURES), FEATURES),
    "GBM, no calendar features": lambda: (make_gbm(LOAD_FEATURES), LOAD_FEATURES),
    "GBM + calendar, unconstrained": lambda: (make_gbm(FEATURES, constrained=False), FEATURES),
    "GBM + calendar, additive, with quote_signal": lambda: (make_gbm(WITH_EXCLUDED), WITH_EXCLUDED),
    "GBM + calendar, additive (chosen)": lambda: (make_gbm(FEATURES, constrained=True), FEATURES),
}


def load() -> pd.DataFrame:
    train = pd.read_csv(DATA / "train_test.csv")
    validation = pd.read_csv(DATA / "validation.csv")
    daily = daily_market_context(train, validation)
    return add_features(clean(train, daily))


CHOSEN = "GBM + calendar, additive (chosen)"


def evaluate(df: pd.DataFrame, outlier: pd.Series) -> dict:
    results: dict = {}
    rows = []
    for fold, (start, end) in FOLDS.items():
        train_mask = (df["date"] < start) & ~outlier
        test_mask = df["date"].between(start, end)
        clean_test = test_mask & ~outlier
        y_train = np.log(df.loc[train_mask, "posted_rate"])
        for name, factory in CANDIDATES.items():
            model, features = factory()
            model.fit(df.loc[train_mask, features], y_train)
            pred = np.exp(model.predict(df.loc[test_mask, features]))
            pred = pd.Series(pred, index=df.index[test_mask])
            results.setdefault(name, {})[fold] = {
                "clean_labels": metrics(df.loc[clean_test, "posted_rate"], pred[clean_test[test_mask]]),
                "all_labels": metrics(df.loc[test_mask, "posted_rate"], pred),
            }
            if name == CHOSEN:
                rows.append(pd.DataFrame({
                    "fold": fold.split(":")[0], "load_id": df.loc[test_mask, "load_id"],
                    "predicted_rate": pred.values, "is_outlier": outlier[test_mask].values,
                }))
            m = results[name][fold]["clean_labels"]
            print(f"{fold:36s} {name:38s} MAE={m['MAE']:7.2f} MAPE={m['MAPE_%']:5.2f}% bias={m['bias_%']:+.2f}%")
    pd.concat(rows).to_csv(REPORTS / "backtest_predictions.csv", index=False)
    return results


def city_holdout(df: pd.DataFrame, outlier: pd.Series, n_cities: int = 8, repeats: int = 3) -> dict:
    """Train without any load touching the held-out cities; test on loads touching them."""
    rng = np.random.default_rng(SEED)
    cities = np.array(sorted(df["pickup"].unique()))
    rows = []
    for r in range(repeats):
        held = set(rng.choice(cities, n_cities, replace=False))
        touches = df["pickup"].isin(held) | df["delivery"].isin(held)
        model = make_gbm(FEATURES)
        model.fit(df.loc[~touches & ~outlier, FEATURES], np.log(df.loc[~touches & ~outlier, "posted_rate"]))
        test = touches & ~outlier
        m = metrics(df.loc[test, "posted_rate"], np.exp(model.predict(df.loc[test, FEATURES])))
        m["held_out_cities"] = sorted(held)
        rows.append(m)
        print(f"city holdout {r}: MAE={m['MAE']:.2f} MAPE={m['MAPE_%']:.2f}%")
    return {"repeats": rows, "mean_MAPE_%": float(np.mean([r["MAPE_%"] for r in rows]))}


def excluded_feature_check(df: pd.DataFrame, outlier: pd.Series) -> dict:
    """Why quote_signal is left out: monthly correlation with log(distance), and
    walk-forward tests with and without it. August is the only training month
    where the correlation is ~0, as it is in Nov-Dec, so it is the closest proxy."""
    raw = pd.concat([pd.read_csv(DATA / "train_test.csv"), pd.read_csv(DATA / "validation.csv")])
    corr = {m: float(g[EXCLUDED_FEATURE].corr(np.log(g["distance"]))) for m, g in raw.groupby(raw["date"].str[:7])}

    month = df["date"].dt.month
    windows = [(end, end + 1, min(end + 2, 10)) for end in range(3, 10)] + [(7, 8, 8)]
    tests = []
    for end, lo, hi in windows:
        fit, test = df[(month <= end) & ~outlier], df[month.between(lo, hi) & ~outlier]
        row = {"train_through_month": end, "test_months": [lo, hi]}
        for key, features in (("with", WITH_EXCLUDED), ("without", FEATURES)):
            model = make_gbm(features).fit(fit[features], np.log(fit["posted_rate"]))
            m = metrics(test["posted_rate"], np.exp(model.predict(test[features])))
            row[key] = {"MAPE_%": m["MAPE_%"], "MAE": m["MAE"]}
        tests.append(row)
        print(f"quote_signal, train<= {end}, test {lo}-{hi}: with {row['with']['MAPE_%']:.2f}%  without {row['without']['MAPE_%']:.2f}%")
    return {"corr_with_log_distance": corr, "walk_forward": tests}


def to_markdown(results: dict, holdout: dict, outlier_summary: dict, excluded: dict) -> str:
    lines = ["# Validation results", "", "Metrics on clean labels (corrupted labels excluded from test).", ""]
    lines.append("| Model | Fold | MAE ($) | RMSE ($) | MAPE | R² | Bias |")
    lines.append("|---|---|---|---|---|---|---|")
    for name, folds in results.items():
        for fold, res in folds.items():
            m = res["clean_labels"]
            lines.append(
                f"| {name} | {fold.split(':')[0]} | {m['MAE']:.2f} | {m['RMSE']:.2f} | {m['MAPE_%']:.2f}% | {m['R2']:.4f} | {m['bias_%']:+.2f}% |"
            )
    lines += ["", f"City-holdout (8 unseen cities, 3 repeats) mean MAPE: {holdout['mean_MAPE_%']:.2f}%", ""]
    lines += [f"Label outliers flagged: {outlier_summary['n_flagged']} of {outlier_summary['n_total']} "
              f"({outlier_summary['pct']:.2f}%)"]
    lines += ["", "## Why quote_signal is excluded", "", "Correlation of quote_signal with log(distance), by month:", ""]
    corr = excluded["corr_with_log_distance"]
    lines += ["| " + " | ".join(corr) + " |", "|" + "---|" * len(corr), "| " + " | ".join(f"{c:+.2f}" for c in corr.values()) + " |"]
    lines += ["", "Walk-forward MAPE with and without it:", "", "| Train through month | Test months | With | Without |", "|---|---|---|---|"]
    for t in excluded["walk_forward"]:
        lo, hi = t["test_months"]
        months = str(lo) if lo == hi else f"{lo}-{hi}"
        lines.append(f"| {t['train_through_month']} | {months} | {t['with']['MAPE_%']:.2f}% | {t['without']['MAPE_%']:.2f}% |")
    return "\n".join(lines) + "\n"


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    df = load()
    outlier, residual = flag_label_outliers(df)
    summary = {"n_total": int(len(df)), "n_flagged": int(outlier.sum()), "pct": float(outlier.mean() * 100)}
    print("label outliers:", summary)

    results = evaluate(df, outlier)
    holdout = city_holdout(df, outlier)
    excluded = excluded_feature_check(df, outlier)
    payload = {"label_outliers": summary, "backtests": results, "city_holdout": holdout, "excluded_feature": excluded}
    (REPORTS / "validation_metrics.json").write_text(json.dumps(payload, indent=2))
    (REPORTS / "validation_metrics.md").write_text(to_markdown(results, holdout, summary, excluded))
    print(f"wrote {REPORTS / 'validation_metrics.md'}")


if __name__ == "__main__":
    main()
