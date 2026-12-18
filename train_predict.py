"""Train the final model on all of train_test.csv and write both deliverables.

Outputs
    validation_predictions.csv          load_id,predicted_rate for 12,000 loads
    data/december_chart_inputs.csv      predicted_rate column filled (31 rows)
    models/model.pkl                    fitted model
    reports/figures/*.png               EDA / diagnostic figures for the report
"""
from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.features import FEATURES, add_features, city_coordinates, clean, daily_market_context
from src.model import flag_label_outliers, make_gbm

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIGURES = ROOT / "reports" / "figures"
MODELS = ROOT / "models"


def predict_rate(model, frame: pd.DataFrame) -> np.ndarray:
    return np.round(np.exp(model.predict(frame[FEATURES])), 2)


def december_frame(raw: pd.DataFrame, coords: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """The chart rows carry no coordinates, market_index or quote_signal.
    Coordinates come from the city lookup; the market features come from the
    same-day averages of validation.csv (inputs only, no labels), so the chart
    reflects the market each December day rather than a single frozen value."""
    df = raw.copy()
    for side in ("pickup", "delivery"):
        df[f"{side}_lat"] = df[side].map(coords["lat"])
        df[f"{side}_lon"] = df[side].map(coords["lon"])
    df["market_index"] = np.nan
    df["quote_signal"] = np.nan
    return add_features(clean(df, daily))


def save_figures(df: pd.DataFrame, outlier: pd.Series, residual: np.ndarray, validation: pd.DataFrame) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})

    # 1. Label noise: log residual vs out-of-fold prediction.
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(residual, bins=200, color="#064A56")
    ax.axvline(-0.4, color="#C0392B", ls="--", lw=1)
    ax.axvline(0.4, color="#C0392B", ls="--", lw=1)
    ax.set_yscale("log")
    ax.set_xlabel("log(posted_rate / out-of-fold prediction)")
    ax.set_ylabel("loads (log scale)")
    ax.set_title(f"Corrupted labels: {outlier.sum()} loads ({outlier.mean():.1%}) outside ±0.4", loc="left")
    fig.tight_layout()
    fig.savefig(FIGURES / "label_outliers.png")
    plt.close(fig)

    # 2. Calendar effect: weekly mean residual of a model without calendar features.
    no_cal = make_gbm([f for f in FEATURES if f not in ("quarter_index", "days_to_quarter_end")], max_iter=400, learning_rate=0.1)
    feats = [f for f in FEATURES if f not in ("quarter_index", "days_to_quarter_end")]
    keep = ~outlier
    no_cal.fit(df.loc[keep, feats], np.log(df.loc[keep, "posted_rate"]))
    r = np.log(df.loc[keep, "posted_rate"]) - no_cal.predict(df.loc[keep, feats])
    daily_r = r.groupby(df.loc[keep, "date"]).mean()
    daily_r.rename("residual").to_frame().to_csv(MODELS / "calendar_residual.csv")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(daily_r.index, daily_r.values * 100, color="#9DAFB3", lw=0.8, label="daily")
    ax.plot(daily_r.index, daily_r.rolling(7, center=True).mean() * 100, color="#064A56", lw=2, label="7-day mean")
    for q in ["2025-03-31", "2025-06-30", "2025-09-30"]:
        ax.axvline(pd.Timestamp(q), color="#C0392B", ls=":", lw=1)
    ax.set_ylabel("rate residual (%)")
    ax.set_title("Rates not explained by load + market features: quarter level and quarter-end ramp", loc="left", fontsize=10)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "calendar_residual.png")
    plt.close(fig)

    # 3. Market index over time, train vs validation inputs.
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(df.groupby("date").market_index.mean(), color="#064A56", label="train_test.csv")
    ax.plot(validation.groupby("date").market_index.mean(), color="#E67E22", label="validation.csv")
    ax.set_ylabel("daily mean market_index")
    ax.legend(frameon=False)
    ax.set_title("market_index is a daily market level", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / "market_index.png")
    plt.close(fig)


def main() -> None:
    train_raw = pd.read_csv(DATA / "train_test.csv")
    validation_raw = pd.read_csv(DATA / "validation.csv")
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    december_raw = pd.read_csv(DATA / "december_chart_inputs.csv")

    daily = daily_market_context(train_raw, validation_raw)
    coords = city_coordinates(train_raw, validation_raw)
    train = add_features(clean(train_raw, daily))
    validation = add_features(clean(validation_raw, daily))

    outlier, residual = flag_label_outliers(train)
    print(f"dropping {outlier.sum()} corrupted labels ({outlier.mean():.2%})")
    fit = train[~outlier]
    model = make_gbm(FEATURES)
    model.fit(fit[FEATURES], np.log(fit["posted_rate"]))
    MODELS.mkdir(exist_ok=True)
    with open(MODELS / "model.pkl", "wb") as fh:
        pickle.dump(model, fh)
    # Artifacts for the dashboard (app.py).
    pd.DataFrame({"load_id": train["load_id"], "is_outlier": outlier.values, "oof_log_residual": residual}).to_csv(
        MODELS / "outlier_flags.csv", index=False
    )

    # Final predictions, in template order.
    validation["predicted_rate"] = predict_rate(model, validation)
    out = template[["load_id"]].merge(validation[["load_id", "predicted_rate"]], on="load_id", how="left", validate="1:1")
    assert out["predicted_rate"].notna().all() and len(out) == 12_000
    out.to_csv(ROOT / "validation_predictions.csv", index=False)
    print(f"wrote validation_predictions.csv  (median {out.predicted_rate.median():.2f})")

    # December chart: keep the original 7 columns and order.
    december = december_frame(december_raw, coords, daily)
    filled = december_raw.copy()
    filled["predicted_rate"] = predict_rate(model, december)
    filled.to_csv(DATA / "december_chart_inputs.csv", index=False)
    print(filled[["date", "predicted_rate"]].to_string(index=False))

    save_figures(train, outlier, residual, validation)


if __name__ == "__main__":
    main()
