"""Data cleaning and feature engineering for freight rate prediction."""
from __future__ import annotations

import numpy as np
import pandas as pd

EARTH_RADIUS_MI = 3958.8
EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]

# Feature groups. Interaction constraints keep the calendar effects additive in
# log-space so the quarter-end ramp learned in Q1-Q3 transfers to Q4, where the
# training data only covers October.
LOAD_FEATURES = [
    "log_distance",
    "equipment_code",
    "weight",
    "market_index",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "haversine",
    "circuity",
    "bearing",
]
QUARTER_LEVEL_FEATURES = ["quarter_index"]
QUARTER_RAMP_FEATURES = ["days_to_quarter_end"]
FEATURES = LOAD_FEATURES + QUARTER_LEVEL_FEATURES + QUARTER_RAMP_FEATURES
CATEGORICAL = ["equipment_code"]

# Deliberately unused. Its correlation with distance flips between about -0.8 and
# +0.8 from month to month in training and is ~0 in Nov-Dec, so a model that uses
# it learns a relationship that does not exist where we predict. See validate.py.
EXCLUDED_FEATURE = "quote_signal"


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_MI * np.arcsin(np.sqrt(h))


def bearing(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    x = np.sin(lon2 - lon1) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(lon2 - lon1)
    return np.degrees(np.arctan2(x, y))


def city_coordinates(*frames: pd.DataFrame) -> pd.DataFrame:
    """City -> (lat, lon) lookup built from pickup and delivery columns."""
    parts = []
    for frame in frames:
        for side in ("pickup", "delivery"):
            part = frame[[side, f"{side}_lat", f"{side}_lon"]]
            part.columns = ["city", "lat", "lon"]
            parts.append(part)
    return pd.concat(parts).drop_duplicates("city").set_index("city")


def daily_market_context(*frames: pd.DataFrame) -> pd.DataFrame:
    """Per-date mean market_index.

    market_index is a daily market level (within-day std 0.025 vs 0.17 overall),
    so the same-day mean is a near-exact imputation for missing values and a
    sound way to supply it for the December chart rows, which lack it.
    """
    data = pd.concat([f[["date", "market_index"]] for f in frames])
    data["date"] = pd.to_datetime(data["date"])
    return data.groupby("date")[["market_index"]].mean()


def clean(frame: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """Fix the data-quality issues found in EDA. Works for train and inference."""
    df = frame.copy()
    df["date"] = pd.to_datetime(df["date"])

    # Negative weights are sign errors (magnitudes match the normal distribution).
    df["weight"] = df["weight"].abs()
    # Missing weights stay NaN: HistGradientBoosting routes them natively.

    # Missing market_index -> same-day market mean.
    day_mi = df["date"].map(daily["market_index"])
    df["market_index"] = df["market_index"].fillna(day_mi)
    df["market_index"] = df["market_index"].fillna(daily["market_index"].median())
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["log_distance"] = np.log(out["distance"])
    out["equipment_code"] = out["equipment"].map({e: i for i, e in enumerate(EQUIPMENT)}).astype(float)
    out["haversine"] = haversine(out.pickup_lat, out.pickup_lon, out.delivery_lat, out.delivery_lon)
    out["circuity"] = out["distance"] / out["haversine"].clip(lower=1.0)
    out["bearing"] = bearing(out.pickup_lat, out.pickup_lon, out.delivery_lat, out.delivery_lon)

    date = out["date"]
    out["quarter_index"] = date.dt.quarter.astype(float)
    quarter_end = date.dt.to_period("Q").dt.end_time.dt.normalize()
    out["days_to_quarter_end"] = (quarter_end - date).dt.days.astype(float)
    return out
