"""Model definition, label-noise filtering and metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer

from .features import (
    CATEGORICAL,
    EXCLUDED_FEATURE,
    FEATURES,
    LOAD_FEATURES,
    QUARTER_LEVEL_FEATURES,
    QUARTER_RAMP_FEATURES,
)

SEED = 42
# Corrupted labels sit at ~0.15-0.45x or ~1.8-5x the expected rate, with an
# empty gap in between, so any threshold in ~0.3-0.55 log units separates them.
OUTLIER_LOG_THRESHOLD = 0.4


def make_gbm(features: list[str] = FEATURES, constrained: bool = True, **overrides) -> HistGradientBoostingRegressor:
    params = dict(
        loss="squared_error",
        learning_rate=0.05,
        max_iter=1500,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=SEED,
    )
    params.update(overrides)
    groups = None
    if constrained:
        groups = [
            [features.index(f) for f in group if f in features]
            for group in (LOAD_FEATURES + [EXCLUDED_FEATURE], QUARTER_LEVEL_FEATURES, QUARTER_RAMP_FEATURES)
        ]
        groups = [g for g in groups if g]
    return HistGradientBoostingRegressor(
        categorical_features=[f in CATEGORICAL for f in features],
        interaction_cst=groups,
        **params,
    )


def make_linear_baseline(features: list[str]):
    """Ridge on log-rate: the 'is the GBM worth it?' baseline."""
    numeric = [f for f in features if f not in CATEGORICAL]
    pre = ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), [f for f in features if f in CATEGORICAL]),
        ]
    )
    return make_pipeline(pre, Ridge(alpha=1.0))


def flag_label_outliers(df: pd.DataFrame, features: list[str] = FEATURES, n_splits: int = 5) -> pd.Series:
    """Out-of-fold residual check. Uses absolute-error loss so the corrupted
    rows do not pull the reference model toward themselves."""
    y = np.log(df["posted_rate"].to_numpy())
    oof = np.zeros(len(df))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    for train_idx, test_idx in kf.split(df):
        model = make_gbm(features, loss="absolute_error", max_iter=400, learning_rate=0.1)
        model.fit(df.iloc[train_idx][features], y[train_idx])
        oof[test_idx] = model.predict(df.iloc[test_idx][features])
    residual = y - oof
    return pd.Series(np.abs(residual) > OUTLIER_LOG_THRESHOLD, index=df.index, name="is_outlier"), residual


def metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    return {
        "n": int(len(y_true)),
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "MAPE_%": float(np.mean(np.abs(err) / y_true) * 100),
        "MedAPE_%": float(np.median(np.abs(err) / y_true) * 100),
        "R2": float(1 - np.sum(err**2) / np.sum((y_true - y_true.mean()) ** 2)),
        "bias_%": float(np.mean(err / y_true) * 100),
    }
