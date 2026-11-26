"""Predictive modelling with strict chronological validation.

Only *forecasting of the next comparable cycle total* (a measured quantity)
is attempted. Predicting pipe failures or remaining useful life requires
verified failure / maintenance labels; :func:`label_sufficiency` documents
whether they exist.

Leakage controls:

* every feature at row t is computed from rows < t (``shift(1)`` before any
  rolling window);
* chronological train / validation / test split, never shuffled;
* :func:`assert_no_lookahead` verifies empirically that perturbing future
  values does not change past features.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import polars as pl
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

from conveying.config import MaintenanceEvent

FEATURE_COLUMNS: tuple[str, ...] = (
    "lag_1",
    "lag_2",
    "lag_3",
    "roll_mean_8",
    "roll_median_8",
    "roll_std_8",
    "ewma_past",
    "hour_of_day",
    "days_since_start",
    "concurrency_lag_1",
)


def label_sufficiency(maintenance_events: list[MaintenanceEvent], line_id: str, cycles: pl.DataFrame) -> pl.DataFrame:
    """Tabulate which prediction targets have enough labels in the data.

    Returns:
        One row per candidate target with available labels and a decision.
    """
    starts = cycles.get_column("scheduled_start")
    in_data = [e for e in maintenance_events if e.line_id == line_id and starts.min() <= e.timestamp <= starts.max()]
    verified = [e for e in in_data if e.effectiveness_verified]
    comparable = int(cycles.get_column("is_comparable").sum())
    return pl.DataFrame(
        [
            {
                "target": "future cycle total conveying time",
                "labels_available": f"{comparable} measured comparable cycles",
                "decision": "attempt (forecasting a measured quantity)",
            },
            {
                "target": "probability of abnormal cycle",
                "labels_available": "derived from the baseline-relative threshold only",
                "decision": "attempt only if enough positives in each split",
            },
            {
                "target": "probability of confirmed pipe restriction",
                "labels_available": f"{len(verified)} verified restriction / maintenance events in data",
                "decision": "not possible - no verified restriction labels",
            },
            {
                "target": "time until maintenance threshold / RUL",
                "labels_available": f"{len(in_data)} maintenance events inside the data window",
                "decision": "not possible - no validated threshold crossings or maintenance cycles",
            },
        ]
    )


def build_forecast_features(series: pl.DataFrame, value_column: str, time_column: str) -> pl.DataFrame:
    """Lagged, strictly past-only features for one-step-ahead forecasting.

    Args:
        series: Comparable cycles in chronological order with ``value_column``,
            ``time_column`` and ``mean_concurrent_station_conveyings``.
        value_column: Target column.
        time_column: Datetime column.

    Returns:
        ``series`` plus :data:`FEATURE_COLUMNS` and ``target``; rows without a
        full feature history are kept with nulls (dropped at fit time).
    """
    past = pl.col(value_column).shift(1)
    return series.sort(time_column).with_columns(
        pl.col(value_column).alias("target"),
        past.alias("lag_1"),
        pl.col(value_column).shift(2).alias("lag_2"),
        pl.col(value_column).shift(3).alias("lag_3"),
        past.rolling_mean(8, min_samples=8).alias("roll_mean_8"),
        past.rolling_median(8, min_samples=8).alias("roll_median_8"),
        past.rolling_std(8, min_samples=8).alias("roll_std_8"),
        past.ewm_mean(alpha=0.2, adjust=False).alias("ewma_past"),
        pl.col(time_column).dt.hour().cast(pl.Float64).alias("hour_of_day"),
        ((pl.col(time_column) - pl.col(time_column).min()).dt.total_milliseconds() / 86_400_000).alias(
            "days_since_start"
        ),
        pl.col("mean_concurrent_station_conveyings").shift(1).alias("concurrency_lag_1"),
    )


def assert_no_lookahead(
    series: pl.DataFrame,
    builder: Callable[[pl.DataFrame], pl.DataFrame],
    value_column: str,
    feature_columns: tuple[str, ...],
    cut: int,
) -> None:
    """Verify that features up to row ``cut`` do not depend on rows >= cut.

    The values (and auxiliary numeric columns) of rows >= ``cut`` are replaced
    by large random numbers; features of rows < ``cut`` and the feature row
    ``cut`` itself (which may only use rows < cut) must be identical.

    Raises:
        AssertionError: If any past feature changes (look-ahead leakage).
    """
    original = builder(series)
    perturbed_series = (
        series.with_row_index("_i")
        .with_columns(
            pl.when(pl.col("_i") >= cut)
            .then(pl.col(value_column) * 0 + 1e6 * (pl.col("_i") + 1))
            .otherwise(pl.col(value_column))
            .alias(value_column),
            pl.when(pl.col("_i") >= cut)
            .then(pl.lit(9_999.0))
            .otherwise(pl.col("mean_concurrent_station_conveyings"))
            .alias("mean_concurrent_station_conveyings"),
        )
        .drop("_i")
    )
    perturbed = builder(perturbed_series)
    for column in feature_columns:
        before = original.get_column(column).head(cut + 1).to_numpy()
        after = perturbed.get_column(column).head(cut + 1).to_numpy()
        same = np.allclose(before, after, equal_nan=True)
        assert same, f"Feature {column!r} uses future information (look-ahead leakage)."


def chronological_split(
    frame: pl.DataFrame, train_fraction: float, validation_fraction: float
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Split rows in time order into train / validation / test (no shuffling)."""
    n = frame.height
    n_train = round(n * train_fraction)
    n_val = round(n * validation_fraction)
    return frame.slice(0, n_train), frame.slice(n_train, n_val), frame.slice(n_train + n_val)


def _metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """MAE, RMSE and bias of a prediction."""
    return {
        "mae": float(mean_absolute_error(y, pred)),
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "bias": float(np.mean(pred - y)),
    }


def _predict_all(split: pl.DataFrame, learners: dict[str, object], baseline_median: float) -> dict[str, np.ndarray]:
    """Predictions of every simple baseline and fitted learner for one split."""
    x = split.select(list(FEATURE_COLUMNS)).to_numpy()
    return {
        "baseline median (frozen)": np.full(split.height, baseline_median),
        "last value": split.get_column("lag_1").to_numpy(),
        "rolling median 8": split.get_column("roll_median_8").to_numpy(),
        "EWMA (alpha 0.2)": split.get_column("ewma_past").to_numpy(),
        **{name: model.predict(x) for name, model in learners.items()},
    }


def evaluate_forecasters(
    features: pl.DataFrame,
    train_fraction: float,
    validation_fraction: float,
    baseline_median: float,
    seed: int,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Fit simple baselines and ML regressors; evaluate on validation and test.

    Models: frozen-baseline median, last value, rolling median of 8, EWMA,
    linear regression, random forest, gradient boosting. Learners are fitted
    on train only; validation is used for model comparison and for a
    split-conformal 90 % interval (90th percentile of absolute validation
    errors); the test split is evaluated once.

    Returns:
        (metrics per model and split, test predictions with 90 % intervals).
    """
    usable = features.drop_nulls(list(FEATURE_COLUMNS))
    train, val, test = chronological_split(usable, train_fraction, validation_fraction)
    learners: dict[str, object] = {
        "linear regression": LinearRegression(),
        "random forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=seed),
        "gradient boosting": GradientBoostingRegressor(
            n_estimators=150, max_depth=2, learning_rate=0.05, random_state=seed
        ),
    }
    x_train = train.select(list(FEATURE_COLUMNS)).to_numpy()
    for model in learners.values():
        model.fit(x_train, train.get_column("target").to_numpy())
    val_pred = _predict_all(val, learners, baseline_median)
    test_pred = _predict_all(test, learners, baseline_median)
    y_val, y_test = val.get_column("target").to_numpy(), test.get_column("target").to_numpy()
    rows = []
    predictions = test.select("scheduled_start", "target")
    for name in val_pred:
        rows.append({"model": name, "split": "validation", "n": int(y_val.size), **_metrics(y_val, val_pred[name])})
        rows.append({"model": name, "split": "test", "n": int(y_test.size), **_metrics(y_test, test_pred[name])})
        half_width = float(np.quantile(np.abs(y_val - val_pred[name]), 0.9))
        predictions = predictions.with_columns(
            pl.Series(f"pred::{name}", test_pred[name]),
            pl.Series(f"lo90::{name}", test_pred[name] - half_width),
            pl.Series(f"hi90::{name}", test_pred[name] + half_width),
        )
    reference = pl.col("mae").filter(pl.col("model") == "baseline median (frozen)").first().over("split")
    metrics = pl.DataFrame(rows).with_columns((pl.col("mae") / reference).alias("mae_relative_to_frozen_median"))
    return metrics, predictions


def classification_feasibility(
    features: pl.DataFrame,
    threshold: float,
    train_fraction: float,
    validation_fraction: float,
    min_positive: int,
) -> dict[str, object]:
    """Check whether an 'abnormal next cycle' classifier can be trained/tested.

    The label is ``target > threshold`` (e.g. baseline P95). The task is only
    feasible when every chronological split contains ``min_positive`` positives.
    """
    usable = features.drop_nulls(list(FEATURE_COLUMNS)).with_columns((pl.col("target") > threshold).alias("label"))
    train, val, test = chronological_split(usable, train_fraction, validation_fraction)
    parts = {"train": train, "validation": val, "test": test}
    counts = {name: int(part.get_column("label").sum()) for name, part in parts.items()}
    return {
        "threshold": threshold,
        "positives": counts,
        "sizes": {name: part.height for name, part in parts.items()},
        "feasible": all(v >= min_positive for v in counts.values()),
    }
