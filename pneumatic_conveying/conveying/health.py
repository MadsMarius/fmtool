"""Interpretable conveying line health index.

Health = 100 x (1 - sum_i w_i s_i), where every component stress s_i is in
[0, 1] and computed causally from the frozen baseline:

* level       - rolling median total above baseline median, in robust sigmas.
* ewma        - EWMA position between the centre line and its upper limit.
* pots        - share of pots whose rolling median exceeds their baseline P90.
* abnormal    - share of abnormal conveyings (|robust z| > threshold).
* variability - rolling MAD of the total relative to the baseline MAD.
* incomplete  - share of incomplete or missing scheduled cycles.

Weights and scales are configuration, not fitted values. Without verified
maintenance or failure labels the index cannot be validated against outcomes;
it is a transparent summary, not a calibrated probability.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from conveying.baseline import FrozenBaseline


def _clip01(expr: pl.Expr) -> pl.Expr:
    """Clip an expression into [0, 1]."""
    return expr.clip(lower_bound=0.0, upper_bound=1.0)


def health_index(
    monitored: pl.DataFrame,
    pot_matrix: pl.DataFrame,
    all_cycles: pl.DataFrame,
    baseline: FrozenBaseline,
    params: dict[str, float],
    abnormal_z: float,
) -> pl.DataFrame:
    """Compute the health index and its components per comparable cycle.

    Args:
        monitored: Output of :func:`spc.monitor_series` on comparable cycles
            (needs ``scheduled_start``, ``total_conveying_min``, ``ewma``,
            ``ewma_ucl``).
        pot_matrix: Comparable cycles x pots matrix (seconds).
        all_cycles: Full cycle table (for completeness, incl. missing cycles).
        baseline: Frozen baseline.
        params: ``[health_index]`` configuration.
        abnormal_z: Robust z threshold for abnormal conveyings.

    Returns:
        Frame with ``scheduled_start``, the six stresses, the weighted
        contributions and ``health_index`` (0-100, 100 = baseline-like).
    """
    window = int(params["rolling_window_cycles"])
    pots = [p for p in baseline.pots if p in pot_matrix.columns]
    total = baseline.total
    rolling_pot = (
        pot_matrix.select(
            "scheduled_start",
            *[
                (
                    pl.col(p).rolling_median(window_size=window, min_samples=max(2, window // 2))
                    > baseline.pots[p]["p90"]
                )
                .cast(pl.Float64)
                .alias(f"_hi_{p}")
                for p in pots
            ],
            *[
                (((pl.col(p) - baseline.pots[p]["median"]) / baseline.pots[p]["mad_sigma"]).abs() > abnormal_z)
                .cast(pl.Float64)
                .alias(f"_ab_{p}")
                for p in pots
            ],
        )
        .with_columns(
            pl.mean_horizontal([f"_hi_{p}" for p in pots]).alias("stress_pots"),
            pl.mean_horizontal([f"_ab_{p}" for p in pots])
            .rolling_mean(window_size=window, min_samples=1)
            .alias("stress_abnormal"),
        )
        .select("scheduled_start", "stress_pots", "stress_abnormal")
    )

    observable = (
        all_cycles.filter(pl.col("fully_observable"))
        .sort("scheduled_start")
        .with_columns(
            (~pl.col("is_complete"))
            .cast(pl.Float64)
            .rolling_mean(window_size=window, min_samples=1)
            .alias("stress_incomplete")
        )
        .select("scheduled_start", "stress_incomplete")
    )

    level_full = float(params["level_full_stress_sigmas"])
    var_full = float(params["variability_full_stress_ratio"])
    rolling_mad = (
        (pl.col("total_conveying_min") - pl.col("total_conveying_min").rolling_median(window, min_samples=3))
        .abs()
        .rolling_median(window, min_samples=3)
    )
    frame = monitored.sort("scheduled_start").with_columns(
        _clip01(
            (pl.col("total_conveying_min").rolling_median(window, min_samples=2) - total["median"])
            / (total["mad_sigma"] * level_full)
        ).alias("stress_level"),
        _clip01((pl.col("ewma") - total["median"]) / (pl.col("ewma_ucl") - total["median"])).alias("stress_ewma"),
        _clip01((rolling_mad / total["mad"] - 1.0) / (var_full - 1.0)).fill_null(0.0).alias("stress_variability"),
    )
    frame = frame.join(rolling_pot, on="scheduled_start", how="left").join(observable, on="scheduled_start", how="left")
    weights = {
        "level": float(params["w_level"]),
        "ewma": float(params["w_ewma"]),
        "pots": float(params["w_pots"]),
        "abnormal": float(params["w_abnormal"]),
        "variability": float(params["w_variability"]),
        "incomplete": float(params["w_incomplete"]),
    }
    weight_sum = sum(weights.values())
    contributions = [
        (pl.col(f"stress_{name}").fill_null(0.0) * weight / weight_sum * 100).alias(f"penalty_{name}")
        for name, weight in weights.items()
    ]
    frame = frame.with_columns(contributions).with_columns(
        (100 - pl.sum_horizontal([f"penalty_{n}" for n in weights])).alias("health_index")
    )
    keep = ["scheduled_start", "total_conveying_min", "health_index"]
    keep += [f"stress_{n}" for n in weights] + [f"penalty_{n}" for n in weights]
    return frame.select(keep)


def health_band(value: float) -> str:
    """Qualitative band for a health index value (configurable cut-offs documented in the notebook)."""
    if not np.isfinite(value):
        return "unknown"
    if value >= 80:
        return "normal"
    if value >= 60:
        return "watch"
    return "investigate"
