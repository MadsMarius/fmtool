"""Statistical process control for conveying times.

All charts are calibrated on the *frozen* baseline and evaluated causally:
the statistic at observation t uses only observations <= t. Observation-count
windows (e.g. 8 cycles) and calendar windows (e.g. 1 day) are both supported
because missing cycles make them differ.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

D2_MOVING_RANGE = 1.128  # d2 constant for subgroups of size 2
D4_MOVING_RANGE = 3.267  # D4 constant for subgroups of size 2


def modified_z(x: np.ndarray | pl.Series, median: float, mad_sigma: float) -> np.ndarray:
    """Robust z-score ``(x - median) / (1.4826 * MAD)`` (Iglewicz & Hoaglin)."""
    values = np.asarray(x, dtype=float)
    if not np.isfinite(mad_sigma) or mad_sigma <= 0:
        return np.full_like(values, np.nan)
    return (values - median) / mad_sigma


def iqr_outliers(x: np.ndarray, q1: float, q3: float, k: float) -> np.ndarray:
    """Boolean mask of values outside ``[q1 - k IQR, q3 + k IQR]``."""
    iqr = q3 - q1
    return (x < q1 - k * iqr) | (x > q3 + k * iqr)


@dataclass(frozen=True)
class IMRLimits:
    """Individuals and moving-range chart limits."""

    center: float
    sigma: float
    ucl: float
    lcl: float
    mr_bar: float
    mr_ucl: float


def imr_limits(baseline_values: np.ndarray) -> IMRLimits:
    """Shewhart I-MR limits from baseline values (sigma = MR-bar / d2).

    Raises:
        ValueError: With fewer than 2 baseline values.
    """
    x = np.asarray(baseline_values, dtype=float)
    if x.size < 2:
        raise ValueError("I-MR limits need at least two baseline values.")
    mr_bar = float(np.mean(np.abs(np.diff(x))))
    sigma = mr_bar / D2_MOVING_RANGE
    center = float(x.mean())
    return IMRLimits(center, sigma, center + 3 * sigma, center - 3 * sigma, mr_bar, D4_MOVING_RANGE * mr_bar)


def ewma_chart(
    x: np.ndarray, target: float, sigma: float, lam: float, width: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """EWMA statistic with exact time-varying control limits.

    ``z_t = lam x_t + (1 - lam) z_{t-1}``, ``z_0 = target``; limits
    ``target +/- L sigma sqrt(lam / (2 - lam) (1 - (1 - lam)^(2t)))``.

    Returns:
        (ewma, upper limit, lower limit) arrays.
    """
    values = np.asarray(x, dtype=float)
    z = np.empty_like(values)
    previous = target
    for index, value in enumerate(values):
        previous = lam * value + (1 - lam) * previous
        z[index] = previous
    t = np.arange(1, values.size + 1)
    half_width = width * sigma * np.sqrt(lam / (2 - lam) * (1 - (1 - lam) ** (2 * t)))
    return z, target + half_width, target - half_width


def cusum_chart(x: np.ndarray, target: float, sigma: float, k: float, h: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Tabular two-sided CUSUM in sigma units (reset-free).

    ``C+_t = max(0, C+_{t-1} + (x_t - target)/sigma - k)`` and the mirrored C-.

    Returns:
        (C+ array, C- array, decision interval h).
    """
    standardized = (np.asarray(x, dtype=float) - target) / sigma
    upper = np.empty_like(standardized)
    lower = np.empty_like(standardized)
    cu = cl = 0.0
    for index, value in enumerate(standardized):
        cu = max(0.0, cu + value - k)
        cl = max(0.0, cl - value - k)
        upper[index], lower[index] = cu, cl
    return upper, lower, h


def binary_segmentation(
    x: np.ndarray, sigma: float, min_segment: int, penalty_factor: float, max_changes: int = 5
) -> list[int]:
    """Detect mean shifts by binary segmentation with a BIC-type penalty.

    A split is accepted when the reduction in the sum of squared errors exceeds
    ``penalty_factor * sigma^2 * log(n)``. ``sigma`` should come from the
    baseline (robust) so the penalty does not shrink as variance grows.

    Args:
        x: Series in time order.
        sigma: Noise standard deviation.
        min_segment: Minimum observations per segment.
        penalty_factor: Penalty multiplier (higher = fewer change points).
        max_changes: Maximum number of change points.

    Returns:
        Sorted list of change indices (first index of each new segment).
    """
    values = np.asarray(x, dtype=float)
    n = values.size
    penalty = penalty_factor * sigma**2 * np.log(max(n, 2))
    segments = [(0, n)]
    changes: list[int] = []
    while len(changes) < max_changes:
        best = None
        for start, end in segments:
            segment = values[start:end]
            m = segment.size
            if m < 2 * min_segment:
                continue
            cums = np.cumsum(segment)
            total = cums[-1]
            sse_full = float(np.sum((segment - segment.mean()) ** 2))
            ks = np.arange(min_segment, m - min_segment + 1)
            left_sum = cums[ks - 1]
            right_sum = total - left_sum
            sq = np.cumsum(segment**2)
            left_sse = sq[ks - 1] - left_sum**2 / ks
            right_sse = (sq[-1] - sq[ks - 1]) - right_sum**2 / (m - ks)
            gains = sse_full - (left_sse + right_sse)
            best_k = int(np.argmax(gains))
            gain = float(gains[best_k])
            if gain > penalty and (best is None or gain > best[0]):
                best = (gain, start, end, start + int(ks[best_k]))
        if best is None:
            break
        _, start, end, split = best
        segments.remove((start, end))
        segments.extend([(start, split), (split, end)])
        changes.append(split)
    return sorted(changes)


def monitor_series(
    frame: pl.DataFrame,
    value_column: str,
    time_column: str,
    center: float,
    sigma_robust: float,
    baseline_values: np.ndarray,
    params: dict[str, object],
) -> pl.DataFrame:
    """Compute every monitoring statistic for one chronological series.

    Args:
        frame: Rows in chronological order (one per observation).
        value_column: Monitored value (e.g. ``total_conveying_min``).
        time_column: Datetime column for calendar windows.
        center: Baseline median.
        sigma_robust: Baseline MAD-based sigma.
        baseline_values: Baseline observations (for I-MR and IQR limits).
        params: The ``[spc]`` configuration section.

    Returns:
        ``frame`` plus robust z, IQR flag, I-MR limits and flags, EWMA, CUSUM,
        and rolling medians per observation-count and calendar window.
    """
    ordered = frame.sort(time_column)
    x = ordered.get_column(value_column).to_numpy().astype(float)
    imr = imr_limits(baseline_values)
    q1, q3 = np.percentile(baseline_values, [25, 75])
    lam = float(params["ewma_lambda"])
    ewma, ewma_ucl, ewma_lcl = ewma_chart(x, center, sigma_robust, lam, float(params["ewma_L"]))
    c_up, c_low, h = cusum_chart(x, center, sigma_robust, float(params["cusum_k"]), float(params["cusum_h"]))
    moving_range = np.concatenate([[np.nan], np.abs(np.diff(x))])
    out = ordered.with_columns(
        pl.Series("robust_z", modified_z(x, center, sigma_robust)),
        pl.Series("iqr_outlier", iqr_outliers(x, q1, q3, float(params["iqr_k"]))),
        pl.Series("moving_range", moving_range),
        pl.lit(imr.center).alias("imr_center"),
        pl.lit(imr.ucl).alias("imr_ucl"),
        pl.lit(imr.lcl).alias("imr_lcl"),
        pl.lit(imr.mr_ucl).alias("mr_ucl"),
        pl.Series("ewma", ewma),
        pl.Series("ewma_ucl", ewma_ucl),
        pl.Series("ewma_lcl", ewma_lcl),
        pl.Series("cusum_upper", c_up),
        pl.Series("cusum_lower", c_low),
        pl.lit(h).alias("cusum_h"),
    ).with_columns(
        (pl.col("robust_z") > float(params["robust_z_threshold"])).alias("signal_robust_z_up"),
        (pl.col("robust_z") < -float(params["robust_z_threshold"])).alias("signal_robust_z_down"),
        (pl.col(value_column) > pl.col("imr_ucl")).alias("signal_imr_up"),
        (pl.col(value_column) < pl.col("imr_lcl")).alias("signal_imr_down"),
        (pl.col("moving_range") > pl.col("mr_ucl")).fill_null(False).alias("signal_mr"),
        (pl.col("ewma") > pl.col("ewma_ucl")).alias("signal_ewma_up"),
        (pl.col("ewma") < pl.col("ewma_lcl")).alias("signal_ewma_down"),
        (pl.col("cusum_upper") > pl.col("cusum_h")).alias("signal_cusum_up"),
        (pl.col("cusum_lower") > pl.col("cusum_h")).alias("signal_cusum_down"),
    )
    for window in params["monitoring_windows_cycles"]:
        size = int(window)
        min_obs = max(2, size // 2)
        out = out.with_columns(
            pl.col(value_column).rolling_median(window_size=size, min_samples=min_obs).alias(f"rolling_median_{size}c"),
            pl.col(value_column)
            .rolling_quantile(quantile=0.25, window_size=size, min_samples=min_obs)
            .alias(f"rolling_q25_{size}c"),
            pl.col(value_column)
            .rolling_quantile(quantile=0.75, window_size=size, min_samples=min_obs)
            .alias(f"rolling_q75_{size}c"),
        )
    for period in params["monitoring_windows_calendar"]:
        span = str(period)
        out = out.with_columns(
            pl.col(value_column).rolling_median_by(time_column, window_size=span).alias(f"rolling_median_{span}"),
            pl.col(value_column).rolling_mean_by(time_column, window_size=span).alias(f"rolling_mean_{span}"),
            pl.col(value_column)
            .is_not_null()
            .cast(pl.Float64)
            .rolling_sum_by(time_column, window_size=span)
            .alias(f"n_obs_{span}"),
        )
    return out


def alarm_episodes(signal: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous runs of True in a boolean array as (start, end_inclusive) indices."""
    flags = np.asarray(signal, dtype=bool)
    if flags.size == 0:
        return []
    padded = np.concatenate([[False], flags, [False]])
    edges = np.flatnonzero(np.diff(padded.astype(int)))
    return [(int(s), int(e) - 1) for s, e in zip(edges[::2], edges[1::2], strict=True)]
