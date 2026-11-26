"""Degradation rate estimation with uncertainty.

Rates are estimated on comparable cycles only, against *elapsed calendar
time* (days), so missing cycles leave genuine gaps rather than being
interpolated. Three estimators are compared:

* OLS with Newey-West (HAC) standard errors - serial-correlation robust CI.
* Theil-Sen - median of pairwise slopes, robust to outlying cycles.
* Huber M-estimation (statsmodels RLM) - downweights large residuals.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import statsmodels.api as sm
from scipy import stats


def fit_linear_trends(x_days: np.ndarray, y: np.ndarray, hac_maxlags: int, confidence: float = 0.95) -> pl.DataFrame:
    """Fit OLS-HAC, Theil-Sen and Huber slopes of ``y`` against days.

    Args:
        x_days: Elapsed days (calendar time) of each observation.
        y: Observed values (same unit as the reported slope per day).
        hac_maxlags: Lags for Newey-West.
        confidence: Confidence level of the intervals.

    Returns:
        One row per method: slope per day, CI bounds, intercept, p-value
        (OLS-HAC and Huber only).
    """
    x = np.asarray(x_days, dtype=float)
    yy = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(yy)
    x, yy = x[mask], yy[mask]
    alpha = 1 - confidence
    design = sm.add_constant(x)
    ols = sm.OLS(yy, design).fit(cov_type="HAC", cov_kwds={"maxlags": max(0, min(hac_maxlags, x.size // 4))})
    ols_ci = ols.conf_int(alpha=alpha)[1]
    ts = stats.theilslopes(yy, x, alpha=confidence)
    huber = sm.RLM(yy, design, M=sm.robust.norms.HuberT()).fit()
    huber_ci = huber.conf_int(alpha=alpha)[1]
    return pl.DataFrame(
        [
            {
                "method": "OLS (HAC errors)",
                "slope_per_day": float(ols.params[1]),
                "ci_low": float(ols_ci[0]),
                "ci_high": float(ols_ci[1]),
                "intercept": float(ols.params[0]),
                "p_value": float(ols.pvalues[1]),
                "n": int(x.size),
            },
            {
                "method": "Theil-Sen",
                "slope_per_day": float(ts.slope),
                "ci_low": float(ts.low_slope),
                "ci_high": float(ts.high_slope),
                "intercept": float(ts.intercept),
                "p_value": float("nan"),
                "n": int(x.size),
            },
            {
                "method": "Huber RLM",
                "slope_per_day": float(huber.params[1]),
                "ci_low": float(huber_ci[0]),
                "ci_high": float(huber_ci[1]),
                "intercept": float(huber.params[0]),
                "p_value": float(huber.pvalues[1]),
                "n": int(x.size),
            },
        ]
    )


def express_rates(trends: pl.DataFrame, reference_level_min: float, cycles_per_day: float) -> pl.DataFrame:
    """Express a slope in minutes/day in all requested units.

    Args:
        trends: Output of :func:`fit_linear_trends` for the total in minutes.
        reference_level_min: Baseline median total (for % per week).
        cycles_per_day: Observed comparable cycles per day (for per-cycle rate).

    Returns:
        ``trends`` with seconds per cycle per day, minutes per cycle per week,
        percent per week and seconds per completed cycle (each with CI).
    """
    exprs = []
    for column in ("slope_per_day", "ci_low", "ci_high"):
        suffix = "" if column == "slope_per_day" else column.removeprefix("ci")
        exprs += [
            (pl.col(column) * 60).alias(f"s_per_cycle_per_day{suffix}"),
            (pl.col(column) * 7).alias(f"min_per_cycle_per_week{suffix}"),
            (pl.col(column) * 7 / reference_level_min * 100).alias(f"pct_per_week{suffix}"),
            (pl.col(column) * 60 / cycles_per_day).alias(f"s_per_completed_cycle{suffix}"),
        ]
    return trends.with_columns(exprs)


def compare_nonlinear(x_days: np.ndarray, y: np.ndarray) -> pl.DataFrame:
    """Compare constant, linear and quadratic trends by AIC / BIC.

    A lower AIC by more than ~4 is conventionally regarded as meaningful
    support; with few cycles the quadratic term is easily overfitted.
    """
    x = np.asarray(x_days, dtype=float)
    yy = np.asarray(y, dtype=float)
    rows = []
    for name, design in (
        ("constant", np.ones((x.size, 1))),
        ("linear", sm.add_constant(x)),
        ("quadratic", np.column_stack([np.ones_like(x), x, x**2])),
    ):
        fit = sm.OLS(yy, design).fit()
        rows.append({"model": name, "aic": float(fit.aic), "bic": float(fit.bic), "r2": float(fit.rsquared)})
    frame = pl.DataFrame(rows)
    return frame.with_columns((pl.col("aic") - pl.col("aic").min()).alias("delta_aic"))


def rolling_slope(frame: pl.DataFrame, x_column: str, y_column: str, window: int) -> pl.DataFrame:
    """Rolling OLS slope over the last ``window`` observations (vectorized).

    Uses rolling means of x, y, xy and x^2: slope = cov(x, y) / var(x).
    """
    min_obs = max(3, window // 2)
    roll = {
        "mx": pl.col(x_column).rolling_mean(window, min_samples=min_obs),
        "my": pl.col(y_column).rolling_mean(window, min_samples=min_obs),
        "mxy": (pl.col(x_column) * pl.col(y_column)).rolling_mean(window, min_samples=min_obs),
        "mxx": (pl.col(x_column) ** 2).rolling_mean(window, min_samples=min_obs),
    }
    return (
        frame.with_columns([expr.alias(f"_{name}") for name, expr in roll.items()])
        .with_columns(
            ((pl.col("_mxy") - pl.col("_mx") * pl.col("_my")) / (pl.col("_mxx") - pl.col("_mx") ** 2)).alias(
                f"rolling_slope_{window}"
            )
        )
        .drop("_mx", "_my", "_mxy", "_mxx")
    )


def pot_trends(events: pl.DataFrame, x_column: str, y_column: str, group_column: str = "pot_id") -> pl.DataFrame:
    """Theil-Sen slope (with 95 % CI) of ``y`` vs ``x`` for every group.

    Loops over groups (15 pots), not rows; each fit is vectorized.
    """
    rows = []
    for (key,), group in events.group_by(group_column):
        x = group.get_column(x_column).to_numpy().astype(float)
        y = group.get_column(y_column).to_numpy().astype(float)
        if x.size < 5:
            continue
        fit = stats.theilslopes(y, x, alpha=0.95)
        rows.append(
            {
                group_column: key,
                "n": int(x.size),
                "slope_per_day": float(fit.slope),
                "ci_low": float(fit.low_slope),
                "ci_high": float(fit.high_slope),
                "ci_excludes_zero": bool(fit.low_slope > 0 or fit.high_slope < 0),
            }
        )
    return pl.DataFrame(rows).sort(group_column)


def classify_pattern(
    trends: pl.DataFrame,
    change_points: list[int],
    step_sizes: list[float],
    sigma: float,
    delta_aic_quadratic: float,
    abnormal_share: float,
) -> dict[str, object]:
    """Transparent rule-based description of the deterioration pattern.

    Rules (all evidence is returned so the classification can be audited):

    * ``sudden``       - a change point with a step >= 1 sigma.
    * ``gradual``      - OLS-HAC slope CI excludes zero.
    * ``nonlinear``    - quadratic model better than linear by > 4 AIC.
    * ``intermittent`` - > 10 % abnormal cycles without a level shift or trend.
    * ``stable``       - none of the above.

    Returns:
        Dict with the list of matched patterns and the evidence.
    """
    ols = trends.filter(pl.col("method") == "OLS (HAC errors)").row(0, named=True)
    significant_trend = ols["ci_low"] > 0 or ols["ci_high"] < 0
    large_steps = [s for s in step_sizes if abs(s) >= sigma]
    patterns = []
    if large_steps:
        patterns.append("sudden")
    if significant_trend:
        patterns.append("gradual")
    if delta_aic_quadratic > 4:
        patterns.append("nonlinear")
    if not patterns and abnormal_share > 0.10:
        patterns.append("intermittent")
    if not patterns:
        patterns.append("stable")
    return {
        "patterns": patterns,
        "ols_slope_per_day": ols["slope_per_day"],
        "ols_ci": (ols["ci_low"], ols["ci_high"]),
        "change_points": change_points,
        "step_sizes": step_sizes,
        "sigma": sigma,
        "quadratic_aic_improvement": delta_aic_quadratic,
        "abnormal_share": abnormal_share,
    }
