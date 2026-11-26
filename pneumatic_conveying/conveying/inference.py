"""Statistical comparison of two samples with dependence-aware uncertainty.

Consecutive conveying cycles are serially correlated, which makes the classic
independent-sample tests (Welch, Mann-Whitney) anti-conservative. They are
reported as exploratory and complemented by:

* lag-1 autocorrelation and the implied effective sample size,
* a moving-block bootstrap confidence interval of the difference,
* a HAC (Newey-West) regression test of the mean difference.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import acf


def hedges_g(a: np.ndarray, b: np.ndarray) -> float:
    """Bias-corrected standardized mean difference (b - a) / pooled SD."""
    n1, n2 = a.size, b.size
    if n1 < 2 or n2 < 2:
        return float("nan")
    pooled = math.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
    if pooled == 0:
        return float("nan")
    correction = 1 - 3 / (4 * (n1 + n2) - 9)
    return float((b.mean() - a.mean()) / pooled * correction)


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Cliff's delta: P(b > a) - P(b < a), a robust ordinal effect size in [-1, 1]."""
    if a.size == 0 or b.size == 0:
        return float("nan")
    diff = b[:, None] - a[None, :]
    return float((np.sign(diff)).mean())


def lag1_autocorrelation(x: np.ndarray) -> float:
    """Sample lag-1 autocorrelation (NaN for fewer than 3 values)."""
    if x.size < 3 or np.std(x) == 0:
        return float("nan")
    return float(acf(x, nlags=1, fft=False)[1])


def effective_sample_size(x: np.ndarray) -> float:
    """AR(1) effective sample size n (1 - r1) / (1 + r1), bounded to [1, n]."""
    r1 = lag1_autocorrelation(x)
    if not np.isfinite(r1):
        return float(x.size)
    return float(np.clip(x.size * (1 - r1) / (1 + r1), 1, x.size))


def _block_resample(x: np.ndarray, block: int, rng: np.random.Generator, n_boot: int) -> np.ndarray:
    """Moving-block bootstrap resamples of ``x`` (shape n_boot x n)."""
    n = x.size
    block = max(1, min(block, n))
    n_blocks = math.ceil(n / block)
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    index = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n]
    return x[index]


def bootstrap_ci_difference(
    a: np.ndarray,
    b: np.ndarray,
    statistic: str,
    n_boot: int,
    confidence: float,
    rng: np.random.Generator,
    block_length: int | None = None,
) -> tuple[float, float]:
    """Percentile bootstrap CI of ``stat(b) - stat(a)``.

    Args:
        a, b: Samples in chronological order.
        statistic: ``"mean"`` or ``"median"``.
        n_boot: Number of resamples.
        confidence: Confidence level, e.g. 0.95.
        rng: Random generator (reproducibility).
        block_length: ``None`` for the iid bootstrap, otherwise the block length of
            a moving-block bootstrap applied to each sample separately.

    Returns:
        (lower, upper) confidence bounds.
    """
    func = np.mean if statistic == "mean" else np.median
    if block_length is None:
        ra = a[rng.integers(0, a.size, size=(n_boot, a.size))]
        rb = b[rng.integers(0, b.size, size=(n_boot, b.size))]
    else:
        ra = _block_resample(a, block_length, rng, n_boot)
        rb = _block_resample(b, block_length, rng, n_boot)
    diffs = func(rb, axis=1) - func(ra, axis=1)
    alpha = (1 - confidence) / 2
    return float(np.quantile(diffs, alpha)), float(np.quantile(diffs, 1 - alpha))


def hac_mean_difference(a: np.ndarray, b: np.ndarray, maxlags: int) -> dict[str, float]:
    """OLS of value on a group indicator with Newey-West (HAC) standard errors.

    The samples are concatenated in time order (a then b), so the HAC errors
    account for serial correlation across the series.

    Returns:
        Dict with ``diff``, ``se``, ``t`` and ``p`` (two-sided).
    """
    y = np.concatenate([a, b])
    x = sm.add_constant(np.concatenate([np.zeros(a.size), np.ones(b.size)]))
    lags = max(0, min(maxlags, y.size // 4))
    fit = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {
        "diff": float(fit.params[1]),
        "se": float(fit.bse[1]),
        "t": float(fit.tvalues[1]),
        "p": float(fit.pvalues[1]),
    }


def compare_two_samples(
    a: np.ndarray,
    b: np.ndarray,
    label_a: str,
    label_b: str,
    rng: np.random.Generator,
    n_boot: int = 10_000,
    confidence: float = 0.95,
    block_length: int | str = "auto",
    hac_maxlags: int = 8,
) -> dict[str, object]:
    """Full two-sample comparison report (b relative to a).

    Includes descriptive statistics, assumption checks (Shapiro-Wilk, Levene,
    lag-1 autocorrelation, Ljung-Box), Welch t-test, Mann-Whitney U, Hedges g,
    Cliff's delta, iid and block-bootstrap CIs of the mean and median
    difference and a HAC regression test.

    Args:
        a, b: Samples in chronological order (e.g. baseline and later cycles).
        label_a, label_b: Names of the two groups.
        rng: Random generator.
        n_boot: Bootstrap resamples.
        confidence: Confidence level.
        block_length: Block length or ``"auto"`` (``ceil(n ** (1/3))``).
        hac_maxlags: Max lags for the Newey-West estimator.

    Returns:
        Flat dict suitable for a results table.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if a.size < 3 or b.size < 3:
        return {"group_a": label_a, "group_b": label_b, "n_a": a.size, "n_b": b.size, "note": "too few observations"}
    block = max(2, math.ceil(min(a.size, b.size) ** (1 / 3))) if block_length == "auto" else int(block_length)
    welch = stats.ttest_ind(b, a, equal_var=False)
    mwu = stats.mannwhitneyu(b, a, alternative="two-sided")
    combined = np.concatenate([a, b])
    lb_lags = max(1, min(10, combined.size // 5))
    ljung = acorr_ljungbox(combined - np.where(np.arange(combined.size) < a.size, a.mean(), b.mean()), lags=[lb_lags])
    ci_mean_iid = bootstrap_ci_difference(a, b, "mean", n_boot, confidence, rng)
    ci_med_iid = bootstrap_ci_difference(a, b, "median", n_boot, confidence, rng)
    ci_mean_block = bootstrap_ci_difference(a, b, "mean", n_boot, confidence, rng, block)
    ci_med_block = bootstrap_ci_difference(a, b, "median", n_boot, confidence, rng, block)
    hac = hac_mean_difference(a, b, hac_maxlags)
    return {
        "group_a": label_a,
        "group_b": label_b,
        "n_a": int(a.size),
        "n_b": int(b.size),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "median_a": float(np.median(a)),
        "median_b": float(np.median(b)),
        "mean_diff": float(b.mean() - a.mean()),
        "median_diff": float(np.median(b) - np.median(a)),
        "pct_change_median": float(100 * (np.median(b) - np.median(a)) / np.median(a)),
        "shapiro_p_a": float(stats.shapiro(a).pvalue),
        "shapiro_p_b": float(stats.shapiro(b).pvalue),
        "levene_p": float(stats.levene(a, b).pvalue),
        "lag1_acf_a": lag1_autocorrelation(a),
        "lag1_acf_b": lag1_autocorrelation(b),
        "n_eff_a": effective_sample_size(a),
        "n_eff_b": effective_sample_size(b),
        "ljung_box_p_residuals": float(ljung["lb_pvalue"].iloc[0]),
        "welch_t": float(welch.statistic),
        "welch_p": float(welch.pvalue),
        "mwu_U": float(mwu.statistic),
        "mwu_p": float(mwu.pvalue),
        "hedges_g": hedges_g(a, b),
        "cliffs_delta": cliffs_delta(a, b),
        "ci_mean_diff_iid": ci_mean_iid,
        "ci_median_diff_iid": ci_med_iid,
        "block_length": block,
        "ci_mean_diff_block": ci_mean_block,
        "ci_median_diff_block": ci_med_block,
        "hac_diff": hac["diff"],
        "hac_se": hac["se"],
        "hac_p": hac["p"],
        "note": "",
    }


def comparison_table(results: list[dict[str, object]]) -> pl.DataFrame:
    """Turn comparison dicts into a frame, expanding CI tuples into columns."""
    rows = []
    for result in results:
        row = {}
        for key, value in result.items():
            if isinstance(value, tuple):
                row[f"{key}_low"], row[f"{key}_high"] = value
            else:
                row[key] = value
        rows.append(row)
    return pl.DataFrame(rows, infer_schema_length=None)


def adjust_pvalues(p_values: list[float], method: str) -> list[float]:
    """Multiple-comparison adjustment (``holm``, ``fdr_bh``, ``bonferroni``...)."""
    finite = np.array([p if np.isfinite(p) else 1.0 for p in p_values])
    return [float(v) for v in multipletests(finite, method=method)[1]]


def autocorrelation_table(x: np.ndarray, max_lag: int) -> pl.DataFrame:
    """ACF with approximate 95 % bounds and Ljung-Box p-values per lag."""
    max_lag = int(min(max_lag, x.size // 2 - 1))
    values = acf(x, nlags=max_lag, fft=False)
    ljung = acorr_ljungbox(x, lags=list(range(1, max_lag + 1)))
    bound = 1.96 / math.sqrt(x.size)
    return pl.DataFrame(
        {
            "lag": list(range(1, max_lag + 1)),
            "acf": values[1:],
            "bound_95": [bound] * max_lag,
            "ljung_box_p": ljung["lb_pvalue"].to_numpy(),
        }
    )


def format_p(p: float) -> str:
    """Format a p-value in scientific notation (e.g. ``3.2e-05``)."""
    return "nan" if not np.isfinite(p) else f"{p:.2e}"
