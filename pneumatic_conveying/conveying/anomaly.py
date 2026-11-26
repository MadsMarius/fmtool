"""Anomaly detection: simple robust statistics first, machine learning second.

The Isolation Forest is trained on BASELINE cycles only (no future data) and
scores all cycles on the baseline-standardized pot profile. Its value is
judged by how much it adds beyond the rule-based robust z / EWMA / CUSUM flags.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from sklearn.ensemble import IsolationForest

from conveying.baseline import FrozenBaseline


def event_robust_z(events: pl.DataFrame, baseline: FrozenBaseline) -> pl.DataFrame:
    """Robust z of every conveying relative to its pot's frozen baseline."""
    table = pl.DataFrame(
        {
            "pot_id": list(baseline.pots),
            "_med": [v["median"] for v in baseline.pots.values()],
            "_sig": [v["mad_sigma"] for v in baseline.pots.values()],
        }
    )
    return (
        events.join(table, on="pot_id", how="left")
        .with_columns(((pl.col("conveying_s") - pl.col("_med")) / pl.col("_sig")).alias("event_robust_z"))
        .drop("_med", "_sig")
    )


def standardized_profile(pot_matrix: pl.DataFrame, baseline: FrozenBaseline) -> tuple[np.ndarray, list[str]]:
    """Cycles x pots matrix of robust z-scores (baseline median / MAD sigma)."""
    pots = [p for p in baseline.pots if p in pot_matrix.columns]
    z = np.column_stack(
        [
            (pot_matrix.get_column(p).to_numpy() - baseline.pots[p]["median"]) / baseline.pots[p]["mad_sigma"]
            for p in pots
        ]
    )
    return z, pots


def isolation_forest_scores(
    pot_matrix: pl.DataFrame, baseline: FrozenBaseline, seed: int, quantile: float = 0.02
) -> pl.DataFrame:
    """Train an Isolation Forest on baseline cycles and score every cycle.

    The alarm threshold is the ``quantile`` of the baseline training scores
    (``decision_function``; lower = more anomalous). With only a few dozen
    baseline cycles this threshold is itself uncertain.

    Returns:
        Frame with cycle_id, scheduled_start, if_score and if_anomaly.
    """
    z, _ = standardized_profile(pot_matrix, baseline)
    is_base = pot_matrix.get_column("cycle_id").is_in(list(baseline.cycle_ids)).to_numpy()
    model = IsolationForest(n_estimators=500, random_state=seed, contamination="auto")
    model.fit(z[is_base])
    scores = model.decision_function(z)
    threshold = float(np.quantile(scores[is_base], quantile))
    return pot_matrix.select("cycle_id", "scheduled_start").with_columns(
        pl.Series("if_score", scores),
        pl.Series("if_anomaly", scores < threshold),
        pl.lit(threshold).alias("if_threshold"),
    )


def mahalanobis_like_score(pot_matrix: pl.DataFrame, baseline: FrozenBaseline) -> pl.DataFrame:
    """Sum of squared pot robust z-scores (diagonal Mahalanobis, chi-square-like).

    A diagonal covariance is used because the baseline has too few cycles to
    estimate a full 15 x 15 covariance matrix reliably.
    """
    z, pots = standardized_profile(pot_matrix, baseline)
    return pot_matrix.select("cycle_id", "scheduled_start").with_columns(
        pl.Series("sum_sq_z", np.nansum(z**2, axis=1)), pl.lit(len(pots)).alias("df")
    )


def agreement(flags_a: np.ndarray, flags_b: np.ndarray) -> dict[str, float]:
    """Overlap between two boolean flag vectors (counts and Jaccard index)."""
    a, b = np.asarray(flags_a, bool), np.asarray(flags_b, bool)
    union = int((a | b).sum())
    return {
        "n_a": int(a.sum()),
        "n_b": int(b.sum()),
        "n_both": int((a & b).sum()),
        "n_only_a": int((a & ~b).sum()),
        "n_only_b": int((~a & b).sum()),
        "jaccard": float((a & b).sum() / union) if union else float("nan"),
    }
