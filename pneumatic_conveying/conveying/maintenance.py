"""Maintenance effectiveness analysis.

Measured quantities (differences of observed cycle totals) are reported
separately from extrapolated operational savings (measured difference x
observed cycles per day x 7 days), which assume the measured difference would
persist and the schedule would stay unchanged.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import polars as pl

from conveying.config import MaintenanceEvent


def degradation_percent(current: float, healthy: float, pre_maintenance: float) -> float:
    """Relative performance deterioration between two reference levels.

    ``(current - healthy) / (pre_maintenance - healthy) * 100``.
    0 % = post-maintenance (healthy) reference, 100 % = pre-maintenance level.
    Negative = better than healthy reference; > 100 % = worse than before
    maintenance. This is NOT a physical percentage of pipe blockage.

    Returns:
        The percentage, or NaN when the two references are (almost) equal or
        any input is not finite.
    """
    values = np.array([current, healthy, pre_maintenance], dtype=float)
    if not np.all(np.isfinite(values)):
        return float("nan")
    span = pre_maintenance - healthy
    if abs(span) < 1e-9:
        return float("nan")
    return float((current - healthy) / span * 100.0)


def coverage_status(
    event: MaintenanceEvent,
    cycles: pl.DataFrame,
    before_days: float,
    after_days: float,
    min_cycles_each_side: int,
) -> dict[str, object]:
    """Check whether the data allows a before/after analysis of an event.

    Returns:
        Dict with counts of comparable cycles before / after and a ``status`` of
        ``analysable``, ``outside_data_coverage``, ``insufficient_before`` or
        ``insufficient_after``.
    """
    comparable = cycles.filter(pl.col("is_comparable"))
    ts = event.timestamp
    before = comparable.filter(
        (pl.col("scheduled_start") >= ts - timedelta(days=before_days)) & (pl.col("scheduled_start") < ts)
    ).height
    after = comparable.filter(
        (pl.col("scheduled_start") >= ts) & (pl.col("scheduled_start") < ts + timedelta(days=after_days))
    ).height
    starts = cycles.get_column("scheduled_start")
    if ts < starts.min() - timedelta(days=before_days) or ts > starts.max() + timedelta(days=1):
        status = "outside_data_coverage"
    elif before < min_cycles_each_side:
        status = "insufficient_before"
    elif after < min_cycles_each_side:
        status = "insufficient_after"
    else:
        status = "analysable"
    return {
        "event_id": event.event_id,
        "line_id": event.line_id,
        "timestamp": ts,
        "maintenance_type": event.maintenance_type,
        "effectiveness_verified": event.effectiveness_verified,
        "data_start": starts.min(),
        "data_end": starts.max(),
        "comparable_cycles_before": before,
        "comparable_cycles_after": after,
        "status": status,
    }


def first_sustained_exceedance(cycles_after: pl.DataFrame, threshold: float, window: int) -> pl.DataFrame:
    """First cycle at which the rolling median of totals exceeds ``threshold``.

    Args:
        cycles_after: Comparable cycles after maintenance, chronological.
        threshold: Level (minutes), e.g. the post-maintenance baseline P90.
        window: Number of comparable cycles in the rolling median.

    Returns:
        Zero or one row with the scheduled start and rolling median at the
        first exceedance.
    """
    rolled = cycles_after.sort("scheduled_start").with_columns(
        pl.col("total_conveying_min").rolling_median(window_size=window, min_samples=window).alias("rolling_median")
    )
    return (
        rolled.filter(pl.col("rolling_median") > threshold)
        .head(1)
        .select("scheduled_start", "rolling_median", "days_since_maintenance")
    )


def before_after_analysis(
    event: MaintenanceEvent,
    cycles: pl.DataFrame,
    before_days: float,
    after_days: float,
    deterioration_window: int,
) -> dict[str, object]:
    """Before / after comparison of one maintenance event.

    Before = comparable cycles in ``[ts - before_days, ts)``; after = comparable
    cycles in ``[ts, ts + after_days)``; later = comparable cycles after that.

    Returns:
        Dict with measured statistics (mean/median before and after, absolute and
        percent improvement), extrapolated savings (labelled ``extrapolated_*``),
        recovery lost in the later period and the time until sustained
        deterioration (rolling median above the after-period P90).
    """
    comparable = cycles.filter(pl.col("is_comparable")).sort("scheduled_start")
    ts = event.timestamp
    before = comparable.filter(
        (pl.col("scheduled_start") >= ts - timedelta(days=before_days)) & (pl.col("scheduled_start") < ts)
    )
    after = comparable.filter(
        (pl.col("scheduled_start") >= ts) & (pl.col("scheduled_start") < ts + timedelta(days=after_days))
    )
    later = comparable.filter(pl.col("scheduled_start") >= ts + timedelta(days=after_days))
    b = before.get_column("total_conveying_min").to_numpy()
    a = after.get_column("total_conveying_min").to_numpy()
    lt = later.get_column("total_conveying_min").to_numpy()
    span_days = max(
        (
            comparable.get_column("scheduled_start").max() - comparable.get_column("scheduled_start").min()
        ).total_seconds()
        / 86_400,
        1e-9,
    )
    observed_cycles_per_day = cycles.filter(pl.col("n_events") > 0).height / max(span_days, 1.0)
    med_b, med_a = (float(np.median(x)) if x.size else float("nan") for x in (b, a))
    mean_b, mean_a = (float(np.mean(x)) if x.size else float("nan") for x in (b, a))
    med_l = float(np.median(lt)) if lt.size else float("nan")
    improvement = med_b - med_a
    p90_after = float(np.percentile(a, 90)) if a.size else float("nan")
    first_exceed = first_sustained_exceedance(
        comparable.filter(pl.col("scheduled_start") >= ts), p90_after, deterioration_window
    )
    return {
        "event_id": event.event_id,
        "n_before": int(b.size),
        "n_after": int(a.size),
        "n_later": int(lt.size),
        "mean_before_min": mean_b,
        "mean_after_min": mean_a,
        "median_before_min": med_b,
        "median_after_min": med_a,
        "median_later_min": med_l,
        "abs_improvement_median_min": improvement,
        "pct_improvement_median": 100 * improvement / med_b if med_b else float("nan"),
        "abs_improvement_mean_min": mean_b - mean_a,
        "observed_cycles_per_day": observed_cycles_per_day,
        "extrapolated_daily_saving_min": improvement * observed_cycles_per_day,
        "extrapolated_weekly_saving_min": improvement * observed_cycles_per_day * 7,
        "later_increase_vs_after_pct": 100 * (med_l - med_a) / med_a if med_a else float("nan"),
        "recovery_lost_pct": degradation_percent(med_l, med_a, med_b),
        "p90_after_min": p90_after,
        "first_sustained_exceedance": first_exceed.get_column("scheduled_start").first()
        if first_exceed.height
        else None,
        "days_to_sustained_exceedance": first_exceed.get_column("days_since_maintenance").first()
        if first_exceed.height
        else None,
    }


def maintenance_table(events: list[MaintenanceEvent]) -> pl.DataFrame:
    """Configured maintenance events as a frame for display and export."""
    return pl.DataFrame(
        [
            {
                "event_id": e.event_id,
                "line_id": e.line_id,
                "timestamp": e.timestamp,
                "time_of_day_known": e.time_of_day_known,
                "maintenance_type": e.maintenance_type,
                "cleaning_or_replacement": e.cleaning_or_replacement,
                "affected_pots": ",".join(e.affected_pots) or "(all / unknown)",
                "affected_sections": ",".join(e.affected_sections) or "(unknown)",
                "effectiveness_verified": e.effectiveness_verified,
                "reference_period": (
                    f"{e.reference_period_start:%Y-%m-%d} - {e.reference_period_end:%Y-%m-%d}"
                    if e.reference_period_start and e.reference_period_end
                    else ""
                ),
                "notes": e.notes,
            }
            for e in events
        ]
    )
