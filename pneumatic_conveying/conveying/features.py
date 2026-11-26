"""Cycle-level feature engineering.

The cycle table has one row per *scheduled* cycle in the data coverage,
including cycles without any conveying (missing cycles) so that availability
is visible. Two total-time measures are kept strictly apart:

* ``total_conveying_min`` - SUM of the individual PLC conveying durations.
* ``elapsed_cycle_min``   - wall-clock time from the first event start to the
  last event end (includes waiting, vessel filling, venting, gaps).
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import polars as pl

from conveying.config import LineConfig, MaintenanceEvent
from conveying.cycles import scheduled_cycle_start


def concurrent_conveyings(target: pl.DataFrame, reference: pl.DataFrame) -> pl.Series:
    """Count conveying phases in ``reference`` overlapping each phase in ``target``.

    Overlap of [a, b] with [c, d] means c < b and d > a. With all reference
    starts and ends sorted, the count is ``#(c < b) - #(d <= a)`` which is
    computed vectorized with ``numpy.searchsorted``. The target event itself
    (if contained in ``reference``) is subtracted.

    Args:
        target: Frame with ``conveying_phase_start_ts`` and ``end_ts``.
        reference: Frame with the same columns (e.g. all pot events of the station).

    Returns:
        Int64 series aligned with ``target``.
    """
    ref = reference.filter(pl.col("conveying_s") > 0)
    starts = np.sort(ref.get_column("conveying_phase_start_ts").cast(pl.Int64).to_numpy())
    ends = np.sort(ref.get_column("end_ts").cast(pl.Int64).to_numpy())
    a = target.get_column("conveying_phase_start_ts").cast(pl.Int64).to_numpy()
    b = target.get_column("end_ts").cast(pl.Int64).to_numpy()
    started_before_end = np.searchsorted(starts, b, side="left")
    ended_before_start = np.searchsorted(ends, a, side="right")
    self_overlap = (target.get_column("conveying_s").to_numpy() > 0).astype(np.int64)
    counts = started_before_end - ended_before_start - self_overlap
    return pl.Series("concurrent_station_conveyings", np.clip(counts, 0, None), dtype=pl.Int64)


def _window_counts(events: pl.DataFrame, line: LineConfig, prefix: str) -> pl.DataFrame:
    """Aggregate auxiliary events (vessel ops / excluded sources) per scheduled window."""
    sched = line.schedule
    if events.height == 0:
        return pl.DataFrame(schema={"scheduled_start": pl.Datetime("ms")})
    return (
        events.with_columns(
            scheduled_cycle_start(
                "start_ts", sched.reference_cycle_start, sched.interval_hours, sched.lead_tolerance_minutes
            ).alias("scheduled_start")
        )
        .group_by("scheduled_start")
        .agg(
            pl.len().alias(f"n_{prefix}_events"),
            (pl.col("conveying_s").sum() / 60.0).alias(f"{prefix}_time_min"),
        )
    )


def _vessel_operation_features(vessel_ops: pl.DataFrame, line: LineConfig) -> pl.DataFrame:
    """Per scheduled window: number and duration of each vessel operation type."""
    sched = line.schedule
    if vessel_ops.height == 0:
        return pl.DataFrame(schema={"scheduled_start": pl.Datetime("ms")})
    with_window = vessel_ops.with_columns(
        scheduled_cycle_start(
            "start_ts", sched.reference_cycle_start, sched.interval_hours, sched.lead_tolerance_minutes
        ).alias("scheduled_start"),
        pl.col("pot_id").str.to_lowercase().alias("_op"),
    )
    counts = with_window.pivot(on="_op", index="scheduled_start", values="conveying_s", aggregate_function="len")
    durations = with_window.pivot(on="_op", index="scheduled_start", values="conveying_s", aggregate_function="sum")
    counts = counts.rename({c: f"n_vessel_{c}" for c in counts.columns if c != "scheduled_start"})
    durations = durations.select(
        "scheduled_start",
        *[(pl.col(c) / 60.0).alias(f"vessel_{c}_time_min") for c in durations.columns if c != "scheduled_start"],
    )
    return counts.join(durations, on="scheduled_start", how="full", coalesce=True)


def build_cycle_table(
    assigned: pl.DataFrame,
    vessel_ops: pl.DataFrame,
    excluded_source_events: pl.DataFrame,
    grid: pl.DataFrame,
    line: LineConfig,
    maintenance_events: list[MaintenanceEvent],
) -> pl.DataFrame:
    """Build one row per scheduled cycle with all cycle-level features.

    Args:
        assigned: Pot events with cycle assignment (:func:`cycles.assign_cycles`),
            including ``concurrent_station_conveyings``.
        vessel_ops: Vessel operations (FILL/VENT) of the target source(s).
        excluded_source_events: Conveyings to the line's pots from excluded sources.
        grid: Expected schedule grid (:func:`cycles.expected_schedule_grid`).
        line: Line configuration.
        maintenance_events: All maintenance events (filtered to this line here).

    Returns:
        Cycle table sorted by ``scheduled_start``. Notable columns:
        ``is_complete`` (all expected pots present), ``is_comparable`` (exactly
        the expected events, no quality or ownership issues, fully observed)
        and ``comparable_exclusion_reason``.
    """
    expected = list(line.expected_order)
    n_expected = len(expected)
    has_material = "material_quantity" in assigned.columns
    agg_exprs = [
        pl.col("scheduled_start").first(),
        pl.col("source_id").unique().sort().str.join(",").alias("source_ids"),
        pl.col("start_ts").min().alias("actual_start"),
        pl.col("conveying_phase_start_ts").min().alias("first_conveying_start"),
        pl.col("end_ts").max().alias("actual_end"),
        (pl.col("conveying_s").sum() / 60.0).alias("total_conveying_min"),
        pl.col("conveying_s").mean().alias("mean_conveying_s"),
        pl.col("conveying_s").median().alias("median_conveying_s"),
        pl.col("conveying_s").min().alias("min_conveying_s"),
        pl.col("conveying_s").max().alias("max_conveying_s"),
        pl.col("conveying_s").std().alias("std_conveying_s"),
        pl.len().alias("n_events"),
        pl.col("pot_id").n_unique().alias("n_unique_pots"),
        pl.col("pot_id").filter(pl.col("pot_id").is_in(expected)).n_unique().alias("n_expected_pots_found"),
        pl.col("pot_id").filter(pl.col("repeat_index") == 1).sort().str.join(",").alias("repeated_pots"),
        (pl.col("repeat_index") > 0).sum().alias("n_repeated_conveyings"),
        (pl.col("gap_before_min").filter(pl.col("position_in_cycle") > 0).clip(lower_bound=0).sum()).alias(
            "inactivity_within_cycle_min"
        ),
        pl.col("sequence_deviation").sum().alias("n_sequence_deviations"),
        (pl.col("dq_status") == "flagged").sum().alias("n_dq_flagged_events"),
        pl.col("dq_reasons").filter(pl.col("dq_reasons") != "").unique().str.join(";").alias("dq_reasons"),
        (pl.col("conveying_s") <= 0).sum().alias("n_nonpositive_conveyings"),
        pl.col("dq_plc_nofu").sum().alias("n_plc_nofu"),
        pl.col("dq_plc_forced").sum().alias("n_plc_forced"),
        pl.col("dq_long_conveying_candidate").sum().alias("n_long_conveying_candidates"),
        pl.col("ownership_ambiguous").sum().alias("n_ambiguous_events"),
        pl.col("concurrent_station_conveyings").mean().alias("mean_concurrent_station_conveyings"),
        pl.col("pot_id").sort_by("start_ts").first().alias("first_pot"),
    ]
    if has_material:
        agg_exprs.append(pl.col("material_quantity").cast(pl.Float64, strict=False).sum().alias("total_material"))
    per_cycle = assigned.group_by("cycle_id").agg(agg_exprs)
    expected_series = pl.lit(pl.Series(expected).implode())
    per_cycle = per_cycle.with_columns(
        ((pl.col("actual_end") - pl.col("actual_start")).dt.total_milliseconds() / 60_000.0).alias("elapsed_cycle_min"),
        ((pl.col("actual_start") - pl.col("scheduled_start")).dt.total_milliseconds() / 60_000.0).alias(
            "start_delay_min"
        ),
    )
    found_lists = assigned.group_by("cycle_id").agg(pl.col("pot_id").unique().alias("_found"))
    per_cycle = (
        per_cycle.join(found_lists, on="cycle_id")
        .with_columns(expected_series.list.set_difference(pl.col("_found")).alias("_missing"))
        .with_columns(
            pl.col("_missing").list.sort().list.join(",").alias("missing_pots"),
            pl.col("_missing").list.len().alias("n_missing_pots"),
        )
        .drop("_found", "_missing")
    )
    if not has_material:
        per_cycle = per_cycle.with_columns(pl.lit(None, dtype=pl.Float64).alias("total_material"))
    per_cycle = per_cycle.with_columns(
        (pl.col("total_conveying_min") * 60.0 / pl.col("total_material")).alias("conveying_s_per_material_unit")
    )

    cycles = (
        grid.join(per_cycle, on="scheduled_start", how="full", coalesce=True)
        .with_columns(pl.col("fully_observable").fill_null(False))
        .sort("scheduled_start")
    )
    cycles = cycles.join(_vessel_operation_features(vessel_ops, line), on="scheduled_start", how="left")
    cycles = cycles.join(
        _window_counts(excluded_source_events, line, "excluded_source"), on="scheduled_start", how="left"
    )
    fill_zero = [c for c in cycles.columns if c.startswith(("n_vessel_", "n_excluded_source"))]
    cycles = cycles.with_columns(
        pl.col("n_events").fill_null(0),
        pl.col("n_expected_pots_found").fill_null(0),
        *[pl.col(c).fill_null(0) for c in fill_zero],
        pl.when(pl.col("cycle_id").is_null())
        .then(pl.format("{}_{}", pl.lit(line.line_id), pl.col("scheduled_start").dt.strftime("%Y%m%dT%H%M")))
        .otherwise(pl.col("cycle_id"))
        .alias("cycle_id"),
        pl.lit(line.line_id).alias("line_id"),
    )
    cycles = cycles.with_columns(
        (pl.col("n_expected_pots_found") / n_expected).alias("completeness"),
        (pl.col("n_expected_pots_found") == n_expected).alias("is_complete"),
        (pl.col("n_events") == 0).alias("is_missing_cycle"),
        ((pl.col("actual_start") - pl.col("actual_end").shift(1)).dt.total_milliseconds() / 60_000.0).alias(
            "inactivity_before_cycle_min"
        ),
        (pl.col("start_delay_min") > line.schedule.delayed_start_minutes).fill_null(False).alias("is_delayed_start"),
    )
    reasons = pl.concat_list(
        [
            pl.when(~pl.col("fully_observable")).then(pl.lit("partially_observed_window")),
            pl.when(pl.col("is_missing_cycle")).then(pl.lit("no_events")),
            pl.when(~pl.col("is_complete") & ~pl.col("is_missing_cycle")).then(pl.lit("missing_pots")),
            pl.when(pl.col("n_events") != n_expected).then(pl.lit("event_count_not_expected")),
            pl.when(pl.col("n_repeated_conveyings") > 0).then(pl.lit("repeated_conveyings")),
            pl.when(pl.col("n_dq_flagged_events") > 0).then(pl.lit("dq_flagged_events")),
            pl.when(pl.col("n_nonpositive_conveyings") > 0).then(pl.lit("nonpositive_conveying")),
            pl.when(pl.col("n_ambiguous_events") > 0).then(pl.lit("ambiguous_ownership")),
        ]
    ).list.drop_nulls()
    cycles = cycles.with_columns(reasons.list.join(";").alias("comparable_exclusion_reason")).with_columns(
        (pl.col("comparable_exclusion_reason") == "").alias("is_comparable")
    )
    cycles = add_maintenance_context(cycles, line.line_id, maintenance_events)
    return cycles.with_columns(
        pl.col("is_comparable").cast(pl.Int32).cum_sum().alias("comparable_cycle_index"),
        ((pl.col("scheduled_start") - pl.col("scheduled_start").min()).dt.total_milliseconds() / 86_400_000.0).alias(
            "days_since_data_start"
        ),
    )


def add_maintenance_context(
    cycles: pl.DataFrame, line_id: str, maintenance_events: list[MaintenanceEvent]
) -> pl.DataFrame:
    """Attach the most recent prior maintenance event to every cycle.

    Adds ``maintenance_event_id``, ``days_since_maintenance`` and
    ``observed_cycles_since_maintenance`` (count of observed cycles with events
    since the maintenance *within the data*; a lower bound if the data has gaps
    or starts after the maintenance - flagged by
    ``cycles_since_maintenance_is_lower_bound``). All null when no prior event.
    """
    events = sorted((e for e in maintenance_events if e.line_id == line_id), key=lambda e: e.timestamp)
    if not events:
        return cycles.with_columns(
            pl.lit(None, dtype=pl.String).alias("maintenance_event_id"),
            pl.lit(None, dtype=pl.Float64).alias("days_since_maintenance"),
            pl.lit(None, dtype=pl.Int64).alias("observed_cycles_since_maintenance"),
            pl.lit(None, dtype=pl.Boolean).alias("cycles_since_maintenance_is_lower_bound"),
        )
    table = (
        pl.DataFrame(
            {
                "maintenance_ts": [e.timestamp for e in events],
                "maintenance_event_id": [e.event_id for e in events],
            }
        )
        .with_columns(pl.col("maintenance_ts").cast(pl.Datetime("ms")))
        .sort("maintenance_ts")
    )
    data_start: datetime = cycles.get_column("scheduled_start").min()
    joined = cycles.sort("scheduled_start").join_asof(
        table, left_on="scheduled_start", right_on="maintenance_ts", strategy="backward"
    )
    return joined.with_columns(
        ((pl.col("scheduled_start") - pl.col("maintenance_ts")).dt.total_milliseconds() / 86_400_000.0).alias(
            "days_since_maintenance"
        ),
        pl.when(pl.col("maintenance_event_id").is_not_null())
        .then((pl.col("n_events") > 0).cast(pl.Int64).cum_sum().over("maintenance_event_id"))
        .alias("observed_cycles_since_maintenance"),
        pl.when(pl.col("maintenance_event_id").is_not_null())
        .then(pl.col("maintenance_ts") < pl.lit(data_start).cast(pl.Datetime("ms")))
        .alias("cycles_since_maintenance_is_lower_bound"),
    ).drop("maintenance_ts")


def pot_cycle_matrix(assigned: pl.DataFrame, cycles: pl.DataFrame, pots: tuple[str, ...]) -> pl.DataFrame:
    """Wide matrix: one row per comparable cycle, one column per pot (conveying s).

    Only the first conveying of each pot in a cycle is used.
    """
    comparable_ids = cycles.filter(pl.col("is_comparable")).select("cycle_id", "scheduled_start")
    first = assigned.filter(pl.col("repeat_index") == 0).join(comparable_ids, on=["cycle_id", "scheduled_start"])
    wide = first.pivot(
        on="pot_id", index=["cycle_id", "scheduled_start"], values="conveying_s", aggregate_function="first"
    )
    return wide.select("cycle_id", "scheduled_start", *[p for p in pots if p in wide.columns]).sort("scheduled_start")
