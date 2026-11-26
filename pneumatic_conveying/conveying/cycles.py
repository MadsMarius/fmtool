"""Cycle identification and ownership for one conveying line.

Three independent segmentations are computed and compared:

1. **Scheduled windows** - each event belongs to the scheduled cycle whose
   start ``S_k`` satisfies ``S_k - lead <= start_ts < S_{k+1} - lead``.
2. **Inactivity segmentation** - a new cycle starts when the gap between an
   event start and the *latest* end of all earlier events exceeds a threshold
   (data-driven by default).
3. **Sequence segmentation** - a new cycle starts when the pot position in the
   expected conveying order decreases (the order restarts).

The configured ``ownership_method`` provides the cycle id; disagreements with
the other two methods are flagged as ambiguous instead of being hidden.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from conveying.config import LineConfig


@dataclass(frozen=True)
class InactivityThreshold:
    """Inactivity threshold and the evidence used to derive it."""

    threshold_minutes: float
    method: str
    largest_within_gap_minutes: float
    smallest_between_gap_minutes: float
    separation_ratio: float


def _epoch_ms(column: str) -> pl.Expr:
    """Milliseconds since 1970-01-01 of a naive datetime column."""
    return pl.col(column).cast(pl.Datetime("ms")).cast(pl.Int64)


def scheduled_cycle_start(column: str, reference: datetime, interval_hours: float, lead_minutes: float) -> pl.Expr:
    """Expression giving the scheduled cycle start that owns a timestamp.

    Args:
        column: Datetime column to assign (e.g. ``start_ts``).
        reference: Any scheduled cycle start (defines the phase of the grid).
        interval_hours: Cycle interval.
        lead_minutes: Events up to this long before ``S_k`` still belong to ``S_k``.

    Returns:
        ``pl.Datetime("ms")`` expression with the owning scheduled start.
    """
    interval_ms = int(interval_hours * 3_600_000)
    lead_ms = int(lead_minutes * 60_000)
    ref_ms = int((reference - datetime(1970, 1, 1)).total_seconds() * 1000)
    k = (_epoch_ms(column) - ref_ms + lead_ms).floordiv(interval_ms)
    return (k * interval_ms + ref_ms).cast(pl.Datetime("ms"))


def add_inactivity_gaps(events: pl.DataFrame) -> pl.DataFrame:
    """Add ``gap_before_min``: start minus the latest end of all earlier events.

    Using the running maximum of previous end times (not simply the preceding
    row) prevents a short event that ended early from creating a false gap.
    The first event has a null gap.
    """
    return events.sort("start_ts").with_columns(
        ((pl.col("start_ts") - pl.col("end_ts").cum_max().shift(1)).dt.total_milliseconds() / 60_000.0).alias(
            "gap_before_min"
        )
    )


def derive_inactivity_threshold(gaps_minutes: np.ndarray) -> InactivityThreshold:
    """Derive a cycle-boundary threshold from the gap distribution.

    The positive gaps are sorted on a log scale and split at the largest jump
    between consecutive values; the threshold is the geometric mean of the two
    values around that jump. The ``separation_ratio`` (upper / lower value)
    quantifies how clearly within-cycle and between-cycle gaps are separated;
    a ratio below ~3 means the threshold is not trustworthy.

    Args:
        gaps_minutes: Gap values in minutes (nulls / non-finite ignored).

    Returns:
        :class:`InactivityThreshold` with the evidence.

    Raises:
        ValueError: If fewer than two positive gaps are available.
    """
    values = np.sort(gaps_minutes[np.isfinite(gaps_minutes)])
    floor = 1.0 / 60.0
    clipped = np.clip(values, floor, None)
    if clipped.size < 2:
        raise ValueError("Need at least two gaps to derive an inactivity threshold.")
    logs = np.log(clipped)
    jumps = np.diff(logs)
    split = int(np.argmax(jumps))
    lower, upper = float(clipped[split]), float(clipped[split + 1])
    return InactivityThreshold(
        threshold_minutes=float(np.sqrt(lower * upper)),
        method="largest log-gap jump",
        largest_within_gap_minutes=lower,
        smallest_between_gap_minutes=upper,
        separation_ratio=upper / lower,
    )


def transition_matrix(events: pl.DataFrame, order: tuple[str, ...]) -> pl.DataFrame:
    """Count transitions previous pot -> next pot between consecutive events.

    Args:
        events: Pot events of one line, any order (sorted internally by start).
        order: Pot ids in expected conveying order (defines row/column order).

    Returns:
        Square frame: column ``from_pot`` plus one column per ``to`` pot.
    """
    pairs = (
        events.sort("start_ts")
        .select(pl.col("pot_id").shift(1).alias("from_pot"), pl.col("pot_id").alias("to_pot"))
        .drop_nulls()
        .group_by("from_pot", "to_pot")
        .len()
    )
    grid = pl.DataFrame({"from_pot": list(order)}).join(pl.DataFrame({"to_pot": list(order)}), how="cross")
    full = grid.join(pairs, on=["from_pot", "to_pot"], how="left").with_columns(pl.col("len").fill_null(0))
    wide = full.pivot(on="to_pot", index="from_pot", values="len", aggregate_function="sum")
    return wide.select("from_pot", *[pot for pot in order if pot in wide.columns])


def assign_cycles(
    pot_events: pl.DataFrame,
    line: LineConfig,
    inactivity_threshold_minutes: float,
) -> pl.DataFrame:
    """Assign every pot event to a cycle using all three methods.

    Adds the columns ``scheduled_start``, ``schedule_offset_min`` (start minus
    scheduled start), ``gap_before_min``, ``order_position``, ``inactivity_segment``,
    ``sequence_segment``, ``cycle_id`` (from the configured method),
    ``position_in_cycle``, ``repeat_index`` (0 for the first conveying of a pot
    in its cycle), ``sequence_deviation`` (transition differs from the expected
    next pot) and ambiguity flags:

    * ``amb_split_inactivity`` - the cycle contains more than one inactivity segment.
    * ``amb_split_sequence``   - the cycle contains more than one sequence segment.
    * ``amb_segment_crosses_cycles`` - the event's inactivity segment spans
      several scheduled cycles.
    * ``amb_overrun_next_cycle`` - the conveying ends after the next scheduled
      start (the cycle overran into the following window).

    Args:
        pot_events: Pot events of one line (target sources only).
        line: Line configuration.
        inactivity_threshold_minutes: Threshold for the inactivity segmentation.

    Returns:
        Events with cycle assignment columns, sorted by ``start_ts``.
    """
    sched = line.schedule
    positions = line.order_position()
    frame = add_inactivity_gaps(pot_events).with_columns(
        scheduled_cycle_start(
            "start_ts", sched.reference_cycle_start, sched.interval_hours, sched.lead_tolerance_minutes
        ).alias("scheduled_start"),
        pl.col("pot_id").replace_strict(positions, default=None, return_dtype=pl.Int32).alias("order_position"),
    )
    frame = frame.with_columns(
        ((pl.col("start_ts") - pl.col("scheduled_start")).dt.total_milliseconds() / 60_000.0).alias(
            "schedule_offset_min"
        ),
        (pl.col("gap_before_min") > inactivity_threshold_minutes)
        .fill_null(True)
        .cast(pl.Int32)
        .cum_sum()
        .alias("inactivity_segment"),
        (pl.col("order_position") < pl.col("order_position").shift(1))
        .fill_null(True)
        .cast(pl.Int32)
        .cum_sum()
        .alias("sequence_segment"),
    )
    method_column = {
        "schedule": pl.format("{}_{}", pl.lit(line.line_id), pl.col("scheduled_start").dt.strftime("%Y%m%dT%H%M")),
        "inactivity": pl.format("{}_I{}", pl.lit(line.line_id), pl.col("inactivity_segment")),
        "sequence": pl.format("{}_Q{}", pl.lit(line.line_id), pl.col("sequence_segment")),
    }
    if line.ownership_method == "plc_cycle_id":
        if "cycle_id" not in frame.columns:
            raise ValueError("ownership_method='plc_cycle_id' but no cycle_id column is mapped.")
        cycle_expr = pl.format("{}_P{}", pl.lit(line.line_id), pl.col("cycle_id"))
    else:
        cycle_expr = method_column[line.ownership_method]
    frame = frame.with_columns(cycle_expr.alias("cycle_id"))

    interval = pl.duration(milliseconds=int(sched.interval_hours * 3_600_000))
    frame = frame.with_columns(
        pl.int_range(pl.len()).over("cycle_id").alias("position_in_cycle"),
        pl.int_range(pl.len()).over("cycle_id", "pot_id").alias("repeat_index"),
        (pl.col("inactivity_segment").n_unique().over("cycle_id") > 1).alias("amb_split_inactivity"),
        (pl.col("sequence_segment").n_unique().over("cycle_id") > 1).alias("amb_split_sequence"),
        (pl.col("scheduled_start").n_unique().over("inactivity_segment") > 1).alias("amb_segment_crosses_cycles"),
        (pl.col("end_ts") > pl.col("scheduled_start") + interval).alias("amb_overrun_next_cycle"),
    )
    expected_next = {pot: line.expected_order[i + 1] for i, pot in enumerate(line.expected_order[:-1])}
    frame = frame.with_columns(
        pl.col("pot_id").shift(1).over("cycle_id").alias("previous_pot_in_cycle"),
    ).with_columns(
        (
            pl.col("previous_pot_in_cycle").is_not_null()
            & (
                pl.col("previous_pot_in_cycle").replace_strict(expected_next, default=None, return_dtype=pl.String)
                != pl.col("pot_id")
            ).fill_null(True)
        ).alias("sequence_deviation")
    )
    amb_cols = ["amb_split_inactivity", "amb_split_sequence", "amb_segment_crosses_cycles", "amb_overrun_next_cycle"]
    return frame.with_columns(pl.any_horizontal(amb_cols).alias("ownership_ambiguous")).sort("start_ts")


def expected_schedule_grid(line: LineConfig, coverage_start: datetime, coverage_end: datetime) -> pl.DataFrame:
    """All scheduled cycle starts whose cycle window lies inside the data coverage.

    A scheduled cycle is *fully observable* if the export covers the interval
    from its scheduled start ``S_k`` until ``S_{k+1} - lead`` (the end of its
    ownership window). The optional early-start lead before ``S_k`` is not
    required, otherwise a cycle starting minutes after the export begins would
    be discarded. Cycles at the edges of an export are marked so they are not
    reported as missing.

    Returns:
        Frame with ``scheduled_start`` and ``fully_observable``.
    """
    sched = line.schedule
    interval = timedelta(hours=sched.interval_hours)
    lead = timedelta(minutes=sched.lead_tolerance_minutes)
    reference = sched.reference_cycle_start
    k_first = int(np.floor((coverage_start + lead - reference) / interval))
    k_last = int(np.floor((coverage_end + lead - reference) / interval))
    starts = [reference + k * interval for k in range(k_first, k_last + 1)]
    return pl.DataFrame({"scheduled_start": starts}).with_columns(
        pl.col("scheduled_start").cast(pl.Datetime("ms")),
        (
            (pl.col("scheduled_start") >= coverage_start)
            & (pl.col("scheduled_start") + interval - lead <= coverage_end)
        ).alias("fully_observable"),
    )


def schedule_offset_summary(assigned: pl.DataFrame, first_pot: str) -> pl.DataFrame:
    """Daily distribution of the first pot's start offset from the scheduled start.

    Used to validate the schedule grid: a stable median close to zero with a
    small spread supports the configured schedule, a drift indicates a changed
    operating schedule.
    """
    return (
        assigned.filter(pl.col("pot_id") == first_pot)
        .group_by(pl.col("scheduled_start").dt.date().alias("date"))
        .agg(
            pl.len().alias("n_cycles"),
            pl.col("schedule_offset_min").median().alias("median_offset_min"),
            pl.col("schedule_offset_min").min().alias("min_offset_min"),
            pl.col("schedule_offset_min").max().alias("max_offset_min"),
        )
        .sort("date")
    )


def method_agreement(assigned: pl.DataFrame) -> pl.DataFrame:
    """Contingency summary: how many cycles each method produces and how they overlap.

    Returns:
        One row per method with number of segments and the number of configured
        cycles that map one-to-one onto a single segment of that method.
    """
    rows = []
    for method, column in (
        ("schedule", "scheduled_start"),
        ("inactivity", "inactivity_segment"),
        ("sequence", "sequence_segment"),
    ):
        per_cycle = assigned.group_by("cycle_id").agg(pl.col(column).n_unique().alias("n"))
        per_segment = assigned.group_by(column).agg(pl.col("cycle_id").n_unique().alias("n"))
        rows.append(
            {
                "method": method,
                "n_segments": assigned.get_column(column).n_unique(),
                "cycles_mapping_to_one_segment": int((per_cycle["n"] == 1).sum()),
                "segments_mapping_to_one_cycle": int((per_segment["n"] == 1).sum()),
            }
        )
    return pl.DataFrame(rows)
