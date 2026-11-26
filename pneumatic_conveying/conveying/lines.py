"""Conveying line discovery and selection of the events that belong to a line.

Discovery is data-driven and purely descriptive: it proposes candidate lines
(sending source + PLC section + observed pot order) for an engineer to confirm
in ``config/lines.toml``. Selection uses only the explicit configuration.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import polars as pl

from conveying.config import LineConfig, ScheduleConfig


@dataclass(frozen=True)
class LineEvents:
    """Events relevant to one configured line.

    Attributes:
        pot_events: Conveyings from a target source to an expected pot.
        vessel_operations: FILL/VENT (etc.) events of the target source(s).
        excluded_source_events: Conveyings to the line's pots from other sources
            (e.g. alternative material). Kept for context, never in metrics.
        unexpected_target_events: Conveyings from a target source to pots or
            sections not in the line configuration (reported for review).
    """

    pot_events: pl.DataFrame
    vessel_operations: pl.DataFrame
    excluded_source_events: pl.DataFrame
    unexpected_target_events: pl.DataFrame


def discover_line_candidates(events: pl.DataFrame, gap_minutes: float = 30.0, min_events: int = 20) -> pl.DataFrame:
    """Propose candidate lines from (source, section) combinations.

    Within each combination, events are split into runs wherever the start
    gap to the latest previous end exceeds ``gap_minutes``; the median position
    of each pot inside its run gives an observed conveying order.

    Args:
        events: Cleaned pot events (vessel operations excluded).
        gap_minutes: Inactivity that separates runs.
        min_events: Minimum events for a combination to be reported.

    Returns:
        One row per candidate with export group, number of pots, observed order,
        number of runs and median run size.
    """
    pots = events.filter(pl.col("source_id").is_not_null() & pl.col("section_id").is_not_null())
    gap = pl.duration(seconds=int(gap_minutes * 60))
    runs = (
        pots.sort("source_id", "section_id", "start_ts")
        .with_columns(pl.col("end_ts").cum_max().shift(1).over("source_id", "section_id").alias("_prev_end"))
        .with_columns((pl.col("start_ts") - pl.col("_prev_end") > gap).fill_null(True).alias("_new_run"))
        .with_columns(pl.col("_new_run").cast(pl.Int32).cum_sum().over("source_id", "section_id").alias("_run"))
        .with_columns(pl.int_range(pl.len()).over("source_id", "section_id", "_run").alias("_pos"))
    )
    order = (
        runs.group_by("source_id", "section_id", "pot_id")
        .agg(pl.col("_pos").median().alias("median_position"), pl.len().alias("n"))
        .sort("source_id", "section_id", "median_position", "pot_id")
        .group_by("source_id", "section_id", maintain_order=True)
        .agg(pl.col("pot_id").alias("observed_order"), pl.col("n").sum().alias("n_events"))
    )
    run_sizes = (
        runs.group_by("source_id", "section_id", "_run")
        .agg(pl.len().alias("run_size"), pl.col("_export_group").first())
        .group_by("source_id", "section_id")
        .agg(
            pl.len().alias("n_runs"),
            pl.col("run_size").median().alias("median_run_size"),
            pl.col("_export_group").mode().first().alias("export_group"),
        )
    )
    return (
        order.join(run_sizes, on=["source_id", "section_id"])
        .with_columns(
            pl.col("observed_order").list.len().alias("n_pots"),
            pl.col("observed_order").list.join(" > ").alias("observed_order_text"),
        )
        .filter(pl.col("n_events") >= min_events)
        .select(
            "export_group",
            "source_id",
            "section_id",
            "n_pots",
            "n_events",
            "n_runs",
            "median_run_size",
            "observed_order_text",
            "observed_order",
        )
        .sort("export_group", "source_id", "section_id")
    )


def select_line_events(cleaned: pl.DataFrame, line: LineConfig) -> LineEvents:
    """Split cleaned events into the categories relevant for one line.

    Args:
        cleaned: Cleaned (non-rejected) events with ``is_vessel_operation``.
        line: Line configuration.

    Returns:
        A :class:`LineEvents` bundle, each frame sorted by ``start_ts``.
    """
    in_group = pl.col("_export_group") == line.export_group if line.export_group else pl.lit(True)
    scoped = cleaned.filter(in_group)
    target = pl.col("source_id").is_in(list(line.source_ids)).fill_null(False)
    to_line_pot = pl.col("pot_id").is_in(list(line.pot_ids)).fill_null(False)
    section_ok = (
        pl.col("section_id").is_in(list(line.section_ids)).fill_null(False) if line.section_ids else pl.lit(True)
    )
    is_op = pl.col("is_vessel_operation")
    pot_events = scoped.filter(target & to_line_pot & section_ok & ~is_op)
    vessel_ops = scoped.filter(target & is_op)
    excluded = scoped.filter(~target & to_line_pot & ~is_op)
    unexpected = scoped.filter(target & ~is_op & ~(to_line_pot & section_ok))
    return LineEvents(
        pot_events=pot_events.sort("start_ts"),
        vessel_operations=vessel_ops.sort("start_ts"),
        excluded_source_events=excluded.sort("start_ts"),
        unexpected_target_events=unexpected.sort("start_ts"),
    )


def source_filter_report(line_events: LineEvents) -> pl.DataFrame:
    """Count events per category and source for the source-filtering audit trail."""
    parts = {
        "pot_events (analysed)": line_events.pot_events,
        "vessel_operations": line_events.vessel_operations,
        "excluded_source_events": line_events.excluded_source_events,
        "unexpected_target_events": line_events.unexpected_target_events,
    }
    frames = [
        frame.group_by("source_id", "section_id")
        .agg(pl.len().alias("n_events"), pl.col("pot_id").n_unique().alias("n_destinations"))
        .with_columns(pl.lit(name).alias("category"))
        for name, frame in parts.items()
        if frame.height
    ]
    if not frames:
        return pl.DataFrame(schema={"category": pl.String, "source_id": pl.String})
    return pl.concat(frames).select("category", "source_id", "section_id", "n_events", "n_destinations")


def pot_normalized_daily_index(cleaned_pot_events: pl.DataFrame) -> pl.DataFrame:
    """Daily median of conveying time relative to each (source, pot) median.

    Normalizing every conveying by the median of its own source/pot removes
    distance and pot effects, so different lines can be compared on one scale.
    A value of 1.05 means conveyings that day were 5 % slower than typical for
    the same pots over the whole data period.

    Args:
        cleaned_pot_events: Clean pot events with positive conveying time.

    Returns:
        Long frame: export_group, source_id, date, n_events, median_ratio.
    """
    positive = cleaned_pot_events.filter(pl.col("conveying_s") > 0)
    return (
        positive.with_columns(
            (pl.col("conveying_s") / pl.col("conveying_s").median().over("source_id", "pot_id")).alias("_ratio"),
            pl.col("start_ts").dt.date().alias("date"),
        )
        .group_by("_export_group", "source_id", "date")
        .agg(pl.len().alias("n_events"), pl.col("_ratio").median().alias("median_ratio"))
        .rename({"_export_group": "export_group"})
        .sort("export_group", "source_id", "date")
    )


def propose_line_config(
    pot_events: pl.DataFrame,
    line_id: str,
    source_id: str,
    section_id: str,
    observed_order: list[str],
    interval_hours: float,
    export_group: str | None,
) -> LineConfig:
    """Build an UNVERIFIED line configuration from observed data.

    Used to test whether monitoring rules generalize to other lines. The pot
    order is the observed order; physical positions are unknown and set equal to
    the observed order; ownership uses inactivity segmentation (no schedule
    assumption). The schedule reference is the median phase of run starts on
    the ``interval_hours`` grid, only used to enumerate expected cycles.

    Args:
        pot_events: Pot events of this (source, section) combination.
        line_id: Identifier for the proposed line.
        source_id: Sending source.
        section_id: PLC section.
        observed_order: Pots in observed conveying order.
        interval_hours: Assumed cycle interval.
        export_group: Export group of the source.

    Returns:
        A :class:`LineConfig` whose description states that it is unverified.
    """
    interval_ms = int(interval_hours * 3_600_000)
    first_pot = observed_order[0]
    phases = (
        pot_events.filter(pl.col("pot_id") == first_pot)
        .select((pl.col("start_ts").cast(pl.Datetime("ms")).cast(pl.Int64) % interval_ms).alias("phase"))
        .get_column("phase")
    )
    phase_ms = int(phases.median()) if phases.len() else 0
    reference = datetime(1970, 1, 1) + timedelta(milliseconds=phase_ms)
    return LineConfig(
        line_id=line_id,
        description=f"UNVERIFIED proposal from data: source {source_id}, section {section_id}",
        export_group=export_group,
        source_ids=(source_id,),
        excluded_source_ids=(),
        section_ids=(section_id,),
        allowed_material_types=(),
        expected_order=tuple(observed_order),
        pots_closest_to_furthest=tuple(observed_order),
        distances_m={},
        shared_pipe_sections=(),
        schedule=ScheduleConfig(
            interval_hours=interval_hours,
            cycles_per_day=round(24 / interval_hours),
            reference_cycle_start=reference,
            lead_tolerance_minutes=30.0,
            delayed_start_minutes=15.0,
        ),
        ownership_method="inactivity",
        inactivity_threshold_minutes=None,
        expected_pots_per_cycle=len(observed_order),
    )
