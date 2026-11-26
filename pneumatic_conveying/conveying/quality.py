"""Event-level data quality assessment.

Each check produces a boolean column ``dq_<name>``. Checks have a severity:

* ``reject`` - the record cannot be used (unparseable, duplicated export, ...).
  It is moved to the rejected table, never deleted.
* ``flag``   - the record is retained but marked. Genuinely abnormal but
  plausible operation (e.g. very long conveying) is ALWAYS ``flag``, never
  ``reject``, because it may be an early indicator of a restriction.

The result keeps the full event table with ``dq_status`` in
{``clean``, ``flagged``, ``rejected``} and a readable ``dq_reasons`` column.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from conveying.config import SchemaConfig


@dataclass(frozen=True)
class QualityCheck:
    """Definition of one data quality check."""

    name: str
    severity: str
    description: str


QUALITY_CHECKS: tuple[QualityCheck, ...] = (
    QualityCheck("ts_unparseable", "reject", "start or end timestamp could not be decoded"),
    QualityCheck("ts_negative_elapsed", "reject", "end before start after midnight correction"),
    QualityCheck("missing_pot_id", "reject", "destination (pot) identifier is empty"),
    QualityCheck("missing_conveying", "reject", "conveying duration missing or unparseable"),
    QualityCheck("exact_duplicate", "reject", "identical row repeated within one file"),
    QualityCheck("duplicate_export", "reject", "same event already loaded from another export file"),
    QualityCheck("missing_source_id", "flag", "sending source identifier is empty"),
    QualityCheck("invalid_source_id", "flag", "source id does not match source_id_regex"),
    QualityCheck("invalid_pot_id", "flag", "destination is neither a vessel operation nor matches pot_id_regex"),
    QualityCheck("nonpositive_conveying", "flag", "conveying duration <= 0"),
    QualityCheck("conveying_exceeds_elapsed", "flag", "conveying duration longer than start-to-end elapsed time"),
    QualityCheck("ts_elapsed_implausible", "flag", "elapsed time above max_plausible_elapsed_hours"),
    QualityCheck("ts_scada_before_end", "flag", "SCADA logged the event before its decoded end"),
    QualityCheck("ts_utc_offset_changed", "flag", "UTC offset differs from previous record (DST change?)"),
    QualityCheck("plc_forced", "flag", "PLC FORC flag set (meaning not documented)"),
    QualityCheck("plc_nofu", "flag", "PLC NOFU flag set (meaning not documented)"),
    QualityCheck(
        "duration_at_suspected_limit",
        "flag",
        "high-tail duration value repeated across events (possible PLC time limit)",
    ),
    QualityCheck("long_conveying_candidate", "flag", "conveying far above the pot's typical value (retained)"),
    QualityCheck(
        "vessel_phase_overlap",
        "flag",
        "pot conveying phase overlaps the previous pot conveying of the same source",
    ),
)


def type_identifiers(events: pl.DataFrame) -> pl.DataFrame:
    """Cast identifier and PLC-flag columns to explicit types.

    String identifiers are stripped (blank -> null). Integer-like columns are
    cast with ``strict=False``; failures become null and are caught by checks.
    """
    exprs: list[pl.Expr] = []
    for column in ("source_id", "pot_id", "section_id"):
        if column in events.columns:
            stripped = pl.col(column).str.strip_chars()
            exprs.append(pl.when(stripped == "").then(None).otherwise(stripped).alias(column))
    for column in ("event_id", "source_index", "pot_index", "section_index", "forced_flag", "nofu_flag"):
        if column in events.columns:
            exprs.append(pl.col(column).cast(pl.Int64, strict=False).alias(column))
    return events.with_columns(exprs)


def _suspected_limit_values(events: pl.DataFrame, tail_quantile: float, min_repeats: int) -> pl.Series:
    """Return high-tail conveying values (s) that occur at least ``min_repeats`` times.

    Conveying durations have 0.1 s resolution, so exact repeats in the body of
    the distribution are normal. Exact repeats in the extreme upper tail are not:
    they are consistent with a PLC time limit or default value.
    """
    positive = events.filter(pl.col("conveying_s") > 0)
    if positive.height == 0:
        return pl.Series("_value", [], dtype=pl.Float64)
    threshold = positive.get_column("conveying_s").quantile(tail_quantile)
    return (
        positive.filter(pl.col("conveying_s") >= threshold)
        .group_by(pl.col("conveying_s").round(3).alias("_value"))
        .agg(pl.len().alias("n"))
        .filter(pl.col("n") >= min_repeats)
        .get_column("_value")
    )


def assess_quality(
    events: pl.DataFrame,
    schema: SchemaConfig,
    long_conveying_robust_z: float = 5.0,
    limit_tail_quantile: float = 0.99,
    limit_min_repeats: int = 3,
) -> pl.DataFrame:
    """Run all data quality checks on decoded events.

    Args:
        events: Output of :func:`timestamps.decode_timestamps` (typed identifiers).
        schema: Schema configuration (regexes, vessel destinations).
        long_conveying_robust_z: Modified z-score above which a conveying is
            marked ``long_conveying_candidate`` (relative to the same source/pot).
        limit_tail_quantile: Quantile above which repeated exact values are suspicious.
        limit_min_repeats: Minimum repeats for ``duration_at_suspected_limit``.

    Returns:
        ``events`` with a unique ``_record_id``, ``dq_*`` boolean columns,
        ``is_vessel_operation``, ``dq_status`` and ``dq_reasons``.
    """
    vessel_ops = list(schema.non_pot_destinations)
    # Exact duplicates are judged on every column except the row number: derived
    # columns are deterministic functions of the raw values, so including them
    # cannot split true duplicates, while excluding unmapped columns could merge
    # rows that differ only there.
    data_columns = [c for c in events.columns if c not in ("_source_row", "_export_group", "_record_id")]
    natural_key = [c for c in ("source_id", "pot_id", "start_ts", "end_ts", "conveying_s") if c in events.columns]

    frame = events.with_row_index("_record_id").with_columns(
        pl.col("pot_id").is_in(vessel_ops).fill_null(False).alias("is_vessel_operation"),
        pl.col("pot_id").is_null().alias("dq_missing_pot_id"),
        pl.col("conveying_s").is_null().alias("dq_missing_conveying"),
        pl.col("source_id").is_null().alias("dq_missing_source_id"),
        (pl.col("source_id").is_not_null() & ~pl.col("source_id").str.contains(schema.source_id_regex))
        .fill_null(False)
        .alias("dq_invalid_source_id"),
        (
            pl.col("pot_id").is_not_null()
            & ~pl.col("pot_id").is_in(vessel_ops)
            & ~pl.col("pot_id").str.contains(schema.pot_id_regex)
        )
        .fill_null(False)
        .alias("dq_invalid_pot_id"),
        (pl.col("conveying_s") <= 0).fill_null(False).alias("dq_nonpositive_conveying"),
        (pl.col("conveying_s") > pl.col("elapsed_s") + 1.0).fill_null(False).alias("dq_conveying_exceeds_elapsed"),
        pl.col("ts_unparseable").alias("dq_ts_unparseable"),
        pl.col("ts_negative_elapsed").alias("dq_ts_negative_elapsed"),
        pl.col("ts_elapsed_implausible").alias("dq_ts_elapsed_implausible"),
    )
    optional = {
        "ts_scada_before_end": "dq_ts_scada_before_end",
        "ts_utc_offset_changed": "dq_ts_utc_offset_changed",
    }
    frame = frame.with_columns(
        [(pl.col(src) if src in frame.columns else pl.lit(False)).alias(dst) for src, dst in optional.items()]
    )
    frame = frame.with_columns(
        ((pl.col("forced_flag") == 1).fill_null(False) if "forced_flag" in frame.columns else pl.lit(False)).alias(
            "dq_plc_forced"
        ),
        ((pl.col("nofu_flag") == 1).fill_null(False) if "nofu_flag" in frame.columns else pl.lit(False)).alias(
            "dq_plc_nofu"
        ),
    )

    # Duplicates: exact rows within one file, then the same event across files.
    frame = frame.with_columns(
        pl.struct(data_columns).is_first_distinct().over("_source_file").not_().alias("dq_exact_duplicate")
    )
    first_file = (
        frame.filter(~pl.col("dq_exact_duplicate"))
        .sort("_source_file", "_source_row")
        .group_by(natural_key, maintain_order=True)
        .agg(pl.col("_source_file").first().alias("_first_file"))
    )
    frame = (
        frame.join(first_file, on=natural_key, how="left", nulls_equal=True)
        .with_columns(
            (
                ~pl.col("dq_exact_duplicate")
                & pl.col("_first_file").is_not_null()
                & (pl.col("_source_file") != pl.col("_first_file"))
            ).alias("dq_duplicate_export")
        )
        .drop("_first_file")
    )

    # Repeated exact values in the extreme tail (possible PLC time limits).
    limits = _suspected_limit_values(
        frame.filter(~pl.col("is_vessel_operation") & ~pl.col("dq_duplicate_export")),
        limit_tail_quantile,
        limit_min_repeats,
    )
    frame = frame.with_columns(
        (~pl.col("is_vessel_operation") & pl.col("conveying_s").round(3).is_in(limits.implode()))
        .fill_null(False)
        .alias("dq_duration_at_suspected_limit")
    )

    # Long conveying candidates, robust to the outliers themselves.
    median = pl.col("conveying_s").median().over("source_id", "pot_id")
    mad = (pl.col("conveying_s") - median).abs().median().over("source_id", "pot_id")
    modified_z = 0.6745 * (pl.col("conveying_s") - median) / mad
    frame = frame.with_columns(
        (~pl.col("is_vessel_operation") & (pl.col("conveying_s") > 0) & (modified_z > long_conveying_robust_z))
        .fill_null(False)
        .alias("dq_long_conveying_candidate")
    )

    # Overlapping pot conveying phases on the same sending source. Vessel
    # operations (VENT/FILL) are excluded: venting normally overlaps the end of
    # the preceding conveying.
    pot_phases = (
        frame.filter(~pl.col("is_vessel_operation") & ~pl.col("dq_duplicate_export"))
        .select("_record_id", "source_id", "conveying_phase_start_ts", "end_ts")
        .sort("source_id", "conveying_phase_start_ts", nulls_last=True)
        .with_columns(
            (pl.col("conveying_phase_start_ts") < pl.col("end_ts").shift(1).over("source_id") - pl.duration(seconds=1))
            .fill_null(False)
            .alias("dq_vessel_phase_overlap")
        )
        .select("_record_id", "dq_vessel_phase_overlap")
    )
    frame = frame.join(pot_phases, on="_record_id", how="left").with_columns(
        pl.col("dq_vessel_phase_overlap").fill_null(False)
    )

    reject_cols = [f"dq_{c.name}" for c in QUALITY_CHECKS if c.severity == "reject"]
    flag_cols = [f"dq_{c.name}" for c in QUALITY_CHECKS if c.severity == "flag"]
    reasons = (
        pl.concat_list(
            [pl.when(pl.col(c)).then(pl.lit(c.removeprefix("dq_"))).otherwise(None) for c in reject_cols + flag_cols]
        )
        .list.drop_nulls()
        .list.join(";")
    )
    return frame.with_columns(
        pl.when(pl.any_horizontal(reject_cols))
        .then(pl.lit("rejected"))
        .when(pl.any_horizontal(flag_cols))
        .then(pl.lit("flagged"))
        .otherwise(pl.lit("clean"))
        .alias("dq_status"),
        reasons.alias("dq_reasons"),
    ).sort("start_ts", "source_id", nulls_last=True)


def quality_summary(assessed: pl.DataFrame) -> pl.DataFrame:
    """Count records per quality check, split into pot events and vessel operations.

    Returns:
        One row per check with severity, description and counts.
    """
    rows = []
    for check in QUALITY_CHECKS:
        column = f"dq_{check.name}"
        mask = assessed.get_column(column)
        is_op = assessed.get_column("is_vessel_operation")
        rows.append(
            {
                "check": check.name,
                "severity": check.severity,
                "n_records": int(mask.sum()),
                "n_pot_events": int((mask & ~is_op).sum()),
                "n_vessel_operations": int((mask & is_op).sum()),
                "share_pct": round(100.0 * float(mask.mean() or 0.0), 3),
                "description": check.description,
            }
        )
    return pl.DataFrame(rows)


def split_by_status(assessed: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Split assessed events into (cleaned = clean + flagged, flagged, rejected)."""
    cleaned = assessed.filter(pl.col("dq_status") != "rejected")
    flagged = assessed.filter(pl.col("dq_status") == "flagged")
    rejected = assessed.filter(pl.col("dq_status") == "rejected")
    return cleaned, flagged, rejected
