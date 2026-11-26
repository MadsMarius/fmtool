"""Decoding and validation of PLC / SCADA timestamps.

The exports store the start date as an integer day count and start/end times
as integers. Which epoch and unit apply is *tested* against the independent
SCADA logging timestamp (:func:`diagnose_date_encoding`,
:func:`diagnose_time_encoding`) instead of assumed.

Definitions used throughout the project:

* ``conveying_s``      - the PLC-measured actual conveying duration.
* ``elapsed_s``        - wall-clock time from event start to event end.
* ``non_conveying_s``  - ``elapsed_s - conveying_s``. What this interval
  physically contains (queueing, vessel filling, pressurisation) is NOT
  assumed; section 05 only shows evidence about where it lies in time.
* ``scada_lag_s``      - SCADA logging time minus event end time.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl

from conveying.config import SchemaConfig

MS_PER_DAY = 86_400_000
_CANDIDATE_EPOCHS: dict[str, datetime] = {
    "1899-12-30 (Excel/OLE)": datetime(1899, 12, 30),
    "1900-01-01": datetime(1900, 1, 1),
    "1970-01-01 (Unix)": datetime(1970, 1, 1),
    "1980-01-01": datetime(1980, 1, 1),
    "1990-01-01 (Siemens S7 DATE)": datetime(1990, 1, 1),
    "2000-01-01": datetime(2000, 1, 1),
}


def parse_decimal(column: str, decimal_separator: str) -> pl.Expr:
    """Expression parsing a string column with a configurable decimal separator.

    Unparseable values become null (they are counted by the quality checks).
    """
    expr = pl.col(column).str.strip_chars()
    if decimal_separator != ".":
        expr = expr.str.replace_all(decimal_separator, ".", literal=True)
    return expr.cast(pl.Float64, strict=False)


def diagnose_time_encoding(values: pl.Series) -> pl.DataFrame:
    """Test which time-of-day encodings are compatible with integer values.

    Args:
        values: Integer-like time values (e.g. ``STR_TIME``).

    Returns:
        One row per candidate encoding with the share of values inside its valid
        range and the implied maximum time of day.
    """
    numeric = values.cast(pl.Int64, strict=False).drop_nulls()
    if numeric.len() == 0:
        return pl.DataFrame({"encoding": [], "share_in_range": [], "max_hours": []})
    vmax = float(numeric.max())
    candidates = {
        "ms_since_midnight": MS_PER_DAY,
        "s_since_midnight": 86_400,
        "minutes_since_midnight": 1_440,
    }
    rows = []
    for name, upper in candidates.items():
        in_range = ((numeric >= 0) & (numeric < upper)).mean()
        rows.append(
            {
                "encoding": name,
                "share_in_range": float(in_range),
                "max_hours": vmax / upper * 24.0,
                "spread_hours": (vmax - float(numeric.min())) / upper * 24.0,
            }
        )
    unix_share = float(((numeric > 946_684_800) & (numeric < 4_102_444_800)).mean())
    rows.append({"encoding": "unix_seconds", "share_in_range": unix_share, "max_hours": None, "spread_hours": None})
    return pl.DataFrame(rows)


def diagnose_date_encoding(day_numbers: pl.Series, reference_dates: pl.Series) -> pl.DataFrame:
    """Test candidate epochs for an integer day count against reference dates.

    An epoch is supported when ``epoch + days`` equals the reference (SCADA
    logging) date, or the day before (events that started before midnight and
    were logged after it).

    Args:
        day_numbers: Integer day counts (e.g. ``STR_DATE``).
        reference_dates: ``pl.Date`` series of the same length.

    Returns:
        One row per candidate epoch with match shares, sorted best first.
    """
    days = day_numbers.cast(pl.Int64, strict=False)
    frame = pl.DataFrame({"days": days, "ref": reference_dates}).drop_nulls()
    rows = []
    for label, epoch in _CANDIDATE_EPOCHS.items():
        decoded = frame.select((pl.lit(epoch.date()) + pl.duration(days=pl.col("days"))).alias("decoded"), "ref")
        same = (decoded["decoded"] == decoded["ref"]).mean()
        prev = (decoded["decoded"] == decoded["ref"] - timedelta(days=1)).mean()
        rows.append(
            {
                "epoch": label,
                "share_same_day": float(same or 0.0),
                "share_previous_day": float(prev or 0.0),
                "share_explained": float((same or 0.0) + (prev or 0.0)),
            }
        )
    return pl.DataFrame(rows).sort("share_explained", descending=True)


def _time_of_day_ms(column: str, encoding: str) -> pl.Expr:
    """Expression converting an encoded time-of-day column to milliseconds."""
    if encoding == "ms_since_midnight":
        return pl.col(column).cast(pl.Int64, strict=False)
    if encoding == "s_since_midnight":
        return (pl.col(column).cast(pl.Float64, strict=False) * 1000).round().cast(pl.Int64)
    if encoding == "time_string":
        parsed = pl.col(column).str.to_time("%H:%M:%S", strict=False)
        return (parsed.cast(pl.Int64) // 1_000_000).cast(pl.Int64)
    raise ValueError(f"Unsupported time_of_day_encoding {encoding!r}")


def _start_date(column: str, schema: SchemaConfig) -> pl.Expr:
    """Expression decoding the start date to ``pl.Date``."""
    if schema.start_date_encoding == "days_since_epoch":
        return pl.lit(schema.start_date_epoch.date()) + pl.duration(days=pl.col(column).cast(pl.Int64, strict=False))
    if schema.start_date_encoding == "date_string":
        return pl.col(column).str.to_date(schema.scada_date_format, strict=False)
    raise ValueError(f"Unsupported start_date_encoding {schema.start_date_encoding!r}")


def decode_timestamps(standard: pl.DataFrame, schema: SchemaConfig) -> pl.DataFrame:
    """Add typed timestamps, durations and timestamp-validity flags.

    Adds (when the source columns exist): ``scada_ts``, ``utc_ts``,
    ``utc_offset_min``, ``start_ts``, ``end_ts``, ``crosses_midnight``,
    ``conveying_s``, ``conveying_min``, ``elapsed_s``, ``non_conveying_s``,
    ``conveying_phase_start_ts`` (``end_ts - conveying_s``; evidence for this
    interpretation is shown in section 05), ``scada_lag_s`` and boolean flags
    ``ts_unparseable``, ``ts_negative_elapsed``, ``ts_elapsed_implausible``,
    ``ts_scada_before_end``, ``ts_utc_offset_changed``.

    Midnight handling: without an end date, the end is placed on the start date
    and moved to the next day when the end time of day is earlier than the start
    time of day. Events longer than 24 h cannot be represented and are caught
    by ``ts_elapsed_implausible``.

    Args:
        standard: Standardized all-string frame from :func:`schema.apply_mapping`.
        schema: Schema configuration with decoding rules.

    Returns:
        Frame with the added columns, original columns untouched.
    """
    frame = standard
    cols = set(frame.columns)
    new: list[pl.Expr] = []
    if {"scada_date", "scada_time"} <= cols:
        new.append(
            pl.concat_str(["scada_date", "scada_time"], separator=" ")
            .str.to_datetime(f"{schema.scada_date_format} {schema.scada_time_format}", strict=False)
            .cast(pl.Datetime("ms"))
            .alias("scada_ts")
        )
    if "utc_timestamp" in cols:
        new.append(
            pl.col("utc_timestamp")
            .str.to_datetime(schema.utc_timestamp_format, strict=False)
            .cast(pl.Datetime("ms"))
            .alias("utc_ts")
        )
    if "start_date" in cols:
        new.append(_start_date("start_date", schema).alias("start_date_decoded"))
    new.append(_time_of_day_ms("start_time", schema.time_of_day_encoding).alias("start_tod_ms"))
    new.append(_time_of_day_ms("end_time", schema.time_of_day_encoding).alias("end_tod_ms"))
    unit_factor = 60.0 if schema.conveying_duration_unit == "minutes" else 1.0
    new.append((parse_decimal("conveying_minutes", schema.decimal_separator) * unit_factor).alias("conveying_s"))
    frame = frame.with_columns(new)

    if "start_date_decoded" not in frame.columns:
        if "scada_ts" not in frame.columns:
            raise ValueError("Cannot build start timestamps: no start_date and no SCADA date mapped.")
        # Fallback: use the SCADA logging date; an end earlier than the start
        # time of day then implies the start was on the previous day.
        frame = frame.with_columns(
            pl.when(pl.col("end_tod_ms") < pl.col("start_tod_ms"))
            .then(pl.col("scada_ts").dt.date() - pl.duration(days=1))
            .otherwise(pl.col("scada_ts").dt.date())
            .alias("start_date_decoded")
        )

    frame = frame.with_columns(
        (pl.col("start_date_decoded").cast(pl.Datetime("ms")) + pl.duration(milliseconds=pl.col("start_tod_ms"))).alias(
            "start_ts"
        ),
    )
    if "end_date" in frame.columns:
        end_date = _start_date("end_date", schema)
        frame = frame.with_columns(
            (end_date.cast(pl.Datetime("ms")) + pl.duration(milliseconds=pl.col("end_tod_ms"))).alias("end_ts"),
            pl.lit(False).alias("crosses_midnight"),
        ).with_columns((pl.col("end_ts").dt.date() > pl.col("start_ts").dt.date()).alias("crosses_midnight"))
    else:
        same_day_end = pl.col("start_ts").dt.truncate("1d") + pl.duration(milliseconds=pl.col("end_tod_ms"))
        crosses = pl.col("end_tod_ms") < pl.col("start_tod_ms")
        frame = frame.with_columns(
            pl.when(crosses).then(same_day_end + pl.duration(days=1)).otherwise(same_day_end).alias("end_ts"),
            crosses.alias("crosses_midnight"),
        )

    frame = frame.with_columns(
        (pl.col("conveying_s") / 60.0).alias("conveying_min"),
        ((pl.col("end_ts") - pl.col("start_ts")).dt.total_milliseconds() / 1000.0).alias("elapsed_s"),
    ).with_columns(
        (pl.col("elapsed_s") - pl.col("conveying_s")).alias("non_conveying_s"),
        (
            pl.col("end_ts")
            - pl.duration(milliseconds=(pl.col("conveying_s").fill_null(0.0) * 1000).round().cast(pl.Int64))
        ).alias("conveying_phase_start_ts"),
    )

    flags = [
        (pl.col("start_ts").is_null() | pl.col("end_ts").is_null()).alias("ts_unparseable"),
        (pl.col("elapsed_s") < 0).fill_null(False).alias("ts_negative_elapsed"),
        (pl.col("elapsed_s") > schema.max_plausible_elapsed_hours * 3600)
        .fill_null(False)
        .alias("ts_elapsed_implausible"),
    ]
    if "scada_ts" in frame.columns:
        frame = frame.with_columns(
            ((pl.col("scada_ts") - pl.col("end_ts")).dt.total_milliseconds() / 1000.0).alias("scada_lag_s")
        )
        flags.append(
            (pl.col("scada_lag_s") < -schema.scada_lag_tolerance_s).fill_null(False).alias("ts_scada_before_end")
        )
    if {"scada_ts", "utc_ts"} <= set(frame.columns):
        offset_min = (((pl.col("scada_ts") - pl.col("utc_ts")).dt.total_seconds() / 900.0).round() * 15).cast(pl.Int32)
        frame = frame.with_columns(offset_min.alias("utc_offset_min"))
        group_cols = ["_export_group"] if "_export_group" in frame.columns else []
        frame = frame.sort([*group_cols, "scada_ts"], nulls_last=True)
        previous_offset = pl.col("utc_offset_min").shift(1)
        if group_cols:
            previous_offset = previous_offset.over(group_cols)
        frame = frame.with_columns(
            (pl.col("utc_offset_min") != previous_offset).fill_null(False).alias("ts_utc_offset_changed")
        )
        frame = frame.with_columns(
            (pl.col("start_ts") - pl.duration(minutes=pl.col("utc_offset_min"))).alias("start_utc"),
            (pl.col("end_ts") - pl.duration(minutes=pl.col("utc_offset_min"))).alias("end_utc"),
        )
    return frame.with_columns(flags)


def conveying_phase_evidence(events: pl.DataFrame, source_id: str, fill_destination: str = "FILL") -> pl.DataFrame:
    """Evidence that ``conveying_s`` is the *final* phase of each event.

    For one sending vessel, the implied conveying phase start
    (``end_ts - conveying_s``) of every pot event is compared with the end of
    the most recent vessel FILL event. If the conveying phase systematically
    begins *after* the preceding fill ended, while the event ``start_ts`` lies
    *before* it, the non-conveying part of the event precedes conveying.

    Returns:
        One row per pot with median seconds between fill end and implied
        conveying start, minimum of that gap, median ``non_conveying_s`` and the
        count of implied conveying phases overlapping the previous one.
    """
    vessel = events.filter(pl.col("source_id") == source_id).sort("start_ts")
    fills = (
        vessel.filter(pl.col("pot_id") == fill_destination)
        .select(pl.col("end_ts").alias("fill_end_ts"))
        .drop_nulls()
        .sort("fill_end_ts")
    )
    pots = vessel.filter(pl.col("pot_id") != fill_destination).filter(pl.col("pot_id") != "VENT")
    pots = pots.sort("conveying_phase_start_ts").with_columns(
        (pl.col("conveying_phase_start_ts") < pl.col("end_ts").shift(1)).fill_null(False).alias("phase_overlap")
    )
    joined = pots.join_asof(fills, left_on="conveying_phase_start_ts", right_on="fill_end_ts", strategy="backward")
    return (
        joined.with_columns(
            ((pl.col("conveying_phase_start_ts") - pl.col("fill_end_ts")).dt.total_milliseconds() / 1000).alias(
                "s_after_fill_end"
            )
        )
        .group_by("pot_id")
        .agg(
            pl.len().alias("n_events"),
            pl.col("s_after_fill_end").median().alias("median_s_after_fill_end"),
            pl.col("s_after_fill_end").min().alias("min_s_after_fill_end"),
            pl.col("non_conveying_s").median().alias("median_non_conveying_s"),
            pl.col("conveying_s").median().alias("median_conveying_s"),
            pl.col("phase_overlap").sum().alias("n_phase_overlaps"),
        )
        .sort("pot_id")
    )


def summarize_numeric(values: np.ndarray) -> dict[str, float]:
    """Small helper returning min / P1 / median / P99 / max of a numeric array."""
    clean = values[np.isfinite(values)]
    if clean.size == 0:
        return {"min": np.nan, "p01": np.nan, "median": np.nan, "p99": np.nan, "max": np.nan}
    return {
        "min": float(clean.min()),
        "p01": float(np.percentile(clean, 1)),
        "median": float(np.median(clean)),
        "p99": float(np.percentile(clean, 99)),
        "max": float(clean.max()),
    }
