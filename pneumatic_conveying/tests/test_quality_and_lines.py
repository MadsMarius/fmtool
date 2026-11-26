"""Tests for duplicate detection, retention of abnormal events and source filtering."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from conveying.config import find_project_root, load_schema_config
from conveying.lines import select_line_events
from conveying.quality import assess_quality
from tests.conftest import make_event, to_frame


@pytest.fixture
def schema():
    return load_schema_config(find_project_root(Path(__file__).parent))


def _assessable(rows: list[dict[str, object]]) -> pl.DataFrame:
    """Add the decoded-timestamp columns ``assess_quality`` expects."""
    return (
        to_frame(rows)
        .with_columns(
            ((pl.col("end_ts") - pl.col("start_ts")).dt.total_milliseconds() / 1000).alias("elapsed_s"),
            pl.lit(False).alias("ts_unparseable"),
            pl.lit(False).alias("ts_negative_elapsed"),
            pl.lit(False).alias("ts_elapsed_implausible"),
            pl.lit(0).alias("forced_flag"),
            pl.lit(0).alias("nofu_flag"),
        )
        .drop("is_vessel_operation", "dq_status", "dq_reasons", "dq_plc_nofu", "dq_plc_forced")
    )


def _normal_rows(n: int = 30) -> list[dict[str, object]]:
    t0 = datetime(2026, 10, 4, 0, 6)
    return [make_event(t0 + timedelta(minutes=5 * i), "A001", 100 + (i % 5), row=i) for i in range(n)]


def test_exact_duplicate_within_file_is_rejected(schema) -> None:
    rows = _normal_rows()
    rows.append({**rows[3]})  # identical row, same file
    result = assess_quality(_assessable(rows), schema)
    assert int(result["dq_exact_duplicate"].sum()) == 1
    assert result.filter(pl.col("dq_status") == "rejected").height == 1


def test_same_event_in_two_exports_is_rejected_once(schema) -> None:
    rows = _normal_rows()
    rows.append({**rows[5], "_source_file": "f2.csv", "_source_row": 99})
    result = assess_quality(_assessable(rows), schema)
    dup = result.filter(pl.col("dq_duplicate_export"))
    assert dup.height == 1
    assert dup["_source_file"][0] == "f2.csv"


def test_legitimate_repeat_with_different_start_is_not_a_duplicate(schema) -> None:
    rows = _normal_rows()
    rows.append({**rows[5], "start_ts": rows[5]["start_ts"] + timedelta(seconds=1), "_source_row": 100})
    result = assess_quality(_assessable(rows), schema)
    assert int(result["dq_duplicate_export"].sum()) == 0
    assert int(result["dq_exact_duplicate"].sum()) == 0


def test_long_and_zero_conveyings_are_flagged_not_rejected(schema) -> None:
    rows = _normal_rows()
    rows.append(make_event(datetime(2026, 10, 5, 3, 0), "A001", conveying_s=900.0, row=200))
    rows.append(make_event(datetime(2026, 10, 5, 4, 0), "A001", conveying_s=0.0, row=201))
    result = assess_quality(_assessable(rows), schema)
    long_row = result.filter(pl.col("conveying_s") == 900.0).row(0, named=True)
    zero_row = result.filter(pl.col("conveying_s") == 0.0).row(0, named=True)
    assert long_row["dq_status"] == "flagged" and long_row["dq_long_conveying_candidate"]
    assert zero_row["dq_status"] == "flagged" and zero_row["dq_nonpositive_conveying"]


def test_source_filtering_separates_excluded_and_unexpected(line) -> None:
    t0 = datetime(2026, 10, 4, 0, 6)
    rows = [
        make_event(t0, "P003"),
        make_event(t0, "P002", source="9000", section="S1FL"),  # excluded material source
        make_event(t0, "X999"),  # target source, pot not on line
        make_event(t0, "P001", section="OTHER"),  # target source, unexpected section
        make_event(t0, "FILL", section=None),
        make_event(t0, "P001", source=None),  # unknown source
    ]
    frame = to_frame(rows)
    split = select_line_events(frame, line)
    assert split.pot_events.height == 1
    assert split.vessel_operations.height == 1
    assert split.excluded_source_events.height == 2  # 9000 and the null source
    assert split.unexpected_target_events.height == 2
    assert "9000" not in split.pot_events["source_id"].to_list()
