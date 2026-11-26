"""Tests for cycle ownership, missing pots, repeats, missing cycles and features."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from conveying.cycles import (
    add_inactivity_gaps,
    assign_cycles,
    derive_inactivity_threshold,
    expected_schedule_grid,
    scheduled_cycle_start,
)
from conveying.features import build_cycle_table, concurrent_conveyings
from tests.conftest import cycle_events, make_event, to_frame

DAY = datetime(2026, 10, 4)


def _cycles(line, rows):
    events = to_frame(rows)
    assigned = assign_cycles(events, line, inactivity_threshold_minutes=30.0)
    grid = expected_schedule_grid(line, DAY, DAY + timedelta(days=1))
    empty = events.clear()
    return assigned, build_cycle_table(assigned, empty, empty, grid, line, [])


def test_schedule_assignment_with_lead_tolerance_and_midnight() -> None:
    frame = pl.DataFrame(
        {
            "ts": [
                datetime(2026, 10, 4, 2, 50),  # 16 min before 03:06 -> belongs to 03:06
                datetime(2026, 10, 4, 2, 30),  # 36 min before -> previous cycle 00:06
                datetime(2026, 10, 4, 23, 30),  # 36 min before 00:06 -> cycle 21:06
                datetime(2026, 10, 4, 23, 59),  # 7 min before 00:06 -> next day's 00:06 cycle
            ]
        }
    ).with_columns(pl.col("ts").cast(pl.Datetime("ms")))
    result = frame.select(scheduled_cycle_start("ts", datetime(2026, 1, 1, 0, 6), 3.0, 30.0).alias("s"))
    assert result["s"].to_list() == [
        datetime(2026, 10, 4, 3, 6),
        datetime(2026, 10, 4, 0, 6),
        datetime(2026, 10, 4, 21, 6),
        datetime(2026, 10, 5, 0, 6),
    ]


def test_inactivity_gap_uses_latest_previous_end() -> None:
    long_event = make_event(DAY, "P003", conveying_s=600)
    short_event = make_event(DAY + timedelta(minutes=1), "P002", conveying_s=30)
    next_event = make_event(DAY + timedelta(minutes=12), "P001", conveying_s=30)
    gaps = add_inactivity_gaps(to_frame([long_event, short_event, next_event]))["gap_before_min"].to_list()
    # The third event starts 12 min after DAY; the long event ended at 10m10s,
    # so the gap is 1m50s - NOT measured from the short event's end.
    assert gaps[2] == pytest.approx(12 - 610 / 60)


def test_complete_cycles_are_comparable(line) -> None:
    rows = cycle_events(DAY + timedelta(minutes=6)) + cycle_events(DAY + timedelta(hours=3, minutes=6))
    assigned, cycles = _cycles(line, rows)
    observed = cycles.filter(pl.col("n_events") > 0)
    assert observed.height == 2
    assert observed["is_comparable"].all()
    assert observed["total_conveying_min"].to_list() == [6.0, 6.0]
    assert not assigned["ownership_ambiguous"].any()
    assert int(assigned["sequence_deviation"].sum()) == 0


def test_missing_pot_is_reported_and_not_comparable(line) -> None:
    rows = cycle_events(DAY + timedelta(minutes=6), pots=("P003", "P001"))
    _, cycles = _cycles(line, rows)
    row = cycles.filter(pl.col("n_events") > 0).row(0, named=True)
    assert row["missing_pots"] == "P002"
    assert row["n_missing_pots"] == 1
    assert row["is_complete"] is False
    assert row["is_comparable"] is False
    assert "missing_pots" in row["comparable_exclusion_reason"]


def test_repeated_conveying_is_kept_and_flagged(line) -> None:
    rows = cycle_events(DAY + timedelta(minutes=6), pots=("P003", "P002", "P002", "P001"))
    assigned, cycles = _cycles(line, rows)
    row = cycles.filter(pl.col("n_events") > 0).row(0, named=True)
    assert row["n_events"] == 4
    assert row["repeated_pots"] == "P002"
    assert row["is_complete"] is True
    assert row["is_comparable"] is False
    assert assigned.filter(pl.col("pot_id") == "P002")["repeat_index"].to_list() == [0, 1]


def test_missing_cycles_appear_with_zero_events(line) -> None:
    rows = cycle_events(DAY + timedelta(minutes=6)) + cycle_events(DAY + timedelta(hours=9, minutes=6))
    _, cycles = _cycles(line, rows)
    observable = cycles.filter(pl.col("fully_observable"))
    missing = observable.filter(pl.col("is_missing_cycle"))["scheduled_start"].to_list()
    assert datetime(2026, 10, 4, 3, 6) in missing
    assert datetime(2026, 10, 4, 6, 6) in missing
    assert datetime(2026, 10, 4, 9, 6) not in missing


def test_out_of_sequence_conveying_counts_as_deviation(line) -> None:
    rows = cycle_events(DAY + timedelta(minutes=6), pots=("P003", "P001", "P002"))
    assigned, cycles = _cycles(line, rows)
    assert int(assigned["sequence_deviation"].sum()) >= 1
    assert cycles.filter(pl.col("n_events") > 0)["n_sequence_deviations"][0] >= 1
    # The sequence method sees a restart (P001 -> P002 is a decrease in position).
    assert assigned["amb_split_sequence"].any()


def test_threshold_derivation_separates_within_and_between_gaps() -> None:
    gaps = np.array([0.05, 0.08, 0.1, 0.07, 95.0, 97.0, 99.0])
    threshold = derive_inactivity_threshold(gaps)
    assert 0.1 < threshold.threshold_minutes < 95.0
    assert threshold.separation_ratio > 100


def test_concurrency_counts_overlaps_excluding_self() -> None:
    a = make_event(DAY, "P003", conveying_s=100, wait_s=0)
    b = make_event(DAY + timedelta(seconds=50), "B001", conveying_s=100, wait_s=0, source="2000")
    c = make_event(DAY + timedelta(seconds=500), "C001", conveying_s=10, wait_s=0, source="3000")
    frame = to_frame([a, b, c])
    counts = concurrent_conveyings(frame, frame).to_list()
    assert counts == [1, 1, 0]
