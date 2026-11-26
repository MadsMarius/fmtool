"""Shared fixtures: small synthetic configurations and event frames.

The synthetic data below exists only to test the logic of individual
functions. It is never used in, or mixed with, the industrial analysis.
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from conveying.config import LineConfig, _parse_line  # noqa: E402

POTS = ("P003", "P002", "P001")


@pytest.fixture
def line() -> LineConfig:
    """A three-pot line conveyed P003 -> P001 every 3 h at hh:06."""
    return _parse_line(
        "TEST",
        {
            "description": "synthetic",
            "export_group": "G1",
            "source_ids": ["1000"],
            "excluded_source_ids": ["9000"],
            "section_ids": ["S1"],
            "expected_order": list(POTS),
            "pots_closest_to_furthest": list(POTS),
            "schedule": {
                "expected_cycle_interval_hours": 3.0,
                "expected_cycles_per_day": 8,
                "reference_cycle_start": datetime(2026, 1, 1, 0, 6),
                "lead_tolerance_minutes": 30.0,
                "delayed_start_minutes": 15.0,
            },
            "cycle_rules": {
                "ownership_method": "schedule",
                "inactivity_threshold_minutes": "auto",
                "expected_pots_per_cycle": 3,
            },
        },
    )


def make_event(
    start: datetime,
    pot: str,
    conveying_s: float = 120.0,
    wait_s: float = 10.0,
    source: str = "1000",
    section: str | None = "S1",
    row: int = 1,
    file: str = "f1.csv",
) -> dict[str, object]:
    """One decoded pot event (the columns the cycle code needs)."""
    end = start + timedelta(seconds=wait_s + conveying_s)
    return {
        "_source_file": file,
        "_source_row": row,
        "_export_group": "G1",
        "source_id": source,
        "pot_id": pot,
        "section_id": section,
        "start_ts": start,
        "end_ts": end,
        "conveying_s": conveying_s,
        "conveying_phase_start_ts": end - timedelta(seconds=conveying_s),
        "is_vessel_operation": pot in {"FILL", "VENT"},
        "dq_status": "clean",
        "dq_reasons": "",
        "dq_plc_nofu": False,
        "dq_plc_forced": False,
        "dq_long_conveying_candidate": False,
        "concurrent_station_conveyings": 0,
    }


def cycle_events(
    scheduled: datetime, pots: tuple[str, ...] = POTS, conveying_s: float = 120.0, offset_min: float = 0.3
) -> list[dict[str, object]]:
    """Events of one cycle conveyed back-to-back starting shortly after ``scheduled``."""
    events = []
    t = scheduled + timedelta(minutes=offset_min)
    for i, pot in enumerate(pots):
        event = make_event(t, pot, conveying_s=conveying_s, row=i)
        events.append(event)
        t = event["end_ts"] + timedelta(seconds=5)
    return events


def to_frame(rows: list[dict[str, object]]) -> pl.DataFrame:
    """Build a frame with millisecond datetimes from event dicts."""
    return pl.DataFrame(rows).with_columns(
        pl.col("start_ts", "end_ts", "conveying_phase_start_ts").cast(pl.Datetime("ms"))
    )
