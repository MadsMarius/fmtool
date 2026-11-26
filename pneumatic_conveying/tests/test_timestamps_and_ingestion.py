"""Tests for ingestion, timestamp decoding and midnight handling."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import polars as pl
import pytest

from conveying.config import find_project_root, load_schema_config
from conveying.ingestion import ingest_directory, sniff_delimiter
from conveying.quality import type_identifiers
from conveying.schema import apply_mapping
from conveying.timestamps import decode_timestamps, diagnose_date_encoding, diagnose_time_encoding

HEADER = (
    '"ID";"SCADA_DATE";"SCADA_TIME";"STR_DATE";"STR_TIME";"EN_TIME";"CONV_TIME";"FEED_FROM";'
    '"FEED_FROM_IDX";"FEED_TO";"FEED_TO_IDX";"SECTI";"SECTI_IDX";"FORC";"NOFU";"LastAccess[UTC]"'
)
# 13425 days after 1990-01-01 = 2026-10-04. 300158 ms = 00:05:00.158.
ROW_NORMAL = '1;"04.10.2026";"00:07:35";13425;300158;415926;1,75833333333333;"1100";1;"FILL";1001;"    ";0;0;0;03.10.2026 22.07.35;'
# Starts 23:58:23.491 on 2026-10-04, ends 00:00:15.695 on 2026-10-05.
ROW_MIDNIGHT = (
    '2;"05.10.2026";"00:00:18";13425;86303491;15695;1,87;"1100";1;"A015";15;"A1AL";1;0;0;04.10.2026 22.00.18;'
)


@pytest.fixture
def schema():
    """Project schema configuration (the real mapping file)."""
    return load_schema_config(find_project_root(Path(__file__).parent))


def _write(path: Path, lines: list[str]) -> Path:
    path.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")
    return path


def test_sniff_semicolon() -> None:
    assert sniff_delimiter(HEADER) == ";"


def test_ingestion_handles_trailing_delimiter_empty_and_duplicate_files(tmp_path: Path, schema) -> None:
    _write(tmp_path / "a.csv", [HEADER, ROW_NORMAL, ROW_MIDNIGHT])
    _write(tmp_path / "copy_of_a.csv", [HEADER, ROW_NORMAL, ROW_MIDNIGHT])
    (tmp_path / "empty.csv").write_text("", encoding="utf-8")
    _write(tmp_path / "header_only.csv", [HEADER])
    result = ingest_directory(tmp_path, ("*.csv",), False, "auto", '"', "utf8", "")
    statuses = dict(zip(result.file_report["file_name"], result.file_report["status"], strict=True))
    assert statuses["a.csv"] == "loaded"
    assert statuses["copy_of_a.csv"] == "duplicate_file"
    assert statuses["empty.csv"] == "empty"
    assert statuses["header_only.csv"] == "empty"
    assert result.raw.height == 2
    assert result.raw["_source_file"].unique().to_list() == ["a.csv"]
    assert "CONV_TIME" in result.raw.columns


def test_ragged_rows_are_rejected_not_truncated(tmp_path: Path) -> None:
    bad = ROW_NORMAL.rstrip(";") + ";EXTRA;MORE;"
    _write(tmp_path / "ragged.csv", [HEADER, ROW_NORMAL, bad])
    result = ingest_directory(tmp_path, ("*.csv",), False, ";", '"', "utf8", "")
    assert result.raw.height == 1
    assert result.rejected_rows.height == 1
    assert "expected 16 fields" in result.rejected_rows["reason"][0]


def _decoded(tmp_path: Path, schema) -> pl.DataFrame:
    _write(tmp_path / "a.csv", [HEADER, ROW_NORMAL, ROW_MIDNIGHT])
    raw = ingest_directory(tmp_path, ("*.csv",), False, "auto", '"', "utf8", "").raw
    return decode_timestamps(type_identifiers(apply_mapping(schema, raw)), schema).sort("_source_row")


def test_ms_since_midnight_and_epoch_1990(tmp_path: Path, schema) -> None:
    frame = _decoded(tmp_path, schema)
    first = frame.row(0, named=True)
    assert first["start_ts"] == datetime(2026, 10, 4, 0, 5, 0, 158000)
    assert first["end_ts"] == datetime(2026, 10, 4, 0, 6, 55, 926000)
    assert first["conveying_s"] == pytest.approx(105.5, abs=1e-6)
    assert first["elapsed_s"] == pytest.approx(115.768, abs=1e-6)
    assert first["utc_offset_min"] == 120


def test_midnight_crossing_moves_end_to_next_day(tmp_path: Path, schema) -> None:
    second = _decoded(tmp_path, schema).row(1, named=True)
    assert second["crosses_midnight"] is True
    assert second["start_ts"].date() == date(2026, 10, 4)
    assert second["end_ts"] == datetime(2026, 10, 5, 0, 0, 15, 695000)
    assert second["elapsed_s"] == pytest.approx(112.204, abs=1e-6)
    assert second["ts_negative_elapsed"] is False
    assert second["scada_lag_s"] >= 0


def test_encoding_diagnostics_identify_ms_and_1990() -> None:
    times = pl.Series([300158, 86_303_491, 15_695, 43_200_000])
    diag = diagnose_time_encoding(times)
    best = diag.sort("share_in_range", descending=True).row(0, named=True)
    assert best["encoding"] == "ms_since_midnight"
    days = pl.Series([13425, 13425, 13426])
    refs = pl.Series([date(2026, 10, 4), date(2026, 10, 5), date(2026, 10, 5)])
    epochs = diagnose_date_encoding(days, refs)
    top = epochs.row(0, named=True)
    assert top["epoch"].startswith("1990-01-01")
    assert top["share_explained"] == pytest.approx(1.0)
