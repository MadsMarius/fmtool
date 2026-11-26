"""File discovery and robust ingestion of SCADA CSV / Parquet exports.

Every raw value is loaded as a string so that type problems surface during
explicit decoding (section 05) instead of being silently coerced by a reader.
Each record keeps its source file name and data-row number for traceability.
Nothing is discarded silently: rejected files and rows are returned in
dedicated report tables.
"""

from __future__ import annotations

import csv
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import polars as pl

LINEAGE_COLUMNS: tuple[str, ...] = ("_source_file", "_source_row", "_export_group")
_DELIMITER_CANDIDATES: tuple[str, ...] = (";", ",", "\t", "|")


@dataclass(frozen=True)
class IngestionResult:
    """Output of :func:`ingest_directory`.

    Attributes:
        raw: All accepted rows, every value as ``pl.String``, plus lineage columns.
        file_report: One row per discovered file with status and counts.
        rejected_rows: Rows that could not be parsed (ragged lines), with reasons.
    """

    raw: pl.DataFrame
    file_report: pl.DataFrame
    rejected_rows: pl.DataFrame


def discover_files(raw_dir: Path, patterns: tuple[str, ...], recursive: bool) -> list[Path]:
    """List export files below ``raw_dir`` matching any glob pattern.

    Args:
        raw_dir: Directory to search.
        patterns: Glob patterns such as ``("*.csv", "*.parquet")``.
        recursive: Search sub-directories as well.

    Returns:
        Sorted, de-duplicated list of matching file paths.

    Raises:
        FileNotFoundError: If ``raw_dir`` does not exist.
    """
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw data directory does not exist: {raw_dir}")
    found: set[Path] = set()
    for pattern in patterns:
        matches = raw_dir.rglob(pattern) if recursive else raw_dir.glob(pattern)
        found.update(path for path in matches if path.is_file())
    return sorted(found)


def file_sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file (used to detect duplicate exports)."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sniff_delimiter(header_line: str) -> str:
    """Detect the field delimiter from a header line.

    Uses :class:`csv.Sniffer` and falls back to the most frequent candidate.

    Args:
        header_line: First line of the file.

    Returns:
        The delimiter character.

    Raises:
        ValueError: If no candidate delimiter occurs in the header.
    """
    try:
        return csv.Sniffer().sniff(header_line, delimiters="".join(_DELIMITER_CANDIDATES)).delimiter
    except csv.Error:
        counts = {candidate: header_line.count(candidate) for candidate in _DELIMITER_CANDIDATES}
        best = max(counts, key=counts.__getitem__)
        if counts[best] == 0:
            raise ValueError("No known delimiter found in header line.") from None
        return best


def parse_header(header_line: str, delimiter: str, quote_char: str) -> list[str]:
    """Split a header line into stripped column names, honouring quotes."""
    reader = csv.reader([header_line], delimiter=delimiter, quotechar=quote_char)
    return [name.strip() for name in next(reader)]


def export_group_from_name(file_name: str, regex: str) -> str | None:
    """Extract the export group (e.g. ``DPS_1``) from a file name via a named regex group."""
    if not regex:
        return None
    match = re.search(regex, file_name)
    return match.group("group") if match else None


def _read_csv_fast(
    path: Path, header: list[str], delimiter: str, quote_char: str, encoding: str
) -> tuple[pl.DataFrame, str]:
    """Read a CSV with Polars, dropping a trailing all-empty column if present.

    SCADA exports often end every data row with a delimiter, producing one more
    field than the header. That extra field is only dropped when it is entirely
    empty; otherwise a ``ValueError`` is raised so the caller can fall back to
    the line-level parser.

    Returns:
        Tuple of (frame with header names, note describing any repair).
    """
    frame = pl.read_csv(
        path,
        separator=delimiter,
        quote_char=quote_char or None,
        has_header=False,
        skip_rows=1,
        infer_schema=False,
        encoding="utf8-lossy" if encoding.lower() in {"utf8", "utf-8"} else encoding,
    )
    note = ""
    if frame.width == len(header) + 1:
        extra = frame.get_column(frame.columns[-1])
        if extra.drop_nulls().str.strip_chars().str.len_chars().sum() != 0:
            raise ValueError("Data rows contain one more non-empty field than the header.")
        frame = frame.drop(frame.columns[-1])
        note = "trailing delimiter on data rows (empty extra field dropped)"
    if frame.width != len(header):
        raise ValueError(f"Header has {len(header)} fields but rows have {frame.width}.")
    frame.columns = header
    return frame.with_row_index("_source_row", offset=1), note


def _read_csv_line_level(
    path: Path, header: list[str], delimiter: str, encoding: str
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Fallback parser for ragged files: split each line and reject bad rows.

    Rows whose field count differs from the header (allowing one trailing empty
    field) are returned as rejected instead of being truncated silently.
    Limitation: delimiters inside quoted values are not supported here.

    Returns:
        Tuple of (accepted frame, rejected rows with reason).
    """
    lines = pl.read_csv(
        path,
        separator="\x1f",
        quote_char=None,
        has_header=False,
        skip_rows=1,
        infer_schema=False,
        new_columns=["_line"],
        encoding="utf8-lossy" if encoding.lower() in {"utf8", "utf-8"} else encoding,
    ).with_row_index("_source_row", offset=1)
    n_fields = len(header)
    parts = (
        lines.with_columns(
            pl.col("_line").str.strip_chars_end("\r").str.strip_suffix(delimiter).alias("_trimmed"),
        )
        .with_columns(
            pl.col("_trimmed").str.split(delimiter).alias("_fields"),
        )
        .with_columns(pl.col("_fields").list.len().alias("_n_fields"))
    )
    good = parts.filter(pl.col("_n_fields") == n_fields)
    bad = parts.filter(pl.col("_n_fields") != n_fields).select(
        "_source_row",
        pl.col("_line").alias("raw_line"),
        pl.format("expected {} fields, found {}", pl.lit(n_fields), pl.col("_n_fields")).alias("reason"),
    )
    accepted = good.select(
        "_source_row",
        *[
            pl.col("_fields").list.get(i).str.strip_chars().str.strip_chars('"').alias(name)
            for i, name in enumerate(header)
        ],
    )
    return accepted, bad


def _read_one_file(
    path: Path,
    delimiter_setting: str,
    quote_char: str,
    encoding: str,
) -> tuple[pl.DataFrame | None, pl.DataFrame, dict[str, object]]:
    """Read one CSV or Parquet file into an all-string frame.

    Returns:
        Tuple of (frame or None when the file is unusable, rejected rows, report row).
    """
    empty_rejects = pl.DataFrame(schema={"_source_row": pl.UInt32, "raw_line": pl.String, "reason": pl.String})
    report: dict[str, object] = {
        "file_name": path.name,
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "delimiter": None,
        "n_columns": 0,
        "n_rows_loaded": 0,
        "n_rows_rejected": 0,
        "status": "loaded",
        "message": "",
    }
    if path.stat().st_size == 0:
        report.update(status="empty", message="file has zero bytes")
        return None, empty_rejects, report

    if path.suffix.lower() == ".parquet":
        try:
            frame = pl.read_parquet(path)
        except (pl.exceptions.ComputeError, OSError) as error:
            report.update(status="rejected", message=f"unreadable parquet: {error}")
            return None, empty_rejects, report
        frame = frame.select(pl.all().cast(pl.String)).with_row_index("_source_row", offset=1)
        report.update(n_columns=frame.width - 1, n_rows_loaded=frame.height)
        return frame, empty_rejects, report

    with path.open("r", encoding=encoding, errors="replace", newline="") as handle:
        header_line = handle.readline().rstrip("\r\n")
    if not header_line.strip():
        report.update(status="empty", message="no header line")
        return None, empty_rejects, report
    try:
        delimiter = sniff_delimiter(header_line) if delimiter_setting == "auto" else delimiter_setting
    except ValueError as error:
        report.update(status="rejected", message=str(error))
        return None, empty_rejects, report
    header = parse_header(header_line, delimiter, quote_char)
    report.update(delimiter=delimiter, n_columns=len(header))
    if len(set(header)) != len(header):
        report.update(status="rejected", message=f"duplicate column names in header: {header}")
        return None, empty_rejects, report

    rejects = empty_rejects
    try:
        frame, note = _read_csv_fast(path, header, delimiter, quote_char, encoding)
    except (pl.exceptions.ComputeError, pl.exceptions.NoDataError, ValueError) as error:
        if isinstance(error, pl.exceptions.NoDataError):
            report.update(status="empty", message="header only, no data rows")
            return None, empty_rejects, report
        frame, rejects = _read_csv_line_level(path, header, delimiter, encoding)
        note = f"fast parser failed ({type(error).__name__}: {error}); line-level fallback used"
    if frame.height == 0:
        report.update(status="empty", message="header only, no data rows")
        return None, rejects, report
    report.update(n_rows_loaded=frame.height, n_rows_rejected=rejects.height, message=note)
    return frame, rejects, report


def ingest_directory(
    raw_dir: Path,
    patterns: tuple[str, ...],
    recursive: bool,
    delimiter: str,
    quote_char: str,
    encoding: str,
    export_group_regex: str,
) -> IngestionResult:
    """Load every export file in ``raw_dir`` into one all-string frame.

    Byte-identical files (same SHA-256) are loaded only once and reported as
    ``duplicate_file``. Schema differences between files are harmonized with a
    diagonal concatenation (missing columns become null) and reported.

    Args:
        raw_dir: Directory containing the exports.
        patterns: File glob patterns.
        recursive: Whether to search sub-directories.
        delimiter: ``"auto"`` or an explicit delimiter.
        quote_char: CSV quote character.
        encoding: Text encoding of CSV files.
        export_group_regex: Regex with named group ``group`` applied to file names.

    Returns:
        An :class:`IngestionResult` with data, file report and rejected rows.

    Raises:
        FileNotFoundError: If no file could be loaded at all.
    """
    files = discover_files(raw_dir, patterns, recursive)
    frames: list[pl.DataFrame] = []
    reports: list[dict[str, object]] = []
    rejected: list[pl.DataFrame] = []
    seen_hashes: dict[str, str] = {}
    for path in files:
        digest = file_sha256(path)
        if digest in seen_hashes:
            reports.append(
                {
                    "file_name": path.name,
                    "path": str(path),
                    "size_bytes": path.stat().st_size,
                    "delimiter": None,
                    "n_columns": 0,
                    "n_rows_loaded": 0,
                    "n_rows_rejected": 0,
                    "status": "duplicate_file",
                    "message": f"byte-identical to {seen_hashes[digest]}",
                }
            )
            continue
        seen_hashes[digest] = path.name
        frame, rejects, report = _read_one_file(path, delimiter, quote_char, encoding)
        group = export_group_from_name(path.name, export_group_regex)
        report["export_group"] = group
        report["sha256"] = digest
        reports.append(report)
        if rejects.height:
            rejected.append(rejects.with_columns(pl.lit(path.name).alias("_source_file")))
        if frame is None:
            continue
        frames.append(
            frame.with_columns(
                pl.lit(path.name).alias("_source_file"),
                pl.lit(group, dtype=pl.String).alias("_export_group"),
            )
        )
    if not frames:
        raise FileNotFoundError(f"No loadable export files found in {raw_dir}.")
    raw = pl.concat(frames, how="diagonal")
    union = [c for c in raw.columns if c not in LINEAGE_COLUMNS]
    report_frame = pl.DataFrame(reports, infer_schema_length=None)
    missing_per_file = []
    for frame in frames:
        name = frame.get_column("_source_file")[0]
        missing = sorted(set(union) - set(frame.columns))
        missing_per_file.append({"file_name": name, "missing_columns": ", ".join(missing)})
    report_frame = report_frame.join(
        pl.DataFrame(missing_per_file, schema={"file_name": pl.String, "missing_columns": pl.String}),
        on="file_name",
        how="left",
    )
    rejected_frame = (
        pl.concat(rejected, how="diagonal")
        if rejected
        else pl.DataFrame(
            schema={
                "_source_row": pl.UInt32,
                "raw_line": pl.String,
                "reason": pl.String,
                "_source_file": pl.String,
            }
        )
    )
    ordered = ["_source_file", "_source_row", "_export_group", *union]
    return IngestionResult(raw=raw.select(ordered), file_report=report_frame, rejected_rows=rejected_frame)


def export_coverage(raw_with_ts: pl.DataFrame, ts_column: str) -> pl.DataFrame:
    """Summarize time coverage per file and export group, and gaps between files.

    Args:
        raw_with_ts: Frame with ``_source_file``, ``_export_group`` and a datetime column.
        ts_column: Name of the datetime column (e.g. the SCADA logging timestamp).

    Returns:
        One row per file with first/last timestamp, rows, and the gap (minutes) to
        the previous file of the same export group (negative = overlap).
    """
    return (
        raw_with_ts.group_by("_export_group", "_source_file")
        .agg(
            pl.col(ts_column).min().alias("first_timestamp"),
            pl.col(ts_column).max().alias("last_timestamp"),
            pl.len().alias("n_rows"),
        )
        .sort("_export_group", "first_timestamp")
        .with_columns(
            (
                (pl.col("first_timestamp") - pl.col("last_timestamp").shift(1).over("_export_group")).dt.total_seconds()
                / 60.0
            ).alias("gap_to_previous_file_min")
        )
    )
