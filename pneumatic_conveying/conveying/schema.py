"""Schema inspection, automatic mapping suggestions and explicit mapping.

The automatic suggestions are *advisory only*. The analysis always uses the
mapping in ``config/schema_mapping.toml``; :func:`compare_mapping` reports any
disagreement between the configured mapping and the content-based suggestion
so that a human can resolve it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import polars as pl

from conveying.config import SchemaConfig
from conveying.ingestion import LINEAGE_COLUMNS


class SchemaMappingError(ValueError):
    """Raised when the configured mapping does not match the raw data."""


_DATE_PATTERN = r"^\d{1,2}\.\d{1,2}\.\d{4}$"
_TIME_PATTERN = r"^\d{1,2}:\d{2}:\d{2}$"
_DATETIME_PATTERN = r"^\d{1,2}\.\d{1,2}\.\d{4}[ T]\d{1,2}[.:]\d{2}[.:]\d{2}$"


def profile_columns(raw: pl.DataFrame, decimal_separator: str) -> pl.DataFrame:
    """Profile every raw (string) column.

    Reports null and blank counts, distinct values, examples, numeric parse
    rates and an inferred kind (integer / decimal / date / time / datetime /
    text) based on the share of values matching each pattern.

    Args:
        raw: Ingested all-string frame.
        decimal_separator: Decimal separator used for numeric parsing.

    Returns:
        One row per raw column.
    """
    rows: list[dict[str, object]] = []
    data_columns = [c for c in raw.columns if c not in LINEAGE_COLUMNS]
    for name in data_columns:
        col = raw.get_column(name)
        stripped = col.str.strip_chars()
        non_blank = stripped.filter(stripped.is_not_null() & (stripped != ""))
        n_non_blank = non_blank.len()
        numeric = non_blank.str.replace_all(re.escape(decimal_separator), ".").cast(pl.Float64, strict=False)
        n_numeric = numeric.drop_nulls().len()
        is_integer = non_blank.str.contains(r"^-?\d+$")
        shares = {
            "integer": is_integer.mean() if n_non_blank else 0.0,
            "decimal": (n_numeric / n_non_blank) if n_non_blank else 0.0,
            "date": non_blank.str.contains(_DATE_PATTERN).mean() if n_non_blank else 0.0,
            "time": non_blank.str.contains(_TIME_PATTERN).mean() if n_non_blank else 0.0,
            "datetime": non_blank.str.contains(_DATETIME_PATTERN).mean() if n_non_blank else 0.0,
        }
        kind = "text"
        for candidate in ("datetime", "date", "time", "integer", "decimal"):
            if (shares[candidate] or 0.0) >= 0.99:
                kind = candidate
                break
        examples = non_blank.unique(maintain_order=True).head(4).to_list()
        rows.append(
            {
                "column": name,
                "inferred_kind": kind,
                "n_rows": col.len(),
                "n_null": col.null_count(),
                "n_blank": int((stripped == "").sum() or 0),
                "n_unique": col.n_unique(),
                "numeric_share": round(n_numeric / n_non_blank, 4) if n_non_blank else 0.0,
                "numeric_min": numeric.min() if n_numeric else None,
                "numeric_max": numeric.max() if n_numeric else None,
                "examples": " | ".join(str(v) for v in examples),
            }
        )
    return pl.DataFrame(rows, infer_schema_length=None)


@dataclass(frozen=True)
class MappingSuggestion:
    """A content-based suggestion for one standardized column."""

    standard_name: str
    raw_column: str | None
    evidence: str


# Name patterns (case-insensitive) used for suggestions. Content checks below
# must also pass; a name match alone is never accepted.
_NAME_HINTS: dict[str, str] = {
    "event_id": r"^(id|event_?id|record_?id)$",
    "source_id": r"(feed_?from|source|sender|vessel)$",
    "pot_id": r"(feed_?to|pot|destination|receiver)$",
    "section_id": r"^(secti|section)",
    "scada_date": r"scada.*date",
    "scada_time": r"scada.*time",
    "start_date": r"^(str|start).*date",
    "start_time": r"^(str|start).*time",
    "end_date": r"^(en|end).*date",
    "end_time": r"^(en|end)_?time",
    "conveying_minutes": r"(conv|transport).*(time|dur)",
    "utc_timestamp": r"utc",
}


def suggest_mapping(profile: pl.DataFrame) -> list[MappingSuggestion]:
    """Suggest raw columns for standardized names from names *and* content.

    Args:
        profile: Output of :func:`profile_columns`.

    Returns:
        One suggestion per standardized name in ``_NAME_HINTS``; ``raw_column`` is
        ``None`` when no column satisfies both the name and the content check.
    """
    kinds = dict(zip(profile["column"], profile["inferred_kind"], strict=True))
    maxima = dict(zip(profile["column"], profile["numeric_max"], strict=True))
    content_checks = {
        "event_id": lambda c: kinds[c] == "integer",
        "source_id": lambda c: kinds[c] in {"integer", "text"},
        "pot_id": lambda c: kinds[c] == "text",
        "section_id": lambda c: kinds[c] == "text",
        "scada_date": lambda c: kinds[c] == "date",
        "scada_time": lambda c: kinds[c] == "time",
        "start_date": lambda c: kinds[c] in {"integer", "date"},
        "start_time": lambda c: kinds[c] in {"integer", "time"},
        "end_date": lambda c: kinds[c] in {"integer", "date"},
        "end_time": lambda c: kinds[c] in {"integer", "time"},
        "conveying_minutes": lambda c: kinds[c] in {"decimal", "integer"} and (maxima[c] or 0) < 1e5,
        "utc_timestamp": lambda c: kinds[c] == "datetime",
    }
    suggestions: list[MappingSuggestion] = []
    for standard, pattern in _NAME_HINTS.items():
        matches = [c for c in kinds if re.search(pattern, c, flags=re.IGNORECASE)]
        valid = [c for c in matches if content_checks[standard](c)]
        if len(valid) == 1:
            suggestions.append(MappingSuggestion(standard, valid[0], f"name ~ /{pattern}/, kind={kinds[valid[0]]}"))
        elif len(valid) > 1:
            suggestions.append(MappingSuggestion(standard, None, f"ambiguous: {valid} - configure explicitly"))
        else:
            reason = f"name matches {matches} fail content check" if matches else "no name match"
            suggestions.append(MappingSuggestion(standard, None, reason))
    return suggestions


def compare_mapping(schema: SchemaConfig, suggestions: list[MappingSuggestion]) -> pl.DataFrame:
    """Compare the configured mapping with automatic suggestions.

    Returns:
        One row per standardized name with configured column, suggested column,
        evidence and a status: ``agrees``, ``differs``, ``configured_only``,
        ``not_available`` or ``unresolved``.
    """
    suggested = {s.standard_name: s for s in suggestions}
    rows = []
    for standard in sorted(set(schema.columns) | set(suggested)):
        configured = schema.raw_name(standard)
        suggestion = suggested.get(standard)
        auto = suggestion.raw_column if suggestion else None
        if configured and auto:
            status = "agrees" if configured == auto else "differs"
        elif configured:
            status = "configured_only"
        elif auto:
            status = "unresolved"
        else:
            status = "not_available"
        rows.append(
            {
                "standard_name": standard,
                "configured_raw_column": configured,
                "suggested_raw_column": auto,
                "status": status,
                "evidence": suggestion.evidence if suggestion else "",
            }
        )
    return pl.DataFrame(rows, schema_overrides={"configured_raw_column": pl.String, "suggested_raw_column": pl.String})


def validate_mapping(schema: SchemaConfig, raw: pl.DataFrame) -> None:
    """Ensure every configured raw column exists in the data.

    Raises:
        SchemaMappingError: Listing configured raw columns absent from ``raw``.
    """
    missing = {std: raw_name for std, raw_name in schema.available.items() if raw_name not in raw.columns}
    if missing:
        raise SchemaMappingError(
            f"Configured raw columns not present in the data: {missing}. "
            f"Available columns: {[c for c in raw.columns if c not in LINEAGE_COLUMNS]}"
        )


def apply_mapping(schema: SchemaConfig, raw: pl.DataFrame) -> pl.DataFrame:
    """Rename mapped raw columns to standardized names (values stay strings).

    Unmapped raw columns are kept with a ``raw_`` prefix so no information is
    lost. Lineage columns are kept unchanged. Values are whitespace-stripped.

    Returns:
        Standardized all-string frame.
    """
    validate_mapping(schema, raw)
    to_standard = {raw_name: std for std, raw_name in schema.available.items()}
    expressions = []
    for column in raw.columns:
        if column in LINEAGE_COLUMNS:
            expressions.append(pl.col(column))
            continue
        target = to_standard.get(column, f"raw_{column}")
        expressions.append(pl.col(column).str.strip_chars().alias(target))
    return raw.select(expressions)
