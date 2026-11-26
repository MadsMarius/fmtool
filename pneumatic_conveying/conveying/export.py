"""Export of datasets and result tables (Parquet + CSV)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl


def _csv_safe(frame: pl.DataFrame) -> pl.DataFrame:
    """Convert nested columns (lists, structs) to strings so CSV export works."""
    exprs = []
    for name, dtype in frame.schema.items():
        if isinstance(dtype, pl.List):
            exprs.append(pl.col(name).cast(pl.List(pl.String)).list.join(",").alias(name))
        elif isinstance(dtype, pl.Struct | pl.Array):
            exprs.append(pl.col(name).map_elements(str, return_dtype=pl.String).alias(name))
        else:
            exprs.append(pl.col(name))
    return frame.select(exprs)


def write_dataset(frame: pl.DataFrame, directory: Path, name: str) -> dict[str, str]:
    """Write ``frame`` as ``<name>.parquet`` and ``<name>.csv`` (side effect: files).

    Returns:
        Mapping format -> written path.
    """
    directory.mkdir(parents=True, exist_ok=True)
    parquet_path = directory / f"{name}.parquet"
    csv_path = directory / f"{name}.csv"
    frame.write_parquet(parquet_path)
    _csv_safe(frame).write_csv(csv_path)
    return {"parquet": str(parquet_path), "csv": str(csv_path)}


def write_json(payload: dict[str, Any], path: Path) -> str:
    """Write a JSON document (datetimes and other objects via ``str``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return str(path)


def write_error_log(messages: list[str], path: Path) -> str | None:
    """Write non-fatal pipeline errors to ``_ERROR.txt`` style log; None if empty."""
    if not messages:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(messages) + "\n", encoding="utf-8")
    return str(path)
