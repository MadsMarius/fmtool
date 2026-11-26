"""Healthy reference baseline estimation.

The baseline is anchored on a verified maintenance event when one lies inside
the data coverage. Otherwise, and only if explicitly allowed by the
configuration, a PROVISIONAL baseline is built from the first comparable
cycles of the data. A provisional baseline describes "performance at the start
of the available data", not "healthy performance after cleaning", and every
downstream result inherits that label.

Once selected, the baseline is frozen (:class:`FrozenBaseline`) and never
updated with later data, so that gradual degradation cannot be absorbed into
the reference.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from conveying.config import MaintenanceEvent

MAD_TO_SIGMA = 1.4826


def robust_summary(values: np.ndarray) -> dict[str, float]:
    """Descriptive and robust statistics of a 1-D sample.

    Args:
        values: Sample (non-finite values are ignored).

    Returns:
        Dict with n, mean, median, std, mad (raw), mad_sigma (MAD x 1.4826,
        a consistent estimator of sigma under normality), iqr and the 10/25/75/
        90/95 % percentiles. Values are NaN for an empty sample; std is NaN for n<2.
    """
    clean = np.asarray(values, dtype=float)
    clean = clean[np.isfinite(clean)]
    n = int(clean.size)
    if n == 0:
        keys = ["mean", "median", "std", "mad", "mad_sigma", "iqr", "p10", "p25", "p75", "p90", "p95"]
        return {"n": 0, **{k: float("nan") for k in keys}}
    median = float(np.median(clean))
    mad = float(np.median(np.abs(clean - median)))
    p10, p25, p75, p90, p95 = (float(v) for v in np.percentile(clean, [10, 25, 75, 90, 95]))
    return {
        "n": n,
        "mean": float(clean.mean()),
        "median": median,
        "std": float(clean.std(ddof=1)) if n > 1 else float("nan"),
        "mad": mad,
        "mad_sigma": mad * MAD_TO_SIGMA,
        "iqr": p75 - p25,
        "p10": p10,
        "p25": p25,
        "p75": p75,
        "p90": p90,
        "p95": p95,
    }


@dataclass(frozen=True)
class BaselineAnchor:
    """Where a baseline starts and why."""

    timestamp: datetime
    basis: str  # "post_maintenance" | "provisional_data_start"
    maintenance_event_id: str | None
    warnings: tuple[str, ...]


def determine_anchor(
    cycles: pl.DataFrame,
    line_id: str,
    maintenance_events: list[MaintenanceEvent],
    min_cycles: int,
    settling_days: float,
    allow_provisional: bool,
    max_anchor_window_days: float = 14.0,
) -> BaselineAnchor:
    """Choose the baseline anchor.

    Preference: the LATEST maintenance event of the line that has at least
    ``min_cycles`` comparable cycles within ``max_anchor_window_days`` after it
    (plus settling time). Fallback (if allowed): the first comparable cycle of
    the data, labelled provisional.

    Raises:
        ValueError: If no maintenance anchor exists and provisional baselines are
            not allowed.
    """
    comparable = cycles.filter(pl.col("is_comparable"))
    starts = comparable.get_column("scheduled_start")
    data_start, data_end = starts.min(), starts.max()
    warnings: list[str] = []
    candidates = [e for e in maintenance_events if e.line_id == line_id]
    for event in sorted(candidates, key=lambda e: e.timestamp, reverse=True):
        anchor = event.timestamp + timedelta(days=settling_days)
        window_end = anchor + timedelta(days=max_anchor_window_days)
        n_after = int(((starts >= anchor) & (starts < window_end)).sum())
        if n_after < min_cycles:
            warnings.append(
                f"Maintenance {event.event_id} ({event.timestamp:%Y-%m-%d}): only {n_after} comparable "
                f"cycles within {max_anchor_window_days:g} days after it in the data coverage "
                f"({data_start:%Y-%m-%d} - {data_end:%Y-%m-%d}); it cannot anchor a baseline."
            )
            continue
        first_after = starts.filter(starts >= anchor).min()
        delay_days = (first_after - anchor).total_seconds() / 86_400
        if delay_days > 1:
            warnings.append(
                f"Maintenance {event.event_id}: first comparable cycle is {delay_days:.1f} days after the anchor."
            )
        if not event.effectiveness_verified:
            warnings.append(f"Maintenance {event.event_id}: effectiveness not verified.")
        if not event.time_of_day_known:
            warnings.append(f"Maintenance {event.event_id}: time of day unknown - date used.")
        return BaselineAnchor(anchor, "post_maintenance", event.event_id, tuple(warnings))
    if not allow_provisional:
        raise ValueError("No maintenance event can anchor a baseline and provisional baselines are disabled.")
    warnings.append(
        "PROVISIONAL baseline: built from the first comparable cycles of the available data. "
        "It is NOT a verified post-maintenance healthy reference."
    )
    return BaselineAnchor(data_start, "provisional_data_start", None, tuple(warnings))


def select_window(cycles: pl.DataFrame, anchor: datetime, window: str) -> pl.DataFrame:
    """Comparable cycles in a baseline window starting at ``anchor``.

    Args:
        cycles: Cycle table.
        anchor: Window start.
        window: ``"days:<n>"`` (calendar window) or ``"cycles:<n>"`` (first n
            comparable cycles).

    Returns:
        Selected comparable cycles.

    Raises:
        ValueError: For an unknown window specification.
    """
    kind, _, amount = window.partition(":")
    after = cycles.filter(pl.col("is_comparable") & (pl.col("scheduled_start") >= anchor)).sort("scheduled_start")
    if kind == "days":
        end = anchor + timedelta(days=float(amount))
        return after.filter(pl.col("scheduled_start") < end)
    if kind == "cycles":
        return after.head(int(amount))
    raise ValueError(f"Unknown baseline window specification {window!r}")


@dataclass(frozen=True)
class FrozenBaseline:
    """Immutable healthy-reference statistics used during monitoring."""

    line_id: str
    window: str
    basis: str
    maintenance_event_id: str | None
    anchor: str
    period_start: str
    period_end: str
    cycle_ids: tuple[str, ...]
    total: dict[str, float]
    pots: dict[str, dict[str, float]]
    sufficient: bool
    warnings: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_provisional(self) -> bool:
        """True when the baseline is not anchored on maintenance."""
        return self.basis != "post_maintenance"

    def to_json(self, path: Path) -> None:
        """Write the frozen baseline to a JSON file (side effect: creates ``path``)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2, default=str), encoding="utf-8")


def freeze_baseline(
    cycles: pl.DataFrame,
    assigned: pl.DataFrame,
    line_id: str,
    anchor: BaselineAnchor,
    window: str,
    min_cycles: int,
) -> FrozenBaseline:
    """Compute and freeze line and pot baselines for one window.

    Args:
        cycles: Cycle table.
        assigned: Pot events with ``cycle_id`` (first conveying per pot used).
        line_id: Line identifier.
        anchor: Baseline anchor.
        window: Window specification (see :func:`select_window`).
        min_cycles: Minimum comparable cycles for a sufficient baseline.

    Returns:
        The frozen baseline. Totals are in minutes, pot statistics in seconds.
    """
    selected = select_window(cycles, anchor.timestamp, window)
    ids = tuple(selected.get_column("cycle_id").to_list())
    total = robust_summary(selected.get_column("total_conveying_min").to_numpy())
    pot_events = assigned.filter(pl.col("cycle_id").is_in(list(ids)) & (pl.col("repeat_index") == 0))
    pots = {
        str(pot): robust_summary(group.get_column("conveying_s").to_numpy())
        for (pot,), group in pot_events.group_by("pot_id")
    }
    warnings = list(anchor.warnings)
    sufficient = len(ids) >= min_cycles
    if not sufficient:
        warnings.append(f"Insufficient baseline: {len(ids)} comparable cycles < {min_cycles}.")
    starts = selected.get_column("scheduled_start")
    return FrozenBaseline(
        line_id=line_id,
        window=window,
        basis=anchor.basis,
        maintenance_event_id=anchor.maintenance_event_id,
        anchor=str(anchor.timestamp),
        period_start=str(starts.min()) if len(ids) else "",
        period_end=str(starts.max()) if len(ids) else "",
        cycle_ids=ids,
        total=total,
        pots=dict(sorted(pots.items())),
        sufficient=sufficient,
        warnings=tuple(warnings),
    )


def compare_windows(cycles: pl.DataFrame, anchor: datetime, windows: list[str], min_cycles: int) -> pl.DataFrame:
    """Statistics of the total conveying time for several candidate windows.

    Returns:
        One row per window with the :func:`robust_summary` fields, period bounds
        and a ``sufficient`` flag.
    """
    rows = []
    for window in windows:
        selected = select_window(cycles, anchor, window)
        stats = robust_summary(selected.get_column("total_conveying_min").to_numpy())
        starts = selected.get_column("scheduled_start")
        rows.append(
            {
                "window": window,
                "period_start": starts.min(),
                "period_end": starts.max(),
                **stats,
                "sufficient": stats["n"] >= min_cycles,
            }
        )
    return pl.DataFrame(rows)


def pot_baseline_table(baseline: FrozenBaseline) -> pl.DataFrame:
    """Frozen pot baselines as a tidy frame (seconds)."""
    return pl.DataFrame([{"pot_id": pot, **stats} for pot, stats in baseline.pots.items()]).with_columns(
        pl.lit(baseline.basis).alias("baseline_basis"), pl.lit(baseline.window).alias("baseline_window")
    )


def baseline_by_group(assigned: pl.DataFrame, cycle_ids: tuple[str, ...], group_columns: list[str]) -> pl.DataFrame:
    """Baseline statistics of conveying seconds per arbitrary grouping.

    Used for per-source or per-condition baselines (e.g. ``["source_id"]`` or
    ``["pot_id", "hour_of_day"]``). Groups with fewer than 5 events are flagged.
    """
    rows = []
    subset = assigned.filter(pl.col("cycle_id").is_in(list(cycle_ids)))
    for key, group in subset.group_by(group_columns):
        stats = robust_summary(group.get_column("conveying_s").to_numpy())
        rows.append({**dict(zip(group_columns, key, strict=True)), **stats, "sufficient": stats["n"] >= 5})
    return pl.DataFrame(rows).sort(group_columns)
