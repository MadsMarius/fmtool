"""Consistent, gap-aware Matplotlib plotting helpers.

Missing data are shown as missing: :func:`with_gaps` inserts NaN wherever the
spacing between consecutive timestamps exceeds a limit, so lines are broken
instead of being drawn across periods without measurements.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

PALETTE: dict[str, str] = {
    "primary": "#1f4e79",
    "secondary": "#7f7f7f",
    "baseline": "#2e7d32",
    "warning": "#ef6c00",
    "alarm": "#c62828",
    "maintenance": "#6a1b9a",
    "band": "#c8e6c9",
    "neutral": "#90a4ae",
}


def apply_style() -> None:
    """Set the project-wide Matplotlib style (side effect: rcParams)."""
    plt.rcParams.update(
        {
            "figure.figsize": (12, 4.5),
            "figure.dpi": 100,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "legend.frameon": False,
            "legend.fontsize": 9,
        }
    )


def with_gaps(times: list[datetime], values: np.ndarray, max_gap: timedelta) -> tuple[list[datetime], np.ndarray]:
    """Insert NaN between points separated by more than ``max_gap``."""
    if len(times) < 2:
        return list(times), np.asarray(values, dtype=float)
    out_t: list[datetime] = [times[0]]
    out_v: list[float] = [float(values[0])]
    for previous, current, value in zip(times[:-1], times[1:], values[1:], strict=True):
        if current - previous > max_gap:
            out_t.append(previous + (current - previous) / 2)
            out_v.append(np.nan)
        out_t.append(current)
        out_v.append(float(value))
    return out_t, np.asarray(out_v)


def gap_line(ax: plt.Axes, frame: pl.DataFrame, x: str, y: str, max_gap: timedelta, **kwargs: object) -> None:
    """Plot ``y`` vs ``x`` with breaks at gaps longer than ``max_gap``."""
    times, values = with_gaps(frame.get_column(x).to_list(), frame.get_column(y).to_numpy(), max_gap)
    ax.plot(times, values, **kwargs)


def mark_events(ax: plt.Axes, timestamps: list[datetime], labels: list[str]) -> None:
    """Draw vertical maintenance markers that fall inside the current x-range."""
    low, high = (mdates.num2date(v).replace(tzinfo=None) for v in ax.get_xlim())
    for ts, label in zip(timestamps, labels, strict=True):
        if low <= ts <= high:
            ax.axvline(ts, color=PALETTE["maintenance"], linestyle="--", linewidth=1.2)
            ax.annotate(label, (ts, 1.0), xycoords=("data", "axes fraction"), rotation=90, va="top", fontsize=8)


def format_time_axis(ax: plt.Axes) -> None:
    """Readable date ticks for multi-day series."""
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.xaxis.set_minor_locator(mdates.HourLocator(byhour=range(0, 24, 6)))


def save(fig: plt.Figure, directory: Path, name: str, dpi: int) -> Path:
    """Save a figure as PNG (side effect: writes a file) and return its path."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path
