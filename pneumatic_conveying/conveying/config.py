"""Typed configuration objects loaded from the TOML files in ``config/``.

All configuration is explicit: every analysis step receives one of these
frozen dataclasses instead of reading module-level constants. Loading uses
only the standard library (``tomllib``).
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


class ConfigurationError(ValueError):
    """Raised when a configuration file is missing, malformed or inconsistent."""


def find_project_root(start: Path | None = None) -> Path:
    """Locate the project root by walking upwards until a ``config/`` dir exists.

    Args:
        start: Directory to start from. Defaults to the current working directory.

    Returns:
        The first ancestor (including ``start``) that contains ``config/lines.toml``.

    Raises:
        ConfigurationError: If no such directory exists.
    """
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "config" / "lines.toml").is_file():
            return candidate
    raise ConfigurationError(f"Could not find a project root containing config/lines.toml above {current}.")


def _read_toml(path: Path) -> dict[str, Any]:
    """Read a TOML file into a dictionary.

    Args:
        path: File to read.

    Returns:
        Parsed TOML content.

    Raises:
        ConfigurationError: If the file is missing or not valid TOML.
    """
    if not path.is_file():
        raise ConfigurationError(f"Configuration file not found: {path}")
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    except tomllib.TOMLDecodeError as error:
        raise ConfigurationError(f"Invalid TOML in {path}: {error}") from error


# --------------------------------------------------------------------------- #
# Schema mapping
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SchemaConfig:
    """Raw-to-standard column mapping plus file and timestamp decoding rules."""

    raw_data_dir: Path
    patterns: tuple[str, ...]
    recursive: bool
    export_group_regex: str
    delimiter: str
    decimal_separator: str
    encoding: str
    quote_char: str
    columns: dict[str, str]
    required_columns: tuple[str, ...]
    start_date_encoding: str
    start_date_epoch: datetime
    time_of_day_encoding: str
    scada_date_format: str
    scada_time_format: str
    utc_timestamp_format: str
    conveying_duration_unit: str
    max_plausible_elapsed_hours: float
    scada_lag_tolerance_s: float
    non_pot_destinations: tuple[str, ...]
    pot_id_regex: str
    source_id_regex: str

    def raw_name(self, standard_name: str) -> str | None:
        """Return the raw column mapped to ``standard_name`` or ``None`` if unavailable."""
        value = self.columns.get(standard_name, "")
        return value or None

    @property
    def available(self) -> dict[str, str]:
        """Standard name -> raw name for every mapped (non-empty) column."""
        return {std: raw for std, raw in self.columns.items() if raw}

    @property
    def unavailable(self) -> list[str]:
        """Standard names explicitly configured as not available."""
        return [std for std, raw in self.columns.items() if not raw]


def load_schema_config(project_root: Path) -> SchemaConfig:
    """Load ``config/schema_mapping.toml``.

    Args:
        project_root: Project root directory.

    Returns:
        Parsed schema configuration. ``raw_data_dir`` is resolved against the root
        unless it is absolute.
    """
    data = _read_toml(project_root / "config" / "schema_mapping.toml")
    discovery = data["file_discovery"]
    csv_cfg = data["csv"]
    ts = data["timestamps"]
    ids = data["identifiers"]
    raw_dir = Path(discovery["raw_data_dir"])
    if not raw_dir.is_absolute():
        raw_dir = project_root / raw_dir
    epoch = datetime.fromisoformat(ts["start_date_epoch"])
    columns = {str(k): str(v).strip() for k, v in data["columns"].items()}
    required = tuple(data["required"]["columns"])
    missing_required = [name for name in required if not columns.get(name)]
    if missing_required:
        raise ConfigurationError(
            f"Required standardized columns have no raw mapping: {missing_required}. "
            "Edit config/schema_mapping.toml [columns]."
        )
    return SchemaConfig(
        raw_data_dir=raw_dir,
        patterns=tuple(discovery["patterns"]),
        recursive=bool(discovery["recursive"]),
        export_group_regex=str(discovery.get("export_group_regex", "")),
        delimiter=str(csv_cfg["delimiter"]),
        decimal_separator=str(csv_cfg["decimal_separator"]),
        encoding=str(csv_cfg["encoding"]),
        quote_char=str(csv_cfg["quote_char"]),
        columns=columns,
        required_columns=required,
        start_date_encoding=str(ts["start_date_encoding"]),
        start_date_epoch=epoch,
        time_of_day_encoding=str(ts["time_of_day_encoding"]),
        scada_date_format=str(ts["scada_date_format"]),
        scada_time_format=str(ts["scada_time_format"]),
        utc_timestamp_format=str(ts["utc_timestamp_format"]),
        conveying_duration_unit=str(ts["conveying_duration_unit"]),
        max_plausible_elapsed_hours=float(ts["max_plausible_elapsed_hours"]),
        scada_lag_tolerance_s=float(ts["scada_lag_tolerance_s"]),
        non_pot_destinations=tuple(ids["non_pot_destinations"]),
        pot_id_regex=str(ids["pot_id_regex"]),
        source_id_regex=str(ids["source_id_regex"]),
    )


# --------------------------------------------------------------------------- #
# Conveying lines
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ScheduleConfig:
    """Expected cycle schedule of one conveying line."""

    interval_hours: float
    cycles_per_day: int
    reference_cycle_start: datetime
    lead_tolerance_minutes: float
    delayed_start_minutes: float


@dataclass(frozen=True)
class LineConfig:
    """Everything the pipeline needs to know about one conveying line."""

    line_id: str
    description: str
    export_group: str | None
    source_ids: tuple[str, ...]
    excluded_source_ids: tuple[str, ...]
    section_ids: tuple[str, ...]
    allowed_material_types: tuple[str, ...]
    expected_order: tuple[str, ...]
    pots_closest_to_furthest: tuple[str, ...]
    distances_m: dict[str, float]
    shared_pipe_sections: tuple[dict[str, Any], ...]
    schedule: ScheduleConfig
    ownership_method: str
    inactivity_threshold_minutes: float | None
    expected_pots_per_cycle: int

    @property
    def pot_ids(self) -> tuple[str, ...]:
        """Expected pots of the line in conveying order."""
        return self.expected_order

    def order_position(self) -> dict[str, int]:
        """Map pot id -> 0-based position in the expected conveying order."""
        return {pot: index for index, pot in enumerate(self.expected_order)}

    def physical_rank(self) -> dict[str, int]:
        """Map pot id -> 1-based rank from the sending vessel (1 = closest)."""
        return {pot: index + 1 for index, pot in enumerate(self.pots_closest_to_furthest)}


def _parse_line(line_id: str, raw: dict[str, Any]) -> LineConfig:
    """Convert one ``[lines.<id>]`` TOML table into a validated ``LineConfig``.

    Raises:
        ConfigurationError: On inconsistent pot lists or invalid rule values.
    """
    schedule_raw = raw["schedule"]
    rules = raw["cycle_rules"]
    order = tuple(raw["expected_order"])
    physical = tuple(raw.get("pots_closest_to_furthest", order))
    if set(order) != set(physical):
        raise ConfigurationError(f"Line {line_id}: expected_order and pots_closest_to_furthest contain different pots.")
    if len(set(order)) != len(order):
        raise ConfigurationError(f"Line {line_id}: expected_order contains duplicate pots.")
    expected = int(rules["expected_pots_per_cycle"])
    if expected != len(order):
        raise ConfigurationError(f"Line {line_id}: expected_pots_per_cycle={expected} but {len(order)} pots listed.")
    method = str(rules["ownership_method"])
    if method not in {"schedule", "inactivity", "sequence", "plc_cycle_id"}:
        raise ConfigurationError(f"Line {line_id}: unknown ownership_method {method!r}.")
    threshold_raw = rules.get("inactivity_threshold_minutes", "auto")
    threshold = None if threshold_raw == "auto" else float(threshold_raw)
    reference = schedule_raw["reference_cycle_start"]
    if not isinstance(reference, datetime):
        reference = datetime.fromisoformat(str(reference))
    return LineConfig(
        line_id=line_id,
        description=str(raw.get("description", "")),
        export_group=raw.get("export_group") or None,
        source_ids=tuple(str(s) for s in raw["source_ids"]),
        excluded_source_ids=tuple(str(s) for s in raw.get("excluded_source_ids", [])),
        section_ids=tuple(str(s) for s in raw.get("section_ids", [])),
        allowed_material_types=tuple(raw.get("allowed_material_types", [])),
        expected_order=order,
        pots_closest_to_furthest=physical,
        distances_m={str(k): float(v) for k, v in raw.get("distances_m", {}).items()},
        shared_pipe_sections=tuple(raw.get("shared_pipe_sections", [])),
        schedule=ScheduleConfig(
            interval_hours=float(schedule_raw["expected_cycle_interval_hours"]),
            cycles_per_day=int(schedule_raw["expected_cycles_per_day"]),
            reference_cycle_start=reference,
            lead_tolerance_minutes=float(schedule_raw["lead_tolerance_minutes"]),
            delayed_start_minutes=float(schedule_raw["delayed_start_minutes"]),
        ),
        ownership_method=method,
        inactivity_threshold_minutes=threshold,
        expected_pots_per_cycle=expected,
    )


def load_line_configs(project_root: Path) -> tuple[str, dict[str, LineConfig]]:
    """Load all line configurations from ``config/lines.toml``.

    Returns:
        Tuple of (active line id, mapping line id -> LineConfig).

    Raises:
        ConfigurationError: If the active line is not defined.
    """
    data = _read_toml(project_root / "config" / "lines.toml")
    lines = {line_id: _parse_line(line_id, raw) for line_id, raw in data["lines"].items()}
    active = str(data["active_line"])
    if active not in lines:
        raise ConfigurationError(f"active_line {active!r} is not defined in lines.toml.")
    return active, lines


# --------------------------------------------------------------------------- #
# Maintenance events
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class MaintenanceEvent:
    """One maintenance intervention on a conveying line."""

    event_id: str
    line_id: str
    timestamp: datetime
    time_of_day_known: bool
    affected_pots: tuple[str, ...]
    affected_sections: tuple[str, ...]
    maintenance_type: str
    cleaning_or_replacement: str
    notes: str
    effectiveness_verified: bool
    reference_period_start: datetime | None
    reference_period_end: datetime | None


@dataclass(frozen=True)
class ExternalReference:
    """Unverified reference values from earlier analyses (never used as a baseline)."""

    line_id: str
    source: str
    verified: bool
    maintenance_event_id: str
    values: dict[str, float] = field(default_factory=dict)


def load_maintenance_config(
    project_root: Path,
) -> tuple[list[MaintenanceEvent], dict[str, ExternalReference]]:
    """Load ``config/maintenance_events.toml``.

    Returns:
        Tuple of (events sorted by timestamp, external references by line id).
    """
    data = _read_toml(project_root / "config" / "maintenance_events.toml")
    events = [
        MaintenanceEvent(
            event_id=str(raw["event_id"]),
            line_id=str(raw["line_id"]),
            timestamp=raw["timestamp"],
            time_of_day_known=bool(raw.get("time_of_day_known", False)),
            affected_pots=tuple(raw.get("affected_pots", [])),
            affected_sections=tuple(raw.get("affected_sections", [])),
            maintenance_type=str(raw.get("maintenance_type", "")),
            cleaning_or_replacement=str(raw.get("cleaning_or_replacement", "")),
            notes=str(raw.get("notes", "")),
            effectiveness_verified=bool(raw.get("effectiveness_verified", False)),
            reference_period_start=raw.get("reference_period_start"),
            reference_period_end=raw.get("reference_period_end"),
        )
        for raw in data.get("events", [])
    ]
    references: dict[str, ExternalReference] = {}
    for line_id, raw in data.get("external_reference", {}).items():
        numeric = {k: float(v) for k, v in raw.items() if isinstance(v, int | float) and not isinstance(v, bool)}
        references[line_id] = ExternalReference(
            line_id=line_id,
            source=str(raw.get("source", "")),
            verified=bool(raw.get("verified", False)),
            maintenance_event_id=str(raw.get("maintenance_event_id", "")),
            values=numeric,
        )
    return sorted(events, key=lambda e: e.timestamp), references


# --------------------------------------------------------------------------- #
# Analysis parameters
# --------------------------------------------------------------------------- #
def load_analysis_config(project_root: Path) -> dict[str, dict[str, Any]]:
    """Load ``config/analysis.toml`` as a nested dictionary of parameter sections."""
    return _read_toml(project_root / "config" / "analysis.toml")
