"""Typed data models shared across StrategyCombinator modules."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping

PASS = "PASS"
WARN = "WARN"
FAIL = "FAIL"

TIMEFRAME_SECONDS: dict[str, int] = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "1h": 3600,
    "4h": 14400,
    "1d": 86400,
}


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso_utc(value: datetime | None = None) -> str:
    dt = value or utc_now()
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one audit or validation rule."""

    name: str
    status: str
    severity: str
    message: str
    details: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GapRecord:
    start_utc: str
    end_utc: str
    missing_seconds: int
    missing_bars: int


@dataclass(frozen=True)
class ColumnProfile:
    name: str
    dtype: str
    null_count: int
    min_value: float | None
    max_value: float | None


@dataclass(frozen=True)
class SchemaAudit:
    expected_columns: tuple[str, ...]
    observed_columns: tuple[str, ...]
    header_ok: bool
    columns: tuple[ColumnProfile, ...]


@dataclass(frozen=True)
class TimestampAudit:
    column: str
    format: str
    timezone: str
    first_utc: str | None
    last_utc: str | None
    span_seconds: int
    expected_bars: int
    actual_bars: int
    missing_bars: int
    coverage_ratio: float
    duplicate_rows: int
    out_of_order_rows: int
    misaligned_interval_rows: int
    fractional_timestamp_rows: int
    null_timestamps: int


@dataclass(frozen=True)
class GapAudit:
    gap_count: int
    total_missing_bars: int
    largest_gap_bars: int
    largest_gaps: tuple[GapRecord, ...]


@dataclass(frozen=True)
class OHLCViolations:
    high_below_low: int
    high_below_open: int
    high_below_close: int
    low_above_open: int
    low_above_close: int
    nonpositive_price: int
    nonfinite_price: int

    @property
    def total(self) -> int:
        return (
            self.high_below_low
            + self.high_below_open
            + self.high_below_close
            + self.low_above_open
            + self.low_above_close
            + self.nonpositive_price
            + self.nonfinite_price
        )


@dataclass(frozen=True)
class VolumeAudit:
    negative_rows: int
    zero_rows: int
    zero_ratio: float
    max_zero_run_bars: int
    total_volume: float
    null_volume_rows: int


@dataclass(frozen=True)
class DatasetIdentity:
    source_path: str
    size_bytes: int
    sha256: str
    dataset_version: str
    created_utc: str


@dataclass(frozen=True)
class DataAuditReport:
    audit_version: str
    engine_version: str
    status: str
    identity: DatasetIdentity
    schema: SchemaAudit
    timestamps: TimestampAudit
    gaps: GapAudit
    ohlc: OHLCViolations
    volume: VolumeAudit
    checks: tuple[CheckResult, ...]
    issues: tuple[str, ...]
    generated_utc: str

    @property
    def failed(self) -> bool:
        return self.status == FAIL

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def summary(self) -> dict[str, Any]:
        """Compact human/machine summary used by the CLI."""
        return {
            "status": self.status,
            "dataset_version": self.identity.dataset_version,
            "sha256": self.identity.sha256,
            "rows": self.timestamps.actual_bars,
            "first_utc": self.timestamps.first_utc,
            "last_utc": self.timestamps.last_utc,
            "coverage_ratio": self.timestamps.coverage_ratio,
            "missing_bars": self.timestamps.missing_bars,
            "duplicate_rows": self.timestamps.duplicate_rows,
            "out_of_order_rows": self.timestamps.out_of_order_rows,
            "ohlc_violations": self.ohlc.total,
            "negative_volume_rows": self.volume.negative_rows,
            "zero_volume_rows": self.volume.zero_rows,
            "issues": list(self.issues),
        }


@dataclass(frozen=True)
class DatasetManifest:
    """Versioned description of a working/processed dataset."""

    dataset_version: str
    symbol: str
    timeframe: str
    format: str
    path: str
    sha256: str
    size_bytes: int
    row_count: int
    first_utc: str | None
    last_utc: str | None
    columns: tuple[str, ...]
    source_path: str | None
    created_utc: str
    engine_version: str
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BatchSpec:
    """Non-overlapping half-open combination index range owned by one worker."""

    experiment_id: str
    batch_id: str
    search_space_version: str
    start_index: int
    end_index: int

    @property
    def count(self) -> int:
        return self.end_index - self.start_index

    def validate(self, search_space_size: int) -> None:
        if self.start_index < 0:
            raise ValueError("start_index must be >= 0")
        if self.end_index <= self.start_index:
            raise ValueError("end_index must be > start_index")
        if self.end_index > search_space_size:
            raise ValueError("batch exceeds search-space size")
