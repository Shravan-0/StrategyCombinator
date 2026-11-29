"""Dataset validation for CSV sources and project-owned Parquet outputs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import AppConfig
from ..errors import DataError
from ..models import (
    FAIL,
    PASS,
    WARN,
    CheckResult,
    DatasetManifest,
    iso_utc,
)
from ..paths import DEFAULT_MARKET_DATA_ROOT
from ..version import ENGINE_VERSION, dataset_version_from_sha256
from .audit import audit_dataset
from .schema import CANONICAL_COLUMNS, OHLCV_COLUMNS, file_sha256_generic, ohlc_violations


@dataclass(frozen=True)
class DatasetValidation:
    status: str
    manifest: DatasetManifest
    checks: tuple[CheckResult, ...]

    @property
    def passed(self) -> bool:
        return self.status != FAIL


def _check(
    name: str,
    ok: bool,
    message: str,
    details: dict[str, Any] | None = None,
    severity: str = FAIL,
) -> CheckResult:
    status = PASS if ok else severity
    return CheckResult(
        name=name,
        status=status,
        severity=status,
        message=message,
        details=details or {},
    )


def build_manifest(
    path: Path,
    *,
    symbol: str,
    timeframe: str,
    fmt: str,
    row_count: int,
    first_utc: str | None,
    last_utc: str | None,
    sha256: str,
    source_path: str | None,
    notes: str = "",
) -> DatasetManifest:
    return DatasetManifest(
        dataset_version=dataset_version_from_sha256(sha256, row_count),
        symbol=symbol,
        timeframe=timeframe,
        format=fmt,
        path=str(path),
        sha256=sha256,
        size_bytes=path.stat().st_size,
        row_count=row_count,
        first_utc=first_utc,
        last_utc=last_utc,
        columns=CANONICAL_COLUMNS,
        source_path=source_path,
        created_utc=iso_utc(),
        engine_version=ENGINE_VERSION,
        notes=notes,
    )


def validate_csv_source(config: AppConfig, path: str | Path | None = None) -> DatasetValidation:
    data = config.data
    report = audit_dataset(
        path or data.source.path,
        source=data.source,
        validation=data.validation,
        missing=data.missing,
        market_root=DEFAULT_MARKET_DATA_ROOT,
    )
    manifest = build_manifest(
        Path(report.identity.source_path),
        symbol=config.market.market.symbol,
        timeframe="1m",
        fmt="csv",
        row_count=report.timestamps.actual_bars,
        first_utc=report.timestamps.first_utc,
        last_utc=report.timestamps.last_utc,
        sha256=report.identity.sha256,
        source_path=None,
        notes=f"source audit status={report.status}",
    )
    return DatasetValidation(status=report.status, manifest=manifest, checks=report.checks)


def validate_parquet(
    path: str | Path,
    *,
    symbol: str,
    timeframe: str,
    interval_seconds: int = 60,
) -> DatasetValidation:
    """Validate a processed Parquet dataset without modifying it."""
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise DataError(f"Parquet dataset not found: {resolved}")

    frame = pd.read_parquet(resolved, columns=list(CANONICAL_COLUMNS))
    checks: list[CheckResult] = []

    observed = tuple(frame.columns)
    checks.append(
        _check(
            "columns",
            observed == CANONICAL_COLUMNS,
            f"columns={list(observed)}",
            {"observed": list(observed), "expected": list(CANONICAL_COLUMNS)},
        )
    )

    ts = pd.to_numeric(frame["timestamp"], errors="coerce").to_numpy(dtype="float64")
    null_ts = int(np.count_nonzero(~np.isfinite(ts)))
    checks.append(
        _check(
            "timestamps_present",
            null_ts == 0,
            f"{null_ts} null/non-finite timestamps",
            {"null_timestamps": null_ts},
        )
    )

    raw_seconds = np.floor(ts[np.isfinite(ts)]).astype(np.int64) if np.isfinite(ts).any() else np.array([], dtype=np.int64)
    raw_diffs = np.diff(raw_seconds) if raw_seconds.size > 1 else np.array([], dtype=np.int64)
    duplicates = int(np.count_nonzero(raw_diffs == 0))
    out_of_order = int(np.count_nonzero(raw_diffs < 0))
    checks.append(
        _check(
            "duplicate_timestamps",
            duplicates == 0,
            f"{duplicates} duplicate timestamps",
            {"duplicate_rows": duplicates},
        )
    )
    checks.append(
        _check(
            "timestamp_order",
            out_of_order == 0,
            f"{out_of_order} out-of-order rows",
            {"out_of_order_rows": out_of_order},
        )
    )

    missing_bars = 0
    if interval_seconds > 0 and raw_diffs.size:
        positive = raw_diffs[raw_diffs > 0]
        if positive.size:
            missing_bars = int(np.sum(positive // interval_seconds - 1))
    expected = int((raw_seconds[-1] - raw_seconds[0]) // interval_seconds + 1) if raw_seconds.size else 0
    coverage = float((expected - missing_bars) / expected) if expected else 0.0
    gap_status = PASS if missing_bars == 0 else WARN
    checks.append(
        _check(
            "coverage",
            missing_bars == 0,
            f"{missing_bars} missing bars, coverage {coverage:.6f}",
            {"missing_bars": missing_bars, "expected_bars": expected, "coverage_ratio": coverage},
            severity=gap_status,
        )
    )

    violations = ohlc_violations(frame)
    checks.append(
        _check(
            "ohlc_consistency",
            violations.total == 0,
            f"{violations.total} OHLC violations",
            {"total": violations.total},
        )
    )

    null_prices = int(frame.loc[:, list(OHLCV_COLUMNS)].isna().sum().sum())
    checks.append(
        _check(
            "null_values",
            null_prices == 0,
            f"{null_prices} null OHLCV values",
            {"null_values": null_prices},
        )
    )

    statuses = [c.status for c in checks]
    status = FAIL if FAIL in statuses else (WARN if WARN in statuses else PASS)
    sha = file_sha256_generic(resolved)
    first_utc = last_utc = None
    if raw_seconds.size:
        first_utc = pd.Timestamp(int(raw_seconds[0]), unit="s", tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
        last_utc = pd.Timestamp(int(raw_seconds[-1]), unit="s", tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")

    manifest = build_manifest(
        resolved,
        symbol=symbol,
        timeframe=timeframe,
        fmt="parquet",
        row_count=int(len(frame)),
        first_utc=first_utc,
        last_utc=last_utc,
        sha256=sha,
        source_path=None,
        notes=f"validated parquet; coverage={coverage:.6f}",
    )
    return DatasetValidation(status=status, manifest=manifest, checks=tuple(checks))


def describe_validation(result: DatasetValidation) -> dict[str, Any]:
    return {
        "status": result.status,
        "dataset_version": result.manifest.dataset_version,
        "path": result.manifest.path,
        "rows": result.manifest.row_count,
        "first_utc": result.manifest.first_utc,
        "last_utc": result.manifest.last_utc,
        "checks": [
            {"name": c.name, "status": c.status, "message": c.message} for c in result.checks
        ],
    }
