"""Read-only, streaming audit of OHLCV datasets.

The audit never writes to the dataset, never fills gaps and never drops rows.
All issues are reported; severity is driven by the configured validation flags.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import DataConfig, MissingDataConfig, SourceConfig, ValidationConfig
from ..errors import DataError, SchemaError
from ..log import get_logger
from ..models import (
    FAIL,
    PASS,
    WARN,
    CheckResult,
    ColumnProfile,
    DataAuditReport,
    DatasetIdentity,
    GapAudit,
    GapRecord,
    OHLCViolations,
    SchemaAudit,
    TimestampAudit,
    VolumeAudit,
    iso_utc,
    utc_now,
)
from ..paths import DEFAULT_MARKET_DATA_ROOT, assert_market_readonly, is_under_market_root, open_readonly
from ..version import AUDIT_VERSION, ENGINE_VERSION, dataset_version_from_sha256
from .schema import (
    CANONICAL_COLUMNS,
    OHLCV_COLUMNS,
    detect_timestamp_format,
    epoch_to_iso,
    iter_csv_chunks,
    ohlc_violations,
    parse_timestamps,
    sha256_file,
)

logger = get_logger("data.audit")
TOP_GAPS = 20


@dataclass
class _Accumulator:
    rows: int = 0
    nulls: dict[str, int] = field(default_factory=lambda: {c: 0 for c in CANONICAL_COLUMNS})
    minima: dict[str, float] = field(default_factory=dict)
    maxima: dict[str, float] = field(default_factory=dict)
    first_ts: int | None = None
    last_ts: int | None = None
    prev_last_ts: int | None = None
    duplicate_rows: int = 0
    out_of_order_rows: int = 0
    misaligned_rows: int = 0
    fractional_rows: int = 0
    null_timestamps: int = 0
    missing_bars: int = 0
    gap_count: int = 0
    gap_heap: list[tuple[int, int, int]] = field(default_factory=list)
    ohlc: OHLCViolations = field(
        default_factory=lambda: OHLCViolations(0, 0, 0, 0, 0, 0, 0)
    )
    negative_volume_rows: int = 0
    zero_volume_rows: int = 0
    nonfinite_volume_rows: int = 0
    total_volume: float = 0.0
    current_zero_run: int = 0
    max_zero_run: int = 0
    dtypes: dict[str, str] = field(default_factory=dict)

    def observe(self, frame: pd.DataFrame, interval: int, timestamp_format: str) -> None:
        self.rows += len(frame)
        if not self.dtypes:
            self.dtypes = {c: str(dtype) for c, dtype in frame.dtypes.items()}

        ts_raw = frame["timestamp"]
        for col in OHLCV_COLUMNS:
            values = frame[col]
            self.nulls[col] += int(values.isna().sum())
            finite = values.to_numpy(dtype="float64", na_value=np.nan)
            finite = finite[np.isfinite(finite)]
            if finite.size:
                chunk_min = float(finite.min())
                chunk_max = float(finite.max())
                self.minima[col] = min(self.minima.get(col, chunk_min), chunk_min)
                self.maxima[col] = max(self.maxima.get(col, chunk_max), chunk_max)

        if timestamp_format.startswith("epoch_"):
            numeric = pd.to_numeric(ts_raw, errors="coerce").to_numpy(dtype="float64", na_value=np.nan)
            finite_ts = numeric[np.isfinite(numeric)]
            if finite_ts.size:
                self.fractional_rows += int(
                    np.count_nonzero(finite_ts != np.floor(finite_ts))
                )
            if finite_ts.size:
                self.minima["timestamp"] = min(
                    self.minima.get("timestamp", float(finite_ts.min())),
                    float(finite_ts.min()),
                )
                self.maxima["timestamp"] = max(
                    self.maxima.get("timestamp", float(finite_ts.max())),
                    float(finite_ts.max()),
                )

        seconds = parse_timestamps(ts_raw, timestamp_format)
        null_ts = int(np.count_nonzero(seconds < 0))
        self.null_timestamps += null_ts
        self.nulls["timestamp"] += null_ts
        valid = seconds[seconds >= 0]
        if valid.size == 0:
            return

        if self.first_ts is None:
            self.first_ts = int(valid[0])
        self.last_ts = int(valid[-1])

        if self.prev_last_ts is not None:
            combined = np.concatenate((np.array([self.prev_last_ts], dtype=np.int64), valid))
        else:
            combined = valid
        diffs = np.diff(combined)

        self.duplicate_rows += int(np.count_nonzero(diffs == 0))
        self.out_of_order_rows += int(np.count_nonzero(diffs < 0))
        positive = diffs > 0
        good = diffs[positive]
        if good.size:
            self.misaligned_rows += int(np.count_nonzero(good % interval != 0))
            bars_between = good // interval
            missing = bars_between - 1
            self.missing_bars += int(missing.sum())
            gap_mask = missing > 0
            self.gap_count += int(np.count_nonzero(gap_mask))
            gap_indices = np.flatnonzero(positive)[gap_mask]
            for idx in gap_indices:
                start = int(combined[idx])
                end = int(combined[idx + 1])
                missing_count = int((end - start) // interval - 1)
                entry = (-missing_count, start, end)
                if len(self.gap_heap) < TOP_GAPS:
                    heapq.heappush(self.gap_heap, entry)
                elif entry[0] < self.gap_heap[0][0]:
                    heapq.heapreplace(self.gap_heap, entry)

        self.prev_last_ts = int(valid[-1])

        violations = ohlc_violations(frame)
        self.ohlc = OHLCViolations(
            high_below_low=self.ohlc.high_below_low + violations.high_below_low,
            high_below_open=self.ohlc.high_below_open + violations.high_below_open,
            high_below_close=self.ohlc.high_below_close + violations.high_below_close,
            low_above_open=self.ohlc.low_above_open + violations.low_above_open,
            low_above_close=self.ohlc.low_above_close + violations.low_above_close,
            nonpositive_price=self.ohlc.nonpositive_price + violations.nonpositive_price,
            nonfinite_price=self.ohlc.nonfinite_price + violations.nonfinite_price,
        )

        volume = frame["volume"].to_numpy(dtype="float64", na_value=np.nan)
        self.negative_volume_rows += int(np.count_nonzero(volume < 0))
        zero = volume == 0
        self.zero_volume_rows += int(np.count_nonzero(zero))
        self.nonfinite_volume_rows += int(np.count_nonzero(~np.isfinite(volume)))
        self.total_volume += float(np.nansum(volume))

        if zero.any():
            padded = np.concatenate(([0], zero.astype(np.int8), [0]))
            edges = np.diff(padded)
            starts = np.flatnonzero(edges == 1)
            ends = np.flatnonzero(edges == -1)
            lengths = ends - starts
            if zero[0] and self.current_zero_run:
                lengths = lengths.copy()
                lengths[0] += self.current_zero_run
            self.max_zero_run = max(self.max_zero_run, int(lengths.max()))
            self.current_zero_run = int(lengths[-1]) if ends[-1] == len(zero) else 0
        else:
            self.current_zero_run = 0


def _status(value: bool, fail_severity: str = FAIL) -> str:
    return PASS if value else fail_severity


def _add(
    checks: list[CheckResult],
    name: str,
    status: str,
    message: str,
    details: dict[str, Any] | None = None,
) -> None:
    checks.append(
        CheckResult(
            name=name,
            status=status,
            severity=status,
            message=message,
            details=details or {},
        )
    )


def audit_dataset(
    path: str | Path,
    source: SourceConfig,
    validation: ValidationConfig,
    missing: MissingDataConfig,
    market_root: Path = DEFAULT_MARKET_DATA_ROOT,
) -> DataAuditReport:
    """Audit a CSV dataset without modifying it. Returns a full report."""
    resolved = Path(path).expanduser().resolve()
    if is_under_market_root(resolved, market_root):
        assert_market_readonly(resolved, market_root)
    if not resolved.is_file():
        raise DataError(f"Dataset not found: {resolved}")
    if source.format != "csv":
        raise DataError(f"Phase 1 audit supports CSV only, got {source.format!r}")

    with open_readonly(resolved, market_root) as handle:
        header = [
            part.strip()
            for part in handle.readline().decode("utf-8-sig").strip().split(",")
        ]
    missing_columns = [c for c in source.columns if c not in header]
    if missing_columns:
        raise SchemaError(f"{resolved.name}: missing columns {missing_columns}; header={header}")

    detected_format = detect_timestamp_format(resolved)
    parse_format = detected_format

    accumulator = _Accumulator()
    chunk_index = 0
    logger.info("auditing %s (format=%s, chunk_rows=%s)", resolved, detected_format, source.chunk_rows)
    try:
        for chunk in iter_csv_chunks(
            resolved,
            columns=source.columns,
            chunk_rows=source.chunk_rows,
            timestamp_format=parse_format,
        ):
            chunk_index += 1
            if chunk.empty:
                continue
            accumulator.observe(chunk, missing.expected_interval_seconds, parse_format)
            if chunk_index % 5 == 0:
                logger.info("audited %s rows", f"{accumulator.rows:,}")
    except ValueError as exc:
        raise DataError(f"Failed to parse {resolved.name}: {exc}") from exc

    if accumulator.rows == 0:
        raise DataError(f"{resolved.name}: no data rows")

    interval = missing.expected_interval_seconds
    expected_bars = 0
    coverage = 0.0
    span_seconds = 0
    if accumulator.first_ts is not None and accumulator.last_ts is not None:
        span_seconds = max(0, accumulator.last_ts - accumulator.first_ts)
        expected_bars = span_seconds // interval + 1
        if expected_bars > 0:
            coverage = (expected_bars - accumulator.missing_bars) / expected_bars
            coverage = float(min(1.0, max(0.0, coverage)))

    zero_ratio = accumulator.zero_volume_rows / accumulator.rows if accumulator.rows else 0.0
    total_ohlc_violations = accumulator.ohlc.total
    null_total = sum(accumulator.nulls.values())

    checks: list[CheckResult] = []
    header_ok = tuple(header) == tuple(source.columns)
    _add(
        checks,
        "schema",
        _status(header_ok),
        "Header matches configured canonical schema"
        if header_ok
        else f"Header differs from configured schema: observed={header}",
        {"observed": header, "expected": list(source.columns)},
    )
    _add(
        checks,
        "timestamp_format",
        _status(detected_format == source.timestamp.format),
        f"Detected {detected_format}, configured {source.timestamp.format}",
        {"detected": detected_format, "configured": source.timestamp.format},
    )
    _add(
        checks,
        "null_values",
        _status(null_total == 0),
        f"{null_total} null values across required columns" if null_total else "No null values",
        accumulator.nulls,
    )
    duplicate_ok = accumulator.duplicate_rows <= validation.max_tolerated_duplicate_rows
    _add(
        checks,
        "duplicate_timestamps",
        _status(duplicate_ok, FAIL if validation.fail_on_duplicates else WARN),
        f"{accumulator.duplicate_rows} duplicate timestamp rows",
        {"duplicate_rows": accumulator.duplicate_rows},
    )
    order_ok = accumulator.out_of_order_rows <= validation.max_tolerated_out_of_order_rows
    _add(
        checks,
        "timestamp_order",
        _status(order_ok, FAIL if validation.fail_on_out_of_order else WARN),
        f"{accumulator.out_of_order_rows} out-of-order rows"
        if accumulator.out_of_order_rows
        else "Timestamps are strictly increasing",
        {"out_of_order_rows": accumulator.out_of_order_rows},
    )
    _add(
        checks,
        "interval_alignment",
        _status(accumulator.misaligned_rows == 0 and accumulator.fractional_rows == 0, WARN),
        f"{accumulator.misaligned_rows} gaps not aligned to {interval}s; "
        f"{accumulator.fractional_rows} fractional timestamps",
        {
            "misaligned_interval_rows": accumulator.misaligned_rows,
            "fractional_timestamp_rows": accumulator.fractional_rows,
        },
    )
    coverage_ok = accumulator.missing_bars == 0
    coverage_below_min = coverage < missing.min_coverage_ratio
    gap_status = PASS
    if not coverage_ok:
        gap_status = WARN
    if coverage_below_min and missing.policy == "reject":
        gap_status = FAIL
    _add(
        checks,
        "missing_candles",
        gap_status,
        f"{accumulator.missing_bars} missing bars across {accumulator.gap_count} gaps "
        f"(coverage {coverage:.6f})",
        {
            "missing_bars": accumulator.missing_bars,
            "gap_count": accumulator.gap_count,
            "expected_bars": expected_bars,
            "coverage_ratio": coverage,
            "policy": missing.policy,
        },
    )
    ohlc_ok = total_ohlc_violations == 0
    _add(
        checks,
        "ohlc_consistency",
        _status(ohlc_ok, FAIL if validation.fail_on_invalid_ohlc else WARN),
        "OHLC relationships valid" if ohlc_ok else f"{total_ohlc_violations} OHLC violations",
        {
            "high_below_low": accumulator.ohlc.high_below_low,
            "high_below_open": accumulator.ohlc.high_below_open,
            "high_below_close": accumulator.ohlc.high_below_close,
            "low_above_open": accumulator.ohlc.low_above_open,
            "low_above_close": accumulator.ohlc.low_above_close,
        },
    )
    price_ok = accumulator.ohlc.nonpositive_price == 0 and accumulator.ohlc.nonfinite_price == 0
    _add(
        checks,
        "price_validity",
        _status(price_ok, FAIL if validation.fail_on_nonpositive_price else WARN),
        f"{accumulator.ohlc.nonpositive_price} non-positive and "
        f"{accumulator.ohlc.nonfinite_price} non-finite prices",
        {
            "nonpositive_price": accumulator.ohlc.nonpositive_price,
            "nonfinite_price": accumulator.ohlc.nonfinite_price,
        },
    )
    volume_ok = accumulator.negative_volume_rows == 0
    _add(
        checks,
        "negative_volume",
        _status(volume_ok, FAIL if validation.fail_on_negative_volume else WARN),
        f"{accumulator.negative_volume_rows} negative volume rows",
        {"negative_rows": accumulator.negative_volume_rows},
    )
    zero_status = WARN if zero_ratio >= validation.zero_volume_warn_ratio else PASS
    _add(
        checks,
        "zero_volume",
        zero_status,
        f"{accumulator.zero_volume_rows} zero-volume candles ({zero_ratio:.2%})",
        {"zero_rows": accumulator.zero_volume_rows, "zero_ratio": zero_ratio},
    )

    statuses = [c.status for c in checks]
    status = FAIL if FAIL in statuses else (WARN if WARN in statuses else PASS)
    issues = [f"[{c.status}] {c.name}: {c.message}" for c in checks if c.status != PASS]

    largest_gaps = tuple(
        GapRecord(
            start_utc=epoch_to_iso(start),
            end_utc=epoch_to_iso(end),
            missing_seconds=int(end - start),
            missing_bars=int(-neg_missing),
        )
        for neg_missing, start, end in sorted(accumulator.gap_heap)
    )

    sha = sha256_file(resolved)
    dataset_version = dataset_version_from_sha256(sha, accumulator.rows)

    columns = []
    for col in source.columns:
        dtype = accumulator.dtypes.get(col, "unknown")
        if col == source.timestamp.column and detected_format.startswith("epoch_"):
            dtype = "int64"
        columns.append(
            ColumnProfile(
                name=col,
                dtype=dtype,
                null_count=accumulator.nulls.get(col, 0),
                min_value=accumulator.minima.get(col),
                max_value=accumulator.maxima.get(col),
            )
        )

    report = DataAuditReport(
        audit_version=AUDIT_VERSION,
        engine_version=ENGINE_VERSION,
        status=status,
        identity=DatasetIdentity(
            source_path=str(resolved),
            size_bytes=resolved.stat().st_size,
            sha256=sha,
            dataset_version=dataset_version,
            created_utc=iso_utc(),
        ),
        schema=SchemaAudit(
            expected_columns=tuple(source.columns),
            observed_columns=tuple(header),
            header_ok=header_ok,
            columns=tuple(columns),
        ),
        timestamps=TimestampAudit(
            column=source.timestamp.column,
            format=detected_format,
            timezone=source.timestamp.timezone,
            first_utc=None if accumulator.first_ts is None else epoch_to_iso(accumulator.first_ts),
            last_utc=None if accumulator.last_ts is None else epoch_to_iso(accumulator.last_ts),
            span_seconds=span_seconds,
            expected_bars=expected_bars,
            actual_bars=accumulator.rows,
            missing_bars=accumulator.missing_bars,
            coverage_ratio=round(coverage, 12),
            duplicate_rows=accumulator.duplicate_rows,
            out_of_order_rows=accumulator.out_of_order_rows,
            misaligned_interval_rows=accumulator.misaligned_rows,
            fractional_timestamp_rows=accumulator.fractional_rows,
            null_timestamps=accumulator.null_timestamps,
        ),
        gaps=GapAudit(
            gap_count=accumulator.gap_count,
            total_missing_bars=accumulator.missing_bars,
            largest_gap_bars=int(-accumulator.gap_heap[0][0]) if accumulator.gap_heap else 0,
            largest_gaps=largest_gaps,
        ),
        ohlc=accumulator.ohlc,
        volume=VolumeAudit(
            negative_rows=accumulator.negative_volume_rows,
            zero_rows=accumulator.zero_volume_rows,
            zero_ratio=round(zero_ratio, 12),
            max_zero_run_bars=accumulator.max_zero_run,
            total_volume=accumulator.total_volume,
            null_volume_rows=accumulator.nonfinite_volume_rows,
        ),
        checks=tuple(checks),
        issues=tuple(issues),
        generated_utc=iso_utc(utc_now()),
    )
    logger.info(
        "audit complete: status=%s rows=%s coverage=%.6f missing=%s duplicates=%s",
        report.status,
        f"{report.timestamps.actual_bars:,}",
        report.timestamps.coverage_ratio,
        report.timestamps.missing_bars,
        report.timestamps.duplicate_rows,
    )
    return report


def audit_from_config(config: Any, path: str | Path | None = None) -> DataAuditReport:
    data: DataConfig = config.data
    return audit_dataset(
        path or data.source.path,
        source=data.source,
        validation=data.validation,
        missing=data.missing,
    )


def audit_dataframe(
    frame: pd.DataFrame,
    source: SourceConfig,
    validation: ValidationConfig,
    missing: MissingDataConfig,
    name: str = "synthetic",
) -> DataAuditReport:
    """Audit an in-memory frame (tests). Never uses the market-data guard."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / f"{name}.csv"
        export = frame.copy()
        if "timestamp" in export and not export["timestamp"].empty:
            export["timestamp"] = export["timestamp"].astype("int64")
        export.to_csv(target, index=False)
        return audit_dataset(target, source, validation, missing)
