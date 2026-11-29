"""Gated CSV -> Parquet conversion with UTC-aligned OHLCV aggregation.

Conversion is refused unless the dataset passed an audit AND the user explicitly
approved that exact checksum. Source files are only ever opened read-only.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..config import AppConfig
from ..errors import ConversionRefused, DataError
from ..log import get_logger
from ..models import DatasetManifest, iso_utc
from ..paths import is_under_market_root
from ..version import ENGINE_VERSION
from .schema import OHLCV_COLUMNS, iter_csv_chunks, parse_timestamps, sha256_file
from .transform import bucket_ids, timeframe_seconds
from .validation import validate_parquet

logger = get_logger("data.convert")

_APPROVAL_LINE = re.compile(r"^([a-z0-9_]+):\s*(.*)$")


@dataclass(frozen=True)
class ApprovalInfo:
    sha256: str
    dataset_version: str
    approved_utc: str
    audit_report: str
    audit_status: str
    note: str


def _parquet_schema(include_complete: bool) -> pa.Schema:
    fields = [pa.field("timestamp", pa.int64())]
    fields += [pa.field(col, pa.float64()) for col in OHLCV_COLUMNS]
    if include_complete:
        fields.append(pa.field("is_complete", pa.bool_()))
    return pa.schema(fields)


def _write_frame(writer: pq.ParquetWriter, frame: pd.DataFrame, schema: pa.Schema, row_group_size: int) -> int:
    if frame.empty:
        return 0
    table = pa.Table.from_pandas(
        frame.loc[:, [f.name for f in schema]], schema=schema, preserve_index=False
    )
    writer.write_table(table, row_group_size=row_group_size)
    return table.num_rows


def _aggregate_work(
    work: pd.DataFrame, expected: int, incomplete: str
) -> tuple[pd.DataFrame, int]:
    """Aggregate rows carrying a `_bucket` column; return (frame, dropped_buckets)."""
    if work.empty:
        return pd.DataFrame(columns=["timestamp", *OHLCV_COLUMNS]), 0

    if expected == 1:
        aggregated = work.loc[:, ["_bucket", *OHLCV_COLUMNS]].copy()
        aggregated["is_complete"] = True
    else:
        aggregated = (
            work.groupby("_bucket", sort=True)
            .agg(
                open=("open", "first"),
                high=("high", "max"),
                low=("low", "min"),
                close=("close", "last"),
                volume=("volume", "sum"),
                _bars=("open", "size"),
            )
            .reset_index()
        )
        aggregated["is_complete"] = aggregated["_bars"] == expected
        aggregated = aggregated.drop(columns=["_bars"])

    dropped = 0
    if incomplete == "drop":
        dropped = int(np.count_nonzero(~aggregated["is_complete"]))
        aggregated = aggregated[aggregated["is_complete"]]
    aggregated = aggregated.rename(columns={"_bucket": "timestamp"})
    columns = ["timestamp", *OHLCV_COLUMNS]
    if incomplete == "keep_flagged":
        columns.append("is_complete")
    aggregated = aggregated.loc[:, columns]
    aggregated = aggregated.sort_values("timestamp", kind="stable").reset_index(drop=True)
    for col in OHLCV_COLUMNS:
        aggregated[col] = aggregated[col].astype("float64")
    aggregated["timestamp"] = aggregated["timestamp"].astype("int64")
    return aggregated, dropped


def _atomic_replace(tmp: Path, target: Path) -> None:
    os.replace(tmp, target)


def _convert_timeframe(
    config: AppConfig,
    timeframe: str,
    target: Path,
    source_sha256: str,
) -> DatasetManifest:
    source = config.data.source
    tf_seconds = timeframe_seconds(timeframe)
    interval = config.data.missing.expected_interval_seconds
    expected = max(1, tf_seconds // interval)
    incomplete = config.data.missing.aggregation_incomplete_bar
    if incomplete == "keep_flagged" and timeframe == "1m":
        incomplete = "drop"

    # Enforce the read-only market-data boundary before any filesystem writes.
    if is_under_market_root(target):
        raise ConversionRefused(f"Refusing to write inside market-data root: {target}")

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    if tmp.exists():
        tmp.unlink()

    schema = _parquet_schema(include_complete=incomplete == "keep_flagged")
    rows_in = rows_out = dropped = 0
    carry: pd.DataFrame | None = None

    writer = pq.ParquetWriter(tmp, schema, compression=config.data.conversion.parquet_compression)
    try:
        for chunk in iter_csv_chunks(
            source.path,
            columns=source.columns,
            chunk_rows=source.chunk_rows,
            timestamp_format=source.timestamp.format,
        ):
            rows_in += len(chunk)
            seconds = parse_timestamps(chunk["timestamp"], source.timestamp.format)
            work = chunk.copy()
            work["timestamp"] = seconds
            work = work[seconds >= 0]
            if work.empty:
                continue
            work["_bucket"] = bucket_ids(work["timestamp"].to_numpy(dtype="int64"), tf_seconds)

            if carry is not None:
                work = pd.concat([carry, work], ignore_index=True)

            last_bucket = int(work["_bucket"].iloc[-1])
            finished = work[work["_bucket"] < last_bucket]
            carry = work[work["_bucket"] == last_bucket].copy()
            if not finished.empty:
                aggregated, dropped_now = _aggregate_work(finished, expected, incomplete)
                dropped += dropped_now
                rows_out += _write_frame(
                    writer, aggregated, schema, config.data.conversion.parquet_row_group_size
                )
            logger.info("convert %s: %s rows in, %s rows out", timeframe, f"{rows_in:,}", f"{rows_out:,}")

        if carry is not None and not carry.empty:
            aggregated, dropped_now = _aggregate_work(carry, expected, incomplete)
            dropped += dropped_now
            rows_out += _write_frame(
                writer, aggregated, schema, config.data.conversion.parquet_row_group_size
            )
    except Exception:
        writer.close()
        if tmp.exists():
            tmp.unlink()
        raise
    writer.close()

    _atomic_replace(tmp, target)

    timestamp_table = pq.read_table(target, columns=["timestamp"])
    timestamps = timestamp_table.column("timestamp").to_numpy()
    first_utc = last_utc = None
    if timestamps.size:
        first_utc = pd.Timestamp(int(timestamps.min()), unit="s", tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
        last_utc = pd.Timestamp(int(timestamps.max()), unit="s", tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")

    validation = validate_parquet(
        target,
        symbol=config.market.market.symbol,
        timeframe=timeframe,
        interval_seconds=tf_seconds,
    )
    if not validation.passed:
        raise DataError(
            f"Converted parquet failed validation ({validation.status}): "
            f"{[c.name for c in validation.checks if c.status == 'FAIL']}"
        )

    manifest = validation.manifest
    manifest = DatasetManifest(
        **{
            **manifest.to_dict(),
            "source_path": str(source.path),
            "notes": (
                f"converted from {source.path.name} (sha256={source_sha256[:16]}); "
                f"rows_in={rows_in}; incomplete_buckets_dropped={dropped}; "
                f"policy={incomplete}"
            ),
        }
    )
    manifest_path = target.parent / "manifest.json"
    manifest_path.write_text(json.dumps(manifest.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    logger.info(
        "converted %s -> %s (%s rows, %s incomplete buckets dropped)",
        timeframe,
        target,
        f"{manifest.row_count:,}",
        f"{dropped:,}",
    )
    return manifest


def read_approval(config: AppConfig) -> ApprovalInfo | None:
    marker = config.data.conversion.approval_marker
    if not marker.is_file():
        return None
    values: dict[str, str] = {}
    for line in marker.read_text(encoding="utf-8").splitlines():
        match = _APPROVAL_LINE.match(line.strip())
        if match:
            values[match.group(1)] = match.group(2)
    if "sha256" not in values:
        raise ConversionRefused(f"Approval marker {marker} has no sha256 field")
    return ApprovalInfo(
        sha256=values.get("sha256", ""),
        dataset_version=values.get("dataset_version", ""),
        approved_utc=values.get("approved_utc", ""),
        audit_report=values.get("audit_report", ""),
        audit_status=values.get("audit_status", ""),
        note=values.get("note", ""),
    )


def approve_dataset(config: AppConfig, note: str = "") -> Path:
    """Approve the exact checksum of the current source after a completed audit."""
    audit_path = config.project_root / "data_audit" / "latest.json"
    if not audit_path.is_file():
        raise ConversionRefused(
            "No audit report found. Run 'python sc.py data audit' before approving."
        )
    report = json.loads(audit_path.read_text(encoding="utf-8"))
    if report.get("status") == "FAIL":
        raise ConversionRefused("Audit status is FAIL; fix or explicitly review the data first.")
    reported_sha = report.get("identity", {}).get("sha256", "")
    actual_sha = sha256_file(config.data.source.path)
    if reported_sha != actual_sha:
        raise ConversionRefused(
            "Source file changed since the latest audit. Re-run 'data audit' before approving."
        )

    marker = config.data.conversion.approval_marker
    marker.parent.mkdir(parents=True, exist_ok=True)
    safe_note = " ".join(note.split())
    content = "\n".join(
        [
            "# Dataset approval",
            f"sha256: {actual_sha}",
            f"dataset_version: {report.get('identity', {}).get('dataset_version', '')}",
            f"audit_status: {report.get('status', '')}",
            f"audit_report: {audit_path}",
            f"approved_utc: {iso_utc()}",
            f"engine_version: {ENGINE_VERSION}",
            f"note: {safe_note}",
            "",
            "This approval applies only to the checksum above. Any data change invalidates it.",
            "",
        ]
    )
    marker.write_text(content, encoding="utf-8")
    logger.info("dataset approved: %s", marker)
    return marker


def require_approval(config: AppConfig, source_sha256: str | None = None) -> ApprovalInfo | None:
    if not config.data.conversion.requires_approval:
        return None
    info = read_approval(config)
    if info is None:
        raise ConversionRefused(
            f"Conversion requires approval. Create {config.data.conversion.approval_marker} "
            "via 'python sc.py data approve --note \"...\"' after reviewing the audit."
        )
    sha = source_sha256 or sha256_file(config.data.source.path)
    if info.sha256 != sha:
        raise ConversionRefused(
            "Approval checksum does not match the current source file. Re-run the audit and approve again."
        )
    return info


def convert_dataset(
    config: AppConfig,
    *,
    approve: bool,
    timeframes: Sequence[str] | None = None,
    output_dir: Path | None = None,
) -> list[DatasetManifest]:
    """Convert the approved source into Parquet datasets (one per timeframe)."""
    if not approve:
        raise ConversionRefused("Pass --approve to confirm conversion of the approved dataset.")
    source = config.data.source
    if source.format != "csv":
        raise ConversionRefused(
            f"Source format is {source.format!r}; conversion expects the original CSV."
        )
    if not source.path.is_file():
        raise DataError(f"Source dataset not found: {source.path}")

    sha = sha256_file(source.path)
    approval = require_approval(config, sha)
    if approval is not None:
        logger.info(
            "approval verified (audit status=%s, approved=%s)",
            approval.audit_status,
            approval.approved_utc,
        )

    requested = tuple(timeframes or config.data.timeframes)
    unknown = [tf for tf in requested if tf not in config.data.timeframes]
    if unknown:
        raise ConversionRefused(f"Timeframes not configured in data.yaml: {unknown}")

    base = Path(output_dir) if output_dir else config.data.conversion.output_dir
    if is_under_market_root(base):
        raise ConversionRefused(f"Refusing to write inside market-data root: {base}")

    manifests: list[DatasetManifest] = []
    for timeframe in requested:
        target = base / config.market.market.symbol.lower() / timeframe / "data.parquet"
        manifests.append(_convert_timeframe(config, timeframe, target, sha))
    return manifests
