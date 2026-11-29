"""Immutable Parquet result/monthly archives and their explicit schemas."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import pyarrow as pa
import pyarrow.parquet as pq

from ..backtesting.models import BacktestResult
from ..errors import DataError
from ..strategy_generator.generator import canonical_json

RESULT_COLUMNS: tuple[str, ...] = (
    "experiment_id",
    "batch_id",
    "strategy_id",
    "combination_index",
    "template_id",
    "family",
    "side",
    "status",
    "error",
    "config_json",
    "metrics_json",
    "search_space_version",
    "dataset_version",
    "engine_version",
    "total_net_return",
    "max_drawdown",
    "sharpe",
    "sortino",
    "profit_factor",
    "win_rate",
    "avg_winning_trade",
    "avg_losing_trade",
    "trade_count",
    "winning_trades",
    "losing_trades",
    "avg_holding_seconds",
    "recovery_factor",
    "expectancy",
    "monthly_volatility",
    "profitable_month_ratio",
    "monthly_activity_ratio",
    "mean_monthly_return",
    "best_month",
    "worst_month",
    "max_consecutive_profitable_months",
    "max_consecutive_losing_months",
    "completed_months",
    "gross_profit",
    "gross_loss",
    "net_profit",
    "fees",
    "slippage",
    "final_equity",
    "exposure",
    "data_coverage_ratio",
    "valid_execution",
)

MONTHLY_COLUMNS: tuple[str, ...] = (
    "experiment_id",
    "batch_id",
    "strategy_id",
    "combination_index",
    "month",
    "beginning_equity",
    "ending_equity",
    "monthly_return",
    "max_drawdown",
    "trade_count",
    "winning_trades",
    "losing_trades",
    "gross_profit",
    "gross_loss",
    "fees",
    "slippage",
    "net_profit",
    "exposure",
)

_RESULT_TYPES: dict[str, pa.DataType] = {
    "experiment_id": pa.string(),
    "batch_id": pa.string(),
    "strategy_id": pa.string(),
    "combination_index": pa.int64(),
    "template_id": pa.string(),
    "family": pa.string(),
    "side": pa.string(),
    "status": pa.string(),
    "error": pa.string(),
    "config_json": pa.string(),
    "metrics_json": pa.string(),
    "search_space_version": pa.string(),
    "dataset_version": pa.string(),
    "engine_version": pa.string(),
}
for _name in RESULT_COLUMNS:
    _RESULT_TYPES.setdefault(_name, pa.float64())
for _name in (
    "trade_count",
    "winning_trades",
    "losing_trades",
    "max_consecutive_profitable_months",
    "max_consecutive_losing_months",
    "completed_months",
):
    _RESULT_TYPES[_name] = pa.int64()
_RESULT_TYPES["valid_execution"] = pa.bool_()

_MONTHLY_TYPES: dict[str, pa.DataType] = {
    "experiment_id": pa.string(),
    "batch_id": pa.string(),
    "strategy_id": pa.string(),
    "combination_index": pa.int64(),
    "month": pa.string(),
}
for _name in MONTHLY_COLUMNS:
    _MONTHLY_TYPES.setdefault(_name, pa.float64())
for _name in ("trade_count", "winning_trades", "losing_trades"):
    _MONTHLY_TYPES[_name] = pa.int64()

RESULT_SCHEMA = pa.schema([pa.field(name, _RESULT_TYPES[name]) for name in RESULT_COLUMNS])
MONTHLY_SCHEMA = pa.schema([pa.field(name, _MONTHLY_TYPES[name]) for name in MONTHLY_COLUMNS])


def _metric_payload(result: BacktestResult) -> dict[str, Any]:
    payload = dict(result.metrics)
    payload.pop("monthly_returns", None)
    return payload


def result_to_row(
    result: BacktestResult,
    strategy: Mapping[str, Any],
    *,
    experiment_id: str,
    batch_id: str,
    search_space_version: str,
    dataset_version: str,
    engine_version: str,
) -> dict[str, Any]:
    metrics = result.metrics
    row: dict[str, Any] = {
        "experiment_id": experiment_id,
        "batch_id": batch_id,
        "strategy_id": result.strategy_id,
        "combination_index": result.combination_index,
        "template_id": str(strategy.get("template_id", "")),
        "family": str(strategy.get("family", "")),
        "side": str(strategy.get("side", "")),
        "status": result.status,
        "error": result.error,
        "config_json": canonical_json(strategy),
        "metrics_json": canonical_json(_metric_payload(result)),
        "search_space_version": search_space_version,
        "dataset_version": dataset_version,
        "engine_version": engine_version,
        "valid_execution": bool(metrics.get("valid_execution", result.status == "COMPLETED")),
    }
    for name in RESULT_COLUMNS:
        if name in row:
            continue
        value = metrics.get(name)
        if _RESULT_TYPES[name] in (pa.int64(),):
            row[name] = None if value is None else int(value)
        elif _RESULT_TYPES[name] == pa.bool_():
            row[name] = None if value is None else bool(value)
        else:
            row[name] = None if value is None else float(value)
    return row


def monthly_rows_for_result(
    result: BacktestResult,
    *,
    experiment_id: str,
    batch_id: str,
) -> list[dict[str, Any]]:
    rows = []
    for record in result.monthly:
        row = record.to_row()
        row.update(
            {
                "experiment_id": experiment_id,
                "batch_id": batch_id,
                "strategy_id": result.strategy_id,
                "combination_index": result.combination_index,
            }
        )
        rows.append(row)
    return rows


def write_parquet_atomic(
    path: str | Path,
    rows: Sequence[Mapping[str, Any]],
    schema: pa.Schema,
    compression: str = "zstd",
    row_group_size: int = 100_000,
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    table = pa.Table.from_pylist([dict(row) for row in rows], schema=schema)
    pq.write_table(table, tmp, compression=compression, row_group_size=row_group_size)
    os.replace(tmp, target)
    return target


def combine_parquet(
    parts: Iterable[str | Path],
    target: str | Path,
    schema: pa.Schema,
    compression: str = "zstd",
) -> Path:
    destination = Path(target)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_name(destination.name + ".tmp")
    writer = pq.ParquetWriter(tmp, schema, compression=compression)
    try:
        for part in parts:
            table = pq.read_table(part).cast(schema, safe=False)
            writer.write_table(table)
    finally:
        writer.close()
    os.replace(tmp, destination)
    return destination


def parquet_row_count(path: str | Path) -> int:
    return int(pq.ParquetFile(path).metadata.num_rows)


def read_manifest(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if "batch_id" not in payload or "results_path" not in payload:
        raise DataError(f"invalid batch manifest: {path}")
    return payload


def verify_manifest_files(manifest: Mapping[str, Any]) -> dict[str, int]:
    from ..data.schema import file_sha256_generic

    results_path = Path(manifest["results_path"])
    monthly_path = Path(manifest["monthly_path"])
    for path in (results_path, monthly_path):
        if not path.is_file():
            raise DataError(f"archive missing: {path}")
    results_sha = file_sha256_generic(results_path)
    monthly_sha = file_sha256_generic(monthly_path)
    if results_sha != manifest["results_sha256"]:
        raise DataError(f"results checksum mismatch: {results_path}")
    if monthly_sha != manifest["monthly_sha256"]:
        raise DataError(f"monthly checksum mismatch: {monthly_path}")
    results_rows = parquet_row_count(results_path)
    monthly_rows = parquet_row_count(monthly_path)
    if results_rows != int(manifest["result_rows"]):
        raise DataError("results row count does not match manifest")
    if monthly_rows != int(manifest["monthly_rows"]):
        raise DataError("monthly row count does not match manifest")
    return {
        "result_rows": results_rows,
        "monthly_rows": monthly_rows,
    }


def validate_manifest(manifest_path: str | Path) -> dict[str, Any]:
    manifest = read_manifest(manifest_path)
    counts = verify_manifest_files(manifest)
    table = pq.read_table(
        manifest["results_path"],
        columns=["strategy_id", "combination_index", "status"],
    )
    strategy_ids = table.column("strategy_id").to_pylist()
    indices = table.column("combination_index").to_pylist()
    statuses = table.column("status").to_pylist()
    if len(set(strategy_ids)) != len(strategy_ids):
        raise DataError("duplicate strategy_id in batch results")
    if len(set(indices)) != len(indices):
        raise DataError("duplicate combination_index in batch results")
    start = int(manifest["start_index"])
    end = int(manifest["end_index"])
    if sorted(indices) != list(range(start, end)):
        raise DataError("batch results do not cover the declared index range exactly")
    completed = sum(1 for status in statuses if status == "COMPLETED")
    if completed != int(manifest["completed_count"]):
        raise DataError("completed status count does not match manifest")
    return {
        "batch_id": manifest["batch_id"],
        "experiment_id": manifest["experiment_id"],
        "status": manifest["status"],
        "result_rows": counts["result_rows"],
        "monthly_rows": counts["monthly_rows"],
        "completed_count": completed,
        "failed_count": len(statuses) - completed,
        "start_index": start,
        "end_index": end,
        "results_sha256": manifest["results_sha256"],
        "monthly_sha256": manifest["monthly_sha256"],
    }
