"""Raw results database (DuckDB) and immutable Parquet ingestion.

This database is the permanent computation record. Filtering, evaluation and
walk-forward code must never mutate these tables.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import duckdb
import pandas as pd

from ..data.schema import file_sha256_generic
from ..errors import DataError
from ..execution.archives import (
    RESULT_COLUMNS,
    read_manifest,
    verify_manifest_files,
)
from ..log import get_logger
from ..models import iso_utc

logger = get_logger("raw_storage")

RESULT_SCHEMA_SQL = ", ".join(
    [
        "experiment_id VARCHAR",
        "batch_id VARCHAR",
        "strategy_id VARCHAR",
        "combination_index BIGINT",
        "template_id VARCHAR",
        "family VARCHAR",
        "side VARCHAR",
        "status VARCHAR",
        "error VARCHAR",
        "config_json VARCHAR",
        "metrics_json VARCHAR",
        "search_space_version VARCHAR",
        "dataset_version VARCHAR",
        "engine_version VARCHAR",
        "total_net_return DOUBLE",
        "max_drawdown DOUBLE",
        "sharpe DOUBLE",
        "sortino DOUBLE",
        "profit_factor DOUBLE",
        "win_rate DOUBLE",
        "avg_winning_trade DOUBLE",
        "avg_losing_trade DOUBLE",
        "trade_count BIGINT",
        "winning_trades BIGINT",
        "losing_trades BIGINT",
        "avg_holding_seconds DOUBLE",
        "recovery_factor DOUBLE",
        "expectancy DOUBLE",
        "monthly_volatility DOUBLE",
        "profitable_month_ratio DOUBLE",
        "monthly_activity_ratio DOUBLE",
        "mean_monthly_return DOUBLE",
        "best_month DOUBLE",
        "worst_month DOUBLE",
        "max_consecutive_profitable_months BIGINT",
        "max_consecutive_losing_months BIGINT",
        "completed_months BIGINT",
        "gross_profit DOUBLE",
        "gross_loss DOUBLE",
        "net_profit DOUBLE",
        "fees DOUBLE",
        "slippage DOUBLE",
        "final_equity DOUBLE",
        "exposure DOUBLE",
        "data_coverage_ratio DOUBLE",
        "valid_execution BOOLEAN",
    ]
)

DDL = f"""
CREATE TABLE IF NOT EXISTS experiments (
    experiment_id VARCHAR PRIMARY KEY,
    search_space_version VARCHAR NOT NULL,
    config_hash VARCHAR NOT NULL,
    config_version VARCHAR NOT NULL,
    dataset_version VARCHAR NOT NULL,
    dataset_path VARCHAR,
    dataset_first_utc VARCHAR,
    dataset_last_utc VARCHAR,
    engine_version VARCHAR NOT NULL,
    total_combinations BIGINT NOT NULL,
    created_utc VARCHAR NOT NULL,
    metadata_json VARCHAR
);

CREATE TABLE IF NOT EXISTS batches (
    batch_id VARCHAR PRIMARY KEY,
    experiment_id VARCHAR NOT NULL,
    start_index BIGINT NOT NULL,
    end_index BIGINT NOT NULL,
    search_space_version VARCHAR NOT NULL,
    dataset_version VARCHAR NOT NULL,
    engine_version VARCHAR NOT NULL,
    status VARCHAR NOT NULL,
    planned_utc VARCHAR,
    completed_utc VARCHAR,
    worker_id VARCHAR,
    results_path VARCHAR,
    monthly_path VARCHAR,
    results_sha256 VARCHAR,
    monthly_sha256 VARCHAR,
    result_rows BIGINT,
    monthly_rows BIGINT,
    UNIQUE (experiment_id, start_index, end_index)
);

CREATE TABLE IF NOT EXISTS results (
    {RESULT_SCHEMA_SQL},
    ingested_utc VARCHAR,
    PRIMARY KEY (experiment_id, strategy_id),
    UNIQUE (experiment_id, combination_index)
);

CREATE TABLE IF NOT EXISTS monthly_archives (
    experiment_id VARCHAR NOT NULL,
    batch_id VARCHAR NOT NULL,
    path VARCHAR NOT NULL,
    sha256 VARCHAR NOT NULL,
    row_count BIGINT NOT NULL,
    ingested_utc VARCHAR NOT NULL,
    PRIMARY KEY (experiment_id, batch_id)
);
"""


def connect(path: str | Path, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(target), read_only=read_only)


def initialize_raw_db(path: str | Path) -> None:
    with connect(path) as connection:
        connection.execute(DDL)


@dataclass(frozen=True)
class IngestReport:
    batch_id: str
    status: str
    result_rows: int
    monthly_rows: int
    skipped: bool
    experiment_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "status": self.status,
            "result_rows": self.result_rows,
            "monthly_rows": self.monthly_rows,
            "skipped": self.skipped,
            "experiment_id": self.experiment_id,
        }


def register_experiment(
    db_path: str | Path,
    *,
    experiment_id: str,
    search_space_version: str,
    config_hash: str,
    config_version: str,
    dataset_version: str,
    dataset_path: str,
    dataset_first_utc: str,
    dataset_last_utc: str,
    engine_version: str,
    total_combinations: int,
    metadata: Mapping[str, Any] | None = None,
) -> None:
    initialize_raw_db(db_path)
    created = iso_utc()
    with connect(db_path) as connection:
        existing = connection.execute(
            "SELECT search_space_version, dataset_version, total_combinations, config_hash FROM experiments WHERE experiment_id=?",
            [experiment_id],
        ).fetchone()
        if existing is not None:
            if existing[:3] != (search_space_version, dataset_version, total_combinations):
                raise DataError(
                    f"experiment {experiment_id} already exists with different identity: {existing}"
                )
            if existing[3] != config_hash:
                raise DataError(
                    f"experiment {experiment_id} exists with a different configuration hash"
                )
            return
        connection.execute(
            """
            INSERT INTO experiments (
                experiment_id, search_space_version, config_hash, config_version,
                dataset_version, dataset_path, dataset_first_utc, dataset_last_utc,
                engine_version, total_combinations, created_utc, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                experiment_id,
                search_space_version,
                config_hash,
                config_version,
                dataset_version,
                dataset_path,
                dataset_first_utc,
                dataset_last_utc,
                engine_version,
                int(total_combinations),
                created,
                json.dumps(metadata or {}, sort_keys=True, default=str),
            ],
        )


def register_batches(db_path: str | Path, batches: Sequence[Any]) -> int:
    """Insert planned batches; existing identical rows are ignored."""
    inserted = 0
    with connect(db_path) as connection:
        for batch in batches:
            existing = connection.execute(
                "SELECT start_index, end_index FROM batches WHERE batch_id=?",
                [batch.batch_id],
            ).fetchone()
            if existing is not None:
                if existing != (batch.start_index, batch.end_index):
                    raise DataError(f"batch id collision: {batch.batch_id}")
                continue
            connection.execute(
                """
                INSERT INTO batches (
                    batch_id, experiment_id, start_index, end_index,
                    search_space_version, dataset_version, engine_version, status, planned_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'PENDING', ?)
                """,
                [
                    batch.batch_id,
                    batch.experiment_id,
                    batch.start_index,
                    batch.end_index,
                    batch.search_space_version,
                    "",
                    "",
                    iso_utc(),
                ],
            )
            inserted += 1
    return inserted


def _fill_planned_batch_versions(
    connection: duckdb.DuckDBPyConnection, experiment_id: str, dataset_version: str, engine_version: str
) -> None:
    connection.execute(
        "UPDATE batches SET dataset_version=?, engine_version=? WHERE experiment_id=? AND status='PENDING'",
        [dataset_version, engine_version, experiment_id],
    )


def ingest_manifest(db_path: str | Path, manifest_path: str | Path) -> IngestReport:
    manifest = read_manifest(manifest_path)
    experiment_id = str(manifest["experiment_id"])
    batch_id = str(manifest["batch_id"])
    if manifest.get("status") != "COMPLETED":
        raise DataError(f"batch {batch_id} is not complete and cannot be ingested")

    with connect(db_path) as connection:
        connection.execute(DDL)
        existing = connection.execute(
            "SELECT status, results_sha256, result_rows, monthly_rows FROM batches WHERE batch_id=?",
            [batch_id],
        ).fetchone()
        if existing is not None and existing[0] == "COMPLETED":
            if existing[1] == manifest["results_sha256"]:
                return IngestReport(
                    batch_id=batch_id,
                    status="COMPLETED",
                    result_rows=int(existing[2] or 0),
                    monthly_rows=int(existing[3] or 0),
                    skipped=True,
                    experiment_id=experiment_id,
                )
            raise DataError(
                f"batch {batch_id} already ingested with a different checksum"
            )

        experiment = connection.execute(
            "SELECT search_space_version, dataset_version, engine_version, config_hash FROM experiments WHERE experiment_id=?",
            [experiment_id],
        ).fetchone()
        if experiment is None:
            raise DataError(f"experiment {experiment_id} is not registered")
        if (
            experiment[0] != manifest["search_space_version"]
            or experiment[1] != manifest["dataset_version"]
            or experiment[2] != manifest["engine_version"]
        ):
            raise DataError("manifest versions do not match registered experiment")
        if experiment[3] != manifest.get("config_hash"):
            raise DataError("manifest config hash does not match registered experiment")

        counts = verify_manifest_files(manifest)
        results_path = manifest["results_path"]
        monthly_path = manifest["monthly_path"]
        stats = connection.execute(
            """
            SELECT COUNT(*), COUNT(DISTINCT strategy_id), MIN(combination_index),
                   MAX(combination_index), SUM(CASE WHEN status='COMPLETED' THEN 1 ELSE 0 END)
            FROM read_parquet(?)
            """,
            [results_path],
        ).fetchone()
        total, distinct, min_index, max_index, completed = stats
        expected = int(manifest["end_index"]) - int(manifest["start_index"])
        if total != expected or distinct != expected:
            raise DataError(f"batch result rows are incomplete: {stats}")
        if min_index != int(manifest["start_index"]) or max_index != int(manifest["end_index"]) - 1:
            raise DataError(f"batch index range is incorrect: {min_index}..{max_index}")
        if int(completed) != int(manifest["completed_count"]):
            raise DataError("completed count does not match manifest")

        columns = ", ".join(RESULT_COLUMNS)
        now = iso_utc()
        connection.execute("BEGIN TRANSACTION")
        try:
            connection.execute(
                f"""
                INSERT INTO results ({columns}, ingested_utc)
                SELECT {columns}, ? FROM read_parquet(?)
                ON CONFLICT DO NOTHING
                """,
                [now, results_path],
            )
            connection.execute(
                "DELETE FROM monthly_archives WHERE experiment_id=? AND batch_id=?",
                [experiment_id, batch_id],
            )
            connection.execute(
                "INSERT INTO monthly_archives VALUES (?, ?, ?, ?, ?, ?)",
                [
                    experiment_id,
                    batch_id,
                    str(monthly_path),
                    str(manifest["monthly_sha256"]),
                    int(counts["monthly_rows"]),
                    now,
                ],
            )
            if existing is None:
                connection.execute(
                    """
                    INSERT INTO batches (
                        batch_id, experiment_id, start_index, end_index,
                        search_space_version, dataset_version, engine_version, status,
                        planned_utc, completed_utc, worker_id, results_path, monthly_path,
                        results_sha256, monthly_sha256, result_rows, monthly_rows
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'COMPLETED', ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        batch_id,
                        experiment_id,
                        int(manifest["start_index"]),
                        int(manifest["end_index"]),
                        manifest["search_space_version"],
                        manifest["dataset_version"],
                        manifest["engine_version"],
                        now,
                        now,
                        manifest.get("worker_id"),
                        str(results_path),
                        str(monthly_path),
                        manifest["results_sha256"],
                        manifest["monthly_sha256"],
                        int(counts["result_rows"]),
                        int(counts["monthly_rows"]),
                    ],
                )
            else:
                connection.execute(
                    """
                    UPDATE batches SET status='COMPLETED', completed_utc=?, worker_id=?,
                        results_path=?, monthly_path=?, results_sha256=?, monthly_sha256=?,
                        result_rows=?, monthly_rows=?, search_space_version=?,
                        dataset_version=?, engine_version=?
                    WHERE batch_id=?
                    """,
                    [
                        now,
                        manifest.get("worker_id"),
                        str(results_path),
                        str(monthly_path),
                        manifest["results_sha256"],
                        manifest["monthly_sha256"],
                        int(counts["result_rows"]),
                        int(counts["monthly_rows"]),
                        manifest["search_space_version"],
                        manifest["dataset_version"],
                        manifest["engine_version"],
                        batch_id,
                    ],
                )
            connection.execute("COMMIT")
        except Exception:
            connection.execute("ROLLBACK")
            raise
        return IngestReport(
            batch_id=batch_id,
            status="COMPLETED",
            result_rows=int(counts["result_rows"]),
            monthly_rows=int(counts["monthly_rows"]),
            skipped=False,
            experiment_id=experiment_id,
        )


def list_manifests(archive_root: str | Path, experiment_id: str) -> list[Path]:
    root = Path(archive_root) / experiment_id
    if not root.is_dir():
        return []
    return sorted(root.glob("*/manifest.json"))


def experiment_status(db_path: str | Path, experiment_id: str) -> dict[str, Any]:
    with connect(db_path, read_only=True) as connection:
        experiment = connection.execute(
            "SELECT total_combinations, dataset_version, created_utc FROM experiments WHERE experiment_id=?",
            [experiment_id],
        ).fetchone()
        if experiment is None:
            raise DataError(f"experiment not found: {experiment_id}")
        batch_rows = connection.execute(
            "SELECT status, COUNT(*), COALESCE(SUM(end_index-start_index),0) FROM batches WHERE experiment_id=? GROUP BY status",
            [experiment_id],
        ).fetchall()
        totals = connection.execute(
            "SELECT COUNT(*), SUM(CASE WHEN status='COMPLETED' THEN 1 ELSE 0 END) FROM results WHERE experiment_id=?",
            [experiment_id],
        ).fetchone()
        return {
            "experiment_id": experiment_id,
            "total_combinations": int(experiment[0]),
            "dataset_version": experiment[1],
            "created_utc": experiment[2],
            "batches_by_status": {row[0]: int(row[1]) for row in batch_rows},
            "batches_combinations": {row[0]: int(row[2]) for row in batch_rows},
            "result_rows": int(totals[0] or 0),
            "completed_results": int(totals[1] or 0),
        }


def iter_results(
    db_path: str | Path, experiment_id: str, chunk_rows: int = 50_000
) -> Iterator[pd.DataFrame]:
    with connect(db_path, read_only=True) as connection:
        cursor = -1
        columns = ", ".join(RESULT_COLUMNS + ("ingested_utc",))
        while True:
            frame = connection.execute(
                f"""
                SELECT {columns} FROM results
                WHERE experiment_id=? AND combination_index > ?
                ORDER BY combination_index LIMIT ?
                """,
                [experiment_id, cursor, chunk_rows],
            ).fetchdf()
            if frame.empty:
                break
            cursor = int(frame["combination_index"].max())
            yield frame


def result_count(db_path: str | Path, experiment_id: str) -> int:
    with connect(db_path, read_only=True) as connection:
        row = connection.execute(
            "SELECT COUNT(*) FROM results WHERE experiment_id=?", [experiment_id]
        ).fetchone()
        return int(row[0] or 0)


def completed_strategy_ids(
    db_path: str | Path, experiment_id: str, limit: int | None = None
) -> list[str]:
    query = (
        "SELECT strategy_id FROM results WHERE experiment_id=? AND status='COMPLETED' "
        "ORDER BY combination_index"
    )
    params: list[Any] = [experiment_id]
    if limit is not None:
        query += " LIMIT ?"
        params.append(int(limit))
    with connect(db_path, read_only=True) as connection:
        rows = connection.execute(query, params).fetchall()
    return [str(row[0]) for row in rows]


def experiment_row(db_path: str | Path, experiment_id: str) -> dict[str, Any]:
    with connect(db_path, read_only=True) as connection:
        row = connection.execute(
            "SELECT * FROM experiments WHERE experiment_id=?", [experiment_id]
        ).fetchdf()
    if row.empty:
        raise DataError(f"experiment not found: {experiment_id}")
    return row.iloc[0].to_dict()


def batch_row(db_path: str | Path, batch_id: str) -> dict[str, Any]:
    with connect(db_path, read_only=True) as connection:
        row = connection.execute(
            "SELECT * FROM batches WHERE batch_id=?", [batch_id]
        ).fetchdf()
    if row.empty:
        raise DataError(f"batch not found: {batch_id}")
    return row.iloc[0].to_dict()


def results_head(
    db_path: str | Path, experiment_id: str, limit: int = 20
) -> pd.DataFrame:
    with connect(db_path, read_only=True) as connection:
        return connection.execute(
            """
            SELECT strategy_id, combination_index, template_id, status,
                   total_net_return, max_drawdown, sharpe, profit_factor,
                   trade_count, completed_months
            FROM results WHERE experiment_id=?
            ORDER BY combination_index LIMIT ?
            """,
            [experiment_id, int(limit)],
        ).fetchdf()


def monthly_paths(db_path: str | Path, experiment_id: str) -> list[str]:
    with connect(db_path, read_only=True) as connection:
        rows = connection.execute(
            "SELECT path FROM monthly_archives WHERE experiment_id=? ORDER BY batch_id",
            [experiment_id],
        ).fetchall()
    return [str(row[0]) for row in rows]


def load_monthly(
    db_path: str | Path,
    experiment_id: str,
    *,
    start_month: str | None = None,
    end_month: str | None = None,
    strategy_ids: Sequence[str] | None = None,
) -> pd.DataFrame:
    paths = monthly_paths(db_path, experiment_id)
    if not paths:
        return pd.DataFrame()
    quoted = "[" + ", ".join("'" + path.replace("'", "''") + "'" for path in paths) + "]"
    clauses = []
    params: list[Any] = []
    if start_month is not None:
        clauses.append("month >= ?")
        params.append(start_month)
    if end_month is not None:
        clauses.append("month <= ?")
        params.append(end_month)
    if strategy_ids is not None:
        clauses.append("list_contains(?, strategy_id)")
        params.append(list(strategy_ids))
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    with connect(db_path, read_only=True) as connection:
        return connection.execute(
            f"SELECT * FROM read_parquet({quoted}){where}", params
        ).fetchdf()


def configs_for_strategies(
    db_path: str | Path, experiment_id: str, strategy_ids: Sequence[str]
) -> pd.DataFrame:
    if not strategy_ids:
        return pd.DataFrame(columns=["strategy_id", "config_json", "template_id"])
    with connect(db_path, read_only=True) as connection:
        return connection.execute(
            """
            SELECT strategy_id, config_json, template_id, family
            FROM results WHERE experiment_id=? AND list_contains(?, strategy_id)
            """,
            [experiment_id, list(strategy_ids)],
        ).fetchdf()
