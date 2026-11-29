"""Evaluation database. Rebuildable; never touches the raw results database."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import duckdb

from ..models import iso_utc


DDL = """
CREATE TABLE IF NOT EXISTS filter_runs (
    run_id VARCHAR PRIMARY KEY,
    experiment_id VARCHAR NOT NULL,
    filter_version VARCHAR NOT NULL,
    config_hash VARCHAR NOT NULL,
    thresholds_json VARCHAR NOT NULL,
    raw_db_path VARCHAR NOT NULL,
    created_utc VARCHAR NOT NULL,
    finished_utc VARCHAR,
    status VARCHAR NOT NULL,
    total_evaluated BIGINT DEFAULT 0,
    passed_count BIGINT DEFAULT 0,
    rejected_count BIGINT DEFAULT 0
);

CREATE TABLE IF NOT EXISTS filter_results (
    run_id VARCHAR NOT NULL,
    strategy_id VARCHAR NOT NULL,
    combination_index BIGINT NOT NULL,
    decision VARCHAR NOT NULL,
    passed_criteria_json VARCHAR NOT NULL,
    failed_criteria_json VARCHAR NOT NULL,
    rejection_reasons VARCHAR NOT NULL,
    metrics_json VARCHAR NOT NULL,
    status VARCHAR,
    valid_execution BOOLEAN,
    total_net_return DOUBLE,
    mean_monthly_return DOUBLE,
    max_drawdown DOUBLE,
    profit_factor DOUBLE,
    sharpe DOUBLE,
    sortino DOUBLE,
    profitable_month_ratio DOUBLE,
    monthly_activity_ratio DOUBLE,
    trade_count BIGINT,
    completed_months BIGINT,
    max_consecutive_losing_months BIGINT,
    data_coverage_ratio DOUBLE,
    win_rate DOUBLE,
    expectancy DOUBLE,
    final_equity DOUBLE,
    exposure DOUBLE,
    evaluated_utc VARCHAR NOT NULL,
    PRIMARY KEY (run_id, strategy_id)
);

CREATE TABLE IF NOT EXISTS rankings (
    run_id VARCHAR NOT NULL,
    strategy_id VARCHAR NOT NULL,
    rank BIGINT NOT NULL,
    score DOUBLE,
    PRIMARY KEY (run_id, strategy_id)
);

CREATE TABLE IF NOT EXISTS wfo_runs (
    run_id VARCHAR PRIMARY KEY,
    experiment_id VARCHAR NOT NULL,
    mode VARCHAR NOT NULL,
    config_json VARCHAR NOT NULL,
    dataset_version VARCHAR NOT NULL,
    created_utc VARCHAR NOT NULL,
    finished_utc VARCHAR,
    status VARCHAR NOT NULL,
    summary_json VARCHAR
);

CREATE TABLE IF NOT EXISTS wfo_folds (
    run_id VARCHAR NOT NULL,
    fold_id VARCHAR NOT NULL,
    train_start VARCHAR NOT NULL,
    train_end VARCHAR NOT NULL,
    oos_start VARCHAR NOT NULL,
    oos_end VARCHAR NOT NULL,
    selected_strategy_ids_json VARCHAR NOT NULL,
    train_metrics_json VARCHAR NOT NULL,
    PRIMARY KEY (run_id, fold_id)
);

CREATE TABLE IF NOT EXISTS wfo_fold_results (
    run_id VARCHAR NOT NULL,
    fold_id VARCHAR NOT NULL,
    strategy_id VARCHAR NOT NULL,
    selected BOOLEAN NOT NULL,
    train_metrics_json VARCHAR NOT NULL,
    oos_metrics_json VARCHAR NOT NULL,
    PRIMARY KEY (run_id, fold_id, strategy_id)
);

CREATE TABLE IF NOT EXISTS wfo_oos_monthly (
    run_id VARCHAR NOT NULL,
    fold_id VARCHAR NOT NULL,
    strategy_id VARCHAR NOT NULL,
    month VARCHAR NOT NULL,
    monthly_return DOUBLE NOT NULL,
    trade_count BIGINT NOT NULL,
    PRIMARY KEY (run_id, fold_id, strategy_id, month)
);

CREATE TABLE IF NOT EXISTS wfo_summary (
    run_id VARCHAR PRIMARY KEY,
    aggregate_metrics_json VARCHAR NOT NULL,
    fold_count BIGINT NOT NULL,
    candidate_survival_rate DOUBLE,
    created_utc VARCHAR NOT NULL
);
"""


def connect(path: str | Path, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(target), read_only=read_only)


def initialize_evaluation_db(path: str | Path) -> None:
    with connect(path) as connection:
        connection.execute(DDL)


def reset_evaluation_db(path: str | Path) -> None:
    target = Path(path)
    if target.exists():
        target.unlink()
    initialize_evaluation_db(target)


def start_filter_run(
    path: str | Path,
    *,
    run_id: str,
    experiment_id: str,
    filter_version: str,
    config_hash: str,
    thresholds: Mapping[str, Any],
    raw_db_path: str,
) -> None:
    initialize_evaluation_db(path)
    with connect(path) as connection:
        connection.execute(
            """
            INSERT INTO filter_runs (
                run_id, experiment_id, filter_version, config_hash, thresholds_json,
                raw_db_path, created_utc, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'RUNNING')
            """,
            [
                run_id,
                experiment_id,
                filter_version,
                config_hash,
                json.dumps(dict(thresholds), sort_keys=True, default=str),
                raw_db_path,
                iso_utc(),
            ],
        )


def write_filter_decisions(path: str | Path, run_id: str, decisions: Sequence[Mapping[str, Any]]) -> int:
    if not decisions:
        return 0
    metric_columns = (
        "status",
        "valid_execution",
        "total_net_return",
        "mean_monthly_return",
        "max_drawdown",
        "profit_factor",
        "sharpe",
        "sortino",
        "profitable_month_ratio",
        "monthly_activity_ratio",
        "trade_count",
        "completed_months",
        "max_consecutive_losing_months",
        "data_coverage_ratio",
        "win_rate",
        "expectancy",
        "final_equity",
        "exposure",
    )
    rows = []
    for item in decisions:
        metrics = item.get("metrics", {})
        values = []
        for column in metric_columns:
            value = metrics.get(column)
            if column in {"trade_count", "completed_months", "max_consecutive_losing_months"}:
                values.append(None if value is None else int(value))
            elif column == "valid_execution":
                values.append(None if value is None else bool(value))
            elif column == "status":
                values.append(None if value is None else str(value))
            else:
                values.append(None if value is None else float(value))
        rows.append(
            (
                run_id,
                str(item["strategy_id"]),
                int(item["combination_index"]),
                str(item["decision"]),
                json.dumps(item["passed_criteria"], sort_keys=True),
                json.dumps(item["failed_criteria"], sort_keys=True),
                json.dumps(item["rejection_reasons"], sort_keys=True),
                item["metrics_json"],
                *values,
                iso_utc(),
            )
        )
    with connect(path) as connection:
        connection.executemany(
            f"INSERT INTO filter_results VALUES ({', '.join(['?'] * (8 + len(metric_columns) + 1))}) ON CONFLICT DO NOTHING",
            rows,
        )
    return len(rows)


def finalize_filter_run(
    path: str | Path,
    run_id: str,
    *,
    total_evaluated: int,
    passed_count: int,
    rejected_count: int,
    order_by_sql: str,
    score_sql: str,
) -> None:
    with connect(path) as connection:
        connection.execute(
            f"""
            INSERT INTO rankings (run_id, strategy_id, rank, score)
            SELECT ?, strategy_id, ROW_NUMBER() OVER (ORDER BY {order_by_sql}), {score_sql}
            FROM filter_results
            WHERE run_id=? AND decision='PASS'
            """,
            [run_id, run_id],
        )
        connection.execute(
            """
            UPDATE filter_runs SET status='COMPLETED', finished_utc=?,
                total_evaluated=?, passed_count=?, rejected_count=?
            WHERE run_id=?
            """,
            [iso_utc(), total_evaluated, passed_count, rejected_count, run_id],
        )


def filter_run_summary(path: str | Path, run_id: str) -> dict[str, Any]:
    with connect(path, read_only=True) as connection:
        row = connection.execute(
            "SELECT * FROM filter_runs WHERE run_id=?", [run_id]
        ).fetchdf()
    if row.empty:
        raise KeyError(f"filter run not found: {run_id}")
    return row.iloc[0].to_dict()


def filter_run_ids(path: str | Path, experiment_id: str | None = None) -> list[str]:
    with connect(path, read_only=True) as connection:
        if experiment_id:
            rows = connection.execute(
                "SELECT run_id FROM filter_runs WHERE experiment_id=? ORDER BY created_utc",
                [experiment_id],
            ).fetchall()
        else:
            rows = connection.execute(
                "SELECT run_id FROM filter_runs ORDER BY created_utc"
            ).fetchall()
    return [str(row[0]) for row in rows]


def passed_strategy_ids(path: str | Path, run_id: str) -> list[str]:
    with connect(path, read_only=True) as connection:
        rows = connection.execute(
            "SELECT strategy_id FROM filter_results WHERE run_id=? AND decision='PASS' ORDER BY combination_index",
            [run_id],
        ).fetchall()
    return [str(row[0]) for row in rows]


def ranking_frame(path: str | Path, run_id: str, limit: int = 100) -> Any:
    with connect(path, read_only=True) as connection:
        return connection.execute(
            """
            SELECT r.rank, r.strategy_id, r.score, f.metrics_json
            FROM rankings r JOIN filter_results f USING (run_id, strategy_id)
            WHERE r.run_id=? ORDER BY r.rank LIMIT ?
            """,
            [run_id, limit],
        ).fetchdf()


def start_wfo_run(
    path: str | Path,
    *,
    run_id: str,
    experiment_id: str,
    mode: str,
    config: Mapping[str, Any],
    dataset_version: str,
) -> None:
    initialize_evaluation_db(path)
    with connect(path) as connection:
        connection.execute(
            "INSERT INTO wfo_runs VALUES (?, ?, ?, ?, ?, ?, NULL, 'RUNNING', NULL)",
            [
                run_id,
                experiment_id,
                mode,
                json.dumps(dict(config), sort_keys=True, default=str),
                dataset_version,
                iso_utc(),
            ],
        )


def write_wfo_fold(
    path: str | Path,
    *,
    run_id: str,
    fold: Mapping[str, Any],
    fold_results: Sequence[Mapping[str, Any]],
    oos_monthly: Sequence[Mapping[str, Any]],
) -> None:
    with connect(path) as connection:
        connection.execute(
            "INSERT INTO wfo_folds VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                run_id,
                fold["fold_id"],
                fold["train_start"],
                fold["train_end"],
                fold["oos_start"],
                fold["oos_end"],
                json.dumps(fold["selected_strategy_ids"]),
                json.dumps(fold["train_metrics"], sort_keys=True, default=str),
            ],
        )
        if fold_results:
            connection.executemany(
                "INSERT INTO wfo_fold_results VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (
                        run_id,
                        item["fold_id"],
                        item["strategy_id"],
                        bool(item["selected"]),
                        json.dumps(item["train_metrics"], sort_keys=True, default=str),
                        json.dumps(item["oos_metrics"], sort_keys=True, default=str),
                    )
                    for item in fold_results
                ],
            )
        if oos_monthly:
            connection.executemany(
                "INSERT INTO wfo_oos_monthly VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (
                        run_id,
                        item["fold_id"],
                        item["strategy_id"],
                        item["month"],
                        float(item["monthly_return"]),
                        int(item.get("trade_count", 0)),
                    )
                    for item in oos_monthly
                ],
            )


def finalize_wfo_run(
    path: str | Path,
    *,
    run_id: str,
    aggregate_metrics: Mapping[str, Any],
    fold_count: int,
    candidate_survival_rate: float | None,
) -> None:
    with connect(path) as connection:
        connection.execute(
            "UPDATE wfo_runs SET status='COMPLETED', finished_utc=?, summary_json=? WHERE run_id=?",
            [iso_utc(), json.dumps(dict(aggregate_metrics), sort_keys=True, default=str), run_id],
        )
        connection.execute(
            "INSERT OR REPLACE INTO wfo_summary VALUES (?, ?, ?, ?, ?)",
            [
                run_id,
                json.dumps(dict(aggregate_metrics), sort_keys=True, default=str),
                int(fold_count),
                candidate_survival_rate,
                iso_utc(),
            ],
        )


def wfo_run_summary(path: str | Path, run_id: str) -> dict[str, Any]:
    with connect(path, read_only=True) as connection:
        run = connection.execute("SELECT * FROM wfo_runs WHERE run_id=?", [run_id]).fetchdf()
        folds = connection.execute(
            "SELECT * FROM wfo_folds WHERE run_id=? ORDER BY fold_id", [run_id]
        ).fetchdf()
        summary = connection.execute(
            "SELECT * FROM wfo_summary WHERE run_id=?", [run_id]
        ).fetchdf()
    if run.empty:
        raise KeyError(f"wfo run not found: {run_id}")
    return {
        "run": run.iloc[0].to_dict(),
        "folds": folds.to_dict("records"),
        "summary": {} if summary.empty else summary.iloc[0].to_dict(),
    }
