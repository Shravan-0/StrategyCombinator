from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pytest

from strategy_combinator.execution.archives import validate_manifest
from strategy_combinator.raw_storage import (
    experiment_status,
    ingest_manifest,
    load_monthly,
    monthly_paths,
    result_count,
    results_head,
)


def test_status_after_ingest(experiment_env):
    status = experiment_status(experiment_env["raw_db"], experiment_env["experiment_id"])
    assert status["total_combinations"] == experiment_env["space"].count()
    assert status["completed_results"] == experiment_env["space"].count()
    assert status["batches_by_status"]["COMPLETED"] == len(experiment_env["batches"])


def test_monthly_archives_loaded(experiment_env):
    paths = monthly_paths(experiment_env["raw_db"], experiment_env["experiment_id"])
    assert len(paths) == len(experiment_env["batches"])
    assert all(Path(path).is_file() for path in paths)
    frame = load_monthly(experiment_env["raw_db"], experiment_env["experiment_id"])
    assert not frame.empty
    assert {"strategy_id", "month", "monthly_return", "trade_count"} <= set(frame.columns)


def test_ingestion_is_idempotent(experiment_env):
    before = result_count(experiment_env["raw_db"], experiment_env["experiment_id"])
    manifest = (
        experiment_env["config"].execution.output.batch_dir
        / experiment_env["experiment_id"]
        / experiment_env["batches"][0].batch_id
        / "manifest.json"
    )
    report = ingest_manifest(experiment_env["raw_db"], manifest)
    assert report.skipped is True
    assert result_count(experiment_env["raw_db"], experiment_env["experiment_id"]) == before


def test_manifest_validation(experiment_env):
    for batch in experiment_env["batches"]:
        manifest = (
            experiment_env["config"].execution.output.batch_dir
            / experiment_env["experiment_id"]
            / batch.batch_id
            / "manifest.json"
        )
        report = validate_manifest(manifest)
        assert report["result_rows"] == batch.count
        assert report["start_index"] == batch.start_index
        assert report["end_index"] == batch.end_index


def test_raw_and_evaluation_tables_are_separate(experiment_env):
    raw = duckdb.connect(str(experiment_env["raw_db"]), read_only=True)
    raw_tables = {
        row[0]
        for row in raw.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema='main'"
        ).fetchall()
    }
    raw.close()
    assert {"experiments", "batches", "results", "monthly_archives"} <= raw_tables
    assert "filter_results" not in raw_tables
    assert "wfo_runs" not in raw_tables


def test_results_head(experiment_env):
    frame = results_head(experiment_env["raw_db"], experiment_env["experiment_id"], limit=3)
    assert len(frame) == 3
    assert frame["strategy_id"].is_unique
