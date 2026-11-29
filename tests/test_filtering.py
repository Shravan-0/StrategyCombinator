from __future__ import annotations

from dataclasses import replace

import duckdb
import pytest

from strategy_combinator.evaluation_storage import filter_run_summary, ranking_frame
from strategy_combinator.filtering import FilterEngine
from strategy_combinator.raw_storage import result_count


@pytest.fixture(scope="session")
def permissive_filter_run(experiment_env):
    engine = FilterEngine(
        experiment_env["config"],
        experiment_env["raw_db"],
        experiment_env["eval_db"],
    )
    return engine.run(experiment_env["experiment_id"], run_id="e2e-permissive")


def test_permissive_filter_passes_candidates(experiment_env, permissive_filter_run):
    summary = filter_run_summary(experiment_env["eval_db"], permissive_filter_run["run_id"])
    assert summary["status"] == "COMPLETED"
    assert summary["total_evaluated"] == experiment_env["space"].count()
    assert summary["passed_count"] > 0
    assert summary["passed_count"] + summary["rejected_count"] == summary["total_evaluated"]
    ranking = ranking_frame(experiment_env["eval_db"], permissive_filter_run["run_id"], limit=100)
    assert len(ranking) == summary["passed_count"]
    assert ranking["rank"].tolist() == list(range(1, len(ranking) + 1))


def test_strict_filter_rejects_without_touching_raw(experiment_env):
    filters = experiment_env["config"].filtering
    strict_thresholds = replace(filters.thresholds, min_total_net_return=1_000_000.0)
    strict_config = replace(
        experiment_env["config"],
        filtering=replace(filters, thresholds=strict_thresholds),
    )
    before = result_count(experiment_env["raw_db"], experiment_env["experiment_id"])
    engine = FilterEngine(strict_config, experiment_env["raw_db"], experiment_env["eval_db"])
    summary = engine.run(experiment_env["experiment_id"], run_id="e2e-strict")
    assert summary["passed"] == 0
    assert summary["rejected"] == experiment_env["space"].count()
    assert result_count(experiment_env["raw_db"], experiment_env["experiment_id"]) == before

    connection = duckdb.connect(str(experiment_env["eval_db"]), read_only=True)
    row = connection.execute(
        "SELECT rejection_reasons FROM filter_results WHERE run_id='e2e-strict' LIMIT 1"
    ).fetchone()
    connection.close()
    assert row is not None and "total_net_return" in row[0]


def test_filter_rerun_creates_independent_run(experiment_env, permissive_filter_run):
    engine = FilterEngine(
        experiment_env["config"], experiment_env["raw_db"], experiment_env["eval_db"]
    )
    second = engine.run(experiment_env["experiment_id"], run_id="e2e-permissive-2")
    assert second["run_id"] != permissive_filter_run["run_id"]
    assert second["total_evaluated"] == experiment_env["space"].count()


def test_every_candidate_receives_a_decision(experiment_env, permissive_filter_run):
    connection = duckdb.connect(str(experiment_env["eval_db"]), read_only=True)
    total = connection.execute(
        "SELECT COUNT(*) FROM filter_results WHERE run_id=?", [permissive_filter_run["run_id"]]
    ).fetchone()[0]
    connection.close()
    assert total == experiment_env["space"].count()


def test_evaluation_database_can_be_rebuilt(tmp_path):
    from strategy_combinator.evaluation_storage import (
        initialize_evaluation_db,
        reset_evaluation_db,
        start_filter_run,
    )

    path = tmp_path / "evaluation.duckdb"
    initialize_evaluation_db(path)
    start_filter_run(
        path,
        run_id="dummy",
        experiment_id="exp",
        filter_version="fv1",
        config_hash="hash",
        thresholds={},
        raw_db_path="raw.duckdb",
    )
    reset_evaluation_db(path)
    connection = duckdb.connect(str(path), read_only=True)
    tables = {
        row[0]
        for row in connection.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema='main'"
        ).fetchall()
    }
    assert "filter_runs" in tables
    assert connection.execute("SELECT COUNT(*) FROM filter_runs").fetchone()[0] == 0
    connection.close()
