from __future__ import annotations

import json
from pathlib import Path

import pytest

from strategy_combinator.cli.main import main
from strategy_combinator.log import reset_logging


@pytest.fixture(autouse=True)
def _reset_logging():
    yield
    reset_logging()


def run(root, *args):
    return main(["--project-root", str(root), *args])


def test_search_space_commands(experiment_env, capsys):
    root = experiment_env["root"]
    assert run(root, "search-space", "size") == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["total_combinations"] == experiment_env["space"].count()
    assert run(root, "search-space", "manifest") == 0
    manifest = json.loads(capsys.readouterr().out)
    assert Path(manifest["path"]).is_file()


def test_experiment_status_and_raw_inspect(experiment_env, capsys):
    root = experiment_env["root"]
    assert run(root, "experiment", "status", "--experiment", "e2e") == 0
    status = json.loads(capsys.readouterr().out)
    assert status["result_rows"] == experiment_env["space"].count()
    assert run(root, "raw", "inspect", "--experiment", "e2e", "--limit", "2") == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 2


def test_batch_validate_cli(experiment_env, capsys):
    root = experiment_env["root"]
    assert run(root, "batch", "validate", "--experiment", "e2e") == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["all_valid"] is True
    assert payload["validated"] == len(experiment_env["batches"])


def test_filter_wfo_report_pipeline(experiment_env, capsys):
    root = experiment_env["root"]
    assert run(root, "filter", "run", "--experiment", "e2e", "--run-id", "cli-filter") == 0
    filter_summary = json.loads(capsys.readouterr().out)
    assert filter_summary["passed"] > 0

    assert (
        run(
            root,
            "wfo",
            "run",
            "--experiment",
            "e2e",
            "--filter-run",
            "cli-filter",
            "--run-id",
            "cli-wfo",
        )
        == 0
    )
    wfo_summary = json.loads(capsys.readouterr().out)
    assert wfo_summary["fold_count"] == 5

    assert (
        run(
            root,
            "report",
            "--experiment",
            "e2e",
            "--filter-run",
            "cli-filter",
            "--wfo-run",
            "cli-wfo",
            "--top-n",
            "3",
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    output = Path(report["output_dir"])
    assert (output / "summary.json").is_file()
    assert (output / "report.md").is_file()
    assert (output / "candidates.csv").is_file()
    assert (output / "performance.png").is_file()
