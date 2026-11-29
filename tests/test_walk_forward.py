from __future__ import annotations

from dataclasses import replace
from datetime import date

import pytest
import pandas as pd

from strategy_combinator.config import load_config
from strategy_combinator.walk_forward import WalkForwardEngine, WalkForwardError, generate_folds
from strategy_combinator.walk_forward.engine import monthly_metrics
from strategy_combinator.evaluation_storage import wfo_run_summary


@pytest.fixture(scope="session")
def wfo_candidates(experiment_env):
    from strategy_combinator.filtering import FilterEngine

    engine = FilterEngine(
        experiment_env["config"], experiment_env["raw_db"], experiment_env["eval_db"]
    )
    return engine.run(experiment_env["experiment_id"], run_id="wfo-candidates")


def test_generate_folds_monotonic(project_root):
    config = load_config(project_root=project_root)
    folds = generate_folds(config)
    assert len(folds) == 5
    for previous, current in zip(folds, folds[1:]):
        assert previous.oos_end < current.oos_start
    for fold in folds:
        assert fold.train_start <= fold.train_end < fold.oos_start <= fold.oos_end


def test_wfo_evaluation_end_cannot_exceed_dataset(experiment_env):
    config = experiment_env["config"]
    periods = replace(config.walk_forward.periods, evaluation_end=date(2025, 12, 31))
    broken = replace(
        config,
        walk_forward=replace(config.walk_forward, periods=periods),
    )
    folds = generate_folds(broken)
    assert folds[-1].oos_end == date(2025, 12, 31)
    with pytest.raises(WalkForwardError, match="exceeds dataset coverage"):
        WalkForwardEngine(
            broken,
            str(experiment_env["raw_db"]),
            str(experiment_env["eval_db"]),
        ).run(experiment_env["experiment_id"])


def test_wfo_runs_and_stores_oos(experiment_env, wfo_candidates):
    engine = WalkForwardEngine(
        experiment_env["config"],
        str(experiment_env["raw_db"]),
        str(experiment_env["eval_db"]),
    )
    summary = engine.run(
        experiment_env["experiment_id"],
        filter_run_id=wfo_candidates["run_id"],
        run_id="e2e-wfo",
    )
    assert summary["fold_count"] == 5
    assert summary["candidate_count"] > 0
    assert summary["aggregate_oos"]["months"] > 0
    for fold in summary["folds"]:
        assert fold["train_end"] < fold["oos_start"]
        assert fold["selected"]

    stored = wfo_run_summary(experiment_env["eval_db"], "e2e-wfo")
    assert stored["run"]["status"] == "COMPLETED"
    assert len(stored["folds"]) == 5


def test_oos_mutation_cannot_change_selection(experiment_env, wfo_candidates, monkeypatch):
    import strategy_combinator.walk_forward.engine as wf_engine
    from datetime import datetime

    engine = WalkForwardEngine(
        experiment_env["config"],
        str(experiment_env["raw_db"]),
        str(experiment_env["eval_db"]),
    )
    baseline = engine.run(
        experiment_env["experiment_id"],
        filter_run_id=wfo_candidates["run_id"],
        run_id="leak-baseline",
    )
    original = wf_engine.load_monthly

    for position, fold in enumerate(baseline["folds"]):
        cutoff = datetime.strptime(fold["train_end"], "%Y-%m-%d").strftime("%Y-%m")

        def altered(*args, _cutoff=cutoff, **kwargs):
            frame = original(*args, **kwargs).copy()
            mask = frame["month"] > _cutoff
            frame.loc[mask, "monthly_return"] = -frame.loc[mask, "monthly_return"]
            return frame

        monkeypatch.setattr(wf_engine, "load_monthly", altered)
        mutated = engine.run(
            experiment_env["experiment_id"],
            filter_run_id=wfo_candidates["run_id"],
            run_id=f"leak-mutated-{position}",
        )
        assert baseline["folds"][position]["selected"] == mutated["folds"][position]["selected"]


def test_mode_a_evaluates_prescreened_candidates(experiment_env, wfo_candidates):
    config = experiment_env["config"]
    mode_a = replace(
        config,
        walk_forward=replace(config.walk_forward, mode="A"),
    )
    engine = WalkForwardEngine(
        mode_a,
        str(experiment_env["raw_db"]),
        str(experiment_env["eval_db"]),
    )
    summary = engine.run(
        experiment_env["experiment_id"],
        filter_run_id=wfo_candidates["run_id"],
        run_id="mode-a",
    )
    assert summary["mode"] == "A"
    for fold in summary["folds"]:
        assert 0 < len(fold["selected"]) <= wfo_candidates["passed"]


def test_monthly_metrics_reference():
    frame = pd.DataFrame(
        {
            "month": ["2020-01", "2020-02", "2020-03"],
            "monthly_return": [0.10, -0.05, 0.02],
            "trade_count": [1, 2, 1],
        }
    )
    metrics = monthly_metrics(frame)
    assert metrics["months"] == 3
    assert metrics["total_return"] == pytest.approx(1.1 * 0.95 * 1.02 - 1)
    assert metrics["trade_count"] == 4
    assert metrics["profitable_month_ratio"] == pytest.approx(2 / 3)
    assert metrics["max_drawdown"] > 0
