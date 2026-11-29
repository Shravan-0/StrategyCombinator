from __future__ import annotations

from pathlib import Path

import pytest

from strategy_combinator.checkpointing import Checkpoint, CheckpointStore
from strategy_combinator.execution import BatchWorker


def test_checkpoint_store_roundtrip(tmp_path):
    store = CheckpointStore(tmp_path / "checkpoints")
    checkpoint = Checkpoint(
        experiment_id="exp",
        batch_id="B000000000000_000000000010",
        search_space_version="sc-v1",
        dataset_version="ds-test",
        engine_version="test",
        start_index=0,
        end_index=10,
        last_completed_index=4,
        completed_count=5,
        failed_count=0,
        status="RUNNING",
    )
    path = store.save(checkpoint)
    assert path.is_file()
    loaded = store.load("exp", checkpoint.batch_id)
    assert loaded is not None
    assert loaded.next_index == 5
    assert loaded.completed_count == 5
    assert list(path.parent.glob("*.tmp")) == []


def test_completed_batch_is_idempotent(experiment_env):
    batch = experiment_env["batches"][0]
    worker = BatchWorker(
        experiment_env["config"],
        experiment_env["bars"],
        experiment_env["space"],
        experiment_env["experiment_id"],
    )
    report = worker.run(batch)
    assert report.status == "COMPLETED"
    assert report.resumed is True
    assert report.result_rows == batch.count
    manifest = Path(report.manifest_path)
    before = manifest.read_bytes()
    second = worker.run(batch)
    assert second.result_rows == report.result_rows
    assert manifest.read_bytes() == before


def test_checkpoint_file_exists(experiment_env):
    store = CheckpointStore(experiment_env["config"].execution.checkpointing.dir)
    checkpoint = store.load(
        experiment_env["experiment_id"], experiment_env["batches"][0].batch_id
    )
    assert checkpoint is not None
    assert checkpoint.status == "COMPLETED"
    assert checkpoint.last_completed_index == experiment_env["batches"][0].end_index - 1


def test_interrupted_batch_resumes_from_checkpoint(experiment_env, tmp_path, monkeypatch):
    from dataclasses import replace
    from strategy_combinator.backtesting import Backtester
    from strategy_combinator.models import BatchSpec

    base = experiment_env["config"]
    execution = replace(
        base.execution,
        checkpointing=replace(base.execution.checkpointing, every_combinations=5),
    )
    config = replace(base, execution=execution)
    batch = BatchSpec(
        experiment_id="resume",
        batch_id="B000000000000_000000000020",
        search_space_version=experiment_env["space"].version,
        start_index=0,
        end_index=20,
    )
    archive = tmp_path / "archives"
    checkpoints = tmp_path / "checkpoints"
    original = Backtester.run
    calls = {"count": 0}

    def flaky(self, strategy):
        calls["count"] += 1
        if calls["count"] == 8:
            raise RuntimeError("simulated cloud termination")
        return original(self, strategy)

    monkeypatch.setattr(Backtester, "run", flaky)
    worker = BatchWorker(
        config,
        experiment_env["bars"],
        experiment_env["space"],
        "resume",
        archive_root=archive,
        checkpoint_dir=checkpoints,
    )
    with pytest.raises(RuntimeError, match="termination"):
        worker.run(batch)

    store = CheckpointStore(checkpoints)
    checkpoint = store.load("resume", batch.batch_id)
    assert checkpoint is not None
    assert checkpoint.status == "RUNNING"
    assert checkpoint.last_completed_index == 4
    assert checkpoint.completed_count == 5
    assert len(checkpoint.parts) == 1
    assert Path(checkpoint.parts[0].results_path).is_file()

    monkeypatch.undo()
    resumed_worker = BatchWorker(
        config,
        experiment_env["bars"],
        experiment_env["space"],
        "resume",
        archive_root=archive,
        checkpoint_dir=checkpoints,
    )
    report = resumed_worker.run(batch)
    assert report.resumed is True
    assert report.status == "COMPLETED"
    assert report.result_rows == 20
    assert report.completed_count == 20


def test_independent_workers_own_disjoint_ranges(experiment_env, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from strategy_combinator.distribution import plan_batches

    batches = plan_batches(
        "parallel", experiment_env["space"].version, 20, 10, start=0, end=20
    )
    assert len(batches) == 2
    archive = tmp_path / "archives"
    checkpoints = tmp_path / "checkpoints"

    def execute(batch):
        worker = BatchWorker(
            experiment_env["config"],
            experiment_env["bars"],
            experiment_env["space"],
            "parallel",
            archive_root=archive,
            checkpoint_dir=checkpoints,
        )
        return worker.run(batch)

    with ThreadPoolExecutor(max_workers=2) as pool:
        reports = list(pool.map(execute, batches))
    assert {report.batch_id for report in reports} == {batch.batch_id for batch in batches}
    assert all(report.result_rows == 10 for report in reports)
    for report in reports:
        assert Path(report.manifest_path).is_file()
