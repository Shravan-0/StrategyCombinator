"""Shared test fixtures. All data is synthetic; the 342 MB source is never scanned."""

from __future__ import annotations

import itertools
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pytest  # noqa: E402

from strategy_combinator.config import (  # noqa: E402
    CONFIG_FILES,
    MissingDataConfig,
    SourceConfig,
    TimestampConfig,
    ValidationConfig,
    load_config,
)
from strategy_combinator.data.fixtures import generate_ohlcv, write_fixture_csv  # noqa: E402
from strategy_combinator.data.schema import CANONICAL_COLUMNS  # noqa: E402


@pytest.fixture(scope="session")
def project_root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def config():
    return load_config(project_root=ROOT)


@pytest.fixture
def frame():
    return generate_ohlcv(rows=600, seed=7)


@pytest.fixture
def source_config(tmp_path):
    def _make(csv_path: Path, chunk_rows: int = 200, fmt: str = "epoch_seconds") -> SourceConfig:
        return SourceConfig(
            path=Path(csv_path),
            format="csv",
            read_only=True,
            columns=CANONICAL_COLUMNS,
            timestamp=TimestampConfig(
                column="timestamp",
                format=fmt,
                timezone="UTC",
                assume_utc_if_naive=True,
            ),
            chunk_rows=chunk_rows,
        )

    return _make


@pytest.fixture
def validation_config() -> ValidationConfig:
    return ValidationConfig(
        require_timezone_aware=True,
        strict_monotonic=True,
        fail_on_duplicates=True,
        fail_on_out_of_order=True,
        fail_on_invalid_ohlc=True,
        fail_on_negative_volume=True,
        fail_on_nonpositive_price=True,
        max_tolerated_duplicate_rows=0,
        max_tolerated_out_of_order_rows=0,
        zero_volume_warn_ratio=0.10,
    )


@pytest.fixture
def missing_config() -> MissingDataConfig:
    return MissingDataConfig(
        policy="preserve",
        expected_interval_seconds=60,
        min_coverage_ratio=0.99,
        aggregation_incomplete_bar="drop",
        zero_volume_policy="keep",
    )


@pytest.fixture
def audit_frame(tmp_path, source_config, validation_config, missing_config):
    from strategy_combinator.data.audit import audit_dataset

    counter = itertools.count()

    def _audit(frame, chunk_rows: int = 200, fmt: str = "epoch_seconds", source=None):
        path = tmp_path / f"audit_{next(counter)}.csv"
        write_fixture_csv(path, frame)
        src = source or source_config(path, chunk_rows=chunk_rows, fmt=fmt)
        return audit_dataset(path, src, validation_config, missing_config)

    return _audit


@pytest.fixture
def project_factory(tmp_path):
    """Create an isolated project with copied configs and a synthetic source CSV."""
    counter = itertools.count()

    def _make(source_csv: Path | None = None, mutate=None) -> Path:
        root = tmp_path / f"proj_{next(counter)}"
        (root / "config").mkdir(parents=True)
        (root / "src" / "strategy_combinator").mkdir(parents=True)
        for name in CONFIG_FILES:
            shutil.copy(ROOT / "config" / name, root / "config" / name)
        if source_csv is not None:
            data_path = root / "config" / "data.yaml"
            payload = yaml.safe_load(data_path.read_text(encoding="utf-8"))
            payload["source"]["path"] = str(source_csv)
            data_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        if mutate is not None:
            mutate(root / "config")
        return root

    return _make


@pytest.fixture
def synthetic_csv(tmp_path):
    counter = itertools.count()

    def _make(rows: int = 600, **kwargs) -> Path:
        target = tmp_path / f"source_{next(counter)}.csv"
        write_fixture_csv(target, generate_ohlcv(rows=rows, **kwargs))
        return target

    return _make


@pytest.fixture(scope="session")
def experiment_env(tmp_path_factory):
    """Small daily synthetic experiment: plan, run two batches, ingest."""
    import yaml as _yaml

    from strategy_combinator.data.fixtures import generate_ohlcv, write_fixture_csv
    from strategy_combinator.data.loader import load_bars
    from strategy_combinator.distribution import plan_batches
    from strategy_combinator.execution import BatchWorker
    from strategy_combinator.raw_storage import (
        ingest_manifest,
        register_batches,
        register_experiment,
    )
    from strategy_combinator.strategy_generator import build_search_space

    base = Path(tmp_path_factory.mktemp("e2e"))
    root = base / "proj"
    (root / "config").mkdir(parents=True)
    (root / "src" / "strategy_combinator").mkdir(parents=True)
    for name in CONFIG_FILES:
        shutil.copy(ROOT / "config" / name, root / "config" / name)

    csv = base / "daily.csv"
    write_fixture_csv(
        csv,
        generate_ohlcv(
            rows=2500,
            start_utc="2018-06-01T00:00:00Z",
            interval_seconds=86400,
            seed=11,
            volatility=0.02,
        ),
    )

    data_path = root / "config" / "data.yaml"
    data_payload = _yaml.safe_load(data_path.read_text(encoding="utf-8"))
    data_payload["source"]["path"] = str(csv)
    data_payload["timeframes"] = ["1d"]
    data_path.write_text(_yaml.safe_dump(data_payload, sort_keys=False), encoding="utf-8")

    search_path = root / "config" / "search_space.yaml"
    search_payload = _yaml.safe_load(search_path.read_text(encoding="utf-8"))
    search_payload["generator"]["batch_size"] = 25
    search_payload["templates"] = [
        {
            "id": "rsi_test",
            "family": "rsi",
            "indicators": ["rsi"],
            "entry": "cross_up(rsi, oversold_level)",
            "exit": "cross_down(rsi, overbought_level)",
            "params": {
                "rsi_period": [7, 14],
                "oversold_level": [25, 30],
                "overbought_level": [70, 75],
                "stop_atr_multiple": [2.0, 3.0],
                "take_profit_rr": [1.5, 2.0],
            },
        }
    ]
    search_payload["constraints"] = [
        "oversold_level < overbought_level",
        "stop_atr_multiple > 0",
        "take_profit_rr > 0",
    ]
    search_path.write_text(_yaml.safe_dump(search_payload, sort_keys=False), encoding="utf-8")

    execution_path = root / "config" / "execution.yaml"
    execution_payload = _yaml.safe_load(execution_path.read_text(encoding="utf-8"))
    execution_payload["workers"]["batch_size"] = 25
    execution_payload["safety"]["max_local_combinations"] = 500
    execution_path.write_text(_yaml.safe_dump(execution_payload, sort_keys=False), encoding="utf-8")

    filter_path = root / "config" / "filtering.yaml"
    filter_payload = _yaml.safe_load(filter_path.read_text(encoding="utf-8"))
    filter_payload.update(
        {
            "min_trade_count": 1,
            "min_completed_months": 1,
            "min_monthly_activity_ratio": 0.0,
            "min_total_net_return": -10.0,
            "min_avg_monthly_return": -1.0,
            "max_drawdown": 0.99,
            "min_profit_factor": 0.0,
            "min_sharpe": -100.0,
            "min_sortino": -100.0,
            "min_profitable_month_ratio": 0.0,
            "max_consecutive_losing_months": 100,
            "min_data_coverage_ratio": 0.5,
        }
    )
    filter_path.write_text(_yaml.safe_dump(filter_payload, sort_keys=False), encoding="utf-8")

    wf_path = root / "config" / "walk_forward.yaml"
    wf_payload = _yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    wf_payload["selection"]["min_trades_in_train"] = 1
    wf_payload["selection"]["max_candidates"] = 100
    wf_path.write_text(_yaml.safe_dump(wf_payload, sort_keys=False), encoding="utf-8")

    config = load_config(project_root=root)
    bars = load_bars(
        csv,
        timeframe="1d",
        symbol=config.market.market.symbol,
        fmt="csv",
        timestamp_format="epoch_seconds",
    )
    space = build_search_space(config)
    experiment_id = "e2e"
    register_experiment(
        config.execution.storage.raw_database,
        experiment_id=experiment_id,
        search_space_version=space.version,
        config_hash=config.config_hash,
        config_version=config.config_version,
        dataset_version=bars.dataset_version,
        dataset_path=str(csv),
        dataset_first_utc=bars.first_utc(),
        dataset_last_utc=bars.last_utc(),
        engine_version=config.engine_version,
        total_combinations=space.count(),
        metadata={"symbol": "BTCUSD", "timeframe": "1d"},
    )
    batches = plan_batches(
        experiment_id, space.version, space.count(), config.execution.workers.batch_size
    )
    register_batches(config.execution.storage.raw_database, batches)
    worker = BatchWorker(config, bars, space, experiment_id)
    for batch in batches:
        worker.run(batch)
    for batch in batches:
        ingest_manifest(
            config.execution.storage.raw_database,
            config.execution.output.batch_dir / experiment_id / batch.batch_id / "manifest.json",
        )
    return {
        "root": root,
        "config": config,
        "bars": bars,
        "space": space,
        "batches": batches,
        "experiment_id": experiment_id,
        "csv": csv,
        "raw_db": config.execution.storage.raw_database,
        "eval_db": config.execution.storage.evaluation_database,
    }

