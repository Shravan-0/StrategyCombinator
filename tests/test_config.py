from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from strategy_combinator.config import CONFIG_FILES, describe_config, load_config
from strategy_combinator.errors import ConfigError


def edit_yaml(config_dir: Path, name: str, updater) -> None:
    path = config_dir / name
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    updater(payload)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def test_load_valid_config(project_root):
    config = load_config(project_root=project_root)
    assert config.engine_version.startswith("0.2")
    assert len(config.search_space.templates) == 9
    assert config.market.market.symbol == "BTCUSD"
    assert config.market.market.allow_short is False
    assert config.data.source.read_only is True
    assert len(config.config_hash) == 64
    assert config.config_version == f"cfg-{config.config_hash[:16]}"


def test_config_hash_is_deterministic(project_root):
    first = load_config(project_root=project_root)
    second = load_config(project_root=project_root)
    assert first.config_hash == second.config_hash


def test_config_hash_changes_with_assumption(project_factory):
    root = project_factory(
        mutate=lambda cfg: edit_yaml(
            cfg, "market.yaml", lambda d: d["market"].update(symbol="ETHUSD")
        )
    )
    baseline = load_config(project_root=Path(__file__).resolve().parents[1])
    changed = load_config(project_root=root)
    assert changed.config_hash != baseline.config_hash


def test_describe_config_is_json_serializable(project_root):
    payload = describe_config(load_config(project_root=project_root))
    json.dumps(payload)
    assert payload["search_space"]["templates"] == 9


def test_rejects_short_on_spot(project_factory):
    def mutate(cfg):
        edit_yaml(cfg, "market.yaml", lambda d: d["market"].update(allow_short=True))

    with pytest.raises(ConfigError, match="allow_short"):
        load_config(project_root=project_factory(mutate=mutate))


def test_rejects_writable_source(project_factory):
    with pytest.raises(ConfigError, match="read_only"):
        load_config(
            project_root=project_factory(
                mutate=lambda cfg: edit_yaml(
                    cfg, "data.yaml", lambda d: d["source"].update(read_only=False)
                )
            )
        )


def test_rejects_leverage_without_derivatives(project_factory):
    with pytest.raises(ConfigError, match="leverage"):
        load_config(
            project_root=project_factory(
                mutate=lambda cfg: edit_yaml(
                    cfg, "backtest.yaml", lambda d: d["capital"].update(leverage=2.0)
                )
            )
        )


def test_rejects_negative_fees(project_factory):
    with pytest.raises(ConfigError, match="fees"):
        load_config(
            project_root=project_factory(
                mutate=lambda cfg: edit_yaml(
                    cfg, "backtest.yaml", lambda d: d["costs"].update(fee_bps_per_side=-1)
                )
            )
        )


def test_rejects_batch_size_mismatch(project_factory):
    with pytest.raises(ConfigError, match="batch_size"):
        load_config(
            project_root=project_factory(
                mutate=lambda cfg: edit_yaml(
                    cfg, "execution.yaml", lambda d: d["workers"].update(batch_size=999)
                )
            )
        )


def test_rejects_invalid_walk_forward_periods(project_factory):
    def mutate(cfg):
        edit_yaml(
            cfg,
            "walk_forward.yaml",
            lambda d: d["periods"].update(evaluation_start="2021-01-01"),
        )

    with pytest.raises(ConfigError, match="periods"):
        load_config(project_root=project_factory(mutate=mutate))


def test_rejects_missing_config_file(project_factory):
    root = project_factory()
    (root / "config" / "filtering.yaml").unlink()
    with pytest.raises(ConfigError, match="filtering.yaml"):
        load_config(project_root=root)


def test_rejects_unknown_indicator(project_factory):
    def mutate(cfg):
        def change(payload):
            payload["templates"][0]["indicators"] = ["not_an_indicator"]

        edit_yaml(cfg, "search_space.yaml", change)

    with pytest.raises(ConfigError, match="not allowed"):
        load_config(project_root=project_factory(mutate=mutate))


def test_rejects_negative_capital(project_factory):
    with pytest.raises(ConfigError, match="initial_capital"):
        load_config(
            project_root=project_factory(
                mutate=lambda cfg: edit_yaml(
                    cfg, "backtest.yaml", lambda d: d["capital"].update(initial_capital=0)
                )
            )
        )


def test_all_config_files_present(project_root):
    for name in CONFIG_FILES:
        assert (project_root / "config" / name).is_file()
