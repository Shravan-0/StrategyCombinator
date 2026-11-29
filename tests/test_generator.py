from __future__ import annotations

from dataclasses import replace

import pytest

from strategy_combinator.config import GeneratorConfig, TemplateSpec, load_config
from strategy_combinator.errors import ConfigError
from strategy_combinator.strategy_generator import build_search_space, canonical_json


def test_search_space_count_and_manifest(config):
    space = build_search_space(config)
    manifest = space.manifest()
    assert space.count() == manifest.total_combinations
    assert sum(manifest.template_counts.values()) == space.count()
    assert space.count() > 0
    assert manifest.sides == ("long",)


def test_generation_is_deterministic(config):
    first = build_search_space(config)
    second = build_search_space(config)
    for index in (0, 1, 77, first.count() - 1):
        assert canonical_json(first.config_at(index)) == canonical_json(second.config_at(index))
        assert first.strategy_id(index) == second.strategy_id(index)


def test_strategy_ids_stable_and_unique(config):
    space = build_search_space(config)
    ids = {space.strategy_id(i) for i in range(space.count())}
    assert len(ids) == space.count()
    assert space.strategy_id(0) == "SC-000000000"
    assert space.strategy_id(space.count() - 1).startswith("SC-")


def test_all_configs_unique(config):
    space = build_search_space(config)
    seen = set()
    for index in range(space.count()):
        key = canonical_json(space.config_at(index)["params"])
        template = space.config_at(index)["template_id"]
        composite = f"{template}|{key}|{space.config_at(index)['side']}"
        assert composite not in seen
        seen.add(composite)


def test_sma_fast_below_slow(config):
    space = build_search_space(config)
    found = 0
    for index in range(space.count()):
        candidate = space.config_at(index)
        if candidate["template_id"] == "sma_crossover":
            params = candidate["params"]
            assert params["sma_fast"] < params["sma_slow"]
            found += 1
    assert found == 24


def test_macd_fast_below_slow(config):
    space = build_search_space(config)
    for index in range(space.count()):
        candidate = space.config_at(index)
        if candidate["template_id"] == "macd_trend":
            assert candidate["params"]["macd"]["fast"] < candidate["params"]["macd"]["slow"]


def test_oversold_below_overbought(config):
    space = build_search_space(config)
    for index in range(space.count()):
        candidate = space.config_at(index)
        if candidate["template_id"] == "rsi_mean_reversion":
            assert candidate["params"]["oversold_level"] < candidate["params"]["overbought_level"]


def test_index_bounds(config):
    space = build_search_space(config)
    with pytest.raises(IndexError):
        space.config_at(-1)
    with pytest.raises(IndexError):
        space.config_at(space.count())
    with pytest.raises(IndexError):
        list(space.iter_range(0, space.count() + 1))


def test_nine_hundred_million_scale_indexing(config):
    template = TemplateSpec(
        id="scale_probe",
        family="multi_indicator",
        indicators=("rsi",),
        entry="close > 1",
        exit="close < 1",
        params={f"p{i}": tuple(range(10)) for i in range(9)},
    )
    generator = replace(
        config.search_space.generator,
        max_combinations=1_000_000_000,
        batch_size=100_000,
    )
    search_space = replace(config.search_space, generator=generator, templates=(template,), constraints=())
    scaled = build_search_space(replace(config, search_space=search_space))
    assert scaled.count() == 1_000_000_000
    first = scaled.config_at(0)
    last = scaled.config_at(999_999_999)
    assert all(first["params"][f"p{i}"] == 0 for i in range(9))
    assert all(last["params"][f"p{i}"] == 9 for i in range(9))
    assert scaled.strategy_id(999_999_999) == "SC-999999999"


def test_invalid_constraint_rejected(config):
    template = TemplateSpec(
        id="bad",
        family="rsi",
        indicators=("rsi",),
        entry="close > 1",
        exit="close < 1",
        params={"a": (1, 2)},
    )
    search_space = replace(config.search_space, templates=(template,), constraints=("b < 2",))
    with pytest.raises(ConfigError, match="does not reference"):
        build_search_space(replace(config, search_space=search_space))
