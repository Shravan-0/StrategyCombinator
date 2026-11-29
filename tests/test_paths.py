from __future__ import annotations

from pathlib import Path

import pytest

from strategy_combinator.errors import MarketDataGuardError
from strategy_combinator.paths import (
    ProjectPaths,
    assert_market_readonly,
    find_project_root,
    is_under_market_root,
    open_market_data,
    open_readonly,
)


def test_find_project_root(project_root):
    assert find_project_root(project_root) == project_root


def test_project_paths_are_consistent(project_root):
    paths = ProjectPaths.from_root(project_root)
    assert paths.root == project_root
    assert paths.data_audit == project_root / "data_audit"
    assert paths.datasets_working.is_dir()
    paths.ensure_dirs()
    assert paths.datasets_processed.is_dir()


def test_outside_market_root_is_detected(tmp_path):
    assert is_under_market_root(Path(r"C:\MarketData\BTCUSD")) is True
    assert is_under_market_root(tmp_path) is False


def test_guard_rejects_external_path(tmp_path):
    target = tmp_path / "outside.csv"
    target.write_text("timestamp\n1\n", encoding="utf-8")
    with pytest.raises(MarketDataGuardError):
        assert_market_readonly(target)


def test_guard_rejects_write_modes():
    source = Path(r"C:\MarketData\BTCUSD\btcusd_bitstamp_1min_2012-2025.csv")
    if not source.is_file():
        pytest.skip("market data not present")
    for mode in ("wb", "ab", "r+b", "xb"):
        with pytest.raises(MarketDataGuardError, match="read-only"):
            open_market_data(source, mode=mode)


def test_open_readonly_works_for_project_files(tmp_path):
    target = tmp_path / "file.bin"
    target.write_bytes(b"abc")
    with open_readonly(target) as handle:
        assert handle.read() == b"abc"


def test_open_readonly_rejects_missing_file(tmp_path):
    with pytest.raises(MarketDataGuardError):
        open_readonly(tmp_path / "does-not-exist.csv")
