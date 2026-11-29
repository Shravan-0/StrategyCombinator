from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

from strategy_combinator.data.fixtures import generate_ohlcv, write_fixture_csv
from strategy_combinator.data.schema import (
    detect_timestamp_format,
    epoch_to_iso,
    ohlc_violations,
    parse_timestamps,
    sha256_file,
)
from strategy_combinator.errors import DataError


def test_detect_epoch_seconds(tmp_path):
    path = write_fixture_csv(tmp_path / "epoch.csv", generate_ohlcv(rows=10))
    assert detect_timestamp_format(path) == "epoch_seconds"


def test_detect_epoch_millis(tmp_path):
    frame = generate_ohlcv(rows=10)
    frame["timestamp"] = frame["timestamp"] * 1000
    path = write_fixture_csv(tmp_path / "millis.csv", frame)
    assert detect_timestamp_format(path) == "epoch_millis"


def test_detect_iso8601(tmp_path):
    path = tmp_path / "iso.csv"
    path.write_text(
        "timestamp,open,high,low,close,volume\n2020-01-01T00:00:00Z,1,2,0.5,1.5,10\n",
        encoding="utf-8",
    )
    assert detect_timestamp_format(path) == "iso8601"


def test_parse_epoch_units():
    values = pd.Series([1_600_000_000.0, 1_600_000_060.0])
    seconds = parse_timestamps(values, "epoch_seconds")
    assert seconds.tolist() == [1_600_000_000, 1_600_000_060]

    millis = parse_timestamps(values * 1000, "epoch_millis")
    micros = parse_timestamps(values * 1_000_000, "epoch_micros")
    assert millis.tolist() == seconds.tolist()
    assert micros.tolist() == seconds.tolist()


def test_parse_iso_with_offset():
    values = pd.Series(["2020-01-01T01:00:00+01:00", "2020-01-01T00:01:00Z"])
    parsed = parse_timestamps(values, "iso8601")
    assert parsed.tolist() == [1_577_836_800, 1_577_836_860]


def test_parse_nulls_become_sentinel():
    values = pd.Series([np.nan, 1_600_000_000.0, None])
    parsed = parse_timestamps(values, "epoch_seconds")
    assert parsed.tolist() == [-1, 1_600_000_000, -1]


def test_parse_rejects_unknown_format():
    with pytest.raises(DataError):
        parse_timestamps(pd.Series([1]), "nanoseconds")


def test_epoch_to_iso():
    assert epoch_to_iso(0) == "1970-01-01T00:00:00Z"
    assert epoch_to_iso(1_600_000_000) == "2020-09-13T12:26:40Z"


def test_ohlc_violations_are_counted_per_rule():
    frame = pd.DataFrame(
        {
            "timestamp": [0, 60, 120, 180],
            "open": [10.0, 10.0, 0.0, 10.0],
            "high": [9.0, 11.0, 1.0, 10.5],
            "low": [8.0, 12.0, 0.0, 9.5],
            "close": [9.0, 10.0, 1.0, 10.0],
            "volume": [1.0, 1.0, 1.0, 1.0],
        }
    )
    result = ohlc_violations(frame)
    assert result.high_below_low == 1
    assert result.high_below_open == 1
    assert result.high_below_close == 0
    assert result.low_above_open == 1
    assert result.low_above_close == 1
    assert result.nonpositive_price == 1
    assert result.nonfinite_price == 0


def test_ohlc_nonfinite():
    frame = pd.DataFrame(
        {
            "open": [1.0, 1.0],
            "high": [2.0, np.nan],
            "low": [0.5, 0.5],
            "close": [1.5, 1.5],
        }
    )
    assert ohlc_violations(frame).nonfinite_price == 1


def test_sha256_file_matches_hashlib(tmp_path):
    path = tmp_path / "x.csv"
    path.write_bytes(b"timestamp,open\n1,2\n")
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha256_file(path) == expected
