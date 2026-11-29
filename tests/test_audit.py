from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from strategy_combinator.data.fixtures import generate_ohlcv
from strategy_combinator.data.report import write_audit_report
from strategy_combinator.errors import DataError, SchemaError


def _check(report, name):
    return next(c for c in report.checks if c.name == name)


def test_clean_audit_passes(audit_frame):
    report = audit_frame(generate_ohlcv(rows=600))
    assert report.status == "PASS"
    assert report.timestamps.actual_bars == 600
    assert report.timestamps.missing_bars == 0
    assert report.timestamps.coverage_ratio == 1.0
    assert report.timestamps.first_utc == "2020-01-01T00:00:00Z"
    assert report.timestamps.last_utc == "2020-01-01T09:59:00Z"
    assert report.gaps.gap_count == 0
    assert report.ohlc.total == 0
    assert report.volume.negative_rows == 0


def test_missing_candles_detected_and_preserved(audit_frame):
    frame = generate_ohlcv(rows=600, gaps=[(100, 5)])
    report = audit_frame(frame)
    assert len(frame) == 595
    assert report.timestamps.missing_bars == 5
    assert report.gaps.gap_count == 1
    assert report.gaps.largest_gap_bars == 5
    assert report.timestamps.actual_bars == 595
    assert report.status == "WARN"
    assert abs(report.timestamps.coverage_ratio - 595 / 600) < 1e-12


def test_duplicate_timestamps_detected(audit_frame):
    frame = generate_ohlcv(rows=600)
    frame = pd.concat([frame, frame.iloc[[10]]], ignore_index=True).sort_values(
        "timestamp", kind="stable"
    )
    report = audit_frame(frame)
    assert report.timestamps.duplicate_rows == 1
    assert report.timestamps.actual_bars == 601
    assert report.status == "FAIL"


def test_out_of_order_detected(audit_frame):
    frame = generate_ohlcv(rows=60)
    frame.iloc[[2, 3]] = frame.iloc[[3, 2]].to_numpy()
    report = audit_frame(frame)
    assert report.timestamps.out_of_order_rows == 1
    assert report.status == "FAIL"


def test_invalid_ohlc_detected(audit_frame):
    report = audit_frame(generate_ohlcv(rows=60, invalid_ohlc_at=[5]))
    assert report.ohlc.high_below_low == 1
    assert report.status == "FAIL"


def test_null_price_detected(audit_frame):
    report = audit_frame(generate_ohlcv(rows=60, null_rows=[3]))
    assert report.schema.columns
    nulls = {c.name: c.null_count for c in report.schema.columns}
    assert nulls["close"] == 1
    assert report.status == "FAIL"


def test_negative_volume_detected(audit_frame):
    frame = generate_ohlcv(rows=60)
    frame.loc[4, "volume"] = -2.0
    report = audit_frame(frame)
    assert report.volume.negative_rows == 1
    assert report.status == "FAIL"


def test_zero_volume_flagged_but_not_failed(audit_frame):
    report = audit_frame(generate_ohlcv(rows=60, zero_volume_at=range(0, 30)))
    assert report.volume.zero_rows == 30
    assert report.volume.zero_ratio == 0.5
    assert report.volume.max_zero_run_bars == 30
    check = _check(report, "zero_volume")
    assert check.status == "WARN"
    assert report.status == "WARN"


def test_gap_across_chunk_boundary(audit_frame):
    frame = generate_ohlcv(rows=400)
    frame = frame.drop(index=[199]).reset_index(drop=True)
    report = audit_frame(frame, chunk_rows=100)
    assert report.timestamps.missing_bars == 1
    assert report.gaps.gap_count == 1


def test_duplicate_across_chunk_boundary(audit_frame):
    frame = generate_ohlcv(rows=400)
    frame = pd.concat([frame, frame.iloc[[199]]], ignore_index=True).sort_values(
        "timestamp", kind="stable"
    )
    report = audit_frame(frame, chunk_rows=100)
    assert report.timestamps.duplicate_rows == 1


def test_header_mismatch_raises(tmp_path, source_config, validation_config, missing_config):
    from strategy_combinator.data.audit import audit_dataset

    path = tmp_path / "bad.csv"
    path.write_text("timestamp,open,high,low,close,vol\n1,1,1,1,1,1\n", encoding="utf-8")
    with pytest.raises(SchemaError):
        audit_dataset(path, source_config(path), validation_config, missing_config)


def test_empty_dataset_raises(tmp_path, source_config, validation_config, missing_config):
    from strategy_combinator.data.audit import audit_dataset

    path = tmp_path / "empty.csv"
    path.write_text("timestamp,open,high,low,close,volume\n", encoding="utf-8")
    with pytest.raises(DataError):
        audit_dataset(path, source_config(path), validation_config, missing_config)


def test_timestamp_format_mismatch_fails(
    tmp_path, source_config, validation_config, missing_config
):
    from strategy_combinator.data.audit import audit_dataset
    from strategy_combinator.data.fixtures import write_fixture_csv

    path = write_fixture_csv(tmp_path / "format.csv", generate_ohlcv(rows=60))
    report = audit_dataset(
        path, source_config(path, fmt="epoch_millis"), validation_config, missing_config
    )
    check = _check(report, "timestamp_format")
    assert check.status == "FAIL"
    assert report.status == "FAIL"


def test_report_is_json_serializable_and_written(audit_frame, tmp_path):
    report = audit_frame(generate_ohlcv(rows=120))
    payload = report.to_dict()
    json.dumps(payload)
    written = write_audit_report(report, tmp_path / "reports", basename="synthetic")
    assert written.json_path.is_file()
    assert written.markdown_path.is_file()
    assert written.latest_json is not None and written.latest_json.is_file()
    assert "# Data audit" in written.markdown_path.read_text(encoding="utf-8")


def test_nan_volume_is_reported(audit_frame):
    frame = generate_ohlcv(rows=30)
    frame.loc[1, "volume"] = np.nan
    report = audit_frame(frame)
    assert report.volume.null_volume_rows == 1
    assert report.status == "FAIL"
