from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from strategy_combinator.config import load_config
from strategy_combinator.data.audit import audit_dataset
from strategy_combinator.data.convert import (
    approve_dataset,
    convert_dataset,
    read_approval,
    require_approval,
)
from strategy_combinator.data.report import write_audit_report
from strategy_combinator.data.validation import validate_parquet
from strategy_combinator.errors import ConversionRefused


def prepare_project(project_factory, synthetic_csv, rows=600, gaps=()):
    csv = synthetic_csv(rows=rows, gaps=gaps)
    root = project_factory(source_csv=csv)
    config = load_config(project_root=root)
    report = audit_dataset(
        csv,
        config.data.source,
        config.data.validation,
        config.data.missing,
    )
    write_audit_report(report, root / "data_audit", write_latest=True)
    return root, config, report, csv


def test_conversion_requires_approval_flag(project_factory, synthetic_csv):
    root, config, _, _ = prepare_project(project_factory, synthetic_csv)
    with pytest.raises(ConversionRefused, match="--approve"):
        convert_dataset(config, approve=False, timeframes=("1m",))


def test_approval_requires_audit(project_factory, synthetic_csv):
    csv = synthetic_csv(rows=60)
    root = project_factory(source_csv=csv)
    config = load_config(project_root=root)
    with pytest.raises(ConversionRefused, match="audit"):
        approve_dataset(config)


def test_approve_then_convert(project_factory, synthetic_csv):
    root, config, report, csv = prepare_project(project_factory, synthetic_csv)
    marker = approve_dataset(config, note="synthetic review")
    assert marker.is_file()
    info = read_approval(config)
    assert info is not None
    assert info.sha256 == report.identity.sha256
    assert info.audit_status == report.status

    manifests = convert_dataset(config, approve=True, timeframes=("1m", "5m"))
    assert len(manifests) == 2
    by_tf = {m.timeframe: m for m in manifests}
    assert by_tf["1m"].row_count == 600
    assert by_tf["5m"].row_count == 120
    assert Path(by_tf["5m"].path).is_file()
    assert (Path(by_tf["5m"].path).parent / "manifest.json").is_file()

    result = validate_parquet(by_tf["5m"].path, symbol="BTCUSD", timeframe="5m", interval_seconds=300)
    assert result.status == "PASS"
    assert result.manifest.row_count == 120


def test_incomplete_bars_dropped_in_conversion(project_factory, synthetic_csv):
    root, config, _, _ = prepare_project(project_factory, synthetic_csv, gaps=[(7, 1)])
    approve_dataset(config)
    manifests = convert_dataset(config, approve=True, timeframes=("5m",))
    assert manifests[0].row_count == 119
    frame = pd.read_parquet(manifests[0].path)
    assert 300 not in frame["timestamp"].tolist()


def test_incomplete_bars_flag_mode(project_factory, synthetic_csv):
    csv = synthetic_csv(rows=600, gaps=[(7, 1)])
    root = project_factory(source_csv=csv)
    data_path = root / "config" / "data.yaml"
    import yaml

    payload = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    payload["missing_data"]["aggregation_incomplete_bar"] = "keep_flagged"
    data_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    config = load_config(project_root=root)
    report = audit_dataset(csv, config.data.source, config.data.validation, config.data.missing)
    write_audit_report(report, root / "data_audit", write_latest=True)
    approve_dataset(config)
    manifests = convert_dataset(config, approve=True, timeframes=("5m",))
    frame = pd.read_parquet(manifests[0].path)
    assert "is_complete" in frame.columns
    assert len(frame) == 120
    assert frame["is_complete"].sum() == 119


def test_tampered_source_invalidates_approval(project_factory, synthetic_csv):
    root, config, _, csv = prepare_project(project_factory, synthetic_csv)
    approve_dataset(config)
    with csv.open("a", encoding="utf-8") as handle:
        handle.write("\n")
    with pytest.raises(ConversionRefused, match="checksum"):
        require_approval(config)


def test_refuses_output_inside_market_data(project_factory, synthetic_csv):
    root, config, _, _ = prepare_project(project_factory, synthetic_csv, rows=60)
    approve_dataset(config)
    with pytest.raises(ConversionRefused, match="market-data root"):
        convert_dataset(config, approve=True, timeframes=("1m",), output_dir=Path(r"C:\MarketData\forbidden"))


def test_manifest_persists_lineage(project_factory, synthetic_csv):
    root, config, report, csv = prepare_project(project_factory, synthetic_csv, rows=120)
    approve_dataset(config)
    manifests = convert_dataset(config, approve=True, timeframes=("1m",))
    manifest_file = Path(manifests[0].path).parent / "manifest.json"
    payload = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert payload["source_path"] == str(csv)
    assert payload["sha256"]
    assert payload["dataset_version"].startswith("ds-")
    assert payload["timeframe"] == "1m"
    assert payload["row_count"] == 120
