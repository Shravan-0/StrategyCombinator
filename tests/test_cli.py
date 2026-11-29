from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from strategy_combinator.cli.main import main
from strategy_combinator.log import reset_logging


@pytest.fixture(autouse=True)
def _reset_logging():
    yield
    reset_logging()


def run(args):
    return main(args)


def test_version(project_factory):
    root = project_factory()
    assert run(["--project-root", str(root), "version"]) == 0


def test_config_validate_and_show(project_factory, capsys):
    root = project_factory()
    assert run(["--project-root", str(root), "config", "validate"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "VALID"
    assert len(payload["config_hash"]) == 64

    assert run(["--project-root", str(root), "config", "show"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["market"]["symbol"] == "BTCUSD"
    assert shown["data"]["source_path"]


def test_config_paths(project_factory, capsys):
    root = project_factory()
    assert run(["--project-root", str(root), "config", "paths"]) == 0
    paths = json.loads(capsys.readouterr().out)
    assert paths["data_audit"] == str(root / "data_audit")


def test_synthetic_then_audit(project_factory, capsys):
    root = project_factory()
    args = [
        "--project-root",
        str(root),
        "data",
        "synthetic",
        "--out",
        "datasets/working/fixture.csv",
        "--rows",
        "120",
    ]
    assert run(args) == 0
    written = json.loads(capsys.readouterr().out)
    assert Path(written["path"]).is_file()

    assert run(["--project-root", str(root), "data", "audit", "--path", written["path"]]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "PASS"
    assert summary["rows"] == 120


def test_audit_defective_data_exits_1(project_factory, capsys):
    root = project_factory()
    assert (
        run(
            [
                "--project-root",
                str(root),
                "data",
                "synthetic",
                "--out",
                "datasets/working/defective.csv",
                "--rows",
                "60",
                "--out-of-order",
            ]
        )
        == 0
    )
    capsys.readouterr()
    path = root / "datasets" / "working" / "defective.csv"
    assert run(["--project-root", str(root), "data", "audit", "--path", str(path)]) == 1
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "FAIL"
    assert summary["out_of_order_rows"] >= 1


def test_convert_without_approval_exits_4(project_factory, capsys):
    root = project_factory()
    assert run(["--project-root", str(root), "data", "convert", "--timeframes", "1m"]) == 4
    assert "approve" in capsys.readouterr().err.lower()


def test_output_outside_project_is_rejected(project_factory, tmp_path, capsys):
    root = project_factory()
    outside = tmp_path / "outside.csv"
    code = run(
        [
            "--project-root",
            str(root),
            "data",
            "synthetic",
            "--out",
            str(outside),
            "--rows",
            "30",
        ]
    )
    assert code == 2
    assert not outside.exists()
    assert "inside the project root" in capsys.readouterr().err


def test_invalid_config_exits_2(project_factory, capsys):
    def mutate(cfg):
        path = cfg / "execution.yaml"
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        payload["workers"]["batch_size"] = 1
        path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    root = project_factory(mutate=mutate)
    assert run(["--project-root", str(root), "config", "validate"]) == 2
    stderr = capsys.readouterr().err
    assert "batch_size" in stderr


def test_audit_missing_file_exits_2(project_factory, capsys):
    root = project_factory()
    assert (
        run(
            [
                "--project-root",
                str(root),
                "data",
                "audit",
                "--path",
                str(root / "datasets" / "working" / "absent.csv"),
            ]
        )
        == 2
    )
    assert "not found" in capsys.readouterr().err.lower()
