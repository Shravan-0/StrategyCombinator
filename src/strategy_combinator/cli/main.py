"""Command-line interface for data, generation, batch, evaluation and WFO."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Sequence

from ..backtesting import Backtester
from ..checkpointing import CheckpointStore
from ..config import AppConfig, describe_config, load_config
from ..data.audit import audit_dataset
from ..data.convert import approve_dataset, convert_dataset
from ..data.fixtures import generate_ohlcv, write_fixture_csv
from ..data.loader import load_bars
from ..data.report import write_audit_report
from ..data.schema import sha256_file
from ..data.transform import timeframe_seconds
from ..data.validation import validate_csv_source, validate_parquet
from ..distribution import batch_id_for, plan_batches
from ..errors import DataError, StrategyCombinatorError
from ..evaluation_storage import (
    filter_run_summary,
    ranking_frame,
    wfo_run_summary,
)
from ..execution import BatchWorker
from ..execution.archives import validate_manifest
from ..filtering import FilterEngine
from ..indicators import IndicatorProvider
from ..log import configure_logging, get_logger
from ..models import BatchSpec
from ..paths import ProjectPaths, find_project_root, is_under_market_root
from ..raw_storage import (
    batch_row,
    experiment_row,
    experiment_status,
    ingest_manifest,
    list_manifests,
    register_batches,
    register_experiment,
    results_head,
)
from ..reporting import build_report
from ..strategy_generator import build_search_space
from ..version import AUDIT_VERSION, ENGINE_VERSION, SCHEMA_VERSION
from ..walk_forward import WalkForwardEngine

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2

logger = get_logger("cli")


def _json(payload: Any) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, default=str)


def _project_paths(args: argparse.Namespace) -> ProjectPaths:
    root = Path(args.project_root).expanduser().resolve() if args.project_root else find_project_root()
    return ProjectPaths.from_root(root)


def _load(args: argparse.Namespace, paths: ProjectPaths) -> AppConfig:
    config_dir = Path(args.config_dir).expanduser().resolve() if args.config_dir else None
    if config_dir is not None and is_under_market_root(config_dir):
        raise StrategyCombinatorError("Configuration directory cannot live inside C:/MarketData")
    return load_config(config_dir=config_dir, project_root=paths.root)


def _resolve_output(paths: ProjectPaths, value: str | Path | None, default: Path) -> Path:
    if value is None:
        target = default
    else:
        candidate = Path(value).expanduser()
        target = candidate if candidate.is_absolute() else paths.root / candidate
    target = target.resolve()
    if is_under_market_root(target):
        raise StrategyCombinatorError(f"Refusing to write inside market-data root: {target}")
    try:
        target.relative_to(paths.root.resolve())
    except ValueError as exc:
        raise StrategyCombinatorError(
            f"Output must stay inside the project root {paths.root}: {target}"
        ) from exc
    return target


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #
def cmd_version(args: argparse.Namespace, paths: ProjectPaths) -> int:
    print(
        _json(
            {
                "engine_version": ENGINE_VERSION,
                "audit_version": AUDIT_VERSION,
                "schema_version": SCHEMA_VERSION,
                "python": sys.version.split()[0],
                "project_root": str(paths.root),
            }
        )
    )
    return EXIT_OK


def cmd_config_show(args: argparse.Namespace, paths: ProjectPaths) -> int:
    config = _load(args, paths)
    print(_json(describe_config(config)))
    return EXIT_OK


def cmd_config_validate(args: argparse.Namespace, paths: ProjectPaths) -> int:
    config = _load(args, paths)
    print(
        _json(
            {
                "status": "VALID",
                "config_version": config.config_version,
                "config_hash": config.config_hash,
                "config_dir": str(config.config_dir),
                "templates": len(config.search_space.templates),
            }
        )
    )
    return EXIT_OK


def _jsonable_paths(paths: ProjectPaths) -> dict[str, str]:
    return {key: str(value) for key, value in asdict(paths).items()}


def cmd_config_paths(args: argparse.Namespace, paths: ProjectPaths) -> int:
    print(_json(_jsonable_paths(paths)))
    return EXIT_OK


def cmd_data_audit(args: argparse.Namespace, paths: ProjectPaths) -> int:
    config = _load(args, paths)
    if args.chunksize is not None:
        if args.chunksize <= 0:
            raise StrategyCombinatorError("--chunksize must be > 0")
        config = replace(config, data=replace(config.data, source=replace(config.data.source, chunk_rows=args.chunksize)))

    report = audit_dataset(
        args.path or config.data.source.path,
        source=config.data.source,
        validation=config.data.validation,
        missing=config.data.missing,
    )
    output_dir = _resolve_output(paths, args.output_dir, paths.data_audit)
    written = write_audit_report(
        report,
        output_dir,
        basename=args.basename,
        write_latest=not args.no_latest,
    )
    payload = report.summary()
    payload["report_json"] = str(written.json_path)
    payload["report_markdown"] = str(written.markdown_path)
    if written.latest_json is not None:
        payload["latest_json"] = str(written.latest_json)
    print(_json(payload))
    return EXIT_FAILED if report.status == "FAIL" else EXIT_OK


def cmd_data_validate(args: argparse.Namespace, paths: ProjectPaths) -> int:
    config = _load(args, paths)
    target = Path(args.path).expanduser().resolve() if args.path else config.data.source.path
    fmt = args.format
    if fmt == "auto":
        fmt = "parquet" if target.suffix.lower() == ".parquet" else "csv"

    if fmt == "csv":
        result = validate_csv_source(config, target)
    else:
        interval = args.interval_seconds or timeframe_seconds(args.timeframe)
        result = validate_parquet(
            target,
            symbol=config.market.market.symbol,
            timeframe=args.timeframe,
            interval_seconds=interval,
        )

    payload = {
        "status": result.status,
        "dataset_version": result.manifest.dataset_version,
        "row_count": result.manifest.row_count,
        "first_utc": result.manifest.first_utc,
        "last_utc": result.manifest.last_utc,
        "sha256": result.manifest.sha256,
        "checks": [
            {"name": check.name, "status": check.status, "message": check.message}
            for check in result.checks
        ],
    }
    print(_json(payload))
    return EXIT_FAILED if result.status == "FAIL" else EXIT_OK


def cmd_data_approve(args: argparse.Namespace, paths: ProjectPaths) -> int:
    config = _load(args, paths)
    marker = approve_dataset(config, note=args.note or "")
    print(_json({"status": "APPROVED", "marker": str(marker), "sha256": sha256_file(config.data.source.path)}))
    return EXIT_OK


def cmd_data_convert(args: argparse.Namespace, paths: ProjectPaths) -> int:
    config = _load(args, paths)
    timeframes = None
    if args.timeframes:
        timeframes = tuple(part.strip() for part in args.timeframes.split(",") if part.strip())
        if not timeframes:
            raise StrategyCombinatorError("--timeframes must name at least one timeframe")
    output_dir = _resolve_output(
        paths, args.output_dir, config.data.conversion.output_dir
    )
    manifests = convert_dataset(
        config,
        approve=args.approve,
        timeframes=timeframes,
        output_dir=output_dir,
    )
    print(
        _json(
            {
                "status": "CONVERTED",
                "manifests": [m.to_dict() for m in manifests],
            }
        )
    )
    return EXIT_OK


def _parse_gaps(values: Sequence[str]) -> tuple[tuple[int, int], ...]:
    gaps: list[tuple[int, int]] = []
    for raw in values:
        try:
            start, count = raw.split(":", 1)
            gaps.append((int(start), int(count)))
        except ValueError as exc:
            raise StrategyCombinatorError(f"Invalid --gap {raw!r}; expected START:COUNT") from exc
    return tuple(gaps)


def cmd_data_synthetic(args: argparse.Namespace, paths: ProjectPaths) -> int:
    config = _load(args, paths)
    output = _resolve_output(paths, args.out, paths.datasets_working / "synthetic_1m.csv")
    frame = generate_ohlcv(
        rows=args.rows,
        start_utc=args.start,
        interval_seconds=args.interval_seconds,
        seed=args.seed,
        gaps=_parse_gaps(args.gap or []),
        duplicates=tuple(args.duplicate or []),
        out_of_order=args.out_of_order,
        invalid_ohlc_at=tuple(args.invalid_ohlc or []),
        null_rows=tuple(args.null_row or []),
        zero_volume_at=tuple(args.zero_volume or []),
    )
    write_fixture_csv(output, frame)
    print(
        _json(
            {
                "status": "WRITTEN",
                "path": str(output),
                "rows": len(frame),
                "sha256": sha256_file(output),
                "symbol": config.market.market.symbol,
            }
        )
    )
    return EXIT_OK


# --------------------------------------------------------------------------- #
# generation / execution / evaluation commands
# --------------------------------------------------------------------------- #
def _search_space(config: AppConfig):
    return build_search_space(config)


def _dataset_path(args: argparse.Namespace, config: AppConfig) -> Path:
    value = getattr(args, "dataset", None)
    if value:
        candidate = Path(value).expanduser()
        return candidate if candidate.is_absolute() else config.project_root / candidate
    return config.data.source.path


def _load_bars_arg(args: argparse.Namespace, config: AppConfig):
    path = _dataset_path(args, config)
    fmt = getattr(args, "dataset_format", None) or (
        "parquet" if path.suffix.lower() == ".parquet" else "csv"
    )
    timeframe = getattr(args, "timeframe", None) or "1m"
    return load_bars(
        path,
        timeframe=timeframe,
        symbol=config.market.market.symbol,
        fmt=fmt,
        timestamp_format=config.data.source.timestamp.format,
        chunk_rows=config.data.source.chunk_rows,
        columns=tuple(config.data.source.columns),
    )


def _register_experiment(config: AppConfig, bars, space, experiment_id: str) -> None:
    register_experiment(
        config.execution.storage.raw_database,
        experiment_id=experiment_id,
        search_space_version=space.version,
        config_hash=config.config_hash,
        config_version=config.config_version,
        dataset_version=bars.dataset_version,
        dataset_path=bars.path,
        dataset_first_utc=bars.first_utc(),
        dataset_last_utc=bars.last_utc(),
        engine_version=ENGINE_VERSION,
        total_combinations=space.count(),
        metadata={
            "symbol": bars.symbol,
            "timeframe": bars.timeframe,
            "bars": len(bars),
            "sides": list(space.sides),
        },
    )


def cmd_search_space_size(args: argparse.Namespace, paths: ProjectPaths) -> int:
    config = _load(args, paths)
    space = _search_space(config)
    manifest = space.manifest()
    print(
        _json(
            {
                "search_space_version": manifest.search_space_version,
                "total_combinations": manifest.total_combinations,
                "template_counts": dict(manifest.template_counts),
                "batch_size": manifest.batch_size,
                "local_run_limit": config.execution.safety.max_local_combinations,
                "requires_cloud_or_raise": manifest.total_combinations
                > config.execution.safety.max_local_combinations,
            }
        )
    )
    return EXIT_OK


def cmd_search_space_manifest(args: argparse.Namespace, paths: ProjectPaths) -> int:
    config = _load(args, paths)
    space = _search_space(config)
    target = _resolve_output(
        paths,
        args.out,
        paths.results / "search_space_manifest.json",
    )
    if target.suffix.lower() == ".parquet":
        raise StrategyCombinatorError("manifest output must be JSON")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(space.manifest().to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    print(_json({"status": "WRITTEN", "path": str(target), "total": space.count()}))
    return EXIT_OK


def cmd_backtest_synthetic(args: argparse.Namespace, paths: ProjectPaths) -> int:
    config = _load(args, paths)
    target = _resolve_output(paths, args.out, paths.datasets_working / "synthetic_backtest.csv")
    frame = generate_ohlcv(
        rows=args.rows,
        start_utc=args.start,
        interval_seconds=args.interval_seconds,
        seed=args.seed,
    )
    write_fixture_csv(target, frame)
    bars = load_bars(
        target,
        timeframe=args.timeframe,
        symbol=config.market.market.symbol,
        fmt="csv",
        timestamp_format="epoch_seconds",
    )
    space = _search_space(config)
    provider = IndicatorProvider(bars)
    backtester = Backtester(bars, config, provider)
    rows = []
    for index in range(min(args.count, space.count())):
        candidate = space.config_at(index)
        result = backtester.run(candidate)
        rows.append(
            {
                "strategy_id": result.strategy_id,
                "template_id": candidate["template_id"],
                "status": result.status,
                "trade_count": result.metrics.get("trade_count"),
                "total_net_return": result.metrics.get("total_net_return"),
                "max_drawdown": result.metrics.get("max_drawdown"),
                "error": result.error,
            }
        )
    print(
        _json(
            {
                "dataset": str(target),
                "bars": len(bars),
                "configs_run": len(rows),
                "indicators_cached": provider.misses,
                "results": rows,
            }
        )
    )
    return EXIT_OK if all(row["status"] == "COMPLETED" for row in rows) else EXIT_FAILED


def cmd_batch_plan(args: argparse.Namespace, paths: ProjectPaths) -> int:
    config = _load(args, paths)
    space = _search_space(config)
    bars = _load_bars_arg(args, config)
    _register_experiment(config, bars, space, args.experiment)
    batch_size = args.batch_size or config.execution.workers.batch_size
    batches = plan_batches(
        args.experiment,
        space.version,
        space.count(),
        batch_size,
        start=args.start_index,
        end=args.end_index,
    )
    inserted = register_batches(config.execution.storage.raw_database, batches)
    summary = {
        "experiment_id": args.experiment,
        "search_space_version": space.version,
        "total_combinations": space.count(),
        "batch_size": batch_size,
        "batch_count": len(batches),
        "inserted": inserted,
        "first_batch": batches[0].batch_id if batches else None,
        "last_batch": batches[-1].batch_id if batches else None,
        "dataset_version": bars.dataset_version,
    }
    print(_json(summary))
    return EXIT_OK


def _find_batch(args: argparse.Namespace, config: AppConfig, space) -> BatchSpec:
    if args.batch_id:
        row = batch_row(config.execution.storage.raw_database, args.batch_id)
        if row["experiment_id"] != args.experiment:
            raise DataError("batch belongs to a different experiment")
        spec = BatchSpec(
            experiment_id=args.experiment,
            batch_id=row["batch_id"],
            search_space_version=row["search_space_version"],
            start_index=int(row["start_index"]),
            end_index=int(row["end_index"]),
        )
    else:
        if args.start_index is None or args.end_index is None:
            raise StrategyCombinatorError("provide --batch-id or both --start-index/--end-index")
        batch_id = batch_id_for(args.start_index, args.end_index)
        row = batch_row(config.execution.storage.raw_database, batch_id)
        if row["experiment_id"] != args.experiment:
            raise DataError("requested range belongs to a different experiment")
        spec = BatchSpec(
            experiment_id=args.experiment,
            batch_id=batch_id,
            search_space_version=row["search_space_version"],
            start_index=int(row["start_index"]),
            end_index=int(row["end_index"]),
        )
    if spec.search_space_version != space.version:
        raise DataError("batch search-space version does not match the current configuration")
    experiment = experiment_row(config.execution.storage.raw_database, args.experiment)
    if experiment.get("config_hash") != config.config_hash:
        raise DataError("experiment config hash does not match the current configuration")
    return spec


def cmd_batch_run(args: argparse.Namespace, paths: ProjectPaths) -> int:
    config = _load(args, paths)
    space = _search_space(config)
    spec = _find_batch(args, config, space)
    if spec.count > config.execution.safety.max_local_combinations:
        raise StrategyCombinatorError(
            f"refusing batch of {spec.count} locally; limit is "
            f"{config.execution.safety.max_local_combinations}"
        )
    bars = _load_bars_arg(args, config)
    experiment = experiment_row(config.execution.storage.raw_database, args.experiment)
    if experiment.get("dataset_version") != bars.dataset_version:
        raise DataError("dataset version does not match the registered experiment")
    worker = BatchWorker(
        config,
        bars,
        space,
        args.experiment,
        worker_id=args.worker_id,
    )
    attempts = max(1, config.execution.retry.max_attempts)
    for attempt in range(1, attempts + 1):
        try:
            report = worker.run(spec, resume=not args.no_resume)
            break
        except Exception:
            if attempt >= attempts:
                raise
            logger.warning(
                "batch %s attempt %s/%s failed; resuming after %ss",
                spec.batch_id,
                attempt,
                attempts,
                config.execution.retry.backoff_seconds,
            )
            time.sleep(max(0, config.execution.retry.backoff_seconds))
    print(_json(report.to_dict()))
    return EXIT_OK


def cmd_batch_validate(args: argparse.Namespace, paths: ProjectPaths) -> int:
    config = _load(args, paths)
    if args.manifest:
        manifests = [Path(args.manifest)]
    else:
        if not args.experiment:
            raise StrategyCombinatorError("provide --manifest or --experiment")
        manifests = list_manifests(config.execution.output.batch_dir, args.experiment)
    results = []
    ok = True
    for manifest in manifests:
        try:
            results.append(validate_manifest(manifest))
        except Exception as exc:
            ok = False
            results.append({"manifest": str(manifest), "status": "FAILED", "error": str(exc)})
    print(_json({"validated": len(results), "all_valid": ok, "batch_reports": results}))
    return EXIT_OK if ok else EXIT_FAILED


def cmd_ingest(args: argparse.Namespace, paths: ProjectPaths) -> int:
    config = _load(args, paths)
    db_path = config.execution.storage.raw_database
    manifests = list_manifests(config.execution.output.batch_dir, args.experiment)
    reports = [ingest_manifest(db_path, manifest).to_dict() for manifest in manifests]
    print(
        _json(
            {
                "experiment_id": args.experiment,
                "manifests_found": len(manifests),
                "ingested": sum(1 for report in reports if not report["skipped"]),
                "skipped": sum(1 for report in reports if report["skipped"]),
                "batches": reports,
            }
        )
    )
    return EXIT_OK


def cmd_raw_stats(args: argparse.Namespace, paths: ProjectPaths) -> int:
    config = _load(args, paths)
    print(_json(experiment_status(config.execution.storage.raw_database, args.experiment)))
    return EXIT_OK


def cmd_raw_inspect(args: argparse.Namespace, paths: ProjectPaths) -> int:
    config = _load(args, paths)
    frame = results_head(
        config.execution.storage.raw_database, args.experiment, limit=args.limit
    )
    print(frame.to_json(orient="records", indent=2))
    return EXIT_OK


def cmd_experiment_status(args: argparse.Namespace, paths: ProjectPaths) -> int:
    config = _load(args, paths)
    status = experiment_status(config.execution.storage.raw_database, args.experiment)
    store = CheckpointStore(config.execution.checkpointing.dir)
    checkpoints = store.list_for_experiment(args.experiment)
    status["checkpoints"] = {
        checkpoint.batch_id: {
            "status": checkpoint.status,
            "last_completed_index": checkpoint.last_completed_index,
            "completed_count": checkpoint.completed_count,
            "failed_count": checkpoint.failed_count,
            "updated_utc": checkpoint.updated_utc,
        }
        for checkpoint in checkpoints
    }
    print(_json(status))
    return EXIT_OK


def cmd_filter_run(args: argparse.Namespace, paths: ProjectPaths) -> int:
    config = _load(args, paths)
    engine = FilterEngine(
        config,
        config.execution.storage.raw_database,
        config.execution.storage.evaluation_database,
    )
    summary = engine.run(args.experiment, run_id=args.run_id, limit=args.limit)
    print(_json(summary))
    return EXIT_OK


def cmd_filter_show(args: argparse.Namespace, paths: ProjectPaths) -> int:
    config = _load(args, paths)
    evaluation_db = config.execution.storage.evaluation_database
    summary = filter_run_summary(evaluation_db, args.run_id)
    ranking = ranking_frame(evaluation_db, args.run_id, limit=args.limit)
    print(_json({"run": summary, "ranking": ranking.to_dict("records")}))
    return EXIT_OK


def cmd_wfo_run(args: argparse.Namespace, paths: ProjectPaths) -> int:
    config = _load(args, paths)
    engine = WalkForwardEngine(
        config,
        str(config.execution.storage.raw_database),
        str(config.execution.storage.evaluation_database),
    )
    summary = engine.run(
        args.experiment,
        filter_run_id=args.filter_run,
        run_id=args.run_id,
    )
    print(_json(summary))
    return EXIT_OK


def cmd_report(args: argparse.Namespace, paths: ProjectPaths) -> int:
    config = _load(args, paths)
    output = _resolve_output(
        paths, args.out_dir, paths.results / "reports" / args.experiment
    )
    summary = build_report(
        config,
        experiment_id=args.experiment,
        output_dir=output,
        filter_run_id=args.filter_run,
        wfo_run_id=args.wfo_run,
        top_n=args.top_n,
    )
    print(
        _json(
            {
                "status": "WRITTEN",
                "output_dir": str(output),
                "filter_run": summary.get("filter_run", {}).get("run_id") if summary.get("filter_run") else None,
                "candidates": len(summary.get("top_candidates", [])),
                "chart": summary.get("chart"),
            }
        )
    )
    return EXIT_OK


def cmd_storage_estimate(args: argparse.Namespace, paths: ProjectPaths) -> int:
    config = _load(args, paths)
    space = _search_space(config)
    total = space.count()
    if args.combinations is not None:
        if args.combinations <= 0:
            raise StrategyCombinatorError("--combinations must be > 0")
        total = args.combinations
    months = args.months
    wide32 = total * months * 4
    wide64 = total * months * 8
    long_raw = total * months * args.long_row_bytes
    results_raw = total * args.result_row_bytes
    def gb(value: int) -> float:
        return round(value / (1024 ** 3), 3)
    payload = {
        "total_combinations": total,
        "months_per_strategy": months,
        "assumptions": {
            "wide_float32_bytes": 4,
            "long_row_bytes": args.long_row_bytes,
            "result_row_bytes": args.result_row_bytes,
            "compression_ratios": [2, 4],
        },
        "estimates_gb": {
            "wide_monthly_float32": gb(wide32),
            "wide_monthly_float64": gb(wide64),
            "long_monthly_uncompressed": gb(long_raw),
            "long_monthly_compressed_2x": gb(long_raw // 2),
            "long_monthly_compressed_4x": gb(long_raw // 4),
            "results_uncompressed": gb(results_raw),
            "results_compressed_2x": gb(results_raw // 2),
            "results_compressed_4x": gb(results_raw // 4),
        },
        "warning": (
            "Long-format monthly archives are correct but scale poorly; "
            "the 900M case requires a storage-budget decision before any full run."
        ),
    }
    print(_json(payload))
    return EXIT_OK


def _add_dataset_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", help="Dataset path (default: configured source)")
    parser.add_argument("--dataset-format", choices=["csv", "parquet"])
    parser.add_argument("--timeframe", default="1m")


# --------------------------------------------------------------------------- #
# parser
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sc",
        description="StrategyCombinator quantitative research engine",
    )
    parser.add_argument("--project-root", help="Project root (default: auto-detect)")
    parser.add_argument("--config-dir", help="Configuration directory (default: <root>/config)")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Console/file log level",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("version", help="Print engine versions").set_defaults(func=cmd_version)

    config = sub.add_parser("config", help="Inspect and validate configuration")
    config_sub = config.add_subparsers(dest="config_command", required=True)
    config_show = config_sub.add_parser("show", help="Show resolved config summary")
    config_show.set_defaults(func=cmd_config_show)
    config_validate = config_sub.add_parser("validate", help="Validate all YAML files")
    config_validate.set_defaults(func=cmd_config_validate)
    config_paths = config_sub.add_parser("paths", help="Show project paths")
    config_paths.set_defaults(func=cmd_config_paths)

    data = sub.add_parser("data", help="Audit, validate, convert datasets")
    data_sub = data.add_subparsers(dest="data_command", required=True)

    audit = data_sub.add_parser("audit", help="Read-only audit of the source CSV")
    audit.add_argument("--path", help="Override source dataset path")
    audit.add_argument("--chunksize", type=int, help="Rows per chunk")
    audit.add_argument("--output-dir", help="Report directory (default: data_audit/)")
    audit.add_argument("--basename", help="Report file stem")
    audit.add_argument("--no-latest", action="store_true", help="Do not update latest.*")
    audit.set_defaults(func=cmd_data_audit)

    validate = data_sub.add_parser("validate", help="Validate a CSV or Parquet dataset")
    validate.add_argument("--path", help="Dataset path (default: configured source)")
    validate.add_argument("--format", choices=["auto", "csv", "parquet"], default="auto")
    validate.add_argument("--timeframe", default="1m")
    validate.add_argument("--interval-seconds", type=int, default=0)
    validate.set_defaults(func=cmd_data_validate)

    approve = data_sub.add_parser("approve", help="Record approval of the audited checksum")
    approve.add_argument("--note", default="")
    approve.set_defaults(func=cmd_data_approve)

    convert = data_sub.add_parser("convert", help="Convert approved CSV to Parquet")
    convert.add_argument("--approve", action="store_true", help="Confirm conversion")
    convert.add_argument("--timeframes", help="Comma-separated timeframes (default: all)")
    convert.add_argument("--output-dir", help="Destination root (default: datasets/processed)")
    convert.set_defaults(func=cmd_data_convert)

    synthetic = data_sub.add_parser("synthetic", help="Write a synthetic test fixture")
    synthetic.add_argument("--out", help="Output CSV path")
    synthetic.add_argument("--rows", type=int, default=5000)
    synthetic.add_argument("--seed", type=int, default=42)
    synthetic.add_argument("--start", default="2020-01-01T00:00:00Z")
    synthetic.add_argument("--interval-seconds", type=int, default=60)
    synthetic.add_argument("--gap", action="append", help="START:COUNT removed rows (repeatable)")
    synthetic.add_argument("--duplicate", type=int, action="append", help="Row index to duplicate")
    synthetic.add_argument("--out-of-order", action="store_true")
    synthetic.add_argument("--invalid-ohlc", type=int, action="append", help="Row index with high<low")
    synthetic.add_argument("--null-row", type=int, action="append", help="Row index with null close")
    synthetic.add_argument("--zero-volume", type=int, action="append", help="Row index with zero volume")
    synthetic.set_defaults(func=cmd_data_synthetic)

    search = sub.add_parser("search-space", help="Exact combination count and manifest")
    search_sub = search.add_subparsers(dest="search_command", required=True)
    size = search_sub.add_parser("size", help="Print exact valid combination count")
    size.set_defaults(func=cmd_search_space_size)
    space_manifest = search_sub.add_parser("manifest", help="Write the search-space manifest")
    space_manifest.add_argument("--out", help="Output JSON path")
    space_manifest.set_defaults(func=cmd_search_space_manifest)
    storage = search_sub.add_parser("storage-estimate", help="Analytic storage budget estimate")
    storage.add_argument("--months", type=int, default=96)
    storage.add_argument("--combinations", type=int, help="Override count for scenario planning")
    storage.add_argument("--long-row-bytes", type=int, default=160)
    storage.add_argument("--result-row-bytes", type=int, default=300)
    storage.set_defaults(func=cmd_storage_estimate)

    demo = sub.add_parser("backtest", help="Local synthetic backtest demonstrations")
    demo_sub = demo.add_subparsers(dest="backtest_command", required=True)
    synthetic_bt = demo_sub.add_parser("synthetic", help="Backtest first N configurations on synthetic bars")
    synthetic_bt.add_argument("--out", help="Synthetic CSV path")
    synthetic_bt.add_argument("--rows", type=int, default=3000)
    synthetic_bt.add_argument("--count", type=int, default=5)
    synthetic_bt.add_argument("--start", default="2020-01-01T00:00:00Z")
    synthetic_bt.add_argument("--interval-seconds", type=int, default=60)
    synthetic_bt.add_argument("--seed", type=int, default=42)
    synthetic_bt.add_argument("--timeframe", default="1m")
    synthetic_bt.set_defaults(func=cmd_backtest_synthetic)

    batch = sub.add_parser("batch", help="Plan, run and validate deterministic batches")
    batch_sub = batch.add_subparsers(dest="batch_command", required=True)

    plan = batch_sub.add_parser("plan", help="Register experiment and pending batch ranges")
    plan.add_argument("--experiment", required=True)
    plan.add_argument("--batch-size", type=int)
    plan.add_argument("--start-index", type=int, default=0)
    plan.add_argument("--end-index", type=int)
    _add_dataset_args(plan)
    plan.set_defaults(func=cmd_batch_plan)

    run = batch_sub.add_parser("run", help="Run one planned batch (resumable)")
    run.add_argument("--experiment", required=True)
    run.add_argument("--batch-id")
    run.add_argument("--start-index", type=int)
    run.add_argument("--end-index", type=int)
    run.add_argument("--worker-id")
    run.add_argument("--no-resume", action="store_true")
    _add_dataset_args(run)
    run.set_defaults(func=cmd_batch_run)

    batch_validate = batch_sub.add_parser("validate", help="Validate a batch manifest and index coverage")
    batch_validate.add_argument("--manifest")
    batch_validate.add_argument("--experiment")
    batch_validate.set_defaults(func=cmd_batch_validate)

    ingest = sub.add_parser("ingest", help="Validate and ingest completed batch manifests")
    ingest.add_argument("--experiment", required=True)
    ingest.set_defaults(func=cmd_ingest)

    raw = sub.add_parser("raw", help="Inspect the raw results database")
    raw_sub = raw.add_subparsers(dest="raw_command", required=True)
    raw_stats = raw_sub.add_parser("stats", help="Experiment progress summary")
    raw_stats.add_argument("--experiment", required=True)
    raw_stats.set_defaults(func=cmd_raw_stats)
    raw_inspect = raw_sub.add_parser("inspect", help="First result rows")
    raw_inspect.add_argument("--experiment", required=True)
    raw_inspect.add_argument("--limit", type=int, default=20)
    raw_inspect.set_defaults(func=cmd_raw_inspect)

    expr = sub.add_parser("experiment", help="Combined raw/checkpoint status")
    expr_sub = expr.add_subparsers(dest="experiment_command", required=True)
    expr_status = expr_sub.add_parser("status", help="Experiment progress")
    expr_status.add_argument("--experiment", required=True)
    expr_status.set_defaults(func=cmd_experiment_status)

    filt = sub.add_parser("filter", help="Configurable candidate filtering")
    filt_sub = filt.add_subparsers(dest="filter_command", required=True)
    filter_run = filt_sub.add_parser("run", help="Evaluate all raw results under current thresholds")
    filter_run.add_argument("--experiment", required=True)
    filter_run.add_argument("--run-id")
    filter_run.add_argument("--limit", type=int)
    filter_run.set_defaults(func=cmd_filter_run)
    filter_show = filt_sub.add_parser("show", help="Show a filter run and rankings")
    filter_show.add_argument("--run-id", required=True)
    filter_show.add_argument("--limit", type=int, default=20)
    filter_show.set_defaults(func=cmd_filter_show)

    wfo = sub.add_parser("wfo", help="Rolling walk-forward validation")
    wfo_sub = wfo.add_subparsers(dest="wfo_command", required=True)
    wfo_run = wfo_sub.add_parser("run", help="Run folds on ingested results")
    wfo_run.add_argument("--experiment", required=True)
    wfo_run.add_argument("--filter-run", help="Restrict candidates to a filter run")
    wfo_run.add_argument("--run-id")
    wfo_run.set_defaults(func=cmd_wfo_run)

    report = sub.add_parser("report", help="Build CSV/JSON/Markdown and charts")
    report.add_argument("--experiment", required=True)
    report.add_argument("--filter-run")
    report.add_argument("--wfo-run")
    report.add_argument("--out-dir")
    report.add_argument("--top-n", type=int, default=10)
    report.set_defaults(func=cmd_report)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        paths = _project_paths(args)
        paths.ensure_dirs()
        level = getattr(logging, args.log_level.upper(), logging.INFO)
        configure_logging(paths.logs, level=level)
        return int(args.func(args, paths))
    except StrategyCombinatorError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        for detail in getattr(exc, "errors", []):
            print(f"  - {detail}", file=sys.stderr)
        return getattr(exc, "exit_code", EXIT_USAGE)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except Exception as exc:  # pragma: no cover - last-resort safety net
        logger.exception("unhandled CLI error")
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_FAILED
