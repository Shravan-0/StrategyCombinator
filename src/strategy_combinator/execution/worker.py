"""Provider-independent batch worker: immutable Parquet parts + checkpoints."""

from __future__ import annotations

import json
import os
import socket
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from ..backtesting import Backtester
from ..checkpointing import Checkpoint, CheckpointPart, CheckpointStore
from ..config import AppConfig
from ..data.bars import BarData
from ..data.schema import file_sha256_generic
from ..errors import BatchRangeError, CheckpointError, DataError
from ..indicators import IndicatorProvider
from ..log import get_logger
from ..models import BatchSpec, iso_utc
from ..strategy_generator import SearchSpace, canonical_json
from ..version import ENGINE_VERSION
from .archives import (
    MONTHLY_SCHEMA,
    RESULT_SCHEMA,
    combine_parquet,
    monthly_rows_for_result,
    parquet_row_count,
    result_to_row,
    verify_manifest_files,
    write_parquet_atomic,
)

logger = get_logger("execution.worker")


def default_worker_id() -> str:
    return f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:8]}"


@dataclass(frozen=True)
class BatchRunReport:
    experiment_id: str
    batch_id: str
    status: str
    result_rows: int
    monthly_rows: int
    completed_count: int
    failed_count: int
    manifest_path: str
    resumed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "batch_id": self.batch_id,
            "status": self.status,
            "result_rows": self.result_rows,
            "monthly_rows": self.monthly_rows,
            "completed_count": self.completed_count,
            "failed_count": self.failed_count,
            "manifest_path": self.manifest_path,
            "resumed": self.resumed,
        }


class BatchWorker:
    def __init__(
        self,
        config: AppConfig,
        bars: BarData,
        search_space: SearchSpace,
        experiment_id: str,
        *,
        worker_id: str | None = None,
        archive_root: str | Path | None = None,
        checkpoint_dir: str | Path | None = None,
    ) -> None:
        if not experiment_id:
            raise BatchRangeError("experiment_id is required")
        self.config = config
        self.bars = bars
        self.search_space = search_space
        self.experiment_id = experiment_id
        self.worker_id = worker_id or config.execution.workers.worker_id or default_worker_id()
        self.archive_root = Path(archive_root or config.execution.output.batch_dir)
        self.store = CheckpointStore(checkpoint_dir or config.execution.checkpointing.dir)
        self.provider = IndicatorProvider(bars)
        self.backtester = Backtester(bars, config, self.provider)

    def _paths(self, batch: BatchSpec) -> tuple[Path, Path, Path]:
        directory = self.archive_root / self.experiment_id / batch.batch_id
        return directory, directory / "results.parquet", directory / "monthly.parquet"

    def run(self, batch: BatchSpec, resume: bool = True) -> BatchRunReport:
        batch.validate(self.search_space.count())
        if batch.search_space_version != self.search_space.version:
            raise BatchRangeError("batch search-space version does not match generator")
        if self.config.execution.safety.refuse_full_run_locally:
            if batch.count > self.config.execution.safety.max_local_combinations:
                raise BatchRangeError(
                    f"batch size {batch.count} exceeds local safety limit "
                    f"{self.config.execution.safety.max_local_combinations}"
                )

        directory, results_path, monthly_path = self._paths(batch)
        manifest_path = directory / "manifest.json"
        directory.mkdir(parents=True, exist_ok=True)

        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            try:
                counts = verify_manifest_files(manifest)
            except DataError:
                counts = None
            if counts is not None and manifest.get("status") == "COMPLETED":
                self._mark_complete_checkpoint(batch, manifest, results_path, monthly_path)
                return BatchRunReport(
                    experiment_id=self.experiment_id,
                    batch_id=batch.batch_id,
                    status="COMPLETED",
                    result_rows=counts["result_rows"],
                    monthly_rows=counts["monthly_rows"],
                    completed_count=int(manifest["completed_count"]),
                    failed_count=int(manifest["failed_count"]),
                    manifest_path=str(manifest_path),
                    resumed=True,
                )

        checkpoint = self.store.load(self.experiment_id, batch.batch_id) if resume else None
        if checkpoint is not None:
            self._validate_checkpoint(checkpoint, batch)
            if checkpoint.status == "COMPLETED" and manifest_path.is_file():
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                counts = verify_manifest_files(manifest)
                return BatchRunReport(
                    experiment_id=self.experiment_id,
                    batch_id=batch.batch_id,
                    status="COMPLETED",
                    result_rows=counts["result_rows"],
                    monthly_rows=counts["monthly_rows"],
                    completed_count=checkpoint.completed_count,
                    failed_count=checkpoint.failed_count,
                    manifest_path=str(manifest_path),
                    resumed=True,
                )
            self._validate_parts(checkpoint)
        else:
            checkpoint = Checkpoint(
                experiment_id=self.experiment_id,
                batch_id=batch.batch_id,
                search_space_version=batch.search_space_version,
                dataset_version=self.bars.dataset_version,
                engine_version=ENGINE_VERSION,
                start_index=batch.start_index,
                end_index=batch.end_index,
                last_completed_index=batch.start_index - 1,
                completed_count=0,
                failed_count=0,
                status="RUNNING",
                parts=[],
                worker_id=self.worker_id,
                config_hash=self.config.config_hash,
            )

        resumed = checkpoint.completed_count + checkpoint.failed_count > 0
        chunk_limit = max(1, self.config.execution.checkpointing.every_combinations)
        logger.info(
            "worker %s: %s [%s, %s) from index %s",
            self.worker_id,
            batch.batch_id,
            batch.start_index,
            batch.end_index,
            checkpoint.next_index,
        )

        cursor = checkpoint.next_index
        while cursor < batch.end_index:
            stop = min(batch.end_index, cursor + chunk_limit)
            result_rows: list[dict[str, Any]] = []
            monthly_rows: list[dict[str, Any]] = []
            completed = failed = 0
            for index in range(cursor, stop):
                strategy = self.search_space.config_at(index)
                result = self.backtester.run(strategy)
                if result.status == "COMPLETED":
                    completed += 1
                else:
                    failed += 1
                result_rows.append(
                    result_to_row(
                        result,
                        strategy,
                        experiment_id=self.experiment_id,
                        batch_id=batch.batch_id,
                        search_space_version=batch.search_space_version,
                        dataset_version=self.bars.dataset_version,
                        engine_version=ENGINE_VERSION,
                    )
                )
                monthly_rows.extend(
                    monthly_rows_for_result(
                        result,
                        experiment_id=self.experiment_id,
                        batch_id=batch.batch_id,
                    )
                )

            sequence = len(checkpoint.parts)
            parts_dir = directory / "parts"
            results_part = parts_dir / f"results-{sequence:06d}.parquet"
            monthly_part = parts_dir / f"monthly-{sequence:06d}.parquet"
            write_parquet_atomic(
                results_part,
                result_rows,
                RESULT_SCHEMA,
                compression=self.config.execution.output.compression,
                row_group_size=self.config.execution.output.row_group_size,
            )
            write_parquet_atomic(
                monthly_part,
                monthly_rows,
                MONTHLY_SCHEMA,
                compression=self.config.execution.output.compression,
                row_group_size=self.config.execution.output.row_group_size,
            )
            checkpoint.parts.append(
                CheckpointPart(
                    sequence=sequence,
                    results_path=str(results_part),
                    monthly_path=str(monthly_part),
                    results_sha256=file_sha256_generic(results_part),
                    monthly_sha256=file_sha256_generic(monthly_part),
                    rows=len(result_rows),
                    monthly_rows=len(monthly_rows),
                    first_index=cursor,
                    last_index=stop - 1,
                )
            )
            checkpoint.last_completed_index = stop - 1
            checkpoint.completed_count += completed
            checkpoint.failed_count += failed
            checkpoint.status = "RUNNING"
            self.store.save(checkpoint)
            logger.info(
                "worker %s: checkpoint %s at %s (%s ok, %s failed)",
                self.worker_id,
                batch.batch_id,
                stop - 1,
                completed,
                failed,
            )
            cursor = stop

        manifest = self._finalize(batch, checkpoint, directory, results_path, monthly_path)
        return BatchRunReport(
            experiment_id=self.experiment_id,
            batch_id=batch.batch_id,
            status="COMPLETED",
            result_rows=int(manifest["result_rows"]),
            monthly_rows=int(manifest["monthly_rows"]),
            completed_count=int(manifest["completed_count"]),
            failed_count=int(manifest["failed_count"]),
            manifest_path=str(manifest_path),
            resumed=resumed,
        )

    def _validate_checkpoint(self, checkpoint: Checkpoint, batch: BatchSpec) -> None:
        expected = (
            checkpoint.search_space_version,
            checkpoint.dataset_version,
            checkpoint.start_index,
            checkpoint.end_index,
        )
        actual = (
            self.search_space.version,
            self.bars.dataset_version,
            batch.start_index,
            batch.end_index,
        )
        if expected != actual:
            raise CheckpointError(
                f"checkpoint identity mismatch: checkpoint={expected} requested={actual}"
            )
        if checkpoint.config_hash and checkpoint.config_hash != self.config.config_hash:
            raise CheckpointError("checkpoint config hash does not match current configuration")

    def _validate_parts(self, checkpoint: Checkpoint) -> None:
        previous_index = checkpoint.start_index - 1
        for part in checkpoint.parts:
            results_path = Path(part.results_path)
            monthly_path = Path(part.monthly_path)
            if not results_path.is_file() or not monthly_path.is_file():
                raise CheckpointError(f"checkpoint part is missing: {results_path}")
            if file_sha256_generic(results_path) != part.results_sha256:
                raise CheckpointError(f"checkpoint part checksum mismatch: {results_path}")
            if file_sha256_generic(monthly_path) != part.monthly_sha256:
                raise CheckpointError(f"checkpoint part checksum mismatch: {monthly_path}")
            if part.first_index != previous_index + 1:
                raise CheckpointError("checkpoint parts are not contiguous")
            previous_index = part.last_index

    def _finalize(
        self,
        batch: BatchSpec,
        checkpoint: Checkpoint,
        directory: Path,
        results_path: Path,
        monthly_path: Path,
    ) -> dict[str, Any]:
        if not checkpoint.parts:
            raise CheckpointError("cannot finalize a batch without parts")
        combine_parquet(
            [part.results_path for part in checkpoint.parts],
            results_path,
            RESULT_SCHEMA,
            compression=self.config.execution.output.compression,
        )
        combine_parquet(
            [part.monthly_path for part in checkpoint.parts],
            monthly_path,
            MONTHLY_SCHEMA,
            compression=self.config.execution.output.compression,
        )
        results_rows = parquet_row_count(results_path)
        monthly_rows = parquet_row_count(monthly_path)
        expected = batch.count
        if results_rows != expected:
            raise DataError(
                f"finalized result rows {results_rows} != batch size {expected}"
            )
        if results_rows != checkpoint.completed_count + checkpoint.failed_count:
            raise DataError("finalized rows do not match checkpoint counters")
        results_sha = file_sha256_generic(results_path)
        monthly_sha = file_sha256_generic(monthly_path)
        manifest = {
            "manifest_version": 1,
            "experiment_id": self.experiment_id,
            "batch_id": batch.batch_id,
            "status": "COMPLETED",
            "search_space_version": batch.search_space_version,
            "dataset_version": self.bars.dataset_version,
            "engine_version": ENGINE_VERSION,
            "config_hash": self.config.config_hash,
            "config_version": self.config.config_version,
            "start_index": batch.start_index,
            "end_index": batch.end_index,
            "result_rows": results_rows,
            "monthly_rows": monthly_rows,
            "completed_count": checkpoint.completed_count,
            "failed_count": checkpoint.failed_count,
            "worker_id": self.worker_id,
            "results_path": str(results_path),
            "monthly_path": str(monthly_path),
            "results_sha256": results_sha,
            "monthly_sha256": monthly_sha,
            "finished_utc": iso_utc(),
            "metadata_json": canonical_json(
                {
                    "symbol": self.bars.symbol,
                    "timeframe": self.bars.timeframe,
                    "bars": len(self.bars),
                    "dataset_path": self.bars.path,
                    "sides": list(self.search_space.sides),
                }
            ),
        }
        manifest_tmp = directory / "manifest.json.tmp"
        manifest_tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(manifest_tmp, directory / "manifest.json")

        checkpoint.status = "COMPLETED"
        checkpoint.results_path = str(results_path)
        checkpoint.monthly_path = str(monthly_path)
        checkpoint.results_sha256 = results_sha
        checkpoint.monthly_sha256 = monthly_sha
        checkpoint.manifest_path = str(directory / "manifest.json")
        self.store.save(checkpoint)

        # Final archives are the immutable raw outputs; parts are no longer needed.
        for part in checkpoint.parts:
            for path in (part.results_path, part.monthly_path):
                try:
                    Path(path).unlink()
                except FileNotFoundError:
                    pass
        checkpoint.parts = []
        self.store.save(checkpoint)
        logger.info(
            "batch %s complete: %s result rows, %s monthly rows",
            batch.batch_id,
            f"{results_rows:,}",
            f"{monthly_rows:,}",
        )
        return manifest

    def _mark_complete_checkpoint(
        self,
        batch: BatchSpec,
        manifest: Mapping[str, Any],
        results_path: Path,
        monthly_path: Path,
    ) -> None:
        checkpoint = self.store.load(self.experiment_id, batch.batch_id)
        if checkpoint is None:
            checkpoint = Checkpoint(
                experiment_id=self.experiment_id,
                batch_id=batch.batch_id,
                search_space_version=batch.search_space_version,
                dataset_version=self.bars.dataset_version,
                engine_version=ENGINE_VERSION,
                start_index=batch.start_index,
                end_index=batch.end_index,
                last_completed_index=batch.end_index - 1,
                completed_count=0,
                failed_count=0,
                status="COMPLETED",
                parts=[],
                worker_id=self.worker_id,
                config_hash=self.config.config_hash,
            )
        checkpoint.status = "COMPLETED"
        checkpoint.last_completed_index = batch.end_index - 1
        checkpoint.completed_count = int(manifest["completed_count"])
        checkpoint.failed_count = int(manifest["failed_count"])
        checkpoint.results_path = str(results_path)
        checkpoint.monthly_path = str(monthly_path)
        checkpoint.results_sha256 = str(manifest["results_sha256"])
        checkpoint.monthly_sha256 = str(manifest["monthly_sha256"])
        checkpoint.manifest_path = str(results_path.parent / "manifest.json")
        self.store.save(checkpoint)
