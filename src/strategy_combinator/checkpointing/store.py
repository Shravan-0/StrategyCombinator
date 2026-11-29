"""Atomic checkpoint persistence for interrupted batches."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from ..errors import CheckpointError
from ..models import iso_utc
from ..version import ENGINE_VERSION


@dataclass(frozen=True)
class CheckpointPart:
    sequence: int
    results_path: str
    monthly_path: str
    results_sha256: str
    monthly_sha256: str
    rows: int
    monthly_rows: int
    first_index: int
    last_index: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "results_path": self.results_path,
            "monthly_path": self.monthly_path,
            "results_sha256": self.results_sha256,
            "monthly_sha256": self.monthly_sha256,
            "rows": self.rows,
            "monthly_rows": self.monthly_rows,
            "first_index": self.first_index,
            "last_index": self.last_index,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CheckpointPart":
        return cls(**payload)


@dataclass
class Checkpoint:
    experiment_id: str
    batch_id: str
    search_space_version: str
    dataset_version: str
    engine_version: str
    start_index: int
    end_index: int
    last_completed_index: int
    completed_count: int
    failed_count: int
    status: str
    parts: list[CheckpointPart] = field(default_factory=list)
    worker_id: str = ""
    updated_utc: str = field(default_factory=iso_utc)
    results_path: str | None = None
    monthly_path: str | None = None
    results_sha256: str | None = None
    monthly_sha256: str | None = None
    manifest_path: str | None = None
    config_hash: str = ""

    @property
    def next_index(self) -> int:
        return self.last_completed_index + 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "batch_id": self.batch_id,
            "search_space_version": self.search_space_version,
            "dataset_version": self.dataset_version,
            "engine_version": self.engine_version,
            "start_index": self.start_index,
            "end_index": self.end_index,
            "last_completed_index": self.last_completed_index,
            "completed_count": self.completed_count,
            "failed_count": self.failed_count,
            "status": self.status,
            "parts": [part.to_dict() for part in self.parts],
            "worker_id": self.worker_id,
            "updated_utc": self.updated_utc,
            "results_path": self.results_path,
            "monthly_path": self.monthly_path,
            "results_sha256": self.results_sha256,
            "monthly_sha256": self.monthly_sha256,
            "manifest_path": self.manifest_path,
            "config_hash": self.config_hash,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Checkpoint":
        data = dict(payload)
        data["parts"] = [CheckpointPart.from_dict(part) for part in data.get("parts", [])]
        return cls(**data)


class CheckpointStore:
    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def path(self, experiment_id: str, batch_id: str) -> Path:
        return self.directory / experiment_id / f"{batch_id}.json"

    def load(self, experiment_id: str, batch_id: str) -> Checkpoint | None:
        path = self.path(experiment_id, batch_id)
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            return Checkpoint.from_dict(payload)
        except Exception as exc:
            raise CheckpointError(f"invalid checkpoint {path}: {exc}") from exc

    def save(self, checkpoint: Checkpoint) -> Path:
        path = self.path(checkpoint.experiment_id, checkpoint.batch_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.updated_utc = iso_utc()
        checkpoint.engine_version = checkpoint.engine_version or ENGINE_VERSION
        tmp = path.with_suffix(".json.tmp")
        payload = json.dumps(checkpoint.to_dict(), indent=2, sort_keys=True)
        with tmp.open("w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        return path

    def delete(self, experiment_id: str, batch_id: str) -> None:
        path = self.path(experiment_id, batch_id)
        if path.exists():
            path.unlink()

    def list_for_experiment(self, experiment_id: str) -> list[Checkpoint]:
        directory = self.directory / experiment_id
        if not directory.is_dir():
            return []
        checkpoints = []
        for path in sorted(directory.glob("*.json")):
            try:
                checkpoints.append(Checkpoint.from_dict(json.loads(path.read_text(encoding="utf-8"))))
            except Exception:
                continue
        return checkpoints
