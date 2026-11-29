"""Module boundaries. Implementations live in the corresponding packages."""

from __future__ import annotations

from typing import Any, Iterator, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np
import pandas as pd

from .models import BatchSpec, DataAuditReport, DatasetManifest


@runtime_checkable
class MarketDataSource(Protocol):
    """Read-only access to one versioned OHLCV dataset."""

    @property
    def manifest(self) -> DatasetManifest: ...

    def iter_bars(self, chunk_rows: int) -> Iterator[pd.DataFrame]: ...

    def bar_count(self) -> int: ...


@runtime_checkable
class DataAuditor(Protocol):
    def audit(self, path: Path) -> DataAuditReport: ...


@runtime_checkable
class CombinationSource(Protocol):
    """Deterministic, lazy strategy combination enumeration (Phase 2)."""

    @property
    def search_space_version(self) -> str: ...

    def count(self) -> int: ...

    def get(self, index: int) -> Mapping[str, Any]: ...

    def iter_range(self, start: int, end: int) -> Iterator[tuple[int, Mapping[str, Any]]]: ...


@runtime_checkable
class IndicatorProvider(Protocol):
    """Cached indicator computation shared across strategies (Phase 2)."""

    def compute(self, name: str, bars: pd.DataFrame, params: Mapping[str, Any]) -> np.ndarray: ...


@runtime_checkable
class SignalGenerator(Protocol):
    def generate(self, bars: pd.DataFrame, strategy: Mapping[str, Any]) -> np.ndarray: ...


@runtime_checkable
class BacktestEngine(Protocol):
    """Executes one frozen strategy configuration on one bar series."""

    def run(self, bars: pd.DataFrame, strategy: Mapping[str, Any]) -> Mapping[str, Any]: ...


@runtime_checkable
class ResultArchiveWriter(Protocol):
    """Writes immutable, checksummed Parquet batch files (Phase 3)."""

    def write(self, batch: BatchSpec, rows: Sequence[Mapping[str, Any]]) -> Path: ...


@runtime_checkable
class RawResultIngestor(Protocol):
    def ingest(self, batch_file: Path) -> int: ...


@runtime_checkable
class FilterEngine(Protocol):
    def evaluate(self, metrics: Mapping[str, Any]) -> Mapping[str, Any]: ...


@runtime_checkable
class WalkForwardEngine(Protocol):
    def run(self, experiment_id: str, candidates: Sequence[str]) -> Mapping[str, Any]: ...


@runtime_checkable
class CheckpointStore(Protocol):
    def save(self, payload: Mapping[str, Any]) -> Path: ...

    def load(self, experiment_id: str, batch_id: str) -> Mapping[str, Any] | None: ...
