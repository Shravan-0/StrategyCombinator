"""Dataset loading into BarData for backtesting."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..errors import DataError
from ..paths import open_readonly
from ..version import dataset_version_from_sha256
from .bars import BarData, build_bar_data
from .schema import CANONICAL_COLUMNS, iter_csv_chunks, sha256_file


def load_bars(
    path: str | Path,
    *,
    timeframe: str = "1m",
    symbol: str = "BTCUSD",
    fmt: str = "csv",
    timestamp_format: str = "epoch_seconds",
    chunk_rows: int = 2_000_000,
    dataset_version: str | None = None,
    columns: tuple[str, ...] = CANONICAL_COLUMNS,
) -> BarData:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise DataError(f"dataset not found: {resolved}")

    if fmt == "csv":
        chunks = [
            chunk
            for chunk in iter_csv_chunks(
                resolved,
                columns=columns,
                chunk_rows=chunk_rows,
                timestamp_format=timestamp_format,
            )
        ]
        if not chunks:
            raise DataError(f"dataset has no rows: {resolved}")
        frame = chunks[0] if len(chunks) == 1 else pd.concat(chunks, ignore_index=True)
    elif fmt == "parquet":
        frame = pd.read_parquet(resolved, columns=list(columns))
    else:
        raise DataError(f"unsupported dataset format: {fmt}")

    sha = sha256_file(resolved)
    version = dataset_version or dataset_version_from_sha256(sha, len(frame))
    return build_bar_data(
        frame,
        timeframe=timeframe,
        symbol=symbol,
        dataset_version=version,
        path=str(resolved),
    )


def dataset_checksum(path: str | Path) -> str:
    with open_readonly(path) as handle:
        import hashlib

        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()
