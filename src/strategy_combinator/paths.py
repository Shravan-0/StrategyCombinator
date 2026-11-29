"""Project layout resolution and read-only market-data guard."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import BinaryIO, Iterator

from .errors import MarketDataGuardError

DEFAULT_MARKET_DATA_ROOT = Path(r"C:\MarketData")
_WRITE_MODES = set("wax+")


def is_under_market_root(
    path: str | Path, market_root: Path = DEFAULT_MARKET_DATA_ROOT
) -> bool:
    """Check containment using native or Windows path semantics."""
    candidate_text = str(path)
    root_text = str(market_root)

    candidate_windows = PureWindowsPath(candidate_text)
    root_windows = PureWindowsPath(root_text)

    if candidate_windows.is_absolute() or root_windows.is_absolute():
        # Do not mix Windows and POSIX absolute paths.
        if not candidate_windows.is_absolute() or not root_windows.is_absolute():
            return False

        candidate_parts = tuple(part.casefold() for part in candidate_windows.parts)
        root_parts = tuple(part.casefold() for part in root_windows.parts)

        return (
            len(candidate_parts) >= len(root_parts)
            and candidate_parts[:len(root_parts)] == root_parts
        )

    try:
        Path(path).expanduser().resolve().relative_to(
            Path(market_root).expanduser().resolve()
        )
        return True
    except ValueError:
        return False



def open_readonly(
    path: str | Path, market_root: Path = DEFAULT_MARKET_DATA_ROOT
) -> BinaryIO:
    """Open any file read-only; paths inside the market root get the strict guard."""
    resolved = Path(path).expanduser().resolve()
    if is_under_market_root(resolved, market_root):
        assert_market_readonly(resolved, market_root)
    if not resolved.is_file():
        raise MarketDataGuardError(f"File does not exist: {resolved}")
    return open(resolved, "rb")  # noqa: SIM115 - caller owns the handle


def find_project_root(start: Path | None = None) -> Path:
    """Locate the project root by walking up until config/data.yaml + src exist."""
    base = Path(start).resolve() if start else Path(__file__).resolve()
    candidates: Iterator[Path] = iter([base, *base.parents])
    for parent in candidates:
        if (parent / "config" / "data.yaml").is_file() and (
            parent / "src" / "strategy_combinator"
        ).is_dir():
            return parent
    env = os.environ.get("STRATEGYCOMBINATOR_ROOT")
    if env:
        root = Path(env).expanduser().resolve()
        if (root / "config" / "data.yaml").is_file():
            return root
    raise FileNotFoundError(
        "StrategyCombinator project root not found (expected config/data.yaml and src/)."
    )


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    config: Path
    src: Path
    data_audit: Path
    datasets: Path
    datasets_working: Path
    datasets_processed: Path
    results: Path
    results_raw_archives: Path
    results_filtered: Path
    results_monthly: Path
    results_walk_forward: Path
    results_final_candidates: Path
    databases: Path
    checkpoints: Path
    logs: Path
    scripts: Path
    tests: Path
    docs: Path
    notebooks: Path
    backtests: Path
    walk_forward: Path

    @classmethod
    def from_root(cls, root: Path | None = None) -> "ProjectPaths":
        r = Path(root).resolve() if root else find_project_root()
        return cls(
            root=r,
            config=r / "config",
            src=r / "src" / "strategy_combinator",
            data_audit=r / "data_audit",
            datasets=r / "datasets",
            datasets_working=r / "datasets" / "working",
            datasets_processed=r / "datasets" / "processed",
            results=r / "results",
            results_raw_archives=r / "results" / "raw_archives",
            results_filtered=r / "results" / "filtered",
            results_monthly=r / "results" / "monthly_performance",
            results_walk_forward=r / "results" / "walk_forward",
            results_final_candidates=r / "results" / "final_candidates",
            databases=r / "databases",
            checkpoints=r / "checkpoints",
            logs=r / "logs",
            scripts=r / "scripts",
            tests=r / "tests",
            docs=r / "docs",
            notebooks=r / "notebooks",
            backtests=r / "backtests",
            walk_forward=r / "walk_forward",
        )

    @property
    def writable_dirs(self) -> tuple[Path, ...]:
        return (
            self.data_audit,
            self.datasets_working,
            self.datasets_processed,
            self.results,
            self.databases,
            self.checkpoints,
            self.logs,
            self.backtests,
            self.walk_forward,
        )

    def ensure_dirs(self) -> None:
        for directory in self.writable_dirs:
            directory.mkdir(parents=True, exist_ok=True)

    def resolve(self, value: str | Path) -> Path:
        p = Path(value).expanduser()
        return p if p.is_absolute() else (self.root / p)


def assert_market_readonly(
    path: str | Path, market_root: Path = DEFAULT_MARKET_DATA_ROOT
) -> Path:
    """Return a resolved market-data path or raise if it escapes the read-only root."""
    resolved = Path(path).expanduser().resolve()
    root = Path(market_root).expanduser().resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise MarketDataGuardError(
            f"Refusing access outside market-data root {root}: {resolved}"
        ) from exc
    if not resolved.is_file():
        raise MarketDataGuardError(f"Market-data file does not exist: {resolved}")
    return resolved


def open_market_data(
    path: str | Path, mode: str = "rb", market_root: Path = DEFAULT_MARKET_DATA_ROOT
) -> BinaryIO:
    """Open a market-data file read-only; any write/append/update mode is rejected."""
    if set(mode) & _WRITE_MODES:
        raise MarketDataGuardError(
            f"MarketData is read-only; refused open(mode={mode!r}) for {path}"
        )
    resolved = assert_market_readonly(path, market_root)
    return open(resolved, mode)  # noqa: SIM115 - caller owns the handle
