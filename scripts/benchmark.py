#!/usr/bin/env python
"""Small controlled benchmarks. Never runs a full search."""

from __future__ import annotations

import json
import statistics
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np

from strategy_combinator.backtesting import Backtester
from strategy_combinator.config import TemplateSpec, load_config
from strategy_combinator.data.fixtures import generate_ohlcv, write_fixture_csv
from strategy_combinator.data.loader import load_bars
from strategy_combinator.indicators import IndicatorProvider, NUMBA_AVAILABLE, rsi
from strategy_combinator.strategy_generator import build_search_space


def python_rsi(values: np.ndarray, period: int = 14) -> np.ndarray:
    out = np.full(values.size, np.nan)
    if values.size <= period:
        return out
    gains = np.diff(values)
    avg_gain = float(np.mean(np.clip(gains[:period], 0, None)))
    avg_loss = float(np.mean(np.clip(-gains[:period], 0, None)))
    for i in range(period, values.size):
        diff = values[i] - values[i - 1]
        avg_gain = (avg_gain * (period - 1) + max(diff, 0.0)) / period
        avg_loss = (avg_loss * (period - 1) + max(-diff, 0.0)) / period
        out[i] = 100.0 if avg_loss == 0 else 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    return out


def main() -> int:
    rows = 200_000
    configs = 10
    config = load_config(project_root=ROOT)
    destination = ROOT / "results" / "benchmarks"
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        csv = Path(tmp) / "benchmark.csv"
        write_fixture_csv(csv, generate_ohlcv(rows=rows, seed=5, volatility=0.01))
        bars = load_bars(csv, timeframe="1m", symbol="BTCUSD")
        values = bars.close

        rsi(values[:1000], 14)
        started = time.perf_counter()
        for _ in range(5):
            rsi(values, 14)
        numba_seconds = (time.perf_counter() - started) / 5
        started = time.perf_counter()
        python_rsi(values[:20_000], 14)
        python_projected = (time.perf_counter() - started) * (values.size / 20_000)

        space = build_search_space(config)
        provider = IndicatorProvider(bars)
        backtester = Backtester(bars, config, provider)
        elapsed = []
        for index in range(min(configs, space.count())):
            start = time.perf_counter()
            result = backtester.run(space.config_at(index))
            elapsed.append(time.perf_counter() - start)
            assert result.status in {"COMPLETED", "FAILED"}
        mean_seconds = statistics.mean(elapsed)
        total_bars = rows * len(elapsed)

        probe_template = TemplateSpec(
            id="scale_probe",
            family="multi_indicator",
            indicators=("rsi",),
            entry="close > 1",
            exit="close < 1",
            params={f"p{i}": tuple(range(10)) for i in range(9)},
        )
        probe_space = replace(
            config.search_space,
            templates=(probe_template,),
            constraints=(),
            generator=replace(
                config.search_space.generator,
                max_combinations=1_000_000_000,
            ),
        )
        scaled = build_search_space(replace(config, search_space=probe_space))
        rng = np.random.default_rng(1)
        indices = rng.integers(0, scaled.count(), size=20_000)
        start = time.perf_counter()
        for index in indices:
            scaled.config_at(int(index))
        lookup_seconds = time.perf_counter() - start

        report = {
            "rows": rows,
            "numba_available": NUMBA_AVAILABLE,
            "rsi_numba_seconds": numba_seconds,
            "rsi_python_projected_seconds": python_projected,
            "rsi_speedup_vs_python": python_projected / numba_seconds,
            "backtest_configs": len(elapsed),
            "backtest_mean_seconds": mean_seconds,
            "backtest_configs_per_second": 1.0 / mean_seconds,
            "backtest_bars_per_second": total_bars / sum(elapsed),
            "search_space_scale_probe": scaled.count(),
            "generator_index_lookups": len(indices),
            "generator_lookup_seconds": lookup_seconds,
            "generator_lookups_per_second": len(indices) / lookup_seconds,
        }
        path = destination / f"benchmark_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        print(f"written: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
