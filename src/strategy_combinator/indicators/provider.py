"""Indicator resolution and per-worker caching."""

from __future__ import annotations

import json
from collections import OrderedDict
from typing import Any, Mapping

import numpy as np

from ..data.bars import BarData
from . import core


class IndicatorProvider:
    """Computes each unique indicator series once and reuses it across strategies."""

    def __init__(
        self,
        bars: BarData,
        max_entries: int = 128,
        max_bytes: int = 512 * 1024 * 1024,
    ) -> None:
        self.bars = bars
        self.max_entries = max(1, int(max_entries))
        self.max_bytes = max(1, int(max_bytes))
        self._cache: OrderedDict[str, Any] = OrderedDict()
        self._cache_bytes = 0
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _nbytes(value: Any) -> int:
        if isinstance(value, np.ndarray):
            return int(value.nbytes)
        if isinstance(value, tuple):
            return sum(v.nbytes for v in value if isinstance(v, np.ndarray))
        return 0

    def _cached(self, key: str, factory):
        if key in self._cache:
            self.hits += 1
            self._cache.move_to_end(key)
            return self._cache[key]
        self.misses += 1
        value = factory()
        size = self._nbytes(value)
        self._cache[key] = value
        self._cache_bytes += size
        while (
            len(self._cache) > self.max_entries
            or (self._cache_bytes > self.max_bytes and len(self._cache) > 1)
        ):
            _, evicted = self._cache.popitem(last=False)
            self._cache_bytes -= self._nbytes(evicted)
        return value

    def clear(self) -> None:
        self._cache.clear()
        self._cache_bytes = 0

    def rsi(self, period: int) -> np.ndarray:
        return self._cached(f"rsi:{period}", lambda: core.rsi(self.bars.close, period))

    def sma(self, period: int) -> np.ndarray:
        return self._cached(f"sma:{period}", lambda: core.sma(self.bars.close, period))

    def ema(self, period: int) -> np.ndarray:
        return self._cached(f"ema:{period}", lambda: core.ema(self.bars.close, period))

    def atr(self, period: int) -> np.ndarray:
        return self._cached(
            f"atr:{period}",
            lambda: core.atr(self.bars.high, self.bars.low, self.bars.close, period),
        )

    def macd(self, fast: int, slow: int, signal: int) -> tuple[np.ndarray, ...]:
        key = f"macd:{fast}:{slow}:{signal}"
        return self._cached(
            key, lambda: core.macd(self.bars.close, fast, slow, signal)
        )

    def bollinger(self, period: int, std_dev: float) -> tuple[np.ndarray, ...]:
        key = f"bb:{period}:{std_dev}"
        return self._cached(
            key, lambda: core.bollinger(self.bars.close, period, std_dev)
        )

    def clear(self) -> None:
        self._cache.clear()


def _ordered_indicator_specs(template: Any, params: Mapping[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Map template parameter keys to concrete indicator requests."""
    specs: list[tuple[str, dict[str, Any]]] = []
    if "rsi_period" in params:
        specs.append(("rsi", {"period": int(params["rsi_period"])}))
    if "sma_period" in params:
        specs.append(("sma", {"period": int(params["sma_period"])}))
    if "sma_fast" in params:
        specs.append(("sma_fast", {"period": int(params["sma_fast"])}))
    if "sma_slow" in params:
        specs.append(("sma_slow", {"period": int(params["sma_slow"])}))
    if "ema_period" in params:
        specs.append(("ema", {"period": int(params["ema_period"])}))
    if "ema_fast" in params:
        specs.append(("ema_fast", {"period": int(params["ema_fast"])}))
    if "ema_slow" in params:
        specs.append(("ema_slow", {"period": int(params["ema_slow"])}))
    if "macd" in params:
        specs.append(("macd", dict(params["macd"])))
    if "bollinger" in params:
        specs.append(("bollinger", dict(params["bollinger"])))
    if "atr_period" in params:
        specs.append(("atr", {"period": int(params["atr_period"])}))
    return specs


def build_strategy_series(
    bars: BarData,
    template: Any,
    params: Mapping[str, Any],
    provider: IndicatorProvider,
) -> dict[str, Any]:
    """Return named arrays available to the rule evaluator for one strategy."""
    series: dict[str, Any] = {
        "open": bars.open,
        "high": bars.high,
        "low": bars.low,
        "close": bars.close,
        "volume": bars.volume,
        "bar_index": np.arange(len(bars), dtype=np.float64),
        # Risk exits are handled by the simulator, not by rule expressions.
        "stop_loss": 0.0,
        "take_profit": 0.0,
    }
    specs = _ordered_indicator_specs(template, params)
    for name, spec in specs:
        if name == "rsi":
            series["rsi"] = provider.rsi(spec["period"])
        elif name == "sma":
            series["sma"] = provider.sma(spec["period"])
        elif name == "sma_fast":
            series["sma_fast"] = provider.sma(spec["period"])
        elif name == "sma_slow":
            series["sma_slow"] = provider.sma(spec["period"])
        elif name == "ema":
            series["ema"] = provider.ema(spec["period"])
        elif name == "ema_fast":
            series["ema_fast"] = provider.ema(spec["period"])
        elif name == "ema_slow":
            series["ema_slow"] = provider.ema(spec["period"])
        elif name == "atr":
            series["atr"] = provider.atr(spec["period"])
        elif name == "macd":
            line, signal, hist = provider.macd(
                int(spec["fast"]), int(spec["slow"]), int(spec["signal"])
            )
            series["macd_line"] = line
            series["macd_signal"] = signal
            series["macd_hist"] = hist
        elif name == "bollinger":
            upper, middle, lower = provider.bollinger(
                int(spec["period"]), float(spec["std_dev"])
            )
            series["upper_band"] = upper
            series["middle_band"] = middle
            series["lower_band"] = lower
    return series


def series_fingerprint(params: Mapping[str, Any]) -> str:
    return json.dumps(params, sort_keys=True, separators=(",", ":"), default=str)
