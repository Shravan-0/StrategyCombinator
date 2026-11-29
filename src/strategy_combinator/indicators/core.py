"""Vectorized indicator calculations with optional Numba acceleration."""

from __future__ import annotations

import numpy as np

try:  # optional accelerator; pure NumPy fallbacks keep the engine portable
    from numba import njit

    NUMBA_AVAILABLE = True
except Exception:  # pragma: no cover - exercised only without numba
    NUMBA_AVAILABLE = False

    def njit(*args, **kwargs):  # type: ignore[no-redef]
        if args and callable(args[0]):
            return args[0]

        def wrapper(func):
            return func

        return wrapper


def _as_float(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("indicator input must be one-dimensional")
    return arr


def sma(values: np.ndarray, period: int) -> np.ndarray:
    arr = _as_float(values)
    n = arr.size
    out = np.full(n, np.nan, dtype=np.float64)
    if period <= 0:
        raise ValueError("period must be > 0")
    if n < period:
        return out
    csum = np.cumsum(arr)
    out[period - 1] = csum[period - 1] / period
    if n > period:
        out[period:] = (csum[period:] - csum[:-period]) / period
    return out


def rolling_std(values: np.ndarray, period: int, ddof: int = 0) -> np.ndarray:
    arr = _as_float(values)
    n = arr.size
    out = np.full(n, np.nan, dtype=np.float64)
    if period <= 0:
        raise ValueError("period must be > 0")
    if n < period:
        return out
    csum = np.cumsum(arr)
    csum2 = np.cumsum(arr * arr)
    total = csum[period - 1 :]
    total2 = csum2[period - 1 :]
    if period < n:
        total = np.concatenate(([csum[period - 1]], csum[period:] - csum[:-period]))
        total2 = np.concatenate(([csum2[period - 1]], csum2[period:] - csum2[:-period]))
    mean = total / period
    variance = np.maximum(total2 / period - mean * mean, 0.0)
    if ddof:
        variance = variance * period / (period - ddof)
    out[period - 1 :] = np.sqrt(variance)
    return out


@njit(cache=True)
def _ema_loop(values: np.ndarray, period: int) -> np.ndarray:
    n = values.size
    out = np.full(n, np.nan)
    if period <= 0 or n < period:
        return out
    alpha = 2.0 / (period + 1.0)
    seed = 0.0
    for i in range(period):
        seed += values[i]
    prev = seed / period
    out[period - 1] = prev
    for i in range(period, n):
        prev = values[i] * alpha + prev * (1.0 - alpha)
        out[i] = prev
    return out


def ema(values: np.ndarray, period: int) -> np.ndarray:
    arr = _as_float(values)
    if period <= 0:
        raise ValueError("period must be > 0")
    return _ema_loop(arr, int(period))


@njit(cache=True)
def _rsi_loop(values: np.ndarray, period: int) -> np.ndarray:
    n = values.size
    out = np.full(n, np.nan)
    if period <= 0 or n <= period:
        return out
    gain = 0.0
    loss = 0.0
    for i in range(1, period + 1):
        diff = values[i] - values[i - 1]
        if diff >= 0:
            gain += diff
        else:
            loss -= diff
    avg_gain = gain / period
    avg_loss = loss / period
    if avg_loss == 0.0:
        out[period] = 100.0 if avg_gain > 0 else 50.0
    else:
        out[period] = 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    for i in range(period + 1, n):
        diff = values[i] - values[i - 1]
        up = diff if diff > 0 else 0.0
        down = -diff if diff < 0 else 0.0
        avg_gain = (avg_gain * (period - 1) + up) / period
        avg_loss = (avg_loss * (period - 1) + down) / period
        if avg_loss == 0.0:
            out[i] = 100.0 if avg_gain > 0 else 50.0
        else:
            out[i] = 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    return out


def rsi(values: np.ndarray, period: int = 14) -> np.ndarray:
    arr = _as_float(values)
    if period <= 0:
        raise ValueError("period must be > 0")
    return _rsi_loop(arr, int(period))


@njit(cache=True)
def _atr_loop(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> np.ndarray:
    n = high.size
    out = np.full(n, np.nan)
    if period <= 0 or n < period:
        return out
    tr = np.empty(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        a = high[i] - low[i]
        b = abs(high[i] - close[i - 1])
        c = abs(low[i] - close[i - 1])
        tr[i] = max(a, max(b, c))
    seed = 0.0
    for i in range(period):
        seed += tr[i]
    prev = seed / period
    out[period - 1] = prev
    for i in range(period, n):
        prev = (prev * (period - 1) + tr[i]) / period
        out[i] = prev
    return out


def atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    if period <= 0:
        raise ValueError("period must be > 0")
    return _atr_loop(_as_float(high), _as_float(low), _as_float(close), int(period))


def macd(
    values: np.ndarray,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not (0 < fast < slow):
        raise ValueError("macd requires 0 < fast < slow")
    arr = _as_float(values)
    fast_ema = ema(arr, fast)
    slow_ema = ema(arr, slow)
    line = fast_ema - slow_ema
    signal_line = np.full(arr.size, np.nan)
    valid = np.flatnonzero(np.isfinite(line))
    if valid.size >= signal:
        start = int(valid[0])
        computed = ema(line[start:], signal)
        signal_line[start:] = computed
    hist = line - signal_line
    return line, signal_line, hist


def bollinger(
    values: np.ndarray,
    period: int = 20,
    std_dev: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    middle = sma(values, period)
    std = rolling_std(values, period)
    upper = middle + std_dev * std
    lower = middle - std_dev * std
    return upper, middle, lower
