from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from strategy_combinator.data.bars import build_bar_data
from strategy_combinator.data.fixtures import generate_ohlcv
from strategy_combinator.indicators import (
    IndicatorProvider,
    atr,
    bollinger,
    ema,
    macd,
    rolling_std,
    rsi,
    sma,
)
from strategy_combinator.indicators.provider import build_strategy_series


def reference_rsi(values, period):
    values = np.asarray(values, dtype=float)
    out = np.full(values.size, np.nan)
    if values.size <= period:
        return out
    gains = np.diff(values)
    avg_gain = np.mean(np.clip(gains[:period], 0, None))
    avg_loss = np.mean(np.clip(-gains[:period], 0, None))
    out[period] = 100.0 if avg_loss == 0 else 100 - 100 / (1 + avg_gain / avg_loss)
    for i in range(period + 1, values.size):
        diff = values[i] - values[i - 1]
        avg_gain = (avg_gain * (period - 1) + max(diff, 0)) / period
        avg_loss = (avg_loss * (period - 1) + max(-diff, 0)) / period
        out[i] = 100.0 if avg_loss == 0 else 100 - 100 / (1 + avg_gain / avg_loss)
    return out


def test_sma_matches_pandas():
    values = np.arange(1, 20, dtype=float)
    np.testing.assert_allclose(
        sma(values, 5), pd.Series(values).rolling(5).mean().to_numpy(), equal_nan=True
    )


def test_sma_warmup_nan_count():
    out = sma(np.arange(20, dtype=float), 5)
    assert np.isnan(out[:4]).all()
    assert np.isfinite(out[4:]).all()


def test_ema_seeded_with_sma():
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    out = ema(values, 3)
    assert np.isnan(out[:2]).all()
    assert out[2] == pytest.approx(2.0)
    assert out[3] == pytest.approx(3.0)
    assert out[4] == pytest.approx(4.0)


def test_rsi_reference_and_warmup():
    rng = np.random.default_rng(3)
    values = 100 + np.cumsum(rng.normal(0, 1, 200))
    out = rsi(values, 14)
    ref = reference_rsi(values, 14)
    np.testing.assert_allclose(out, ref, equal_nan=True, rtol=1e-12)
    assert np.isnan(out[:14]).all()
    assert np.isfinite(out[14:]).all()


def test_rsi_all_gains_is_100():
    out = rsi(np.arange(1, 40, dtype=float), 14)
    assert np.allclose(out[14:], 100.0)


def test_atr_reference():
    high = np.array([10.0, 12.0, 11.0, 15.0, 14.0, 16.0])
    low = np.array([8.0, 9.0, 10.0, 12.0, 13.0, 14.0])
    close = np.array([9.0, 11.0, 10.0, 14.0, 13.0, 15.0])
    tr = np.maximum(
        high - low,
        np.maximum(np.abs(high - np.r_[np.nan, close[:-1]]), np.abs(low - np.r_[np.nan, close[:-1]])),
    )
    tr[0] = high[0] - low[0]
    expected = np.full(high.size, np.nan)
    expected[2] = np.mean(tr[:3])
    for i in range(3, high.size):
        expected[i] = (expected[i - 1] * 2 + tr[i]) / 3
    np.testing.assert_allclose(atr(high, low, close, 3), expected, equal_nan=True)


def test_macd_relationship():
    values = np.cumsum(np.random.default_rng(5).normal(0, 1, 300)) + 100
    line, signal, hist = macd(values, 12, 26, 9)
    np.testing.assert_allclose(line, ema(values, 12) - ema(values, 26), equal_nan=True)
    np.testing.assert_allclose(hist, line - signal, equal_nan=True)
    assert np.isnan(line[:25]).all()
    assert np.isfinite(line[25:]).all()


def test_bollinger_constant_series():
    values = np.full(50, 10.0)
    upper, middle, lower = bollinger(values, 20, 2.0)
    assert np.allclose(upper[19:], 10.0)
    assert np.allclose(middle[19:], 10.0)
    assert np.allclose(lower[19:], 10.0)
    assert np.isnan(middle[:19]).all()


def test_rolling_std_matches_pandas():
    values = np.random.default_rng(6).normal(size=100)
    np.testing.assert_allclose(
        rolling_std(values, 10), pd.Series(values).rolling(10).std(ddof=0).to_numpy(), equal_nan=True
    )


def test_no_lookahead_for_truncated_series():
    values = np.cumsum(np.random.default_rng(7).normal(0, 1, 100)) + 100
    for func in (lambda x: sma(x, 10), lambda x: ema(x, 10), lambda x: rsi(x, 14)):
        full = func(values)
        cut = func(values[:60])
        np.testing.assert_allclose(full[:60], cut, equal_nan=True)


def bars_from_frame(frame):
    return build_bar_data(frame, timeframe="1m", symbol="BTCUSD", dataset_version="ds-test", path="synthetic")


def test_provider_cache_reuses_series():
    frame = generate_ohlcv(rows=100)
    bars = bars_from_frame(frame)
    provider = IndicatorProvider(bars)
    first = provider.sma(20)
    second = provider.sma(20)
    assert first is second
    assert provider.hits >= 1


def test_strategy_series_builds_template_aliases():
    frame = generate_ohlcv(rows=200)
    bars = bars_from_frame(frame)
    provider = IndicatorProvider(bars)
    series = build_strategy_series(
        bars,
        None,
        {
            "rsi_period": 14,
            "sma_period": 50,
            "macd": {"fast": 12, "slow": 26, "signal": 9},
            "bollinger": {"period": 20, "std_dev": 2.0},
            "atr_period": 14,
        },
        provider,
    )
    for name in ["rsi", "sma", "macd_line", "upper_band", "atr", "bar_index"]:
        assert name in series
