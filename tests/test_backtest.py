from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from strategy_combinator.backtesting import Backtester
from strategy_combinator.config import load_config
from strategy_combinator.data.bars import build_bar_data
from strategy_combinator.indicators import IndicatorProvider


def make_bars(rows, start="2020-01-01"):
    if isinstance(rows, pd.DataFrame):
        frame = rows.copy()
    else:
        start_epoch = int(pd.Timestamp(start, tz="UTC").timestamp())
        timestamps = start_epoch + np.arange(len(rows), dtype=np.int64) * 60
        frame = pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume"])
        frame.insert(0, "timestamp", timestamps)
    if np.asarray(frame["timestamp"]).max() < 10**11:
        frame = frame.copy()
        frame["timestamp"] = frame["timestamp"].astype("int64")
    return build_bar_data(
        frame, timeframe="1m", symbol="BTCUSD", dataset_version="ds-test", path="synthetic"
    )


def epoch_seconds(index):
    unit = getattr(index.dtype, "unit", "ns")
    divisor = {"s": 1, "ms": 10**3, "us": 10**6, "ns": 10**9}[unit]
    return index.astype("int64") // divisor


def base_config(config, **overrides):
    bt = config.backtest
    costs = replace(bt.costs, fee_bps_per_side=overrides.get("fee", 0.0), slippage_bps_per_side=overrides.get("slippage", 0.0))
    stop = replace(
        bt.risk.stop_loss,
        enabled=overrides.get("stop_enabled", False),
        mode=overrides.get("stop_mode", bt.risk.stop_loss.mode),
        percent=(overrides.get("stop_percent", 5.0),),
    )
    tp = replace(bt.risk.take_profit, enabled=overrides.get("tp_enabled", False), risk_reward=(overrides.get("tp_rr", 2.0),))
    risk = replace(bt.risk, stop_loss=stop, take_profit=tp)
    capital = replace(bt.capital, initial_capital=overrides.get("capital", 10000.0))
    sizing = replace(
        bt.position_sizing,
        fixed_fraction=overrides.get("fraction", 1.0),
        risk_per_trade=overrides.get("risk", 0.0),
    )
    return replace(config, backtest=replace(bt, costs=costs, risk=risk, capital=capital, position_sizing=sizing))


def strategy(entry, exit_, params=None, side="long", index=0):
    return {
        "strategy_id": f"SC-{index:09d}",
        "combination_index": index,
        "side": side,
        "entry": entry,
        "exit": exit_,
        "params": params or {},
    }


def simple_bars():
    return make_bars(
        [
            [100, 101, 99, 100, 10],
            [110, 111, 109, 110, 10],
            [120, 121, 119, 120, 10],
            [130, 131, 129, 130, 10],
            [140, 141, 139, 140, 10],
        ]
    )


def test_entry_fills_next_open_and_marks_final_close(config):
    backtester = Backtester(simple_bars(), base_config(config), IndicatorProvider(simple_bars()))
    result = backtester.run(strategy("bar_index == 0", "bar_index == 99"))
    assert result.status == "COMPLETED"
    assert len(result.trades) == 1
    trade = result.trades[0]
    assert trade.entry_index == 1
    assert trade.entry_price == pytest.approx(110.0)
    assert trade.exit_reason == "end_of_data"
    assert trade.exit_price == pytest.approx(140.0)
    assert trade.net_pnl > 0


def test_signal_exit_fills_next_open(config):
    backtester = Backtester(simple_bars(), base_config(config), IndicatorProvider(simple_bars()))
    result = backtester.run(strategy("bar_index == 0", "bar_index == 3"))
    trade = result.trades[0]
    assert trade.entry_index == 1
    assert trade.exit_index == 4
    assert trade.exit_price == pytest.approx(140.0)
    assert trade.exit_reason == "exit_signal"


def test_no_entry_on_last_bar(config):
    backtester = Backtester(simple_bars(), base_config(config), IndicatorProvider(simple_bars()))
    result = backtester.run(strategy("bar_index == 4", "bar_index == 99"))
    assert result.trades == ()


def test_fees_reduce_pnl(config):
    bars = simple_bars()
    free = Backtester(bars, base_config(config, fee=0.0), IndicatorProvider(bars))
    paid = Backtester(bars, base_config(config, fee=10.0), IndicatorProvider(bars))
    free_trade = free.run(strategy("bar_index == 0", "bar_index == 2")).trades[0]
    paid_trade = paid.run(strategy("bar_index == 0", "bar_index == 2")).trades[0]
    assert paid_trade.entry_price == free_trade.entry_price
    assert paid_trade.net_pnl < free_trade.net_pnl
    assert paid_trade.entry_fees > 0
    assert paid_trade.exit_fees > 0


def test_slippage_worsens_fills(config):
    bars = simple_bars()
    no_slip = Backtester(bars, base_config(config, slippage=0.0), IndicatorProvider(bars))
    slipped = Backtester(bars, base_config(config, slippage=10.0), IndicatorProvider(bars))
    a = no_slip.run(strategy("bar_index == 0", "bar_index == 2")).trades[0]
    b = slipped.run(strategy("bar_index == 0", "bar_index == 2")).trades[0]
    assert b.entry_price > a.entry_price
    assert b.exit_price < a.exit_price
    assert b.entry_slippage > 0


def test_stop_loss_exit(config):
    bars = make_bars(
        [
            [100, 101, 99, 100, 10],
            [100, 101, 99, 100, 10],
            [100, 101, 90, 92, 10],
            [92, 93, 91, 92, 10],
            [92, 93, 91, 92, 10],
        ]
    )
    backtester = Backtester(
        bars,
        base_config(config, stop_enabled=True, stop_mode="percent", stop_percent=5.0),
        IndicatorProvider(bars),
    )
    result = backtester.run(strategy("bar_index == 0", "bar_index == 99"))
    trade = result.trades[0]
    assert trade.exit_reason == "stop_loss"
    assert trade.exit_price == pytest.approx(95.0)
    assert trade.net_pnl < 0


def test_take_profit_exit(config):
    bars = make_bars(
        [
            [100, 101, 99, 100, 10],
            [100, 101, 99, 100, 10],
            [108, 111, 107, 110, 10],
            [110, 111, 109, 110, 10],
        ]
    )
    backtester = Backtester(
        bars,
        base_config(config, stop_enabled=True, stop_mode="percent", stop_percent=5.0, tp_enabled=True, tp_rr=2.0),
        IndicatorProvider(bars),
    )
    trade = backtester.run(strategy("bar_index == 0", "bar_index == 99")).trades[0]
    assert trade.exit_reason == "take_profit"
    assert trade.exit_price == pytest.approx(110.0)


def test_stop_and_target_same_bar_priority(config):
    bars = make_bars(
        [
            [100, 101, 99, 100, 10],
            [100, 101, 99, 100, 10],
            [100, 120, 80, 100, 10],
            [100, 101, 99, 100, 10],
        ]
    )
    stop_first = Backtester(
        bars,
        base_config(config, stop_enabled=True, stop_mode="percent", stop_percent=5.0, tp_enabled=True, tp_rr=2.0),
        IndicatorProvider(bars),
    )
    trade = stop_first.run(strategy("bar_index == 0", "bar_index == 99")).trades[0]
    assert trade.exit_reason == "stop_loss"

    bt = base_config(config, stop_enabled=True, stop_mode="percent", stop_percent=5.0, tp_enabled=True, tp_rr=2.0)
    engine = bt.backtest.engine
    bt = replace(bt, backtest=replace(bt.backtest, engine=replace(engine, intrabar_priority="take_profit_first")))
    tp_first = Backtester(bars, bt, IndicatorProvider(bars))
    trade = tp_first.run(strategy("bar_index == 0", "bar_index == 99")).trades[0]
    assert trade.exit_reason == "take_profit"


def test_monthly_rows_include_zero_trade_months(config):
    timestamps = pd.date_range("2020-01-30", periods=40, freq="D", tz="UTC")
    rows = []
    for i in range(40):
        price = 100.0 + i
        rows.append([price, price + 1, price - 1, price, 10])
    frame = pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume"])
    frame.insert(0, "timestamp", epoch_seconds(timestamps))
    bars = make_bars(frame)
    backtester = Backtester(bars, base_config(config), IndicatorProvider(bars))
    result = backtester.run(strategy("bar_index == 0", "bar_index == 5"))
    months = [row.month for row in result.monthly]
    assert months == ["2020-01", "2020-02", "2020-03"]
    assert len(result.monthly) == 3
    assert result.monthly[2].trade_count == 0
    assert result.monthly[1].monthly_return != 0


def test_mark_to_market_at_month_end(config):
    timestamps = pd.date_range("2020-01-30", periods=10, freq="D", tz="UTC")
    prices = [100, 100, 100, 150, 150, 150, 150, 150, 150, 150]
    frame = pd.DataFrame(
        {
            "timestamp": epoch_seconds(timestamps),
            "open": [100, 100, 100, 150, 150, 150, 150, 150, 150, 150],
            "high": [p + 1 for p in prices],
            "low": [p - 1 for p in prices],
            "close": [100, 160, 160, 160, 160, 160, 160, 160, 160, 160],
            "volume": [10] * 10,
        }
    )
    bars = make_bars(frame)
    backtester = Backtester(bars, base_config(config), IndicatorProvider(bars))
    result = backtester.run(strategy("bar_index == 0", "bar_index == 99"))
    jan = result.monthly[0]
    assert jan.ending_equity > jan.beginning_equity
    assert len(result.trades) == 1
    assert result.trades[0].exit_reason == "end_of_data"


def test_risk_sizing_caps_notional(config):
    bars = simple_bars()
    bt = base_config(config, risk=0.01)
    backtester = Backtester(bars, bt, IndicatorProvider(bars))
    trade = backtester.run(
        strategy("bar_index == 0", "bar_index == 99", params={"stop_atr_multiple": 2.0})
    ).trades[0]
    assert trade.quantity * trade.entry_price <= 10000.0


def test_zero_volume_fill_is_skipped(config):
    bars = make_bars(
        [
            [100, 101, 99, 100, 10],
            [100, 101, 99, 100, 0],
            [110, 111, 109, 110, 10],
            [120, 121, 119, 120, 10],
        ]
    )
    backtester = Backtester(bars, base_config(config), IndicatorProvider(bars))
    result = backtester.run(strategy("bar_index <= 1", "bar_index == 99"))
    assert result.trades[0].entry_index == 2


def test_metrics_are_consistent(config):
    bars = simple_bars()
    backtester = Backtester(bars, base_config(config), IndicatorProvider(bars))
    result = backtester.run(strategy("bar_index == 0", "bar_index == 2"))
    metrics = result.metrics
    assert metrics["trade_count"] == 1
    assert metrics["final_equity"] == pytest.approx(result.final_equity)
    assert metrics["total_net_return"] == pytest.approx(
        result.final_equity / 10000.0 - 1.0
    )
    assert 0 <= metrics["max_drawdown"] < 1


def test_fixed_fraction_quantity(config):
    bars = simple_bars()
    backtester = Backtester(bars, base_config(config), IndicatorProvider(bars))
    trade = backtester.run(strategy("bar_index == 0", "bar_index == 2")).trades[0]
    assert trade.quantity * trade.entry_price == pytest.approx(10000.0)


def test_short_side_accounting(config):
    from dataclasses import replace

    from strategy_combinator.config import InstrumentSpec

    market = replace(
        config.market.market,
        allow_short=True,
        derivatives_available=True,
    )
    shorting = replace(config.backtest.shorting, enabled=True, margin_required=True)
    short_config = replace(
        config,
        market=replace(config.market, market=market),
        backtest=replace(config.backtest, shorting=shorting),
    )
    bars = simple_bars()
    backtester = Backtester(bars, base_config(short_config), IndicatorProvider(bars))
    result = backtester.run(strategy("bar_index == 0", "bar_index == 99", side="short"))
    trade = result.trades[0]
    assert result.status == "COMPLETED"
    assert trade.side == "short"
    assert trade.entry_price == pytest.approx(110.0)
    assert trade.exit_price == pytest.approx(140.0)
    assert trade.net_pnl < 0
    assert result.final_equity < 10000.0


def test_short_rejected_when_spot_config(config):
    bars = simple_bars()
    backtester = Backtester(bars, base_config(config), IndicatorProvider(bars))
    result = backtester.run(strategy("bar_index == 0", "bar_index == 99", side="short"))
    assert result.status == "FAILED"
    assert "short" in (result.error or "")


def test_monthly_drawdown_uses_intramonth_equity(config):
    timestamps = pd.date_range("2020-01-01", periods=10, freq="D", tz="UTC")
    closes = [100, 150, 200, 180, 120, 110, 105, 100, 100, 100]
    opens = [100] + closes[:-1]
    frame = pd.DataFrame(
        {
            "timestamp": epoch_seconds(timestamps),
            "open": opens,
            "high": [max(o, c) + 1 for o, c in zip(opens, closes)],
            "low": [min(o, c) - 1 for o, c in zip(opens, closes)],
            "close": closes,
            "volume": [10] * 10,
        }
    )
    bars = make_bars(frame)
    backtester = Backtester(bars, base_config(config), IndicatorProvider(bars))
    result = backtester.run(strategy("bar_index == 0", "bar_index == 99"))
    january = result.monthly[0]
    assert january.max_drawdown > 0.3
    assert january.ending_equity < max(closes) * result.trades[0].quantity
