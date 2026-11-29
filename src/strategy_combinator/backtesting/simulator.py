"""Event-driven, one-position backtester with intrabar risk exits.

Execution model:
- entry/exit signals are evaluated on bar close t and filled at bar t+1 open;
- stop-loss and take-profit are checked intrabar (high/low);
- signal exits fill at the next open, which happens before any later intrabar
  stop/target event in that bar;
- an avoid_zero_volume_fills policy skips entries whose fill bar has no volume.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from ..config import AppConfig, BacktestConfig
from ..data.bars import BarData
from ..indicators import IndicatorProvider, build_strategy_series
from ..metrics.performance import compute_performance_metrics
from ..strategy_rules import compile_expression, require_identifiers
from .models import BacktestResult, MonthlyPerformance, TradeRecord


def _iso(timestamp: int) -> str:
    import pandas as pd

    return pd.Timestamp(int(timestamp), unit="s", tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def _update_drawdown(peak: float, drawdown: float, equity: Any) -> tuple[float, float]:
    if equity is None:
        return peak, drawdown
    if isinstance(equity, np.ndarray):
        if equity.size == 0:
            return peak, drawdown
        peaks = np.maximum.accumulate(equity)
        peaks = np.maximum(peaks, peak)
        if peak > 0:
            drawdown = max(drawdown, float(np.max((peaks - equity) / peaks)))
        return float(max(peak, float(peaks[-1]))), drawdown
    value = float(equity)
    peak = max(peak, value)
    if peak > 0:
        drawdown = max(drawdown, (peak - value) / peak)
    return peak, drawdown


@dataclass
class _ExecutionConfig:
    fee_rate: float
    slip_rate: float
    initial_capital: float
    fraction: float
    risk_per_trade: float
    max_position_fraction: float
    leverage: float
    stop_enabled: bool
    stop_mode: str
    stop_atr_period: int
    stop_atr_default: float
    stop_percent_default: float
    tp_enabled: bool
    tp_rr_default: float
    intrabar_priority: str
    allow_same_bar: bool
    avoid_zero_volume: bool
    lot_step: float
    allow_short: bool
    annualization: int
    risk_free_annual: float
    min_months_for_ratios: int
    borrow_rate: float


class Backtester:
    def __init__(self, bars: BarData, config: AppConfig, provider: IndicatorProvider) -> None:
        self.bars = bars
        self.config = config
        self.provider = provider
        bt = config.backtest
        self.execution = _ExecutionConfig(
            fee_rate=bt.costs.fee_bps_per_side / 10_000.0,
            slip_rate=bt.costs.slippage_bps_per_side / 10_000.0,
            initial_capital=bt.capital.initial_capital,
            fraction=bt.position_sizing.fixed_fraction,
            risk_per_trade=bt.position_sizing.risk_per_trade,
            max_position_fraction=bt.position_sizing.max_position_fraction,
            leverage=bt.capital.leverage,
            stop_enabled=bt.risk.stop_loss.enabled,
            stop_mode=bt.risk.stop_loss.mode,
            stop_atr_period=bt.risk.stop_loss.atr_period,
            stop_atr_default=bt.risk.stop_loss.atr_multiple[0],
            stop_percent_default=bt.risk.stop_loss.percent[0] / 100.0,
            tp_enabled=bt.risk.take_profit.enabled,
            tp_rr_default=bt.risk.take_profit.risk_reward[0],
            intrabar_priority=bt.engine.intrabar_priority,
            allow_same_bar=bt.engine.allow_same_bar_entry_exit,
            avoid_zero_volume=bt.engine.avoid_zero_volume_fills,
            lot_step=config.market.market.lot_step,
            allow_short=config.market.market.allow_short,
            annualization=int(bt.metrics.get("annualization_months", 12)),
            risk_free_annual=float(bt.metrics.get("risk_free_annual", 0.0)),
            min_months_for_ratios=int(bt.metrics.get("min_months_for_ratios", 3)),
            borrow_rate=bt.shorting.borrow_cost_bps_per_year / 10_000.0,
        )

    # ------------------------------------------------------------------ #
    def run(self, strategy: Mapping[str, Any]) -> BacktestResult:
        bars = self.bars
        n = len(bars)
        strategy_id = str(strategy["strategy_id"])
        index = int(strategy["combination_index"])
        try:
            params = dict(strategy["params"])
            side = str(strategy.get("side", "long"))
            if side == "short" and not self.execution.allow_short:
                raise ValueError("short side is not permitted by market configuration")
            series = build_strategy_series(bars, None, params, self.provider)
            env = {**series, **params}
            entry_expr = compile_expression(strategy["entry"])
            exit_expr = compile_expression(strategy["exit"])
            require_identifiers(entry_expr, env.keys())
            require_identifiers(exit_expr, env.keys())
            entry_signal = entry_expr.signal(env)
            exit_signal = exit_expr.signal(env)
            stop_atr = (
                self.provider.atr(self.execution.stop_atr_period)
                if self.execution.stop_enabled and self.execution.stop_mode == "atr_multiple"
                else None
            )
            trades = self._simulate(
                entry_signal=entry_signal,
                exit_signal=exit_signal,
                stop_atr=stop_atr,
                side=side,
                params=params,
            )
            monthly = self._monthly_performance(trades)
            metrics, max_drawdown, exposure = compute_performance_metrics(
                monthly=monthly,
                trades=trades,
                initial_capital=self.execution.initial_capital,
                annualization=self.execution.annualization,
                risk_free_annual=self.execution.risk_free_annual,
                min_months_for_ratios=self.execution.min_months_for_ratios,
                max_drawdown=self._last_max_drawdown,
                exposure=self._last_exposure,
            )
            final_equity = trades[-1].cash_after_exit if trades else self.execution.initial_capital
            metrics = dict(metrics)
            metrics.update(
                {
                    "max_drawdown": max_drawdown,
                    "exposure": exposure,
                    "final_equity": final_equity,
                    "data_coverage_ratio": bars.coverage_ratio,
                    "bars": n,
                    "dataset_version": bars.dataset_version,
                    "timeframe": bars.timeframe,
                }
            )
            return BacktestResult(
                strategy_id=strategy_id,
                combination_index=index,
                status="COMPLETED",
                metrics=metrics,
                monthly=tuple(monthly),
                trades=tuple(trades),
                final_equity=final_equity,
            )
        except Exception as exc:
            return BacktestResult(
                strategy_id=strategy_id,
                combination_index=index,
                status="FAILED",
                metrics={"max_drawdown": None},
                error=f"{type(exc).__name__}: {exc}",
                final_equity=self.execution.initial_capital,
            )

    # ------------------------------------------------------------------ #
    def _simulate(
        self,
        entry_signal: np.ndarray,
        exit_signal: np.ndarray,
        stop_atr: np.ndarray | None,
        side: str,
        params: Mapping[str, Any],
    ) -> list[TradeRecord]:
        bars = self.bars
        n = len(bars)
        cfg = self.execution
        entry_indices = np.flatnonzero(entry_signal)
        if entry_indices.size == 0:
            return []

        trades: list[TradeRecord] = []
        cash = cfg.initial_capital
        entry_pointer = 0
        direction = 1 if side == "long" else -1

        while entry_pointer < entry_indices.size:
            signal_index = int(entry_indices[entry_pointer])
            fill_index = signal_index + 1
            if fill_index >= n:
                break
            if cfg.avoid_zero_volume and bars.volume[fill_index] <= 0:
                entry_pointer += 1
                continue

            entry_ref = float(bars.open[fill_index])
            if not math.isfinite(entry_ref) or entry_ref <= 0:
                entry_pointer += 1
                continue
            entry_fill = entry_ref * (1.0 + cfg.slip_rate * direction)

            stop_multiple = float(params.get("stop_atr_multiple", cfg.stop_atr_default))
            tp_rr = float(params.get("take_profit_rr", cfg.tp_rr_default))
            stop_distance: float | None = None
            if cfg.stop_enabled:
                if cfg.stop_mode == "atr_multiple":
                    atr_value = float(stop_atr[signal_index]) if stop_atr is not None else np.nan
                    if math.isfinite(atr_value) and atr_value > 0:
                        stop_distance = atr_value * stop_multiple
                else:
                    percent = float(params.get("stop_percent", cfg.stop_percent_default * 100.0)) / 100.0
                    stop_distance = entry_fill * percent
            if stop_distance is not None and (not math.isfinite(stop_distance) or stop_distance <= 0):
                entry_pointer += 1
                continue

            if cfg.stop_mode == "atr_multiple" and cfg.stop_enabled and stop_distance is None:
                entry_pointer += 1
                continue

            stop_price = (
                entry_fill - direction * stop_distance if stop_distance is not None else None
            )
            tp_distance = stop_distance * tp_rr if (cfg.tp_enabled and stop_distance is not None) else None
            tp_price = entry_fill + direction * tp_distance if tp_distance is not None else None

            equity_now = cash
            if cfg.max_position_fraction <= 0:
                entry_pointer += 1
                continue
            max_notional = equity_now * cfg.max_position_fraction * cfg.leverage / (1.0 + cfg.fee_rate)
            notional = equity_now * cfg.fraction
            if stop_distance is not None and cfg.risk_per_trade > 0:
                risk_notional = equity_now * cfg.risk_per_trade / stop_distance * entry_fill
                notional = min(notional, risk_notional)
            notional = min(notional, max_notional)
            quantity = notional / entry_fill
            if cfg.lot_step > 0:
                quantity = math.floor(quantity / cfg.lot_step) * cfg.lot_step
            if quantity <= 0 or not math.isfinite(quantity):
                entry_pointer += 1
                continue

            signed_qty = direction * quantity
            entry_fee = quantity * entry_fill * cfg.fee_rate
            cash_before_entry = cash
            cash -= signed_qty * entry_fill + entry_fee
            cash_after_entry = cash
            entry_slippage = quantity * abs(entry_fill - entry_ref)

            scan_start = fill_index if cfg.allow_same_bar else fill_index + 1
            if scan_start >= n:
                exit_index = n - 1
                exit_reason = "end_of_data"
                exit_ref = float(bars.close[exit_index])
                exit_fee = quantity * abs(exit_ref) * cfg.fee_rate
                exit_slippage = 0.0
            else:
                stop_index = None
                tp_index = None
                if stop_price is not None:
                    hit = (
                        bars.low[scan_start:] <= stop_price
                        if direction > 0
                        else bars.high[scan_start:] >= stop_price
                    )
                    if hit.any():
                        stop_index = scan_start + int(np.argmax(hit))
                if tp_price is not None:
                    hit = (
                        bars.high[scan_start:] >= tp_price
                        if direction > 0
                        else bars.low[scan_start:] <= tp_price
                    )
                    if hit.any():
                        tp_index = scan_start + int(np.argmax(hit))

                signal_slice = exit_signal[scan_start:]
                signal_exit = scan_start + int(np.argmax(signal_slice)) if signal_slice.any() else None
                signal_fill = signal_exit + 1 if signal_exit is not None else None
                if signal_fill is not None and signal_fill >= n:
                    signal_fill = None

                events: list[tuple[int, str]] = []
                if stop_index is not None:
                    events.append((stop_index, "stop_loss"))
                if tp_index is not None:
                    events.append((tp_index, "take_profit"))
                if signal_fill is not None:
                    events.append((signal_fill, "exit_signal"))
                if not events:
                    exit_index = n - 1
                    exit_reason = "end_of_data"
                else:
                    earliest = min(event[0] for event in events)
                    candidates = [event for event in events if event[0] == earliest]
                    if len(candidates) > 1:
                        if cfg.intrabar_priority == "stop_first":
                            order = ["exit_signal", "stop_loss", "take_profit"]
                        else:
                            order = ["exit_signal", "take_profit", "stop_loss"]
                        candidates.sort(key=lambda item: order.index(item[1]))
                    exit_index, exit_reason = candidates[0]

                if exit_reason == "stop_loss" and stop_price is not None:
                    if direction > 0:
                        exit_ref = min(float(bars.open[exit_index]), stop_price)
                    else:
                        exit_ref = max(float(bars.open[exit_index]), stop_price)
                elif exit_reason == "take_profit" and tp_price is not None:
                    if direction > 0:
                        exit_ref = max(float(bars.open[exit_index]), tp_price)
                    else:
                        exit_ref = min(float(bars.open[exit_index]), tp_price)
                else:
                    exit_ref = float(bars.open[exit_index])
                exit_fee = quantity * abs(exit_ref) * cfg.fee_rate
                exit_slippage = 0.0

            exit_fill = exit_ref * (1.0 - cfg.slip_rate * direction)
            exit_slippage = quantity * abs(exit_fill - exit_ref)
            holding_seconds = int(bars.timestamps[exit_index] - bars.timestamps[fill_index])
            borrow_cost = (
                quantity * entry_fill * cfg.borrow_rate * holding_seconds / (365.0 * 86400.0)
                if direction < 0
                else 0.0
            )
            cash += signed_qty * exit_fill - exit_fee - borrow_cost
            gross_pnl = signed_qty * (exit_fill - entry_fill)
            net_pnl = gross_pnl - entry_fee - exit_fee - borrow_cost
            trades.append(
                TradeRecord(
                    entry_index=fill_index,
                    exit_index=int(exit_index),
                    entry_time=_iso(int(bars.timestamps[fill_index])),
                    exit_time=_iso(int(bars.timestamps[exit_index])),
                    side=side,
                    quantity=quantity,
                    entry_price=float(entry_fill),
                    exit_price=float(exit_fill),
                    stop_price=None if stop_price is None else float(stop_price),
                    take_profit_price=None if tp_price is None else float(tp_price),
                    gross_pnl=float(gross_pnl),
                    net_pnl=float(net_pnl),
                    entry_fees=float(entry_fee),
                    exit_fees=float(exit_fee),
                    borrow_cost=float(borrow_cost),
                    entry_slippage=float(entry_slippage),
                    exit_slippage=float(exit_slippage),
                    exit_reason=exit_reason,
                    holding_bars=int(exit_index - fill_index + 1),
                    holding_seconds=holding_seconds,
                    cash_before_entry=float(cash_before_entry),
                    cash_after_entry=float(cash_after_entry),
                    cash_after_exit=float(cash),
                )
            )

            entry_pointer = int(np.searchsorted(entry_indices, int(exit_index) + 1, side="left"))
            if int(exit_index) >= n - 1:
                break
        return trades

    # ------------------------------------------------------------------ #
    def _monthly_performance(self, trades: list[TradeRecord]) -> list[MonthlyPerformance]:
        bars = self.bars
        initial = self.execution.initial_capital
        months: list[MonthlyPerformance] = []
        previous_equity = initial
        global_peak = initial
        global_drawdown = 0.0

        for label, start, end in zip(bars.month_labels, bars.month_starts, bars.month_ends):
            start = int(start)
            end = int(end)
            equity_at_end = previous_equity

            # Locate active trade at the month-end close.
            for trade in trades:
                if trade.entry_index > end:
                    break
                if trade.entry_index <= end <= trade.exit_index:
                    if end == trade.exit_index:
                        equity_at_end = trade.cash_after_exit
                    elif end >= trade.entry_index:
                        signed = trade.quantity if trade.side == "long" else -trade.quantity
                        equity_at_end = trade.cash_after_entry + signed * float(bars.close[end])
                    break
                if trade.exit_index < end:
                    equity_at_end = trade.cash_after_exit

            month_trades = [t for t in trades if start <= t.exit_index <= end]
            trade_count = len(month_trades)
            wins = sum(1 for t in month_trades if t.net_pnl > 0)
            losses = sum(1 for t in month_trades if t.net_pnl < 0)
            gross_profit = sum(t.gross_pnl for t in month_trades if t.gross_pnl > 0)
            gross_loss = sum(t.gross_pnl for t in month_trades if t.gross_pnl < 0)
            fees = (
                sum(t.entry_fees for t in trades if start <= t.entry_index <= end)
                + sum(t.exit_fees for t in month_trades)
                + sum(t.borrow_cost for t in month_trades)
            )
            slippage = sum(t.entry_slippage for t in trades if start <= t.entry_index <= end) + sum(
                t.exit_slippage for t in month_trades
            )
            net_profit = sum(t.net_pnl for t in month_trades)

            held = 0
            for trade in trades:
                if trade.exit_index < start or trade.entry_index > end:
                    continue
                held += min(end, trade.exit_index) - max(start, trade.entry_index) + 1
            exposure = held / max(1, end - start + 1)

            # Monthly and global equity drawdown over the exact bar-close path.
            month_peak = previous_equity
            month_drawdown = 0.0
            cursor = start
            for trade in trades:
                if trade.exit_index < start:
                    continue
                if trade.entry_index > end:
                    break
                if trade.entry_index > cursor:
                    month_peak, month_drawdown = _update_drawdown(
                        month_peak, month_drawdown, trade.cash_before_entry
                    )
                    global_peak, global_drawdown = _update_drawdown(
                        global_peak, global_drawdown, trade.cash_before_entry
                    )
                mark_start = max(start, trade.entry_index)
                mark_end = min(end, trade.exit_index - 1)
                if mark_end >= mark_start:
                    signed = trade.quantity if trade.side == "long" else -trade.quantity
                    equity_path = trade.cash_after_entry + signed * bars.close[mark_start : mark_end + 1]
                    month_peak, month_drawdown = _update_drawdown(
                        month_peak, month_drawdown, equity_path
                    )
                    global_peak, global_drawdown = _update_drawdown(
                        global_peak, global_drawdown, equity_path
                    )
                if start <= trade.exit_index <= end:
                    month_peak, month_drawdown = _update_drawdown(
                        month_peak, month_drawdown, trade.cash_after_exit
                    )
                    global_peak, global_drawdown = _update_drawdown(
                        global_peak, global_drawdown, trade.cash_after_exit
                    )
                cursor = max(cursor, trade.exit_index + 1)

            month_return = equity_at_end / previous_equity - 1.0 if previous_equity else 0.0
            months.append(
                MonthlyPerformance(
                    month=label,
                    beginning_equity=float(previous_equity),
                    ending_equity=float(equity_at_end),
                    monthly_return=float(month_return),
                    max_drawdown=float(month_drawdown),
                    trade_count=trade_count,
                    winning_trades=wins,
                    losing_trades=losses,
                    gross_profit=float(gross_profit),
                    gross_loss=float(gross_loss),
                    fees=float(fees),
                    slippage=float(slippage),
                    net_profit=float(net_profit),
                    exposure=float(exposure),
                )
            )
            previous_equity = equity_at_end

        self._last_max_drawdown = global_drawdown
        self._last_exposure = (
            sum(t.holding_bars for t in trades) / len(bars) if bars.count else 0.0
        )
        return months
