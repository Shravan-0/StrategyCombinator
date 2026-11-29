"""Portfolio performance metrics. Monthly returns are the primary granularity."""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from ..backtesting.models import MonthlyPerformance, TradeRecord


def _safe(value: float | None) -> float | None:
    if value is None:
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _consecutive(returns: np.ndarray, positive: bool) -> int:
    best = 0
    current = 0
    for value in returns:
        condition = value > 0 if positive else value < 0
        if condition:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return best


def _yearly(monthly: Iterable[MonthlyPerformance]) -> dict[str, float]:
    grouped: dict[str, list[float]] = {}
    for record in monthly:
        grouped.setdefault(record.month[:4], []).append(record.monthly_return)
    out: dict[str, float] = {}
    for year, values in grouped.items():
        compounded = 1.0
        for value in values:
            compounded *= 1.0 + value
        out[year] = compounded - 1.0
    return out


def compute_performance_metrics(
    *,
    monthly: Sequence[MonthlyPerformance],
    trades: Sequence[TradeRecord],
    initial_capital: float,
    annualization: int = 12,
    risk_free_annual: float = 0.0,
    min_months_for_ratios: int = 3,
    max_drawdown: float | None = None,
    exposure: float | None = None,
) -> tuple[dict[str, Any], float, float]:
    returns = np.array([record.monthly_return for record in monthly], dtype=np.float64)
    months = int(returns.size)
    final_equity = float(monthly[-1].ending_equity) if monthly else float(initial_capital)
    total_return = final_equity / initial_capital - 1.0 if initial_capital else 0.0

    if months >= 2:
        monthly_vol = float(np.std(returns, ddof=1))
    else:
        monthly_vol = 0.0
    rf_monthly = (1.0 + risk_free_annual) ** (1.0 / annualization) - 1.0
    excess = returns - rf_monthly
    if months >= min_months_for_ratios and monthly_vol > 0:
        sharpe = float(np.mean(excess) / monthly_vol * math.sqrt(annualization))
    else:
        sharpe = None
    downside = excess[excess < 0]
    downside_dev = float(np.sqrt(np.mean(downside * downside))) if downside.size else 0.0
    sortino = (
        float(np.mean(excess) / downside_dev * math.sqrt(annualization))
        if months >= min_months_for_ratios and downside_dev > 0
        else None
    )

    trade_count = len(trades)
    wins = [trade for trade in trades if trade.net_pnl > 0]
    losses = [trade for trade in trades if trade.net_pnl < 0]
    gross_profit = sum(trade.gross_pnl for trade in trades if trade.gross_pnl > 0)
    gross_loss = sum(trade.gross_pnl for trade in trades if trade.gross_pnl < 0)
    net_profit = sum(trade.net_pnl for trade in trades)
    profit_factor = (
        float(gross_profit / abs(gross_loss)) if gross_loss < 0 else None
    )
    win_rate = len(wins) / trade_count if trade_count else None
    avg_win = float(np.mean([trade.net_pnl for trade in wins])) if wins else None
    avg_loss = float(np.mean([trade.net_pnl for trade in losses])) if losses else None
    expectancy = float(np.mean([trade.net_pnl for trade in trades])) if trades else None
    avg_holding = float(np.mean([trade.holding_seconds for trade in trades])) if trades else 0.0

    drawdown = float(max_drawdown) if max_drawdown is not None else 0.0
    recovery = total_return / drawdown if drawdown > 0 else None
    profitable_ratio = float(np.mean(returns > 0)) if months else 0.0
    monthly_returns = returns.tolist()

    yearly = _yearly(monthly)
    metrics: dict[str, Any] = {
        "total_net_return": float(total_return),
        "total_return": float(total_return),
        "max_drawdown": float(drawdown),
        "sharpe": _safe(sharpe),
        "sortino": _safe(sortino),
        "profit_factor": _safe(profit_factor),
        "win_rate": _safe(win_rate),
        "avg_winning_trade": _safe(avg_win),
        "avg_losing_trade": _safe(avg_loss),
        "trade_count": int(trade_count),
        "winning_trades": len(wins),
        "losing_trades": len(losses),
        "avg_holding_seconds": float(avg_holding),
        "recovery_factor": _safe(recovery),
        "expectancy": _safe(expectancy),
        "monthly_volatility": float(monthly_vol),
        "profitable_month_ratio": float(profitable_ratio),
        "best_month": float(np.max(returns)) if months else 0.0,
        "worst_month": float(np.min(returns)) if months else 0.0,
        "max_consecutive_profitable_months": _consecutive(returns, True),
        "max_consecutive_losing_months": _consecutive(returns, False),
        "completed_months": months,
        "mean_monthly_return": float(np.mean(returns)) if months else 0.0,
        "median_monthly_return": float(np.median(returns)) if months else 0.0,
        "gross_profit": float(gross_profit),
        "gross_loss": float(gross_loss),
        "net_profit": float(net_profit),
        "fees": float(sum(trade.fees for trade in trades)),
        "slippage": float(sum(trade.slippage for trade in trades)),
        "final_equity": final_equity,
        "initial_capital": float(initial_capital),
        "exposure": float(exposure if exposure is not None else 0.0),
        "monthly_activity_ratio": (
            float(np.mean([record.trade_count > 0 for record in monthly])) if months else 0.0
        ),
        "yearly_returns": yearly,
        "monthly_returns": monthly_returns,
        "valid_execution": True,
    }
    return metrics, drawdown, float(exposure if exposure is not None else 0.0)
