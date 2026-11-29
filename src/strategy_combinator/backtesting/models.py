"""Backtest result records."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass(frozen=True)
class TradeRecord:
    entry_index: int
    exit_index: int
    entry_time: str
    exit_time: str
    side: str
    quantity: float
    entry_price: float
    exit_price: float
    stop_price: float | None
    take_profit_price: float | None
    gross_pnl: float
    net_pnl: float
    entry_fees: float
    exit_fees: float
    entry_slippage: float
    exit_slippage: float
    exit_reason: str
    holding_bars: int
    holding_seconds: int
    cash_before_entry: float
    cash_after_entry: float
    cash_after_exit: float
    borrow_cost: float = 0.0

    @property
    def fees(self) -> float:
        return self.entry_fees + self.exit_fees + self.borrow_cost

    @property
    def slippage(self) -> float:
        return self.entry_slippage + self.exit_slippage


@dataclass(frozen=True)
class MonthlyPerformance:
    month: str
    beginning_equity: float
    ending_equity: float
    monthly_return: float
    max_drawdown: float
    trade_count: int
    winning_trades: int
    losing_trades: int
    gross_profit: float
    gross_loss: float
    fees: float
    slippage: float
    net_profit: float
    exposure: float

    def to_row(self) -> dict[str, Any]:
        return {
            "month": self.month,
            "beginning_equity": self.beginning_equity,
            "ending_equity": self.ending_equity,
            "monthly_return": self.monthly_return,
            "max_drawdown": self.max_drawdown,
            "trade_count": self.trade_count,
            "winning_trades": self.winning_trades,
            "losing_trades": self.losing_trades,
            "gross_profit": self.gross_profit,
            "gross_loss": self.gross_loss,
            "fees": self.fees,
            "slippage": self.slippage,
            "net_profit": self.net_profit,
            "exposure": self.exposure,
        }


@dataclass(frozen=True)
class BacktestResult:
    strategy_id: str
    combination_index: int
    status: str
    metrics: Mapping[str, Any] = field(default_factory=dict)
    monthly: tuple[MonthlyPerformance, ...] = ()
    trades: tuple[TradeRecord, ...] = ()
    final_equity: float = 0.0
    error: str | None = None

    @property
    def monthly_rows(self) -> list[dict[str, Any]]:
        return [record.to_row() for record in self.monthly]
