"""Leakage-free rolling walk-forward validation.

Selection uses only months <= each fold's train_end. OOS rows are read after
selection and never influence it. Fold periods are validated against the actual
dataset coverage stored in the raw database.
"""

from __future__ import annotations

import json
import math
import uuid
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from ..config import AppConfig
from ..errors import DataError, StrategyCombinatorError
from ..evaluation_storage import (
    finalize_wfo_run,
    passed_strategy_ids,
    start_wfo_run,
    write_wfo_fold,
)
from ..log import get_logger
from ..models import iso_utc
from ..raw_storage import completed_strategy_ids, experiment_row, load_monthly
from ..strategy_generator import canonical_json

logger = get_logger("walk_forward")


class WalkForwardError(StrategyCombinatorError):
    """Invalid WFO configuration or insufficient data."""


def add_months(value: date, months: int) -> date:
    index = value.year * 12 + (value.month - 1) + months
    year, month = divmod(index, 12)
    return date(year, month + 1, 1)


def month_key(value: date) -> str:
    return f"{value.year:04d}-{value.month:02d}"


@dataclass(frozen=True)
class Fold:
    fold_id: str
    train_start: date
    train_end: date
    oos_start: date
    oos_end: date

    def to_dict(self) -> dict[str, Any]:
        return {
            "fold_id": self.fold_id,
            "train_start": self.train_start.isoformat(),
            "train_end": self.train_end.isoformat(),
            "oos_start": self.oos_start.isoformat(),
            "oos_end": self.oos_end.isoformat(),
        }


def generate_folds(config: AppConfig) -> list[Fold]:
    wf = config.walk_forward
    periods = wf.periods
    windows = wf.windows
    folds: list[Fold] = []
    oos_start = date(periods.evaluation_start.year, periods.evaluation_start.month, 1)
    counter = 1
    while oos_start <= periods.evaluation_end:
        oos_end = min(
            add_months(oos_start, windows.oos_months) - timedelta(days=1),
            periods.evaluation_end,
        )
        train_end = oos_start - timedelta(days=1)
        if windows.anchored:
            train_start = periods.discovery_start
        else:
            train_start = add_months(train_end + timedelta(days=1), -windows.train_months)
        if not (train_start <= train_end < oos_start):
            raise WalkForwardError("invalid fold train/oos ordering")
        folds.append(
            Fold(
                fold_id=f"F{counter:03d}",
                train_start=train_start,
                train_end=train_end,
                oos_start=oos_start,
                oos_end=oos_end,
            )
        )
        counter += 1
        oos_start = add_months(oos_start, windows.step_months)
    if not folds:
        raise WalkForwardError("no walk-forward folds generated")
    return folds


def monthly_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    if frame.empty:
        return {
            "months": 0,
            "total_return": None,
            "mean_monthly_return": None,
            "monthly_volatility": None,
            "sharpe": None,
            "sortino": None,
            "max_drawdown": None,
            "profitable_month_ratio": None,
            "profit_factor": None,
            "trade_count": 0,
        }
    returns = frame["monthly_return"].to_numpy(dtype=np.float64)
    months = int(returns.size)
    equity = np.cumprod(1.0 + returns)
    peak = np.maximum.accumulate(np.maximum(equity, 1.0))
    drawdown = float(np.max((peak - equity) / peak)) if peak.size else 0.0
    vol = float(np.std(returns, ddof=1)) if months >= 2 else 0.0
    sharpe = float(np.mean(returns) / vol * math.sqrt(12)) if vol > 0 else None
    downside = returns[returns < 0]
    downside_dev = float(np.sqrt(np.mean(downside * downside))) if downside.size else 0.0
    sortino = float(np.mean(returns) / downside_dev * math.sqrt(12)) if downside_dev > 0 else None
    gross_profit = float(returns[returns > 0].sum())
    gross_loss = float(returns[returns < 0].sum())
    profit_factor = gross_profit / abs(gross_loss) if gross_loss < 0 else None
    return {
        "months": months,
        "total_return": float(equity[-1] - 1.0),
        "mean_monthly_return": float(np.mean(returns)),
        "monthly_volatility": vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": drawdown,
        "profitable_month_ratio": float(np.mean(returns > 0)),
        "profit_factor": profit_factor,
        "trade_count": int(frame["trade_count"].sum()),
    }


def _selection_column(criterion: str) -> str:
    column = {
        "avg_monthly_return": "mean_monthly_return",
        "mean_monthly_return": "mean_monthly_return",
        "total_return": "total_return",
        "profit_factor": "profit_factor",
        "max_drawdown": "max_drawdown",
        "sharpe": "sharpe",
        "trade_count": "trade_count",
    }.get(criterion)
    if column is None:
        raise WalkForwardError(f"unsupported WFO selection criterion: {criterion}")
    return column


def _direction_for(criterion: str) -> str:
    return "asc" if criterion == "max_drawdown" else "desc"


def _rank_key(criterion: str, tie_breakers: Sequence[str]):
    names = [criterion, *tie_breakers]

    def key(item: tuple[str, dict[str, Any]]):
        metrics = item[1]
        parts = []
        for name in names:
            column = _selection_column(name)
            value = metrics.get(column)
            missing = value is None or (isinstance(value, float) and math.isnan(value))
            if missing:
                parts.append((1, 0.0))
            else:
                numeric = float(value)
                parts.append((0, -numeric if _direction_for(name) == "desc" else numeric))
        return tuple(parts)

    return key


class WalkForwardEngine:
    def __init__(
        self,
        config: AppConfig,
        raw_db_path: str,
        evaluation_db_path: str,
    ) -> None:
        self.config = config
        self.raw_db_path = raw_db_path
        self.evaluation_db_path = evaluation_db_path

    def _dataset_bounds(self, experiment_id: str) -> tuple[date, date, str]:
        row = experiment_row(self.raw_db_path, experiment_id)
        first = row.get("dataset_first_utc")
        last = row.get("dataset_last_utc")
        if not first or not last:
            raise WalkForwardError("experiment has no recorded dataset bounds")
        first_date = datetime.strptime(str(first)[:10], "%Y-%m-%d").date()
        last_date = datetime.strptime(str(last)[:10], "%Y-%m-%d").date()
        return first_date, last_date, str(row.get("dataset_version", ""))

    def _candidates(self, experiment_id: str, filter_run_id: str | None) -> list[str]:
        wf = self.config.walk_forward
        if filter_run_id:
            candidates = passed_strategy_ids(self.evaluation_db_path, filter_run_id)
            if not candidates:
                raise WalkForwardError(f"filter run {filter_run_id} has no passing candidates")
            if len(candidates) > wf.selection.max_candidates:
                raise WalkForwardError("filter run exceeds max_candidates")
        else:
            candidates = completed_strategy_ids(
                self.raw_db_path, experiment_id, limit=wf.selection.max_candidates + 1
            )
            if len(candidates) > wf.selection.max_candidates:
                raise WalkForwardError(
                    f"{len(candidates)} candidates exceed max_candidates="
                    f"{wf.selection.max_candidates}; supply --filter-run or raise the limit"
                )
        if len(candidates) > wf.selection.max_candidates:
            raise WalkForwardError("candidate set exceeds max_candidates")
        return candidates

    def run(
        self,
        experiment_id: str,
        *,
        filter_run_id: str | None = None,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        wf = self.config.walk_forward
        first_date, last_date, dataset_version = self._dataset_bounds(experiment_id)
        periods = wf.periods
        if periods.evaluation_end > last_date:
            raise WalkForwardError(
                f"evaluation_end {periods.evaluation_end} exceeds dataset coverage ending {last_date}; "
                "refusing to claim unavailable data"
            )
        if periods.evaluation_start < first_date:
            raise WalkForwardError("evaluation_start precedes dataset coverage")
        folds = generate_folds(self.config)
        for fold in folds:
            if fold.train_start < first_date:
                raise WalkForwardError(
                    f"{fold.fold_id} training start {fold.train_start} precedes dataset coverage"
                )

        candidates = self._candidates(experiment_id, filter_run_id)
        if not candidates:
            raise WalkForwardError("no candidate strategies available")
        start_month = month_key(folds[0].train_start)
        end_month = month_key(folds[-1].oos_end)
        monthly = load_monthly(
            self.raw_db_path,
            experiment_id,
            start_month=start_month,
            end_month=end_month,
            strategy_ids=candidates,
        )
        if monthly.empty:
            raise WalkForwardError("no monthly performance data for candidates")

        run_id = run_id or f"wfo-{iso_utc().replace(':', '').replace('-', '')}-{uuid.uuid4().hex[:8]}"
        start_wfo_run(
            self.evaluation_db_path,
            run_id=run_id,
            experiment_id=experiment_id,
            mode=wf.mode,
            config={
                "periods": periods.__dict__,
                "windows": wf.windows.__dict__,
                "selection": wf.selection.__dict__,
            },
            dataset_version=dataset_version,
        )

        monthly["month"] = monthly["month"].astype(str)
        fold_summaries: list[dict[str, Any]] = []
        portfolio_parts: list[pd.DataFrame] = []
        survival_hits = 0
        survival_total = 0

        for fold in folds:
            train_start_month = month_key(fold.train_start)
            train_end_month = month_key(fold.train_end)
            oos_start_month = month_key(fold.oos_start)
            oos_end_month = month_key(fold.oos_end)
            if fold.train_end >= fold.oos_start:
                raise WalkForwardError("leakage guard: train_end must be before oos_start")

            train = monthly[
                (monthly["month"] >= train_start_month) & (monthly["month"] <= train_end_month)
            ]
            train_metrics: dict[str, dict[str, Any]] = {}
            for strategy_id, group in train.groupby("strategy_id", sort=False):
                metrics = monthly_metrics(group)
                if metrics["trade_count"] >= wf.selection.min_trades_in_train:
                    train_metrics[str(strategy_id)] = metrics

            if not train_metrics:
                logger.warning("%s: no candidate meets min_trades_in_train", fold.fold_id)
                selected: list[str] = []
            elif wf.mode.upper() == "A":
                selected = list(candidates)
            else:
                ordered = sorted(
                    train_metrics.items(),
                    key=_rank_key(wf.selection.criterion, wf.selection.tie_breakers),
                )
                selected = [strategy for strategy, _ in ordered[: wf.selection.top_n]]

            selected = [strategy for strategy in selected if strategy in train_metrics]
            oos = monthly[
                (monthly["month"] >= oos_start_month) & (monthly["month"] <= oos_end_month)
            ]
            fold_results: list[dict[str, Any]] = []
            oos_rows: list[dict[str, Any]] = []
            for strategy_id in selected:
                strategy_oos = oos[oos["strategy_id"] == strategy_id].sort_values("month")
                metrics = monthly_metrics(strategy_oos)
                fold_results.append(
                    {
                        "fold_id": fold.fold_id,
                        "strategy_id": strategy_id,
                        "selected": True,
                        "train_metrics": train_metrics[strategy_id],
                        "oos_metrics": metrics,
                    }
                )
                for row in strategy_oos.itertuples(index=False):
                    oos_rows.append(
                        {
                            "fold_id": fold.fold_id,
                            "strategy_id": strategy_id,
                            "month": row.month,
                            "monthly_return": float(row.monthly_return),
                            "trade_count": int(row.trade_count),
                        }
                    )
                if metrics["total_return"] is not None and metrics["total_return"] > 0:
                    survival_hits += 1
                survival_total += 1

            if selected:
                selected_oos = oos[oos["strategy_id"].isin(selected)]
                if not selected_oos.empty:
                    portfolio = selected_oos.groupby("month", as_index=False).agg(
                        monthly_return=("monthly_return", "mean"),
                        trade_count=("trade_count", "sum"),
                    )
                    portfolio_parts.append(portfolio)

            write_wfo_fold(
                self.evaluation_db_path,
                run_id=run_id,
                fold={
                    "fold_id": fold.fold_id,
                    "train_start": fold.train_start.isoformat(),
                    "train_end": fold.train_end.isoformat(),
                    "oos_start": fold.oos_start.isoformat(),
                    "oos_end": fold.oos_end.isoformat(),
                    "selected_strategy_ids": selected,
                    "train_metrics": {
                        strategy: train_metrics[strategy] for strategy in selected
                    },
                },
                fold_results=fold_results,
                oos_monthly=oos_rows,
            )
            fold_summaries.append(
                {
                    **fold.to_dict(),
                    "selected": selected,
                    "oos_metrics": fold_results[0]["oos_metrics"] if fold_results else None,
                }
            )

        aggregate = (
            monthly_metrics(pd.concat(portfolio_parts, ignore_index=True))
            if portfolio_parts
            else monthly_metrics(pd.DataFrame())
        )
        survival_rate = (
            survival_hits / survival_total if survival_total else None
        )
        finalize_wfo_run(
            self.evaluation_db_path,
            run_id=run_id,
            aggregate_metrics=aggregate,
            fold_count=len(folds),
            candidate_survival_rate=survival_rate,
        )
        summary = {
            "run_id": run_id,
            "experiment_id": experiment_id,
            "mode": wf.mode,
            "fold_count": len(folds),
            "candidate_count": len(candidates),
            "aggregate_oos": aggregate,
            "candidate_survival_rate": survival_rate,
            "folds": fold_summaries,
        }
        logger.info(
            "WFO %s complete: %s folds, aggregate OOS return %s",
            run_id,
            len(folds),
            aggregate.get("total_return"),
        )
        return summary
