"""Configurable candidate filtering. Raw results are read-only."""

from __future__ import annotations

import json
import math
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from ..config import AppConfig, FilteringConfig
from ..errors import DataError
from ..evaluation_storage import (
    finalize_filter_run,
    start_filter_run,
    write_filter_decisions,
)
from ..log import get_logger
from ..models import iso_utc
from ..raw_storage import iter_results, result_count
from ..strategy_generator import canonical_json

logger = get_logger("filtering")

# result column, comparison, threshold attribute, human label
CRITERIA: tuple[tuple[str, str, str, str], ...] = (
    ("trade_count", ">=", "min_trade_count", "trade_count"),
    ("completed_months", ">=", "min_completed_months", "completed_months"),
    ("monthly_activity_ratio", ">=", "min_monthly_activity_ratio", "monthly_activity_ratio"),
    ("total_net_return", ">=", "min_total_net_return", "total_net_return"),
    ("mean_monthly_return", ">=", "min_avg_monthly_return", "mean_monthly_return"),
    ("max_drawdown", "<=", "max_drawdown", "max_drawdown"),
    ("profit_factor", ">=", "min_profit_factor", "profit_factor"),
    ("sharpe", ">=", "min_sharpe", "sharpe"),
    ("sortino", ">=", "min_sortino", "sortino"),
    ("profitable_month_ratio", ">=", "min_profitable_month_ratio", "profitable_month_ratio"),
    ("max_consecutive_losing_months", "<=", "max_consecutive_losing_months", "max_consecutive_losing_months"),
    ("data_coverage_ratio", ">=", "min_data_coverage_ratio", "data_coverage_ratio"),
)

_METRIC_ALIASES = {
    "avg_monthly_return": "mean_monthly_return",
    "average_monthly_return": "mean_monthly_return",
    "total_return": "total_net_return",
    "net_return": "total_net_return",
    "drawdown": "max_drawdown",
    "trades": "trade_count",
    "sharpe_ratio": "sharpe",
    "sortino_ratio": "sortino",
    "profit_factor_monthly": "profit_factor",
}

_SAFE_METRICS = {
    row[0] for row in CRITERIA
} | {
    "status",
    "valid_execution",
    "win_rate",
    "expectancy",
    "final_equity",
    "fees",
    "slippage",
    "exposure",
}


def metric_name(name: str) -> str:
    return _METRIC_ALIASES.get(name, name)


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return math.isnan(float(value))
    except (TypeError, ValueError):
        return False


@dataclass(frozen=True)
class FilterDecision:
    strategy_id: str
    combination_index: int
    decision: str
    passed_criteria: tuple[str, ...]
    failed_criteria: tuple[str, ...]
    rejection_reasons: tuple[str, ...]
    metrics: Mapping[str, Any]

    def to_row(self) -> dict[str, Any]:
        return {
            "strategy_id": self.strategy_id,
            "combination_index": self.combination_index,
            "decision": self.decision,
            "passed_criteria": list(self.passed_criteria),
            "failed_criteria": list(self.failed_criteria),
            "rejection_reasons": list(self.rejection_reasons),
            "metrics_json": canonical_json(self.metrics),
            "metrics": dict(self.metrics),
        }


class FilterEngine:
    def __init__(self, config: AppConfig, raw_db_path: str | Path, evaluation_db_path: str | Path) -> None:
        self.config = config
        self.filter_config: FilteringConfig = config.filtering
        self.raw_db_path = Path(raw_db_path)
        self.evaluation_db_path = Path(evaluation_db_path)

    def evaluate_row(self, row: Mapping[str, Any]) -> FilterDecision:
        passed: list[str] = []
        failed: list[str] = []
        reasons: list[str] = []
        thresholds = self.filter_config.thresholds

        status = str(row.get("status", "FAILED"))
        if status != "COMPLETED":
            failed.append("status")
            reasons.append(f"execution status is {status}")
        else:
            passed.append("status")

        if thresholds.require_valid_execution:
            if bool(row.get("valid_execution")):
                passed.append("valid_execution")
            else:
                failed.append("valid_execution")
                reasons.append("execution invalid")

        if thresholds.require_no_nan_metrics:
            missing = []
            for column, _, _, label in CRITERIA:
                value = row.get(column)
                if _is_missing(value):
                    missing.append(label)
            if missing:
                failed.append("no_nan_metrics")
                reasons.append(f"missing metrics: {sorted(set(missing))}")
            else:
                passed.append("no_nan_metrics")

        for column, comparison, attribute, label in CRITERIA:
            threshold = getattr(thresholds, attribute)
            value = row.get(column)
            if _is_missing(value):
                failed.append(label)
                reasons.append(f"{label} is missing")
                continue
            ok = value >= threshold if comparison == ">=" else value <= threshold
            if ok:
                passed.append(label)
            else:
                failed.append(label)
                reasons.append(f"{label}={float(value):.6g} violates {comparison}{threshold:g}")

        total_checks = len(passed) + len(failed)
        if self.filter_config.mode == "score_threshold":
            ratio = len(passed) / total_checks if total_checks else 0.0
            decision = "PASS" if ratio >= self.filter_config.min_pass_ratio and status == "COMPLETED" else "REJECT"
        else:
            decision = "PASS" if not failed else "REJECT"

        metrics = {name: row.get(name) for name in _SAFE_METRICS if name in row}
        return FilterDecision(
            strategy_id=str(row["strategy_id"]),
            combination_index=int(row["combination_index"]),
            decision=decision,
            passed_criteria=tuple(passed),
            failed_criteria=tuple(failed),
            rejection_reasons=tuple(reasons),
            metrics=metrics,
        )

    def _ranking_sql(self) -> tuple[str, str]:
        ranking = self.filter_config.ranking
        names = [metric_name(ranking.primary)] + [metric_name(name) for name in ranking.tie_breakers]
        for name in names:
            if name not in _SAFE_METRICS and name not in {row[0] for row in CRITERIA}:
                raise DataError(f"unsafe or unknown ranking metric: {name}")
        directions = list(ranking.direction)
        if len(directions) != len(names):
            raise DataError("ranking direction length does not match metrics")
        pieces = []
        for name, direction in zip(names, directions):
            sql_dir = "DESC" if direction == "desc" else "ASC"
            pieces.append(f"{name} {sql_dir} NULLS LAST")
        return ", ".join(pieces), names[0]

    def run(
        self,
        experiment_id: str,
        *,
        run_id: str | None = None,
        chunk_rows: int = 50_000,
        limit: int | None = None,
    ) -> dict[str, Any]:
        run_id = run_id or f"filter-{iso_utc().replace(':', '').replace('-', '')}-{uuid.uuid4().hex[:8]}"
        order_by, score = self._ranking_sql()
        thresholds = self.filter_config.thresholds.__dict__
        start_filter_run(
            self.evaluation_db_path,
            run_id=run_id,
            experiment_id=experiment_id,
            filter_version=self.filter_config.version,
            config_hash=self.config.config_hash,
            thresholds={"mode": self.filter_config.mode, **thresholds},
            raw_db_path=str(self.raw_db_path),
        )
        total = passed = rejected = 0
        try:
            for frame in iter_results(self.raw_db_path, experiment_id, chunk_rows=chunk_rows):
                decisions = []
                for row in frame.to_dict("records"):
                    decision = self.evaluate_row(row)
                    decisions.append(decision.to_row())
                    total += 1
                    if decision.decision == "PASS":
                        passed += 1
                    else:
                        rejected += 1
                    if limit is not None and total >= limit:
                        break
                write_filter_decisions(self.evaluation_db_path, run_id, decisions)
                if limit is not None and total >= limit:
                    break
            finalize_filter_run(
                self.evaluation_db_path,
                run_id,
                total_evaluated=total,
                passed_count=passed,
                rejected_count=rejected,
                order_by_sql=order_by,
                score_sql=score,
            )
        except Exception:
            logger.exception("filter run %s failed", run_id)
            raise
        summary = {
            "run_id": run_id,
            "experiment_id": experiment_id,
            "total_evaluated": total,
            "passed": passed,
            "rejected": rejected,
            "filter_version": self.filter_config.version,
            "raw_results_available": result_count(self.raw_db_path, experiment_id),
        }
        logger.info("filter %s: %s passed / %s evaluated", run_id, passed, total)
        return summary
