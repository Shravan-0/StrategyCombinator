"""Research reports: machine-readable summaries, CSVs and charts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from ..config import AppConfig
from ..errors import DataError
from ..evaluation_storage import filter_run_ids, filter_run_summary, ranking_frame, wfo_run_summary
from ..log import get_logger
from ..raw_storage import experiment_status, load_monthly

logger = get_logger("reporting")


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")


def _chart(monthly: pd.DataFrame, top_ids: list[str], path: Path) -> bool:
    if monthly.empty or not top_ids:
        return False
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # pragma: no cover - optional
        return False

    figure, (upper, middle, lower) = plt.subplots(
        3, 1, figsize=(11, 10), sharex=False
    )
    for strategy_id in top_ids[:5]:
        subset = monthly[monthly["strategy_id"] == strategy_id].sort_values("month")
        if subset.empty:
            continue
        equity = (1.0 + subset["monthly_return"]).cumprod()
        upper.plot(subset["month"], equity, label=strategy_id, linewidth=1.2)
        drawdown = equity / equity.cummax() - 1.0
        lower.plot(subset["month"], drawdown, label=strategy_id, linewidth=1.0)
    top = monthly[monthly["strategy_id"] == top_ids[0]].sort_values("month")
    if not top.empty:
        middle.bar(top["month"], top["monthly_return"], color="#4c72b0", width=0.8)
    upper.set_title("Cumulative monthly return (top candidates)")
    upper.set_ylabel("Growth of 1")
    upper.legend(fontsize=8)
    upper.grid(alpha=0.3)
    middle.set_title(f"Monthly returns — {top_ids[0]}")
    middle.set_ylabel("Return")
    middle.grid(alpha=0.3)
    lower.set_title("Drawdown from monthly peaks")
    lower.set_ylabel("Drawdown")
    lower.grid(alpha=0.3)
    step = max(1, len(top["month"].unique()) // 12) if not top.empty else 1
    middle.set_xticks(range(0, len(top), step))
    middle.set_xticklabels(top["month"].tolist()[::step], rotation=45, ha="right")
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)
    return True


def build_report(
    config: AppConfig,
    *,
    experiment_id: str,
    output_dir: str | Path,
    filter_run_id: str | None = None,
    wfo_run_id: str | None = None,
    top_n: int = 10,
) -> dict[str, Any]:
    raw_db = str(config.execution.storage.raw_database)
    evaluation_db = str(config.execution.storage.evaluation_database)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    status = experiment_status(raw_db, experiment_id)
    if filter_run_id is None:
        runs = filter_run_ids(evaluation_db, experiment_id)
        filter_run_id = runs[-1] if runs else None
    filter_summary = filter_run_summary(evaluation_db, filter_run_id) if filter_run_id else None
    rankings = (
        ranking_frame(evaluation_db, filter_run_id, limit=top_n)
        if filter_run_id
        else pd.DataFrame()
    )
    if not rankings.empty:
        rankings.to_csv(destination / "candidates.csv", index=False)
        rankings.to_parquet(destination / "candidates.parquet", index=False)

    top_ids = rankings["strategy_id"].tolist() if not rankings.empty else []
    monthly = (
        load_monthly(raw_db, experiment_id, strategy_ids=top_ids) if top_ids else pd.DataFrame()
    )
    if not monthly.empty:
        monthly.sort_values(["strategy_id", "month"]).to_csv(
            destination / "monthly_returns.csv", index=False
        )
        monthly.sort_values(["strategy_id", "month"]).to_parquet(
            destination / "monthly_returns.parquet", index=False
        )
    chart_path = destination / "performance.png"
    chart_written = _chart(monthly, top_ids, chart_path)

    wfo_summary = None
    if wfo_run_id:
        try:
            wfo_summary = wfo_run_summary(evaluation_db, wfo_run_id)
        except KeyError as exc:
            raise DataError(f"walk-forward run not found: {wfo_run_id}") from exc

    summary = {
        "experiment": status,
        "filter_run": filter_summary,
        "top_candidates": rankings.to_dict("records") if not rankings.empty else [],
        "walk_forward": wfo_summary,
        "chart": str(chart_path) if chart_written else None,
        "generated_utc": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc
        ).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    _write_json(destination / "summary.json", summary)

    lines = [
        f"# Experiment report — {experiment_id}",
        "",
        f"- Dataset version: `{status['dataset_version']}`",
        f"- Planned combinations: {status['total_combinations']:,}",
        f"- Result rows: {status['result_rows']:,}",
        f"- Completed results: {status['completed_results']:,}",
        f"- Batches: {status['batches_by_status']}",
        "",
    ]
    if filter_summary:
        lines += [
            "## Filtering",
            "",
            f"- Run: `{filter_summary['run_id']}`",
            f"- Evaluated: {int(filter_summary['total_evaluated']):,}",
            f"- Passed: {int(filter_summary['passed_count']):,}",
            f"- Rejected: {int(filter_summary['rejected_count']):,}",
            "",
        ]
        if not rankings.empty:
            lines += ["### Top candidates", "", "| Rank | Strategy | Score |", "| --- | --- | --- |"]
            for row in rankings.itertuples(index=False):
                lines.append(f"| {int(row.rank)} | {row.strategy_id} | {row.score:.6g} |")
            lines.append("")
    if wfo_summary:
        summary_metrics = wfo_summary.get("summary", {})
        try:
            aggregate = json.loads(summary_metrics.get("aggregate_metrics_json", "{}"))
        except (TypeError, ValueError):
            aggregate = {}
        lines += [
            "## Walk-forward",
            "",
            f"- Run: `{wfo_summary['run']['run_id']}`",
            f"- Folds: {len(wfo_summary['folds'])}",
            f"- Aggregate OOS total return: {aggregate.get('total_return')}",
            f"- Aggregate OOS max drawdown: {aggregate.get('max_drawdown')}",
            "",
        ]
    if chart_written:
        lines += [f"![Performance]({chart_path.name})", ""]
    (destination / "report.md").write_text("\n".join(lines), encoding="utf-8")
    logger.info("report written to %s", destination)
    return summary
