"""Audit report rendering: machine-readable JSON plus a human review Markdown file."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from ..models import DataAuditReport


@dataclass(frozen=True)
class AuditReportPaths:
    json_path: Path
    markdown_path: Path
    latest_json: Path | None
    latest_markdown: Path | None


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")[:80]


def _markdown(report: DataAuditReport) -> str:
    t = report.timestamps
    lines = [
        f"# Data audit — {Path(report.identity.source_path).name}",
        "",
        f"- **Status:** `{report.status}`",
        f"- **Dataset version:** `{report.identity.dataset_version}`",
        f"- **SHA-256:** `{report.identity.sha256}`",
        f"- **Size:** {report.identity.size_bytes:,} bytes",
        f"- **Generated:** {report.generated_utc}",
        f"- **Engine:** {report.engine_version} / audit {report.audit_version}",
        "",
        "## Coverage",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| First bar (UTC) | {t.first_utc} |",
        f"| Last bar (UTC) | {t.last_utc} |",
        f"| Actual rows | {t.actual_bars:,} |",
        f"| Expected bars | {t.expected_bars:,} |",
        f"| Missing bars | {t.missing_bars:,} |",
        f"| Coverage ratio | {t.coverage_ratio:.8f} |",
        f"| Duplicate rows | {t.duplicate_rows:,} |",
        f"| Out-of-order rows | {t.out_of_order_rows:,} |",
        f"| Misaligned intervals | {t.misaligned_interval_rows:,} |",
        f"| Fractional timestamps | {t.fractional_timestamp_rows:,} |",
        f"| Null timestamps | {t.null_timestamps:,} |",
        "",
        "## Checks",
        "",
        "| Check | Status | Detail |",
        "| --- | --- | --- |",
    ]
    for check in report.checks:
        lines.append(f"| {check.name} | {check.status} | {check.message} |")

    lines += ["", "## Volume", "", f"- Negative rows: {report.volume.negative_rows:,}"]
    lines.append(f"- Zero-volume candles: {report.volume.zero_rows:,} ({report.volume.zero_ratio:.2%})")
    lines.append(f"- Longest zero-volume run: {report.volume.max_zero_run_bars:,} bars")
    lines.append(f"- Null/non-finite volume rows: {report.volume.null_volume_rows:,}")

    lines += ["", "## OHLC consistency", ""]
    o = report.ohlc
    lines += [
        f"- high < low: {o.high_below_low:,}",
        f"- high < open: {o.high_below_open:,}",
        f"- high < close: {o.high_below_close:,}",
        f"- low > open: {o.low_above_open:,}",
        f"- low > close: {o.low_above_close:,}",
        f"- non-positive prices: {o.nonpositive_price:,}",
        f"- non-finite prices: {o.nonfinite_price:,}",
    ]

    if report.gaps.largest_gaps:
        lines += ["", "## Largest gaps", "", "| Gap start (UTC) | Gap end (UTC) | Missing bars |", "| --- | --- | --- |"]
        for gap in report.gaps.largest_gaps:
            lines.append(f"| {gap.start_utc} | {gap.end_utc} | {gap.missing_bars:,} |")

    lines += [
        "",
        "## Column profile",
        "",
        "| Column | Dtype | Nulls | Min | Max |",
        "| --- | --- | --- | --- | --- |",
    ]
    for col in report.schema.columns:
        lines.append(
            f"| {col.name} | {col.dtype} | {col.null_count:,} | {col.min_value} | {col.max_value} |"
        )

    lines += [
        "",
        "## Method notes",
        "",
        "- The source file was opened read-only; no rows were modified, filled or deleted.",
        "- Timestamps are interpreted as UTC epoch seconds unless the detected format says otherwise.",
        "- Missing bars are counted from timestamp differences and are preserved, not synthesized.",
        "- Coverage = (expected bars - missing bars) / expected bars.",
        "- Zero-volume candles are valid observations in this dataset and are only flagged.",
        "",
    ]
    if report.issues:
        lines += ["## Issues", ""] + [f"- {issue}" for issue in report.issues] + [""]
    return "\n".join(lines)


def write_audit_report(
    report: DataAuditReport,
    output_dir: Path,
    basename: str | None = None,
    write_latest: bool = True,
) -> AuditReportPaths:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = _slug(basename or Path(report.identity.source_path).stem)
    if not basename:
        stem = f"{stem}_audit_{report.identity.dataset_version.split('-')[1]}"
    json_path = output_dir / f"{stem}.json"
    markdown_path = output_dir / f"{stem}.md"

    json_path.write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    markdown_path.write_text(_markdown(report), encoding="utf-8")

    latest_json = latest_md = None
    if write_latest:
        latest_json = output_dir / "latest.json"
        latest_md = output_dir / "latest.md"
        latest_json.write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")
        latest_md.write_text(markdown_path.read_text(encoding="utf-8"), encoding="utf-8")

    return AuditReportPaths(json_path, markdown_path, latest_json, latest_md)
