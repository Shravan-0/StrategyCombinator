# Phase 1 report — foundation and data audit

> Historical report. Phases 2–4 superseded the "Phase 2 not started" status;
> see `docs/PHASES234_REPORT.md` for the current implementation state.

Status: **complete, awaiting dataset approval before conversion.** No Phase 2
module was started, no backtest/parameter search was run, and nothing in
`C:\MarketData` was modified.

## 1. Existing project inspected

The project directory existed with 10 empty directories and **zero files**:

`backtests/`, `checkpoints/`, `config/`, `datasets/`, `data_audit/`, `logs/`,
`notebooks/`, `results/`, `scripts/`, `walk_forward/`.

All were reused. Added: `src/`, `databases/`, `docs/`, `tests/`,
`results/{raw_archives,filtered,monthly_performance,walk_forward,final_candidates}/`,
`datasets/{working,processed}/`.

## 2. Architecture and module responsibilities

Layer order: CLI → typed config → data foundation → (future) indicators/rules/
generator → backtest → metrics → storage → distribution → filtering/WFO.

Implemented in Phase 1:

| Module | Responsibility |
| --- | --- |
| `config.py` | YAML loading, typed parsing, cross-field safety checks, canonical SHA-256 config version |
| `models.py` | Frozen records: audit report, dataset manifest, batch range, checks |
| `paths.py` | Project layout; read-only guard that refuses any `C:\MarketData` write |
| `log.py` | Idempotent console + file logging (project `logs/` only) |
| `interfaces.py` | Protocol boundaries for generator, indicators, backtest, archives, WFO |
| `data/schema.py` | Canonical OHLCV schema, timestamp parsing (epoch s/ms/µs, ISO), chunk readers, SHA-256 |
| `data/audit.py` | Streaming audit: ordering, duplicates, gaps, alignment, nulls, OHLC, prices, volume |
| `data/report.py` | JSON + Markdown audit reports; `latest.*` pointers |
| `data/validation.py` | CSV/Parquet validation and versioned manifests |
| `data/transform.py` | UTC epoch-aligned OHLCV aggregation; explicit incomplete-bar policy |
| `data/convert.py` | Two-step approval gate; atomic Parquet conversion; manifests |
| `data/fixtures.py` | Deterministic synthetic OHLCV with injectable defects |
| `cli/main.py` | Phase 1 CLI commands, JSON output, safe exit codes |

Not implemented (by design, no placeholder logic): indicators, rules, generator,
backtesting, metrics, distribution, raw/evaluation storage, filtering, WFO,
reporting, checkpointing, cloud adapters.

## 3. Created files

Root: `pyproject.toml`, `requirements.txt`, `requirements-dev.txt`, `README.md`,
`.gitignore`, `sc.py`.

Config: `config/{market,data,indicators,search_space,backtest,filtering,walk_forward,execution}.yaml`.

Package: `src/strategy_combinator/{__init__,__main__,version,errors,models,config,paths,log,interfaces}.py`,
`src/strategy_combinator/cli/{__init__,main}.py`,
`src/strategy_combinator/data/{__init__,schema,audit,report,validation,transform,convert,fixtures}.py`.

Tests: `tests/conftest.py`, `tests/test_{audit,cli,config,convert,fixtures,paths,schema,transform}.py` (79 tests).

Docs/scripts: `docs/ARCHITECTURE.md`, `docs/ASSUMPTIONS.md`, `scripts/run_tests.py`,
`scripts/run_audit.py`.

Structure markers (`.gitkeep`) in empty required directories; generated audit
reports and logs are untracked by `.gitignore`.

## 4. Dependency configuration

`requirements.txt` (all present in the user's Python 3.13 environment):

```
numpy>=1.26,<3
pandas>=2.1,<4
pyarrow>=14,<27
PyYAML>=6,<7
```

`requirements-dev.txt`: `pytest>=8`.

Deliberately **not** installed or required yet:

| Package | Phase | Python 3.13 note |
| --- | --- | --- |
| `duckdb>=1.1` | 3 | cp313 wheels exist from 1.1; verify in an isolated venv before adding |
| `numba>=0.61` | 2 (optional) | 0.61+ supports 3.13; keep a pure-NumPy fallback |
| `pydantic>=2` | not needed | Avoided; stdlib dataclasses used instead |
| `typer/click` | not needed | Avoided; stdlib argparse used |
| `polars` | not needed | PyArrow/pandas cover Phase 1 |

No package installation and no global environment change was performed.

## 5. Market-data protection

- Every market file is opened through `open_readonly`/`assert_market_readonly`,
  which rejects any path outside `C:\MarketData` for guarded operations and any
  write/append/update mode inside it.
- The audit opens the CSV in binary read mode, computes SHA-256, writes only to
  `data_audit/` and `logs/`.
- Conversion is blocked by both a checksum-bound approval marker and an explicit
  `--approve` flag; it also refuses output paths under `C:\MarketData`.
- Tests include guard tests for `wb`, `ab`, `r+b`, `xb` modes.

## 6. Real audit result

Command: `python sc.py data audit` (3–4 s, streaming, read-only)

| Field | Value |
| --- | --- |
| Status | `WARN` (only zero-volume ratio) |
| Rows | 6,847,200 |
| Range | 2012-01-01T00:01:00Z → 2025-01-07T00:00:00Z |
| Expected bars | 6,847,200 (coverage 1.00000000) |
| Missing bars / gaps | 0 / 0 |
| Duplicate rows | 0 |
| Out-of-order rows | 0 |
| Misaligned intervals | 0 |
| Null values | 0 |
| OHLC violations | 0 |
| Negative volume | 0 |
| Zero-volume candles | 1,305,607 (19.07%) |
| Longest zero-volume run | 6,472 bars |
| Price range | 3.80 → 108,364.00 |
| SHA-256 | `649049e2bdfa7ed2e136ff68348d74e2267f64d6ea728ed861f78c01c78a7adb` |
| Dataset version | `ds-649049e2bdfa7ed2-6847200` |

Reports: `data_audit/latest.{json,md}` and versioned copies.

## 7. Tests

Command: `python -m pytest` (or `python scripts\run_tests.py`).

```
79 passed in ~3 s
```

Breakdown: audit 15, CLI 9, config 14, conversion 8, fixtures 6, paths 7,
schema 11, transform 9. No market-data scan and no parameter search is performed
by the suite.

## 8. Phase 1 acceptance check

- [x] Config parsing, cross-validation, canonical hashing
- [x] Typed models and module interfaces
- [x] Read-only streaming audit + JSON/Markdown reports
- [x] Checksums and dataset versioning
- [x] CSV and Parquet readers/validation
- [x] Correct OHLCV aggregation for 1m/5m/15m/1h/4h with incomplete-bar policy
- [x] Checksum-bound approval gate and atomic Parquet conversion
- [x] Deterministic synthetic fixtures
- [x] CLI with safe exit codes and index/path guards (index safety starts Phase 2)
- [x] Automated tests
- [x] Architecture and assumption documentation

## 9. Unresolved issues / decisions required

1. **Dataset approval is intentionally not granted.** Conversion must not run
   until the user reviews `data_audit/latest.md` and runs `data approve`.
2. **Coverage vs research plan.** The file ends **2025-01-07**, not 2025-12-31.
   `config/walk_forward.yaml` still requests `evaluation_end: 2025-12-31`.
   Either change the evaluation end to 2025-01-07 or obtain the missing 2025
   data. The 2015–2022 discovery window is fully covered.
3. **Zero-volume illiquidity.** 19.07% of 1-minute bars have zero volume, with a
   continuous run of 6,472 bars. Execution assumptions must decide whether
   fills are forbidden in zero-volume bars and whether 1m is the right base
   timeframe; this materially affects backtest realism.
4. **Storage sizing for ~900M configurations is unresolved.** Storing 96 monthly
   returns per configuration as float32 is ~346 GB before compression, plus
   metrics/configuration columns. A compressed Parquet partitioning and budget
   design is required before any full run (Phase 3/4). No timing claim is made.
5. **Exact search-space size is not yet computed.** It is a Phase 2 generator
   deliverable; no assumed 900M figure is hardcoded as truth.
6. **Optional dependencies** (`duckdb`, `numba`) remain uninstalled; verify
   Python 3.13 wheels in an isolated venv before Phase 2/3 adoption.
7. Cloud adapters (Kaggle/Colab) and checkpoint/resume are Phase 3/5, not built.

## 10. Next step

User review and approval:

```powershell
python sc.py data audit          # already run; inspect data_audit/latest.md
python sc.py data approve --note "reviewed Bitstamp BTCUSD 1m"
python sc.py data convert --approve --timeframes 1m,5m,15m,1h,4h
```

Phase 2 will not start until approval is given.
