# StrategyCombinator

Reproducible research engine for generating, backtesting, storing, filtering and
walk-forward validating large rule-based strategy search spaces. **Not a live
trading bot.**

Phases 1–4 are implemented: data foundation, indicators/rules/generator,
backtesting and monthly metrics, deterministic batches, checkpoints, raw DuckDB
results, filtering, evaluation DuckDB, rolling walk-forward and reporting.
Phase 5 (Kaggle/Colab adapters) is not started.

## Safety rules

- `C:\MarketData` is **read-only**; the engine refuses writes, moves and renames.
- All artifacts stay inside this project.
- No full search is launched locally. Batch workers refuse ranges above
  `execution.safety.max_local_combinations`.
- Raw results are immutable; filtering/evaluation live in a separate database.
- The real CSV ends **2025-01-07**. WFO refuses any evaluation end beyond actual
  dataset coverage.

## Setup (project-local environment)

The global Python was not modified. DuckDB and Numba were installed in
`.venv` with system site packages (NumPy/pandas/PyArrow/PyYAML/pytest already
present):

```powershell
cd C:\Users\Admin\Documents\StrategyCombinator
python -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install numba     # optional accelerator
```

All commands below use the project venv. `python sc.py ...` also works when the
required packages are available to the interpreter.

## Real data workflow (audit already run; approval/conversion not run)

```powershell
.\.venv\Scripts\python.exe sc.py config validate
.\.venv\Scripts\python.exe sc.py data audit
.\.venv\Scripts\python.exe sc.py data approve --note "reviewed Bitstamp BTCUSD 1m"
.\.venv\Scripts\python.exe sc.py data convert --approve --timeframes 1m,5m,15m,1h,4h
```

Audit output: `data_audit/latest.{json,md}`. Current status is `WARN` only
because 19.07% of 1-minute bars have zero volume; coverage is exactly 1.0
(6,847,200 rows, 2012-01-01T00:01Z → 2025-01-07T00:00Z), with no gaps,
duplicates, nulls, OHLC violations or negative volume.

## Search space

```powershell
.\.venv\Scripts\python.exe sc.py search-space size
.\.venv\Scripts\python.exe sc.py search-space manifest
.\.venv\Scripts\python.exe sc.py search-space storage-estimate --months 96
```

The generator computes the exact valid count from constraints, enumerates lazily
with O(1) index lookup and stable IDs (`SC-000000000`). The current config has
1,245 valid combinations; the generator also handles a 1e9-combination probe in
tests without materializing it.

## Synthetic end-to-end experiment

```powershell
# 2,500 daily bars from 2018-06-01 (covers the configured WFO periods)
.\.venv\Scripts\python.exe sc.py data synthetic --out datasets/working/e2e_daily.csv --rows 2500 --interval-seconds 86400 --start 2018-06-01T00:00:00Z

# Plan and inspect batch IDs
.\.venv\Scripts\python.exe sc.py batch plan --experiment demo --dataset datasets/working/e2e_daily.csv --timeframe 1d

# Run every planned batch (repeat with each batch ID printed above)
.\.venv\Scripts\python.exe sc.py batch run --experiment demo --batch-id <BATCH_ID> --dataset datasets/working/e2e_daily.csv --timeframe 1d

# Validate outputs, ingest, filter, WFO, report
.\.venv\Scripts\python.exe sc.py batch validate --experiment demo
.\.venv\Scripts\python.exe sc.py ingest --experiment demo
.\.venv\Scripts\python.exe sc.py experiment status --experiment demo
.\.venv\Scripts\python.exe sc.py filter run --experiment demo
.\.venv\Scripts\python.exe sc.py filter show --run-id <FILTER_RUN_ID>
.\.venv\Scripts\python.exe sc.py wfo run --experiment demo --filter-run <FILTER_RUN_ID>
.\.venv\Scripts\python.exe sc.py report --experiment demo --filter-run <FILTER_RUN_ID> --wfo-run <WFO_RUN_ID>
```

The test suite performs the same pipeline on a reduced synthetic config.

## Commands

| Command | Purpose |
| --- | --- |
| `version`, `config show/validate/paths` | Engine identity and configuration |
| `data audit/validate/approve/convert/synthetic` | Data foundation |
| `search-space size/manifest/storage-estimate` | Exact universe and manifests |
| `backtest synthetic` | Local backtest demo, no database |
| `batch plan/run/validate` | Deterministic non-overlapping batches |
| `ingest` | Checksum-verified raw Parquet → raw DuckDB |
| `raw stats/inspect`, `experiment status` | Progress and raw records |
| `filter run/show` | Rebuildable candidate filtering |
| `wfo run` | Leakage-free rolling walk-forward |
| `report` | JSON/Markdown/CSV + charts |

Exit codes: 0 success, 1 validation/failure, 2 config/usage, 3 market-data
guard, 4 conversion refused.

## Storage and databases

- `databases/raw_results.duckdb`: experiments, batches, result metrics,
  monthly archive catalog. Immutable computation record.
- `databases/evaluation.duckdb`: filter runs, decisions, rankings, WFO folds and
  OOS monthly returns. Rebuildable (`evaluation_storage.reset_evaluation_db`).
- `results/raw_archives/<experiment>/<batch>/`: immutable `results.parquet`,
  `monthly.parquet`, `manifest.json` with SHA-256 checksums.
- Workers never write a database; one ingestion process writes raw DuckDB.
- Monthly returns are the primary data and include zero-trade/flat months.

**Storage warning:** the long-format monthly archive is ~160 bytes/row before
compression. At 900M strategies × 96 months this is far larger than a laptop or
small cloud budget. `search-space storage-estimate` prints the arithmetic; a
wide/compressed monthly layout and budget approval are required before any full
run. No 900M execution is claimed.

## Tests and benchmarks

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe scripts\benchmark.py
```

Tests use synthetic data only and cover schema/audit, indicators, rules,
generator determinism and 1e9 indexing, execution timing, stops/targets,
sizing, fees/slippage, monthly returns and drawdowns, batch planning,
checkpoint resume, raw ingestion idempotency, filtering immutability, WFO
leakage, Parquet validation and a full synthetic CLI pipeline.

## Project layout

```
config/              market, data, indicators, search_space, backtest,
                     filtering, walk_forward, execution
src/strategy_combinator/
  data/ indicators/ strategy_rules/ strategy_generator/ backtesting/
  metrics/ distribution/ execution/ raw_storage/ filtering/
  walk_forward/ evaluation_storage/ reporting/ checkpointing/ cli/
databases/           raw_results.duckdb, evaluation.duckdb
results/             raw_archives, filtered, monthly_performance,
                     walk_forward, final_candidates, benchmarks
datasets/            working, processed
checkpoints/ logs/ scripts/ tests/ docs/ notebooks/
```

See `docs/ARCHITECTURE.md`, `docs/ASSUMPTIONS.md` and
`docs/PHASES234_REPORT.md` for design, assumptions and measured results.
