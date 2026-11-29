# Phases 2–4 report

Status: implemented and tested on synthetic data. No full search, cloud job or
real-data backtest was launched. Real data approval/conversion was not run.

## Implemented modules

| Area | Files | Responsibility |
| --- | --- | --- |
| Indicators | `indicators/core.py`, `provider.py` | RSI, SMA, EMA, MACD, ATR, Bollinger; warm-up; no look-ahead; LRU cache with byte cap; optional Numba loops |
| Rules | `strategy_rules/expr.py` | Safe parser/evaluator; AND/OR/NOT, comparisons, arithmetic, cross_up/down/above/under/below, shift, min/max |
| Generator | `strategy_generator/generator.py` | Constraint-grouped mixed-radix enumeration, exact count, stable IDs, O(1) index lookup, 1e9-scale probe |
| Backtest | `backtesting/simulator.py`, `models.py` | Next-open fills, intrabar stop/target priority, long/short, fixed-fraction/risk sizing, fees/slippage/borrow, zero-volume entry guard, trade ledger |
| Metrics | `metrics/performance.py` | Monthly equity/returns/drawdown, Sharpe/Sortino, profit factor, expectancy, consecutive months, yearly compounding |
| Batches | `distribution/batches.py` | Deterministic half-open ranges, non-overlap validation, worker assignment, 900M plan |
| Checkpoints | `checkpointing/store.py` | Atomic JSON, part checksums, resume, config/dataset identity checks |
| Execution | `execution/worker.py`, `archives.py` | Per-checkpoint Parquet parts, final immutable archives, manifests, validation |
| Raw DB | `raw_storage/db.py` | DuckDB experiments/batches/results/monthly catalog; checksum-verified idempotent ingestion |
| Filtering | `filtering/engine.py` | Configurable thresholds, every decision recorded, rejection reasons, rankings |
| Evaluation DB | `evaluation_storage/db.py` | Filter runs/decisions/rankings, WFO runs/folds/OOS monthly; rebuildable |
| WFO | `walk_forward/engine.py` | Rolling folds, train-only selection, frozen config, OOS monthly, survival, coverage guard |
| Reporting | `reporting/report.py` | JSON/Markdown/CSV, candidates, monthly series, PNG chart |
| CLI | `cli/main.py` | All phase 2–4 commands |

## Verification

```
161 passed in 23.04s
```

Coverage includes: indicator references/warm-up/no-lookahead, rule grammar,
deterministic 1e9 indexing, constraint counts, duplicate prevention, next-open
execution, stops/targets/priority, fees/slippage/borrow, sizing, monthly
returns and drawdowns, flat months, batch non-overlap, checkpoint resume after
simulated termination, raw ingestion idempotency, database separation,
filtering reruns, WFO leakage mutation test, dataset-coverage refusal and the
complete CLI synthetic pipeline (plan → run → validate → ingest → filter → WFO
→ report).

## Benchmarks (measured, 200,000 one-minute synthetic bars)

Source: `results/benchmarks/benchmark_20261129T134908Z.json`.

| Metric | Result |
| --- | --- |
| RSI (Numba) | 0.00178 s |
| RSI (Python loop projection) | 0.171 s |
| Numba speed-up | 96.1× |
| Backtest mean per config | 0.436 s |
| Backtest configs/s (single process) | 2.29 |
| Backtest bars/s | 458,311 |
| Generator lookups/s (1e9 probe) | 115,044 |

At ~0.44 s/config for 200k bars, 900M configurations are a distributed-compute
problem, not a laptop task. No runtime promise is made.

## Storage estimate for 900M × 96 months

`sc.py search-space storage-estimate --combinations 900000000 --months 96`:

| Layout | Uncompressed | 2× compressed | 4× compressed |
| --- | ---: | ---: | ---: |
| Wide monthly float32 | 321.9 GB | — | — |
| Wide monthly float64 | 643.7 GB | — | — |
| Long monthly rows | 12.87 TB | 6.44 TB | 3.22 TB |
| Result rows (300 B) | 251.5 GB | 125.7 GB | 62.9 GB |

The current long-format monthly archive is correct but not viable at 900M
without a budget or a wide/compressed layout. This is a deliberate blocker; the
engine reports it before a full run.

## Real dataset facts

- 6,847,200 rows, 2012-01-01T00:01Z → **2025-01-07T00:00Z**, coverage 1.0.
- 0 gaps/duplicates/nulls/OHLC violations; 19.07% zero-volume candles.
- WFO evaluation is therefore limited to 2023-01-01 → 2025-01-07 (five folds,
  the last one partial). The original 2025-12-31 plan is not claimed.

## Unresolved blockers

1. **Monthly storage at 900M** (3.2–6.4 TB long format): decide budget vs a
   wide Parquet/float32 layout before any full run.
2. **Raw result table scale**: 900M rows in DuckDB is 63–251 GB; consider a
   Parquet-backed view/catalog instead of a physical results table.
3. **Compute fleet**: measured single-process throughput requires distributed
   workers; no cloud adapters exist yet (Phase 5).
4. **Zero-volume bars** (19.07%): entries are skipped on zero-volume fill bars;
   exits are still simulated for risk control. This assumption needs review.
5. **Search-space size**: the configured templates produce 1,245 combinations;
   the 900M target requires a larger explicit grammar/grid (generator is ready).
6. **GPU**: not used or benchmarked; the workload is branch-heavy and the
   RTX 3050 is not the production target.
7. **WFO mode A** is implemented but only mode B is exercised by tests.

## Exact commands

```powershell
cd C:\Users\Admin\Documents\StrategyCombinator
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe scripts\benchmark.py
.\.venv\Scripts\python.exe sc.py config validate
.\.venv\Scripts\python.exe sc.py search-space size
.\.venv\Scripts\python.exe sc.py search-space storage-estimate --combinations 900000000 --months 96
```

Synthetic pipeline commands are in `README.md`.

Phase 5 was not started.
