# StrategyCombinator — architecture

## Design rules

1. **Raw computation is immutable.** Batch outputs and raw results are append-only;
   evaluation and filtering are separate databases that can be rebuilt.
2. **Determinism.** The same `(search_space_version, combination_index)` must always
   yield the same configuration. The same `(dataset_version, engine_version,
   backtest_config_hash)` must always yield the same trade ledger.
3. **Lazy enumeration.** No component may materialize the full combination universe.
4. **Typed boundaries.** Modules exchange frozen dataclasses / `Protocol` interfaces,
   never ad-hoc dicts at module boundaries where shape matters.
5. **Configuration is explicit.** Fees, slippage, capital, risk, execution timing and
   short-selling availability live in YAML and are hashed into experiment metadata.
6. **Workers are independent.** Cloud workers write distinct Parquet files; only one
   ingestion process writes a database file.

## Layers

```
CLI (argparse)
  └── config (YAML → typed dataclasses, canonical hash)
  └── data foundation (schema, audit, validation, conversion, fixtures)
        ├── paths (project layout + read-only market-data guard)
        ├── log (console + file logging)
        └── models (typed records) / interfaces (Protocols)
```

Later phases add, without changing the Phase 1 contracts:

| Package | Responsibility | Status |
| --- | --- | --- |
| `indicators/` | Cached, vectorized indicators with warm-up and Numba option | implemented |
| `strategy_rules/` | Safe expression grammar, entry/exit evaluation | implemented |
| `strategy_generator/` | Deterministic lazy enumeration, exact count, manifests | implemented |
| `backtesting/` | Next-open simulation, intrabar stops, sizing, monthly metrics | implemented |
| `metrics/` | Monthly returns, drawdown, Sharpe/Sortino, trade metrics | implemented |
| `distribution/` | Deterministic batch/index partitioning | implemented |
| `execution/` | Worker, atomic Parquet parts, manifests, validation | implemented |
| `raw_storage/` | Raw DuckDB catalog + checksum-verified ingestion | implemented |
| `checkpointing/` | Atomic checkpoints, part recovery, resume | implemented |
| `filtering/` | Configurable filters, every decision recorded | implemented |
| `evaluation_storage/` | Evaluation DuckDB (rebuildable) | implemented |
| `walk_forward/` | Rolling folds, train-only selection, OOS metrics | implemented |
| `reporting/` | CSV/JSON/Markdown and charts | implemented |

## Phase 1 data flow

```
C:/MarketData/...csv  (read-only, SHA-256)
        │  iter_csv_chunks (bounded memory)
        ▼
  _Accumulator ──► DataAuditReport ──► data_audit/<name>_audit_<ver>.json/.md
        │                                   + latest.json / latest.md
        ▼
  user approval (data approve) ──► data_audit/APPROVED.md (checksum-bound)
        ▼
  data convert --approve ──► datasets/processed/<symbol>/<tf>/data.parquet
                              + manifest.json (version, checksum, rows, coverage)
```

## Key records

- `DataAuditReport`: identity/checksum, schema profile, timestamp diagnostics,
  gaps, OHLC violations, volume diagnostics, per-check PASS/WARN/FAIL.
- `DatasetManifest`: dataset version, checksum, row count, coverage bounds,
  source lineage, engine version.
- `BatchSpec`: experiment/batch IDs, search-space version, half-open index range.
- `AppConfig`: typed configuration + `config_hash` → `config_version`.

## Determinism chain (Phase 2+)

```
config_hash ──► search_space_version ──► combination_index ──► strategy_id
dataset_version + engine_version + backtest assumptions ──► result record
```

Evaluation records reference raw `strategy_id` values; they never mutate raw rows.

## Memory/performance constraints

- Audit and conversion stream in `chunk_rows` batches; no full-file loads required.
- Phase 1 scans 342 MB in a few chunks; all reductions are NumPy aggregations.
- Backtesting will reuse cached indicator arrays across strategies sharing parameters.
- GPU acceleration is not assumed; Numba is optional and benchmarked before adoption.
