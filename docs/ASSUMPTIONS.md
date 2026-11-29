# Documented assumptions

Every assumption is explicit and hashed into experiment metadata where it can
affect results. Change one only by changing configuration and re-running.

## A1 — Source immutability
`C:\MarketData` is read-only. The engine opens market files only in binary read
mode (`open_readonly` / `assert_market_readonly`) and writes all artifacts inside
`StrategyCombinator/`. No script fills, deletes or repairs source candles.

## A2 — Timestamp semantics
The Bitstamp CSV `timestamp` column is **epoch seconds**. Epoch timestamps are
UTC by definition. ISO-8601 input would require a timezone or explicit
`assume_utc_if_naive: true`. All bucket boundaries are UTC.

## A3 — Missing candles
Gaps are detected from timestamp differences and **preserved**. The engine never
synthesizes candles. `missing_data.policy` controls whether a run warns
(`preserve`), refuses (`reject` below `min_coverage_ratio`) or treats gaps as
non-tradable (`drop_gaps` in resampling only). Zero-volume candles are present
observations unless `zero_volume_policy: drop` is explicitly configured; the
audit raises a WARN when their share exceeds `zero_volume_warn_ratio` (10%).
Entries whose fill bar has zero volume are skipped by the simulator
(`avoid_zero_volume_fills`); exits are still processed for risk control.

## A4 — Incomplete higher-timeframe bars
A bucket is complete only when it contains exactly
`timeframe_seconds / expected_interval_seconds` source bars. By default,
incomplete buckets (including the partial final bucket) are dropped, not
forward-filled. `keep_flagged` retains them with `is_complete = false`.

## A5 — Instrument model
BTC/USD Bitstamp is **spot**. `allow_short=false`, `derivatives_available=false`.
Shorting or leverage requires an explicitly configured derivatives dataset;
the config validator rejects inconsistent combinations. Spot history does not
establish borrow availability.

## A6 — Execution and costs
Defaults: signal on bar `t`, fill at `t+1` open; stop-first priority when a bar
touches both stop and target; 10 bps fee per side; 5 bps slippage per side;
initial capital 10,000 USD; 1x leverage; one position; fixed-fraction sizing
with 1% risk per trade. All values are config-driven, never hardcoded.
Risk exits are intrabar (high/low). With `allow_same_bar_entry_exit: false`, a
position cannot be stopped on its entry bar. A position still open at the end of
the dataset is closed at the final bar close and marked `end_of_data`. Short
borrow cost is charged from `shorting.borrow_cost_bps_per_year`. Only one
concurrent position is supported in Phase 2; config validation enforces it.

## A7 — Monthly reporting
Calendar months are UTC boundaries. Monthly return is equity-based and includes
mark-to-market of open positions. Months with no closed trades are still emitted
if equity changes; a flat month is a 0% month, not a missing row. Yearly return
is compounded from monthly returns, never `annual = monthly × 12`.

## A8 — Discovery vs evaluation periods
Initial discovery: 2015-01-01 → 2022-12-31. Future evaluation:
2023-01-01 → **2025-01-07** (actual last timestamp of the current CSV; the
original 2025-12-31 plan is not claimed). WFO defaults: 36-month train,
6-month OOS, 6-month step, rolling. Folds are validated against the dataset
coverage stored in the raw database; runs beyond actual data are refused.

## A9 — WFO modes
- **Mode A** follows pre-screened candidates from the discovery experiment.
- **Mode B** reselects candidates inside each fold using only its training window.

Mode A is **not** an unbiased search over the full original parameter space; it
measures stability of already-selected candidates.

## A10 — Search space
Only declarative templates in `config/search_space.yaml` generate combinations.
Constraints (e.g. `sma_fast < sma_slow`) remove invalid configurations before
indexing. The reported total is computed from the generator, never assumed to be
900 million. Index ranges are half-open `[start, end)` and deterministically
mapped to configurations.

## A11 — Storage and databases
`databases/raw_results.duckdb` is the immutable computation record (catalog,
result metrics and monthly archive references).
`databases/evaluation.duckdb` is rebuildable and never alters raw results.
Workers write only immutable Parquet files; a single ingester writes raw DuckDB.
Monthly returns are stored long-format in checksummed Parquet archives.
**Known scale blocker:** long-format monthly rows plus a 900M-row DuckDB result
table require a measured storage budget; see `search-space storage-estimate`.
A wide/compressed monthly layout is required before a full 900M run.

## A12 — Safety limits
Local execution is capped (`local_run_max_combinations`); batch workers refuse
ranges above it. A full 900M search is a cloud job and must not be launched from
the laptop. Timing claims require measured benchmarks (see
`scripts/benchmark.py`).

## A13 — Dataset version identity
`dataset_version = "ds-" + sha256[:16] + "-" + row_count`. Any data change
invalidates prior approval, audit checksums and derived manifests.
