"""Configuration loading, typed parsing and cross-field validation.

Configuration is the only source of research assumptions. The canonical hash of
all YAML files becomes the config version recorded with every experiment.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Mapping

import yaml

from .errors import ConfigError
from .models import TIMEFRAME_SECONDS
from .paths import ProjectPaths
from .version import CONFIG_VERSION, ENGINE_VERSION

CONFIG_FILES = (
    "market.yaml",
    "data.yaml",
    "indicators.yaml",
    "search_space.yaml",
    "backtest.yaml",
    "filtering.yaml",
    "walk_forward.yaml",
    "execution.yaml",
)

INSTRUMENT_TYPES = {"spot", "perpetual", "futures"}
TIMESTAMP_FORMATS = {"epoch_seconds", "epoch_millis", "epoch_micros", "iso8601"}
MISSING_POLICIES = {"preserve", "reject", "drop_gaps"}
SIGNAL_EXECUTIONS = {"next_bar_open", "next_bar_close"}
INTRABAR_PRIORITIES = {"stop_first", "take_profit_first"}
SIZING_METHODS = {"fixed_fraction", "fixed_notional", "risk_percent"}
FAMILIES = {
    "rsi",
    "moving_average",
    "macd",
    "bollinger",
    "atr",
    "multi_indicator",
    "trend_following",
    "mean_reversion",
    "breakout",
}
COMPRESSIONS = {"zstd", "snappy", "gzip", "lz4", "brotli", "none"}


# --------------------------------------------------------------------------- #
# primitive parsers
# --------------------------------------------------------------------------- #
def _require(data: Mapping[str, Any], key: str, path: str) -> Any:
    if key not in data or data[key] is None:
        raise ConfigError(f"{path}.{key} is required")
    return data[key]


def _mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{path} must be a mapping, got {type(value).__name__}")
    return value


def _sequence(value: Any, path: str) -> list[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ConfigError(f"{path} must be a list")
    return list(value)


def _string(value: Any, path: str, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ConfigError(f"{path} must be a string")
    if not allow_empty and not value.strip():
        raise ConfigError(f"{path} must not be empty")
    return value


def _bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{path} must be a boolean")
    return value


def _int(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{path} must be an integer")
    return value


def _float(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{path} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ConfigError(f"{path} must be finite")
    return result


def _positive(value: float, path: str) -> float:
    if value <= 0:
        raise ConfigError(f"{path} must be > 0")
    return value


def _non_negative(value: float, path: str) -> float:
    if value < 0:
        raise ConfigError(f"{path} must be >= 0")
    return value


def _date(value: Any, path: str) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    text = _string(value, path)
    try:
        return datetime.strptime(text, "%Y-%m-%d").date()
    except ValueError as exc:
        raise ConfigError(f"{path} must be YYYY-MM-DD, got {text!r}") from exc


def _months_between(start: date, end: date) -> int:
    return (end.year - start.year) * 12 + (end.month - start.month) + 1


# --------------------------------------------------------------------------- #
# market
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class InstrumentSpec:
    symbol: str
    base_currency: str
    quote_currency: str
    exchange: str
    instrument_type: str
    allow_short: bool
    derivatives_available: bool
    tick_size: float
    lot_step: float
    contract_multiplier: float
    price_precision: int
    quantity_precision: int
    session_timezone: str
    notes: str


@dataclass(frozen=True)
class MarketConfig:
    version: int
    market: InstrumentSpec


def _parse_market(raw: Mapping[str, Any]) -> MarketConfig:
    m = _mapping(_require(raw, "market", "market"), "market.market")
    return MarketConfig(
        version=_int(_require(raw, "version", "market"), "market.version"),
        market=InstrumentSpec(
            symbol=_string(_require(m, "symbol", "market.market"), "market.market.symbol"),
            base_currency=_string(_require(m, "base_currency", "market.market"), "market.market.base_currency"),
            quote_currency=_string(_require(m, "quote_currency", "market.market"), "market.market.quote_currency"),
            exchange=_string(_require(m, "exchange", "market.market"), "market.market.exchange"),
            instrument_type=_string(_require(m, "instrument_type", "market.market"), "market.market.instrument_type"),
            allow_short=_bool(_require(m, "allow_short", "market.market"), "market.market.allow_short"),
            derivatives_available=_bool(
                _require(m, "derivatives_available", "market.market"),
                "market.market.derivatives_available",
            ),
            tick_size=_positive(_float(_require(m, "tick_size", "market.market"), "market.market.tick_size"), "market.market.tick_size"),
            lot_step=_positive(_float(_require(m, "lot_step", "market.market"), "market.market.lot_step"), "market.market.lot_step"),
            contract_multiplier=_positive(
                _float(_require(m, "contract_multiplier", "market.market"), "market.market.contract_multiplier"),
                "market.market.contract_multiplier",
            ),
            price_precision=_int(_require(m, "price_precision", "market.market"), "market.market.price_precision"),
            quantity_precision=_int(_require(m, "quantity_precision", "market.market"), "market.market.quantity_precision"),
            session_timezone=_string(_require(m, "session_timezone", "market.market"), "market.market.session_timezone"),
            notes=_string(_require(m, "notes", "market.market"), "market.market.notes", allow_empty=True),
        ),
    )


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TimestampConfig:
    column: str
    format: str
    timezone: str
    assume_utc_if_naive: bool


@dataclass(frozen=True)
class SourceConfig:
    path: Path
    format: str
    read_only: bool
    columns: tuple[str, ...]
    timestamp: TimestampConfig
    chunk_rows: int


@dataclass(frozen=True)
class ValidationConfig:
    require_timezone_aware: bool
    strict_monotonic: bool
    fail_on_duplicates: bool
    fail_on_out_of_order: bool
    fail_on_invalid_ohlc: bool
    fail_on_negative_volume: bool
    fail_on_nonpositive_price: bool
    max_tolerated_duplicate_rows: int
    max_tolerated_out_of_order_rows: int
    zero_volume_warn_ratio: float


@dataclass(frozen=True)
class MissingDataConfig:
    policy: str
    expected_interval_seconds: int
    min_coverage_ratio: float
    aggregation_incomplete_bar: str
    zero_volume_policy: str


@dataclass(frozen=True)
class ConversionConfig:
    requires_approval: bool
    approval_marker: Path
    output_dir: Path
    parquet_compression: str
    parquet_row_group_size: int
    dataset_version_scheme: str


@dataclass(frozen=True)
class DataConfig:
    version: int
    source: SourceConfig
    validation: ValidationConfig
    missing: MissingDataConfig
    timeframes: tuple[str, ...]
    conversion: ConversionConfig


def _parse_data(raw: Mapping[str, Any], paths: ProjectPaths) -> DataConfig:
    src = _mapping(_require(raw, "source", "data"), "data.source")
    ts = _mapping(_require(src, "timestamp", "data.source"), "data.source.timestamp")
    val = _mapping(_require(raw, "validation", "data"), "data.validation")
    miss = _mapping(_require(raw, "missing_data", "data"), "data.missing_data")
    conv = _mapping(_require(raw, "conversion", "data"), "data.conversion")

    source = SourceConfig(
        path=paths.resolve(_string(_require(src, "path", "data.source"), "data.source.path")),
        format=_string(_require(src, "format", "data.source"), "data.source.format").lower(),
        read_only=_bool(_require(src, "read_only", "data.source"), "data.source.read_only"),
        columns=tuple(
            _string(c, "data.source.columns") for c in _sequence(_require(src, "columns", "data.source"), "data.source.columns")
        ),
        timestamp=TimestampConfig(
            column=_string(_require(ts, "column", "data.source.timestamp"), "data.source.timestamp.column"),
            format=_string(_require(ts, "format", "data.source.timestamp"), "data.source.timestamp.format"),
            timezone=_string(_require(ts, "timezone", "data.source.timestamp"), "data.source.timestamp.timezone"),
            assume_utc_if_naive=_bool(
                _require(ts, "assume_utc_if_naive", "data.source.timestamp"),
                "data.source.timestamp.assume_utc_if_naive",
            ),
        ),
        chunk_rows=_int(_require(src, "chunk_rows", "data.source"), "data.source.chunk_rows"),
    )

    validation = ValidationConfig(
        require_timezone_aware=_bool(_require(val, "require_timezone_aware", "data.validation"), "data.validation.require_timezone_aware"),
        strict_monotonic=_bool(_require(val, "strict_monotonic", "data.validation"), "data.validation.strict_monotonic"),
        fail_on_duplicates=_bool(_require(val, "fail_on_duplicates", "data.validation"), "data.validation.fail_on_duplicates"),
        fail_on_out_of_order=_bool(_require(val, "fail_on_out_of_order", "data.validation"), "data.validation.fail_on_out_of_order"),
        fail_on_invalid_ohlc=_bool(_require(val, "fail_on_invalid_ohlc", "data.validation"), "data.validation.fail_on_invalid_ohlc"),
        fail_on_negative_volume=_bool(_require(val, "fail_on_negative_volume", "data.validation"), "data.validation.fail_on_negative_volume"),
        fail_on_nonpositive_price=_bool(_require(val, "fail_on_nonpositive_price", "data.validation"), "data.validation.fail_on_nonpositive_price"),
        max_tolerated_duplicate_rows=_int(
            _require(val, "max_tolerated_duplicate_rows", "data.validation"),
            "data.validation.max_tolerated_duplicate_rows",
        ),
        max_tolerated_out_of_order_rows=_int(
            _require(val, "max_tolerated_out_of_order_rows", "data.validation"),
            "data.validation.max_tolerated_out_of_order_rows",
        ),
        zero_volume_warn_ratio=_float(
            _require(val, "zero_volume_warn_ratio", "data.validation"),
            "data.validation.zero_volume_warn_ratio",
        ),
    )

    missing = MissingDataConfig(
        policy=_string(_require(miss, "policy", "data.missing_data"), "data.missing_data.policy"),
        expected_interval_seconds=_int(
            _require(miss, "expected_interval_seconds", "data.missing_data"),
            "data.missing_data.expected_interval_seconds",
        ),
        min_coverage_ratio=_float(
            _require(miss, "min_coverage_ratio", "data.missing_data"),
            "data.missing_data.min_coverage_ratio",
        ),
        aggregation_incomplete_bar=_string(
            _require(miss, "aggregation_incomplete_bar", "data.missing_data"),
            "data.missing_data.aggregation_incomplete_bar",
        ),
        zero_volume_policy=_string(
            _require(miss, "zero_volume_policy", "data.missing_data"),
            "data.missing_data.zero_volume_policy",
        ),
    )

    conversion = ConversionConfig(
        requires_approval=_bool(_require(conv, "requires_approval", "data.conversion"), "data.conversion.requires_approval"),
        approval_marker=paths.resolve(_string(_require(conv, "approval_marker", "data.conversion"), "data.conversion.approval_marker")),
        output_dir=paths.resolve(_string(_require(conv, "output_dir", "data.conversion"), "data.conversion.output_dir")),
        parquet_compression=_string(_require(conv, "parquet_compression", "data.conversion"), "data.conversion.parquet_compression"),
        parquet_row_group_size=_int(_require(conv, "parquet_row_group_size", "data.conversion"), "data.conversion.parquet_row_group_size"),
        dataset_version_scheme=_string(
            _require(conv, "dataset_version_scheme", "data.conversion"),
            "data.conversion.dataset_version_scheme",
        ),
    )

    return DataConfig(
        version=_int(_require(raw, "version", "data"), "data.version"),
        source=source,
        validation=validation,
        missing=missing,
        timeframes=tuple(
            _string(t, "data.timeframes") for t in _sequence(_require(raw, "timeframes", "data"), "data.timeframes")
        ),
        conversion=conversion,
    )


# --------------------------------------------------------------------------- #
# indicators
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class WarmupConfig:
    min_bars_multiplier: int
    drop_warmup_bars_from_trades: bool


@dataclass(frozen=True)
class IndicatorConfig:
    version: int
    allowed: tuple[str, ...]
    defaults: Mapping[str, Mapping[str, Any]]
    grids: Mapping[str, Any]
    warmup: WarmupConfig
    planned: tuple[str, ...]


def _parse_indicators(raw: Mapping[str, Any]) -> IndicatorConfig:
    warm = _mapping(_require(raw, "warmup", "indicators"), "indicators.warmup")
    future = _mapping(raw.get("future", {}), "indicators.future")
    defaults_raw = _mapping(_require(raw, "defaults", "indicators"), "indicators.defaults")
    grids_raw = _mapping(_require(raw, "grids", "indicators"), "indicators.grids")
    return IndicatorConfig(
        version=_int(_require(raw, "version", "indicators"), "indicators.version"),
        allowed=tuple(
            _string(i, "indicators.allowed")
            for i in _sequence(_require(raw, "allowed", "indicators"), "indicators.allowed")
        ),
        defaults={k: dict(_mapping(v, f"indicators.defaults.{k}")) for k, v in defaults_raw.items()},
        grids=dict(grids_raw),
        warmup=WarmupConfig(
            min_bars_multiplier=_int(
                _require(warm, "min_bars_multiplier", "indicators.warmup"),
                "indicators.warmup.min_bars_multiplier",
            ),
            drop_warmup_bars_from_trades=_bool(
                _require(warm, "drop_warmup_bars_from_trades", "indicators.warmup"),
                "indicators.warmup.drop_warmup_bars_from_trades",
            ),
        ),
        planned=tuple(
            _string(p, "indicators.future.planned")
            for p in _sequence(future.get("planned", []), "indicators.future.planned")
        ),
    )


# --------------------------------------------------------------------------- #
# search space
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class GeneratorConfig:
    scheme: str
    batch_size: int
    max_combinations: int
    local_run_max_combinations: int
    max_group_enumeration: int
    forbid_duplicate_configs: bool
    stable_id_prefix: str
    id_width: int
    order: tuple[str, ...]


@dataclass(frozen=True)
class TemplateSpec:
    id: str
    family: str
    indicators: tuple[str, ...]
    entry: str
    exit: str
    params: Mapping[str, tuple[Any, ...]]


@dataclass(frozen=True)
class SearchSpaceConfig:
    version: str
    generator: GeneratorConfig
    templates: tuple[TemplateSpec, ...]
    constraints: tuple[str, ...]


def _parse_search_space(raw: Mapping[str, Any]) -> SearchSpaceConfig:
    gen = _mapping(_require(raw, "generator", "search_space"), "search_space.generator")
    templates_raw = _sequence(_require(raw, "templates", "search_space"), "search_space.templates")
    if not templates_raw:
        raise ConfigError("search_space.templates must not be empty")

    templates: list[TemplateSpec] = []
    for idx, item in enumerate(templates_raw):
        path = f"search_space.templates[{idx}]"
        t = _mapping(item, path)
        params_raw = _mapping(_require(t, "params", path), f"{path}.params")
        params: dict[str, tuple[Any, ...]] = {}
        for key, values in params_raw.items():
            seq = _sequence(values, f"{path}.params.{key}")
            if not seq:
                raise ConfigError(f"{path}.params.{key} must not be empty")
            params[_string(key, f"{path}.params key")] = tuple(seq)
        templates.append(
            TemplateSpec(
                id=_string(_require(t, "id", path), f"{path}.id"),
                family=_string(_require(t, "family", path), f"{path}.family"),
                indicators=tuple(
                    _string(i, f"{path}.indicators")
                    for i in _sequence(_require(t, "indicators", path), f"{path}.indicators")
                ),
                entry=_string(_require(t, "entry", path), f"{path}.entry"),
                exit=_string(_require(t, "exit", path), f"{path}.exit"),
                params=params,
            )
        )

    return SearchSpaceConfig(
        version=_string(_require(raw, "version", "search_space"), "search_space.version"),
        generator=GeneratorConfig(
            scheme=_string(_require(gen, "scheme", "search_space.generator"), "search_space.generator.scheme"),
            batch_size=_int(_require(gen, "batch_size", "search_space.generator"), "search_space.generator.batch_size"),
            max_combinations=_int(_require(gen, "max_combinations", "search_space.generator"), "search_space.generator.max_combinations"),
            local_run_max_combinations=_int(
                _require(gen, "local_run_max_combinations", "search_space.generator"),
                "search_space.generator.local_run_max_combinations",
            ),
            max_group_enumeration=_int(
                _require(gen, "max_group_enumeration", "search_space.generator"),
                "search_space.generator.max_group_enumeration",
            ),
            forbid_duplicate_configs=_bool(
                _require(gen, "forbid_duplicate_configs", "search_space.generator"),
                "search_space.generator.forbid_duplicate_configs",
            ),
            stable_id_prefix=_string(
                _require(gen, "stable_id_prefix", "search_space.generator"),
                "search_space.generator.stable_id_prefix",
            ),
            id_width=_int(_require(gen, "id_width", "search_space.generator"), "search_space.generator.id_width"),
            order=tuple(
                _string(o, "search_space.generator.order")
                for o in _sequence(_require(gen, "order", "search_space.generator"), "search_space.generator.order")
            ),
        ),
        templates=tuple(templates),
        constraints=tuple(
            _string(c, "search_space.constraints")
            for c in _sequence(raw.get("constraints", []), "search_space.constraints")
        ),
    )


# --------------------------------------------------------------------------- #
# backtest
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class EngineAssumptions:
    signal_execution: str
    entry_price: str
    exit_price: str
    stop_loss_price: str
    take_profit_price: str
    intrabar_priority: str
    allow_same_bar_entry_exit: bool
    mark_to_market: str
    end_of_period: str
    record_open_positions: bool
    avoid_zero_volume_fills: bool


@dataclass(frozen=True)
class CostConfig:
    fee_bps_per_side: float
    slippage_bps_per_side: float
    fee_model: str
    minimum_fee: float
    fee_currency: str


@dataclass(frozen=True)
class CapitalConfig:
    initial_capital: float
    currency: str
    leverage: float
    max_open_positions: int
    allow_position_overlap: bool


@dataclass(frozen=True)
class PositionSizingConfig:
    method: str
    fixed_fraction: float
    risk_per_trade: float
    max_position_fraction: float
    allow_fractional_quantity: bool


@dataclass(frozen=True)
class StopLossConfig:
    enabled: bool
    mode: str
    atr_period: int
    atr_multiple: tuple[float, ...]
    percent: tuple[float, ...]


@dataclass(frozen=True)
class TakeProfitConfig:
    enabled: bool
    mode: str
    risk_reward: tuple[float, ...]


@dataclass(frozen=True)
class RiskConfig:
    stop_loss: StopLossConfig
    take_profit: TakeProfitConfig
    max_drawdown_stop: float | None


@dataclass(frozen=True)
class ShortingConfig:
    enabled: bool
    margin_required: bool
    borrow_cost_bps_per_year: float


@dataclass(frozen=True)
class BacktestConfig:
    version: int
    engine: EngineAssumptions
    costs: CostConfig
    capital: CapitalConfig
    position_sizing: PositionSizingConfig
    risk: RiskConfig
    shorting: ShortingConfig
    metrics: Mapping[str, Any]


def _parse_backtest(raw: Mapping[str, Any]) -> BacktestConfig:
    eng = _mapping(_require(raw, "engine", "backtest"), "backtest.engine")
    costs = _mapping(_require(raw, "costs", "backtest"), "backtest.costs")
    cap = _mapping(_require(raw, "capital", "backtest"), "backtest.capital")
    sizing = _mapping(_require(raw, "position_sizing", "backtest"), "backtest.position_sizing")
    risk = _mapping(_require(raw, "risk", "backtest"), "backtest.risk")
    sl = _mapping(_require(risk, "stop_loss", "backtest.risk"), "backtest.risk.stop_loss")
    tp = _mapping(_require(risk, "take_profit", "backtest.risk"), "backtest.risk.take_profit")
    shorting = _mapping(_require(raw, "shorting", "backtest"), "backtest.shorting")
    metrics = _mapping(_require(raw, "metrics", "backtest"), "backtest.metrics")

    return BacktestConfig(
        version=_int(_require(raw, "version", "backtest"), "backtest.version"),
        engine=EngineAssumptions(
            signal_execution=_string(_require(eng, "signal_execution", "backtest.engine"), "backtest.engine.signal_execution"),
            entry_price=_string(_require(eng, "entry_price", "backtest.engine"), "backtest.engine.entry_price"),
            exit_price=_string(_require(eng, "exit_price", "backtest.engine"), "backtest.engine.exit_price"),
            stop_loss_price=_string(_require(eng, "stop_loss_price", "backtest.engine"), "backtest.engine.stop_loss_price"),
            take_profit_price=_string(_require(eng, "take_profit_price", "backtest.engine"), "backtest.engine.take_profit_price"),
            intrabar_priority=_string(_require(eng, "intrabar_priority", "backtest.engine"), "backtest.engine.intrabar_priority"),
            allow_same_bar_entry_exit=_bool(
                _require(eng, "allow_same_bar_entry_exit", "backtest.engine"),
                "backtest.engine.allow_same_bar_entry_exit",
            ),
            mark_to_market=_string(_require(eng, "mark_to_market", "backtest.engine"), "backtest.engine.mark_to_market"),
            end_of_period=_string(_require(eng, "end_of_period", "backtest.engine"), "backtest.engine.end_of_period"),
            record_open_positions=_bool(
                _require(eng, "record_open_positions", "backtest.engine"),
                "backtest.engine.record_open_positions",
            ),
            avoid_zero_volume_fills=_bool(
                _require(eng, "avoid_zero_volume_fills", "backtest.engine"),
                "backtest.engine.avoid_zero_volume_fills",
            ),
        ),
        costs=CostConfig(
            fee_bps_per_side=_float(_require(costs, "fee_bps_per_side", "backtest.costs"), "backtest.costs.fee_bps_per_side"),
            slippage_bps_per_side=_float(
                _require(costs, "slippage_bps_per_side", "backtest.costs"),
                "backtest.costs.slippage_bps_per_side",
            ),
            fee_model=_string(_require(costs, "fee_model", "backtest.costs"), "backtest.costs.fee_model"),
            minimum_fee=_float(_require(costs, "minimum_fee", "backtest.costs"), "backtest.costs.minimum_fee"),
            fee_currency=_string(_require(costs, "fee_currency", "backtest.costs"), "backtest.costs.fee_currency"),
        ),
        capital=CapitalConfig(
            initial_capital=_float(_require(cap, "initial_capital", "backtest.capital"), "backtest.capital.initial_capital"),
            currency=_string(_require(cap, "currency", "backtest.capital"), "backtest.capital.currency"),
            leverage=_float(_require(cap, "leverage", "backtest.capital"), "backtest.capital.leverage"),
            max_open_positions=_int(
                _require(cap, "max_open_positions", "backtest.capital"),
                "backtest.capital.max_open_positions",
            ),
            allow_position_overlap=_bool(
                _require(cap, "allow_position_overlap", "backtest.capital"),
                "backtest.capital.allow_position_overlap",
            ),
        ),
        position_sizing=PositionSizingConfig(
            method=_string(_require(sizing, "method", "backtest.position_sizing"), "backtest.position_sizing.method"),
            fixed_fraction=_float(
                _require(sizing, "fixed_fraction", "backtest.position_sizing"),
                "backtest.position_sizing.fixed_fraction",
            ),
            risk_per_trade=_float(
                _require(sizing, "risk_per_trade", "backtest.position_sizing"),
                "backtest.position_sizing.risk_per_trade",
            ),
            max_position_fraction=_float(
                _require(sizing, "max_position_fraction", "backtest.position_sizing"),
                "backtest.position_sizing.max_position_fraction",
            ),
            allow_fractional_quantity=_bool(
                _require(sizing, "allow_fractional_quantity", "backtest.position_sizing"),
                "backtest.position_sizing.allow_fractional_quantity",
            ),
        ),
        risk=RiskConfig(
            stop_loss=StopLossConfig(
                enabled=_bool(_require(sl, "enabled", "backtest.risk.stop_loss"), "backtest.risk.stop_loss.enabled"),
                mode=_string(_require(sl, "mode", "backtest.risk.stop_loss"), "backtest.risk.stop_loss.mode"),
                atr_period=_int(_require(sl, "atr_period", "backtest.risk.stop_loss"), "backtest.risk.stop_loss.atr_period"),
                atr_multiple=tuple(
                    _float(v, "backtest.risk.stop_loss.atr_multiple")
                    for v in _sequence(
                        _require(sl, "atr_multiple", "backtest.risk.stop_loss"),
                        "backtest.risk.stop_loss.atr_multiple",
                    )
                ),
                percent=tuple(
                    _float(v, "backtest.risk.stop_loss.percent")
                    for v in _sequence(
                        _require(sl, "percent", "backtest.risk.stop_loss"),
                        "backtest.risk.stop_loss.percent",
                    )
                ),
            ),
            take_profit=TakeProfitConfig(
                enabled=_bool(_require(tp, "enabled", "backtest.risk.take_profit"), "backtest.risk.take_profit.enabled"),
                mode=_string(_require(tp, "mode", "backtest.risk.take_profit"), "backtest.risk.take_profit.mode"),
                risk_reward=tuple(
                    _float(v, "backtest.risk.take_profit.risk_reward")
                    for v in _sequence(
                        _require(tp, "risk_reward", "backtest.risk.take_profit"),
                        "backtest.risk.take_profit.risk_reward",
                    )
                ),
            ),
            max_drawdown_stop=(
                None
                if risk.get("max_drawdown_stop") is None
                else _float(risk["max_drawdown_stop"], "backtest.risk.max_drawdown_stop")
            ),
        ),
        shorting=ShortingConfig(
            enabled=_bool(_require(shorting, "enabled", "backtest.shorting"), "backtest.shorting.enabled"),
            margin_required=_bool(
                _require(shorting, "margin_required", "backtest.shorting"),
                "backtest.shorting.margin_required",
            ),
            borrow_cost_bps_per_year=_float(
                _require(shorting, "borrow_cost_bps_per_year", "backtest.shorting"),
                "backtest.shorting.borrow_cost_bps_per_year",
            ),
        ),
        metrics=dict(metrics),
    )


# --------------------------------------------------------------------------- #
# filtering
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class FilterThresholds:
    min_completed_months: int
    min_trade_count: int
    min_monthly_activity_ratio: float
    min_total_net_return: float
    min_avg_monthly_return: float
    max_drawdown: float
    min_profit_factor: float
    min_sharpe: float
    min_sortino: float
    min_profitable_month_ratio: float
    max_consecutive_losing_months: int
    min_data_coverage_ratio: float
    require_valid_execution: bool
    require_no_nan_metrics: bool


@dataclass(frozen=True)
class RankingConfig:
    primary: str
    tie_breakers: tuple[str, ...]
    direction: tuple[str, ...]


@dataclass(frozen=True)
class FilteringConfig:
    version: str
    mode: str
    min_pass_ratio: float
    thresholds: FilterThresholds
    ranking: RankingConfig


def _parse_filtering(raw: Mapping[str, Any]) -> FilteringConfig:
    ranking = _mapping(_require(raw, "ranking", "filtering"), "filtering.ranking")
    return FilteringConfig(
        version=_string(_require(raw, "version", "filtering"), "filtering.version"),
        mode=_string(_require(raw, "mode", "filtering"), "filtering.mode"),
        min_pass_ratio=_float(_require(raw, "min_pass_ratio", "filtering"), "filtering.min_pass_ratio"),
        thresholds=FilterThresholds(
            min_completed_months=_int(_require(raw, "min_completed_months", "filtering"), "filtering.min_completed_months"),
            min_trade_count=_int(_require(raw, "min_trade_count", "filtering"), "filtering.min_trade_count"),
            min_monthly_activity_ratio=_float(
                _require(raw, "min_monthly_activity_ratio", "filtering"),
                "filtering.min_monthly_activity_ratio",
            ),
            min_total_net_return=_float(_require(raw, "min_total_net_return", "filtering"), "filtering.min_total_net_return"),
            min_avg_monthly_return=_float(
                _require(raw, "min_avg_monthly_return", "filtering"),
                "filtering.min_avg_monthly_return",
            ),
            max_drawdown=_float(_require(raw, "max_drawdown", "filtering"), "filtering.max_drawdown"),
            min_profit_factor=_float(_require(raw, "min_profit_factor", "filtering"), "filtering.min_profit_factor"),
            min_sharpe=_float(_require(raw, "min_sharpe", "filtering"), "filtering.min_sharpe"),
            min_sortino=_float(_require(raw, "min_sortino", "filtering"), "filtering.min_sortino"),
            min_profitable_month_ratio=_float(
                _require(raw, "min_profitable_month_ratio", "filtering"),
                "filtering.min_profitable_month_ratio",
            ),
            max_consecutive_losing_months=_int(
                _require(raw, "max_consecutive_losing_months", "filtering"),
                "filtering.max_consecutive_losing_months",
            ),
            min_data_coverage_ratio=_float(
                _require(raw, "min_data_coverage_ratio", "filtering"),
                "filtering.min_data_coverage_ratio",
            ),
            require_valid_execution=_bool(
                _require(raw, "require_valid_execution", "filtering"),
                "filtering.require_valid_execution",
            ),
            require_no_nan_metrics=_bool(
                _require(raw, "require_no_nan_metrics", "filtering"),
                "filtering.require_no_nan_metrics",
            ),
        ),
        ranking=RankingConfig(
            primary=_string(_require(ranking, "primary", "filtering.ranking"), "filtering.ranking.primary"),
            tie_breakers=tuple(
                _string(x, "filtering.ranking.tie_breakers")
                for x in _sequence(_require(ranking, "tie_breakers", "filtering.ranking"), "filtering.ranking.tie_breakers")
            ),
            direction=tuple(
                _string(x, "filtering.ranking.direction")
                for x in _sequence(_require(ranking, "direction", "filtering.ranking"), "filtering.ranking.direction")
            ),
        ),
    )


# --------------------------------------------------------------------------- #
# walk forward
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class WFPeriods:
    discovery_start: date
    discovery_end: date
    evaluation_start: date
    evaluation_end: date


@dataclass(frozen=True)
class WFWindows:
    train_months: int
    oos_months: int
    step_months: int
    anchored: bool


@dataclass(frozen=True)
class WFSelection:
    criterion: str
    min_trades_in_train: int
    top_n: int
    max_candidates: int
    tie_breakers: tuple[str, ...]


@dataclass(frozen=True)
class WFExecution:
    monthly_boundary: str
    allow_fold_overlap: bool
    reuse_frozen_config_across_oos: bool
    record_train_and_oos_separately: bool


@dataclass(frozen=True)
class WalkForwardConfig:
    version: int
    periods: WFPeriods
    windows: WFWindows
    mode: str
    selection: WFSelection
    execution: WFExecution


def _parse_walk_forward(raw: Mapping[str, Any]) -> WalkForwardConfig:
    periods = _mapping(_require(raw, "periods", "walk_forward"), "walk_forward.periods")
    windows = _mapping(_require(raw, "windows", "walk_forward"), "walk_forward.windows")
    selection = _mapping(_require(raw, "selection", "walk_forward"), "walk_forward.selection")
    execution = _mapping(_require(raw, "execution", "walk_forward"), "walk_forward.execution")
    return WalkForwardConfig(
        version=_int(_require(raw, "version", "walk_forward"), "walk_forward.version"),
        periods=WFPeriods(
            discovery_start=_date(_require(periods, "discovery_start", "walk_forward.periods"), "walk_forward.periods.discovery_start"),
            discovery_end=_date(_require(periods, "discovery_end", "walk_forward.periods"), "walk_forward.periods.discovery_end"),
            evaluation_start=_date(_require(periods, "evaluation_start", "walk_forward.periods"), "walk_forward.periods.evaluation_start"),
            evaluation_end=_date(_require(periods, "evaluation_end", "walk_forward.periods"), "walk_forward.periods.evaluation_end"),
        ),
        windows=WFWindows(
            train_months=_int(_require(windows, "train_months", "walk_forward.windows"), "walk_forward.windows.train_months"),
            oos_months=_int(_require(windows, "oos_months", "walk_forward.windows"), "walk_forward.windows.oos_months"),
            step_months=_int(_require(windows, "step_months", "walk_forward.windows"), "walk_forward.windows.step_months"),
            anchored=_bool(_require(windows, "anchored", "walk_forward.windows"), "walk_forward.windows.anchored"),
        ),
        mode=_string(_require(raw, "mode", "walk_forward"), "walk_forward.mode"),
        selection=WFSelection(
            criterion=_string(_require(selection, "criterion", "walk_forward.selection"), "walk_forward.selection.criterion"),
            min_trades_in_train=_int(
                _require(selection, "min_trades_in_train", "walk_forward.selection"),
                "walk_forward.selection.min_trades_in_train",
            ),
            top_n=_int(_require(selection, "top_n", "walk_forward.selection"), "walk_forward.selection.top_n"),
            max_candidates=_int(
                _require(selection, "max_candidates", "walk_forward.selection"),
                "walk_forward.selection.max_candidates",
            ),
            tie_breakers=tuple(
                _string(x, "walk_forward.selection.tie_breakers")
                for x in _sequence(
                    _require(selection, "tie_breakers", "walk_forward.selection"),
                    "walk_forward.selection.tie_breakers",
                )
            ),
        ),
        execution=WFExecution(
            monthly_boundary=_string(
                _require(execution, "monthly_boundary", "walk_forward.execution"),
                "walk_forward.execution.monthly_boundary",
            ),
            allow_fold_overlap=_bool(
                _require(execution, "allow_fold_overlap", "walk_forward.execution"),
                "walk_forward.execution.allow_fold_overlap",
            ),
            reuse_frozen_config_across_oos=_bool(
                _require(execution, "reuse_frozen_config_across_oos", "walk_forward.execution"),
                "walk_forward.execution.reuse_frozen_config_across_oos",
            ),
            record_train_and_oos_separately=_bool(
                _require(execution, "record_train_and_oos_separately", "walk_forward.execution"),
                "walk_forward.execution.record_train_and_oos_separately",
            ),
        ),
    )


# --------------------------------------------------------------------------- #
# execution
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class WorkerConfig:
    worker_id: str | None
    max_workers: int
    batch_size: int
    start_index: int
    end_index: int | None
    index_stride: int


@dataclass(frozen=True)
class OutputConfig:
    batch_dir: Path
    compression: str
    row_group_size: int
    atomic_write: bool
    write_checksum_file: bool
    overwrite_existing: bool


@dataclass(frozen=True)
class CheckpointConfig:
    enabled: bool
    dir: Path
    every_combinations: int
    resume: bool


@dataclass(frozen=True)
class RetryConfig:
    max_attempts: int
    backoff_seconds: int
    retry_on: tuple[str, ...]


@dataclass(frozen=True)
class StorageConfig:
    raw_database: Path
    evaluation_database: Path
    single_writer_per_database: bool
    ingest_only_validated_batches: bool


@dataclass(frozen=True)
class SafetyConfig:
    refuse_full_run_locally: bool
    max_local_combinations: int
    require_experiment_id: bool


@dataclass(frozen=True)
class ExecutionConfig:
    version: int
    workers: WorkerConfig
    output: OutputConfig
    checkpointing: CheckpointConfig
    retry: RetryConfig
    storage: StorageConfig
    safety: SafetyConfig


def _parse_execution(raw: Mapping[str, Any], paths: ProjectPaths) -> ExecutionConfig:
    workers = _mapping(_require(raw, "workers", "execution"), "execution.workers")
    output = _mapping(_require(raw, "output", "execution"), "execution.output")
    checkpointing = _mapping(_require(raw, "checkpointing", "execution"), "execution.checkpointing")
    retry = _mapping(_require(raw, "retry", "execution"), "execution.retry")
    storage = _mapping(_require(raw, "storage", "execution"), "execution.storage")
    safety = _mapping(_require(raw, "safety", "execution"), "execution.safety")
    worker_id = workers.get("worker_id")
    end_index = workers.get("end_index")
    return ExecutionConfig(
        version=_int(_require(raw, "version", "execution"), "execution.version"),
        workers=WorkerConfig(
            worker_id=None if worker_id is None else _string(worker_id, "execution.workers.worker_id"),
            max_workers=_int(_require(workers, "max_workers", "execution.workers"), "execution.workers.max_workers"),
            batch_size=_int(_require(workers, "batch_size", "execution.workers"), "execution.workers.batch_size"),
            start_index=_int(_require(workers, "start_index", "execution.workers"), "execution.workers.start_index"),
            end_index=None if end_index is None else _int(end_index, "execution.workers.end_index"),
            index_stride=_int(_require(workers, "index_stride", "execution.workers"), "execution.workers.index_stride"),
        ),
        output=OutputConfig(
            batch_dir=paths.resolve(_string(_require(output, "batch_dir", "execution.output"), "execution.output.batch_dir")),
            compression=_string(_require(output, "compression", "execution.output"), "execution.output.compression"),
            row_group_size=_int(_require(output, "row_group_size", "execution.output"), "execution.output.row_group_size"),
            atomic_write=_bool(_require(output, "atomic_write", "execution.output"), "execution.output.atomic_write"),
            write_checksum_file=_bool(_require(output, "write_checksum_file", "execution.output"), "execution.output.write_checksum_file"),
            overwrite_existing=_bool(_require(output, "overwrite_existing", "execution.output"), "execution.output.overwrite_existing"),
        ),
        checkpointing=CheckpointConfig(
            enabled=_bool(_require(checkpointing, "enabled", "execution.checkpointing"), "execution.checkpointing.enabled"),
            dir=paths.resolve(_string(_require(checkpointing, "dir", "execution.checkpointing"), "execution.checkpointing.dir")),
            every_combinations=_int(
                _require(checkpointing, "every_combinations", "execution.checkpointing"),
                "execution.checkpointing.every_combinations",
            ),
            resume=_bool(_require(checkpointing, "resume", "execution.checkpointing"), "execution.checkpointing.resume"),
        ),
        retry=RetryConfig(
            max_attempts=_int(_require(retry, "max_attempts", "execution.retry"), "execution.retry.max_attempts"),
            backoff_seconds=_int(_require(retry, "backoff_seconds", "execution.retry"), "execution.retry.backoff_seconds"),
            retry_on=tuple(
                _string(s, "execution.retry.retry_on")
                for s in _sequence(_require(retry, "retry_on", "execution.retry"), "execution.retry.retry_on")
            ),
        ),
        storage=StorageConfig(
            raw_database=paths.resolve(_string(_require(storage, "raw_database", "execution.storage"), "execution.storage.raw_database")),
            evaluation_database=paths.resolve(
                _string(_require(storage, "evaluation_database", "execution.storage"), "execution.storage.evaluation_database")
            ),
            single_writer_per_database=_bool(
                _require(storage, "single_writer_per_database", "execution.storage"),
                "execution.storage.single_writer_per_database",
            ),
            ingest_only_validated_batches=_bool(
                _require(storage, "ingest_only_validated_batches", "execution.storage"),
                "execution.storage.ingest_only_validated_batches",
            ),
        ),
        safety=SafetyConfig(
            refuse_full_run_locally=_bool(_require(safety, "refuse_full_run_locally", "execution.safety"), "execution.safety.refuse_full_run_locally"),
            max_local_combinations=_int(
                _require(safety, "max_local_combinations", "execution.safety"),
                "execution.safety.max_local_combinations",
            ),
            require_experiment_id=_bool(
                _require(safety, "require_experiment_id", "execution.safety"),
                "execution.safety.require_experiment_id",
            ),
        ),
    )


# --------------------------------------------------------------------------- #
# application config
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class AppConfig:
    project_root: Path
    config_dir: Path
    config_hash: str
    market: MarketConfig
    data: DataConfig
    indicators: IndicatorConfig
    search_space: SearchSpaceConfig
    backtest: BacktestConfig
    filtering: FilteringConfig
    walk_forward: WalkForwardConfig
    execution: ExecutionConfig
    engine_version: str = ENGINE_VERSION
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @property
    def config_version(self) -> str:
        return f"cfg-{self.config_hash[:16]}"

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict

        payload = asdict(self)
        payload.pop("raw", None)
        return payload


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"Missing configuration file: {path}")
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {path.name}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ConfigError(f"{path.name} must contain a YAML mapping")
    return payload


def canonical_hash(raw: Mapping[str, Mapping[str, Any]]) -> str:
    blob = json.dumps(
        {"schema": CONFIG_VERSION, "files": raw},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _validate_cross(config: AppConfig) -> None:
    errors: list[str] = []
    m = config.market.market
    bt = config.backtest
    wf = config.walk_forward
    ex = config.execution
    ss = config.search_space
    d = config.data

    if m.instrument_type not in INSTRUMENT_TYPES:
        errors.append(f"market.instrument_type must be one of {sorted(INSTRUMENT_TYPES)}")
    if m.session_timezone.upper() != "UTC":
        errors.append("market.session_timezone must be UTC for reproducible research")
    if m.allow_short and not m.derivatives_available:
        errors.append("market.allow_short=true requires derivatives_available=true")
    if bt.shorting.enabled and not m.derivatives_available:
        errors.append("backtest.shorting.enabled=true requires derivatives_available=true")
    if bt.capital.leverage > 1.0 and not m.derivatives_available:
        errors.append("leverage > 1 requires derivatives_available=true")
    if bt.capital.leverage < 1.0:
        errors.append("backtest.capital.leverage must be >= 1.0")
    if bt.capital.leverage > 20.0:
        errors.append("backtest.capital.leverage above 20x is refused")
    if bt.capital.initial_capital <= 0:
        errors.append("backtest.capital.initial_capital must be > 0")
    if bt.capital.max_open_positions < 1:
        errors.append("backtest.capital.max_open_positions must be >= 1")
    if bt.capital.max_open_positions != 1:
        errors.append("Phase 2 simulator supports exactly one open position")
    try:
        annualization = int(bt.metrics.get("annualization_months", 0))
        if annualization != 12:
            errors.append("backtest.metrics.annualization_months must be 12")
        risk_free = float(bt.metrics.get("risk_free_annual", 0.0))
        if not math.isfinite(risk_free):
            errors.append("backtest.metrics.risk_free_annual must be finite")
        if int(bt.metrics.get("min_months_for_ratios", 1)) < 1:
            errors.append("backtest.metrics.min_months_for_ratios must be >= 1")
    except (TypeError, ValueError):
        errors.append("backtest.metrics values are invalid")
    if bt.costs.fee_bps_per_side < 0 or bt.costs.slippage_bps_per_side < 0:
        errors.append("fees and slippage must be >= 0")
    if bt.costs.fee_bps_per_side > 1000 or bt.costs.slippage_bps_per_side > 1000:
        errors.append("fees/slippage above 1000 bps per side are refused")
    if not 0 < bt.position_sizing.fixed_fraction <= 1:
        errors.append("position_sizing.fixed_fraction must be in (0, 1]")
    if not 0 < bt.position_sizing.risk_per_trade <= 1:
        errors.append("position_sizing.risk_per_trade must be in (0, 1]")
    if bt.position_sizing.max_position_fraction > bt.capital.leverage:
        errors.append("position_sizing.max_position_fraction cannot exceed leverage")
    if bt.position_sizing.method not in SIZING_METHODS:
        errors.append(f"position_sizing.method must be one of {sorted(SIZING_METHODS)}")
    if bt.engine.signal_execution not in SIGNAL_EXECUTIONS:
        errors.append(f"engine.signal_execution must be one of {sorted(SIGNAL_EXECUTIONS)}")
    if bt.engine.intrabar_priority not in INTRABAR_PRIORITIES:
        errors.append(f"engine.intrabar_priority must be one of {sorted(INTRABAR_PRIORITIES)}")
    if bt.engine.allow_same_bar_entry_exit:
        errors.append("allow_same_bar_entry_exit=true risks look-ahead; refused")
    if bt.shorting.borrow_cost_bps_per_year < 0:
        errors.append("shorting.borrow_cost_bps_per_year must be >= 0")

    if not d.source.read_only:
        errors.append("data.source.read_only must be true; the raw market data is immutable")
    if d.source.timestamp.timezone.upper() != "UTC":
        errors.append("data source timestamps must be UTC")
    if d.source.timestamp.format not in TIMESTAMP_FORMATS:
        errors.append(f"data.source.timestamp.format must be one of {sorted(TIMESTAMP_FORMATS)}")
    if d.source.chunk_rows <= 0:
        errors.append("data.source.chunk_rows must be > 0")
    if d.missing.policy not in MISSING_POLICIES:
        errors.append(f"missing_data.policy must be one of {sorted(MISSING_POLICIES)}")
    if d.missing.expected_interval_seconds <= 0:
        errors.append("missing_data.expected_interval_seconds must be > 0")
    if not 0 < d.missing.min_coverage_ratio <= 1:
        errors.append("missing_data.min_coverage_ratio must be in (0, 1]")
    if not 0 <= d.validation.zero_volume_warn_ratio <= 1:
        errors.append("data.validation.zero_volume_warn_ratio must be in [0, 1]")
    if d.missing.aggregation_incomplete_bar not in {"drop", "keep_flagged"}:
        errors.append("missing_data.aggregation_incomplete_bar must be drop|keep_flagged")
    if d.missing.zero_volume_policy not in {"keep", "drop"}:
        errors.append("missing_data.zero_volume_policy must be keep|drop")
    if len(set(d.timeframes)) != len(d.timeframes):
        errors.append("data.timeframes contains duplicates")
    bad_tf = [t for t in d.timeframes if t not in TIMEFRAME_SECONDS]
    if bad_tf:
        errors.append(f"unsupported timeframes: {bad_tf}")
    smallest = min(TIMEFRAME_SECONDS[t] for t in d.timeframes) if d.timeframes else 60
    if d.missing.expected_interval_seconds > smallest:
        errors.append("expected_interval_seconds cannot exceed the smallest timeframe")
    if d.conversion.parquet_compression not in COMPRESSIONS:
        errors.append(f"conversion.parquet_compression must be one of {sorted(COMPRESSIONS)}")
    if d.conversion.requires_approval and not d.conversion.approval_marker:
        errors.append("conversion approval requires an approval_marker path")

    if not config.indicators.allowed:
        errors.append("indicators.allowed must not be empty")
    if len(set(config.indicators.allowed)) != len(config.indicators.allowed):
        errors.append("indicators.allowed contains duplicates")
    unknown_defaults = set(config.indicators.defaults) - set(config.indicators.allowed)
    if unknown_defaults:
        errors.append(f"indicator defaults for unknown indicators: {sorted(unknown_defaults)}")
    if config.indicators.warmup.min_bars_multiplier < 1:
        errors.append("indicators.warmup.min_bars_multiplier must be >= 1")

    g = ss.generator
    if g.batch_size <= 0:
        errors.append("search_space.generator.batch_size must be > 0")
    if not 0 < g.max_combinations <= 2_000_000_000:
        errors.append("search_space.generator.max_combinations must be in (0, 2e9]")
    if g.local_run_max_combinations <= 0 or g.local_run_max_combinations > g.max_combinations:
        errors.append("search_space.generator.local_run_max_combinations must be in (0, max_combinations]")
    if g.max_group_enumeration <= 0:
        errors.append("search_space.generator.max_group_enumeration must be > 0")
    if g.id_width < 9:
        errors.append("search_space.generator.id_width must be >= 9")
    if not g.stable_id_prefix:
        errors.append("search_space.generator.stable_id_prefix must not be empty")
    if len({t.id for t in ss.templates}) != len(ss.templates):
        errors.append("search_space template ids must be unique")
    for template in ss.templates:
        if template.family not in FAMILIES:
            errors.append(f"template {template.id}: unknown family {template.family}")
        unknown = set(template.indicators) - set(config.indicators.allowed)
        if unknown:
            errors.append(f"template {template.id}: indicators not allowed: {sorted(unknown)}")
        if not template.indicators:
            errors.append(f"template {template.id}: at least one indicator required")
        if not template.entry.strip() or not template.exit.strip():
            errors.append(f"template {template.id}: entry and exit rules required")

    f = config.filtering
    if f.mode not in {"all_must_pass", "score_threshold"}:
        errors.append("filtering.mode must be all_must_pass|score_threshold")
    if not 0 <= f.min_pass_ratio <= 1:
        errors.append("filtering.min_pass_ratio must be in [0, 1]")
    ft = f.thresholds
    if ft.min_completed_months < 1:
        errors.append("filtering.min_completed_months must be >= 1")
    if ft.min_trade_count < 0 or ft.max_consecutive_losing_months < 0:
        errors.append("filtering trade/month counts must be >= 0")
    for name in ("min_monthly_activity_ratio", "max_drawdown", "min_profitable_month_ratio", "min_data_coverage_ratio"):
        value = getattr(ft, name)
        if not 0 <= value <= 1:
            errors.append(f"filtering.{name} must be in [0, 1]")
    if len(f.ranking.direction) != len(f.ranking.tie_breakers) + 1:
        errors.append("filtering.ranking.direction must match primary + tie_breakers")
    if any(direction not in {"asc", "desc"} for direction in f.ranking.direction):
        errors.append("filtering.ranking.direction entries must be asc|desc")

    p = wf.periods
    if not (p.discovery_start < p.discovery_end < p.evaluation_start < p.evaluation_end):
        errors.append("walk-forward periods must satisfy discovery_start < discovery_end < evaluation_start < evaluation_end")
    w = wf.windows
    if w.train_months < 1 or w.oos_months < 1 or w.step_months < 1:
        errors.append("walk-forward windows must be >= 1 month")
    if w.step_months > w.oos_months:
        errors.append("walk-forward step_months cannot exceed oos_months (would skip OOS data)")
    if w.step_months < w.oos_months and not wf.execution.allow_fold_overlap:
        errors.append("step_months < oos_months creates overlapping OOS folds; enable allow_fold_overlap")
    available = _months_between(p.discovery_start, p.evaluation_end)
    if w.train_months + w.oos_months > available:
        errors.append("walk-forward train+oos window exceeds available history")
    if wf.mode.upper() not in {"A", "B"}:
        errors.append("walk_forward.mode must be A or B")
    if wf.selection.top_n < 1:
        errors.append("walk_forward.selection.top_n must be >= 1")
    if wf.selection.max_candidates < 1:
        errors.append("walk_forward.selection.max_candidates must be >= 1")
    if wf.execution.monthly_boundary.upper() != "UTC":
        errors.append("walk_forward monthly_boundary must be UTC")

    exw = ex.workers
    if exw.max_workers < 1:
        errors.append("execution.workers.max_workers must be >= 1")
    if exw.batch_size <= 0:
        errors.append("execution.workers.batch_size must be > 0")
    if exw.batch_size != g.batch_size:
        errors.append("execution.workers.batch_size must equal search_space.generator.batch_size")
    if exw.start_index < 0:
        errors.append("execution.workers.start_index must be >= 0")
    if exw.end_index is not None and exw.end_index <= exw.start_index:
        errors.append("execution.workers.end_index must be > start_index")
    if exw.end_index is not None and exw.end_index > g.max_combinations:
        errors.append("execution.workers.end_index exceeds max_combinations")
    if exw.index_stride < 1:
        errors.append("execution.workers.index_stride must be >= 1")
    if ex.checkpointing.every_combinations <= 0:
        errors.append("execution.checkpointing.every_combinations must be > 0")
    if ex.retry.max_attempts < 1 or ex.retry.backoff_seconds < 0:
        errors.append("execution.retry values are invalid")
    if ex.output.compression not in COMPRESSIONS:
        errors.append(f"execution.output.compression must be one of {sorted(COMPRESSIONS)}")
    if ex.output.row_group_size <= 0:
        errors.append("execution.output.row_group_size must be > 0")
    if ex.storage.raw_database == ex.storage.evaluation_database:
        errors.append("raw and evaluation databases must be different files")
    if not ex.storage.single_writer_per_database:
        errors.append("single_writer_per_database=false is unsafe; refused")
    if ex.safety.max_local_combinations <= 0:
        errors.append("execution.safety.max_local_combinations must be > 0")

    if errors:
        raise ConfigError(errors)


def load_config(config_dir: str | Path | None = None, project_root: Path | None = None) -> AppConfig:
    paths = ProjectPaths.from_root(project_root)
    directory = Path(config_dir).resolve() if config_dir else paths.config
    raw_files: dict[str, Mapping[str, Any]] = {
        name: _read_yaml(directory / name) for name in CONFIG_FILES
    }
    config = AppConfig(
        project_root=paths.root,
        config_dir=directory,
        config_hash=canonical_hash(raw_files),
        market=_parse_market(raw_files["market.yaml"]),
        data=_parse_data(raw_files["data.yaml"], paths),
        indicators=_parse_indicators(raw_files["indicators.yaml"]),
        search_space=_parse_search_space(raw_files["search_space.yaml"]),
        backtest=_parse_backtest(raw_files["backtest.yaml"]),
        filtering=_parse_filtering(raw_files["filtering.yaml"]),
        walk_forward=_parse_walk_forward(raw_files["walk_forward.yaml"]),
        execution=_parse_execution(raw_files["execution.yaml"], paths),
        raw=raw_files,
    )
    _validate_cross(config)
    return config


def describe_config(config: AppConfig) -> dict[str, Any]:
    """Machine-readable config summary (no full raw dump)."""
    return {
        "engine_version": config.engine_version,
        "config_version": config.config_version,
        "config_hash": config.config_hash,
        "project_root": str(config.project_root),
        "config_dir": str(config.config_dir),
        "market": {
            "symbol": config.market.market.symbol,
            "exchange": config.market.market.exchange,
            "instrument_type": config.market.market.instrument_type,
            "allow_short": config.market.market.allow_short,
        },
        "data": {
            "source_path": str(config.data.source.path),
            "format": config.data.source.format,
            "timeframes": list(config.data.timeframes),
            "missing_policy": config.data.missing.policy,
        },
        "search_space": {
            "version": config.search_space.version,
            "templates": len(config.search_space.templates),
            "max_combinations": config.search_space.generator.max_combinations,
            "batch_size": config.search_space.generator.batch_size,
        },
        "execution": {
            "batch_size": config.execution.workers.batch_size,
            "max_workers": config.execution.workers.max_workers,
            "raw_database": str(config.execution.storage.raw_database),
            "evaluation_database": str(config.execution.storage.evaluation_database),
        },
        "walk_forward": {
            "mode": config.walk_forward.mode,
            "train_months": config.walk_forward.windows.train_months,
            "oos_months": config.walk_forward.windows.oos_months,
        },
    }
