from __future__ import annotations

import numpy as np
import pytest

from strategy_combinator.strategy_rules import RuleError, compile_expression


def test_comparison_and_boolean_precedence():
    expr = compile_expression("a > 1 AND b < 5 OR c == 3")
    env = {"a": np.array([2, 0, 0]), "b": np.array([1, 1, 9]), "c": np.array([0, 0, 3])}
    assert expr.signal(env).tolist() == [True, False, True]


def test_not_and_parentheses():
    expr = compile_expression("NOT (a > 0 OR b > 0)")
    env = {"a": np.array([0, 1]), "b": np.array([0, 0])}
    assert expr.signal(env).tolist() == [True, False]


def test_cross_up_and_down_semantics():
    a = np.array([1.0, 2.0, 3.0, 2.0, 1.0])
    b = np.full(5, 2.0)
    up = compile_expression("cross_up(a, b)").signal({"a": a, "b": b})
    down = compile_expression("cross_down(a, b)").signal({"a": a, "b": b})
    assert up.tolist() == [False, False, True, False, False]
    assert down.tolist() == [False, False, False, False, True]


def test_cross_with_scalar_threshold():
    a = np.array([19.0, 21.0, 20.0])
    out = compile_expression("cross_up(a, level)").signal({"a": a, "level": 20.0})
    assert out.tolist() == [False, True, False]


def test_nan_comparisons_are_false():
    expr = compile_expression("a > b")
    env = {"a": np.array([np.nan, 2.0]), "b": np.array([1.0, 1.0])}
    assert expr.signal(env).tolist() == [False, True]


def test_arithmetic_rule():
    expr = compile_expression("close > sma + mult * atr")
    env = {
        "close": np.array([10.0, 12.0, 11.0]),
        "sma": np.array([9.0, 9.0, 9.0]),
        "atr": np.array([1.0, 1.0, 1.0]),
        "mult": 2.0,
    }
    assert expr.signal(env).tolist() == [False, True, False]


def test_shift_and_minmax():
    expr = compile_expression("a > shift(a, 1)")
    assert expr.signal({"a": np.array([1.0, 3.0, 2.0])}).tolist() == [False, True, False]
    expr2 = compile_expression("maximum(a, b) >= 5")
    assert expr2.signal({"a": np.array([1, 6]), "b": np.array([5, 0])}).tolist() == [True, True]


def test_unknown_identifier_raises():
    with pytest.raises(RuleError, match="unknown identifier"):
        compile_expression("mystery > 1").signal({"close": np.array([1.0])})


def test_unknown_function_raises():
    with pytest.raises(RuleError):
        compile_expression("magic(close)")


def test_malformed_expression_raises():
    with pytest.raises(RuleError):
        compile_expression("close >")


def test_trailing_whitespace_is_allowed():
    assert compile_expression("close > 1   ").signal({"close": np.array([2.0])}).tolist() == [True]


def test_config_template_expressions_compile():
    from strategy_combinator.config import load_config

    config = load_config()
    for template in config.search_space.templates:
        compile_expression(template.entry)
        compile_expression(template.exit)
