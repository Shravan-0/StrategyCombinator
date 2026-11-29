"""Safe arithmetic/comparison expression language for trading rules.

Supported grammar:
    OR / AND / NOT, comparisons, + - * /, parentheses, numeric literals,
    identifiers and functions: cross_up, cross_down, cross_above, cross_under,
    shift, abs, minimum, maximum.

No Python eval/exec is used. Unknown identifiers fail at compile time.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Iterable, Mapping

import numpy as np

from ..errors import StrategyCombinatorError


class RuleError(StrategyCombinatorError):
    """Invalid strategy rule expression."""


_TOKEN = re.compile(
    r"""
    \s*(?:
        (?P<number>\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)
      | (?P<ident>[A-Za-z_][A-Za-z0-9_.]*)
      | (?P<op>>=|<=|==|!=|>|<|\+|-|\*|/|\(|\)|,)
    )
    """,
    re.VERBOSE,
)

_COMPARISONS = {">", "<", ">=", "<=", "==", "!="}
_FUNCTIONS = {
    "cross_up": 2,
    "cross_down": 2,
    "cross_above": 2,
    "cross_under": 2,
    "cross_below": 2,
    "shift": 2,
    "abs": 1,
    "minimum": 2,
    "maximum": 2,
}


@dataclass(frozen=True)
class Token:
    kind: str
    value: str


def tokenize(text: str) -> list[Token]:
    tokens: list[Token] = []
    position = 0
    while position < len(text):
        if not text[position:].strip():
            break
        match = _TOKEN.match(text, position)
        if not match:
            raise RuleError(f"unexpected character at position {position} in {text!r}")
        position = match.end()
        if match.group("number") is not None:
            tokens.append(Token("number", match.group("number")))
        elif match.group("ident") is not None:
            value = match.group("ident")
            upper = value.upper()
            if upper in {"AND", "OR", "NOT"}:
                tokens.append(Token("op", upper))
            else:
                tokens.append(Token("ident", value))
        else:
            tokens.append(Token("op", match.group("op")))
    tokens.append(Token("eof", ""))
    return tokens


class _Parser:
    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> Token:
        return self.tokens[self.pos]

    def take(self) -> Token:
        token = self.tokens[self.pos]
        self.pos += 1
        return token

    def expect(self, value: str) -> Token:
        token = self.take()
        if token.value != value:
            raise RuleError(f"expected {value!r}, got {token.value!r}")
        return token

    def parse(self) -> tuple:
        node = self.parse_or()
        if self.peek().kind != "eof":
            raise RuleError(f"unexpected token {self.peek().value!r}")
        return node

    def parse_or(self) -> tuple:
        node = self.parse_and()
        while self.peek().value.upper() == "OR":
            self.take()
            node = ("or", node, self.parse_and())
        return node

    def parse_and(self) -> tuple:
        node = self.parse_not()
        while self.peek().value.upper() == "AND":
            self.take()
            node = ("and", node, self.parse_not())
        return node

    def parse_not(self) -> tuple:
        if self.peek().value.upper() == "NOT":
            self.take()
            return ("not", self.parse_not())
        return self.parse_comparison()

    def parse_comparison(self) -> tuple:
        node = self.parse_additive()
        if self.peek().value in _COMPARISONS:
            op = self.take().value
            node = ("cmp", op, node, self.parse_additive())
        return node

    def parse_additive(self) -> tuple:
        node = self.parse_multiplicative()
        while self.peek().value in {"+", "-"}:
            op = self.take().value
            node = ("bin", op, node, self.parse_multiplicative())
        return node

    def parse_multiplicative(self) -> tuple:
        node = self.parse_unary()
        while self.peek().value in {"*", "/"}:
            op = self.take().value
            node = ("bin", op, node, self.parse_unary())
        return node

    def parse_unary(self) -> tuple:
        if self.peek().value == "-":
            self.take()
            return ("neg", self.parse_unary())
        if self.peek().value == "+":
            self.take()
            return self.parse_unary()
        return self.parse_primary()

    def parse_primary(self) -> tuple:
        token = self.take()
        if token.kind == "number":
            return ("num", float(token.value))
        if token.kind == "ident":
            if self.peek().value == "(":
                self.take()
                args: list[tuple] = []
                if self.peek().value != ")":
                    args.append(self.parse_or())
                    while self.peek().value == ",":
                        self.take()
                        args.append(self.parse_or())
                self.expect(")")
                name = token.value
                if name not in _FUNCTIONS:
                    raise RuleError(f"unknown function {name!r}")
                if len(args) != _FUNCTIONS[name]:
                    raise RuleError(
                        f"{name} expects {_FUNCTIONS[name]} arguments, got {len(args)}"
                    )
                return ("call", name, tuple(args))
            return ("ident", token.value)
        if token.value == "(":
            node = self.parse_or()
            self.expect(")")
            return node
        raise RuleError(f"unexpected token {token.value!r}")


def _identifiers(node: tuple, out: set[str]) -> None:
    kind = node[0]
    if kind == "ident":
        out.add(node[1])
    elif kind in {"and", "or"}:
        _identifiers(node[1], out)
        _identifiers(node[2], out)
    elif kind == "not":
        _identifiers(node[1], out)
    elif kind == "neg":
        _identifiers(node[1], out)
    elif kind == "cmp":
        _identifiers(node[2], out)
        _identifiers(node[3], out)
    elif kind == "bin":
        _identifiers(node[2], out)
        _identifiers(node[3], out)
    elif kind == "call":
        for arg in node[2]:
            _identifiers(arg, out)


def _finite(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return np.isfinite(value)
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return value


def _truth(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        if value.dtype == np.bool_:
            return value
        finite = np.isfinite(value)
        return np.where(finite, value != 0, False)
    try:
        return bool(value) and math.isfinite(float(value)) and float(value) != 0.0
    except (TypeError, ValueError):
        return bool(value)


def _compare(op: str, left: Any, right: Any) -> Any:
    operations = {
        ">": np.greater,
        "<": np.less,
        ">=": np.greater_equal,
        "<=": np.less_equal,
        "==": np.equal,
        "!=": np.not_equal,
    }
    with np.errstate(invalid="ignore"):
        result = operations[op](left, right)
    valid = np.logical_and(_finite(left), _finite(right))
    return np.logical_and(result, valid) if isinstance(result, np.ndarray) else bool(result and valid)


def _shift(value: Any, count: Any) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    n = int(count)
    if n < 0:
        raise RuleError("shift count must be >= 0")
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    if n == 0:
        return arr.copy()
    if n < arr.size:
        out[n:] = arr[:-n]
    return out


def _cross(left: Any, right: Any, direction: str) -> np.ndarray:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.shape != b.shape:
        a, b = np.broadcast_arrays(a, b)
    prev_a = np.full(a.shape, np.nan)
    prev_b = np.full(b.shape, np.nan)
    if a.size > 1:
        prev_a[1:] = a[:-1]
        prev_b[1:] = b[:-1]
    usable = (
        np.isfinite(a)
        & np.isfinite(b)
        & np.isfinite(prev_a)
        & np.isfinite(prev_b)
    )
    if direction == "up":
        crossed = (prev_a <= prev_b) & (a > b)
    else:
        crossed = (prev_a >= prev_b) & (a < b)
    return np.logical_and(crossed, usable)


def _eval(node: tuple, env: Mapping[str, Any]) -> Any:
    kind = node[0]
    if kind == "num":
        return node[1]
    if kind == "ident":
        name = node[1]
        if name not in env:
            raise RuleError(f"unknown identifier {name!r}")
        return env[name]
    if kind == "neg":
        return -_eval(node[1], env)
    if kind == "not":
        return np.logical_not(_truth(_eval(node[1], env)))
    if kind == "and":
        return np.logical_and(_truth(_eval(node[1], env)), _truth(_eval(node[2], env)))
    if kind == "or":
        return np.logical_or(_truth(_eval(node[1], env)), _truth(_eval(node[2], env)))
    if kind == "cmp":
        return _compare(node[1], _eval(node[2], env), _eval(node[3], env))
    if kind == "bin":
        op = node[1]
        left = _eval(node[2], env)
        right = _eval(node[3], env)
        with np.errstate(divide="ignore", invalid="ignore"):
            if op == "+":
                return left + right
            if op == "-":
                return left - right
            if op == "*":
                return left * right
            return left / right
    if kind == "call":
        name = node[1]
        args = [_eval(arg, env) for arg in node[2]]
        if name in {"cross_up", "cross_above"}:
            return _cross(args[0], args[1], "up")
        if name in {"cross_down", "cross_under", "cross_below"}:
            return _cross(args[0], args[1], "down")
        if name == "shift":
            return _shift(args[0], args[1])
        if name == "abs":
            return np.abs(args[0])
        if name == "minimum":
            return np.minimum(args[0], args[1])
        if name == "maximum":
            return np.maximum(args[0], args[1])
    raise RuleError(f"cannot evaluate expression node {kind!r}")


@dataclass(frozen=True)
class CompiledExpression:
    text: str
    ast: tuple
    identifiers: frozenset[str]

    def evaluate(self, env: Mapping[str, Any]) -> Any:
        try:
            return _eval(self.ast, env)
        except RuleError:
            raise
        except Exception as exc:  # pragma: no cover - defensive
            raise RuleError(f"failed to evaluate {self.text!r}: {exc}") from exc

    def signal(self, env: Mapping[str, Any]) -> np.ndarray:
        return np.asarray(_truth(self.evaluate(env)), dtype=bool)


@lru_cache(maxsize=512)
def compile_expression(text: str) -> CompiledExpression:
    if not isinstance(text, str) or not text.strip():
        raise RuleError("expression must be a non-empty string")
    tokens = tokenize(text)
    ast = _Parser(tokens).parse()
    identifiers: set[str] = set()
    _identifiers(ast, identifiers)
    return CompiledExpression(text=text.strip(), ast=ast, identifiers=frozenset(identifiers))


def require_identifiers(expression: CompiledExpression, allowed: Iterable[str]) -> None:
    unknown = expression.identifiers - set(allowed)
    if unknown:
        raise RuleError(
            f"expression {expression.text!r} references unknown series/parameters: "
            f"{sorted(unknown)}"
        )


def constraint_identifiers(expression: CompiledExpression) -> frozenset[str]:
    return expression.identifiers
