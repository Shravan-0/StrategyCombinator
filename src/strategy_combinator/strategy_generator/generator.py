"""Deterministic, lazy strategy combination generator.

The universe is a list of template blocks. Within a template, parameters are
grouped by constraints (e.g. fast < slow), each group is pre-enumerated, and the
template becomes a mixed-radix number system. This gives O(1) index lookup and
an exact count without materializing millions of strategy objects.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from typing import Any, Iterable, Iterator, Mapping, Sequence

from ..config import AppConfig, SearchSpaceConfig, TemplateSpec
from ..errors import ConfigError
from ..models import iso_utc
from ..strategy_rules import RuleError, compile_expression
from ..version import ENGINE_VERSION


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


@dataclass(frozen=True)
class Dimension:
    name: str
    values: tuple[Any, ...]


@dataclass(frozen=True)
class TemplateLayout:
    template: TemplateSpec
    dimensions: tuple[Dimension, ...]
    groups: tuple[tuple[str, ...], ...]
    group_values: tuple[tuple[tuple[Any, ...], ...], ...]
    offset: int
    size: int

    def unrank(self, local_index: int) -> dict[str, Any]:
        if local_index < 0 or local_index >= self.size:
            raise IndexError("combination index outside template block")
        remainder = local_index
        chosen: dict[str, Any] = {}
        for names, values in zip(reversed(self.groups), reversed(self.group_values)):
            digit = remainder % len(values)
            remainder //= len(values)
            for name, value in zip(names, values[digit]):
                chosen[name] = value
        return {dimension.name: chosen[dimension.name] for dimension in self.dimensions}


@dataclass(frozen=True)
class SearchSpaceManifest:
    search_space_version: str
    config_version: str
    config_hash: str
    engine_version: str
    scheme: str
    total_combinations: int
    template_counts: Mapping[str, int]
    template_offsets: Mapping[str, int]
    batch_size: int
    constraints: tuple[str, ...]
    sides: tuple[str, ...]
    generated_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "search_space_version": self.search_space_version,
            "config_version": self.config_version,
            "config_hash": self.config_hash,
            "engine_version": self.engine_version,
            "scheme": self.scheme,
            "total_combinations": self.total_combinations,
            "template_counts": dict(self.template_counts),
            "template_offsets": dict(self.template_offsets),
            "batch_size": self.batch_size,
            "constraints": list(self.constraints),
            "sides": list(self.sides),
            "generated_utc": self.generated_utc,
        }


class _UnionFind:
    def __init__(self, names: Sequence[str]) -> None:
        self.parent = {name: name for name in names}

    def find(self, name: str) -> str:
        root = name
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[name] != name:
            self.parent[name], name = root, self.parent[name]
        return root

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def _unique_values(values: Iterable[Any]) -> tuple[Any, ...]:
    seen: set[str] = set()
    out: list[Any] = []
    for value in values:
        key = canonical_json(value)
        if key not in seen:
            seen.add(key)
            out.append(value)
    return tuple(out)


def _flatten_env(params: Mapping[str, Any]) -> dict[str, Any]:
    env: dict[str, Any] = {}
    for name, value in params.items():
        env[name] = value
        if isinstance(value, Mapping):
            for key, nested in value.items():
                env[f"{name}.{key}"] = nested
    return env


def _resolve_identifier(identifier: str, params: Mapping[str, Any]) -> tuple[str, Any]:
    if identifier in params:
        return identifier, params[identifier]
    root, _, leaf = identifier.partition(".")
    if root in params and leaf:
        value = params[root]
        for part in leaf.split("."):
            if not isinstance(value, Mapping) or part not in value:
                raise ConfigError(f"constraint identifier {identifier!r} cannot be resolved")
            value = value[part]
        return root, value
    raise ConfigError(f"constraint identifier {identifier!r} is not a template parameter")


def _dimension_for_identifier(
    identifier: str, params: Mapping[str, Any]
) -> str:
    root, _, leaf = identifier.partition(".")
    if root not in params:
        raise ConfigError(f"constraint identifier {identifier!r} is not a template parameter")
    if leaf:
        values = params[root]
        if not isinstance(values, (list, tuple)) or not values or not all(
            isinstance(value, Mapping) for value in values
        ):
            raise ConfigError(f"constraint identifier {identifier!r} expects a mapping parameter")
    return root


def _constraint_applies(text: str, params: Mapping[str, Any]) -> bool:
    try:
        compiled = compile_expression(text)
    except RuleError as exc:
        raise ConfigError(f"invalid constraint {text!r}: {exc}") from exc
    if not compiled.identifiers:
        raise ConfigError(f"constraint {text!r} has no parameter identifiers")
    for identifier in compiled.identifiers:
        try:
            _dimension_for_identifier(identifier, params)
        except ConfigError:
            return False
    return True


def _build_layout(
    template: TemplateSpec,
    offset: int,
    sides: tuple[str, ...],
    max_group_enumeration: int,
    constraints: Sequence[str],
) -> TemplateLayout:
    params = template.params
    dimension_names = list(params.keys())
    dimensions = tuple(Dimension(name, _unique_values(values)) for name, values in params.items())
    if any(not dim.values for dim in dimensions):
        raise ConfigError(f"template {template.id}: empty parameter grid")

    applicable: list[str] = [
        text for text in constraints if _constraint_applies(text, params)
    ]

    compiled_constraints = []
    for text in applicable:
        try:
            compiled = compile_expression(text)
        except RuleError as exc:
            raise ConfigError(f"template {template.id}: invalid constraint {text!r}: {exc}") from exc
        compiled_constraints.append(compiled)

    uf = _UnionFind(dimension_names)
    constraint_dims: dict[str, set[str]] = {}
    for text, compiled in zip(applicable, compiled_constraints):
        names: set[str] = set()
        for identifier in compiled.identifiers:
            names.add(_dimension_for_identifier(identifier, params))
        constraint_dims[text] = names
        ordered = [name for name in dimension_names if name in names]
        for left, right in zip(ordered, ordered[1:]):
            uf.union(left, right)

    groups: list[tuple[str, ...]] = []
    covered: set[str] = set()
    for name in dimension_names:
        if name in covered:
            continue
        root = uf.find(name)
        group = tuple(dimension_names[i] for i in range(len(dimension_names)) if uf.find(dimension_names[i]) == root)
        groups.append(group)
        covered.update(group)

    if len(sides) > 1:
        groups.append(("__side__",))

    dimension_lookup = {dim.name: dim for dim in dimensions}
    group_values: list[tuple[tuple[Any, ...], ...]] = []
    for group in groups:
        if group == ("__side__",):
            group_values.append(tuple((side,) for side in sides))
            continue

        value_lists = [dimension_lookup[name].values for name in group]
        total = 1
        for values in value_lists:
            total *= len(values)
        if total > max_group_enumeration:
            raise ConfigError(
                f"template {template.id}: constraint group {group} enumerates {total} "
                f"candidates, above max_group_enumeration={max_group_enumeration}"
            )

        relevant = [
            compiled
            for text, compiled in zip(applicable, compiled_constraints)
            if constraint_dims[text] & set(group)
        ]
        valid: list[tuple[Any, ...]] = []
        for combo in itertools.product(*value_lists):
            candidate = {name: value for name, value in zip(group, combo)}
            env = _flatten_env(candidate)
            ok = True
            for compiled in relevant:
                try:
                    value = compiled.evaluate(env)
                except RuleError as exc:
                    raise ConfigError(
                        f"template {template.id}: constraint {compiled.text!r} failed: {exc}"
                    ) from exc
                if isinstance(value, Mapping) or not bool(value):
                    ok = False
                    break
            if ok:
                valid.append(tuple(combo))
        if not valid:
            raise ConfigError(f"template {template.id}: constraints remove every combination")
        group_values.append(tuple(valid))

    size = 1
    for values in group_values:
        size *= len(values)

    return TemplateLayout(
        template=template,
        dimensions=dimensions,
        groups=tuple(groups),
        group_values=tuple(group_values),
        offset=offset,
        size=size,
    )


class SearchSpace:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.search_space: SearchSpaceConfig = config.search_space
        self.sides: tuple[str, ...] = (
            ("long", "short") if config.market.market.allow_short else ("long",)
        )
        all_constraints = tuple(self.search_space.constraints)
        templates = self.search_space.templates
        for text in all_constraints:
            if not any(_constraint_applies(text, template.params) for template in templates):
                raise ConfigError(
                    f"constraint {text!r} does not reference any template parameter"
                )
        self._layouts: list[TemplateLayout] = []
        offset = 0
        for template in templates:
            layout = _build_layout(
                template,
                offset,
                self.sides,
                self.search_space.generator.max_group_enumeration,
                all_constraints,
            )
            if offset + layout.size > self.search_space.generator.max_combinations:
                raise ConfigError(
                    f"template {template.id} pushes search space above "
                    f"max_combinations={self.search_space.generator.max_combinations}"
                )
            self._layouts.append(layout)
            offset += layout.size
        self.total = offset

    @property
    def version(self) -> str:
        return self.search_space.version

    def count(self) -> int:
        return self.total

    def template_layouts(self) -> tuple[TemplateLayout, ...]:
        return tuple(self._layouts)

    def layout_for(self, index: int) -> tuple[TemplateLayout, int]:
        if index < 0 or index >= self.total:
            raise IndexError(f"combination index {index} outside [0, {self.total})")
        for layout in self._layouts:
            if index < layout.offset + layout.size:
                return layout, index - layout.offset
        raise IndexError(index)  # pragma: no cover - defensive

    def params_at(self, index: int) -> dict[str, Any]:
        layout, local = self.layout_for(index)
        return layout.unrank(local)

    def strategy_id(self, index: int) -> str:
        generator = self.search_space.generator
        return f"{generator.stable_id_prefix}{index:0{generator.id_width}d}"

    def config_at(self, index: int) -> dict[str, Any]:
        layout, local = self.layout_for(index)
        raw = layout.unrank(local)
        side = raw.pop("__side__", self.sides[0])
        template = layout.template
        params = {name: raw[name] for name in template.params}
        return {
            "strategy_id": self.strategy_id(index),
            "combination_index": index,
            "template_id": template.id,
            "family": template.family,
            "search_space_version": self.version,
            "config_version": self.config.config_version,
            "side": side,
            "indicators": list(template.indicators),
            "entry": template.entry,
            "exit": template.exit,
            "params": params,
        }

    def iter_range(self, start: int, end: int) -> Iterator[tuple[int, dict[str, Any]]]:
        if start < 0 or end < start or end > self.total:
            raise IndexError(f"invalid range [{start}, {end}) for size {self.total}")
        for index in range(start, end):
            yield index, self.config_at(index)

    def manifest(self) -> SearchSpaceManifest:
        counts = {layout.template.id: layout.size for layout in self._layouts}
        offsets = {layout.template.id: layout.offset for layout in self._layouts}
        return SearchSpaceManifest(
            search_space_version=self.version,
            config_version=self.config.config_version,
            config_hash=self.config.config_hash,
            engine_version=ENGINE_VERSION,
            scheme=self.search_space.generator.scheme,
            total_combinations=self.total,
            template_counts=counts,
            template_offsets=offsets,
            batch_size=self.config.execution.workers.batch_size,
            constraints=self.search_space.constraints,
            sides=self.sides,
            generated_utc=iso_utc(),
        )


def build_search_space(config: AppConfig) -> SearchSpace:
    return SearchSpace(config)
