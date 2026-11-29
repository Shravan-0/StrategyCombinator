"""Deterministic batch planning and worker assignment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator, Sequence

from ..errors import BatchRangeError
from ..models import BatchSpec


def batch_id_for(start: int, end: int) -> str:
    return f"B{start:012d}_{end:012d}"


def plan_batches(
    experiment_id: str,
    search_space_version: str,
    total: int,
    batch_size: int,
    start: int = 0,
    end: int | None = None,
) -> list[BatchSpec]:
    if total < 0:
        raise BatchRangeError("search-space size must be >= 0")
    if batch_size <= 0:
        raise BatchRangeError("batch_size must be > 0")
    stop = total if end is None else end
    if start < 0 or stop <= start or stop > total:
        raise BatchRangeError(f"invalid batch range [{start}, {stop}) for size {total}")
    specs: list[BatchSpec] = []
    cursor = start
    while cursor < stop:
        batch_end = min(cursor + batch_size, stop)
        specs.append(
            BatchSpec(
                experiment_id=experiment_id,
                batch_id=batch_id_for(cursor, batch_end),
                search_space_version=search_space_version,
                start_index=cursor,
                end_index=batch_end,
            )
        )
        cursor = batch_end
    return specs


def validate_no_overlap(batches: Sequence[BatchSpec]) -> None:
    ordered = sorted(batches, key=lambda item: item.start_index)
    for previous, current in zip(ordered, ordered[1:]):
        if current.start_index < previous.end_index:
            raise BatchRangeError(
                f"overlapping batches {previous.batch_id} and {current.batch_id}"
            )


def assign_batches(
    batches: Sequence[BatchSpec], worker_count: int
) -> dict[int, list[BatchSpec]]:
    if worker_count < 1:
        raise BatchRangeError("worker_count must be >= 1")
    validate_no_overlap(batches)
    assignment: dict[int, list[BatchSpec]] = {index: [] for index in range(worker_count)}
    for position, batch in enumerate(sorted(batches, key=lambda item: item.start_index)):
        assignment[position % worker_count].append(batch)
    return assignment


def iter_batch_indices(batch: BatchSpec) -> Iterator[int]:
    yield from range(batch.start_index, batch.end_index)


def plan_summary(batches: Iterable[BatchSpec]) -> dict[str, int]:
    items = list(batches)
    return {
        "batch_count": len(items),
        "first_index": min((item.start_index for item in items), default=0),
        "last_index": max((item.end_index for item in items), default=0),
        "total_combinations": sum(item.count for item in items),
    }
