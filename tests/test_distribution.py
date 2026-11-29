from __future__ import annotations

import pytest

from strategy_combinator.distribution import (
    assign_batches,
    batch_id_for,
    plan_batches,
    validate_no_overlap,
)
from strategy_combinator.errors import BatchRangeError


def test_nine_hundred_million_batch_plan():
    batches = plan_batches("scale", "sc-v1", 900_000_000, 100_000)
    assert len(batches) == 9000
    assert batches[0].start_index == 0
    assert batches[0].end_index == 100_000
    assert batches[-1].end_index == 900_000_000
    assert sum(batch.count for batch in batches) == 900_000_000
    validate_no_overlap(batches)
    assert batches[1].batch_id == batch_id_for(100_000, 200_000)


def test_partial_last_batch():
    batches = plan_batches("x", "v", 32, 25)
    assert [batch.count for batch in batches] == [25, 7]


def test_assignment_has_no_overlap():
    batches = plan_batches("x", "v", 1000, 100)
    assignment = assign_batches(batches, 3)
    assert sum(len(items) for items in assignment.values()) == len(batches)
    flattened = [batch for items in assignment.values() for batch in items]
    validate_no_overlap(flattened)
    assert len({batch.batch_id for batch in flattened}) == len(batches)


def test_overlap_is_rejected():
    batches = plan_batches("x", "v", 300, 100)
    with pytest.raises(BatchRangeError):
        validate_no_overlap([batches[0], batches[0]])


def test_invalid_ranges():
    with pytest.raises(BatchRangeError):
        plan_batches("x", "v", 100, 10, start=50, end=40)
    with pytest.raises(BatchRangeError):
        plan_batches("x", "v", 100, 0)
