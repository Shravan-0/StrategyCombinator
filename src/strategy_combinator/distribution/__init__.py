"""Distributed execution primitives."""

from .batches import (
    assign_batches,
    batch_id_for,
    iter_batch_indices,
    plan_batches,
    plan_summary,
    validate_no_overlap,
)

__all__ = [
    "assign_batches",
    "batch_id_for",
    "iter_batch_indices",
    "plan_batches",
    "plan_summary",
    "validate_no_overlap",
]