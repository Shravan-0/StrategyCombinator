"""Exception hierarchy. All engine errors derive from StrategyCombinatorError."""

from __future__ import annotations


class StrategyCombinatorError(Exception):
    """Base class for all project errors."""

    exit_code = 2


class ConfigError(StrategyCombinatorError):
    """Invalid or inconsistent configuration."""

    def __init__(self, errors: list[str] | str) -> None:
        self.errors = [errors] if isinstance(errors, str) else list(errors)
        super().__init__("; ".join(self.errors))


class DataError(StrategyCombinatorError):
    """Dataset is missing, unreadable or structurally invalid."""


class AuditError(DataError):
    """Audit could not be completed."""


class MarketDataGuardError(StrategyCombinatorError):
    """Attempted unsafe access to the read-only market-data tree."""

    exit_code = 3


class SchemaError(DataError):
    """Unexpected column set / dtype."""


class ConversionRefused(DataError):
    """Conversion blocked by the approval gate or safety policy."""

    exit_code = 4


class BatchRangeError(StrategyCombinatorError):
    """Invalid or overlapping combination index range."""


class CheckpointError(StrategyCombinatorError):
    """Checkpoint state is inconsistent or corrupted."""
