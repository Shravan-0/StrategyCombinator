"""Engine version metadata. Bump ENGINE_VERSION on any result-affecting change."""

from __future__ import annotations

ENGINE_VERSION = "0.2.0-phase4"
AUDIT_VERSION = "1"
SCHEMA_VERSION = "1"
CONFIG_VERSION = "1"


def dataset_version_from_sha256(sha256: str, row_count: int) -> str:
    """Deterministic dataset version: checksum prefix + row count."""
    return f"ds-{sha256[:16]}-{row_count}"


def search_space_version(config_version: str) -> str:
    """Search-space version is derived from the full config hash (Phase 2)."""
    return f"ss-{config_version[:16]}"
