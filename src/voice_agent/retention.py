"""Configurable retention windows (Stage D). Legal numbers stay env-driven."""

from __future__ import annotations

import os


def retention_days_default() -> int:
    try:
        return max(1, int(os.getenv("MEMORY_RETENTION_DAYS", "30")))
    except ValueError:
        return 30


def retention_days_churned() -> int:
    try:
        return max(1, int(os.getenv("MEMORY_RETENTION_DAYS_CHURNED", "30")))
    except ValueError:
        return 30


def retention_days_never_onboarded() -> int:
    try:
        return max(1, int(os.getenv("MEMORY_RETENTION_DAYS_NEVER_ONBOARDED", "7")))
    except ValueError:
        return 7


def retention_config() -> dict[str, int]:
    return {
        "active_default_days": retention_days_default(),
        "churned_days": retention_days_churned(),
        "never_onboarded_days": retention_days_never_onboarded(),
    }
