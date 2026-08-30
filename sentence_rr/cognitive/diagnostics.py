"""Helpers for exact no-op comparisons without touching native dynamics."""

from __future__ import annotations

from typing import Any

import numpy as np


def normalize_value(value: Any) -> Any:
    """Recursively turn numpy-heavy structures into pure Python values."""

    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: normalize_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [normalize_value(item) for item in value]
    if isinstance(value, tuple):
        return [normalize_value(item) for item in value]
    return value


def normalize_transition(
    observation: np.ndarray,
    reward: float,
    terminated: bool,
    truncated: bool,
    info: dict[str, Any],
) -> dict[str, Any]:
    """Canonicalize one reset/step result for exact identity assertions."""

    return {
        "observation": normalize_value(observation),
        "reward": float(reward),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "info": normalize_value(info),
    }


def normalize_episode_log(log: dict[str, Any]) -> dict[str, Any]:
    """Canonicalize the serialized native episode log."""

    return normalize_value(log)
