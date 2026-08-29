"""Unambiguous aggregate behavior metrics for sentence-level rollouts.

Rates are micro-averaged across all supplied episodes: their reported
``numerator`` and ``denominator`` are the exact aggregate counts used.  Means
use the episode count as denominator.  Every value carries a prose definition
so downstream reports cannot silently change the estimand.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any


BEHAVIOR_METRIC_NAMES = (
    "skip_rate",
    "regression_rate",
    "mean_episode_steps",
    "stop_position",
    "coverage",
    "terminal_comprehension",
    "episode_return",
)

METRIC_DEFINITIONS = {
    "skip_rate": (
        "Total valid SKIP actions divided by total valid movement actions "
        "(READ + SKIP + REGRESS) across episodes; defined as 0 when there "
        "are no valid movement actions."
    ),
    "regression_rate": (
        "Total valid REGRESS actions divided by total valid movement actions "
        "(READ + SKIP + REGRESS) across episodes; defined as 0 when there "
        "are no valid movement actions."
    ),
    "mean_episode_steps": (
        "Sum of environment steps, including STOP and invalid actions, divided "
        "by the number of completed episodes."
    ),
    "stop_position": (
        "Sum across episodes of the normalized final cursor position "
        "(cursor_index + 1) / sentence_len divided by episode count. This is "
        "the end position for truncated episodes and is 0 for STOP before word 0."
    ),
    "coverage": (
        "Total terminal word positions with belief > 0 divided by total sentence "
        "word positions across episodes."
    ),
    "terminal_comprehension": (
        "Sum of all terminal word beliefs divided by total sentence word positions "
        "across episodes (a word-weighted mean belief)."
    ),
    "episode_return": (
        "Sum of undiscounted episode returns divided by the number of completed "
        "episodes."
    ),
    "skip_on_no_preview_rate": (
        "Total valid SKIP actions crossing a word with no preview candidates "
        "divided by total valid SKIP actions; defined as 0 when there are no skips."
    ),
    "invalid_action_rate": (
        "Total invalid actions divided by total environment steps across episodes."
    ),
    "truncation_rate": (
        "Number of truncated episodes divided by the number of completed episodes."
    ),
}


def _metric(name: str, numerator: float, denominator: float) -> dict[str, Any]:
    if denominator < 0.0:
        raise ValueError(f"metric denominator for {name} cannot be negative")
    value = numerator / denominator if denominator else 0.0
    if not math.isfinite(value):
        raise ValueError(f"metric {name} is not finite")
    return {
        "value": float(value),
        "numerator": float(numerator),
        "denominator": float(denominator),
        "definition": METRIC_DEFINITIONS[name],
    }


def _summary(log: Mapping[str, Any]) -> Mapping[str, Any]:
    summary = log.get("summary")
    if not isinstance(summary, Mapping):
        raise ValueError("episode log is missing a mapping-valued summary")
    return summary


def _truncated(log: Mapping[str, Any]) -> bool:
    if "truncated" in log:
        return bool(log["truncated"])
    transitions = log.get("transitions", [])
    if isinstance(transitions, Sequence) and transitions:
        final = transitions[-1]
        if isinstance(final, Mapping):
            return bool(final.get("truncated", False))
    return False


def compute_behavior_metrics(
    episode_logs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute the seven locked metrics plus three diagnostic rates."""

    if not episode_logs:
        raise ValueError("episode_logs must contain at least one completed episode")

    episode_count = len(episode_logs)
    skip_count = 0
    regression_count = 0
    movement_count = 0
    total_steps = 0
    normalized_positions = 0.0
    covered_words = 0
    belief_sum = 0.0
    total_words = 0
    return_sum = 0.0
    no_preview_skip_count = 0
    invalid_action_count = 0
    truncation_count = 0

    for log in episode_logs:
        summary = _summary(log)
        reads = int(summary["read_count"])
        skips = int(summary["skip_count"])
        regressions = int(summary["regression_count"])
        steps = int(summary["steps"])
        sentence_len = int(summary["sentence_len"])
        cursor_index = int(summary["cursor_index"])
        beliefs = [float(value) for value in summary["beliefs"]]
        if sentence_len < 1 or len(beliefs) != sentence_len:
            raise ValueError("episode summary sentence_len and beliefs disagree")

        skip_count += skips
        regression_count += regressions
        movement_count += reads + skips + regressions
        total_steps += steps
        normalized_positions += min(
            1.0, max(0.0, (cursor_index + 1) / sentence_len)
        )
        covered_words += sum(value > 0.0 for value in beliefs)
        belief_sum += sum(beliefs)
        total_words += sentence_len
        return_sum += float(log["episode_return"])
        no_preview_skip_count += int(summary["skip_on_no_preview_count"])
        invalid_action_count += int(summary["invalid_action_count"])
        truncation_count += int(_truncated(log))

    result: dict[str, Any] = {
        "num_episodes": episode_count,
        "skip_rate": _metric("skip_rate", skip_count, movement_count),
        "regression_rate": _metric(
            "regression_rate", regression_count, movement_count
        ),
        "mean_episode_steps": _metric(
            "mean_episode_steps", total_steps, episode_count
        ),
        "stop_position": _metric(
            "stop_position", normalized_positions, episode_count
        ),
        "coverage": _metric("coverage", covered_words, total_words),
        "terminal_comprehension": _metric(
            "terminal_comprehension", belief_sum, total_words
        ),
        "episode_return": _metric("episode_return", return_sum, episode_count),
        "skip_on_no_preview_rate": _metric(
            "skip_on_no_preview_rate", no_preview_skip_count, skip_count
        ),
        "invalid_action_rate": _metric(
            "invalid_action_rate", invalid_action_count, total_steps
        ),
        "truncation_rate": _metric(
            "truncation_rate", truncation_count, episode_count
        ),
    }
    return result
