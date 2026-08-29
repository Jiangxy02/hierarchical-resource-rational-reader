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
    "frontier_coverage",
    "cursor_position",
    "information_coverage",
    "comprehension_score",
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
    "frontier_coverage": (
        "Total true entries in the terminal ever_reached bitmaps divided by "
        "total sentence word positions; this monotone reach metric is never "
        "used as v2 comprehension."
    ),
    "cursor_position": (
        "Mean across episodes of the terminal normalized cursor position "
        "(cursor_index + 1) / sentence_len; unlike frontier coverage this can "
        "decrease after REGRESS."
    ),
    "information_coverage": (
        "Sum of terminal task-relevance-weighted acquired information divided "
        "by the sum of task relevance weights."
    ),
    "comprehension_score": (
        "Versioned terminal comprehension: v1 posterior-belief mean; v2 task-"
        "weighted information coverage."
    ),
    "coverage": (
        "Compatibility alias: v1 terminal belief>0 position coverage; v2 "
        "information coverage."
    ),
    "terminal_comprehension": (
        "Compatibility alias for comprehension_score: v1 is the word-weighted "
        "posterior-belief mean; v2 is task-weighted information coverage."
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
    """Compute versioned behavior metrics plus three diagnostic rates."""

    if not episode_logs:
        raise ValueError("episode_logs must contain at least one completed episode")

    episode_count = len(episode_logs)
    skip_count = 0
    regression_count = 0
    movement_count = 0
    total_steps = 0
    normalized_positions = 0.0
    frontier_reached_words = 0
    covered_words = 0
    information_weighted_sum = 0.0
    information_weight_sum = 0.0
    comprehension_sum = 0.0
    comprehension_denominator = 0.0
    total_words = 0
    return_sum = 0.0
    no_preview_skip_count = 0
    invalid_action_count = 0
    truncation_count = 0
    semantics_versions: set[str] = set()

    for log in episode_logs:
        summary = _summary(log)
        reads = int(summary["read_count"])
        skips = int(summary["skip_count"])
        regressions = int(summary["regression_count"])
        steps = int(summary["steps"])
        sentence_len = int(summary["sentence_len"])
        cursor_index = int(summary["cursor_index"])
        beliefs = [float(value) for value in summary["beliefs"]]
        ever_reached = [bool(value) for value in summary["ever_reached"]]
        acquired = [float(value) for value in summary["acquired_information"]]
        relevance = [float(value) for value in summary["task_relevance_weights"]]
        if sentence_len < 1 or len(beliefs) != sentence_len:
            raise ValueError("episode summary sentence_len and beliefs disagree")
        if not (
            len(ever_reached) == len(acquired) == len(relevance) == sentence_len
        ):
            raise ValueError("episode summary information vectors disagree")
        semantics = str(summary.get("environment_semantics_version", "v1"))
        semantics_versions.add(semantics)

        skip_count += skips
        regression_count += regressions
        movement_count += reads + skips + regressions
        total_steps += steps
        normalized_positions += min(
            1.0, max(0.0, (cursor_index + 1) / sentence_len)
        )
        frontier_reached_words += sum(ever_reached)
        covered_words += sum(value > 0.0 for value in beliefs)
        episode_information_weight = sum(relevance)
        episode_information_sum = sum(
            weight * value for weight, value in zip(relevance, acquired, strict=True)
        )
        information_weighted_sum += episode_information_sum
        information_weight_sum += episode_information_weight
        if semantics == "v2_ideal":
            comprehension_sum += episode_information_sum
            comprehension_denominator += episode_information_weight
        else:
            comprehension_sum += sum(beliefs)
            comprehension_denominator += sentence_len
        total_words += sentence_len
        return_sum += float(log["episode_return"])
        no_preview_skip_count += int(summary["skip_on_no_preview_count"])
        invalid_action_count += int(summary["invalid_action_count"])
        truncation_count += int(_truncated(log))

    if len(semantics_versions) != 1:
        raise ValueError(
            "behavior metrics cannot mix environment semantics versions: "
            f"{sorted(semantics_versions)}"
        )
    semantics_version = next(iter(semantics_versions))
    if semantics_version == "v2_ideal":
        coverage_numerator = information_weighted_sum
        coverage_denominator = information_weight_sum
    else:
        coverage_numerator = covered_words
        coverage_denominator = total_words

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
        "frontier_coverage": _metric(
            "frontier_coverage", frontier_reached_words, total_words
        ),
        "cursor_position": _metric(
            "cursor_position", normalized_positions, episode_count
        ),
        "information_coverage": _metric(
            "information_coverage",
            information_weighted_sum,
            information_weight_sum,
        ),
        "comprehension_score": _metric(
            "comprehension_score",
            comprehension_sum,
            comprehension_denominator,
        ),
        "coverage": _metric(
            "coverage",
            coverage_numerator,
            coverage_denominator,
        ),
        "terminal_comprehension": _metric(
            "terminal_comprehension",
            comprehension_sum,
            comprehension_denominator,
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
