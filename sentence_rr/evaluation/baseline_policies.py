"""Evaluate deterministic fixed policies and a seeded uniform-random policy.

The evaluators are task-agnostic: task behavior comes entirely from the supplied
``ExperimentConfig``.  In v1, ``selective_skip`` uses only the next word's
extracted ``preview_predictability`` and ``has_preview`` flag; in v2 it uses the
configured causal placeholder quality and effective preview flag.  Its default
threshold is 0.5.  ``stop_when_satisfied`` reads until its current versioned
comprehension score reaches
the satisficing threshold; it never inspects future word truth.  Its provisional
default 0.40 was selected in T4b2 on this environment's arithmetic-mean bounded
belief scale, replacing the unreachable earlier evaluator default 0.60.  It
must not be conflated with the legacy sigmoid *shift* 0.5, which was defined
against a geometric mean of raw integration probabilities on a much higher
empirical scale.  Reported
``skip_rate`` is the episode-level fraction of valid movement actions that are
SKIP, averaged across sentences.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path
import json
from statistics import fmean, median
from typing import Any

import numpy as np
from numpy.random import Generator, default_rng

from sentence_rr.configs.schema import ExperimentConfig, load_config
from sentence_rr.data.splits import load_split
from sentence_rr.envs.sentence_rr_env import Action, SentenceResourceRationalEnv


Policy = Callable[[SentenceResourceRationalEnv, Generator, float, float], Action]
POLICY_NAMES = (
    "immediate_stop",
    "all_read",
    "all_skip",
    "selective_skip",
    "stop_when_satisfied",
    "random_policy",
)


def _immediate_stop(
    env: SentenceResourceRationalEnv,
    rng: Generator,
    selective_threshold: float,
    satisficing_threshold: float,
) -> Action:
    del env, rng, selective_threshold, satisficing_threshold
    return Action.STOP


def _all_read(
    env: SentenceResourceRationalEnv,
    rng: Generator,
    selective_threshold: float,
    satisficing_threshold: float,
) -> Action:
    del rng, selective_threshold, satisficing_threshold
    return Action.READ if bool(env.action_masks()[Action.READ]) else Action.STOP


def _all_skip(
    env: SentenceResourceRationalEnv,
    rng: Generator,
    selective_threshold: float,
    satisficing_threshold: float,
) -> Action:
    del rng, selective_threshold, satisficing_threshold
    mask = env.action_masks()
    if bool(mask[Action.SKIP]):
        return Action.SKIP
    if bool(mask[Action.READ]):
        return Action.READ
    return Action.STOP


def _selective_skip(
    env: SentenceResourceRationalEnv,
    rng: Generator,
    selective_threshold: float,
    satisficing_threshold: float,
) -> Action:
    del rng, satisficing_threshold
    if env.current_sentence is None:
        raise RuntimeError("policy requires a reset environment")
    next_index = env.idx + 1
    skip_is_spatially_valid = bool(env.action_masks()[Action.SKIP])
    has_preview = (
        next_index <= env.sentence_len - 1
        and bool(env.effective_has_preview[next_index])
    )
    if env.environment_semantics_version == "v1":
        predictable = (
            next_index <= env.sentence_len - 1
            and float(env.current_sentence["preview_predictability"][next_index])
            >= selective_threshold
        )
    else:
        predictable = (
            next_index <= env.sentence_len - 1
            and float(env.preview_qualities[next_index]) >= selective_threshold
        )
    if skip_is_spatially_valid and has_preview and predictable:
        return Action.SKIP
    if next_index <= env.sentence_len - 1:
        return Action.READ
    return Action.STOP


def _stop_when_satisfied(
    env: SentenceResourceRationalEnv,
    rng: Generator,
    selective_threshold: float,
    satisficing_threshold: float,
) -> Action:
    """READ until the versioned comprehension score is sufficient, then STOP."""

    del rng, selective_threshold
    current_comprehension = env._terminal_comprehension()
    if (
        current_comprehension >= satisficing_threshold
        or env.idx >= env.sentence_len - 1
    ):
        return Action.STOP
    return Action.READ


def _random_policy(
    env: SentenceResourceRationalEnv,
    rng: Generator,
    selective_threshold: float,
    satisficing_threshold: float,
) -> Action:
    del selective_threshold, satisficing_threshold
    legal_actions = np.flatnonzero(env.action_masks())
    return Action(int(legal_actions[int(rng.integers(0, legal_actions.size))]))


_POLICIES: dict[str, Policy] = {
    "immediate_stop": _immediate_stop,
    "all_read": _all_read,
    "all_skip": _all_skip,
    "selective_skip": _selective_skip,
    "stop_when_satisfied": _stop_when_satisfied,
    "random_policy": _random_policy,
}


def calibration_criteria(policy_metrics: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Evaluate the locked C1/C2/C3/C4 non-degeneracy criteria."""

    stop_return = policy_metrics["immediate_stop"]["mean_return"]
    read_return = policy_metrics["all_read"]["mean_return"]
    skip_return = policy_metrics["all_skip"]["mean_return"]
    selective_return = policy_metrics["selective_skip"]["mean_return"]
    reading_gain = read_return - stop_return
    skip_advantage = skip_return - read_return
    c1 = read_return > stop_return
    c2 = selective_return > read_return and selective_return > skip_return
    c3_limit = 0.25 * reading_gain
    c3 = skip_advantage <= c3_limit
    read_episodes = policy_metrics["all_read"]["episode_returns"]
    skip_episodes = policy_metrics["all_skip"]["episode_returns"]
    satisfied_episodes = policy_metrics["stop_when_satisfied"]["episode_returns"]
    if not (
        read_episodes.keys() == skip_episodes.keys() == satisfied_episodes.keys()
    ):
        raise ValueError("C4 policies must contain the same sentence IDs")
    c4_sentence_ids = [
        sentence_id
        for sentence_id in read_episodes
        if satisfied_episodes[sentence_id] > read_episodes[sentence_id]
        and satisfied_episodes[sentence_id] > skip_episodes[sentence_id]
    ]
    c4 = bool(c4_sentence_ids)
    c4_ratio = len(c4_sentence_ids) / len(read_episodes)
    return {
        "C1": bool(c1),
        "C2": bool(c2),
        "C3": bool(c3),
        "C4": c4,
        "all_satisfied": bool(c1 and c2 and c3 and c4),
        "reading_gain_over_stop": float(reading_gain),
        "all_skip_advantage_over_read": float(skip_advantage),
        "C3_maximum_allowed_advantage": float(c3_limit),
        "C4_sentence_count": len(c4_sentence_ids),
        "C4_sentence_ratio": float(c4_ratio),
        "C4_sentence_ids": c4_sentence_ids,
    }


def _resolve_sentence_ids(
    config: ExperimentConfig,
    split: str,
    num_sentences: int,
    sentence_ids: Sequence[str] | None,
) -> list[str]:
    if config.data["dataset_source"] == "micro":
        available = [f"micro:{config.data['micro_task_name']}"]
    else:
        available = load_split(split, str(config.data["split_manifest_path"]))
    if sentence_ids is not None:
        selected = [str(identifier) for identifier in sentence_ids]
        if not selected:
            raise ValueError("sentence_ids must not be empty")
        missing = [identifier for identifier in selected if identifier not in available]
        if missing:
            raise ValueError(
                f"sentence IDs are not in split {split!r}: {', '.join(missing[:10])}"
            )
        if len(set(selected)) != len(selected):
            raise ValueError("sentence_ids must not contain duplicates")
        return selected
    if isinstance(num_sentences, bool) or not isinstance(num_sentences, int):
        raise ValueError("num_sentences must be an integer")
    if not 1 <= num_sentences <= len(available):
        raise ValueError(f"num_sentences must be in [1, {len(available)}]")
    return available[:num_sentences]


def _episode_seed(seed: int, episode_index: int) -> int:
    return int((seed + episode_index) % (2**32 - 1))


def evaluate_baselines(
    config: ExperimentConfig | str | Path,
    *,
    split: str = "train",
    num_sentences: int = 60,
    sentence_ids: Sequence[str] | None = None,
    seed: int = 42,
    selective_threshold: float = 0.5,
    satisficing_threshold: float = 0.4,
    policy_names: Sequence[str] = POLICY_NAMES,
) -> dict[str, Any]:
    """Run fixed policies on a stable sentence collection and summarize outcomes."""

    resolved = load_config(config) if isinstance(config, (str, Path)) else config
    if not isinstance(resolved, ExperimentConfig):
        raise TypeError("config must be an ExperimentConfig or YAML path")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be an integer >= 0")
    selective = float(selective_threshold)
    if not 0.0 <= selective <= 1.0:
        raise ValueError("selective_threshold must be in [0, 1]")
    satisficing = float(satisficing_threshold)
    if not 0.0 <= satisficing <= 1.0:
        raise ValueError("satisficing_threshold must be in [0, 1]")
    unknown_policies = [name for name in policy_names if name not in _POLICIES]
    if unknown_policies:
        raise ValueError(f"unknown policies: {', '.join(unknown_policies)}")

    selected_ids = _resolve_sentence_ids(
        resolved,
        split,
        num_sentences,
        sentence_ids,
    )
    environment = SentenceResourceRationalEnv(resolved, split=split)
    metrics: dict[str, dict[str, Any]] = {}

    for policy_index, policy_name in enumerate(policy_names):
        selector = _POLICIES[policy_name]
        returns: list[float] = []
        coverages: list[float] = []
        frontier_coverages: list[float] = []
        cursor_positions: list[float] = []
        information_coverages: list[float] = []
        comprehensions: list[float] = []
        step_counts: list[float] = []
        skip_rates: list[float] = []
        episode_returns: dict[str, float] = {}

        for episode_index, sentence_id in enumerate(selected_ids):
            environment.reset(
                seed=_episode_seed(seed, episode_index),
                options={"sentence_idx": sentence_id},
            )
            policy_rng = default_rng([seed, episode_index, policy_index])
            while True:
                action = selector(
                    environment,
                    policy_rng,
                    selective,
                    satisficing,
                )
                _, _, terminated, truncated, info = environment.step(action)
                if terminated or truncated:
                    break

            movement_actions = (
                int(info["read_count"])
                + int(info["skip_count"])
                + int(info["regression_count"])
            )
            episode_return = float(environment.episode_return)
            returns.append(episode_return)
            episode_returns[sentence_id] = episode_return
            coverages.append(float(info["coverage"]))
            frontier_coverages.append(float(info["frontier_coverage"]))
            cursor_positions.append(float(info["cursor_position"]))
            information_coverages.append(float(info["information_coverage"]))
            comprehensions.append(float(info["terminal_comprehension"]))
            step_counts.append(float(info["steps"]))
            skip_rates.append(
                float(info["skip_count"]) / movement_actions
                if movement_actions
                else 0.0
            )

        metrics[policy_name] = {
            "mean_return": float(fmean(returns)),
            "median_return": float(median(returns)),
            "coverage": float(fmean(coverages)),
            "frontier_coverage": float(fmean(frontier_coverages)),
            "cursor_position": float(fmean(cursor_positions)),
            "information_coverage": float(fmean(information_coverages)),
            "comprehension_score": float(fmean(comprehensions)),
            "terminal_comprehension": float(fmean(comprehensions)),
            "mean_steps": float(fmean(step_counts)),
            "skip_rate": float(fmean(skip_rates)),
            "episode_returns": episode_returns,
        }

    result: dict[str, Any] = {
        "task_name": resolved.task.task_name,
        "split": split,
        "num_sentences": len(selected_ids),
        "sentence_ids": selected_ids,
        "seed": seed,
        "selective_threshold": selective,
        "satisficing_threshold": satisficing,
        "policies": metrics,
    }
    required_for_criteria = {
        "immediate_stop",
        "all_read",
        "all_skip",
        "selective_skip",
        "stop_when_satisfied",
    }
    if required_for_criteria <= set(metrics):
        result["criteria"] = calibration_criteria(metrics)
    return result


def format_table(result: dict[str, Any]) -> str:
    """Render the policy summary as a dependency-free terminal table."""

    headers = (
        "policy",
        "mean_return",
        "median_return",
        "frontier",
        "cursor",
        "information",
        "comprehension",
        "mean_steps",
        "skip_rate",
    )
    rows = []
    for name in POLICY_NAMES:
        if name not in result["policies"]:
            continue
        values = result["policies"][name]
        rows.append(
            (
                name,
                f"{values['mean_return']:.6f}",
                f"{values['median_return']:.6f}",
                f"{values['frontier_coverage']:.6f}",
                f"{values['cursor_position']:.6f}",
                f"{values['information_coverage']:.6f}",
                f"{values['comprehension_score']:.6f}",
                f"{values['mean_steps']:.3f}",
                f"{values['skip_rate']:.6f}",
            )
        )
    widths = [
        max(len(headers[index]), *(len(row[index]) for row in rows))
        for index in range(len(headers))
    ]
    line = "  ".join(
        header.ljust(widths[index]) for index, header in enumerate(headers)
    )
    separator = "  ".join("-" * width for width in widths)
    body = [
        "  ".join(value.ljust(widths[index]) for index, value in enumerate(row))
        for row in rows
    ]
    return "\n".join((line, separator, *body))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--split",
        choices=("train", "validation", "test"),
        default="train",
    )
    parser.add_argument("--num-sentences", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--selective-threshold", type=float, default=0.5)
    parser.add_argument("--satisficing-threshold", type=float, default=0.4)
    return parser.parse_args()


def main() -> int:
    """CLI entry point: emit complete JSON followed by a compact table."""

    args = _parse_args()
    result = evaluate_baselines(
        args.config,
        split=args.split,
        num_sentences=args.num_sentences,
        seed=args.seed,
        selective_threshold=args.selective_threshold,
        satisficing_threshold=args.satisficing_threshold,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))
    print()
    print(format_table(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
