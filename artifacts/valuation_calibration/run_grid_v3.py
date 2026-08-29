"""Generate the T4b2 valuation grid without hand-editing the result CSV.

The requested Cartesian product has 720 combinations (5*4*3*3*2*2), above
the locked limit of 300.  This runner therefore uses a deterministic, balanced
one-third fractional-factorial design.  A full-product row is retained iff::

    (scale_index + deadline_index + utility_index + time_index) % 3
        == shift_index % 3

Threshold is deliberately absent from the restriction, so every
shift/threshold pair receives the same 12 combinations of the remaining four
factors.  The resulting 240 rows include every requested level and are chosen
before outcomes are evaluated.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
import csv
import json
from statistics import fmean, median
import sys
from typing import Any

import numpy as np
from numpy.random import default_rng

# Support both ``python path/to/run_grid_v3.py`` and module execution.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sentence_rr.configs.schema import ExperimentConfig, ValuationConfig, load_config
from sentence_rr.data.splits import load_split
from sentence_rr.envs.reward import step_reward, terminal_reward
from sentence_rr.envs.sentence_rr_env import Action, SentenceResourceRationalEnv
from sentence_rr.evaluation.baseline_policies import (
    POLICY_NAMES,
    _POLICIES,
    _episode_seed,
    calibration_criteria,
)


CONFIG_DIR = ROOT / "sentence_rr" / "configs"
OUTPUT_DIR = ROOT / "artifacts" / "valuation_calibration"
CSV_PATH = OUTPUT_DIR / "grid_results_v3.csv"
SUMMARY_PATH = OUTPUT_DIR / "calibration_summary_v3.json"

CONFIG_PATHS = {
    "ordinary_comprehension": CONFIG_DIR / "mechanism_v1_ordinary.yaml",
    "time_pressure": CONFIG_DIR / "mechanism_v1_time_pressure.yaml",
}
SHIFT_VALUES = (0.25, 0.30, 0.35, 0.40, 0.50)
SATISFICING_VALUES = (0.25, 0.30, 0.35, 0.40)
SCALE_VALUES = (5.0, 10.0, 20.0)
DEADLINE_VALUES = (0.0, 5.0, 15.0)
UTILITY_VALUES = (100.0, 150.0)
TIME_COST_VALUES = (0.003, 0.008)
FIXED_MISSED_INFORMATION_COST = 15.0
FIXED_SKIP_GAIN = 0.35
SELECTIVE_THRESHOLD = 0.5
SPLIT = "train"
NUM_SENTENCES = 60
SEED = 42
DESIGN_RULE = (
    "(scale_i+deadline_i+utility_i+time_i)%3==shift_i%3; "
    "balanced 1/3 fraction of 720"
)


@dataclass(frozen=True)
class Trajectory:
    """Valuation-independent terminal state for one baseline episode."""

    sentence_id: str
    actions: tuple[int, ...]
    beliefs: tuple[float, ...]
    time_spent_ms: float
    time_budget_ms: float
    truncated_by_time: bool
    truncated_by_steps: bool
    coverage: float
    terminal_comprehension: float
    steps: int
    skip_rate: float


def _candidate_grid() -> list[dict[str, float]]:
    candidates: list[dict[str, float]] = []
    indexed_factors = (
        tuple(enumerate(SHIFT_VALUES)),
        tuple(enumerate(SATISFICING_VALUES)),
        tuple(enumerate(SCALE_VALUES)),
        tuple(enumerate(DEADLINE_VALUES)),
        tuple(enumerate(UTILITY_VALUES)),
        tuple(enumerate(TIME_COST_VALUES)),
    )
    for indexed in product(*indexed_factors):
        (shift_i, shift), (_, threshold), (scale_i, scale), (
            deadline_i,
            deadline,
        ), (utility_i, utility), (time_i, time_cost) = indexed
        if (
            scale_i + deadline_i + utility_i + time_i
        ) % 3 != shift_i % 3:
            continue
        candidates.append(
            {
                "comprehension_sigmoid_shift": shift,
                "satisficing_threshold": threshold,
                "comprehension_sigmoid_scale": scale,
                "deadline_miss_cost": deadline,
                "comprehension_utility_weight": utility,
                "time_cost_per_ms": time_cost,
            }
        )
    if len(candidates) != 240:
        raise AssertionError(f"fractional design must contain 240 rows, got {len(candidates)}")
    return candidates


def _simulate(
    config: ExperimentConfig,
    sentence_ids: list[str],
    satisficing_threshold: float,
) -> dict[str, list[Trajectory]]:
    environment = SentenceResourceRationalEnv(config, split=SPLIT)
    result: dict[str, list[Trajectory]] = {}
    for policy_index, policy_name in enumerate(POLICY_NAMES):
        selector = _POLICIES[policy_name]
        episodes: list[Trajectory] = []
        for episode_index, sentence_id in enumerate(sentence_ids):
            environment.reset(
                seed=_episode_seed(SEED, episode_index),
                options={"sentence_idx": sentence_id},
            )
            policy_rng = default_rng([SEED, episode_index, policy_index])
            actions: list[int] = []
            while True:
                action = selector(
                    environment,
                    policy_rng,
                    SELECTIVE_THRESHOLD,
                    satisficing_threshold,
                )
                actions.append(int(action))
                _, _, terminated, truncated, info = environment.step(action)
                if terminated or truncated:
                    break
            movement_actions = (
                int(info["read_count"])
                + int(info["skip_count"])
                + int(info["regression_count"])
            )
            episodes.append(
                Trajectory(
                    sentence_id=sentence_id,
                    actions=tuple(actions),
                    beliefs=tuple(float(value) for value in environment.beliefs),
                    time_spent_ms=float(info["time_spent_ms"]),
                    time_budget_ms=float(info["time_budget_ms"]),
                    truncated_by_time=bool(info["truncated_by_time"]),
                    truncated_by_steps=bool(info["truncated_by_steps"]),
                    coverage=float(info["coverage"]),
                    terminal_comprehension=float(info["terminal_comprehension"]),
                    steps=int(info["steps"]),
                    skip_rate=(
                        float(info["skip_count"]) / movement_actions
                        if movement_actions
                        else 0.0
                    ),
                )
            )
        result[policy_name] = episodes
    return result


def _score_episodes(
    episodes: list[Trajectory],
    valuation: ValuationConfig,
) -> dict[str, Any]:
    returns: list[float] = []
    episode_returns: dict[str, float] = {}
    for episode in episodes:
        final_reward, _ = terminal_reward(
            episode.beliefs,
            episode.time_spent_ms,
            episode.time_budget_ms,
            valuation,
            truncated_by_time=episode.truncated_by_time,
            truncated_by_steps=episode.truncated_by_steps,
        )
        # Match SentenceResourceRationalEnv exactly: terminal utility is added to
        # the final step reward before that step is accumulated into the episode.
        episode_return = 0.0
        for action_index, action in enumerate(episode.actions):
            reward = step_reward(Action(action), valuation)[0]
            if action_index == len(episode.actions) - 1:
                reward += final_reward
            episode_return += reward
        returns.append(episode_return)
        episode_returns[episode.sentence_id] = episode_return
    return {
        "mean_return": float(fmean(returns)),
        "median_return": float(median(returns)),
        "coverage": float(fmean(item.coverage for item in episodes)),
        "terminal_comprehension": float(
            fmean(item.terminal_comprehension for item in episodes)
        ),
        "mean_steps": float(fmean(item.steps for item in episodes)),
        "skip_rate": float(fmean(item.skip_rate for item in episodes)),
        "episode_returns": episode_returns,
    }


def _criterion_margins(metrics: dict[str, dict[str, Any]]) -> dict[str, float]:
    stop = float(metrics["immediate_stop"]["mean_return"])
    read = float(metrics["all_read"]["mean_return"])
    skip = float(metrics["all_skip"]["mean_return"])
    selective = float(metrics["selective_skip"]["mean_return"])
    satisfied = metrics["stop_when_satisfied"]["episode_returns"]
    read_episodes = metrics["all_read"]["episode_returns"]
    skip_episodes = metrics["all_skip"]["episode_returns"]
    return {
        "C1_margin": read - stop,
        "C2_margin": selective - max(read, skip),
        "C3_margin": 0.25 * (read - stop) - (skip - read),
        "C4_best_sentence_margin": max(
            satisfied[sentence_id]
            - max(read_episodes[sentence_id], skip_episodes[sentence_id])
            for sentence_id in satisfied
        ),
    }


def _flatten_task(
    row: dict[str, Any],
    task_name: str,
    metrics: dict[str, dict[str, Any]],
    criteria: dict[str, Any],
    margins: dict[str, float],
) -> None:
    prefix = "ordinary" if task_name == "ordinary_comprehension" else "time_pressure"
    for policy_name in POLICY_NAMES:
        for metric_name in (
            "mean_return",
            "median_return",
            "coverage",
            "terminal_comprehension",
            "mean_steps",
            "skip_rate",
        ):
            row[f"{prefix}_{policy_name}_{metric_name}"] = metrics[policy_name][
                metric_name
            ]
    for criterion_name in ("C1", "C2", "C3", "C4", "all_satisfied"):
        row[f"{prefix}_{criterion_name}"] = criteria[criterion_name]
    for name, value in margins.items():
        row[f"{prefix}_{name}"] = value
    row[f"{prefix}_C4_sentence_count"] = criteria["C4_sentence_count"]
    row[f"{prefix}_C4_sentence_ratio"] = criteria["C4_sentence_ratio"]
    row[f"{prefix}_C4_sentence_ids"] = "|".join(criteria["C4_sentence_ids"])


def _empirical_distributions(
    trajectories: dict[str, dict[float, dict[str, list[Trajectory]]]],
) -> dict[str, dict[str, dict[str, float]]]:
    report: dict[str, dict[str, dict[str, float]]] = {}
    reference_threshold = SATISFICING_VALUES[0]
    for task_name, by_threshold in trajectories.items():
        task_report: dict[str, dict[str, float]] = {}
        for policy_name in ("all_read", "all_skip", "selective_skip"):
            values = np.asarray(
                [
                    item.terminal_comprehension
                    for item in by_threshold[reference_threshold][policy_name]
                ],
                dtype=np.float64,
            )
            task_report[policy_name] = {
                "min": float(np.min(values)),
                "median": float(np.median(values)),
                "max": float(np.max(values)),
                "mean": float(np.mean(values)),
            }
        report[task_name] = task_report
    return report


def main() -> int:
    configs = {name: load_config(path) for name, path in CONFIG_PATHS.items()}
    sentence_ids = {
        name: load_split(SPLIT, str(config.data["split_manifest_path"]))[
            :NUM_SENTENCES
        ]
        for name, config in configs.items()
    }
    trajectories = {
        task_name: {
            threshold: _simulate(config, sentence_ids[task_name], threshold)
            for threshold in SATISFICING_VALUES
        }
        for task_name, config in configs.items()
    }

    candidates = _candidate_grid()
    rows: list[dict[str, Any]] = []
    detailed_results: list[dict[str, Any]] = []
    for combination_id, candidate in enumerate(candidates, start=1):
        row: dict[str, Any] = {
            "combination_id": combination_id,
            "grid_size": len(candidates),
            "full_cartesian_size": 720,
            "fractional_design_rule": DESIGN_RULE,
            "split": SPLIT,
            "num_sentences": NUM_SENTENCES,
            "seed": SEED,
            **candidate,
            "missed_information_cost": FIXED_MISSED_INFORMATION_COST,
            "skip_gain": FIXED_SKIP_GAIN,
            "selective_threshold": SELECTIVE_THRESHOLD,
        }
        task_results: dict[str, Any] = {}
        all_margins: list[float] = []
        pass_count = 0
        for task_name, config in configs.items():
            valuation = replace(
                config.valuation,
                comprehension_sigmoid_shift=candidate[
                    "comprehension_sigmoid_shift"
                ],
                comprehension_sigmoid_scale=candidate[
                    "comprehension_sigmoid_scale"
                ],
                deadline_miss_cost=candidate["deadline_miss_cost"],
                comprehension_utility_weight=candidate[
                    "comprehension_utility_weight"
                ],
                time_cost_per_ms=candidate["time_cost_per_ms"],
                missed_information_cost=FIXED_MISSED_INFORMATION_COST,
            )
            threshold = candidate["satisficing_threshold"]
            metrics = {
                policy_name: _score_episodes(episodes, valuation)
                for policy_name, episodes in trajectories[task_name][threshold].items()
            }
            criteria = calibration_criteria(metrics)
            margins = _criterion_margins(metrics)
            pass_count += sum(bool(criteria[name]) for name in ("C1", "C2", "C3", "C4"))
            all_margins.extend(margins.values())
            _flatten_task(row, task_name, metrics, criteria, margins)
            task_results[task_name] = {
                "policies": metrics,
                "criteria": criteria,
                "margins": margins,
            }
        eligible = all(
            task_results[task_name]["criteria"]["all_satisfied"]
            for task_name in CONFIG_PATHS
        )
        row["criteria_pass_count"] = pass_count
        row["minimum_criterion_margin"] = min(all_margins)
        row["eligible"] = eligible
        row["selected"] = False
        row["selection_status"] = ""
        rows.append(row)
        detailed_results.append(task_results)

    eligible_indices = [index for index, row in enumerate(rows) if row["eligible"]]
    if eligible_indices:
        selected_index = max(
            eligible_indices,
            key=lambda index: (
                rows[index]["minimum_criterion_margin"],
                rows[index]["ordinary_C4_sentence_ratio"]
                + rows[index]["time_pressure_C4_sentence_ratio"],
                -rows[index]["combination_id"],
            ),
        )
        status = "eligible_all_C1_C4_both_tasks"
    else:
        selected_index = max(
            range(len(rows)),
            key=lambda index: (
                rows[index]["criteria_pass_count"],
                rows[index]["minimum_criterion_margin"],
                -rows[index]["combination_id"],
            ),
        )
        status = "best_attainable_partial"
    rows[selected_index]["selected"] = True
    rows[selected_index]["selection_status"] = status

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    selected_row = rows[selected_index]
    selected_parameters = {
        name: selected_row[name]
        for name in (
            "comprehension_sigmoid_shift",
            "satisficing_threshold",
            "comprehension_sigmoid_scale",
            "deadline_miss_cost",
            "comprehension_utility_weight",
            "time_cost_per_ms",
            "missed_information_cost",
            "skip_gain",
        )
    }
    summary = {
        "design": {
            "grid_size": len(rows),
            "full_cartesian_size": 720,
            "fractional_design_rule": DESIGN_RULE,
            "factor_values": {
                "comprehension_sigmoid_shift": SHIFT_VALUES,
                "satisficing_threshold": SATISFICING_VALUES,
                "comprehension_sigmoid_scale": SCALE_VALUES,
                "deadline_miss_cost": DEADLINE_VALUES,
                "comprehension_utility_weight": UTILITY_VALUES,
                "time_cost_per_ms": TIME_COST_VALUES,
            },
            "fixed": {
                "missed_information_cost": FIXED_MISSED_INFORMATION_COST,
                "skip_gain": FIXED_SKIP_GAIN,
                "selective_threshold": SELECTIVE_THRESHOLD,
            },
        },
        "empirical_terminal_comprehension": _empirical_distributions(trajectories),
        "eligible_count": len(eligible_indices),
        "selected_combination_id": selected_row["combination_id"],
        "selection_status": status,
        "selection_rule": (
            "eligible rows first; maximize the minimum signed C1/C2/C3/C4 "
            "margin across both tasks; break ties by summed C4 ratio then row order"
        ),
        "selected_parameters": selected_parameters,
        "selected_task_results": detailed_results[selected_index],
    }
    SUMMARY_PATH.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "grid_size": len(rows),
                "eligible_count": len(eligible_indices),
                "selected_combination_id": selected_row["combination_id"],
                "selection_status": status,
                "selected_parameters": selected_parameters,
                "selected_criteria": {
                    task_name: detailed_results[selected_index][task_name]["criteria"]
                    for task_name in CONFIG_PATHS
                },
                "csv": str(CSV_PATH),
                "summary": str(SUMMARY_PATH),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
