"""Build a component-exact reward ledger for the frozen v1 environment.

This audit is intentionally pinned to ``environment_semantics_version='v1'``.
The pre-T7a frozen configuration predates that field, so it is accepted only
when its legacy identifiers are exactly ``srr-env-v1`` / ``srr-obs-v1``.  Once
the field exists, any value other than ``v1`` is rejected rather than silently
auditing the v2 ideal-reader semantics.

The v1 environment has no independent information-coverage state.  This ledger
therefore reports an audit-only quantity: the fraction of sentence positions
that have ever received an evidence event whose level is exactly ``read``.
Preview events do not count, regardless of their numerical evidence or their
effect on the v1 belief vector.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import fmean, median
import sys
from typing import Any, Iterable, Sequence

import numpy as np
from stable_baselines3 import PPO

from sentence_rr.configs.schema import ExperimentConfig, load_config
from sentence_rr.data.sentences import dataset_sha256, resolve_dataset_path
from sentence_rr.data.splits import load_split, resolve_manifest_path
from sentence_rr.envs.sentence_rr_env import Action, SentenceResourceRationalEnv
from sentence_rr.mechanisms.belief_update import update_belief


POLICY_NAMES = ("immediate_stop", "all_read", "all_skip", "current_PPO")
AUDIT_SEMANTICS_VERSION = "v1"
FROZEN_ENV_VERSION = "srr-env-v1"
FROZEN_OBSERVATION_SCHEMA_VERSION = "srr-obs-v1"
STRICT_SUM_TOLERANCE = 1.0e-9

SIGNED_COMPONENTS = (
    "time_penalty",
    "effort_penalty",
    "comprehension_utility",
    "missed_information_penalty",
    "overtime_penalty",
    "deadline_miss_penalty",
)
POSITIVE_COSTS = (
    "time_cost",
    "effort_cost",
    "missed_information_cost",
    "overtime_cost",
    "deadline_miss_cost",
)


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _distribution(values: Iterable[float]) -> dict[str, float | int | None]:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        return {
            "count": 0,
            "min": None,
            "p05": None,
            "p25": None,
            "median": None,
            "mean": None,
            "p75": None,
            "p95": None,
            "max": None,
            "std_population": None,
        }
    if not np.all(np.isfinite(array)):
        raise ValueError("distribution input contains a non-finite value")
    quantiles = np.quantile(array, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {
        "count": int(array.size),
        "min": float(np.min(array)),
        "p05": float(quantiles[0]),
        "p25": float(quantiles[1]),
        "median": float(quantiles[2]),
        "mean": float(np.mean(array)),
        "p75": float(quantiles[3]),
        "p95": float(quantiles[4]),
        "max": float(np.max(array)),
        "std_population": float(np.std(array)),
    }


def _validate_v1_config(config: ExperimentConfig) -> dict[str, Any]:
    configured_semantics = getattr(config, "environment_semantics_version", None)
    if configured_semantics is None:
        if (
            config.env_version != FROZEN_ENV_VERSION
            or config.observation_schema_version
            != FROZEN_OBSERVATION_SCHEMA_VERSION
        ):
            raise ValueError(
                "reward_ledger audits only frozen v1 semantics; a pre-version-field "
                "config must use env_version='srr-env-v1' and "
                "observation_schema_version='srr-obs-v1'"
            )
        validation_mode = "pre-field frozen v1 inferred from exact legacy identifiers"
    elif configured_semantics != AUDIT_SEMANTICS_VERSION:
        raise ValueError(
            "reward_ledger audits only environment_semantics_version='v1'; "
            f"got {configured_semantics!r}"
        )
    else:
        if (
            config.env_version != FROZEN_ENV_VERSION
            or config.observation_schema_version
            != FROZEN_OBSERVATION_SCHEMA_VERSION
        ):
            raise ValueError(
                "environment_semantics_version='v1' must retain "
                "srr-env-v1 / srr-obs-v1 identifiers"
            )
        validation_mode = "explicit environment_semantics_version=v1"
    return {
        "audit_semantics_version": AUDIT_SEMANTICS_VERSION,
        "configured_environment_semantics_version": configured_semantics,
        "env_version": config.env_version,
        "observation_schema_version": config.observation_schema_version,
        "validation_mode": validation_mode,
    }


def _select_sentence_ids(
    config: ExperimentConfig,
    *,
    split: str,
    num_sentences: int,
) -> list[str]:
    available = load_split(split, str(config.data["split_manifest_path"]))
    if isinstance(num_sentences, bool) or not isinstance(num_sentences, int):
        raise ValueError("num_sentences must be an integer")
    if not 1 <= num_sentences <= len(available):
        raise ValueError(
            f"num_sentences must be in [1, {len(available)}] for split {split!r}"
        )
    return available[:num_sentences]


def _episode_seed(seed: int, episode_index: int) -> int:
    return int((seed + episode_index) % (2**32 - 1))


def _choose_action(
    policy_name: str,
    environment: SentenceResourceRationalEnv,
    observation: np.ndarray,
    ppo_model: PPO,
) -> Action:
    if policy_name == "immediate_stop":
        return Action.STOP
    if policy_name == "all_read":
        return (
            Action.READ
            if environment.idx < environment.sentence_len - 1
            else Action.STOP
        )
    if policy_name == "all_skip":
        if environment.idx + 2 <= environment.sentence_len - 1:
            return Action.SKIP
        if environment.idx + 1 <= environment.sentence_len - 1:
            return Action.READ
        return Action.STOP
    if policy_name == "current_PPO":
        action, _ = ppo_model.predict(observation, deterministic=True)
        array = np.asarray(action)
        if array.size != 1:
            raise ValueError(
                f"current_PPO returned {array.size} actions for one environment"
            )
        return Action(int(array.reshape(-1)[0]))
    raise ValueError(f"unknown policy {policy_name!r}")


def _event_role(action: Action, level: str) -> str:
    if action is Action.SKIP and level == "preview":
        return "skipped_preview"
    if action is Action.SKIP and level == "read":
        return "landing_read"
    if action is Action.READ:
        return "direct_read"
    if action is Action.REGRESS:
        return "regression_read"
    return level


def _enrich_evidence_events(
    raw_events: Sequence[dict[str, Any]],
    *,
    action: Action,
    belief_before: Sequence[float],
    belief_after: Sequence[float],
    environment: SentenceResourceRationalEnv,
) -> list[dict[str, Any]]:
    if environment.current_sentence is None:
        raise RuntimeError("environment lost its current sentence")
    acquisition_state = np.asarray(belief_before, dtype=np.float64).copy()
    final_state = np.asarray(belief_after, dtype=np.float64)
    enriched: list[dict[str, Any]] = []
    for raw_event in raw_events:
        event = dict(raw_event)
        word_index = int(event["word_index"])
        gain_name = str(event["gain_name"])
        gain = float(getattr(environment.config.cognitive_bounds, gain_name))
        before_event = float(acquisition_state[word_index])
        after_acquisition = update_belief(
            before_event,
            float(event["evidence"]),
            gain,
        )
        acquisition_state[word_index] = after_acquisition
        event.update(
            {
                "role": _event_role(action, str(event["level"])),
                "gain": gain,
                "has_preview": bool(
                    environment.current_sentence["has_preview"][word_index]
                ),
                "belief_before_event": before_event,
                "belief_after_acquisition": float(after_acquisition),
                "acquisition_delta": float(after_acquisition - before_event),
                "belief_after_step": float(final_state[word_index]),
                "net_step_delta": float(final_state[word_index] - before_event),
            }
        )
        enriched.append(event)
    return enriched


def _run_episode(
    environment: SentenceResourceRationalEnv,
    *,
    policy_name: str,
    ppo_model: PPO,
    episode_index: int,
    episode_seed: int,
    sentence_id: str,
    gamma: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    observation, _ = environment.reset(
        seed=episode_seed,
        options={"sentence_idx": sentence_id},
    )
    read_information_indices: set[int] = set()
    rows: list[dict[str, Any]] = []
    cumulative_return = 0.0
    discounted_return = 0.0

    while True:
        action = _choose_action(policy_name, environment, observation, ppo_model)
        cursor_before = int(environment.idx)
        belief_before = environment.beliefs.astype(np.float64).tolist()
        v1_coverage_before = float(
            np.count_nonzero(environment.beliefs > 0.0) / environment.sentence_len
        )
        comprehension_before = float(np.mean(environment.beliefs))
        information_coverage_before = (
            len(read_information_indices) / environment.sentence_len
        )

        observation, returned_reward, terminated, truncated, info = environment.step(
            int(action)
        )
        transition = environment._episode_steps[-1]
        belief_after = [float(value) for value in info["beliefs"]]
        evidence = _enrich_evidence_events(
            transition["evidence"],
            action=action,
            belief_before=belief_before,
            belief_after=belief_after,
            environment=environment,
        )
        for event in evidence:
            if event["level"] == "read":
                read_information_indices.add(int(event["word_index"]))

        step_components = dict(info["reward_components"]["step"])
        terminal_components = dict(info["reward_components"].get("terminal", {}))
        step_value = float(step_components["step_reward"])
        terminal_value = float(terminal_components.get("terminal_reward", 0.0))
        component_reward = step_value + terminal_value
        if not math.isclose(
            component_reward,
            float(returned_reward),
            rel_tol=0.0,
            abs_tol=STRICT_SUM_TOLERANCE,
        ):
            raise AssertionError(
                "environment reward does not equal step plus terminal components: "
                f"{returned_reward!r} != {component_reward!r}"
            )
        cumulative_return += float(returned_reward)
        discount_weight = gamma ** (int(environment.steps) - 1)
        discounted_contribution = discount_weight * float(returned_reward)
        discounted_return += discounted_contribution

        cursor_after = int(environment.idx)
        progress = cursor_after - cursor_before
        progress_coverage = (cursor_after + 1) / environment.sentence_len
        information_coverage = (
            len(read_information_indices) / environment.sentence_len
        )
        row = {
            "policy": policy_name,
            "episode_index": episode_index,
            "episode_seed": episode_seed,
            "sentence_id": environment.sentence_id,
            "sentence_len": environment.sentence_len,
            "step": int(environment.steps),
            "action": action.name,
            "action_code": int(action),
            "action_validity": bool(info["action_valid"]),
            "progress": int(progress),
            "progress_coverage": float(progress_coverage),
            "information_coverage": float(information_coverage),
            "belief_before": belief_before,
            "evidence": evidence,
            "belief_after": belief_after,
            "action_duration": float(step_components["duration_ms"]),
            "time_cost": float(step_components["time_cost"]),
            "effort_cost": float(step_components["effort_cost"]),
            "terminal_comprehension": float(info["terminal_comprehension"]),
            "missed_information_cost": float(
                terminal_components.get("missed_information_cost", 0.0)
            ),
            "terminal_reward": terminal_value,
            "total_return": float(cumulative_return),
            "cursor_before": cursor_before,
            "cursor_after": cursor_after,
            "information_coverage_before": float(information_coverage_before),
            "information_word_count": len(read_information_indices),
            "v1_coverage_before": v1_coverage_before,
            "v1_coverage": float(info["coverage"]),
            "comprehension_before": comprehension_before,
            "step_reward": step_value,
            "returned_reward": float(returned_reward),
            "comprehension_utility": float(
                terminal_components.get("comprehension_utility", 0.0)
            ),
            "overtime_cost": float(terminal_components.get("overtime_cost", 0.0)),
            "deadline_miss_cost": float(
                terminal_components.get("deadline_miss_cost", 0.0)
            ),
            "missed_information_penalty": float(
                terminal_components.get("missed_information_penalty", 0.0)
            ),
            "overtime_penalty": float(
                terminal_components.get("overtime_penalty", 0.0)
            ),
            "deadline_miss_penalty": float(
                terminal_components.get("deadline_miss_penalty", 0.0)
            ),
            "discount_weight": float(discount_weight),
            "discounted_reward_contribution": float(discounted_contribution),
            "discounted_return": float(discounted_return),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "truncated_by_time": bool(info["truncated_by_time"]),
            "truncated_by_steps": bool(info["truncated_by_steps"]),
        }
        rows.append(row)
        if terminated or truncated:
            break

    step_reward_sum = math.fsum(float(row["step_reward"]) for row in rows)
    terminal_reward_sum = math.fsum(float(row["terminal_reward"]) for row in rows)
    total_return = float(environment.episode_return)
    ledger_total_return = float(rows[-1]["total_return"])
    strict_error = abs(step_reward_sum + terminal_reward_sum - total_return)
    cumulative_error = abs(ledger_total_return - total_return)
    if strict_error > STRICT_SUM_TOLERANCE or cumulative_error > STRICT_SUM_TOLERANCE:
        raise AssertionError(
            "strict reward sum failed: "
            f"step={step_reward_sum}, terminal={terminal_reward_sum}, "
            f"environment={total_return}, ledger={ledger_total_return}"
        )

    terminal_row = rows[-1]
    time_cost = math.fsum(float(row["time_cost"]) for row in rows)
    effort_cost = math.fsum(float(row["effort_cost"]) for row in rows)
    positive_components = {
        "time_cost": time_cost,
        "effort_cost": effort_cost,
        "missed_information_cost": float(
            terminal_row["missed_information_cost"]
        ),
        "overtime_cost": float(terminal_row["overtime_cost"]),
        "deadline_miss_cost": float(terminal_row["deadline_miss_cost"]),
    }
    signed_components = {
        "time_penalty": -time_cost,
        "effort_penalty": -effort_cost,
        "comprehension_utility": float(terminal_row["comprehension_utility"]),
        "missed_information_penalty": float(
            terminal_row["missed_information_penalty"]
        ),
        "overtime_penalty": float(terminal_row["overtime_penalty"]),
        "deadline_miss_penalty": float(terminal_row["deadline_miss_penalty"]),
    }
    component_error = abs(math.fsum(signed_components.values()) - total_return)
    if component_error > STRICT_SUM_TOLERANCE:
        raise AssertionError(
            "signed reward components do not sum to total return: "
            f"error={component_error!r}"
        )

    for row in rows:
        row["episode_total_return"] = total_return
        row["episode_discounted_return"] = float(discounted_return)

    episode = {
        "policy": policy_name,
        "episode_index": episode_index,
        "episode_seed": episode_seed,
        "sentence_id": environment.sentence_id,
        "sentence_len": environment.sentence_len,
        "steps": len(rows),
        "total_return": total_return,
        "discounted_return": float(discounted_return),
        "terminal_discount_factor": float(gamma ** (len(rows) - 1)),
        "step_reward_sum": step_reward_sum,
        "terminal_reward": terminal_reward_sum,
        "terminal_comprehension": float(terminal_row["terminal_comprehension"]),
        "progress_coverage": float(terminal_row["progress_coverage"]),
        "information_coverage": float(terminal_row["information_coverage"]),
        "v1_coverage": float(terminal_row["v1_coverage"]),
        "terminated": bool(terminal_row["terminated"]),
        "truncated": bool(terminal_row["truncated"]),
        "truncated_by_time": bool(terminal_row["truncated_by_time"]),
        "truncated_by_steps": bool(terminal_row["truncated_by_steps"]),
        "positive_components": positive_components,
        "signed_components": signed_components,
        "strict_sum_error": strict_error,
        "cumulative_return_error": cumulative_error,
        "component_sum_error": component_error,
    }
    return rows, episode


def _event_summary(events: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {
        "event_count": len(events),
        "true_value": _distribution(float(event["true_value"]) for event in events),
        "evidence": _distribution(float(event["evidence"]) for event in events),
        "acquisition_delta": _distribution(
            float(event["acquisition_delta"]) for event in events
        ),
        "net_step_delta": _distribution(
            float(event["net_step_delta"]) for event in events
        ),
        "has_preview_false_count": sum(
            not bool(event["has_preview"]) for event in events
        ),
        "zero_evidence_count": sum(
            float(event["evidence"]) == 0.0 for event in events
        ),
        "positive_acquisition_count": sum(
            float(event["acquisition_delta"]) > 0.0 for event in events
        ),
    }


def _policy_summary(
    policy_name: str,
    rows: Sequence[dict[str, Any]],
    episodes: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    final_rows = [row for row in rows if row["terminated"] or row["truncated"]]
    events = [event for row in rows for event in row["evidence"]]
    roles = sorted({str(event["role"]) for event in events})
    action_counts = Counter(str(row["action"]) for row in rows)
    valid_action_counts = Counter(
        str(row["action"]) for row in rows if bool(row["action_validity"])
    )

    component_means: dict[str, float] = {}
    component_sums: dict[str, float] = {}
    for name in SIGNED_COMPONENTS:
        values = [float(ep["signed_components"][name]) for ep in episodes]
        component_means[name] = float(fmean(values))
        component_sums[name] = float(math.fsum(values))
    positive_cost_means: dict[str, float] = {}
    positive_cost_sums: dict[str, float] = {}
    for name in POSITIVE_COSTS:
        values = [float(ep["positive_components"][name]) for ep in episodes]
        positive_cost_means[name] = float(fmean(values))
        positive_cost_sums[name] = float(math.fsum(values))

    returns = [float(ep["total_return"]) for ep in episodes]
    discounted_returns = [float(ep["discounted_return"]) for ep in episodes]
    step_rewards = [float(ep["step_reward_sum"]) for ep in episodes]
    terminal_rewards = [float(ep["terminal_reward"]) for ep in episodes]
    return {
        "policy": policy_name,
        "episodes": len(episodes),
        "rows": len(rows),
        "action_counts": dict(sorted(action_counts.items())),
        "valid_action_counts": dict(sorted(valid_action_counts.items())),
        "invalid_action_count": sum(
            not bool(row["action_validity"]) for row in rows
        ),
        "invalid_action_rate": float(
            sum(not bool(row["action_validity"]) for row in rows) / len(rows)
        ),
        "steps": _distribution(float(ep["steps"]) for ep in episodes),
        "total_return": _distribution(returns),
        "discounted_return": _distribution(discounted_returns),
        "step_reward_sum": _distribution(step_rewards),
        "terminal_reward": _distribution(terminal_rewards),
        "terminal_comprehension": _distribution(
            float(ep["terminal_comprehension"]) for ep in episodes
        ),
        "final_progress_coverage": _distribution(
            float(ep["progress_coverage"]) for ep in episodes
        ),
        "final_information_coverage": _distribution(
            float(ep["information_coverage"]) for ep in episodes
        ),
        "final_v1_coverage": _distribution(
            float(ep["v1_coverage"]) for ep in episodes
        ),
        "terminal_discount_factor": _distribution(
            float(ep["terminal_discount_factor"]) for ep in episodes
        ),
        "terminated_count": sum(bool(ep["terminated"]) for ep in episodes),
        "truncated_count": sum(bool(ep["truncated"]) for ep in episodes),
        "truncated_by_time_count": sum(
            bool(ep["truncated_by_time"]) for ep in episodes
        ),
        "truncated_by_steps_count": sum(
            bool(ep["truncated_by_steps"]) for ep in episodes
        ),
        "positive_cost_means": positive_cost_means,
        "positive_cost_sums": positive_cost_sums,
        "signed_component_means": component_means,
        "signed_component_sums": component_sums,
        "evidence_by_role": {
            role: _event_summary(
                [event for event in events if str(event["role"]) == role]
            )
            for role in roles
        },
        "evidence_by_level": {
            level: _event_summary(
                [event for event in events if str(event["level"]) == level]
            )
            for level in ("preview", "read")
            if any(str(event["level"]) == level for event in events)
        },
        "return_mean_recomputed": float(fmean(returns)),
        "return_median_recomputed": float(median(returns)),
        "return_sum_recomputed": float(math.fsum(returns)),
    }


def _rows_for_action(
    rows: Sequence[dict[str, Any]], action: str
) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if row["action"] == action and bool(row["action_validity"])
    ]


def _mean_event_acquisition_per_row(rows: Sequence[dict[str, Any]]) -> float:
    if not rows:
        raise ValueError("cannot compute an information rate with no action rows")
    return float(
        fmean(
            math.fsum(float(event["acquisition_delta"]) for event in row["evidence"])
            for row in rows
        )
    )


def _build_audit_findings(
    *,
    rows_by_policy: dict[str, list[dict[str, Any]]],
    episodes_by_policy: dict[str, list[dict[str, Any]]],
    policy_summaries: dict[str, dict[str, Any]],
    config: ExperimentConfig,
    selected_sentences: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    all_read_rows = rows_by_policy["all_read"]
    all_skip_rows = rows_by_policy["all_skip"]
    read_events = [
        event
        for row in all_read_rows
        for event in row["evidence"]
        if event["role"] == "direct_read"
    ]
    skipped_preview_events = [
        event
        for row in all_skip_rows
        for event in row["evidence"]
        if event["role"] == "skipped_preview"
    ]
    available_skipped_preview_events = [
        event for event in skipped_preview_events if bool(event["has_preview"])
    ]
    landing_read_events = [
        event
        for row in all_skip_rows
        for event in row["evidence"]
        if event["role"] == "landing_read"
    ]
    all_read_action_rows = _rows_for_action(all_read_rows, "READ")
    all_skip_action_rows = _rows_for_action(all_skip_rows, "SKIP")

    read_acquisition_per_action = _mean_event_acquisition_per_row(
        all_read_action_rows
    )
    skip_acquisition_per_action = _mean_event_acquisition_per_row(
        all_skip_action_rows
    )
    read_rate = read_acquisition_per_action / float(
        config.valuation.read_duration_ms
    )
    skip_rate = skip_acquisition_per_action / float(
        config.valuation.skip_duration_ms
    )
    read_true_value_rate = (
        float(config.cognitive_bounds.read_gain)
        * fmean(float(event["true_value"]) for event in read_events)
        / float(config.valuation.read_duration_ms)
    )
    skip_true_value_rate_including_missing = (
        float(config.cognitive_bounds.skip_gain)
        * fmean(float(event["true_value"]) for event in skipped_preview_events)
        + float(config.cognitive_bounds.read_gain)
        * fmean(float(event["true_value"]) for event in landing_read_events)
    ) / float(config.valuation.skip_duration_ms)
    skip_true_value_rate_ignoring_missing = (
        float(config.cognitive_bounds.skip_gain)
        * fmean(
            float(event["true_value"])
            for event in available_skipped_preview_events
        )
        + float(config.cognitive_bounds.read_gain)
        * fmean(float(event["true_value"]) for event in landing_read_events)
    ) / float(config.valuation.skip_duration_ms)

    no_preview_skip_rows = [
        row
        for row in all_skip_action_rows
        if any(
            event["role"] == "skipped_preview"
            and not bool(event["has_preview"])
            for event in row["evidence"]
        )
    ]
    forward_rows = [
        row
        for policy_rows in rows_by_policy.values()
        for row in policy_rows
        if int(row["progress"]) > 0 and bool(row["action_validity"])
    ]

    q_values = [
        float(value)
        for sentence in selected_sentences
        for value in sentence["ranked_word_integration_probability"]
    ]
    preview_values = [
        float(sentence["preview_integration_probability"][index])
        for sentence in selected_sentences
        for index, has_preview in enumerate(sentence["has_preview"])
        if bool(has_preview)
    ]
    no_preview_words = sum(
        not bool(has_preview)
        for sentence in selected_sentences
        for has_preview in sentence["has_preview"]
    )
    total_words = sum(len(sentence["words"]) for sentence in selected_sentences)

    gamma = float(config.training.gamma)
    discount = {
        name: {
            "mean_steps": policy_summaries[name]["steps"]["mean"],
            "mean_terminal_discount_factor": policy_summaries[name][
                "terminal_discount_factor"
            ]["mean"],
            "mean_undiscounted_return": policy_summaries[name]["total_return"][
                "mean"
            ],
            "mean_discounted_return": policy_summaries[name]["discounted_return"][
                "mean"
            ],
            "discounted_minus_undiscounted": float(
                policy_summaries[name]["discounted_return"]["mean"]
                - policy_summaries[name]["total_return"]["mean"]
            ),
        }
        for name in POLICY_NAMES
    }

    shift = float(config.valuation.comprehension_sigmoid_shift)
    scale = float(config.valuation.comprehension_sigmoid_scale)
    ten_to_ninety_half_width = math.log(9.0) / scale
    saturation = {
        "shape": config.valuation.comprehension_utility_shape,
        "shift": shift,
        "scale": scale,
        "utility_fraction_at_C_0": float(1.0 / (1.0 + math.exp(scale * shift))),
        "utility_fraction_at_shift": 0.5,
        "C_at_10_percent_utility": float(shift - ten_to_ninety_half_width),
        "C_at_90_percent_utility": float(shift + ten_to_ninety_half_width),
        "policy_terminal_C": {
            name: policy_summaries[name]["terminal_comprehension"]
            for name in POLICY_NAMES
        },
        "episodes_at_or_above_shift": {
            name: sum(
                float(ep["terminal_comprehension"]) >= shift
                for ep in episodes_by_policy[name]
            )
            for name in POLICY_NAMES
        },
    }

    return {
        "information_coverage_definition": (
            "audit-only cumulative unique word indices with evidence.level == "
            "'read', divided by sentence length; preview never counts"
        ),
        "selected_data": {
            "sentence_count": len(selected_sentences),
            "word_count": total_words,
            "read_q": _distribution(q_values),
            "q_equal_1_count": sum(value == 1.0 for value in q_values),
            "q_equal_1_fraction": float(
                sum(value == 1.0 for value in q_values) / len(q_values)
            ),
            "available_preview_q": _distribution(preview_values),
            "preview_q_equal_1_count": sum(value == 1.0 for value in preview_values),
            "preview_q_equal_1_fraction": float(
                sum(value == 1.0 for value in preview_values) / len(preview_values)
            ),
            "no_preview_word_count": no_preview_words,
            "no_preview_word_fraction": float(no_preview_words / total_words),
        },
        "skip_updates_skipped_word": {
            **_event_summary(skipped_preview_events),
            "positive_acquisition_fraction": float(
                sum(float(event["acquisition_delta"]) > 0.0 for event in skipped_preview_events)
                / len(skipped_preview_events)
            ),
        },
        "skip_updates_landing_word": {
            **_event_summary(landing_read_events),
            "positive_acquisition_fraction": float(
                sum(float(event["acquisition_delta"]) > 0.0 for event in landing_read_events)
                / len(landing_read_events)
            ),
        },
        "evidence_distribution_comparison": {
            "all_read_direct_read": _event_summary(read_events),
            "all_skip_skipped_preview": _event_summary(skipped_preview_events),
            "all_skip_skipped_preview_available_only": _event_summary(
                available_skipped_preview_events
            ),
            "all_skip_landing_read": _event_summary(landing_read_events),
            "landing_read_minus_direct_read_mean_evidence": float(
                fmean(float(event["evidence"]) for event in landing_read_events)
                - fmean(float(event["evidence"]) for event in read_events)
            ),
            "preview_minus_direct_read_mean_evidence": float(
                fmean(float(event["evidence"]) for event in skipped_preview_events)
                - fmean(float(event["evidence"]) for event in read_events)
            ),
            "available_preview_minus_direct_read_mean_evidence": float(
                fmean(
                    float(event["evidence"])
                    for event in available_skipped_preview_events
                )
                - fmean(float(event["evidence"]) for event in read_events)
            ),
            "read_acquisition_per_action": read_acquisition_per_action,
            "skip_acquisition_per_action": skip_acquisition_per_action,
            "read_acquisition_rate_per_ms": read_rate,
            "skip_acquisition_rate_per_ms": skip_rate,
            "skip_rate_advantage_fraction": float(skip_rate / read_rate - 1.0),
            "read_true_value_gain_rate_per_ms": float(read_true_value_rate),
            "skip_true_value_gain_rate_including_missing_per_ms": float(
                skip_true_value_rate_including_missing
            ),
            "skip_true_value_rate_advantage_including_missing_fraction": float(
                skip_true_value_rate_including_missing / read_true_value_rate - 1.0
            ),
            "skip_true_value_gain_rate_ignoring_missing_preview_per_ms": float(
                skip_true_value_rate_ignoring_missing
            ),
            "skip_true_value_rate_advantage_ignoring_missing_fraction": float(
                skip_true_value_rate_ignoring_missing / read_true_value_rate - 1.0
            ),
        },
        "skip_without_preview": {
            "valid_skip_action_count": len(all_skip_action_rows),
            "no_preview_crossing_count": len(no_preview_skip_rows),
            "no_preview_crossing_fraction": float(
                len(no_preview_skip_rows) / len(all_skip_action_rows)
            ),
            "preview_evidence_all_zero": all(
                next(
                    float(event["evidence"])
                    for event in row["evidence"]
                    if event["role"] == "skipped_preview"
                )
                == 0.0
                for row in no_preview_skip_rows
            ),
            "landing_read_event_count": sum(
                any(event["role"] == "landing_read" for event in row["evidence"])
                for row in no_preview_skip_rows
            ),
            "landing_positive_acquisition_count": sum(
                any(
                    event["role"] == "landing_read"
                    and float(event["acquisition_delta"]) > 0.0
                    for event in row["evidence"]
                )
                for row in no_preview_skip_rows
            ),
            "information_coverage_increase_count": sum(
                float(row["information_coverage"])
                > float(row["information_coverage_before"])
                for row in no_preview_skip_rows
            ),
        },
        "forward_progress_empirical": {
            "valid_forward_action_count": len(forward_rows),
            "v1_coverage_increase_count": sum(
                float(row["v1_coverage"]) > float(row["v1_coverage_before"])
                for row in forward_rows
            ),
            "v1_coverage_no_increase_count": sum(
                float(row["v1_coverage"]) <= float(row["v1_coverage_before"])
                for row in forward_rows
            ),
            "comprehension_nonincrease_count": sum(
                float(row["terminal_comprehension"])
                <= float(row["comprehension_before"])
                for row in forward_rows
            ),
        },
        "progress_information_separation": {
            name: {
                "mean_final_progress_coverage": policy_summaries[name][
                    "final_progress_coverage"
                ]["mean"],
                "mean_final_information_coverage": policy_summaries[name][
                    "final_information_coverage"
                ]["mean"],
                "mean_final_v1_nonzero_belief_coverage": policy_summaries[name][
                    "final_v1_coverage"
                ]["mean"],
                "mean_progress_minus_information": float(
                    policy_summaries[name]["final_progress_coverage"]["mean"]
                    - policy_summaries[name]["final_information_coverage"]["mean"]
                ),
            }
            for name in POLICY_NAMES
        },
        "immediate_stop": {
            "mean_terminal_comprehension": policy_summaries["immediate_stop"][
                "terminal_comprehension"
            ]["mean"],
            "mean_information_coverage": policy_summaries["immediate_stop"][
                "final_information_coverage"
            ]["mean"],
            "mean_raw_q": float(fmean(q_values)),
        },
        "q_equal_1_counterfactual_first_update": {
            "read_gain": float(config.cognitive_bounds.read_gain),
            "skip_gain": float(config.cognitive_bounds.skip_gain),
            "from_zero_with_evidence_1_read_belief": float(
                config.cognitive_bounds.read_gain
            ),
            "from_zero_with_evidence_1_preview_belief_pre_decay": float(
                config.cognitive_bounds.skip_gain
            ),
            "from_zero_with_evidence_1_preview_belief_after_same_step_decay": float(
                config.cognitive_bounds.skip_gain
                * config.cognitive_bounds.memory_retention_lambda
            ),
            "empirical_all_read_q_1_event_count": sum(
                float(event["true_value"]) == 1.0 for event in read_events
            ),
            "empirical_q_1_belief_after_acquisition": _distribution(
                float(event["belief_after_acquisition"])
                for event in read_events
                if float(event["true_value"]) == 1.0
            ),
        },
        "action_costs": {
            "time_cost_per_ms": float(config.valuation.time_cost_per_ms),
            "READ": {
                "duration_ms": float(config.valuation.read_duration_ms),
                "time_cost": float(
                    config.valuation.time_cost_per_ms
                    * config.valuation.read_duration_ms
                ),
                "effort_cost": float(config.valuation.read_effort_cost),
                "total_step_cost": float(
                    config.valuation.time_cost_per_ms
                    * config.valuation.read_duration_ms
                    + config.valuation.read_effort_cost
                ),
            },
            "SKIP": {
                "duration_ms": float(config.valuation.skip_duration_ms),
                "time_cost": float(
                    config.valuation.time_cost_per_ms
                    * config.valuation.skip_duration_ms
                ),
                "effort_cost": float(config.valuation.skip_effort_cost),
                "total_step_cost": float(
                    config.valuation.time_cost_per_ms
                    * config.valuation.skip_duration_ms
                    + config.valuation.skip_effort_cost
                ),
            },
        },
        "discount_effect": {
            "gamma": gamma,
            "interpretation": (
                "first-step discounted return estimate; the environment's "
                "reported total_return itself is undiscounted"
            ),
            "by_policy": discount,
            "all_skip_minus_all_read_undiscounted": float(
                discount["all_skip"]["mean_undiscounted_return"]
                - discount["all_read"]["mean_undiscounted_return"]
            ),
            "all_skip_minus_all_read_discounted": float(
                discount["all_skip"]["mean_discounted_return"]
                - discount["all_read"]["mean_discounted_return"]
            ),
            "all_skip_vs_all_read_terminal_factor_ratio": float(
                discount["all_skip"]["mean_terminal_discount_factor"]
                / discount["all_read"]["mean_terminal_discount_factor"]
            ),
        },
        "satisficing": saturation,
    }


def _component_table(
    policy_summaries: dict[str, dict[str, Any]],
) -> tuple[list[str], list[dict[str, Any]]]:
    fieldnames = ["policy", "episodes"]
    for name in POSITIVE_COSTS:
        fieldnames.extend((f"{name}_mean", f"{name}_sum"))
    for name in SIGNED_COMPONENTS:
        fieldnames.extend((f"{name}_mean", f"{name}_sum"))
    for name in (
        "step_reward",
        "terminal_reward",
        "total_return",
        "discounted_return_gamma",
    ):
        fieldnames.extend((f"{name}_mean", f"{name}_sum"))

    output_rows: list[dict[str, Any]] = []
    for policy_name in POLICY_NAMES:
        summary = policy_summaries[policy_name]
        row: dict[str, Any] = {
            "policy": policy_name,
            "episodes": summary["episodes"],
        }
        for name in POSITIVE_COSTS:
            row[f"{name}_mean"] = summary["positive_cost_means"][name]
            row[f"{name}_sum"] = summary["positive_cost_sums"][name]
        for name in SIGNED_COMPONENTS:
            row[f"{name}_mean"] = summary["signed_component_means"][name]
            row[f"{name}_sum"] = summary["signed_component_sums"][name]
        row.update(
            {
                "step_reward_mean": summary["step_reward_sum"]["mean"],
                "step_reward_sum": float(
                    summary["signed_component_sums"]["time_penalty"]
                    + summary["signed_component_sums"]["effort_penalty"]
                ),
                "terminal_reward_mean": summary["terminal_reward"]["mean"],
                "terminal_reward_sum": float(
                    summary["terminal_reward"]["mean"] * summary["episodes"]
                ),
                "total_return_mean": summary["total_return"]["mean"],
                "total_return_sum": summary["return_sum_recomputed"],
                "discounted_return_gamma_mean": summary["discounted_return"]["mean"],
                "discounted_return_gamma_sum": float(
                    summary["discounted_return"]["mean"] * summary["episodes"]
                ),
            }
        )
        output_rows.append(row)
    return fieldnames, output_rows


def _all_skip_advantage(
    policy_summaries: dict[str, dict[str, Any]],
) -> dict[str, float]:
    read = policy_summaries["all_read"]
    skip = policy_summaries["all_skip"]
    advantages = {
        name: float(
            skip["signed_component_means"][name]
            - read["signed_component_means"][name]
        )
        for name in SIGNED_COMPONENTS
    }
    advantages["step_reward"] = float(
        skip["step_reward_sum"]["mean"] - read["step_reward_sum"]["mean"]
    )
    advantages["terminal_reward"] = float(
        skip["terminal_reward"]["mean"] - read["terminal_reward"]["mean"]
    )
    advantages["total_return"] = float(
        skip["total_return"]["mean"] - read["total_return"]["mean"]
    )
    advantages["component_sum"] = float(
        math.fsum(advantages[name] for name in SIGNED_COMPONENTS)
    )
    advantages["component_sum_error"] = abs(
        advantages["component_sum"] - advantages["total_return"]
    )
    return advantages


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False)
                + "\n"
            )


def build_reward_ledger(
    *,
    config_path: Path,
    num_sentences: int,
    seed: int,
    output_directory: Path,
    ppo_model_path: Path,
    split: str = "train",
) -> dict[str, Any]:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be an integer >= 0")
    config_path = config_path.expanduser().resolve()
    output_directory = output_directory.expanduser().resolve()
    ppo_model_path = ppo_model_path.expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"config does not exist: {config_path}")
    if not ppo_model_path.is_file():
        raise FileNotFoundError(f"PPO checkpoint does not exist: {ppo_model_path}")

    config = load_config(config_path)
    semantics = _validate_v1_config(config)
    sentence_ids = _select_sentence_ids(
        config,
        split=split,
        num_sentences=num_sentences,
    )
    episode_seeds = [_episode_seed(seed, index) for index in range(num_sentences)]
    ppo_model = PPO.load(str(ppo_model_path), device="cpu")
    if not math.isclose(
        float(ppo_model.gamma),
        float(config.training.gamma),
        rel_tol=0.0,
        abs_tol=0.0,
    ):
        raise ValueError(
            "PPO checkpoint gamma does not match config: "
            f"{ppo_model.gamma!r} != {config.training.gamma!r}"
        )

    probe_environment = SentenceResourceRationalEnv(config, split=split)
    sentence_map = {
        sentence["sentence_id"]: sentence for sentence in probe_environment._sentences
    }
    selected_sentences = [sentence_map[sentence_id] for sentence_id in sentence_ids]
    probe_environment.close()

    output_directory.mkdir(parents=True, exist_ok=True)
    rows_by_policy: dict[str, list[dict[str, Any]]] = {}
    episodes_by_policy: dict[str, list[dict[str, Any]]] = {}
    policy_summaries: dict[str, dict[str, Any]] = {}
    ledger_paths: dict[str, Path] = {}

    for policy_name in POLICY_NAMES:
        environment = SentenceResourceRationalEnv(config, split=split)
        policy_rows: list[dict[str, Any]] = []
        policy_episodes: list[dict[str, Any]] = []
        try:
            for episode_index, (sentence_id, episode_seed) in enumerate(
                zip(sentence_ids, episode_seeds, strict=True)
            ):
                rows, episode = _run_episode(
                    environment,
                    policy_name=policy_name,
                    ppo_model=ppo_model,
                    episode_index=episode_index,
                    episode_seed=episode_seed,
                    sentence_id=sentence_id,
                    gamma=float(config.training.gamma),
                )
                policy_rows.extend(rows)
                policy_episodes.append(episode)
        finally:
            environment.close()
        rows_by_policy[policy_name] = policy_rows
        episodes_by_policy[policy_name] = policy_episodes
        policy_summaries[policy_name] = _policy_summary(
            policy_name,
            policy_rows,
            policy_episodes,
        )
        ledger_path = output_directory / f"ledger_{policy_name}.jsonl"
        _write_jsonl(ledger_path, policy_rows)
        ledger_paths[policy_name] = ledger_path

    fieldnames, component_rows = _component_table(policy_summaries)
    component_path = output_directory / "component_decomposition.csv"
    with component_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(component_rows)

    all_episodes = [
        episode
        for policy_name in POLICY_NAMES
        for episode in episodes_by_policy[policy_name]
    ]
    strict_errors = [
        float(episode["strict_sum_error"]) for episode in all_episodes
    ]
    cumulative_errors = [
        float(episode["cumulative_return_error"]) for episode in all_episodes
    ]
    component_errors = [
        float(episode["component_sum_error"]) for episode in all_episodes
    ]
    paired_batch_passed = all(
        [
            (episode["sentence_id"], episode["episode_seed"])
            for episode in episodes_by_policy[policy_name]
        ]
        == list(zip(sentence_ids, episode_seeds, strict=True))
        for policy_name in POLICY_NAMES
    )
    advantage = _all_skip_advantage(policy_summaries)
    strict_passed = bool(
        max(strict_errors, default=0.0) <= STRICT_SUM_TOLERANCE
        and max(cumulative_errors, default=0.0) <= STRICT_SUM_TOLERANCE
        and max(component_errors, default=0.0) <= STRICT_SUM_TOLERANCE
        and advantage["component_sum_error"] <= STRICT_SUM_TOLERANCE
    )

    resolved_dataset = resolve_dataset_path(str(config.data["dataset_path"]))
    resolved_manifest = resolve_manifest_path(str(config.data["split_manifest_path"]))
    summary: dict[str, Any] = {
        "schema_version": "reward-ledger-v1",
        "semantics": semantics,
        "config": {
            "path": str(config_path),
            "sha256": _sha256_file(config_path),
            "task_name": config.task.task_name,
            "gamma": float(config.training.gamma),
        },
        "checkpoint": {
            "path": str(ppo_model_path),
            "sha256": _sha256_file(ppo_model_path),
            "algorithm": type(ppo_model).__name__,
            "gamma": float(ppo_model.gamma),
            "deterministic_predict": True,
        },
        "data": {
            "split": split,
            "num_sentences": num_sentences,
            "sentence_selection": "first N stable IDs in the locked split manifest",
            "sentence_ids": sentence_ids,
            "episode_seed_rule": "seed + episode_index modulo 2**32-1",
            "episode_seeds": episode_seeds,
            "dataset_path": str(resolved_dataset),
            "dataset_sha256": dataset_sha256(resolved_dataset),
            "split_manifest_path": str(resolved_manifest),
            "split_manifest_sha256": _sha256_file(resolved_manifest),
        },
        "policies": policy_summaries,
        "audit_findings": _build_audit_findings(
            rows_by_policy=rows_by_policy,
            episodes_by_policy=episodes_by_policy,
            policy_summaries=policy_summaries,
            config=config,
            selected_sentences=selected_sentences,
        ),
        "all_skip_minus_all_read": advantage,
        "strict_sum_check": {
            "passed": strict_passed,
            "tolerance": STRICT_SUM_TOLERANCE,
            "episodes_checked": len(all_episodes),
            "equation": (
                "math.fsum(per-step step_reward) + "
                "math.fsum(per-step terminal_reward) == episode total_return"
            ),
            "maximum_absolute_step_plus_terminal_error": max(
                strict_errors, default=0.0
            ),
            "maximum_absolute_cumulative_return_error": max(
                cumulative_errors, default=0.0
            ),
            "maximum_absolute_signed_component_error": max(
                component_errors, default=0.0
            ),
            "all_skip_advantage_component_sum_error": advantage[
                "component_sum_error"
            ],
        },
        "paired_batch_check": {
            "passed": bool(paired_batch_passed),
            "policies_checked": list(POLICY_NAMES),
            "pairs_per_policy": num_sentences,
        },
        "source_evidence": {
            "frozen_commit": "30970901429dbded6d8f42c05ec38e24c02b5f96",
            "skip_dual_evidence": {
                "location": "sentence_rr/envs/sentence_rr_env.py:253-261",
                "excerpt": (
                    "SKIP appends _sample_event(skipped, level='preview', "
                    "gain_name='skip_gain') and _sample_event(target, "
                    "level='read', gain_name='read_gain')"
                ),
            },
            "transition_geometry": {
                "location": "sentence_rr/envs/sentence_rr_env.py:376-382",
                "excerpt": (
                    "READ target = idx + 1; SKIP skipped = idx + 1 and "
                    "target = idx + 2"
                ),
            },
            "belief_update": {
                "location": "sentence_rr/mechanisms/belief_update.py:8-18",
                "excerpt": "b_new = clip(b + gain * (1 - b) * evidence, 0, 1)",
            },
            "v1_coverage": {
                "location": "sentence_rr/envs/sentence_rr_env.py:425-429",
                "excerpt": (
                    "coverage = count_nonzero(beliefs > 0) / sentence_len; "
                    "terminal_comprehension = mean(beliefs)"
                ),
            },
            "terminal_reward": {
                "location": "sentence_rr/envs/reward.py:116-152",
                "excerpt": (
                    "C = mean(beliefs); utility = weight * shaped_C; reward = "
                    "utility - missed - overtime - deadline"
                ),
            },
            "action_cost": {
                "location": "sentence_rr/envs/reward.py:40-65",
                "excerpt": "step_reward = -(time_cost_per_ms * duration + effort_cost)",
            },
            "smoke_parameters": {
                "location": "sentence_rr/configs/mechanism_v1_smoke.yaml:24-60",
                "excerpt": (
                    "time_cost_per_ms=.008, sigmoid scale=20 shift=.30, "
                    "READ=225ms, SKIP=235ms, gamma=.99"
                ),
            },
        },
    }
    if not paired_batch_passed:
        raise AssertionError("policies did not receive identical sentence/seed pairs")
    if not strict_passed:
        raise AssertionError("reward ledger strict-sum self-check failed")

    summary["artifact_sha256"] = {
        **{
            path.name: _sha256_file(path)
            for path in ledger_paths.values()
        },
        component_path.name: _sha256_file(component_path),
    }
    summary_path = output_directory / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    return summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit frozen-v1 reward components on four paired policies."
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--num-sentences", required=True, type=int)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--split", default="train", choices=("train", "validation", "test"))
    parser.add_argument(
        "--ppo-model",
        type=Path,
        default=(
            Path(__file__).resolve().parents[2]
            / "artifacts"
            / "smoke_training"
            / "ordinary"
            / "model.zip"
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    summary = build_reward_ledger(
        config_path=args.config,
        num_sentences=args.num_sentences,
        seed=args.seed,
        output_directory=args.out,
        ppo_model_path=args.ppo_model,
        split=args.split,
    )
    print(
        json.dumps(
            {
                "summary": str(args.out.expanduser().resolve() / "summary.json"),
                "strict_sum_check": summary["strict_sum_check"],
                "paired_batch_check": summary["paired_batch_check"],
            },
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
