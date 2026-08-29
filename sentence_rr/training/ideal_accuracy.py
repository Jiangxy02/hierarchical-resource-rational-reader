"""Evaluate and summarize the three ideal-accuracy MaskablePPO runs."""

from __future__ import annotations

import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from sb3_contrib.common.maskable.utils import get_action_masks

from sentence_rr.configs.schema import ExperimentConfig, load_config
from sentence_rr.data.micro_tasks import list_micro_tasks
from sentence_rr.envs.sentence_rr_env import Action, SentenceResourceRationalEnv
from sentence_rr.evaluation.exact_solver import (
    TICK_MS,
    ExactProblem,
    ExactSolver,
    ExactState,
    micro_config,
)
from sentence_rr.training.train_ppo import PolicyModel, load_ppo_model


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = (
    REPOSITORY_ROOT / "sentence_rr" / "configs" / "ideal_accuracy_sanity.yaml"
)
DEFAULT_ARTIFACT_ROOT = REPOSITORY_ROOT / "artifacts" / "ideal_reference"
SEEDS = (42, 43, 44)
AGREEMENT_THRESHOLD = 0.90


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _scalar(metrics: Mapping[str, Any], name: str) -> float:
    record = metrics.get(name)
    if not isinstance(record, Mapping) or "value" not in record:
        raise ValueError(f"metrics are missing scalar record {name!r}")
    return float(record["value"])


def _assert_exact_env_state(
    env: SentenceResourceRationalEnv,
    problem: ExactProblem,
    state: ExactState,
) -> None:
    expected = state
    actual_levels = tuple(int(value) for value in env.information_levels.tolist())
    actual_bitmap = sum(
        1 << index
        for index, reached in enumerate(env.ever_reached.tolist())
        if reached
    )
    actual_ticks = int(round(env.time_spent_ms / TICK_MS))
    observed = (
        env.idx,
        actual_levels,
        actual_bitmap,
        env.steps,
        actual_ticks,
    )
    required = (
        expected.cursor,
        expected.info_levels,
        expected.ever_reached,
        expected.steps,
        expected.time_ticks,
    )
    if observed != required:
        raise AssertionError(
            f"exact/environment state mismatch for {problem.task_name}: "
            f"observed={observed!r}, expected={required!r}"
        )


def evaluate_checkpoint_agreement(
    config: ExperimentConfig,
    model: PolicyModel,
    *,
    seed: int,
    task_names: Sequence[str] | None = None,
    config_name: str = "ideal_accuracy_sanity",
) -> dict[str, Any]:
    """Compare deterministic policy actions on every canonical expert state.

    Each task follows the exact solver's shortest canonical optimal trajectory.
    At each pre-action state, the trained policy receives that state's real
    environment observation and explicit legal-action mask.  Agreement accepts
    any exactly tied optimal action, while the shortest-path exact action advances
    the fixed expert trajectory so all checkpoints face the same state set and
    zero-cost READ/REGRESS loops do not inflate the denominator.
    """

    task_results: dict[str, Any] = {}
    total_matches = 0
    total_states = 0
    selected_tasks = (
        list_micro_tasks() if task_names is None else tuple(task_names)
    )
    for task_offset, task_name in enumerate(selected_tasks):
        task_config = micro_config(config, task_name)
        env = SentenceResourceRationalEnv(task_config, split="train")
        try:
            observation, _ = env.reset(
                seed=seed + task_offset,
                options={"sentence_idx": 0},
            )
            problem = ExactProblem.from_env(
                env,
                config_name=config_name,
                task_name=task_name,
            )
            solver = ExactSolver(problem)
            solution = solver.solve()
            state = solver.initial_state
            records: list[dict[str, Any]] = []
            shortest_cache: dict[ExactState, tuple[int, Action]] = {}

            def shortest_optimal_action(current: ExactState) -> Action:
                cached = shortest_cache.get(current)
                if cached is not None:
                    return cached[1]
                candidates: list[tuple[int, int, Action]] = []
                for candidate in solver.optimal_actions(current):
                    candidate_transition = problem.transition(current, candidate)
                    remaining = (
                        1
                        if candidate_transition.done
                        else 1
                        + shortest_optimal_steps(candidate_transition.next_state)
                    )
                    candidates.append((remaining, int(candidate), candidate))
                choice = min(candidates)
                shortest_cache[current] = (choice[0], choice[2])
                return choice[2]

            def shortest_optimal_steps(current: ExactState) -> int:
                cached = shortest_cache.get(current)
                if cached is None:
                    shortest_optimal_action(current)
                    cached = shortest_cache[current]
                return cached[0]

            while True:
                _assert_exact_env_state(env, problem, state)
                mask = get_action_masks(env)
                predicted, _ = model.predict(
                    observation,
                    deterministic=True,
                    action_masks=mask,
                )
                predicted_array = np.asarray(predicted)
                if predicted_array.size != 1:
                    raise ValueError(
                        "checkpoint returned more than one action for a single state"
                    )
                predicted_action = Action(int(predicted_array.reshape(-1)[0]))
                optimal_actions = solver.optimal_actions(state)
                matched = predicted_action in optimal_actions
                canonical_action = shortest_optimal_action(state)
                records.append(
                    {
                        "state": state.to_dict(),
                        "action_mask": mask.tolist(),
                        "predicted_action": predicted_action.name,
                        "exact_optimal_actions": [
                            action.name for action in optimal_actions
                        ],
                        "matched": matched,
                        "canonical_expert_action": canonical_action.name,
                    }
                )
                total_matches += int(matched)
                total_states += 1

                transition = problem.transition(state, canonical_action)
                observation, _, terminated, truncated, _ = env.step(canonical_action)
                if (terminated or truncated) != transition.done:
                    raise AssertionError(
                        f"termination mismatch on {task_name}/{canonical_action.name}"
                    )
                state = transition.next_state
                _assert_exact_env_state(env, problem, state)
                if transition.done:
                    break

            task_matches = sum(int(record["matched"]) for record in records)
            task_results[task_name] = {
                "matching_states": task_matches,
                "compared_states": len(records),
                "agreement": task_matches / len(records),
                "optimal_sequence_count": solution.optimal_sequence_count,
                "canonical_optimal_sequence": [
                    record["canonical_expert_action"] for record in records
                ],
                "states": records,
            }
        finally:
            env.close()

    value = total_matches / total_states
    return {
        "seed": seed,
        "matching_states": total_matches,
        "compared_states": total_states,
        "agreement": value,
        "threshold": AGREEMENT_THRESHOLD,
        "meets_threshold": value >= AGREEMENT_THRESHOLD,
        "tasks": task_results,
    }


def build_summary(
    *,
    config_path: Path,
    artifact_root: Path,
    seeds: Sequence[int] = SEEDS,
) -> tuple[dict[str, Any], dict[str, Any]]:
    config = load_config(config_path)
    if config.environment_semantics_version != "v2_ideal":
        raise ValueError("ideal-accuracy summary requires v2_ideal semantics")
    if config.training.net_arch != [64, 64]:
        raise ValueError("ideal-accuracy summary requires the locked net_arch=[64, 64]")

    agreements: dict[str, Any] = {}
    summaries: dict[str, Any] = {}
    for seed in seeds:
        run_dir = artifact_root / f"seed_{seed}" / "ideal_accuracy"
        metrics_path = run_dir / "metrics.json"
        manifest_path = run_dir / "run_manifest.json"
        checkpoint_path = run_dir / "model.zip"
        if not metrics_path.is_file() or not manifest_path.is_file():
            raise FileNotFoundError(f"seed {seed} run bundle is incomplete: {run_dir}")
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("seed") != seed:
            raise ValueError(
                f"seed directory/manifest mismatch: directory={seed}, "
                f"manifest={manifest.get('seed')!r}"
            )
        seed_config = load_config(run_dir / "resolved_config.yaml")
        if seed_config.training.seed != seed:
            raise ValueError(f"resolved config in {run_dir} does not record seed {seed}")
        model = load_ppo_model(seed_config, checkpoint_path, device="cpu")
        agreement = evaluate_checkpoint_agreement(seed_config, model, seed=seed)
        agreements[str(seed)] = agreement

        training = metrics.get("training", {})
        curve = metrics.get("training_curve_summary", {})
        reload_record = metrics.get("checkpoint_reload", {})
        evaluation_invalid_rate = _scalar(metrics, "invalid_action_rate")
        training_invalid_rate = float(training.get("invalid_action_rate", float("nan")))
        actual_timesteps = int(training.get("actual_total_timesteps", -1))
        all_skip = bool(metrics.get("all_skip", False))
        checks = {
            "timesteps_at_most_100000": 0 < actual_timesteps <= 100_000,
            "training_invalid_action_rate_zero": training_invalid_rate == 0.0,
            "evaluation_invalid_action_rate_zero": evaluation_invalid_rate == 0.0,
            "not_all_skip": not all_skip,
            "checkpoint_reload_at_least_five_episodes": bool(
                reload_record.get("passed")
                and int(reload_record.get("episodes_completed", 0)) >= 5
            ),
            "agreement_at_least_90_percent": agreement["meets_threshold"],
            "training_curve_has_no_nan": not bool(curve.get("has_nan", True)),
            "training_curve_has_no_non_finite": not bool(
                curve.get("has_non_finite", True)
            ),
            "algorithm_is_maskable_ppo": manifest.get("algorithm")
            == "MaskablePPO",
            "semantics_is_v2_ideal": manifest.get(
                "environment_semantics_version"
            )
            == "v2_ideal",
            "net_arch_is_64_64": seed_config.training.net_arch == [64, 64],
        }
        summaries[str(seed)] = {
            "run_dir": str(run_dir.resolve()),
            "seed": seed,
            "algorithm": manifest.get("algorithm"),
            "environment_semantics_version": manifest.get(
                "environment_semantics_version"
            ),
            "requested_total_timesteps": int(
                training.get("requested_total_timesteps", -1)
            ),
            "actual_total_timesteps": actual_timesteps,
            "training_invalid_action_rate": training_invalid_rate,
            "invalid_action_rate": evaluation_invalid_rate,
            "skip_rate": _scalar(metrics, "skip_rate"),
            "frontier_coverage": _scalar(metrics, "frontier_coverage"),
            "information_coverage": _scalar(metrics, "information_coverage"),
            "comprehension_score": _scalar(metrics, "comprehension_score"),
            "all_skip": all_skip,
            "training_curve": curve,
            "checkpoint_reload": reload_record,
            "agreement_with_exact": {
                "matching_states": agreement["matching_states"],
                "compared_states": agreement["compared_states"],
                "value": agreement["agreement"],
                "threshold": agreement["threshold"],
                "meets_threshold": agreement["meets_threshold"],
            },
            "checks": checks,
            "meets_all_thresholds": all(checks.values()),
        }

    generated_at = datetime.now().astimezone().isoformat(timespec="seconds")
    all_agree = all(item["meets_threshold"] for item in agreements.values())
    agreement_payload = {
        "generated_at": generated_at,
        "method": (
            "For each of the six micro tasks, compare the deterministic masked "
            "checkpoint action at every state on the exact solver's shortest "
            "canonical optimal trajectory; any tied exact-optimal action counts "
            "as a match, and shortest-path selection excludes reward-tied "
            "zero-cost READ/REGRESS loops from the denominator."
        ),
        "config": str(config_path.resolve()),
        "config_sha256": sha256(config_path.read_bytes()).hexdigest(),
        "threshold": AGREEMENT_THRESHOLD,
        "seeds": agreements,
        "all_seeds_meet_threshold": all_agree,
        "diagnosis_if_below_threshold": (
            None
            if all_agree
            else (
                "The exact gate and per-step solver/environment alignment pass, "
                "so a below-threshold result is classified as a learned-policy "
                "training/generalization mismatch rather than an environment fix."
            )
        ),
    }
    summary_payload = {
        "generated_at": generated_at,
        "config": str(config_path.resolve()),
        "config_sha256": sha256(config_path.read_bytes()).hexdigest(),
        "locked_net_arch": [64, 64],
        "maximum_allowed_timesteps_per_seed": 100_000,
        "agreement_threshold": AGREEMENT_THRESHOLD,
        "seeds": summaries,
        "all_seeds_meet_all_thresholds": all(
            item["meets_all_thresholds"] for item in summaries.values()
        ),
    }
    return agreement_payload, summary_payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--artifact-root", type=Path, default=DEFAULT_ARTIFACT_ROOT)
    args = parser.parse_args(argv)
    agreement, summary = build_summary(
        config_path=args.config.resolve(),
        artifact_root=args.artifact_root.resolve(),
    )
    aggregate_dir = args.artifact_root / "ideal_accuracy"
    agreement_path = aggregate_dir / "agreement_with_exact.json"
    summary_path = aggregate_dir / "summary.json"
    _write_json(agreement_path, agreement)
    _write_json(summary_path, summary)
    print(
        json.dumps(
            {
                "agreement": str(agreement_path.resolve()),
                "summary": str(summary_path.resolve()),
                "all_seeds_meet_agreement_threshold": agreement[
                    "all_seeds_meet_threshold"
                ],
                "all_seeds_meet_all_thresholds": summary[
                    "all_seeds_meet_all_thresholds"
                ],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
