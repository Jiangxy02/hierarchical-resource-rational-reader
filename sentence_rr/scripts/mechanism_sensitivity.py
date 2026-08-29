"""Measure fixed-policy mechanism sensitivity and plan adapted-policy runs.

Fixed-policy sensitivity keeps one checkpoint's policy parameters frozen while
changing only the environment mechanism.  It measures how the already-trained
policy/environment system responds to that perturbation; it is not a retrained
optimum.  Adapted-policy sensitivity instead retrains a separate policy at each
mechanism value.  This command does not run those expensive jobs: it emits an
explicit training manifest for a later phase and never labels fixed-policy
results as adapted-policy results.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
import shlex
import sys
from typing import Any

from numpy.random import default_rng
from stable_baselines3 import PPO

from sentence_rr.configs.schema import ExperimentConfig, load_config
from sentence_rr.data.splits import load_split
from sentence_rr.envs.sentence_rr_env import SentenceResourceRationalEnv
from sentence_rr.evaluation.metrics import (
    BEHAVIOR_METRIC_NAMES,
    compute_behavior_metrics,
)
from sentence_rr.evaluation.rollout import rollout
from sentence_rr.evaluation.run_io import write_run_artifacts
from sentence_rr.training.train_ppo import MAX_TOTAL_TIMESTEPS


SUPPORTED_MECHANISMS = (
    "perception_noise_sigma",
    "memory_capacity_k",
    "memory_retention_lambda",
)
VALID_SPLITS = ("train", "validation", "test")
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--mechanism", required=True, choices=SUPPORTED_MECHANISMS)
    parser.add_argument("--delta", type=float)
    parser.add_argument("--split", choices=VALID_SPLITS, default="validation")
    parser.add_argument("--episodes", type=int, default=60)
    parser.add_argument("--out", type=Path)
    return parser.parse_args()


def _perturbation_values(
    cfg: ExperimentConfig,
    mechanism: str,
    requested_delta: float | None,
) -> tuple[int | float, int | float, int | float, float, bool]:
    theta = getattr(cfg.cognitive_bounds, mechanism)
    integer_parameter = mechanism == "memory_capacity_k"
    if integer_parameter:
        if requested_delta is not None and requested_delta != 1.0:
            raise ValueError("memory_capacity_k requires delta=1 exactly")
        delta = 1.0
        minus = int(theta) - 1
        plus = int(theta) + 1
        if minus < 1:
            raise ValueError("memory_capacity_k - 1 must remain >= 1")
        return int(theta), minus, plus, delta, True

    delta = 0.02 if requested_delta is None else float(requested_delta)
    if delta <= 0.0:
        raise ValueError("delta must be > 0")
    minus = float(theta) - delta
    plus = float(theta) + delta
    return float(theta), minus, plus, delta, False


def _with_mechanism(
    cfg: ExperimentConfig,
    mechanism: str,
    value: int | float,
) -> ExperimentConfig:
    bounds = replace(cfg.cognitive_bounds, **{mechanism: value})
    return replace(cfg, cognitive_bounds=bounds)


def _run_condition(
    cfg: ExperimentConfig,
    model: PPO,
    *,
    split: str,
    sentence_indices: list[int],
    episode_seeds: list[int],
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    env = SentenceResourceRationalEnv(cfg, split=split)
    try:
        logs = rollout(
            env,
            model,
            num_episodes=len(sentence_indices),
            seed=seed,
            sentence_indices=sentence_indices,
            episode_seeds=episode_seeds,
        )
    finally:
        env.close()
    return logs, compute_behavior_metrics(logs)


def _metric_responses(
    minus_metrics: dict[str, Any],
    base_metrics: dict[str, Any],
    plus_metrics: dict[str, Any],
    *,
    theta: int | float,
    delta: float,
    integer_parameter: bool,
) -> dict[str, Any]:
    responses: dict[str, Any] = {}
    for name in BEHAVIOR_METRIC_NAMES:
        y_minus = float(minus_metrics[name]["value"])
        y_base = float(base_metrics[name]["value"])
        y_plus = float(plus_metrics[name]["value"])
        response = (y_plus - y_minus) / (2.0 * delta)
        if y_base == 0.0:
            standardized: float | None = None
            standardized_reason: str | None = (
                "Y(theta) is exactly 0, so r * theta / Y(theta) is undefined."
            )
        else:
            standardized = response * float(theta) / y_base
            standardized_reason = None
        responses[name] = {
            "Y_theta_minus_delta": y_minus,
            "Y_theta": y_base,
            "Y_theta_plus_delta": y_plus,
            "central_response": float(response),
            "standardized_response": (
                None if standardized is None else float(standardized)
            ),
            "standardized_response_null_reason": standardized_reason,
            "metric_definition": base_metrics[name]["definition"],
            "response_definition": (
                "[Y(theta + delta) - Y(theta - delta)] / (2 * delta)"
            ),
            "interpretation": (
                "symmetric finite difference on an integer mechanism, not a "
                "continuous derivative"
                if integer_parameter
                else "centered numerical derivative estimate"
            ),
        }
    return responses


def _format_override_value(value: int | float) -> str:
    return str(value) if isinstance(value, int) else format(value, ".12g")


def _write_adapted_policy_manifest(
    *,
    config_path: Path,
    mechanism: str,
    theta_values: list[tuple[str, int | float]],
    cfg: ExperimentConfig,
    split: str,
) -> tuple[Path, dict[str, Any]]:
    timesteps = cfg.training.total_timesteps
    if not 1 <= timesteps <= MAX_TOTAL_TIMESTEPS:
        raise ValueError(
            f"adapted-policy estimated timesteps must be <= {MAX_TOTAL_TIMESTEPS}"
        )
    adapted_root = (
        REPOSITORY_ROOT / "artifacts" / "mechanism_sensitivity" / "adapted_policy"
    )
    runs: list[dict[str, Any]] = []
    for label, value in theta_values:
        run_out = adapted_root / mechanism / label
        override = f"cognitive_bounds.{mechanism}={_format_override_value(value)}"
        command_parts = [
            sys.executable,
            "-m",
            "sentence_rr.scripts.train",
            "--config",
            str(config_path.resolve()),
            "--out",
            str(run_out),
            "--total-timesteps",
            str(timesteps),
            "--override",
            override,
        ]
        evaluation_parts = [
            sys.executable,
            "-m",
            "sentence_rr.scripts.evaluate",
            "--config",
            str(run_out / "resolved_config.yaml"),
            "--checkpoint",
            str(run_out / "model.zip"),
            "--split",
            split,
        ]
        runs.append(
            {
                "label": label,
                "mechanism_value": value,
                "config_overrides": {f"cognitive_bounds.{mechanism}": value},
                "estimated_timesteps": timesteps,
                "train_command": shlex.join(command_parts),
                "evaluation_command": shlex.join(evaluation_parts),
                "expected_checkpoint": str(run_out / "model.zip"),
            }
        )

    payload = {
        "analysis_type": "adapted-policy sensitivity training plan (not executed)",
        "adapted_policy_definition": (
            "Retrain a separate PPO policy at each theta value, then compare the "
            "resulting adapted policies on the declared evaluation split."
        ),
        "fixed_policy_contrast": (
            "Unlike this manifest, the sensitivity report freezes one checkpoint "
            "and changes only the environment mechanism."
        ),
        "executed": False,
        "mechanism": mechanism,
        "split_for_later_evaluation": split,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "num_training_runs": len(runs),
        "runs": runs,
    }
    manifest_path = (
        REPOSITORY_ROOT
        / "artifacts"
        / "mechanism_sensitivity"
        / "adapted_policy_manifest.json"
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return manifest_path, payload


def main() -> int:
    args = _parse_args()
    if args.episodes < 1:
        raise ValueError("episodes must be >= 1")
    cfg = load_config(args.config)
    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {checkpoint}")
    theta, minus_value, plus_value, delta, integer_parameter = _perturbation_values(
        cfg, args.mechanism, args.delta
    )
    cfg_minus = _with_mechanism(cfg, args.mechanism, minus_value)
    cfg_plus = _with_mechanism(cfg, args.mechanism, plus_value)

    split_ids = load_split(args.split, str(cfg.data["split_manifest_path"]))
    pairing_rng = default_rng(cfg.training.seed)
    sentence_indices = [
        int(value)
        for value in pairing_rng.integers(
            0, len(split_ids), size=args.episodes
        ).tolist()
    ]
    episode_seeds = [
        int((cfg.training.seed + index) % (2**32 - 1))
        for index in range(args.episodes)
    ]
    sentence_ids = [split_ids[index] for index in sentence_indices]

    model = PPO.load(checkpoint, device=cfg.training.device)
    minus_logs, minus_metrics = _run_condition(
        cfg_minus,
        model,
        split=args.split,
        sentence_indices=sentence_indices,
        episode_seeds=episode_seeds,
        seed=cfg.training.seed,
    )
    base_logs, base_metrics = _run_condition(
        cfg,
        model,
        split=args.split,
        sentence_indices=sentence_indices,
        episode_seeds=episode_seeds,
        seed=cfg.training.seed,
    )
    plus_logs, plus_metrics = _run_condition(
        cfg_plus,
        model,
        split=args.split,
        sentence_indices=sentence_indices,
        episode_seeds=episode_seeds,
        seed=cfg.training.seed,
    )

    for condition, logs in (
        ("theta_minus_delta", minus_logs),
        ("theta", base_logs),
        ("theta_plus_delta", plus_logs),
    ):
        for pair_index, episode_log in enumerate(logs):
            episode_log["sensitivity_condition"] = condition
            episode_log["pair_index"] = pair_index

    responses = _metric_responses(
        minus_metrics,
        base_metrics,
        plus_metrics,
        theta=theta,
        delta=delta,
        integer_parameter=integer_parameter,
    )
    report = {
        "analysis_type": "fixed-policy sensitivity",
        "fixed_policy_definition": (
            "One loaded checkpoint is frozen for theta-delta, theta, and "
            "theta+delta; only the environment mechanism changes."
        ),
        "adapted_policy_definition": (
            "Adapted-policy sensitivity retrains a distinct policy at every theta "
            "value; those jobs are listed separately and were not executed here."
        ),
        "checkpoint": str(checkpoint),
        "mechanism": args.mechanism,
        "theta": theta,
        "delta": delta,
        "theta_minus_delta": minus_value,
        "theta_plus_delta": plus_value,
        "integer_finite_difference": integer_parameter,
        "integer_finite_difference_note": (
            "memory_capacity_k uses delta=1; this is a symmetric finite difference "
            "between adjacent integer capacities, not a continuous derivative."
            if integer_parameter
            else None
        ),
        "split": args.split,
        "episodes_per_condition": args.episodes,
        "common_random_numbers": {
            "paired": True,
            "proof": (
                "All three conditions received these exact split-local sentence_idx "
                "values and episode seeds in the same order."
            ),
            "sentence_indices": sentence_indices,
            "sentence_ids": sentence_ids,
            "episode_seeds": episode_seeds,
        },
        "condition_metrics": {
            "theta_minus_delta": minus_metrics,
            "theta": base_metrics,
            "theta_plus_delta": plus_metrics,
        },
        "responses": responses,
    }

    out_dir = (
        args.out
        or Path("artifacts") / "mechanism_sensitivity" / args.mechanism
    )
    metrics = dict(base_metrics)
    metrics.update(
        {
            "run_type": "fixed_policy_sensitivity",
            "condition_metrics": report["condition_metrics"],
            "responses": responses,
        }
    )
    all_logs = [*minus_logs, *base_logs, *plus_logs]
    write_run_artifacts(
        out_dir,
        cfg,
        metrics,
        all_logs,
        {
            "checkpoint": checkpoint,
            "run_type": "fixed_policy_sensitivity",
            "split": args.split,
            "mechanism": args.mechanism,
            "episodes_per_condition": args.episodes,
            "common_random_numbers": True,
            "config_source": str(args.config.resolve()),
        },
    )
    (out_dir / "sensitivity_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    adapted_path, adapted_payload = _write_adapted_policy_manifest(
        config_path=args.config,
        mechanism=args.mechanism,
        theta_values=[
            ("theta_minus_delta", minus_value),
            ("theta", theta),
            ("theta_plus_delta", plus_value),
        ],
        cfg=cfg,
        split=args.split,
    )

    print(
        json.dumps(
            {
                "out_dir": str(out_dir.resolve()),
                "analysis_type": report["analysis_type"],
                "mechanism": args.mechanism,
                "theta_values": [minus_value, theta, plus_value],
                "episodes_per_condition": args.episodes,
                "paired_sentence_indices": sentence_indices,
                "adapted_policy_manifest": str(adapted_path),
                "adapted_policy_training_runs": adapted_payload["num_training_runs"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
