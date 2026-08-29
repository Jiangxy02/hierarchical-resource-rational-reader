"""Train a sentence-resource-rational PPO policy on the train split only."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
from typing import Any

import yaml

from sentence_rr.configs.schema import ExperimentConfig, load_config
from sentence_rr.envs.sentence_rr_env import SentenceResourceRationalEnv
from sentence_rr.evaluation.metrics import compute_behavior_metrics
from sentence_rr.evaluation.rollout import rollout
from sentence_rr.evaluation.run_io import (
    DEFAULT_EXACT_SOLVER_GATE_PATH,
    ExactSolverGateError,
    exact_solver_gate_record,
    write_run_artifacts,
)
from sentence_rr.training.train_ppo import (
    MAX_TOTAL_TIMESTEPS,
    load_ppo_model,
    train_ppo,
)


_ADAPTED_MECHANISMS = {
    "perception_noise_sigma",
    "memory_capacity_k",
    "memory_retention_lambda",
}


def _parse_override(text: str) -> tuple[str, Any]:
    if "=" not in text:
        raise ValueError("override must have the form cognitive_bounds.NAME=VALUE")
    key, raw_value = text.split("=", 1)
    prefix = "cognitive_bounds."
    if not key.startswith(prefix):
        raise ValueError("only cognitive_bounds mechanism overrides are supported")
    name = key[len(prefix) :]
    if name not in _ADAPTED_MECHANISMS:
        raise ValueError(
            f"unsupported mechanism override {name!r}; expected one of "
            f"{sorted(_ADAPTED_MECHANISMS)}"
        )
    return name, yaml.safe_load(raw_value)


def _apply_overrides(
    cfg: ExperimentConfig,
    override_texts: list[str],
) -> tuple[ExperimentConfig, dict[str, Any]]:
    values: dict[str, Any] = {}
    for text in override_texts:
        name, value = _parse_override(text)
        if name in values:
            raise ValueError(f"mechanism {name!r} was overridden more than once")
        values[name] = value
    if not values:
        return cfg, {}
    cognitive_bounds = replace(cfg.cognitive_bounds, **values)
    return replace(cfg, cognitive_bounds=cognitive_bounds), {
        f"cognitive_bounds.{name}": value for name, value in values.items()
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--total-timesteps", type=int)
    parser.add_argument(
        "--seed",
        type=int,
        help="Override training.seed without changing the source YAML.",
    )
    parser.add_argument(
        "--exact-solver-gate",
        type=Path,
        default=DEFAULT_EXACT_SOLVER_GATE_PATH,
        help=(
            "Gate JSON required for v2_ideal training; ignored for v1. "
            "The default is artifacts/ideal_reference/exact_solver/gate.json."
        ),
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="cognitive_bounds.NAME=VALUE",
        help=(
            "Explicit cognitive override used by generated adapted-policy tasks; "
            "may be repeated."
        ),
    )
    return parser.parse_args(argv)


def _training_curve_summary(curve: list[dict[str, Any]]) -> dict[str, Any]:
    points = [
        {
            "timesteps": int(point["timesteps"]),
            "ep_rew_mean": float(point["ep_rew_mean"]),
        }
        for point in curve
        if point.get("ep_rew_mean") is not None
    ]
    values = [point["ep_rew_mean"] for point in points]
    has_nan = any(math.isnan(value) for value in values)
    has_non_finite = any(not math.isfinite(value) for value in values)
    return {
        "point_count": len(points),
        "first": points[0] if points else None,
        "middle": points[len(points) // 2] if points else None,
        "last": points[-1] if points else None,
        "monotonic_nonincreasing": bool(points) and all(
            later <= earlier for earlier, later in zip(values, values[1:])
        ),
        "has_nan": has_nan,
        "has_non_finite": has_non_finite,
    }


def _all_skip(episode_logs: list[dict[str, Any]]) -> bool:
    summaries = [log["summary"] for log in episode_logs]
    skip_count = sum(int(summary["skip_count"]) for summary in summaries)
    read_count = sum(int(summary["read_count"]) for summary in summaries)
    regression_count = sum(
        int(summary["regression_count"]) for summary in summaries
    )
    return skip_count > 0 and read_count == 0 and regression_count == 0


def _refuse_cross_seed_overwrite(out_dir: Path, seed: int) -> None:
    manifest_path = out_dir / "run_manifest.json"
    if not manifest_path.is_file():
        return
    try:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"refusing to overwrite unreadable existing run manifest: {manifest_path}"
        ) from exc
    existing_seed = existing.get("seed")
    if existing_seed != seed:
        raise RuntimeError(
            "refusing to overwrite artifacts from a different seed: "
            f"{manifest_path} records seed={existing_seed!r}, requested seed={seed}"
        )


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg = load_config(args.config)
    cfg, config_overrides = _apply_overrides(cfg, args.override)
    if args.seed is not None:
        cfg = replace(cfg, training=replace(cfg.training, seed=args.seed))

    gate_record: dict[str, Any] | None = None
    if cfg.environment_semantics_version == "v2_ideal":
        try:
            gate_record = exact_solver_gate_record(
                args.exact_solver_gate,
                require_pass=True,
            )
        except ExactSolverGateError as exc:
            print(f"TRAINING REFUSED: {exc}", file=sys.stderr)
            return 2
    target = (
        cfg.training.total_timesteps
        if args.total_timesteps is None
        else args.total_timesteps
    )
    if not 1 <= target <= MAX_TOTAL_TIMESTEPS:
        raise ValueError(
            f"total_timesteps must be in [1, {MAX_TOTAL_TIMESTEPS}] for this phase"
        )
    if target != cfg.training.total_timesteps:
        cfg = replace(
            cfg,
            training=replace(cfg.training, total_timesteps=target),
        )

    out_dir = args.out or Path("artifacts") / "training" / args.config.stem
    _refuse_cross_seed_overwrite(out_dir, cfg.training.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = out_dir / "model.zip"

    result = train_ppo(cfg, verbose=1)
    try:
        result.model.save(checkpoint)
        reloaded_model = load_ppo_model(cfg, checkpoint)
        evaluation_env = SentenceResourceRationalEnv(cfg, split="train")
        try:
            episode_logs = rollout(
                evaluation_env,
                reloaded_model,
                num_episodes=5,
                seed=cfg.training.seed,
            )
        finally:
            evaluation_env.close()
        metrics = compute_behavior_metrics(episode_logs)
        metrics.update(
            {
                "run_type": "ppo_training",
                "algorithm": cfg.training.algorithm,
                "environment_semantics_version": (
                    cfg.environment_semantics_version
                ),
                "all_skip": _all_skip(episode_logs),
                "training_curve": result.training_curve,
                "training_curve_summary": _training_curve_summary(
                    result.training_curve
                ),
                "checkpoint_reload": {
                    "passed": len(episode_logs) >= 5
                    and all(
                        bool(log["terminated"] or log["truncated"])
                        for log in episode_logs
                    ),
                    "algorithm": cfg.training.algorithm,
                    "episodes_completed": len(episode_logs),
                },
                "training": {
                    "requested_total_timesteps": result.requested_total_timesteps,
                    "actual_total_timesteps": result.actual_total_timesteps,
                    "rollout_size": result.rollout_size,
                    "partial_rollout_discarded": result.partial_rollout_discarded,
                    "environment_step_count": result.training_environment_steps,
                    "invalid_action_count": result.training_invalid_action_count,
                    "invalid_action_rate": result.training_invalid_action_rate,
                    "curve_definition": (
                        "One entry per completed PPO rollout; ep_rew_mean is the "
                        "mean Monitor episode return in SB3's rolling episode buffer."
                    ),
                },
            }
        )
        write_run_artifacts(
            out_dir,
            cfg,
            metrics,
            episode_logs,
            {
                "checkpoint": checkpoint,
                "run_type": "train",
                "split": "train",
                "config_source": str(args.config.resolve()),
                "config_overrides": config_overrides,
                "actual_total_timesteps": result.actual_total_timesteps,
                "exact_solver_gate": gate_record,
            },
        )
    finally:
        result.close()

    print(
        json.dumps(
            {
                "out_dir": str(out_dir.resolve()),
                "checkpoint": str(checkpoint.resolve()),
                "requested_total_timesteps": target,
                "actual_total_timesteps": result.actual_total_timesteps,
                "completed_rollouts": len(result.training_curve),
                "algorithm": cfg.training.algorithm,
                "training_invalid_action_rate": (
                    result.training_invalid_action_rate
                ),
                "evaluation_invalid_action_rate": metrics[
                    "invalid_action_rate"
                ]["value"],
                "all_skip": metrics["all_skip"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
