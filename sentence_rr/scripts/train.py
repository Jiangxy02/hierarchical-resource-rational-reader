"""Train a sentence-resource-rational PPO policy on the train split only."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
from typing import Any

import yaml

from sentence_rr.configs.schema import ExperimentConfig, load_config
from sentence_rr.envs.sentence_rr_env import SentenceResourceRationalEnv
from sentence_rr.evaluation.metrics import compute_behavior_metrics
from sentence_rr.evaluation.rollout import rollout
from sentence_rr.evaluation.run_io import write_run_artifacts
from sentence_rr.training.train_ppo import MAX_TOTAL_TIMESTEPS, train_ppo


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


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--total-timesteps", type=int)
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
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    cfg = load_config(args.config)
    cfg, config_overrides = _apply_overrides(cfg, args.override)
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
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = out_dir / "model.zip"

    result = train_ppo(cfg, verbose=1)
    try:
        result.model.save(checkpoint)
        evaluation_env = SentenceResourceRationalEnv(cfg, split="train")
        try:
            episode_logs = rollout(
                evaluation_env,
                result.model,
                num_episodes=5,
                seed=cfg.training.seed,
            )
        finally:
            evaluation_env.close()
        metrics = compute_behavior_metrics(episode_logs)
        metrics.update(
            {
                "run_type": "ppo_training",
                "training_curve": result.training_curve,
                "training": {
                    "requested_total_timesteps": result.requested_total_timesteps,
                    "actual_total_timesteps": result.actual_total_timesteps,
                    "rollout_size": result.rollout_size,
                    "partial_rollout_discarded": result.partial_rollout_discarded,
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
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
