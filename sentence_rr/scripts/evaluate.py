"""Load an SB3 checkpoint and evaluate it on one declared data split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sentence_rr.configs.schema import load_config
from sentence_rr.envs.sentence_rr_env import SentenceResourceRationalEnv
from sentence_rr.evaluation.metrics import compute_behavior_metrics
from sentence_rr.evaluation.rollout import rollout
from sentence_rr.evaluation.run_io import write_run_artifacts
from sentence_rr.training.train_ppo import load_ppo_model


VALID_SPLITS = ("train", "validation", "test")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--split", required=True, choices=VALID_SPLITS)
    parser.add_argument("--episodes", type=int, default=60)
    parser.add_argument("--out", type=Path)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.episodes < 1:
        raise ValueError("episodes must be >= 1")
    cfg = load_config(args.config)
    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {checkpoint}")
    model = load_ppo_model(cfg, checkpoint)
    env = SentenceResourceRationalEnv(cfg, split=args.split)
    try:
        episode_logs = rollout(
            env,
            model,
            num_episodes=args.episodes,
            seed=cfg.training.seed,
        )
    finally:
        env.close()
    metrics = compute_behavior_metrics(episode_logs)
    metrics.update({"run_type": "checkpoint_evaluation", "split": args.split})

    out_dir = (
        args.out
        or Path("artifacts") / "evaluation" / args.config.stem / args.split
    )
    write_run_artifacts(
        out_dir,
        cfg,
        metrics,
        episode_logs,
        {
            "checkpoint": checkpoint,
            "run_type": "evaluate",
            "split": args.split,
            "episodes": args.episodes,
            "config_source": str(args.config.resolve()),
            "deterministic_policy": True,
        },
    )
    print(
        json.dumps(
            {
                "out_dir": str(out_dir.resolve()),
                "checkpoint": str(checkpoint),
                "split": args.split,
                "episodes": args.episodes,
                "metrics": {
                    name: details["value"]
                    for name, details in metrics.items()
                    if isinstance(details, dict) and "value" in details
                },
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
