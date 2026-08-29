"""Run the frozen legacy sentence-reading policy without changing its environment."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import shlex
import subprocess
import sys
from typing import Any, Sequence

import gymnasium
import matplotlib
import numpy as np
import pandas as pd
import scipy
import stable_baselines3
import statsmodels
import torch
import yaml

from sentence_rr.legacy.analysis import analyze_word_level
from sentence_rr.legacy.checkpoint_loader import load_legacy_ppo


WT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = WT_ROOT / "step5/modules/rl_envs/sentence_read_v0319"
DEFAULT_CHECKPOINT = (
    SOURCE_ROOT
    / "pretrained_rl_model_weights"
    / "0410_sentence_read_v0319_more_plausible_regression_mechanism_v9"
    / "rl_model_150000000_steps.zip"
)
DEFAULT_OUTPUT = WT_ROOT / "artifacts/legacy_reproduction"
LEGACY_ACTION_NAMES = {0: "REGRESS", 1: "READ", 2: "SKIP", 3: "STOP"}
ACCEPTED_LEGACY_MODES = {"grid_test", "test", "debug"}
ENV_VERSION = "legacy-sentence-read-v0319"
OBSERVATION_SCHEMA_VERSION = "legacy-stateful-observation-v0319-7d"


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--w_regression_cost", type=float, default=0.8)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--deterministic", action="store_true", default=False)
    args = parser.parse_args(argv)
    if args.episodes <= 0:
        parser.error("--episodes must be greater than zero")
    if not 0.0 <= args.w_regression_cost <= 1.0:
        parser.error("--w_regression_cost must be in [0, 1]")
    return args


def _seed_everything(seed: int) -> dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cuda_available = bool(torch.cuda.is_available())
    if cuda_available:
        torch.cuda.manual_seed_all(seed)
    return {
        "random.seed": {"seed": seed, "called": True},
        "numpy.random.seed": {"seed": seed, "called": True},
        "torch.manual_seed": {"seed": seed, "called": True},
        "torch.cuda.manual_seed_all": {
            "seed": seed,
            "called": cuda_available,
            "reason_if_not_called": None if cuda_available else "torch.cuda.is_available() is False",
        },
    }


def _apply_seed_after_checkpoint_load(
    model: Any, seed: int
) -> tuple[dict[str, Any], int | None]:
    """Apply the CLI seed after SB3 has restored the checkpoint configuration."""

    model_seed_original = getattr(model, "seed", None)
    if model_seed_original is not None:
        model_seed_original = int(model_seed_original)

    # PPO.load() runs _setup_model(), whose model.set_random_seed(model.seed)
    # restores the checkpoint seed.  Call the SB3 helper with the CLI seed so its
    # action space (and any attached VecEnv) agree with the runner, then make the
    # four explicit global calls last so these legacy stochastic paths all start
    # from the requested state:
    #   * SentencesManager.reset() samples sentences with module-global random;
    #   * SentenceReadingEnv._get_obs() adds noise with module-global np.random;
    #   * model.predict(deterministic=False) samples actions with the torch RNG.
    model_had_attached_env = getattr(model, "env", None) is not None
    model.set_random_seed(seed)
    model.seed = seed  # set_random_seed() seeds RNGs but does not update this attribute.
    seed_calls = _seed_everything(seed)
    seed_calls["model.set_random_seed"] = {
        "seed": seed,
        "called": True,
        "seeded_action_space": True,
        "seeded_attached_env": model_had_attached_env,
        "note": (
            "SB3 also reseeds Python, NumPy, and Torch; the explicit global calls "
            "above are deliberately applied afterward as the final RNG state"
        ),
    }
    return seed_calls, model_seed_original


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            default=_json_default,
        )
        + "\n",
        encoding="utf-8",
    )


def _runtime_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "stable_baselines3": stable_baselines3.__version__,
        "gymnasium": gymnasium.__version__,
        "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__,
        "scipy": scipy.__version__,
        "statsmodels": statsmodels.__version__,
        "pyyaml": importlib.metadata.version("PyYAML"),
        "cloudpickle": importlib.metadata.version("cloudpickle"),
    }


def _parse_checkpoint_system_info(raw: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for line in raw.splitlines():
        cleaned = line.removeprefix("- ")
        if ": " in cleaned:
            key, value = cleaned.split(": ", 1)
            parsed[key] = value
    return parsed


def _git_commit() -> str:
    completed = subprocess.run(
        ["git", "-C", str(WT_ROOT), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _episode_word_rows(episode_log: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for position, word in enumerate(episode_log["words"]):
        word_clean = str(word["word_clean"])
        rows.append(
            {
                "episode_id": int(episode_log["episode_id"]),
                "sentence_id": int(episode_log["sentence_id"]),
                "sentence_len": int(episode_log["sentence_len"]),
                "word_position": position,
                "word_id": int(word["word_id"]),
                "word": word["word"],
                "word_clean": word_clean,
                "length": len(word_clean),
                "legacy_reported_length": int(word["length"]),
                "frequency": float(word["frequency_per_million"]),
                "frequency_per_million": float(word["frequency_per_million"]),
                "log_frequency": float(word["log_frequency"]),
                "predictability": float(word["predictability"]),
                "logit_predictability": float(word["logit_predictability"]),
                "difficulty": float(word["difficulty"]),
                "is_first_pass_skip": bool(word["is_first_pass_skip"]),
                "is_regression_target": bool(word["is_regression_target"]),
            }
        )
    return rows


def _run_episode(
    model: Any,
    env: Any,
    *,
    episode_id: int,
    seed: int,
    w_regression_cost: float,
    deterministic: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    obs, _ = env.reset(
        seed=seed,
        episode_id=episode_id,
        params={"w_regression_cost": w_regression_cost},
    )
    episode_return = 0.0
    actions: list[int] = []
    terminated = False
    truncated = False

    while not (terminated or truncated):
        action_value, _ = model.predict(obs, deterministic=deterministic)
        action = int(np.asarray(action_value).item())
        if action not in LEGACY_ACTION_NAMES:
            raise RuntimeError(f"legacy policy produced invalid action {action}")
        actions.append(action)
        obs, reward, terminated, truncated, _ = env.step(action)
        episode_return += float(reward)

    episode_log = env.get_episode_log()
    word_rows = _episode_word_rows(episode_log)
    sentence_len = int(episode_log["sentence_len"])
    skipped_count = sum(row["is_first_pass_skip"] for row in word_rows)
    regression_target_count = sum(row["is_regression_target"] for row in word_rows)
    assigned_beliefs = sum(belief != -1 for belief in env._word_beliefs)
    coverage = assigned_beliefs / sentence_len
    stop_step = next(
        (index for index, action in enumerate(actions, start=1) if action == 3), None
    )
    stop_word_index = int(env._current_word_index) if stop_step is not None else None
    stop_position_fraction = (
        (stop_word_index + 1) / sentence_len if stop_word_index is not None else None
    )

    for word in episode_log["words"]:
        word["frequency"] = float(word["frequency_per_million"])
        word["analysis_length"] = len(str(word["word_clean"]))

    episode_log.update(
        {
            "w_regression_cost": float(w_regression_cost),
            "deterministic": bool(deterministic),
            "action_sequence": actions,
            "action_name_sequence": [LEGACY_ACTION_NAMES[action] for action in actions],
            "actions": [
                {
                    "step": index,
                    "legacy_action": action,
                    "action_name": LEGACY_ACTION_NAMES[action],
                }
                for index, action in enumerate(actions, start=1)
            ],
            "steps": len(actions),
            "episode_return": float(episode_return),
            "skip_rate": float(skipped_count / sentence_len),
            "regression_rate": float(regression_target_count / sentence_len),
            "skip_count": int(skipped_count),
            "regression_target_count": int(regression_target_count),
            "skip_action_count": int(actions.count(2)),
            "regression_action_count": int(actions.count(0)),
            "stop_step": stop_step,
            "stop_word_index": stop_word_index,
            "stop_position_fraction": stop_position_fraction,
            "sentence_coverage": float(coverage),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "termination_reason": (
                "stop" if stop_step is not None else "max_steps" if truncated else "environment"
            ),
        }
    )
    return episode_log, word_rows


def _aggregate_metrics(
    episode_logs: list[dict[str, Any]],
    word_level: pd.DataFrame,
    analysis_records: list[dict[str, Any]],
    load_report: dict[str, Any],
    deterministic: bool,
    w_regression_cost: float,
) -> dict[str, Any]:
    returns = np.asarray([episode["episode_return"] for episode in episode_logs])
    steps = np.asarray([episode["steps"] for episode in episode_logs])
    coverages = np.asarray([episode["sentence_coverage"] for episode in episode_logs])
    stopped = [episode for episode in episode_logs if episode["stop_step"] is not None]
    stop_steps = np.asarray([episode["stop_step"] for episode in stopped], dtype=float)
    stop_positions = np.asarray(
        [episode["stop_position_fraction"] for episode in stopped], dtype=float
    )
    total_words = len(word_level)
    skip_count = int(word_level["is_first_pass_skip"].sum())
    regression_count = int(word_level["is_regression_target"].sum())
    total_actions = int(steps.sum())
    action_counts = {
        name: int(
            sum(episode["action_sequence"].count(action) for episode in episode_logs)
        )
        for action, name in LEGACY_ACTION_NAMES.items()
    }

    return {
        "episodes": len(episode_logs),
        "seed": int(episode_logs[0].get("seed", 0)) if "seed" in episode_logs[0] else None,
        "w_regression_cost": float(w_regression_cost),
        "deterministic": bool(deterministic),
        "total_words": total_words,
        "total_actions": total_actions,
        "skip_count": skip_count,
        "regression_target_count": regression_count,
        "skip_rate": float(skip_count / total_words),
        "regression_rate": float(regression_count / total_words),
        "mean_episode_skip_rate": float(
            np.mean([episode["skip_rate"] for episode in episode_logs])
        ),
        "mean_episode_regression_rate": float(
            np.mean([episode["regression_rate"] for episode in episode_logs])
        ),
        "mean_episode_steps": float(np.mean(steps)),
        "min_episode_steps": int(np.min(steps)),
        "max_episode_steps": int(np.max(steps)),
        "stop_episode_count": len(stopped),
        "stop_episode_rate": float(len(stopped) / len(episode_logs)),
        "mean_stop_step": float(np.mean(stop_steps)) if len(stop_steps) else None,
        "mean_stop_position_fraction": (
            float(np.mean(stop_positions)) if len(stop_positions) else None
        ),
        "early_stop_count": sum(
            episode["stop_step"] is not None and episode["sentence_coverage"] < 1.0
            for episode in episode_logs
        ),
        "truncated_episode_count": sum(
            bool(episode["truncated"]) for episode in episode_logs
        ),
        "mean_sentence_coverage": float(np.mean(coverages)),
        "full_coverage_episode_rate": float(np.mean(coverages == 1.0)),
        "mean_episode_return": float(np.mean(returns)),
        "std_episode_return": float(np.std(returns)),
        "min_episode_return": float(np.min(returns)),
        "max_episode_return": float(np.max(returns)),
        "action_counts": action_counts,
        "action_rates": {
            name: float(count / total_actions) for name, count in action_counts.items()
        },
        "regression_stats": analysis_records,
        "checkpoint_verification": load_report,
    }


def run(args: argparse.Namespace, *, entrypoint: str) -> dict[str, Any]:
    output_dir = args.out.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    model, load_report = load_legacy_ppo(
        DEFAULT_CHECKPOINT, device="cpu", wt_root=WT_ROOT
    )
    seed_calls, checkpoint_model_seed = _apply_seed_after_checkpoint_load(
        model, args.seed
    )
    _write_json(output_dir / "load_report.json", load_report)

    # Import the real legacy environment only; no copied or altered environment is used.
    from step5.modules.rl_envs.sentence_read_v0319.SentenceReadingEnv import (
        SentenceReadingEnv,
    )

    env = SentenceReadingEnv()
    effective_mode = str(env._mode)
    if effective_mode not in ACCEPTED_LEGACY_MODES:
        raise RuntimeError(
            "legacy w_regression_cost would not be applied in the current rl.mode: "
            f"got {effective_mode!r}, expected one of {sorted(ACCEPTED_LEGACY_MODES)}; "
            f"refusing to modify {WT_ROOT / 'step5/config.yaml'}"
        )

    checkpoint_sha256 = _sha256(DEFAULT_CHECKPOINT)
    source_config_path = WT_ROOT / "step5/config.yaml"
    resolved_config = {
        "legacy_run": {
            "episodes": args.episodes,
            "seed": args.seed,
            "w_regression_cost": args.w_regression_cost,
            "deterministic": args.deterministic,
            "device": "cpu",
            "output_dir": str(output_dir),
        },
        "checkpoint": {
            "path": str(DEFAULT_CHECKPOINT.resolve()),
            "sha256": checkpoint_sha256,
        },
        "environment": {
            "class": (
                "step5.modules.rl_envs.sentence_read_v0319."
                "SentenceReadingEnv.SentenceReadingEnv"
            ),
            "env_version": ENV_VERSION,
            "observation_schema_version": OBSERVATION_SCHEMA_VERSION,
            "rl_mode": effective_mode,
        },
        "source_config": {
            "path": str(source_config_path.resolve()),
            "sha256": _sha256(source_config_path),
            "rl": {
                "mode": env._config["rl"]["mode"],
                "train": {
                    "checkpoints_folder_name": env._config["rl"]["train"][
                        "checkpoints_folder_name"
                    ]
                },
                "test": {
                    "loaded_model_name": env._config["rl"]["test"][
                        "loaded_model_name"
                    ],
                    "dataset_for_testing": env._config["rl"]["test"][
                        "dataset_for_testing"
                    ],
                },
            },
        },
    }
    (output_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(resolved_config, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    episode_logs: list[dict[str, Any]] = []
    word_rows: list[dict[str, Any]] = []
    try:
        for episode_id in range(1, args.episodes + 1):
            episode_log, episode_words = _run_episode(
                model,
                env,
                episode_id=episode_id,
                seed=args.seed,
                w_regression_cost=args.w_regression_cost,
                deterministic=args.deterministic,
            )
            episode_log["seed"] = args.seed
            episode_logs.append(episode_log)
            word_rows.extend(episode_words)
            if episode_id % max(1, args.episodes // 5) == 0 or episode_id == args.episodes:
                print(f"legacy episodes completed: {episode_id}/{args.episodes}")
    finally:
        env.close()

    with (output_dir / "episode_logs.jsonl").open("w", encoding="utf-8") as handle:
        for episode_log in episode_logs:
            handle.write(
                json.dumps(
                    episode_log,
                    ensure_ascii=False,
                    allow_nan=False,
                    default=_json_default,
                    separators=(",", ":"),
                )
                + "\n"
            )

    word_level = pd.DataFrame(word_rows)
    word_level.to_csv(
        output_dir / "word_level.csv",
        index=False,
        quoting=csv.QUOTE_MINIMAL,
    )
    analysis_records = analyze_word_level(word_level, output_dir)
    metrics = _aggregate_metrics(
        episode_logs,
        word_level,
        analysis_records,
        load_report,
        args.deterministic,
        args.w_regression_cost,
    )
    metrics["seed"] = args.seed
    _write_json(output_dir / "metrics.json", metrics)

    runtime_versions = _runtime_versions()
    checkpoint_versions = _parse_checkpoint_system_info(
        load_report["checkpoint_system_info"]
    )
    versions = {
        "runtime": runtime_versions,
        "checkpoint": {
            "stable_baselines3": load_report["checkpoint_sb3_version"],
            **checkpoint_versions,
        },
    }
    _write_json(output_dir / "versions.json", versions)

    manifest = {
        "created_at": datetime.now().astimezone().isoformat(),
        "entrypoint": entrypoint,
        "python_executable": sys.executable,
        "cwd": os.getcwd(),
        "argv": sys.argv,
        "reconstructed_command": " ".join(
            shlex.quote(part) for part in [sys.executable, "-m", entrypoint, *sys.argv[1:]]
        ),
        "seed": args.seed,
        "seed_applied_after_checkpoint_load": True,
        "model_seed_original": checkpoint_model_seed,
        "model_seed_effective": int(model.seed),
        "seed_calls": seed_calls,
        "checkpoint_path": str(DEFAULT_CHECKPOINT.resolve()),
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_sb3_version": load_report["checkpoint_sb3_version"],
        "load_path_used": load_report["load_path_used"],
        "env_version": ENV_VERSION,
        "env_class": (
            "step5.modules.rl_envs.sentence_read_v0319."
            "SentenceReadingEnv.SentenceReadingEnv"
        ),
        "observation_schema_version": OBSERVATION_SCHEMA_VERSION,
        "effective_rl_mode": effective_mode,
        "git_commit": _git_commit(),
        "library_versions": runtime_versions,
        "platform": platform.platform(),
    }
    _write_json(output_dir / "run_manifest.json", manifest)

    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "episodes": metrics["episodes"],
                "skip_rate": metrics["skip_rate"],
                "regression_rate": metrics["regression_rate"],
                "mean_episode_steps": metrics["mean_episode_steps"],
                "mean_sentence_coverage": metrics["mean_sentence_coverage"],
                "mean_episode_return": metrics["mean_episode_return"],
            },
            indent=2,
        )
    )
    return metrics


def main(
    argv: Sequence[str] | None = None,
    *,
    entrypoint: str = "sentence_rr.legacy.run_legacy",
) -> int:
    args = _parse_args(argv)
    run(args, entrypoint=entrypoint)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
