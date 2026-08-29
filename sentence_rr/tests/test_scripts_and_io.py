from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
import math
from pathlib import Path

import pytest
from stable_baselines3 import PPO

from sentence_rr.configs.schema import load_config
from sentence_rr.envs.sentence_rr_env import SentenceResourceRationalEnv
from sentence_rr.evaluation.metrics import (
    BEHAVIOR_METRIC_NAMES,
    compute_behavior_metrics,
)
from sentence_rr.evaluation.rollout import rollout
from sentence_rr.evaluation.run_io import write_run_artifacts
from sentence_rr.training.train_ppo import train_ppo


CONFIG_PATH = (
    Path(__file__).resolve().parents[1] / "configs" / "mechanism_v1_smoke.yaml"
)


@pytest.fixture(scope="module")
def tiny_checkpoint_bundle(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    root = tmp_path_factory.mktemp("scripts-and-io")
    cfg = load_config(CONFIG_PATH)
    cfg = replace(
        cfg,
        training=replace(
            cfg.training,
            n_steps=16,
            batch_size=16,
            total_timesteps=32,
            num_envs=1,
            n_epochs=1,
            device="cpu",
        ),
    )
    result = train_ppo(cfg, verbose=0)
    checkpoint = root / "model.zip"
    try:
        result.model.save(checkpoint)
    finally:
        result.close()

    reloaded = PPO.load(checkpoint, device="cpu")
    env = SentenceResourceRationalEnv(cfg, split="train")
    try:
        episode_logs = rollout(env, reloaded, num_episodes=5, seed=cfg.training.seed)
    finally:
        env.close()
    metrics = compute_behavior_metrics(episode_logs)
    output = root / "artifacts"
    paths = write_run_artifacts(
        output,
        cfg,
        metrics,
        episode_logs,
        {
            "checkpoint": checkpoint,
            "run_type": "pytest_tiny_checkpoint",
            "split": "train",
            "command_line": "pytest sentence_rr/tests/test_scripts_and_io.py -v",
            "timestamp": "2026-08-28T00:00:00+08:00",
        },
    )
    return {
        "cfg": cfg,
        "checkpoint": checkpoint,
        "episode_logs": episode_logs,
        "metrics": metrics,
        "paths": paths,
    }


def test_run_manifest_has_complete_provenance(
    tiny_checkpoint_bundle: dict[str, object],
) -> None:
    paths = tiny_checkpoint_bundle["paths"]
    manifest = json.loads(paths["run_manifest"].read_text(encoding="utf-8"))
    required = {
        "seed",
        "checkpoint",
        "environment_semantics_version",
        "env_version",
        "observation_schema_version",
        "preview_quality_source",
        "split_manifest_path",
        "split_manifest_sha256",
        "library_versions",
        "git_commit",
        "command_line",
        "timestamp",
    }
    assert required <= manifest.keys()
    assert {"python", "numpy", "torch", "gymnasium", "sb3"} <= manifest[
        "library_versions"
    ].keys()
    split_manifest = Path(manifest["split_manifest_path"])
    assert split_manifest.is_file()
    assert sha256(split_manifest.read_bytes()).hexdigest() == manifest[
        "split_manifest_sha256"
    ]
    assert Path(manifest["checkpoint"]).is_file()
    assert manifest["git_commit"]
    assert manifest["environment_semantics_version"] == "v1"
    assert manifest["preview_quality_source"] == "legacy_bidirectional_q"


def test_resolved_config_can_be_reloaded_exactly(
    tiny_checkpoint_bundle: dict[str, object],
) -> None:
    paths = tiny_checkpoint_bundle["paths"]
    assert load_config(paths["resolved_config"]) == tiny_checkpoint_bundle["cfg"]


def test_saved_checkpoint_reloads_and_completes_at_least_five_episodes(
    tiny_checkpoint_bundle: dict[str, object],
) -> None:
    checkpoint = tiny_checkpoint_bundle["checkpoint"]
    assert tiny_checkpoint_bundle["cfg"].environment_semantics_version == "v1"
    reloaded = PPO.load(checkpoint, device="cpu")
    assert reloaded.observation_space.shape == (9,)
    assert reloaded.action_space.n == 4
    episode_logs = tiny_checkpoint_bundle["episode_logs"]
    assert len(episode_logs) >= 5
    assert all(log["terminated"] or log["truncated"] for log in episode_logs)
    paths = tiny_checkpoint_bundle["paths"]
    assert len(paths["episode_logs"].read_text(encoding="utf-8").splitlines()) >= 5


def test_behavior_metrics_have_definitions_and_reasonable_ranges(
    tiny_checkpoint_bundle: dict[str, object],
) -> None:
    metrics = tiny_checkpoint_bundle["metrics"]
    assert tiny_checkpoint_bundle["cfg"].environment_semantics_version == "v1"
    assert set(BEHAVIOR_METRIC_NAMES) <= metrics.keys()
    for name in BEHAVIOR_METRIC_NAMES:
        record = metrics[name]
        assert record["definition"]
        assert math.isfinite(record["value"])
        assert record["denominator"] >= 0
        if record["denominator"] == 0:
            assert record["value"] == 0.0

    for name in (
        "mean_episode_steps",
        "stop_position",
        "frontier_coverage",
        "cursor_position",
        "information_coverage",
        "comprehension_score",
        "coverage",
        "terminal_comprehension",
        "episode_return",
    ):
        assert metrics[name]["denominator"] > 0

    for name in (
        "skip_rate",
        "regression_rate",
        "stop_position",
        "frontier_coverage",
        "cursor_position",
        "information_coverage",
        "comprehension_score",
        "coverage",
        "terminal_comprehension",
        "skip_on_no_preview_rate",
        "invalid_action_rate",
        "truncation_rate",
    ):
        assert 0.0 <= metrics[name]["value"] <= 1.0
    assert metrics["mean_episode_steps"]["value"] >= 1.0

    paths = tiny_checkpoint_bundle["paths"]
    stored_metrics = json.loads(paths["metrics"].read_text(encoding="utf-8"))
    assert set(BEHAVIOR_METRIC_NAMES) <= stored_metrics.keys()
