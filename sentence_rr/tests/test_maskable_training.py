from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.utils import get_action_masks
from stable_baselines3.common.vec_env import SubprocVecEnv

from sentence_rr.configs.schema import ExperimentConfig, load_config
from sentence_rr.envs.sentence_rr_env import SentenceResourceRationalEnv
from sentence_rr.evaluation.metrics import compute_behavior_metrics
from sentence_rr.evaluation.rollout import rollout
from sentence_rr.evaluation.run_io import (
    DEFAULT_EXACT_SOLVER_GATE_PATH,
    write_run_artifacts,
)
from sentence_rr.scripts.train import _refuse_cross_seed_overwrite
from sentence_rr.training.train_ppo import load_ppo_model, train_ppo


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = (
    Path(__file__).resolve().parents[1]
    / "configs"
    / "ideal_accuracy_sanity.yaml"
)


def _tiny_v2_config(*, seed: int = 42, num_envs: int = 2) -> ExperimentConfig:
    config = load_config(CONFIG_PATH)
    return replace(
        config,
        training=replace(
            config.training,
            n_steps=16,
            batch_size=16,
            total_timesteps=64,
            seed=seed,
            device="cpu",
            num_envs=num_envs,
            n_epochs=1,
        ),
        data={
            **config.data,
            "dataset_source": "micro",
            "micro_task_name": "single_word_no_preview",
        },
    )


@pytest.fixture(scope="module")
def tiny_maskable_checkpoint(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, object]:
    config = _tiny_v2_config()
    result = train_ppo(config, verbose=0)
    checkpoint = tmp_path_factory.mktemp("maskable-checkpoint") / "model.zip"
    try:
        vec_env = result.model.get_env()
        assert vec_env is not None
        masks = get_action_masks(vec_env)
        result.model.save(checkpoint)
        captured = {
            "config": config,
            "checkpoint": checkpoint,
            "model_type": type(result.model),
            "vec_env_type": type(vec_env),
            "masks": masks.copy(),
            "model_gamma": float(result.model.gamma),
            "actual_total_timesteps": result.actual_total_timesteps,
            "training_environment_steps": result.training_environment_steps,
            "training_invalid_action_count": result.training_invalid_action_count,
            "training_invalid_action_rate": result.training_invalid_action_rate,
        }
    finally:
        result.close()
    return captured


def test_invalid_action_rate_is_zero_under_mask(
    tiny_maskable_checkpoint: dict[str, object],
) -> None:
    """T7a test 14: subprocess masks reach MaskablePPO and block invalid actions."""

    assert tiny_maskable_checkpoint["model_type"] is MaskablePPO
    assert tiny_maskable_checkpoint["vec_env_type"] is SubprocVecEnv
    masks = np.asarray(tiny_maskable_checkpoint["masks"])
    assert masks.shape == (2, 4)
    assert masks.dtype == np.bool_
    assert np.all(np.any(masks, axis=1))
    assert tiny_maskable_checkpoint["training_environment_steps"] == 64
    assert tiny_maskable_checkpoint["training_invalid_action_count"] == 0
    assert tiny_maskable_checkpoint["training_invalid_action_rate"] == 0.0


def test_sanity_gamma_one_is_used_by_training(
    tiny_maskable_checkpoint: dict[str, object],
) -> None:
    """T7a test 10: gamma=1 reaches a model that actually trained."""

    config = tiny_maskable_checkpoint["config"]
    assert isinstance(config, ExperimentConfig)
    assert config.training.gamma == 1.0
    assert tiny_maskable_checkpoint["model_gamma"] == config.training.gamma
    assert tiny_maskable_checkpoint["actual_total_timesteps"] == 64
    assert tiny_maskable_checkpoint["training_environment_steps"] == 64


def test_maskable_checkpoint_reload(
    tiny_maskable_checkpoint: dict[str, object],
) -> None:
    """T7a test 17: the selected class reloads and completes five masked episodes."""

    config = tiny_maskable_checkpoint["config"]
    checkpoint = tiny_maskable_checkpoint["checkpoint"]
    assert isinstance(config, ExperimentConfig)
    model = load_ppo_model(config, checkpoint, device="cpu")
    assert isinstance(model, MaskablePPO)
    env = SentenceResourceRationalEnv(config, split="train")
    try:
        logs = rollout(env, model, num_episodes=5, seed=config.training.seed)
    finally:
        env.close()
    metrics = compute_behavior_metrics(logs)

    assert len(logs) == 5
    assert all(log["terminated"] or log["truncated"] for log in logs)
    assert metrics["invalid_action_rate"]["value"] == 0.0


def test_three_seed_artifacts_do_not_overwrite(
    tiny_maskable_checkpoint: dict[str, object],
    tmp_path: Path,
) -> None:
    """T7a test 18: seed bundles have distinct paths and cross-seed overwrite fails."""

    base_config = tiny_maskable_checkpoint["config"]
    checkpoint = tiny_maskable_checkpoint["checkpoint"]
    assert isinstance(base_config, ExperimentConfig)
    model = load_ppo_model(base_config, checkpoint, device="cpu")
    env = SentenceResourceRationalEnv(base_config, split="train")
    try:
        logs = rollout(env, model, num_episodes=1, seed=base_config.training.seed)
    finally:
        env.close()
    metrics = compute_behavior_metrics(logs)

    manifests: list[Path] = []
    for seed in (42, 43, 44):
        config = replace(
            base_config,
            training=replace(base_config.training, seed=seed),
        )
        output = tmp_path / f"seed_{seed}" / "ideal_accuracy"
        paths = write_run_artifacts(
            output,
            config,
            metrics,
            logs,
            {
                "checkpoint": checkpoint,
                "run_type": "pytest_seed_isolation",
                "command_line": "pytest test_three_seed_artifacts_do_not_overwrite",
                "timestamp": "2026-08-29T00:00:00+08:00",
            },
        )
        manifests.append(paths["run_manifest"])

    assert len({path.resolve() for path in manifests}) == 3
    assert [
        json.loads(path.read_text(encoding="utf-8"))["seed"]
        for path in manifests
    ] == [42, 43, 44]
    for path in manifests:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["algorithm"] == "MaskablePPO"
        assert manifest["environment_semantics_version"] == "v2_ideal"
        assert manifest["exact_solver_gate"]["pass"] is True
        assert len(manifest["exact_solver_gate"]["sha256"]) == 64
    with pytest.raises(RuntimeError, match="different seed"):
        _refuse_cross_seed_overwrite(manifests[0].parent, 43)


def test_train_refuses_when_gate_fails(tmp_path: Path) -> None:
    """A false copied gate rejects v2 before creating an output directory."""

    real_gate_hash_before = sha256(
        DEFAULT_EXACT_SOLVER_GATE_PATH.read_bytes()
    ).hexdigest()
    false_gate = tmp_path / "gate_false.json"
    false_gate.write_text(
        json.dumps({"pass": False, "reason": "pytest forced gate failure"}) + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "must_not_be_created"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "sentence_rr.scripts.train",
            "--config",
            str(CONFIG_PATH),
            "--out",
            str(output),
            "--total-timesteps",
            "8",
            "--seed",
            "42",
            "--exact-solver-gate",
            str(false_gate),
        ],
        cwd=REPOSITORY_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode != 0
    assert "TRAINING REFUSED" in completed.stderr
    assert "expected pass=true" in completed.stderr
    assert "pytest forced gate failure" in completed.stderr
    assert not output.exists()
    assert sha256(DEFAULT_EXACT_SOLVER_GATE_PATH.read_bytes()).hexdigest() == (
        real_gate_hash_before
    )
