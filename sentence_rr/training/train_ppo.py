"""Versioned PPO construction and training for the sentence environment."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from sb3_contrib import MaskablePPO
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.utils import safe_mean
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv

from sentence_rr.configs.schema import ExperimentConfig
from sentence_rr.envs.sentence_rr_env import SentenceResourceRationalEnv


MAX_TOTAL_TIMESTEPS = 300_000

PolicyModel = PPO | MaskablePPO


class RolloutCurveCallback(BaseCallback):
    """Record SB3's rolling episode means once per completed PPO rollout.

    SB3 treats ``total_timesteps`` as a lower bound and ordinarily finishes the
    current rollout.  When a requested limit is not a multiple of
    ``n_steps * num_envs``, this callback stops exactly at the requested vector
    step boundary.  The final partial rollout is intentionally not optimized.
    This is especially useful for the bounded 2048-step connectivity probe.
    """

    def __init__(self, *, timestep_limit: int, rollout_size: int) -> None:
        super().__init__(verbose=0)
        self.timestep_limit = timestep_limit
        self.rollout_size = rollout_size
        self.stop_on_partial = timestep_limit % rollout_size != 0
        self.history: list[dict[str, Any]] = []
        self.environment_steps = 0
        self.invalid_actions = 0

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", ())
        for info in infos:
            if not isinstance(info, dict) or "action_valid" not in info:
                continue
            self.environment_steps += 1
            self.invalid_actions += int(not bool(info["action_valid"]))
        if self.stop_on_partial and self.num_timesteps >= self.timestep_limit:
            return False
        return True

    def _on_rollout_end(self) -> None:
        episode_infos = list(self.model.ep_info_buffer)
        rewards = [float(item["r"]) for item in episode_infos if "r" in item]
        lengths = [float(item["l"]) for item in episode_infos if "l" in item]
        self.history.append(
            {
                "timesteps": int(self.num_timesteps),
                "ep_rew_mean": float(safe_mean(rewards)) if rewards else None,
                "ep_len_mean": float(safe_mean(lengths)) if lengths else None,
                "episodes_in_rolling_buffer": len(episode_infos),
                "invalid_action_count": self.invalid_actions,
                "environment_step_count": self.environment_steps,
                "invalid_action_rate": (
                    self.invalid_actions / self.environment_steps
                    if self.environment_steps
                    else 0.0
                ),
            }
        )


@dataclass
class PPOTrainingResult:
    """The trained model and exact accounting needed by the CLI manifest."""

    model: PolicyModel
    training_curve: list[dict[str, Any]]
    requested_total_timesteps: int
    actual_total_timesteps: int
    rollout_size: int
    partial_rollout_discarded: bool
    training_environment_steps: int
    training_invalid_action_count: int
    training_invalid_action_rate: float

    def close(self) -> None:
        environment = self.model.get_env()
        if environment is not None:
            environment.close()


def build_training_env(cfg: ExperimentConfig) -> VecEnv:
    """Build the configured train-only vector environment."""

    if not isinstance(cfg, ExperimentConfig):
        raise TypeError("cfg must be an ExperimentConfig")
    vector_class = DummyVecEnv if cfg.training.num_envs == 1 else SubprocVecEnv
    factory = partial(SentenceResourceRationalEnv, config=cfg, split="train")
    return make_vec_env(
        factory,
        n_envs=cfg.training.num_envs,
        seed=cfg.training.seed,
        vec_env_cls=vector_class,
    )


def build_ppo_model(
    cfg: ExperimentConfig,
    vec_env: VecEnv,
    *,
    verbose: int = 1,
) -> PolicyModel:
    """Build the configured untrained version-selected PPO policy.

    ``policy`` and ``net_arch`` are explicit RL training hyperparameters.  They
    describe the optimizer's artificial network and must never be used as human
    cognitive-mechanism explanations or inference targets.
    """

    if not isinstance(cfg, ExperimentConfig):
        raise TypeError("cfg must be an ExperimentConfig")
    if cfg.training.policy != "MlpPolicy":
        raise ValueError("training.policy must be 'MlpPolicy'")
    common_kwargs = {
        "policy_kwargs": {"net_arch": list(cfg.training.net_arch)},
        "learning_rate": cfg.training.learning_rate,
        "gamma": cfg.training.gamma,
        "n_steps": cfg.training.n_steps,
        "batch_size": cfg.training.batch_size,
        "n_epochs": cfg.training.n_epochs,
        "ent_coef": cfg.training.ent_coef,
        "seed": cfg.training.seed,
        "device": cfg.training.device,
        "verbose": verbose,
    }
    if cfg.environment_semantics_version == "v1":
        # Keep the literal after strict validation so the v1 source-tree audit
        # continues to see the same frozen base-PPO construction.
        return PPO("MlpPolicy", vec_env, **common_kwargs)
    if cfg.environment_semantics_version == "v2_ideal":
        return MaskablePPO("MlpPolicy", vec_env, **common_kwargs)
    raise ValueError(
        "unsupported environment_semantics_version for training: "
        f"{cfg.environment_semantics_version!r}"
    )


def load_ppo_model(
    cfg: ExperimentConfig,
    checkpoint: str | Path,
    *,
    device: str | None = None,
) -> PolicyModel:
    """Reload a checkpoint with the algorithm selected by environment semantics."""

    if not isinstance(cfg, ExperimentConfig):
        raise TypeError("cfg must be an ExperimentConfig")
    resolved_device = cfg.training.device if device is None else device
    if cfg.environment_semantics_version == "v1":
        return PPO.load(checkpoint, device=resolved_device)
    if cfg.environment_semantics_version == "v2_ideal":
        return MaskablePPO.load(checkpoint, device=resolved_device)
    raise ValueError(
        "unsupported environment_semantics_version for checkpoint loading: "
        f"{cfg.environment_semantics_version!r}"
    )


def _validate_timestep_limit(total_timesteps: int, num_envs: int) -> None:
    if isinstance(total_timesteps, bool) or not isinstance(total_timesteps, int):
        raise ValueError("total_timesteps must be an integer")
    if not 1 <= total_timesteps <= MAX_TOTAL_TIMESTEPS:
        raise ValueError(
            f"total_timesteps must be in [1, {MAX_TOTAL_TIMESTEPS}] for this phase"
        )
    if total_timesteps % num_envs != 0:
        raise ValueError(
            "total_timesteps must be divisible by training.num_envs so the "
            "hard timestep cap is not exceeded"
        )


def train_ppo(
    cfg: ExperimentConfig,
    *,
    total_timesteps: int | None = None,
    verbose: int = 1,
) -> PPOTrainingResult:
    """Train PPO using every optimizer setting from ``cfg.training``.

    ``total_timesteps`` is the sole supported programmatic training override.
    All other PPO hyperparameters are read directly from ``TrainingConfig``.
    """

    if not isinstance(cfg, ExperimentConfig):
        raise TypeError("cfg must be an ExperimentConfig")
    target = (
        cfg.training.total_timesteps
        if total_timesteps is None
        else total_timesteps
    )
    _validate_timestep_limit(target, cfg.training.num_envs)
    rollout_size = cfg.training.n_steps * cfg.training.num_envs
    if rollout_size <= 1:
        raise ValueError("training.n_steps * training.num_envs must be greater than 1")
    if cfg.training.batch_size > rollout_size:
        raise ValueError(
            "training.batch_size cannot exceed n_steps * num_envs "
            f"({cfg.training.batch_size} > {rollout_size})"
        )

    vec_env = build_training_env(cfg)
    try:
        model = build_ppo_model(cfg, vec_env, verbose=verbose)
        callback = RolloutCurveCallback(
            timestep_limit=target,
            rollout_size=rollout_size,
        )
        model.learn(
            total_timesteps=target,
            callback=callback,
            reset_num_timesteps=True,
            progress_bar=False,
        )
    except BaseException:
        vec_env.close()
        raise

    return PPOTrainingResult(
        model=model,
        training_curve=callback.history,
        requested_total_timesteps=target,
        actual_total_timesteps=int(model.num_timesteps),
        rollout_size=rollout_size,
        partial_rollout_discarded=(target % rollout_size != 0),
        training_environment_steps=callback.environment_steps,
        training_invalid_action_count=callback.invalid_actions,
        training_invalid_action_rate=(
            callback.invalid_actions / callback.environment_steps
            if callback.environment_steps
            else 0.0
        ),
    )
