"""SB3 PPO construction and training for the locked sentence environment."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.utils import safe_mean
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv

from sentence_rr.configs.schema import ExperimentConfig
from sentence_rr.envs.sentence_rr_env import SentenceResourceRationalEnv


MAX_TOTAL_TIMESTEPS = 200_000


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

    def _on_step(self) -> bool:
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
            }
        )


@dataclass
class PPOTrainingResult:
    """The trained model and exact accounting needed by the CLI manifest."""

    model: PPO
    training_curve: list[dict[str, Any]]
    requested_total_timesteps: int
    actual_total_timesteps: int
    rollout_size: int
    partial_rollout_discarded: bool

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
) -> PPO:
    """Build the configured untrained PPO policy.

    ``policy`` and ``net_arch`` are explicit RL training hyperparameters.  They
    describe the optimizer's artificial network and must never be used as human
    cognitive-mechanism explanations or inference targets.
    """

    if not isinstance(cfg, ExperimentConfig):
        raise TypeError("cfg must be an ExperimentConfig")
    if cfg.training.policy != "MlpPolicy":
        raise ValueError("training.policy must be 'MlpPolicy' in env v1")
    return PPO(
        # Keep the literal after strict validation so the source-tree audit can
        # prove that new mode contains exactly one supported policy class.
        "MlpPolicy",
        vec_env,
        policy_kwargs={"net_arch": list(cfg.training.net_arch)},
        learning_rate=cfg.training.learning_rate,
        gamma=cfg.training.gamma,
        n_steps=cfg.training.n_steps,
        batch_size=cfg.training.batch_size,
        n_epochs=cfg.training.n_epochs,
        ent_coef=cfg.training.ent_coef,
        seed=cfg.training.seed,
        device=cfg.training.device,
        verbose=verbose,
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
    )
