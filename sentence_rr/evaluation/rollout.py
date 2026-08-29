"""Policy rollout helpers shared by evaluation and sensitivity commands."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import inspect
from typing import Any

import numpy as np
from sb3_contrib.common.maskable.utils import get_action_masks

from sentence_rr.envs.sentence_rr_env import SentenceResourceRationalEnv


PolicyCallable = Callable[..., int]


def _call_fixed_policy(
    policy_fn: PolicyCallable,
    observation: np.ndarray,
    env: SentenceResourceRationalEnv,
) -> int:
    """Call a fixed policy with a small, documented callable convention.

    A zero-argument callable is a constant policy.  A one-argument callable
    normally receives the observation; when that argument is named ``env`` or
    ``environment`` it receives the live environment instead.  A callable with
    two or more positional arguments receives ``(observation, env)``.
    """

    try:
        signature = inspect.signature(policy_fn)
    except (TypeError, ValueError):
        return int(policy_fn(observation))
    positional = [
        parameter
        for parameter in signature.parameters.values()
        if parameter.kind
        in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(
        parameter.kind is parameter.VAR_POSITIONAL
        for parameter in signature.parameters.values()
    )
    if has_varargs or len(positional) >= 2:
        return int(policy_fn(observation, env))
    if len(positional) == 1:
        argument = env if positional[0].name in {"env", "environment"} else observation
        return int(policy_fn(argument))
    return int(policy_fn())


def _choose_action(
    policy_fn: Any,
    observation: np.ndarray,
    env: SentenceResourceRationalEnv,
    *,
    deterministic: bool,
) -> int:
    if hasattr(policy_fn, "predict") and callable(policy_fn.predict):
        predict_signature = inspect.signature(policy_fn.predict)
        supports_mask = "action_masks" in predict_signature.parameters or any(
            parameter.kind is parameter.VAR_KEYWORD
            for parameter in predict_signature.parameters.values()
        )
        predict_kwargs: dict[str, Any] = {"deterministic": deterministic}
        if env.environment_semantics_version == "v2_ideal":
            if not supports_mask:
                raise TypeError(
                    "v2_ideal rollout requires a mask-aware policy.predict(..., "
                    "action_masks=...); a base PPO predictor is not permitted"
                )
            predict_kwargs["action_masks"] = get_action_masks(env)
        action, _ = policy_fn.predict(observation, **predict_kwargs)
        array = np.asarray(action)
        if array.size != 1:
            raise ValueError(f"policy returned {array.size} actions for one environment")
        return int(array.reshape(-1)[0])
    if callable(policy_fn):
        return _call_fixed_policy(policy_fn, observation, env)
    if isinstance(policy_fn, (int, np.integer)) and not isinstance(policy_fn, bool):
        return int(policy_fn)
    raise TypeError("policy_fn must be an SB3 model, callable fixed policy, or action int")


def _default_episode_seed(seed: int, episode_index: int) -> int:
    return int((seed + episode_index) % (2**32 - 1))


def rollout(
    env: SentenceResourceRationalEnv,
    policy_fn: Any,
    num_episodes: int,
    seed: int,
    *,
    sentence_indices: Sequence[int | str] | None = None,
    episode_seeds: Sequence[int] | None = None,
    deterministic: bool = True,
) -> list[dict[str, Any]]:
    """Run complete episodes and return serialization-ready episode logs.

    The first four arguments are the stable public interface.  Sensitivity
    analysis may additionally provide explicit split-local ``sentence_indices``
    and ``episode_seeds``; passing the same two sequences to both perturbation
    arms implements common random numbers.
    """

    if isinstance(num_episodes, bool) or not isinstance(num_episodes, int):
        raise ValueError("num_episodes must be an integer")
    if num_episodes < 1:
        raise ValueError("num_episodes must be >= 1")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be an integer >= 0")
    if sentence_indices is not None and len(sentence_indices) != num_episodes:
        raise ValueError("sentence_indices length must equal num_episodes")
    if episode_seeds is not None and len(episode_seeds) != num_episodes:
        raise ValueError("episode_seeds length must equal num_episodes")

    logs: list[dict[str, Any]] = []
    for episode_index in range(num_episodes):
        episode_seed = (
            int(episode_seeds[episode_index])
            if episode_seeds is not None
            else _default_episode_seed(seed, episode_index)
        )
        requested_sentence = (
            sentence_indices[episode_index] if sentence_indices is not None else None
        )
        options = (
            {"sentence_idx": requested_sentence}
            if requested_sentence is not None
            else None
        )
        observation, _ = env.reset(seed=episode_seed, options=options)
        terminated = False
        truncated = False
        while not (terminated or truncated):
            action = _choose_action(
                policy_fn,
                observation,
                env,
                deterministic=deterministic,
            )
            observation, _, terminated, truncated, _ = env.step(action)

        episode_log = env.get_episode_log()
        episode_log.update(
            {
                "episode_index": episode_index,
                "episode_seed": episode_seed,
                "requested_sentence_idx": requested_sentence,
                "split": env.split,
                "terminated": bool(terminated),
                "truncated": bool(truncated),
            }
        )
        logs.append(episode_log)
    return logs
