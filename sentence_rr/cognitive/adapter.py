"""Transparent no-op adapter around the native reading environment."""

from __future__ import annotations

from copy import deepcopy
import inspect
import math
from typing import TYPE_CHECKING, Any

import numpy as np

from sentence_rr.cognitive.config import ReadingNoOpProfile

if TYPE_CHECKING:
    from sentence_rr.envs.sentence_rr_env import SentenceResourceRationalEnv


def milliseconds_to_seconds(duration_ms: float) -> float:
    """Convert an already-executed native duration from milliseconds to seconds."""

    duration = float(duration_ms)
    if not math.isfinite(duration):
        raise ValueError(f"duration_ms must be finite; got {duration_ms!r}")
    return duration / 1000.0


class ReadingNoOpAdapter:
    """Proxy the native env without introducing a second transition system."""

    def __init__(
        self,
        env: "SentenceResourceRationalEnv",
        profile: ReadingNoOpProfile,
    ) -> None:
        if profile.core8.enabled():
            raise ValueError("no-op adapter requires all Core-8 switches to stay off")
        self.env = env
        self.profile = profile
        self._trace: list[dict[str, Any]] = []

    def reset(self, *args: Any, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
        observation, info = self.env.reset(*args, **kwargs)
        self._trace = [
            {
                "event": "reset",
                "profile": self.profile.name,
                "observation": observation.copy(),
                "info": deepcopy(info),
                "action_mask": self.env.action_masks().copy(),
                "elapsed_s": 0.0,
            }
        ]
        return observation, info

    def step(
        self,
        action: int,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        observation, reward, terminated, truncated, info = self.env.step(action)
        native_step = self.env.get_episode_log()["transitions"][-1]
        duration_ms = info["reward_components"]["step"]["duration_ms"]
        self._trace.append(
            {
                "event": "step",
                "profile": self.profile.name,
                "action": int(action),
                "observation": observation.copy(),
                "reward": float(reward),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "info": deepcopy(info),
                "action_mask": info["action_mask"].copy(),
                "elapsed_s": milliseconds_to_seconds(duration_ms),
                "native_step": deepcopy(native_step),
            }
        )
        return observation, reward, terminated, truncated, info

    def action_masks(self) -> np.ndarray:
        """Return the native legality mask unchanged."""

        return self.env.action_masks()

    def predict_deterministic(self, policy: Any, observation: np.ndarray) -> Any:
        """Call the native policy predict path without changing its legality mask."""

        signature = inspect.signature(policy.predict)
        kwargs: dict[str, Any] = {"deterministic": True}
        if "action_masks" in signature.parameters:
            kwargs["action_masks"] = self.action_masks()
        action, _state = policy.predict(observation, **kwargs)
        return action

    def get_trace(self) -> list[dict[str, Any]]:
        """Return a copy of the adapter's pure proxy trace."""

        return deepcopy(self._trace)

    def get_native_episode_log(self) -> dict[str, Any]:
        """Return the native environment trace for exact no-op comparison."""

        return self.env.get_episode_log()
