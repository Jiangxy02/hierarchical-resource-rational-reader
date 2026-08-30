from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gymnasium")

from sentence_rr.cognitive import ReadingNoOpAdapter, build_noop_profile
from sentence_rr.configs.schema import load_config
from sentence_rr.envs.sentence_rr_env import Action, SentenceResourceRationalEnv


CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def _v2_config():
    config = load_config(CONFIG_DIR / "ideal_rational_reader.yaml")
    return replace(
        config,
        data={
            **config.data,
            "dataset_source": "micro",
            "micro_task_name": "one_valid_preview",
        },
    )


class _MaskRecorder:
    def __init__(self) -> None:
        self.last_mask: np.ndarray | None = None

    def predict(
        self,
        observation: np.ndarray,
        *,
        deterministic: bool,
        action_masks: np.ndarray,
    ) -> tuple[np.ndarray, None]:
        del observation, deterministic
        self.last_mask = np.asarray(action_masks, dtype=np.bool_)
        return np.asarray([np.flatnonzero(self.last_mask)[0]]), None


def test_noop_adapter_preserves_masks_and_policy_input() -> None:
    config = _v2_config()
    baseline = SentenceResourceRationalEnv(config)
    wrapped = ReadingNoOpAdapter(
        SentenceResourceRationalEnv(config),
        build_noop_profile("cognitive_ideal", config),
    )
    policy = _MaskRecorder()

    baseline_observation, baseline_info = baseline.reset(seed=5, options={"sentence_idx": 0})
    wrapped_observation, wrapped_info = wrapped.reset(seed=5, options={"sentence_idx": 0})

    np.testing.assert_array_equal(baseline.action_masks(), wrapped.action_masks())
    np.testing.assert_array_equal(
        baseline_info["action_mask"],
        wrapped_info["action_mask"],
    )
    np.testing.assert_array_equal(baseline_observation, wrapped_observation)

    predicted = wrapped.predict_deterministic(policy, wrapped_observation)
    np.testing.assert_array_equal(policy.last_mask, baseline.action_masks())
    np.testing.assert_array_equal(predicted, np.asarray([0]))

    _, _, _, _, baseline_info = baseline.step(Action.SKIP)
    _, _, _, _, wrapped_info = wrapped.step(Action.SKIP)
    np.testing.assert_array_equal(baseline.action_masks(), wrapped.action_masks())
    np.testing.assert_array_equal(
        baseline_info["action_mask"],
        wrapped_info["action_mask"],
    )
