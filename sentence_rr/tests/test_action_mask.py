from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from sentence_rr.configs.schema import load_config
from sentence_rr.envs.sentence_rr_env import Action, SentenceResourceRationalEnv
from sentence_rr.evaluation.rollout import rollout


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def _micro_config(name: str = "single_word_no_preview"):
    config = load_config(CONFIG_DIR / "ideal_rational_reader.yaml")
    return replace(
        config,
        data={
            **config.data,
            "dataset_source": "micro",
            "micro_task_name": name,
        },
    )


def test_action_mask_shape_dtype_meaning_and_info_copy() -> None:
    env = SentenceResourceRationalEnv(_micro_config())
    _, info = env.reset(seed=1, options={"sentence_idx": 0})
    mask = env.action_masks()

    assert mask.shape == (4,)
    assert mask.dtype == np.bool_
    np.testing.assert_array_equal(mask, [True, True, False, True])
    assert isinstance(info["action_mask"], np.ndarray)
    assert info["action_mask"] is not mask
    np.testing.assert_array_equal(info["action_mask"], mask)
    assert np.any(mask)


def test_boundaries_update_mask_and_always_leave_stop_legal() -> None:
    env = SentenceResourceRationalEnv(_micro_config())
    env.reset(seed=2, options={"sentence_idx": 0})
    _, _, _, _, info = env.step(Action.READ)

    np.testing.assert_array_equal(info["action_mask"], [False, False, False, True])
    assert np.any(info["action_mask"])


def test_direct_illegal_action_is_not_remapped_and_still_pays_cost() -> None:
    config = _micro_config()
    env = SentenceResourceRationalEnv(config)
    env.reset(seed=3, options={"sentence_idx": 0})
    cursor_before = env.idx
    beliefs_before = env.beliefs.copy()
    levels_before = env.information_levels.copy()
    time_before = env.time_spent_ms

    _, reward, terminated, truncated, info = env.step(Action.REGRESS)

    assert not terminated and not truncated
    assert info["action_valid"] is False
    assert info["invalid_action_count"] == 1
    assert env.idx == cursor_before
    np.testing.assert_array_equal(env.beliefs, beliefs_before)
    np.testing.assert_array_equal(env.information_levels, levels_before)
    assert env.time_spent_ms == time_before + config.valuation.regress_duration_ms
    expected = -(
        config.valuation.time_cost_per_ms * config.valuation.regress_duration_ms
        + config.valuation.regression_effort_cost
    )
    assert reward == expected


def test_no_legal_action_state_raises_with_explanation() -> None:
    config = _micro_config()
    config = replace(config, task=replace(config.task, stopping_allowed=False))
    env = SentenceResourceRationalEnv(config)
    env.reset(seed=4, options={"sentence_idx": 0})
    env.idx = 0

    with pytest.raises(RuntimeError, match="no legal action is available"):
        env.action_masks()


class _MaskAwareFirstLegalPolicy:
    def __init__(self) -> None:
        self.masks: list[np.ndarray] = []

    def predict(
        self,
        observation: np.ndarray,
        *,
        deterministic: bool,
        action_masks: np.ndarray,
    ) -> tuple[np.ndarray, None]:
        del observation, deterministic
        mask = np.asarray(action_masks, dtype=np.bool_)
        self.masks.append(mask.copy())
        return np.asarray([np.flatnonzero(mask)[0]]), None


def test_rollout_passes_masks_and_produces_zero_invalid_actions() -> None:
    env = SentenceResourceRationalEnv(_micro_config())
    policy = _MaskAwareFirstLegalPolicy()
    logs = rollout(
        env,
        policy,
        num_episodes=1,
        seed=5,
        sentence_indices=[0],
    )

    assert policy.masks
    assert all(mask.shape == (4,) and np.any(mask) for mask in policy.masks)
    assert logs[0]["summary"]["invalid_action_count"] == 0


class _BasePredictorWithoutMask:
    def predict(
        self,
        observation: np.ndarray,
        *,
        deterministic: bool,
    ) -> tuple[np.ndarray, None]:
        del observation, deterministic
        return np.asarray([Action.STOP]), None


def test_v2_rollout_rejects_predictor_that_cannot_receive_mask() -> None:
    env = SentenceResourceRationalEnv(_micro_config())
    with pytest.raises(TypeError, match="mask-aware"):
        rollout(env, _BasePredictorWithoutMask(), num_episodes=1, seed=6)
