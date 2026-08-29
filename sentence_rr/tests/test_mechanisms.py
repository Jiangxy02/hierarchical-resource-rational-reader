from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import struct

import numpy as np
from numpy.random import default_rng

from sentence_rr.configs.schema import load_config
from sentence_rr.envs.sentence_rr_env import Action, SentenceResourceRationalEnv
from sentence_rr.mechanisms.memory import WorkingMemory, decay_step
from sentence_rr.mechanisms.perception import sample_evidence


CONFIG_PATH = (
    Path(__file__).resolve().parents[1] / "configs" / "mechanism_v1_ordinary.yaml"
)


class FailingRng:
    def normal(self, loc: float, scale: float) -> float:
        raise AssertionError("rng must not be called when sigma is zero")


def test_sigma_zero_returns_bitwise_identical_truth_without_rng() -> None:
    truth = 0.12345678901234568
    sampled = sample_evidence(truth, 0.0, FailingRng())
    assert struct.pack("!d", sampled) == struct.pack("!d", truth)


def test_larger_sigma_increases_empirical_evidence_variance() -> None:
    low_generator = default_rng(20260828)
    high_generator = default_rng(20260828)
    low = np.asarray(
        [sample_evidence(0.5, 0.02, low_generator) for _ in range(10000)]
    )
    high = np.asarray(
        [sample_evidence(0.5, 0.20, high_generator) for _ in range(10000)]
    )
    assert float(np.var(high)) > 25.0 * float(np.var(low))


def test_working_memory_capacity_and_lru_order() -> None:
    memory = WorkingMemory(capacity=3)
    for index in (0, 1, 2, 0, 3):
        memory.access(index)
    assert memory.indices == (2, 0, 3)
    assert len(memory) == 3


def test_lambda_one_is_exact_no_decay() -> None:
    beliefs = np.asarray([0.2, 0.4, 0.8], dtype=np.float64)
    before = beliefs.copy()
    returned = decay_step(beliefs, {0}, 1, 1.0, 3.0)
    assert returned is beliefs
    np.testing.assert_array_equal(beliefs, before)


def test_lambda_below_one_decays_old_memory_each_step() -> None:
    beliefs = np.asarray([0.8, 0.8, 0.8], dtype=np.float64)
    decay_step(beliefs, {1}, 2, 0.5, 2.0)
    np.testing.assert_allclose(beliefs, [0.2, 0.4, 0.8])
    decay_step(beliefs, {1}, 2, 0.5, 2.0)
    np.testing.assert_allclose(beliefs, [0.05, 0.2, 0.8])


def _fixed_read_episode(memory_capacity: int) -> np.ndarray:
    config = load_config(CONFIG_PATH)
    cognitive = replace(
        config.cognitive_bounds,
        perception_noise_sigma=0.0,
        memory_capacity_k=memory_capacity,
        memory_retention_lambda=0.8,
    )
    env = SentenceResourceRationalEnv(replace(config, cognitive_bounds=cognitive))
    env.reset(seed=7, options={"sentence_idx": 0})
    for action in (
        Action.READ,
        Action.READ,
        Action.READ,
        Action.READ,
        Action.READ,
        Action.READ,
        Action.STOP,
    ):
        _, _, terminated, truncated, info = env.step(action)
    assert terminated and not truncated
    return np.asarray(info["beliefs"])


def test_larger_memory_capacity_is_elementwise_non_decreasing_for_fixed_actions() -> None:
    small = _fixed_read_episode(memory_capacity=2)
    large = _fixed_read_episode(memory_capacity=6)
    assert np.all(large >= small)
    assert np.any(large > small)
