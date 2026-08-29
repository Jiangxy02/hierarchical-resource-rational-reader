from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from sentence_rr.configs.schema import ValuationConfig, load_config
from sentence_rr.envs.reward import terminal_reward
from sentence_rr.envs.sentence_rr_env import Action, SentenceResourceRationalEnv
from sentence_rr.evaluation.baseline_policies import evaluate_baselines


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
ORDINARY_PATH = CONFIG_DIR / "mechanism_v1_ordinary.yaml"
PRESSURE_PATH = CONFIG_DIR / "mechanism_v1_time_pressure.yaml"


def _no_noise_no_decay(path: Path):
    config = load_config(path)
    return replace(
        config,
        cognitive_bounds=replace(
            config.cognitive_bounds,
            perception_noise_sigma=0.0,
            memory_retention_lambda=1.0,
        ),
    )


@pytest.mark.parametrize(
    "config_path",
    [ORDINARY_PATH, PRESSURE_PATH],
    ids=["ordinary", "time_pressure"],
)
def test_sb3_check_env_accepts_both_configs(config_path: Path) -> None:
    """Exercise SB3's real checker, once for each locked task config."""

    env = SentenceResourceRationalEnv(load_config(config_path))
    try:
        check_env(env, warn=True)
    finally:
        env.close()


def test_early_stop_is_executable_and_has_finite_return() -> None:
    env = SentenceResourceRationalEnv(load_config(ORDINARY_PATH))
    env.reset(seed=42, options={"sentence_idx": 0})
    _, reward, terminated, truncated, info = env.step(Action.STOP)
    assert env.environment_semantics_version == "v1"
    assert terminated and not truncated
    assert np.isfinite(reward)
    assert info["coverage"] == 0.0
    assert info["coverage"] == info["terminal_comprehension"]
    assert info["read_count"] == 0


def test_causal_evidence_requires_new_preprocessing() -> None:
    config = replace(
        load_config(ORDINARY_PATH),
        evidence_source="causal_left_context",
    )
    with pytest.raises(
        NotImplementedError,
        match="rerun causal language-model preprocessing",
    ):
        SentenceResourceRationalEnv(config)


def _branch_after_thirty_reads() -> tuple[float, float, int, int, int]:
    config = _no_noise_no_decay(ORDINARY_PATH)

    early_env = SentenceResourceRationalEnv(config)
    early_env.reset(seed=11, options={"sentence_idx": 0})
    for _ in range(30):
        early_env.step(Action.READ)
    assert early_env.idx < early_env.sentence_len - 1
    _, _, terminated, truncated, early_info = early_env.step(Action.STOP)
    assert terminated and not truncated

    full_env = SentenceResourceRationalEnv(config)
    full_env.reset(seed=11, options={"sentence_idx": 0})
    for _ in range(30):
        full_env.step(Action.READ)
    while full_env.idx < full_env.sentence_len - 1:
        _, _, terminated, truncated, _ = full_env.step(Action.READ)
        assert not terminated and not truncated
    _, _, terminated, truncated, _ = full_env.step(Action.STOP)
    assert terminated and not truncated
    return (
        early_env.episode_return,
        full_env.episode_return,
        early_env.sentence_len,
        early_env.idx,
        int(early_info["stop_step"]),
    )


def test_early_stop_is_permitted_and_not_fixed_penalty() -> None:
    early_return, full_return, sentence_len, stopped_index, stop_step = (
        _branch_after_thirty_reads()
    )
    assert sentence_len == 33
    assert stopped_index == 29 < sentence_len - 1
    assert stop_step == 31
    assert np.isfinite(early_return)
    assert np.isfinite(full_return)
    assert early_return != -100.0


@pytest.mark.parametrize("config_path", [ORDINARY_PATH, PRESSURE_PATH])
def test_early_stop_is_optimal_for_some_sentences(config_path: Path) -> None:
    result = evaluate_baselines(
        config_path,
        split="train",
        num_sentences=60,
        seed=42,
        satisficing_threshold=0.40,
        policy_names=("all_read", "all_skip", "stop_when_satisfied"),
    )
    policies = result["policies"]
    all_read = policies["all_read"]["episode_returns"]
    all_skip = policies["all_skip"]["episode_returns"]
    satisfied = policies["stop_when_satisfied"]["episode_returns"]
    comparisons = [
        (
            sentence_id,
            all_read[sentence_id],
            all_skip[sentence_id],
            satisfied[sentence_id],
        )
        for sentence_id in result["sentence_ids"]
    ]
    winners = [
        values
        for values in comparisons
        if values[3] > values[1] and values[3] > values[2]
    ]
    best_checked = max(comparisons, key=lambda values: values[3] - max(values[1:3]))
    assert winners, (
        f"task={result['task_name']} no train sentence favored satisficing STOP; "
        "best checked "
        f"sentence_id={best_checked[0]} all_read={best_checked[1]:.9f} "
        f"all_skip={best_checked[2]:.9f} "
        f"stop_when_satisfied={best_checked[3]:.9f}"
    )
    sentence_id, read_return, skip_return, satisfied_return = winners[0]
    assert satisfied_return > max(read_return, skip_return), (
        f"sentence_id={sentence_id} all_read={read_return:.9f} "
        f"all_skip={skip_return:.9f} "
        f"stop_when_satisfied={satisfied_return:.9f}"
    )


def test_saturating_and_linear_shapes_both_work() -> None:
    beliefs = np.asarray([0.8, 0.8], dtype=np.float64)
    common = {
        "comprehension_utility_weight": 100.0,
        "missed_information_cost": 0.0,
        "overtime_cost": 0.0,
        "comprehension_sigmoid_scale": 10.0,
        "comprehension_sigmoid_shift": 0.5,
    }
    linear_reward, linear = terminal_reward(
        beliefs,
        time_spent=0.0,
        time_budget=1.0,
        valuation=ValuationConfig(
            **common,
            comprehension_utility_shape="linear",
        ),
    )
    saturating_reward, saturating = terminal_reward(
        beliefs,
        time_spent=0.0,
        time_budget=1.0,
        valuation=ValuationConfig(
            **common,
            comprehension_utility_shape="saturating",
        ),
    )

    expected_saturated = 1.0 / (1.0 + np.exp(-10.0 * (0.8 - 0.5)))
    assert linear["raw_comprehension"] == pytest.approx(0.8)
    assert linear["shaped_comprehension"] == pytest.approx(0.8)
    assert linear_reward == pytest.approx(80.0)
    assert saturating["raw_comprehension"] == pytest.approx(0.8)
    assert saturating["shaped_comprehension"] == pytest.approx(expected_saturated)
    assert saturating_reward == pytest.approx(100.0 * expected_saturated)
    assert saturating_reward > linear_reward


def test_per_word_utility_has_length_invariant_single_word_margin() -> None:
    valuation = ValuationConfig(
        comprehension_utility_mode="per_word",
        comprehension_utility_weight_per_word=2.0,
        comprehension_utility_shape="linear",
        missed_information_cost=0.0,
        overtime_cost=0.0,
    )
    short_reward, short = terminal_reward(
        [1.0, 0.0],
        time_spent=0.0,
        time_budget=1.0,
        valuation=valuation,
    )
    long_reward, long = terminal_reward(
        [1.0] + [0.0] * 7,
        time_spent=0.0,
        time_budget=1.0,
        valuation=valuation,
    )

    assert short["raw_comprehension"] == pytest.approx(0.5)
    assert long["raw_comprehension"] == pytest.approx(0.125)
    assert short["weighted_information_sum"] == pytest.approx(1.0)
    assert long["weighted_information_sum"] == pytest.approx(1.0)
    assert short["comprehension_utility_mode"] == "per_word"
    assert short_reward == pytest.approx(2.0)
    assert long_reward == pytest.approx(short_reward)


def test_deadline_miss_cost_only_applies_to_time_truncation() -> None:
    valuation = ValuationConfig(
        comprehension_utility_weight=0.0,
        missed_information_cost=0.0,
        overtime_cost=0.0,
        deadline_miss_cost=7.5,
    )
    beliefs = np.asarray([0.5, 0.5], dtype=np.float64)
    voluntary_reward, voluntary = terminal_reward(
        beliefs,
        time_spent=2.0,
        time_budget=1.0,
        valuation=valuation,
    )
    step_limited_reward, step_limited = terminal_reward(
        beliefs,
        time_spent=2.0,
        time_budget=1.0,
        valuation=valuation,
        truncated_by_steps=True,
    )
    time_limited_reward, time_limited = terminal_reward(
        beliefs,
        time_spent=2.0,
        time_budget=1.0,
        valuation=valuation,
        truncated_by_time=True,
    )

    assert voluntary_reward == pytest.approx(0.0)
    assert step_limited_reward == pytest.approx(voluntary_reward)
    assert step_limited["deadline_miss_cost"] == pytest.approx(0.0)
    assert time_limited_reward == pytest.approx(voluntary_reward - 7.5)
    assert time_limited["deadline_miss_cost"] == pytest.approx(7.5)
    assert time_limited["deadline_miss_penalty"] == pytest.approx(-7.5)
    assert voluntary["truncated_by_time"] is False


@pytest.mark.parametrize(
    "config_name",
    ["mechanism_v1_ordinary.yaml", "mechanism_v1_time_pressure.yaml"],
)
def test_both_tasks_can_reset_step_and_finish(config_name: str) -> None:
    env = SentenceResourceRationalEnv(load_config(CONFIG_DIR / config_name))
    observation, info = env.reset(seed=9, options={"sentence_idx": 0})
    assert env.observation_space.contains(observation)
    assert info["steps"] == 0
    _, first_reward, terminated, truncated, _ = env.step(Action.READ)
    assert np.isfinite(first_reward)
    assert not terminated and not truncated
    _, final_reward, terminated, truncated, info = env.step(Action.STOP)
    assert np.isfinite(final_reward)
    assert terminated and not truncated
    assert info["stop_step"] == 2


def test_time_pressure_overtime_is_a_truncation() -> None:
    env = SentenceResourceRationalEnv(_no_noise_no_decay(PRESSURE_PATH))
    env.reset(seed=9, options={"sentence_idx": 0})
    while True:
        _, reward, terminated, truncated, info = env.step(Action.READ)
        if terminated or truncated:
            break
    assert np.isfinite(reward)
    assert terminated is False
    assert truncated is True
    assert info["time_spent_ms"] > info["time_budget_ms"]
    assert info["truncated_by_time"] is True
    assert info["truncated_by_steps"] is False
    assert "terminal" in info["reward_components"]
