from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from sentence_rr.configs.schema import load_config
from sentence_rr.envs.sentence_rr_env import Action, SentenceResourceRationalEnv
from sentence_rr.mechanisms.belief_update import update_belief


CONFIG_PATH = (
    Path(__file__).resolve().parents[1] / "configs" / "mechanism_v1_ordinary.yaml"
)


def _deterministic_config():
    config = load_config(CONFIG_PATH)
    return replace(
        config,
        cognitive_bounds=replace(
            config.cognitive_bounds,
            perception_noise_sigma=0.0,
            memory_retention_lambda=1.0,
        ),
    )


def _env() -> SentenceResourceRationalEnv:
    return SentenceResourceRationalEnv(_deterministic_config())


def test_reset_with_same_seed_is_reproducible() -> None:
    env = SentenceResourceRationalEnv(load_config(CONFIG_PATH))
    first_obs, first_info = env.reset(seed=20260828)
    second_obs, second_info = env.reset(seed=20260828)
    np.testing.assert_array_equal(first_obs, second_obs)
    assert first_info["sentence_id"] == second_info["sentence_id"]
    assert first_info["beliefs"] == second_info["beliefs"]


def test_observation_shape_dtype_and_bounds_on_reset_and_step() -> None:
    env = _env()
    observation, _ = env.reset(seed=1, options={"sentence_idx": 0})
    assert env.current_sentence is not None
    assert env.environment_semantics_version == "v1"
    assert env.observation_schema_version == "srr-obs-v1"
    assert observation.shape == (9,)
    assert observation.dtype == np.float32
    assert env.observation_space.contains(observation)
    assert observation[4] == np.float32(
        env.current_sentence["preview_integration_probability"][0]
    )
    observation, _, _, _, _ = env.step(Action.READ)
    assert observation.shape == (9,)
    assert observation.dtype == np.float32
    assert np.all((observation >= 0.0) & (observation <= 1.0))
    assert env.observation_space.contains(observation)


def test_read_moves_one_word_and_uses_read_evidence() -> None:
    env = _env()
    env.reset(seed=1, options={"sentence_idx": 0})
    assert env.current_sentence is not None
    truth = env.current_sentence["ranked_word_integration_probability"][0]
    observation, reward, terminated, truncated, info = env.step(Action.READ)
    expected = update_belief(0.0, truth, env.config.cognitive_bounds.read_gain)
    assert env.idx == 0
    assert env.beliefs[0] == expected
    assert info["read_count"] == 1
    assert info["time_spent_ms"] == env.config.valuation.read_duration_ms
    assert observation[0] == np.float32(1.0 / env.sentence_len)
    assert np.isfinite(reward)
    assert not terminated and not truncated


def test_v1_skip_crosses_one_word_lands_two_ahead_and_updates_both() -> None:
    env = _env()
    env.reset(seed=1, options={"sentence_idx": 0})
    assert env.current_sentence is not None
    assert env.environment_semantics_version == "v1"
    preview_truth = env.current_sentence["preview_integration_probability"][0]
    landing_truth = env.current_sentence["ranked_word_integration_probability"][1]
    _, _, terminated, truncated, info = env.step(Action.SKIP)
    assert env.idx == 1
    assert env.beliefs[0] == update_belief(
        0.0, preview_truth, env.config.cognitive_bounds.skip_gain
    )
    assert env.beliefs[1] == update_belief(
        0.0, landing_truth, env.config.cognitive_bounds.read_gain
    )
    assert env.working_memory.indices == (0, 1)
    assert info["skip_count"] == 1
    assert info["time_spent_ms"] == env.config.valuation.skip_duration_ms
    assert not terminated and not truncated


def test_skip_without_preview_is_counted_and_sentence_ratio_is_reported() -> None:
    env = SentenceResourceRationalEnv(load_config(CONFIG_PATH))
    sentence_position = next(
        position
        for position, sentence in enumerate(env._sentences)
        if any(not value for value in sentence["has_preview"][:-1])
    )
    observation, _ = env.reset(seed=1, options={"sentence_idx": sentence_position})
    assert env.current_sentence is not None
    skipped_index = next(
        index
        for index, value in enumerate(env.current_sentence["has_preview"][:-1])
        if not value
    )
    for _ in range(skipped_index):
        observation, _, _, _, _ = env.step(Action.READ)
    assert observation[4] == 0.0
    _, _, terminated, truncated, info = env.step(Action.SKIP)
    assert not terminated and not truncated
    assert info["skip_on_no_preview_count"] == 1
    assert info["no_preview_word_ratio"] == np.mean(
        np.logical_not(env.current_sentence["has_preview"])
    )
    skipped_event = env.get_episode_log()["transitions"][-1]["evidence"][0]
    assert skipped_event["level"] == "preview"
    assert skipped_event["true_value"] == 0.0
    assert skipped_event["evidence"] == 0.0


def test_minimum_visited_belief_includes_a_visited_zero_evidence_word() -> None:
    env = _env()
    env.reset(seed=1, options={"sentence_idx": 0})
    assert env.current_sentence is not None
    env.current_sentence["preview_integration_probability"][0] = 0.0
    observation, _, _, _, _ = env.step(Action.SKIP)
    assert 0 in env.visited_indices
    assert env.beliefs[0] == 0.0
    assert observation[6] == 0.0


def test_regress_moves_back_one_and_accumulates_read_evidence() -> None:
    env = _env()
    env.reset(seed=1, options={"sentence_idx": 0})
    env.step(Action.READ)
    env.step(Action.READ)
    before = float(env.beliefs[0])
    assert env.current_sentence is not None
    truth = env.current_sentence["ranked_word_integration_probability"][0]
    _, _, terminated, truncated, info = env.step(Action.REGRESS)
    expected = update_belief(
        before, truth, env.config.cognitive_bounds.read_gain
    )
    assert env.idx == 0
    assert before < expected < 1.0
    assert env.beliefs[0] == expected
    assert info["regression_count"] == 1
    assert not terminated and not truncated


def test_stop_terminates_without_truncating() -> None:
    env = _env()
    env.reset(seed=1, options={"sentence_idx": 0})
    _, reward, terminated, truncated, info = env.step(Action.STOP)
    assert terminated is True
    assert truncated is False
    assert info["stop_step"] == 1
    assert np.isfinite(reward)
    assert "terminal" in info["reward_components"]


def test_step_limit_truncates_without_terminating() -> None:
    config = _deterministic_config()
    config = replace(
        config,
        task=replace(config.task, max_steps_per_word=0.01),
    )
    env = SentenceResourceRationalEnv(config)
    env.reset(seed=1, options={"sentence_idx": 0})
    assert env.action_masks()[Action.REGRESS] == np.bool_(False)
    for step_index in range(10):
        _, _, terminated, truncated, info = env.step(Action.REGRESS)
        if step_index < 9:
            assert not terminated and not truncated
    assert terminated is False
    assert truncated is True
    assert info["truncated_by_steps"] is True
    assert info["truncated_by_time"] is False
    assert info["invalid_action_count"] == 10
    assert "terminal" in info["reward_components"]


def test_truncated_by_time_and_by_steps_are_distinguished() -> None:
    step_config = replace(
        _deterministic_config(),
        task=replace(_deterministic_config().task, max_steps_per_word=0.01),
    )
    step_env = SentenceResourceRationalEnv(step_config)
    step_env.reset(seed=1, options={"sentence_idx": 0})
    for _ in range(10):
        _, _, _, step_truncated, step_info = step_env.step(Action.REGRESS)
    assert step_truncated is True
    assert step_info["truncated_by_steps"] is True
    assert step_info["truncated_by_time"] is False

    pressure_path = CONFIG_PATH.with_name("mechanism_v1_time_pressure.yaml")
    time_config = load_config(pressure_path)
    time_env = SentenceResourceRationalEnv(time_config)
    time_env.reset(seed=1, options={"sentence_idx": 0})
    while True:
        _, _, _, time_truncated, time_info = time_env.step(Action.READ)
        if time_truncated:
            break
    assert time_info["truncated_by_time"] is True
    assert time_info["truncated_by_steps"] is False


def test_invalid_action_still_costs_time_and_runs_one_decay_cycle() -> None:
    config = _deterministic_config()
    config = replace(
        config,
        cognitive_bounds=replace(
            config.cognitive_bounds,
            memory_retention_lambda=0.5,
        ),
    )
    env = SentenceResourceRationalEnv(config)
    env.reset(seed=1, options={"sentence_idx": 0})
    env.step(Action.READ)
    belief_before = float(env.beliefs[0])
    memory_before = env.working_memory.indices
    time_before = env.time_spent_ms
    _, reward, terminated, truncated, info = env.step(Action.REGRESS)
    assert not terminated and not truncated
    assert env.idx == 0
    assert env.working_memory.indices == memory_before
    assert env.beliefs[0] == belief_before * 0.5
    assert info["invalid_action_count"] == 1
    assert info["time_spent_ms"] == (
        time_before + config.valuation.regress_duration_ms
    )
    expected_reward = -(
        config.valuation.time_cost_per_ms * config.valuation.regress_duration_ms
        + config.valuation.regression_effort_cost
    )
    assert reward == expected_reward


def test_regression_never_shortcuts_belief_to_certainty() -> None:
    env = _env()
    env.reset(seed=1, options={"sentence_idx": 0})
    env.step(Action.READ)
    env.step(Action.READ)
    env.step(Action.REGRESS)
    assert 0.0 < env.beliefs[0] < 1.0
