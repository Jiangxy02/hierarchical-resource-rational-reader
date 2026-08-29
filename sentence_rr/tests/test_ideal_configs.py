from __future__ import annotations

from pathlib import Path

import numpy as np

from sentence_rr.configs.schema import load_config
from sentence_rr.data.micro_tasks import (
    list_length_scaling_tasks,
    list_micro_tasks,
    load_micro_task,
)
from sentence_rr.data.sentences import load_sentences
from sentence_rr.envs.sentence_rr_env import Action, SentenceResourceRationalEnv
from sentence_rr.evaluation.metrics import compute_behavior_metrics
from sentence_rr.mechanisms.information import length_frequency_causal_placeholder


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def _run_policy(config_path: Path, policy: str) -> dict:
    env = SentenceResourceRationalEnv(load_config(config_path))
    env.reset(seed=11, options={"sentence_idx": 0})
    if policy == "immediate_stop":
        actions = [Action.STOP]
    else:
        movement = Action.READ if policy == "all_read" else Action.SKIP
        actions = []
        while bool(env.action_masks()[movement]):
            actions.append(movement)
            env.step(movement)
        actions = [Action.STOP]
    for action in actions:
        _, _, terminated, truncated, info = env.step(action)
    assert terminated and not truncated
    return {**info, "episode_return": env.episode_return}


def test_ideal_configs_encode_locked_deterministic_boundaries() -> None:
    sanity = load_config(CONFIG_DIR / "ideal_accuracy_sanity.yaml")
    rational = load_config(CONFIG_DIR / "ideal_rational_reader.yaml")

    for config in (sanity, rational):
        assert config.environment_semantics_version == "v2_ideal"
        assert config.observation_schema_version == "srr-obs-v2"
        assert config.cognitive_bounds.perception_noise_sigma == 0.0
        assert config.cognitive_bounds.memory_capacity_k >= 65
        assert config.cognitive_bounds.memory_retention_lambda == 1.0
        assert config.training.algorithm == "MaskablePPO"
        assert config.training.gamma == 1.0
        assert config.valuation.comprehension_utility_shape == "linear"
        assert config.evidence_source == "ideal_full_read"
    assert sanity.preview_quality_source == "none"
    assert sanity.valuation.time_cost_per_ms == 0.0
    assert sanity.valuation.missed_information_cost > 0.0
    assert sanity.valuation.comprehension_utility_mode == "mean"
    assert rational.preview_quality_source == "length_frequency_causal_placeholder"
    assert rational.valuation.comprehension_utility_mode == "per_word"
    assert rational.valuation.comprehension_utility_weight_per_word == 2.0
    assert rational.valuation.time_cost_per_ms == 0.00513
    assert rational.valuation.time_cost_per_ms > 0.0
    assert rational.valuation.skip_duration_ms == 30.0
    assert rational.valuation.skip_effort_cost == 0.05


def test_dataset_max_sentence_length_is_65_and_default_weights_are_one() -> None:
    sentences = load_sentences()
    assert max(len(sentence["words"]) for sentence in sentences) == 65

    env = SentenceResourceRationalEnv(
        load_config(CONFIG_DIR / "ideal_accuracy_sanity.yaml")
    )
    env.reset(seed=12, options={"sentence_idx": 0})
    np.testing.assert_array_equal(
        env.task_relevance_weights,
        np.ones(env.sentence_len),
    )


def test_sanity_all_read_and_skip_and_stop_properties() -> None:
    config_path = CONFIG_DIR / "ideal_accuracy_sanity.yaml"
    all_read = _run_policy(config_path, "all_read")
    all_skip = _run_policy(config_path, "all_skip")
    immediate_stop = _run_policy(config_path, "immediate_stop")

    assert all_read["comprehension_score"] == 1.0
    assert all_skip["comprehension_score"] == 0.0
    assert immediate_stop["comprehension_score"] == 0.0
    assert all_read["episode_return"] > all_skip["episode_return"]
    assert all_read["episode_return"] > immediate_stop["episode_return"]
    # Same terminal information and zero step costs: frontier cannot affect reward.
    assert all_skip["episode_return"] == immediate_stop["episode_return"]
    assert all_skip["frontier_coverage"] == 1.0
    assert all_skip["information_coverage"] == 0.0


def test_ideal_accuracy_read_evidence_does_not_use_legacy_q() -> None:
    def run_counterfactual(legacy_q: float) -> dict:
        env = SentenceResourceRationalEnv(
            load_config(CONFIG_DIR / "ideal_accuracy_sanity.yaml")
        )
        sentence = env._sentences[0]
        sentence["ranked_word_integration_probability"] = [legacy_q] * len(
            sentence["words"]
        )
        assert set(sentence["ranked_word_integration_probability"]) == {legacy_q}
        env.reset(seed=13, options={"sentence_idx": 0})
        evidence_trace: list[list[dict]] = []
        try:
            for action in (Action.SKIP, Action.READ, Action.STOP):
                _, _, terminated, truncated, info = env.step(action)
                evidence_trace.append(
                    env.get_episode_log()["transitions"][-1]["evidence"]
                )
            assert terminated and not truncated
            return {
                "evidence_trace": evidence_trace,
                "beliefs": info["beliefs"],
                "acquired_information": info["acquired_information"],
                "information_coverage": info["information_coverage"],
                "comprehension_score": info["comprehension_score"],
                "terminal_raw_comprehension": info["reward_components"]["terminal"][
                    "raw_comprehension"
                ],
                "episode_return": env.episode_return,
            }
        finally:
            env.close()

    q_zero = run_counterfactual(0.0)
    q_one = run_counterfactual(1.0)

    # Numerical counterfactual across the complete evidence -> belief -> acquired
    # information -> comprehension path.  Changing every legacy q from 0 to 1
    # must be observationally inert under ideal_accuracy semantics.
    assert q_zero == q_one
    assert [
        [event["true_value"] for event in step]
        for step in q_zero["evidence_trace"]
    ] == [[0.0], [1.0], []]
    assert q_zero["beliefs"][0:2] == [0.0, 1.0]
    assert q_zero["acquired_information"][0:2] == [0.0, 1.0]
    assert q_zero["information_coverage"] > 0.0
    assert (
        q_zero["comprehension_score"]
        == q_zero["terminal_raw_comprehension"]
    )


def test_v2_metrics_keep_frontier_cursor_and_information_separate() -> None:
    env = SentenceResourceRationalEnv(
        load_config(CONFIG_DIR / "ideal_accuracy_sanity.yaml")
    )
    env.reset(seed=14, options={"sentence_idx": 0})
    while bool(env.action_masks()[Action.SKIP]):
        env.step(Action.SKIP)
    env.step(Action.STOP)
    metrics = compute_behavior_metrics([env.get_episode_log()])

    assert metrics["frontier_coverage"]["value"] == 1.0
    assert metrics["cursor_position"]["value"] == 1.0
    assert metrics["information_coverage"]["value"] == 0.0
    assert metrics["comprehension_score"]["value"] == 0.0


def test_placeholder_threshold_hinge_is_non_degenerate() -> None:
    config = load_config(CONFIG_DIR / "ideal_rational_reader.yaml")
    sentences = load_sentences()
    qualities = np.asarray(
        [
            length_frequency_causal_placeholder(length, log_frequency)
            for sentence in sentences
            for length, log_frequency in zip(
                sentence["length"],
                sentence["log_frequency"],
                strict=True,
            )
        ]
    )
    has_preview = np.asarray(
        [value for sentence in sentences for value in sentence["has_preview"]],
        dtype=np.bool_,
    )
    understood = has_preview & (
        config.cognitive_bounds.preview_strength * qualities
        >= config.valuation.understood_threshold
    )
    ratio = float(np.mean(understood))
    assert 0.0 < ratio < 1.0
    assert np.unique(qualities).size > 100


def test_six_required_micro_task_classes_are_complete_and_bounded() -> None:
    expected = {
        "single_word_no_preview",
        "three_all_relevant",
        "one_valid_preview",
        "one_missing_preview",
        "one_low_relevance",
        "skip_then_regress",
    }
    assert expected <= set(list_micro_tasks())
    for name in expected:
        task = load_micro_task(name)
        word_count = len(task["words"])
        assert 1 <= word_count <= 8
        assert task["word_count"] == word_count
        for field in (
            "preview_quality",
            "has_preview",
            "task_relevance_weight",
            "read_evidence",
        ):
            assert len(task[field]) == word_count


def test_real_length_fixtures_preserve_frozen_source_fields() -> None:
    names = list_length_scaling_tasks()
    assert names == tuple(f"real_length_{length}" for length in range(2, 9))
    sources: set[str] = set()
    for expected_length, name in zip(range(2, 9), names, strict=True):
        task = load_micro_task(name)
        source = task["diagnostic_source"]
        sources.add(source["source_sentence_id"])
        assert task["word_count"] == expected_length
        assert source["window_length"] == expected_length
        assert source["dataset_sha256"] == (
            "100dcdfb32904029c0322dac96725f9268ae0d5105ae6ee2088a955fb31571f8"
        )
        recalculated = [
            length_frequency_causal_placeholder(length, log_frequency)
            for length, log_frequency in zip(
                task["length"], task["log_frequency"], strict=True
            )
        ]
        np.testing.assert_allclose(
            task["preview_quality"],
            recalculated,
            rtol=0.0,
            atol=0.0,
        )
        assert 0 < sum(task["has_preview"]) < expected_length
    assert len(sources) == 7
