from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from sentence_rr.configs.schema import CognitiveBoundsConfig, load_config
from sentence_rr.envs.sentence_rr_env import Action, SentenceResourceRationalEnv
from sentence_rr.mechanisms.information import (
    FULL,
    PREVIEW,
    UNACQUIRED,
    acquired_information_value,
    posterior_belief,
    sample_preview_evidence_strength,
    update_information_level,
    validate_evidence_order,
    weighted_information_coverage,
)


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def _micro_config(name: str):
    config = load_config(CONFIG_DIR / "ideal_rational_reader.yaml")
    return replace(
        config,
        data={
            **config.data,
            "dataset_source": "micro",
            "micro_task_name": name,
        },
    )


class _FailingRng:
    def normal(self, loc: float, scale: float) -> float:
        raise AssertionError(f"rng.normal must not be called: loc={loc}, scale={scale}")


def test_all_words_initially_have_zero_acquired_information_despite_prior() -> None:
    env = SentenceResourceRationalEnv(_micro_config("single_word_no_preview"))
    _, info = env.reset(seed=7, options={"sentence_idx": 0})

    assert info["priors"] == [0.6]
    assert info["beliefs"] == [0.6]
    assert info["information_levels"] == [int(UNACQUIRED)]
    assert info["acquired_information"] == [0.0]
    assert info["information_coverage"] == 0.0
    assert info["comprehension_score"] == 0.0


def test_prior_posterior_and_acquired_information_are_distinct() -> None:
    assert posterior_belief(0.6, 0.25) == pytest.approx(0.7)
    assert acquired_information_value(
        UNACQUIRED,
        preview_strength=0.75,
        causal_preview_quality_i=0.8,
    ) == 0.0
    assert acquired_information_value(
        PREVIEW,
        preview_strength=0.75,
        causal_preview_quality_i=0.8,
    ) == pytest.approx(0.6)
    assert acquired_information_value(
        FULL,
        preview_strength=0.75,
        causal_preview_quality_i=0.8,
    ) == 1.0


def test_read_increases_information_coverage_and_full_maps_to_one() -> None:
    env = SentenceResourceRationalEnv(_micro_config("single_word_no_preview"))
    env.reset(seed=7, options={"sentence_idx": 0})
    _, _, _, _, info = env.step(Action.READ)

    assert info["information_levels"] == [int(FULL)]
    assert info["acquired_information"] == [1.0]
    assert info["information_coverage"] == 1.0
    assert info["beliefs"] == [1.0]


def test_skip_without_preview_adds_neither_evidence_nor_information() -> None:
    env = SentenceResourceRationalEnv(_micro_config("one_missing_preview"))
    env.reset(seed=8, options={"sentence_idx": 0})
    _, _, _, _, info = env.step(Action.SKIP)
    event = env.get_episode_log()["transitions"][-1]["evidence"][0]

    assert event["true_value"] == 0.0
    assert event["evidence"] == 0.0
    assert event["evidence_strength"] == 0.0
    assert info["information_levels"][0] == int(UNACQUIRED)
    assert info["information_coverage"] == 0.0


def test_preview_information_is_positive_but_strictly_less_than_read() -> None:
    skip_env = SentenceResourceRationalEnv(_micro_config("one_valid_preview"))
    skip_env.reset(seed=9, options={"sentence_idx": 0})
    _, _, _, _, skip_info = skip_env.step(Action.SKIP)

    read_env = SentenceResourceRationalEnv(_micro_config("one_valid_preview"))
    read_env.reset(seed=9, options={"sentence_idx": 0})
    _, _, _, _, read_info = read_env.step(Action.READ)

    preview_value = skip_info["acquired_information"][0]
    full_value = read_info["acquired_information"][0]
    assert preview_value == pytest.approx(0.75 * 0.75)
    assert 0.0 < preview_value < full_value == 1.0


def test_missing_preview_is_exact_zero_and_does_not_call_rng() -> None:
    evidence = sample_preview_evidence_strength(
        has_preview=False,
        preview_strength=0.75,
        causal_preview_quality_i=0.9,
        full_read_evidence=1.0,
        sigma=100.0,
        rng=_FailingRng(),
    )
    assert evidence == 0.0
    assert evidence.hex() == 0.0.hex()


def test_second_same_position_preview_does_not_add_information() -> None:
    first = update_information_level(UNACQUIRED, "SKIP", has_preview=True)
    second = update_information_level(first, "SKIP", has_preview=True)
    full_then_skip = update_information_level(FULL, "SKIP", has_preview=True)
    assert first is PREVIEW
    assert second is PREVIEW
    assert full_then_skip is FULL


def test_regress_upgrades_previously_skipped_word_to_full() -> None:
    env = SentenceResourceRationalEnv(_micro_config("skip_then_regress"))
    env.reset(seed=10, options={"sentence_idx": 0})
    env.step(Action.SKIP)
    assert env.information_levels[0] == int(PREVIEW)
    env.step(Action.READ)
    _, _, terminated, truncated, info = env.step(Action.REGRESS)

    assert not terminated and not truncated
    assert env.idx == 0
    assert info["information_levels"][0] == int(FULL)
    assert info["acquired_information"][0] == 1.0


def test_weighted_information_coverage_respects_low_relevance_word() -> None:
    coverage = weighted_information_coverage(
        [1.0, 0.0, 1.0],
        [1.0, 0.1, 1.0],
    )
    assert coverage == pytest.approx(2.0 / 2.1)


@pytest.mark.parametrize("value", [-0.01, 1.0, 1.01])
def test_preview_strength_has_strict_upper_bound(value: float) -> None:
    with pytest.raises(ValueError, match="preview_strength"):
        CognitiveBoundsConfig(preview_strength=value)


def test_preview_evidence_must_not_exceed_full_read_evidence() -> None:
    assert validate_evidence_order(0.4, 0.4) == (0.4, 0.4)
    with pytest.raises(ValueError, match="preview_evidence must be <="):
        validate_evidence_order(0.6, 0.5)
