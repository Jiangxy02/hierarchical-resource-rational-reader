from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gymnasium")

from sentence_rr.cognitive import (
    ReadingNoOpAdapter,
    build_noop_profile,
    normalize_episode_log,
    normalize_transition,
)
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
            "micro_task_name": "skip_then_regress",
        },
    )


def test_noop_adapter_matches_native_v2_trace_exactly() -> None:
    config = _v2_config()
    baseline = SentenceResourceRationalEnv(config)
    wrapped = ReadingNoOpAdapter(
        SentenceResourceRationalEnv(config),
        build_noop_profile("legacy_equivalent", config),
    )

    baseline_observation, baseline_info = baseline.reset(
        seed=17,
        options={"sentence_idx": 0},
    )
    wrapped_observation, wrapped_info = wrapped.reset(
        seed=17,
        options={"sentence_idx": 0},
    )

    np.testing.assert_array_equal(baseline_observation, wrapped_observation)
    assert normalize_transition(
        baseline_observation,
        0.0,
        False,
        False,
        baseline_info,
    ) == normalize_transition(
        wrapped_observation,
        0.0,
        False,
        False,
        wrapped_info,
    )

    for action in (Action.SKIP, Action.READ, Action.REGRESS, Action.STOP):
        baseline_result = baseline.step(action)
        wrapped_result = wrapped.step(action)
        for baseline_value, wrapped_value in zip(
            baseline_result,
            wrapped_result,
            strict=True,
        ):
            if isinstance(baseline_value, np.ndarray):
                np.testing.assert_array_equal(baseline_value, wrapped_value)
            elif isinstance(baseline_value, dict):
                assert normalize_transition(
                    baseline_result[0],
                    baseline_result[1],
                    baseline_result[2],
                    baseline_result[3],
                    baseline_value,
                ) == normalize_transition(
                    wrapped_result[0],
                    wrapped_result[1],
                    wrapped_result[2],
                    wrapped_result[3],
                    wrapped_value,
                )
            else:
                assert baseline_value == wrapped_value

    assert normalize_episode_log(baseline.get_episode_log()) == normalize_episode_log(
        wrapped.get_native_episode_log()
    )
    assert normalize_episode_log(wrapped.get_trace())[-1]["native_step"] == (
        normalize_episode_log(wrapped.get_native_episode_log())["transitions"][-1]
    )
