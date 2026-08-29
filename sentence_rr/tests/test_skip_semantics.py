from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from sentence_rr.configs.schema import load_config
from sentence_rr.envs.sentence_rr_env import Action, SentenceResourceRationalEnv


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def _v1_config():
    config = load_config(CONFIG_DIR / "mechanism_v1_ordinary.yaml")
    return replace(
        config,
        cognitive_bounds=replace(
            config.cognitive_bounds,
            perception_noise_sigma=0.0,
            memory_retention_lambda=1.0,
        ),
    )


def _v2_micro_config(name: str):
    config = load_config(CONFIG_DIR / "ideal_rational_reader.yaml")
    return replace(
        config,
        data={
            **config.data,
            "dataset_source": "micro",
            "micro_task_name": name,
        },
    )


def test_v1_skip_moves_two_and_keeps_free_landing_read() -> None:
    env = SentenceResourceRationalEnv(_v1_config())
    env.reset(seed=1, options={"sentence_idx": 0})
    _, _, terminated, truncated, info = env.step(Action.SKIP)
    transition = env.get_episode_log()["transitions"][-1]

    assert env.environment_semantics_version == "v1"
    assert env.idx == 1
    assert [event["level"] for event in transition["evidence"]] == [
        "preview",
        "read",
    ]
    assert info["information_levels"][1] == 2
    assert not terminated and not truncated


def test_v2_skip_moves_one_and_never_adds_landing_read() -> None:
    env = SentenceResourceRationalEnv(_v2_micro_config("one_valid_preview"))
    env.reset(seed=1, options={"sentence_idx": 0})
    _, _, terminated, truncated, info = env.step(Action.SKIP)
    transition = env.get_episode_log()["transitions"][-1]

    assert env.environment_semantics_version == "v2_ideal"
    assert env.idx == 0
    assert [event["level"] for event in transition["evidence"]] == ["preview"]
    assert info["information_levels"] == [1, 0]
    assert info["beliefs"][1] == 0.0
    assert not terminated and not truncated


def test_frontier_is_monotone_but_cursor_can_decrease_after_regress() -> None:
    env = SentenceResourceRationalEnv(_v2_micro_config("three_all_relevant"))
    env.reset(seed=2, options={"sentence_idx": 0})
    _, _, _, _, first = env.step(Action.READ)
    _, _, _, _, second = env.step(Action.READ)
    _, _, _, _, regressed = env.step(Action.REGRESS)

    assert first["frontier_coverage"] == 1.0 / 3.0
    assert second["frontier_coverage"] == 2.0 / 3.0
    assert regressed["frontier_coverage"] == second["frontier_coverage"]
    assert regressed["cursor_position"] < second["cursor_position"]


def test_all_skip_reaches_end_without_automatic_comprehension() -> None:
    config = load_config(CONFIG_DIR / "ideal_accuracy_sanity.yaml")
    env = SentenceResourceRationalEnv(config)
    env.reset(seed=3, options={"sentence_idx": 0})
    frontier_values: list[float] = []
    while bool(env.action_masks()[Action.SKIP]):
        _, _, terminated, truncated, info = env.step(Action.SKIP)
        assert not terminated and not truncated
        frontier_values.append(float(info["frontier_coverage"]))

    assert np.all(np.diff(frontier_values) >= 0.0)
    assert info["frontier_coverage"] == 1.0
    assert info["cursor_position"] == 1.0
    assert info["information_levels"] == [0] * env.sentence_len
    assert info["acquired_information"] == [0.0] * env.sentence_len
    assert info["information_coverage"] == 0.0
    assert info["comprehension_score"] == 0.0
    _, _, terminated, truncated, final_info = env.step(Action.STOP)
    assert terminated and not truncated
    assert final_info["reward_components"]["terminal"]["raw_comprehension"] == 0.0
