from pathlib import Path
import random

import numpy as np
import pytest
import torch

from sentence_rr.legacy.checkpoint_loader import load_legacy_ppo
from sentence_rr.legacy.run_legacy import (
    _apply_seed_after_checkpoint_load,
    _run_episode,
)


WT_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = (
    WT_ROOT
    / "step5/modules/rl_envs/sentence_read_v0319/pretrained_rl_model_weights"
    / "0410_sentence_read_v0319_more_plausible_regression_mechanism_v9"
    / "rl_model_150000000_steps.zip"
)


@pytest.fixture(scope="module")
def legacy_model_and_report():
    return load_legacy_ppo(CHECKPOINT, device="cpu", wt_root=WT_ROOT)


def test_legacy_checkpoint_loads(legacy_model_and_report):
    model, report = legacy_model_and_report

    assert report["load_path_used"] in {"A", "B"}
    assert report["total_parameters"] == 660_997
    assert report["model_seed_from_checkpoint"] == 42
    assert str(model.observation_space) == "Box(0.0, 1.0, (7,), float32)"
    assert str(model.action_space) == "Discrete(4)"
    np.testing.assert_allclose(
        report["fixed_input_logits"],
        [17.029284, 14.157189, 16.238279, -83.222336],
        rtol=0.0,
        atol=1e-4,
    )
    assert report["fixed_input_value"] == pytest.approx(75.166710, abs=1e-4)
    assert report["fixed_input_deterministic_action"] == 0
    strict = report["strict_state_dict_verification"]
    assert strict["policy_pth_keys_match"] is True
    assert strict["policy_pth_shapes_match"] is True
    assert strict["policy_pth_tensor_values_match"] is True
    assert strict["embedded_missing_keys"] == []
    assert strict["embedded_unexpected_keys"] == []


def test_legacy_seed_is_applied_after_checkpoint_load():
    model, report = load_legacy_ppo(CHECKPOINT, device="cpu", wt_root=WT_ROOT)
    assert report["model_seed_from_checkpoint"] == 42
    assert model.seed == 42

    def first_action_sequences(seed: int, episodes: int = 3) -> list[list[int]]:
        seed_calls, model_seed_before_apply = _apply_seed_after_checkpoint_load(
            model, seed
        )
        assert model_seed_before_apply is not None
        assert model.seed == seed
        assert seed_calls["random.seed"] == {"seed": seed, "called": True}
        assert seed_calls["numpy.random.seed"] == {"seed": seed, "called": True}
        assert seed_calls["torch.manual_seed"] == {"seed": seed, "called": True}
        assert seed_calls["model.set_random_seed"]["called"] is True

        from step5.modules.rl_envs.sentence_read_v0319.SentenceReadingEnv import (
            SentenceReadingEnv,
        )

        env = SentenceReadingEnv()
        sequences: list[list[int]] = []
        try:
            for episode_id in range(1, episodes + 1):
                episode_log, _ = _run_episode(
                    model,
                    env,
                    episode_id=episode_id,
                    seed=seed,
                    w_regression_cost=0.8,
                    deterministic=False,
                )
                sequences.append(episode_log["action_sequence"])
        finally:
            env.close()
        return sequences

    same_seed_first = first_action_sequences(123)
    same_seed_second = first_action_sequences(123)
    different_seed = first_action_sequences(124)

    assert same_seed_first == same_seed_second
    assert same_seed_first != different_seed


def test_legacy_env_runs_one_episode(legacy_model_and_report):
    model, _ = legacy_model_and_report
    from step5.modules.rl_envs.sentence_read_v0319.SentenceReadingEnv import (
        SentenceReadingEnv,
    )

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    env = SentenceReadingEnv()
    obs, reset_info = env.reset(
        seed=42,
        sentence_idx=0,
        episode_id=1,
        params={"w_regression_cost": 0.8},
    )
    assert reset_info == {}

    terminated = False
    truncated = False
    steps = 0
    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = env.step(int(np.asarray(action).item()))
        steps += 1
        assert steps <= env.ep_len

    episode_log = env.get_episode_log()
    env.close()

    assert terminated is True
    assert episode_log["episode_id"] == 1
    assert episode_log["sentence_id"] == 0
    assert episode_log["sentence_len"] == len(episode_log["words"])
    assert episode_log["sentence_content"]
    assert episode_log["participant_id"] == "SIM"
    assert episode_log["words"]
    required_word_fields = {
        "word",
        "word_clean",
        "word_id",
        "length",
        "frequency_per_million",
        "log_frequency",
        "difficulty",
        "predictability",
        "logit_predictability",
        "is_first_pass_skip",
        "is_regression_target",
    }
    assert required_word_fields <= episode_log["words"][0].keys()
