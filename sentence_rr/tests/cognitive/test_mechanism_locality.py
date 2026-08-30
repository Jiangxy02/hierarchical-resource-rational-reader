from __future__ import annotations

import math
from pathlib import Path

from sentence_rr.cognitive import (
    PROFILE_NAMES,
    build_all_noop_profiles,
    milliseconds_to_seconds,
)
from sentence_rr.configs.schema import load_config


CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def test_all_noop_profiles_clone_native_config_without_enabling_core8() -> None:
    config = load_config(CONFIG_DIR / "mechanism_v1_ordinary.yaml")
    profiles = build_all_noop_profiles(config)

    assert tuple(profiles) == PROFILE_NAMES
    for name in PROFILE_NAMES:
        profile = profiles[name]
        assert profile.native_config == config
        assert profile.native_config is not config
        assert profile.native_config.cognitive_bounds is not config.cognitive_bounds
        assert all(active is False for active in profile.core8.as_dict().values())
        assert profile.contract_pin.branch == "feat/contract-v1-noop"
        assert profile.contract_pin.contract_version == "1.0"
        assert profile.contract_pin.core_commit == "PENDING_PHASE_1_FREEZE"


def test_elapsed_seconds_conversion_is_pure_millisecond_mapping() -> None:
    assert math.isclose(milliseconds_to_seconds(225), 0.225)
    assert math.isclose(milliseconds_to_seconds(235), 0.235)
    assert math.isclose(milliseconds_to_seconds(275), 0.275)
