from __future__ import annotations

from pathlib import Path

import pytest

from sentence_rr.evaluation.baseline_policies import evaluate_baselines


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
CONFIG_NAMES = (
    "mechanism_v1_ordinary.yaml",
    "mechanism_v1_time_pressure.yaml",
)


@pytest.fixture(scope="module")
def baseline_results() -> dict[str, dict]:
    """Evaluate the locked 60-sentence calibration set once per task."""

    return {
        config_name: evaluate_baselines(
            CONFIG_DIR / config_name,
            split="train",
            num_sentences=60,
            seed=42,
        )
        for config_name in CONFIG_NAMES
    }


def test_reading_beats_immediate_stop(baseline_results: dict[str, dict]) -> None:
    for result in baseline_results.values():
        policies = result["policies"]
        assert (
            policies["all_read"]["mean_return"]
            > policies["immediate_stop"]["mean_return"]
        )


def test_selective_skip_beats_pure_policies(
    baseline_results: dict[str, dict],
) -> None:
    for result in baseline_results.values():
        policies = result["policies"]
        selective = policies["selective_skip"]["mean_return"]
        assert selective > policies["all_read"]["mean_return"]
        assert selective > policies["all_skip"]["mean_return"]


def test_all_skip_does_not_dominate(baseline_results: dict[str, dict]) -> None:
    for result in baseline_results.values():
        policies = result["policies"]
        stop_return = policies["immediate_stop"]["mean_return"]
        read_return = policies["all_read"]["mean_return"]
        skip_return = policies["all_skip"]["mean_return"]
        assert skip_return - read_return <= 0.25 * (read_return - stop_return)
