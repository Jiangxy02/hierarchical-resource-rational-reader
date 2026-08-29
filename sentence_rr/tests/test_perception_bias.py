from __future__ import annotations

from numpy.random import default_rng
import pytest

from sentence_rr.configs.schema import CognitiveBoundsConfig
from sentence_rr.mechanisms.perception import sample_evidence


class _RngMustNotBeCalled:
    def normal(self, loc: float, scale: float) -> float:
        raise AssertionError(f"rng.normal was called with loc={loc}, scale={scale}")


def test_additive_clipped_is_biased_upward_for_low_truth() -> None:
    sample_count = 100_000
    low_rng = default_rng(20260828)
    high_rng = default_rng(20260828)
    low_sigma_mean = sum(
        sample_evidence(0.0, 0.05, low_rng, "additive_clipped")
        for _ in range(sample_count)
    ) / sample_count
    high_sigma_mean = sum(
        sample_evidence(0.0, 0.15, high_rng, "additive_clipped")
        for _ in range(sample_count)
    ) / sample_count

    assert low_sigma_mean > 0.0
    assert high_sigma_mean > low_sigma_mean


def test_logit_gaussian_has_no_clipping_bias_at_boundaries() -> None:
    bounds = CognitiveBoundsConfig(
        perception_noise_model="logit_gaussian",
        perception_noise_sigma=1.0,
    )
    low_rng = default_rng(301)
    high_rng = default_rng(302)
    low_samples = [
        sample_evidence(0.0, bounds.perception_noise_sigma, low_rng)
        for _ in range(20_000)
    ]
    high_samples = [
        sample_evidence(1.0, bounds.perception_noise_sigma, high_rng)
        for _ in range(20_000)
    ]

    # No draw is hard-clipped onto either boundary; the configured model tag is
    # carried by sigma through the same call shape used by the locked env.
    assert all(0.0 < value < 1.0 for value in low_samples)
    assert all(0.0 < value < 1.0 for value in high_samples)
    assert len(set(low_samples)) > 1
    assert len(set(high_samples)) > 1


@pytest.mark.parametrize("noise_model", ["additive_clipped", "logit_gaussian"])
@pytest.mark.parametrize("truth", [0.0, 0.12345678901234566, 1.0])
def test_both_models_are_exact_when_sigma_is_zero(
    noise_model: str,
    truth: float,
) -> None:
    result = sample_evidence(truth, 0.0, _RngMustNotBeCalled(), noise_model)
    assert result.hex() == truth.hex()


def test_invalid_noise_model_rejected() -> None:
    with pytest.raises(ValueError, match="perception_noise_model"):
        CognitiveBoundsConfig(perception_noise_model="truncated_cauchy")
    with pytest.raises(ValueError, match="perception_noise_model"):
        sample_evidence(0.5, 0.1, default_rng(1), "truncated_cauchy")
