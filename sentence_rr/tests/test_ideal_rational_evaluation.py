from __future__ import annotations

import pytest

from sentence_rr.evaluation.ideal_rational import (
    _cohens_d,
    _describe,
    estimate_empirical_threshold,
)


def test_empirical_threshold_recovers_separable_action_boundary() -> None:
    records = [
        {"q": 0.1, "has_preview": True, "action": "READ"},
        {"q": 0.4, "has_preview": True, "action": "READ"},
        {"q": 0.7, "has_preview": True, "action": "SKIP"},
        {"q": 0.9, "has_preview": True, "action": "SKIP"},
        {"q": 0.95, "has_preview": False, "action": "READ"},
    ]
    result = estimate_empirical_threshold(records)
    assert result["estimated_q_threshold"] == pytest.approx(0.55)
    assert result["fit_accuracy"] == 1.0
    assert result["states"] == 4


def test_distribution_and_cohens_d_are_explicit_for_empty_group() -> None:
    assert _describe([])["mean"] is None
    assert _cohens_d([], [0.1, 0.2]) is None


def test_cohens_d_uses_skip_minus_read_direction() -> None:
    assert _cohens_d([0.8, 0.9], [0.1, 0.2]) > 0.0
