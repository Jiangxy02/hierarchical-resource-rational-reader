"""Finite-lattice information accounting for the ideal reader semantics.

Four quantities are deliberately distinct:

``prior_i``
    The expectation for word ``i`` before it is read, based only on left-side
    context.  A prior is a belief, not information acquired during the episode.

``evidence_strength``
    The bounded strength actually delivered by the current READ, REGRESS, or
    SKIP action.  The posterior update is
    ``posterior_belief_i = prior_i + evidence_strength * (1 - prior_i)``.

``posterior_belief_i``
    The belief after accumulating the action evidence.  It is useful for
    diagnostics and future belief-dependent mechanisms, but v2 comprehension
    is not computed from it.

``acquired_information_i``
    A value derived from the finite level lattice ``{0, 1, 2}``: level 0 maps
    to 0, preview level 1 maps to
    ``preview_strength * causal_preview_quality_i``, and full level 2 maps to
    1.  READ and REGRESS set level 2.  A SKIP sets level 1 only when a preview
    exists and the prior level is 0.

Repeated SKIP at the same relative word position leaves level 1 or 2 unchanged.
This is an explicit modelling assumption: a second parafoveal glimpse from the
same relative position supplies no additional acquired information.  The rule
keeps the state space finite and must not be replaced by repeated continuous
accumulation without changing the environment semantics version.
"""

from __future__ import annotations

from enum import IntEnum
import math
from typing import Iterable, Protocol

import numpy as np

from sentence_rr.mechanisms.perception import sample_evidence


class InformationLevel(IntEnum):
    """Finite acquired-information states for one word."""

    UNACQUIRED = 0
    PREVIEW = 1
    FULL = 2


UNACQUIRED = InformationLevel.UNACQUIRED
PREVIEW = InformationLevel.PREVIEW
FULL = InformationLevel.FULL


class NormalRng(Protocol):
    """Minimal RNG interface needed for noisy preview evidence."""

    def normal(self, loc: float, scale: float) -> float:
        """Return one normal variate."""


def _unit_interval(name: str, value: object) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite value in [0, 1]; got {value!r}")
    try:
        normalized = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must be a finite value in [0, 1]; got {value!r}"
        ) from exc
    if not math.isfinite(normalized) or not 0.0 <= normalized <= 1.0:
        raise ValueError(f"{name} must be a finite value in [0, 1]; got {value!r}")
    return normalized


def validate_preview_strength(preview_strength: object) -> float:
    """Return a valid preview multiplier, enforcing ``0 <= strength < 1``."""

    strength = _unit_interval("preview_strength", preview_strength)
    if strength >= 1.0:
        raise ValueError("preview_strength must satisfy 0 <= preview_strength < 1")
    return strength


def posterior_belief(prior_i: float, evidence_strength: float) -> float:
    """Compute ``prior_i + evidence_strength * (1 - prior_i)``.

    ``prior_i`` must contain only a pre-action, left-context expectation.
    Passing acquired-information coverage as the prior is a semantic error even
    when the numeric value happens to lie in the valid interval.
    """

    prior = _unit_interval("prior_i", prior_i)
    evidence = _unit_interval("evidence_strength", evidence_strength)
    return float(prior + evidence * (1.0 - prior))


def length_frequency_causal_placeholder(
    word_length: int | float,
    log_frequency: float,
) -> float:
    """Return a monotone bounded preview-quality placeholder.

    The fixed mapping is

    ``0.05 + 0.90 * sigmoid(0.85*(log_frequency-2) - 0.35*(length-4))``.

    It depends only on word length and unigram log frequency, both available
    without right-side context.  Shorter and more frequent words therefore
    receive strictly higher quality, all else equal.  This is a provisional
    placeholder pending causal-LM preprocessing; it is not an empirical
    estimate of human parafoveal preview quality.
    """

    if isinstance(word_length, bool) or not isinstance(
        word_length, (int, float, np.integer, np.floating)
    ):
        raise ValueError("word_length must be a finite number >= 0")
    length = float(word_length)
    frequency = float(log_frequency)
    if not math.isfinite(length) or length < 0.0:
        raise ValueError("word_length must be a finite number >= 0")
    if not math.isfinite(frequency):
        raise ValueError("log_frequency must be finite")
    logit = 0.85 * (frequency - 2.0) - 0.35 * (length - 4.0)
    if logit >= 0.0:
        sigmoid = 1.0 / (1.0 + math.exp(-logit))
    else:
        exponential = math.exp(logit)
        sigmoid = exponential / (1.0 + exponential)
    return float(0.05 + 0.90 * sigmoid)


def validate_evidence_order(
    preview_evidence: float,
    full_read_evidence: float,
) -> tuple[float, float]:
    """Validate that preview evidence never exceeds full-read evidence."""

    preview = _unit_interval("preview_evidence", preview_evidence)
    full = _unit_interval("full_read_evidence", full_read_evidence)
    if preview > full:
        raise ValueError(
            "preview_evidence must be <= full_read_evidence for the same word; "
            f"got preview_evidence={preview}, full_read_evidence={full}"
        )
    return preview, full


def sample_preview_evidence_strength(
    *,
    has_preview: bool,
    preview_strength: float,
    causal_preview_quality_i: float,
    full_read_evidence: float,
    sigma: float,
    rng: NormalRng,
) -> float:
    """Sample bounded preview evidence, with a strict missing-preview zero.

    When ``has_preview`` is false, this function returns exactly ``0.0`` before
    calling :func:`sample_evidence`; consequently no noise is added and ``rng``
    is never touched.  Otherwise noise is applied to preview quality and the
    result is multiplied by ``preview_strength``.  The result is hard-validated
    against the full-read evidence available for the same word.
    """

    if type(has_preview) is not bool:
        raise ValueError("has_preview must be bool")
    strength = validate_preview_strength(preview_strength)
    if not has_preview:
        return 0.0
    quality = _unit_interval("causal_preview_quality_i", causal_preview_quality_i)
    full = _unit_interval("full_read_evidence", full_read_evidence)
    sampled_quality = sample_evidence(quality, sigma, rng)
    preview = strength * sampled_quality
    validate_evidence_order(preview, full)
    return float(preview)


def update_information_level(
    current_level: int | InformationLevel,
    action: str,
    *,
    has_preview: bool,
) -> InformationLevel:
    """Apply one action to the finite information lattice.

    READ and REGRESS always produce ``FULL``.  SKIP produces ``PREVIEW`` only
    for an available preview at an ``UNACQUIRED`` word.  In particular, SKIP on
    a word already at ``PREVIEW`` or ``FULL`` is an exact no-op: the same
    relative-position glimpse is not counted twice.
    """

    try:
        level = InformationLevel(int(current_level))
    except (TypeError, ValueError) as exc:
        raise ValueError("current_level must be one of 0, 1, or 2") from exc
    if type(has_preview) is not bool:
        raise ValueError("has_preview must be bool")
    normalized_action = str(action).upper()
    if normalized_action in {"READ", "REGRESS"}:
        return FULL
    if normalized_action == "SKIP":
        if level is UNACQUIRED and has_preview:
            return PREVIEW
        return level
    raise ValueError("action must be READ, SKIP, or REGRESS")


def acquired_information_value(
    level: int | InformationLevel,
    *,
    preview_strength: float,
    causal_preview_quality_i: float,
) -> float:
    """Map one lattice level to ``0``, preview strength×quality, or ``1``."""

    try:
        normalized_level = InformationLevel(int(level))
    except (TypeError, ValueError) as exc:
        raise ValueError("level must be one of 0, 1, or 2") from exc
    strength = validate_preview_strength(preview_strength)
    quality = _unit_interval("causal_preview_quality_i", causal_preview_quality_i)
    if normalized_level is UNACQUIRED:
        return 0.0
    if normalized_level is PREVIEW:
        return float(strength * quality)
    return 1.0


def acquired_information_values(
    levels: Iterable[int | InformationLevel],
    *,
    preview_strength: float,
    causal_preview_qualities: Iterable[float],
) -> np.ndarray:
    """Vectorize :func:`acquired_information_value` as ``float64``."""

    normalized_levels = list(levels)
    qualities = list(causal_preview_qualities)
    if len(normalized_levels) != len(qualities):
        raise ValueError("levels and causal_preview_qualities must have equal length")
    return np.asarray(
        [
            acquired_information_value(
                level,
                preview_strength=preview_strength,
                causal_preview_quality_i=quality,
            )
            for level, quality in zip(normalized_levels, qualities, strict=True)
        ],
        dtype=np.float64,
    )


def weighted_information_coverage(
    acquired_values: Iterable[float],
    task_relevance_weights: Iterable[float],
) -> float:
    """Compute ``sum(w_i*acquired_i) / sum(w_i)`` with positive weights."""

    acquired = np.asarray(list(acquired_values), dtype=np.float64)
    weights = np.asarray(list(task_relevance_weights), dtype=np.float64)
    if acquired.ndim != 1 or weights.ndim != 1 or acquired.size != weights.size:
        raise ValueError("acquired_values and task_relevance_weights must align")
    if acquired.size == 0:
        raise ValueError("information coverage requires at least one word")
    if not np.all(np.isfinite(acquired)) or np.any(acquired < 0.0) or np.any(
        acquired > 1.0
    ):
        raise ValueError("acquired_values must be finite and in [0, 1]")
    if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
        raise ValueError("task_relevance_weights must be finite and >= 0")
    denominator = float(np.sum(weights))
    if denominator <= 0.0:
        raise ValueError("task_relevance_weights must have a positive sum")
    return float(np.dot(weights, acquired) / denominator)
