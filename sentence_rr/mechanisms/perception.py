"""Perceptual evidence sampling for read and preview signals.

Two bounded models are available:

``additive_clipped``
    ``e = clip(q + Normal(0, sigma), 0, 1)``.  Hard clipping guarantees a
    bounded result but creates boundary atoms and moves the arithmetic mean
    toward the interior: upward near zero and downward near one.

``logit_gaussian``
    ``e = sigmoid(logit(clip(q, eps, 1-eps)) + Normal(0, sigma_logit))``.
    The transform is naturally bounded in ``(0, 1)`` and creates no hard-
    clipping atoms or truncation bias.  A logistic-normal variable is not, in
    general, exactly arithmetic-mean unbiased because sigmoid is nonlinear.
    Its logit-scale sigma is dimensionless and must be calibrated separately;
    the additive default ``0.1`` must not be copied to this model.
"""

from __future__ import annotations

from math import exp
from typing import Protocol

import numpy as np


ADDITIVE_CLIPPED = "additive_clipped"
LOGIT_GAUSSIAN = "logit_gaussian"
PERCEPTION_NOISE_MODELS = (ADDITIVE_CLIPPED, LOGIT_GAUSSIAN)
LOGIT_EPSILON = 1.0e-6


class PerceptionNoiseSigma(float):
    """Float-compatible sigma carrying its configured model to sampling calls.

    The environment's locked v1 call boundary passes only ``sigma`` into
    :func:`sample_evidence`.  Keeping the model tag on a float subclass lets the
    new configuration travel through that existing boundary without changing
    the environment file.  Multiplication preserves the tag for the configured
    SKIP noise multiplier.
    """

    noise_model: str

    def __new__(
        cls,
        value: float,
        noise_model: str = ADDITIVE_CLIPPED,
    ) -> PerceptionNoiseSigma:
        instance = super().__new__(cls, value)
        instance.noise_model = validate_noise_model(noise_model)
        return instance

    def __mul__(self, other: object) -> PerceptionNoiseSigma:
        result = super().__mul__(other)
        if result is NotImplemented:
            return NotImplemented
        return type(self)(float(result), self.noise_model)

    def __rmul__(self, other: object) -> PerceptionNoiseSigma:
        result = super().__rmul__(other)
        if result is NotImplemented:
            return NotImplemented
        return type(self)(float(result), self.noise_model)

    def __deepcopy__(self, memo: dict[int, object]) -> PerceptionNoiseSigma:
        del memo
        return type(self)(float(self), self.noise_model)

    def __reduce__(self) -> tuple[type[PerceptionNoiseSigma], tuple[float, str]]:
        return type(self), (float(self), self.noise_model)


class NormalRng(Protocol):
    """Minimal generator protocol required by :func:`sample_evidence`."""

    def normal(self, loc: float, scale: float) -> float:
        """Return one normal variate."""


def validate_noise_model(noise_model: object) -> str:
    """Return a supported model name or raise a precise configuration error."""

    if not isinstance(noise_model, str) or noise_model not in PERCEPTION_NOISE_MODELS:
        raise ValueError(
            "perception_noise_model must be one of "
            f"{PERCEPTION_NOISE_MODELS}; got {noise_model!r}"
        )
    return noise_model


def bind_noise_model(sigma: float, noise_model: str) -> PerceptionNoiseSigma:
    """Attach ``noise_model`` to a numerically float-compatible sigma value."""

    return PerceptionNoiseSigma(float(sigma), validate_noise_model(noise_model))


def _sample_additive_clipped(value: float, sigma: float, rng: NormalRng) -> float:
    """Sample ``clip(q + N(0,sigma), 0, 1)``.

    The output is in ``[0, 1]``.  Clipping is asymmetric near either boundary,
    so the mean is biased upward near zero and downward near one.
    """

    return float(np.clip(value + rng.normal(0.0, sigma), 0.0, 1.0))


def _sample_logit_gaussian(value: float, sigma: float, rng: NormalRng) -> float:
    """Sample ``sigmoid(logit(clip(q,eps,1-eps)) + N(0,sigma_logit))``.

    The output is naturally in ``(0, 1)`` and has neither hard clipping nor
    boundary atoms.  This removes clipping bias, although sigmoid's nonlinearity
    means the arithmetic expectation need not equal ``q`` exactly.  ``sigma``
    is on the logit scale and cannot be assigned the additive default ``0.1``
    without an explicit scale calibration.
    """

    interior = float(np.clip(value, LOGIT_EPSILON, 1.0 - LOGIT_EPSILON))
    log_odds = float(np.log(interior) - np.log1p(-interior))
    perturbed_log_odds = log_odds + float(rng.normal(0.0, sigma))
    if perturbed_log_odds >= 0.0:
        evidence = 1.0 / (1.0 + exp(-perturbed_log_odds))
    else:
        exponential = exp(perturbed_log_odds)
        evidence = exponential / (1.0 + exponential)
    # Extreme finite sigmas can underflow at machine precision even though the
    # mathematical sigmoid is open-bounded.  Preserve the documented invariant.
    return float(np.clip(evidence, np.finfo(np.float64).tiny, 1.0 - np.finfo(np.float64).eps))


def sample_evidence(
    true_value: float,
    sigma: float,
    rng: NormalRng,
    noise_model: str | None = None,
) -> float:
    """Sample bounded subjective evidence around ``true_value``.

    ``noise_model=None`` uses the model bound to ``sigma`` by the strict config,
    or ``additive_clipped`` for an ordinary float.  At ``sigma == 0`` both
    models deliberately avoid touching ``rng`` and return ``true_value`` itself,
    preserving exact equality rather than merely approximate equality.
    """

    value = float(true_value)
    noise_sigma = float(sigma)
    bound_model = getattr(sigma, "noise_model", ADDITIVE_CLIPPED)
    resolved_model = validate_noise_model(
        bound_model if noise_model is None else noise_model
    )
    if not np.isfinite(value):
        raise ValueError("true_value must be finite")
    if not np.isfinite(noise_sigma) or noise_sigma < 0.0:
        raise ValueError("sigma must be finite and >= 0")
    if not 0.0 <= value <= 1.0:
        raise ValueError("true_value must be in [0, 1]")
    if noise_sigma == 0.0:
        return true_value
    if resolved_model == ADDITIVE_CLIPPED:
        return _sample_additive_clipped(value, noise_sigma, rng)
    return _sample_logit_gaussian(value, noise_sigma, rng)
