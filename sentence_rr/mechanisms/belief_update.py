"""Bounded evidence accumulation without certainty shortcuts."""

from __future__ import annotations

import math


def update_belief(belief: float, evidence: float, gain: float) -> float:
    """Return one incremental belief update.

    The locked update is

    ``b_new = clip(b + gain * (1 - b) * evidence, 0, 1)``.

    ``belief`` is the current comprehension belief, ``evidence`` is the noisy
    read- or preview-level evidence, and ``gain`` is ``read_gain`` for a
    fixation (including regressions and a SKIP landing) or ``skip_gain`` for
    the word crossed by a SKIP.  Belief and evidence lie in ``[0, 1]`` and
    gain lies in ``(0, 1]``.
    """

    current = float(belief)
    observed = float(evidence)
    update_gain = float(gain)
    if not all(math.isfinite(value) for value in (current, observed, update_gain)):
        raise ValueError("belief, evidence, and gain must be finite")
    if not 0.0 <= current <= 1.0:
        raise ValueError("belief must be in [0, 1]")
    if not 0.0 <= observed <= 1.0:
        raise ValueError("evidence must be in [0, 1]")
    if not 0.0 < update_gain <= 1.0:
        raise ValueError("gain must be in (0, 1]")
    return min(1.0, max(0.0, current + update_gain * (1.0 - current) * observed))
