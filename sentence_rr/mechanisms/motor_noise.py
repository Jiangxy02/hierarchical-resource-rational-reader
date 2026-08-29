"""Oculomotor landing noise is intentionally not implemented.

The current action space has no spatial landing-position representation, so a
genuine oculomotor landing-noise mechanism cannot be defined.  Flipping one
discrete action into another would be action noise, not landing noise, and is
therefore explicitly forbidden as a substitute.
"""

from __future__ import annotations

from typing import Any


def apply_oculomotor_landing_noise(*args: Any, **kwargs: Any) -> None:
    """Placeholder for a future model with spatially represented landings."""

    raise NotImplementedError(
        "oculomotor landing noise requires a spatial landing representation"
    )
