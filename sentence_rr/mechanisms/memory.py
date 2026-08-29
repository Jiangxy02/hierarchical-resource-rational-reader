"""Capacity-limited working memory and action-independent belief decay."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable

import numpy as np


class WorkingMemory:
    """An LRU set containing the most recently evidenced word indices."""

    def __init__(self, capacity: int) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise ValueError("capacity must be an integer >= 1")
        self.capacity = capacity
        self._entries: OrderedDict[int, None] = OrderedDict()

    def access(self, index: int) -> None:
        """Mark ``index`` most recent, evicting the least recent if necessary."""

        if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
            raise ValueError("working-memory indices must be integers")
        normalized = int(index)
        if normalized < 0:
            raise ValueError("working-memory indices must be >= 0")
        self._entries.pop(normalized, None)
        self._entries[normalized] = None
        if len(self._entries) > self.capacity:
            self._entries.popitem(last=False)

    def clear(self) -> None:
        """Remove every working-memory entry."""

        self._entries.clear()

    @property
    def indices(self) -> tuple[int, ...]:
        """Return LRU-to-MRU indices as an immutable tuple."""

        return tuple(self._entries)

    def __contains__(self, index: object) -> bool:
        return index in self._entries

    def __len__(self) -> int:
        return len(self._entries)


def decay_step(
    beliefs: np.ndarray,
    wm_indices: Iterable[int],
    protected_index: int | None,
    lambda_: float,
    exponent: float,
) -> np.ndarray:
    """Apply exactly one memory-decay cycle in place and return ``beliefs``.

    For every word other than ``protected_index``, the multiplier is
    ``lambda_`` when the word is in the current working-memory LRU and
    ``lambda_ ** exponent`` otherwise.  ``protected_index`` is the cursor index
    *after this step's movement*.  A step without a newly fixated cursor (most
    importantly STOP) passes ``None`` and therefore protects no word.

    The function is action-agnostic.  With ``lambda_ == 1`` it is an exact
    no-op.  For a fixed access/evidence sequence, a larger LRU capacity yields
    elementwise non-decreasing final beliefs when ``lambda_`` is in ``[0, 1]``
    and ``exponent >= 1``; this claim does not cover policies whose actions
    change in response to changed observations.
    """

    if not isinstance(beliefs, np.ndarray) or beliefs.ndim != 1:
        raise ValueError("beliefs must be a one-dimensional numpy array")
    retention = float(lambda_)
    decay_exponent = float(exponent)
    if not np.isfinite(retention) or not 0.0 <= retention <= 1.0:
        raise ValueError("lambda_ must be finite and in [0, 1]")
    if not np.isfinite(decay_exponent) or decay_exponent < 1.0:
        raise ValueError("exponent must be finite and >= 1")
    if protected_index is not None and not 0 <= int(protected_index) < beliefs.size:
        raise ValueError("protected_index must be None or a valid belief index")

    if retention == 1.0 or beliefs.size == 0:
        return beliefs

    wm_set = {int(index) for index in wm_indices}
    outside_multiplier = retention**decay_exponent
    for index in range(beliefs.size):
        if protected_index is not None and index == int(protected_index):
            continue
        multiplier = retention if index in wm_set else outside_multiplier
        beliefs[index] *= multiplier
    np.clip(beliefs, 0.0, 1.0, out=beliefs)
    return beliefs
