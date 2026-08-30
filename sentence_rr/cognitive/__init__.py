"""Reading-task no-op cognitive scaffold exports."""

from typing import TYPE_CHECKING, Any

from sentence_rr.cognitive.config import (
    Core8Switches,
    CoreContractPin,
    PROFILE_NAMES,
    ReadingNoOpProfile,
    build_all_noop_profiles,
    build_noop_profile,
    clone_native_config,
)
from sentence_rr.cognitive.diagnostics import (
    normalize_episode_log,
    normalize_transition,
    normalize_value,
)

if TYPE_CHECKING:
    from sentence_rr.cognitive.adapter import ReadingNoOpAdapter, milliseconds_to_seconds


__all__ = [
    "Core8Switches",
    "CoreContractPin",
    "PROFILE_NAMES",
    "ReadingNoOpAdapter",
    "ReadingNoOpProfile",
    "build_all_noop_profiles",
    "build_noop_profile",
    "clone_native_config",
    "milliseconds_to_seconds",
    "normalize_episode_log",
    "normalize_transition",
    "normalize_value",
]


def __getattr__(name: str) -> Any:
    if name in {"ReadingNoOpAdapter", "milliseconds_to_seconds"}:
        from sentence_rr.cognitive.adapter import (
            ReadingNoOpAdapter,
            milliseconds_to_seconds,
        )

        exports = {
            "ReadingNoOpAdapter": ReadingNoOpAdapter,
            "milliseconds_to_seconds": milliseconds_to_seconds,
        }
        return exports[name]
    raise AttributeError(name)
