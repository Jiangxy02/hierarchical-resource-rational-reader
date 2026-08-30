"""No-op profile definitions for the reading-task unified-Core scaffold."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field

from sentence_rr.configs.schema import ExperimentConfig


PROFILE_NAMES = (
    "legacy_equivalent",
    "cognitive_ideal",
    "cognitive_bounded",
)


@dataclass(frozen=True)
class CoreContractPin:
    """Pinned governance contract metadata before shared-Core import exists."""

    branch: str = "feat/contract-v1-noop"
    contract_version: str = "1.0"
    core_commit: str = "PENDING_PHASE_1_FREEZE"


@dataclass(frozen=True)
class Core8Switches:
    """All shared mechanisms stay off during the reading no-op phase."""

    P1: bool = False
    P2: bool = False
    B1: bool = False
    B2: bool = False
    R1: bool = False
    R2: bool = False
    E1: bool = False
    E2: bool = False

    def as_dict(self) -> dict[str, bool]:
        return {
            "P1": self.P1,
            "P2": self.P2,
            "B1": self.B1,
            "B2": self.B2,
            "R1": self.R1,
            "R2": self.R2,
            "E1": self.E1,
            "E2": self.E2,
        }

    def enabled(self) -> tuple[str, ...]:
        return tuple(name for name, active in self.as_dict().items() if active)


@dataclass
class ReadingNoOpProfile:
    """Branch-local future profile name plus a cloned native config."""

    name: str
    native_config: ExperimentConfig
    contract_pin: CoreContractPin = field(default_factory=CoreContractPin)
    core8: Core8Switches = field(default_factory=Core8Switches)

    def __post_init__(self) -> None:
        if self.name not in PROFILE_NAMES:
            raise ValueError(
                f"profile name must be one of {PROFILE_NAMES}; got {self.name!r}"
            )
        if self.core8.enabled():
            raise ValueError(
                "reading no-op profiles must keep all Core-8 mechanisms disabled"
            )


def clone_native_config(config: ExperimentConfig) -> ExperimentConfig:
    """Deep-copy the native config so no-op profiles never mutate the caller."""

    if not isinstance(config, ExperimentConfig):
        raise TypeError("config must be an ExperimentConfig")
    return deepcopy(config)


def build_noop_profile(name: str, native_config: ExperimentConfig) -> ReadingNoOpProfile:
    """Build one Phase-1 profile without changing native reading semantics."""

    return ReadingNoOpProfile(
        name=name,
        native_config=clone_native_config(native_config),
    )


def build_all_noop_profiles(
    native_config: ExperimentConfig,
) -> dict[str, ReadingNoOpProfile]:
    """Build all reserved Phase-1 profile names over the same native baseline."""

    return {
        profile_name: build_noop_profile(profile_name, native_config)
        for profile_name in PROFILE_NAMES
    }
