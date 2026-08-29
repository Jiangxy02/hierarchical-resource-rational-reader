"""Strict, typed configuration for the sentence resource-rational model.

Two cognitive defaults reuse values already present in this repository:
``perception_noise_sigma=0.1`` comes from ``NOISY_OBS_SIGMA`` in
``step5/modules/rl_envs/sentence_read_v0319/Constants.py``, and
``memory_capacity_k=4`` comes from ``short_term_memory.capacity`` in
``step5/config.yaml``.  The remaining unfitted cognitive and valuation defaults
are provisional unless a field is fixed by the v1 interface.  Task and training
settings remain separate so optimizer choices cannot be mistaken for cognitive
mechanisms.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Mapping

import math
import yaml

from sentence_rr.mechanisms.perception import (
    ADDITIVE_CLIPPED,
    bind_noise_model,
    validate_noise_model,
)


ENVIRONMENT_SEMANTICS_VERSIONS = ("v1", "v2_ideal")
ENV_VERSION_BY_SEMANTICS = {
    "v1": "srr-env-v1",
    "v2_ideal": "srr-env-v2",
}
OBSERVATION_SCHEMA_VERSION_BY_SEMANTICS = {
    "v1": "srr-obs-v1",
    "v2_ideal": "srr-obs-v2",
}
# Backward-compatible names used by v1-only callers.
ENV_VERSION = ENV_VERSION_BY_SEMANTICS["v1"]
OBSERVATION_SCHEMA_VERSION = OBSERVATION_SCHEMA_VERSION_BY_SEMANTICS["v1"]
PREVIEW_QUALITY_SOURCES = (
    "none",
    "length_frequency_causal_placeholder",
    "legacy_bidirectional_q",
)
EVIDENCE_SOURCES = (
    "bidirectional_bert_ranked_integration",
    "causal_left_context",
    "ideal_full_read",
)
TRAINING_ALGORITHMS = ("PPO", "MaskablePPO")
DATASET_SOURCES = ("processed", "micro")

DEFAULT_DATA: dict[str, Any] = {
    "dataset_source": "processed",
    "dataset_path": (
        "step5/modules/rl_envs/sentence_read_v0319/assets/"
        "sentences_dataset_processed.json"
    ),
    "split_manifest_path": (
        "sentence_rr/data/splits/split_manifest_seed20260828.json"
    ),
    "split_seed": 20260828,
    "micro_task_name": None,
}


def _is_real(value: object) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool)


def _require_real(name: str, value: object) -> float:
    if not _is_real(value) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite real number; got {value!r}")
    return float(value)


def _require_bool(name: str, value: object) -> None:
    if type(value) is not bool:
        raise ValueError(f"{name} must be bool; got {value!r}")


def _require_positive_int(name: str, value: object, *, allow_zero: bool = False) -> None:
    lower = 0 if allow_zero else 1
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < lower:
        relation = ">= 0" if allow_zero else ">= 1"
        raise ValueError(f"{name} must be an integer {relation}; got {value!r}")


@dataclass(eq=True)
class CognitiveBoundsConfig:
    """Cognitive mechanism bounds and their provenance.

    ``perception_noise_model='additive_clipped'`` implements
    ``clip(q + Normal(0, sigma), 0, 1)``.  It is closed-bounded but has
    asymmetric clipping bias near 0 and 1.  ``'logit_gaussian'`` implements
    ``sigmoid(logit(clip(q, eps, 1-eps)) + Normal(0, sigma_logit))``.  It is
    open-bounded and avoids hard-clipping bias/atoms, although the nonlinear
    sigmoid does not guarantee exact arithmetic-mean unbiasedness.

    ``perception_noise_sigma=0.1`` is inherited from ``NOISY_OBS_SIGMA`` in
    ``step5/modules/rl_envs/sentence_read_v0319/Constants.py`` and applies only
    to the additive model.  Logit-Gaussian sigma is dimensionless and on a
    different scale; it must be calibrated and must not inherit ``0.1`` merely
    because that is the additive default.
    ``memory_capacity_k=4`` is inherited from ``short_term_memory.capacity`` in
    ``step5/config.yaml``.  ``skip_noise_multiplier``, ``read_gain``,
    ``skip_gain``, ``preview_strength``, ``memory_retention_lambda``, and
    ``out_of_memory_decay_exponent`` remain provisional.
    """

    perception_noise_sigma: float = 0.1
    perception_noise_model: str = ADDITIVE_CLIPPED
    skip_noise_multiplier: float = 2.0
    memory_capacity_k: int = 4
    memory_retention_lambda: float = 0.98
    out_of_memory_decay_exponent: float = 3.0
    perceptual_span_words: int = 1
    read_gain: float = 0.8
    skip_gain: float = 0.35
    preview_strength: float = 0.35

    def __post_init__(self) -> None:
        sigma = _require_real("perception_noise_sigma", self.perception_noise_sigma)
        if sigma < 0.0:
            raise ValueError("perception_noise_sigma must be >= 0")
        noise_model = validate_noise_model(self.perception_noise_model)
        self.perception_noise_sigma = bind_noise_model(sigma, noise_model)

        multiplier = _require_real("skip_noise_multiplier", self.skip_noise_multiplier)
        if multiplier < 1.0:
            raise ValueError("skip_noise_multiplier must be >= 1")

        _require_positive_int("memory_capacity_k", self.memory_capacity_k)

        retention = _require_real("memory_retention_lambda", self.memory_retention_lambda)
        if not 0.0 <= retention <= 1.0:
            raise ValueError("memory_retention_lambda must be in [0, 1]")

        exponent = _require_real(
            "out_of_memory_decay_exponent", self.out_of_memory_decay_exponent
        )
        if exponent < 1.0:
            raise ValueError("out_of_memory_decay_exponent must be >= 1")

        if (
            isinstance(self.perceptual_span_words, bool)
            or not isinstance(self.perceptual_span_words, Integral)
            or int(self.perceptual_span_words) != 1
        ):
            raise ValueError("perceptual_span_words must equal 1 in env v1")

        for name in ("read_gain", "skip_gain"):
            gain = _require_real(name, getattr(self, name))
            if not 0.0 < gain <= 1.0:
                raise ValueError(f"{name} must be in (0, 1]")

        preview_strength = _require_real(
            "preview_strength", self.preview_strength
        )
        if not 0.0 <= preview_strength < 1.0:
            raise ValueError("preview_strength must be in [0, 1)")


@dataclass(eq=True)
class TaskConfig:
    """Task constraints, deliberately separate from mechanism and RL settings."""

    task_name: str = "ordinary_comprehension"
    time_budget_ms_per_word: float = 600.0
    remaining_time_observable: bool = False
    stopping_allowed: bool = True
    target_coverage: float | None = None
    overtime_is_truncation: bool = False
    max_steps_per_word: float = 3.0

    def __post_init__(self) -> None:
        if not isinstance(self.task_name, str) or not self.task_name.strip():
            raise ValueError("task_name must be a non-empty string")

        budget = _require_real(
            "time_budget_ms_per_word", self.time_budget_ms_per_word
        )
        if budget <= 0.0:
            raise ValueError("time_budget_ms_per_word must be > 0")

        _require_bool("remaining_time_observable", self.remaining_time_observable)
        _require_bool("stopping_allowed", self.stopping_allowed)
        _require_bool("overtime_is_truncation", self.overtime_is_truncation)

        if self.target_coverage is not None:
            coverage = _require_real("target_coverage", self.target_coverage)
            if not 0.0 <= coverage <= 1.0:
                raise ValueError("target_coverage must be None or in [0, 1]")

        max_steps = _require_real("max_steps_per_word", self.max_steps_per_word)
        if max_steps <= 0.0:
            raise ValueError("max_steps_per_word must be > 0")


@dataclass(eq=True)
class ValuationConfig:
    """Action costs and terminal utility.

    ``saturating`` comprehension utility implements satisficing: once the
    agent's own comprehension estimate is good enough for the task, the
    marginal value of sampling more words falls sharply.  This is a core
    resource-rational reading mechanism, not a cosmetic curve-fitting term.
    ``linear`` remains available as the unsaturated comparison shape.

    The legacy sigmoid scale/shift values come from
    ``step5/modules/rl_envs/sentence_read_v0319/RewardFunction.py:14-15``, but
    its comprehension scalar is the geometric mean of the raw
    ``ranked_word_integration_probability`` values.  The project-root
    ``AGENT_LOG.md`` records legacy ``on_going_comprehension_log_scalar``
    measurements of 0.694/0.993/0.996 at 30s/60s/90s.  This environment instead
    defines comprehension as the arithmetic mean of bounded, incrementally
    updated beliefs (including unread zeros).  On the 60-sentence train
    calibration, ordinary all-read C was 0.159/0.436/0.651 (min/median/max) with
    mean 0.426; under time pressure it was 0.164/0.374/0.555 with mean 0.373.
    Thus only a minority of sentence endpoints cross 0.5, while the central
    attainable range is 0.25--0.40.  The legacy shift 0.5 is retained as a grid
    control but must not be migrated as though the two scalar definitions had
    the same scale.

    ``deadline_miss_cost`` is a subjective task-failure cost: it represents the
    disutility of failing to finish voluntarily before a time budget expires.
    It is not a memory capacity, perceptual limitation, belief update, or
    forgetting mechanism.  It applies only when an episode is marked
    ``truncated_by_time``.  A pure ``truncated_by_steps`` episode does not pay it
    because the step cap is an implementation safety guardrail rather than a
    task deadline; an episode that hits both caps does pay it because it missed
    the real time deadline.

    Other numeric defaults remain provisional unless separately sourced.

    The v2 ideal rational configuration provisionally uses READ=225 ms,
    SKIP=30 ms, REGRESS=275 ms, and STOP=0 ms.  A SKIP produces no fixation
    dwell and pays only a saccade/scanning cost; typical saccades are 20--50 ms.
    These timings are locked for T7a but remain provisional rather than fitted
    cognitive estimates.
    """

    time_cost_per_ms: float = 0.008
    read_effort_cost: float = 0.15
    skip_effort_cost: float = 0.10
    regression_effort_cost: float = 0.30
    stop_effort_cost: float = 0.0
    missed_information_cost: float = 15.0
    comprehension_utility_weight: float = 100.0  # provisional T4b2 calibration
    # ``mean`` preserves every configuration written before T7a S4c.
    # ``per_word`` uses the separate coefficient below and is currently
    # defined only for linear utility.
    comprehension_utility_mode: str = "mean"
    comprehension_utility_weight_per_word: float = 1.0
    # Source: step5/modules/rl_envs/sentence_read_v0319/RewardFunction.py:68-73.
    comprehension_utility_shape: str = "saturating"
    # Provisional T4b2 calibration; legacy source value 10 remains a grid control.
    comprehension_sigmoid_scale: float = 20.0
    # Provisional T4b2 calibration; legacy source value 0.5 is on a different scale.
    comprehension_sigmoid_shift: float = 0.3
    understood_threshold: float = 0.3
    overtime_cost: float = 0.5
    deadline_miss_cost: float = 5.0  # provisional subjective task-failure cost
    read_duration_ms: float = 225.0
    skip_duration_ms: float = 235.0
    regress_duration_ms: float = 275.0
    stop_duration_ms: float = 0.0

    def __post_init__(self) -> None:
        nonnegative = (
            "time_cost_per_ms",
            "read_effort_cost",
            "skip_effort_cost",
            "regression_effort_cost",
            "stop_effort_cost",
            "missed_information_cost",
            "comprehension_utility_weight",
            "comprehension_utility_weight_per_word",
            "overtime_cost",
            "deadline_miss_cost",
            "read_duration_ms",
            "skip_duration_ms",
            "regress_duration_ms",
            "stop_duration_ms",
        )
        for name in nonnegative:
            value = _require_real(name, getattr(self, name))
            if value < 0.0:
                raise ValueError(f"{name} must be >= 0")

        if (
            not isinstance(self.comprehension_utility_shape, str)
            or self.comprehension_utility_shape not in ("linear", "saturating")
        ):
            raise ValueError(
                "comprehension_utility_shape must be 'linear' or 'saturating'; "
                f"got {self.comprehension_utility_shape!r}"
            )

        if (
            not isinstance(self.comprehension_utility_mode, str)
            or self.comprehension_utility_mode not in ("mean", "per_word")
        ):
            raise ValueError(
                "comprehension_utility_mode must be 'mean' or 'per_word'; "
                f"got {self.comprehension_utility_mode!r}"
            )
        if (
            self.comprehension_utility_mode == "per_word"
            and self.comprehension_utility_shape != "linear"
        ):
            raise ValueError(
                "comprehension_utility_mode='per_word' requires "
                "comprehension_utility_shape='linear'"
            )

        sigmoid_scale = _require_real(
            "comprehension_sigmoid_scale", self.comprehension_sigmoid_scale
        )
        if sigmoid_scale <= 0.0:
            raise ValueError("comprehension_sigmoid_scale must be > 0")

        sigmoid_shift = _require_real(
            "comprehension_sigmoid_shift", self.comprehension_sigmoid_shift
        )
        if not 0.0 <= sigmoid_shift <= 1.0:
            raise ValueError("comprehension_sigmoid_shift must be in [0, 1]")

        threshold = _require_real("understood_threshold", self.understood_threshold)
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("understood_threshold must be in [0, 1]")


@dataclass(eq=True)
class TrainingConfig:
    """PPO optimization and network settings, not cognitive parameters.

    ``policy`` and ``net_arch`` describe the artificial RL optimizer's policy
    network.  They are RL training hyperparameters and must never be interpreted,
    fitted, or reported as mechanisms or bounds of human cognition.
    """

    algorithm: str = "PPO"
    policy: str = "MlpPolicy"
    net_arch: list[int] = field(default_factory=lambda: [64, 64])
    learning_rate: float = 3.0e-4
    gamma: float = 0.99
    n_steps: int = 512
    batch_size: int = 256
    total_timesteps: int = 60000
    seed: int = 42
    device: str = "auto"
    num_envs: int = 8
    n_epochs: int = 5
    ent_coef: float = 0.01

    def __post_init__(self) -> None:
        if self.algorithm not in TRAINING_ALGORITHMS:
            raise ValueError(
                f"algorithm must be one of {TRAINING_ALGORITHMS}; "
                f"got {self.algorithm!r}"
            )
        if self.policy != "MlpPolicy":
            raise ValueError(f"policy must be 'MlpPolicy'; got {self.policy!r}")
        if not isinstance(self.net_arch, list) or not self.net_arch:
            raise ValueError("net_arch must be a non-empty list of positive integers")
        for index, width in enumerate(self.net_arch):
            if (
                isinstance(width, bool)
                or not isinstance(width, Integral)
                or int(width) < 1
            ):
                raise ValueError(
                    "net_arch must contain only positive integers; "
                    f"net_arch[{index}]={width!r}"
                )

        rate = _require_real("learning_rate", self.learning_rate)
        if rate <= 0.0:
            raise ValueError("learning_rate must be > 0")

        gamma = _require_real("gamma", self.gamma)
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1]")

        for name in (
            "n_steps",
            "batch_size",
            "total_timesteps",
            "num_envs",
            "n_epochs",
        ):
            _require_positive_int(name, getattr(self, name))
        _require_positive_int("seed", self.seed, allow_zero=True)

        if not isinstance(self.device, str) or not self.device.strip():
            raise ValueError("device must be a non-empty string")

        entropy = _require_real("ent_coef", self.ent_coef)
        if entropy < 0.0:
            raise ValueError("ent_coef must be >= 0")


@dataclass(eq=True)
class ExperimentConfig:
    """Resolved environment, task, valuation, data, and training configuration."""

    environment_semantics_version: str = "v1"
    env_version: str = ENV_VERSION
    observation_schema_version: str = OBSERVATION_SCHEMA_VERSION
    cognitive_bounds: CognitiveBoundsConfig = field(
        default_factory=CognitiveBoundsConfig
    )
    task: TaskConfig = field(default_factory=TaskConfig)
    valuation: ValuationConfig = field(default_factory=ValuationConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_DATA))
    evidence_source: str = "bidirectional_bert_ranked_integration"
    preview_quality_source: str = "legacy_bidirectional_q"
    # Observation-composition compatibility only; independent of evidence provenance.
    legacy_feature_mode: bool = False
    auto_return_after_regression: bool = False

    def __post_init__(self) -> None:
        for section, expected_type in (
            ("cognitive_bounds", CognitiveBoundsConfig),
            ("task", TaskConfig),
            ("valuation", ValuationConfig),
            ("training", TrainingConfig),
        ):
            if not isinstance(getattr(self, section), expected_type):
                raise ValueError(
                    f"{section} must be a {expected_type.__name__}; "
                    f"got {type(getattr(self, section)).__name__}"
                )
        if self.environment_semantics_version not in ENVIRONMENT_SEMANTICS_VERSIONS:
            raise ValueError(
                "environment_semantics_version must be one of "
                f"{ENVIRONMENT_SEMANTICS_VERSIONS}; got "
                f"{self.environment_semantics_version!r}"
            )
        expected_env_version = ENV_VERSION_BY_SEMANTICS[
            self.environment_semantics_version
        ]
        if self.env_version != expected_env_version:
            raise ValueError(
                "env_version must match environment_semantics_version: "
                f"expected {expected_env_version!r}; got {self.env_version!r}"
            )
        expected_observation_version = OBSERVATION_SCHEMA_VERSION_BY_SEMANTICS[
            self.environment_semantics_version
        ]
        if self.observation_schema_version != expected_observation_version:
            raise ValueError(
                "observation_schema_version must match "
                "environment_semantics_version: expected "
                f"{expected_observation_version!r}; got "
                f"{self.observation_schema_version!r}"
            )
        _require_bool("legacy_feature_mode", self.legacy_feature_mode)
        _require_bool(
            "auto_return_after_regression", self.auto_return_after_regression
        )
        if self.evidence_source not in EVIDENCE_SOURCES:
            raise ValueError(
                f"evidence_source must be one of {EVIDENCE_SOURCES}; "
                f"got {self.evidence_source!r}"
            )
        if self.preview_quality_source not in PREVIEW_QUALITY_SOURCES:
            raise ValueError(
                "preview_quality_source must be one of "
                f"{PREVIEW_QUALITY_SOURCES}; got {self.preview_quality_source!r}"
            )
        if (
            self.environment_semantics_version == "v1"
            and self.preview_quality_source != "legacy_bidirectional_q"
        ):
            raise ValueError(
                "v1 requires preview_quality_source='legacy_bidirectional_q'"
            )
        if (
            self.environment_semantics_version == "v2_ideal"
            and self.preview_quality_source == "legacy_bidirectional_q"
        ):
            raise ValueError(
                "preview_quality_source='legacy_bidirectional_q' is deprecated "
                "and permitted only with environment_semantics_version='v1'"
            )
        if (
            self.environment_semantics_version == "v2_ideal"
            and self.evidence_source == "bidirectional_bert_ranked_integration"
        ):
            raise ValueError(
                "v2_ideal forbids bidirectional q as read evidence; choose "
                "evidence_source='ideal_full_read' or provide causal preprocessing"
            )
        expected_algorithm = (
            "PPO"
            if self.environment_semantics_version == "v1"
            else "MaskablePPO"
        )
        if self.training.algorithm != expected_algorithm:
            raise ValueError(
                "training.algorithm must be selected by "
                "environment_semantics_version: expected "
                f"{expected_algorithm!r}; got {self.training.algorithm!r}"
            )

        if not isinstance(self.data, dict):
            raise ValueError("data must be a mapping")
        allowed = set(DEFAULT_DATA)
        unknown = sorted(set(self.data) - allowed)
        if unknown:
            raise ValueError(f"data contains unknown key(s): {', '.join(unknown)}")
        missing = sorted(allowed - set(self.data))
        if missing:
            raise ValueError(f"data is missing required key(s): {', '.join(missing)}")
        if self.data["dataset_source"] not in DATASET_SOURCES:
            raise ValueError(
                f"data.dataset_source must be one of {DATASET_SOURCES}; "
                f"got {self.data['dataset_source']!r}"
            )
        for name in ("dataset_path", "split_manifest_path"):
            value = self.data[name]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"data.{name} must be a non-empty string")
        _require_positive_int("data.split_seed", self.data["split_seed"], allow_zero=True)
        micro_task_name = self.data["micro_task_name"]
        if self.data["dataset_source"] == "micro":
            if not isinstance(micro_task_name, str) or not micro_task_name.strip():
                raise ValueError(
                    "data.micro_task_name must be a non-empty string when "
                    "data.dataset_source='micro'"
                )
        elif micro_task_name is not None:
            raise ValueError(
                "data.micro_task_name must be null when "
                "data.dataset_source='processed'"
            )


_SECTION_TYPES = {
    "cognitive_bounds": CognitiveBoundsConfig,
    "task": TaskConfig,
    "valuation": ValuationConfig,
    "training": TrainingConfig,
}
_SECTION_FIELDS = {
    name: {item.name for item in fields(cls)} for name, cls in _SECTION_TYPES.items()
}
_TOP_LEVEL_FIELDS = {item.name for item in fields(ExperimentConfig)}


def _field_owner(key: str, current_section: str) -> str | None:
    for section, known_fields in _SECTION_FIELDS.items():
        if section != current_section and key in known_fields:
            return section
    return None


def _construct_section(section: str, raw: object) -> object:
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"{section} must be a mapping")

    known_fields = _SECTION_FIELDS[section]
    unknown = sorted(set(raw) - known_fields)
    if unknown:
        details: list[str] = []
        for key in unknown:
            owner = _field_owner(key, section)
            if owner is None:
                details.append(f"unknown key {key!r}")
            else:
                details.append(f"key {key!r} belongs to {owner}")
        raise ValueError(f"{section} contains invalid key(s): {', '.join(details)}")

    cls = _SECTION_TYPES[section]
    try:
        return cls(**dict(raw))
    except TypeError as exc:
        raise ValueError(f"invalid {section} configuration: {exc}") from exc


def load_config(path: str | Path) -> ExperimentConfig:
    """Load a YAML config with strict section ownership and range validation."""

    config_path = Path(path)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise ValueError("configuration root must be a mapping")

    unknown_top = sorted(set(raw) - _TOP_LEVEL_FIELDS)
    if unknown_top:
        raise ValueError(
            f"configuration contains unknown top-level key(s): {', '.join(unknown_top)}"
        )

    values: dict[str, Any] = {}
    for section in _SECTION_TYPES:
        values[section] = _construct_section(section, raw.get(section))

    if "environment_semantics_version" not in raw:
        raise ValueError(
            "configuration is missing required environment_semantics_version; "
            "需显式迁移，禁止静默默认 (explicit migration is required; silent "
            "defaulting is forbidden)"
        )

    for key in (
        "environment_semantics_version",
        "env_version",
        "observation_schema_version",
        "data",
        "evidence_source",
        "preview_quality_source",
        "legacy_feature_mode",
        "auto_return_after_regression",
    ):
        if key in raw:
            values[key] = dict(raw[key]) if key == "data" else raw[key]

    try:
        return ExperimentConfig(**values)
    except TypeError as exc:
        raise ValueError(f"invalid experiment configuration: {exc}") from exc


def save_resolved_config(cfg: ExperimentConfig, path: str | Path) -> None:
    """Write a fully resolved YAML file that round-trips to an equal dataclass."""

    if not isinstance(cfg, ExperimentConfig):
        raise TypeError("cfg must be an ExperimentConfig")
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(cfg)
    # PyYAML's safe dumper intentionally rejects float subclasses.  The model
    # tag is already serialized in perception_noise_model, so emit a plain float.
    payload["cognitive_bounds"]["perception_noise_sigma"] = float(
        cfg.cognitive_bounds.perception_noise_sigma
    )
    output_path.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
