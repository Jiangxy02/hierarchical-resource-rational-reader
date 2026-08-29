from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from sentence_rr.configs.schema import (
    CognitiveBoundsConfig,
    ExperimentConfig,
    TaskConfig,
    TrainingConfig,
    ValuationConfig,
    load_config,
    save_resolved_config,
)
from sentence_rr.training.train_ppo import build_ppo_model, build_training_env


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def _write_yaml(tmp_path: Path, payload: dict) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "section,key,value,owner",
    [
        ("cognitive_bounds", "learning_rate", 0.01, "training"),
        ("cognitive_bounds", "gamma", 0.9, "training"),
        ("training", "memory_capacity_k", 4, "cognitive_bounds"),
        ("training", "read_gain", 0.5, "cognitive_bounds"),
    ],
)
def test_cross_class_keys_are_named_and_rejected(
    tmp_path: Path,
    section: str,
    key: str,
    value: object,
    owner: str,
) -> None:
    path = _write_yaml(tmp_path, {section: {key: value}})
    with pytest.raises(ValueError) as error:
        load_config(path)
    message = str(error.value)
    assert section in message
    assert key in message
    assert owner in message


def test_unknown_nested_and_top_level_keys_are_rejected(tmp_path: Path) -> None:
    nested = _write_yaml(tmp_path, {"task": {"invented_switch": True}})
    with pytest.raises(ValueError, match="invented_switch"):
        load_config(nested)

    top = _write_yaml(tmp_path, {"unregistered_section": {}})
    with pytest.raises(ValueError, match="unregistered_section"):
        load_config(top)


@pytest.mark.parametrize(
    "constructor,kwargs,match",
    [
        (CognitiveBoundsConfig, {"perception_noise_sigma": -0.01}, "sigma"),
        (CognitiveBoundsConfig, {"skip_noise_multiplier": 0.99}, "multiplier"),
        (CognitiveBoundsConfig, {"memory_capacity_k": 0}, "capacity"),
        (CognitiveBoundsConfig, {"memory_retention_lambda": 1.01}, "lambda"),
        (CognitiveBoundsConfig, {"out_of_memory_decay_exponent": 0.9}, "exponent"),
        (CognitiveBoundsConfig, {"perceptual_span_words": 2}, "span"),
        (CognitiveBoundsConfig, {"read_gain": 0.0}, "read_gain"),
        (CognitiveBoundsConfig, {"skip_gain": 1.01}, "skip_gain"),
        (CognitiveBoundsConfig, {"preview_strength": 1.0}, "preview_strength"),
        (TaskConfig, {"time_budget_ms_per_word": 0.0}, "time_budget"),
        (TaskConfig, {"target_coverage": -0.1}, "target_coverage"),
        (TaskConfig, {"max_steps_per_word": 0.0}, "max_steps"),
        (ValuationConfig, {"time_cost_per_ms": -0.1}, "time_cost"),
        (ValuationConfig, {"deadline_miss_cost": -0.1}, "deadline_miss_cost"),
        (ValuationConfig, {"comprehension_sigmoid_scale": 0.0}, "sigmoid_scale"),
        (ValuationConfig, {"comprehension_sigmoid_shift": 1.1}, "sigmoid_shift"),
        (ValuationConfig, {"understood_threshold": 1.1}, "threshold"),
        (ValuationConfig, {"read_duration_ms": -1.0}, "duration"),
        (TrainingConfig, {"learning_rate": 0.0}, "learning_rate"),
        (TrainingConfig, {"gamma": 1.1}, "gamma"),
        (TrainingConfig, {"n_steps": 0}, "n_steps"),
        (TrainingConfig, {"net_arch": [64, 0]}, "net_arch"),
        (TrainingConfig, {"ent_coef": -0.1}, "ent_coef"),
    ],
)
def test_range_validation(constructor: type, kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        constructor(**kwargs)


def test_task_boolean_fields_reject_integer_surrogates() -> None:
    with pytest.raises(ValueError, match="stopping_allowed"):
        TaskConfig(stopping_allowed=1)  # type: ignore[arg-type]


@pytest.mark.parametrize("invalid_shape", ["quadratic", "Saturating", 1, None])
def test_invalid_utility_shape_rejected(invalid_shape: object) -> None:
    with pytest.raises(ValueError, match="comprehension_utility_shape"):
        ValuationConfig(comprehension_utility_shape=invalid_shape)  # type: ignore[arg-type]


@pytest.mark.parametrize("invalid_mode", ["sum", "PerWord", 1, None])
def test_invalid_comprehension_utility_mode_rejected(
    invalid_mode: object,
) -> None:
    with pytest.raises(ValueError, match="comprehension_utility_mode"):
        ValuationConfig(comprehension_utility_mode=invalid_mode)  # type: ignore[arg-type]


def test_per_word_utility_requires_linear_shape() -> None:
    with pytest.raises(ValueError, match="requires.*linear"):
        ValuationConfig(
            comprehension_utility_mode="per_word",
            comprehension_utility_shape="saturating",
        )


def test_mean_utility_mode_is_backward_compatible_default() -> None:
    valuation = ValuationConfig()
    assert valuation.comprehension_utility_mode == "mean"
    assert valuation.comprehension_utility_weight == 100.0


def test_all_new_mode_yaml_configs_load() -> None:
    ordinary = load_config(CONFIG_DIR / "mechanism_v1_ordinary.yaml")
    pressure = load_config(CONFIG_DIR / "mechanism_v1_time_pressure.yaml")
    smoke = load_config(CONFIG_DIR / "mechanism_v1_smoke.yaml")
    sanity = load_config(CONFIG_DIR / "ideal_accuracy_sanity.yaml")
    rational = load_config(CONFIG_DIR / "ideal_rational_reader.yaml")
    assert ordinary.task.task_name == "ordinary_comprehension"
    assert pressure.task.task_name == "time_pressure"
    assert smoke.training.total_timesteps == 60000
    assert ordinary.evidence_source == "bidirectional_bert_ranked_integration"
    assert ordinary.valuation.deadline_miss_cost == 5.0
    assert pressure.valuation.deadline_miss_cost == 5.0
    assert ordinary.cognitive_bounds.perception_noise_model == "additive_clipped"
    assert ordinary.training.policy == "MlpPolicy"
    assert ordinary.training.net_arch == [64, 64]
    assert ordinary.environment_semantics_version == "v1"
    assert ordinary.observation_schema_version == "srr-obs-v1"
    assert sanity.environment_semantics_version == "v2_ideal"
    assert rational.training.algorithm == "MaskablePPO"
    assert sanity.valuation.comprehension_utility_mode == "mean"
    assert rational.valuation.comprehension_utility_mode == "per_word"
    assert rational.valuation.comprehension_utility_weight_per_word == 2.0


def test_missing_environment_semantics_version_requires_explicit_migration(
    tmp_path: Path,
) -> None:
    path = _write_yaml(tmp_path, {})
    with pytest.raises(ValueError) as error:
        load_config(path)
    message = str(error.value)
    assert "environment_semantics_version" in message
    assert "需显式迁移，禁止静默默认" in message


def test_explicit_default_policy_architecture_preserves_9925_parameters() -> None:
    config = load_config(CONFIG_DIR / "mechanism_v1_ordinary.yaml")
    config = replace(
        config,
        training=replace(config.training, num_envs=1, device="cpu"),
    )
    vec_env = build_training_env(config)
    try:
        model = build_ppo_model(config, vec_env, verbose=0)
        assert sum(parameter.numel() for parameter in model.policy.parameters()) == 9925
        assert model.policy_kwargs["net_arch"] == [64, 64]
    finally:
        vec_env.close()


def test_evidence_source_rejects_unknown_values() -> None:
    with pytest.raises(ValueError, match="evidence_source"):
        ExperimentConfig(evidence_source="unknown_evidence")


def test_save_then_load_is_exactly_equal(tmp_path: Path) -> None:
    original = load_config(CONFIG_DIR / "mechanism_v1_time_pressure.yaml")
    original = replace(
        original,
        cognitive_bounds=replace(original.cognitive_bounds, memory_capacity_k=7),
        evidence_source="causal_left_context",
        legacy_feature_mode=True,
    )
    resolved_path = tmp_path / "resolved_config.yaml"
    save_resolved_config(original, resolved_path)
    reloaded = load_config(resolved_path)
    assert isinstance(reloaded, ExperimentConfig)
    assert reloaded == original
    resolved = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
    assert resolved["environment_semantics_version"] == "v1"


def test_data_mapping_is_strict(tmp_path: Path) -> None:
    config = load_config(CONFIG_DIR / "mechanism_v1_ordinary.yaml")
    bad_data = dict(config.data)
    bad_data["invented_split_option"] = 1
    with pytest.raises(ValueError, match="invented_split_option"):
        replace(config, data=bad_data)
