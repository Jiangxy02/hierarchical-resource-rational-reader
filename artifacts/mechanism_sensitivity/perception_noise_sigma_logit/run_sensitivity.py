"""Run the frozen-checkpoint logit-Gaussian sensitivity with paired randomness."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial.hermite import hermgauss
from numpy.random import default_rng
from scipy.stats import t as student_t
from scipy.stats import ttest_1samp
from stable_baselines3 import PPO


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from sentence_rr.configs.schema import load_config  # noqa: E402
from sentence_rr.data.sentences import load_sentences  # noqa: E402
from sentence_rr.data.splits import load_split  # noqa: E402
from sentence_rr.evaluation.run_io import write_run_artifacts  # noqa: E402
from sentence_rr.mechanisms.perception import LOGIT_EPSILON  # noqa: E402
from sentence_rr.scripts.mechanism_sensitivity import (  # noqa: E402
    _metric_responses,
    _run_condition,
    _with_mechanism,
)


OUTPUT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = REPOSITORY_ROOT / "sentence_rr" / "configs" / "mechanism_v1_ordinary.yaml"
CHECKPOINT = REPOSITORY_ROOT / "artifacts" / "smoke_training" / "ordinary" / "model.zip"
ADDITIVE_REPORT = (
    REPOSITORY_ROOT
    / "artifacts"
    / "mechanism_sensitivity"
    / "perception_noise_sigma"
    / "sensitivity_report.json"
)
THETA = 0.936
DELTA = 0.1872
MINUS = THETA - DELTA
PLUS = THETA + DELTA
EPISODES = 60
SPLIT = "validation"
QUADRATURE_POINTS = 160


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _quadrature() -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = hermgauss(QUADRATURE_POINTS)
    return sqrt(2.0) * nodes, weights / sqrt(np.pi)


def _mean_squared_error(
    truths: np.ndarray,
    sigma: float,
    *,
    model: str,
    active: np.ndarray | None = None,
) -> float:
    z_values, weights = _quadrature()
    if model == "additive_clipped":
        evidence = np.clip(truths[:, None] + sigma * z_values, 0.0, 1.0)
    elif model == "logit_gaussian":
        interior = np.clip(truths, LOGIT_EPSILON, 1.0 - LOGIT_EPSILON)
        logits = np.log(interior) - np.log1p(-interior)
        perturbed = logits[:, None] + sigma * z_values
        evidence = np.empty_like(perturbed)
        nonnegative = perturbed >= 0.0
        evidence[nonnegative] = 1.0 / (1.0 + np.exp(-perturbed[nonnegative]))
        exponentials = np.exp(perturbed[~nonnegative])
        evidence[~nonnegative] = exponentials / (1.0 + exponentials)
    else:
        raise ValueError(f"unknown model {model!r}")
    squared_error = np.square(evidence - truths[:, None])
    if active is not None:
        squared_error[~active] = 0.0
    return float(np.mean(squared_error @ weights))


def scale_calibration() -> dict[str, object]:
    sentences = load_sentences()
    read_q = np.asarray(
        [
            value
            for sentence in sentences
            for value in sentence["ranked_word_integration_probability"]
        ],
        dtype=np.float64,
    )
    preview_p = np.asarray(
        [
            value
            for sentence in sentences
            for value in sentence["preview_integration_probability"]
        ],
        dtype=np.float64,
    )
    has_preview = np.asarray(
        [flag for sentence in sentences for flag in sentence["has_preview"]],
        dtype=bool,
    )

    additive_read_mse = _mean_squared_error(
        read_q, 0.10, model="additive_clipped"
    )
    additive_preview_mse = _mean_squared_error(
        preview_p,
        0.20,
        model="additive_clipped",
        active=has_preview,
    )
    logit_read_mse = _mean_squared_error(read_q, THETA, model="logit_gaussian")
    logit_preview_mse = _mean_squared_error(
        preview_p,
        2.0 * THETA,
        model="logit_gaussian",
        active=has_preview,
    )
    additive_pooled_rms = sqrt((additive_read_mse + additive_preview_mse) / 2.0)
    logit_pooled_rms = sqrt((logit_read_mse + logit_preview_mse) / 2.0)
    return {
        "selection_rule": (
            "Match pooled RMS evidence error across one READ truth q and one "
            "preview truth p per SKIP, with missing previews contributing zero "
            "error because the environment disables their noise."
        ),
        "integration": {
            "method": "Gauss-Hermite quadrature",
            "points": QUADRATURE_POINTS,
            "dataset_read_count": int(read_q.size),
            "dataset_preview_count": int(preview_p.size),
            "active_preview_count": int(np.count_nonzero(has_preview)),
        },
        "additive_reference": {
            "read_sigma": 0.10,
            "preview_sigma_after_multiplier": 0.20,
            "read_mse": additive_read_mse,
            "preview_mse_including_inactive_missing_previews": additive_preview_mse,
            "pooled_rms": additive_pooled_rms,
        },
        "logit_selected": {
            "theta": THETA,
            "preview_sigma_after_multiplier": 2.0 * THETA,
            "delta": DELTA,
            "relative_delta": DELTA / THETA,
            "read_mse": logit_read_mse,
            "preview_mse_including_inactive_missing_previews": logit_preview_mse,
            "pooled_rms": logit_pooled_rms,
            "pooled_rms_ratio_to_additive": logit_pooled_rms / additive_pooled_rms,
        },
        "scale_warning": (
            "logit sigma is dimensionless and not interchangeable with additive "
            "probability-scale sigma; 0.936 was calibrated rather than copied from 0.1"
        ),
    }


def _paired_return_inference(
    minus_logs: list[dict[str, object]],
    plus_logs: list[dict[str, object]],
) -> dict[str, object]:
    differences = np.asarray(
        [
            float(plus["episode_return"]) - float(minus["episode_return"])
            for minus, plus in zip(minus_logs, plus_logs, strict=True)
        ],
        dtype=np.float64,
    )
    mean_difference = float(np.mean(differences))
    sample_sd = float(np.std(differences, ddof=1))
    standard_error = sample_sd / sqrt(differences.size)
    critical_value = float(student_t.ppf(0.975, differences.size - 1))
    lower = mean_difference - critical_value * standard_error
    upper = mean_difference + critical_value * standard_error
    test = ttest_1samp(differences, popmean=0.0)
    if lower > 0.0:
        classification = "significantly_positive"
    elif upper < 0.0:
        classification = "significantly_negative"
    else:
        classification = "not_significantly_different_from_zero"
    return {
        "contrast": "episode_return(theta+delta) - episode_return(theta-delta)",
        "num_pairs": int(differences.size),
        "mean_paired_difference": mean_difference,
        "sample_sd": sample_sd,
        "standard_error": standard_error,
        "confidence_interval_95_t": [float(lower), float(upper)],
        "two_sided_p_value": float(test.pvalue),
        "classification": classification,
        "central_response_per_logit_sigma": mean_difference / (2.0 * DELTA),
    }


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    calibration = scale_calibration()
    (OUTPUT_DIR / "scale_calibration.json").write_text(
        json.dumps(calibration, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    base_cfg = load_config(CONFIG_PATH)
    cfg = replace(
        base_cfg,
        cognitive_bounds=replace(
            base_cfg.cognitive_bounds,
            perception_noise_model="logit_gaussian",
            perception_noise_sigma=THETA,
        ),
    )
    cfg_minus = _with_mechanism(cfg, "perception_noise_sigma", MINUS)
    cfg_plus = _with_mechanism(cfg, "perception_noise_sigma", PLUS)

    additive_report = json.loads(ADDITIVE_REPORT.read_text(encoding="utf-8"))
    split_ids = load_split(SPLIT, str(cfg.data["split_manifest_path"]))
    pairing_rng = default_rng(cfg.training.seed)
    sentence_indices = [
        int(value)
        for value in pairing_rng.integers(0, len(split_ids), size=EPISODES).tolist()
    ]
    episode_seeds = [
        int((cfg.training.seed + index) % (2**32 - 1))
        for index in range(EPISODES)
    ]
    sentence_ids = [split_ids[index] for index in sentence_indices]
    additive_pairing = additive_report["common_random_numbers"]
    if sentence_indices != additive_pairing["sentence_indices"]:
        raise RuntimeError("sentence-index pairing differs from T4c2 additive run")
    if episode_seeds != additive_pairing["episode_seeds"]:
        raise RuntimeError("episode-seed pairing differs from T4c2 additive run")

    checkpoint_hash_before = _file_sha256(CHECKPOINT)
    model = PPO.load(CHECKPOINT, device=cfg.training.device)
    minus_logs, minus_metrics = _run_condition(
        cfg_minus,
        model,
        split=SPLIT,
        sentence_indices=sentence_indices,
        episode_seeds=episode_seeds,
        seed=cfg.training.seed,
    )
    base_logs, base_metrics = _run_condition(
        cfg,
        model,
        split=SPLIT,
        sentence_indices=sentence_indices,
        episode_seeds=episode_seeds,
        seed=cfg.training.seed,
    )
    plus_logs, plus_metrics = _run_condition(
        cfg_plus,
        model,
        split=SPLIT,
        sentence_indices=sentence_indices,
        episode_seeds=episode_seeds,
        seed=cfg.training.seed,
    )
    checkpoint_hash_after = _file_sha256(CHECKPOINT)
    if checkpoint_hash_after != checkpoint_hash_before:
        raise RuntimeError("frozen checkpoint SHA-256 changed during sensitivity run")

    for condition, logs in (
        ("theta_minus_delta", minus_logs),
        ("theta", base_logs),
        ("theta_plus_delta", plus_logs),
    ):
        for pair_index, episode_log in enumerate(logs):
            episode_log["sensitivity_condition"] = condition
            episode_log["pair_index"] = pair_index

    responses = _metric_responses(
        minus_metrics,
        base_metrics,
        plus_metrics,
        theta=THETA,
        delta=DELTA,
        integer_parameter=False,
    )
    paired_inference = _paired_return_inference(minus_logs, plus_logs)
    report = {
        "analysis_type": "fixed-policy sensitivity",
        "fixed_policy_definition": (
            "The ordinary T4c2 checkpoint is loaded once and frozen; only the "
            "environment's logit-Gaussian sigma changes."
        ),
        "checkpoint": str(CHECKPOINT),
        "checkpoint_sha256_before": checkpoint_hash_before,
        "checkpoint_sha256_after": checkpoint_hash_after,
        "checkpoint_unchanged": True,
        "mechanism": "perception_noise_sigma",
        "perception_noise_model": "logit_gaussian",
        "theta": THETA,
        "delta": DELTA,
        "theta_minus_delta": MINUS,
        "theta_plus_delta": PLUS,
        "sigma_scale_calibration": calibration,
        "split": SPLIT,
        "episodes_per_condition": EPISODES,
        "common_random_numbers": {
            "paired": True,
            "identical_to_t4c2_additive_pairing": True,
            "proof": (
                "The generated split-local sentence indices and episode seeds "
                "were asserted equal to the stored T4c2 additive report."
            ),
            "sentence_indices": sentence_indices,
            "sentence_ids": sentence_ids,
            "episode_seeds": episode_seeds,
        },
        "condition_metrics": {
            "theta_minus_delta": minus_metrics,
            "theta": base_metrics,
            "theta_plus_delta": plus_metrics,
        },
        "responses": responses,
        "paired_episode_return_inference": paired_inference,
        "additive_t4c2_episode_return_reference": {
            "theta_minus_delta": additive_report["responses"]["episode_return"][
                "Y_theta_minus_delta"
            ],
            "theta": additive_report["responses"]["episode_return"]["Y_theta"],
            "theta_plus_delta": additive_report["responses"]["episode_return"][
                "Y_theta_plus_delta"
            ],
            "standardized_response": additive_report["responses"]["episode_return"][
                "standardized_response"
            ],
        },
    }

    metrics = dict(base_metrics)
    metrics.update(
        {
            "run_type": "fixed_policy_sensitivity",
            "condition_metrics": report["condition_metrics"],
            "responses": responses,
            "paired_episode_return_inference": paired_inference,
        }
    )
    write_run_artifacts(
        OUTPUT_DIR,
        cfg,
        metrics,
        [*minus_logs, *base_logs, *plus_logs],
        {
            "checkpoint": CHECKPOINT,
            "checkpoint_sha256": checkpoint_hash_before,
            "run_type": "fixed_policy_sensitivity",
            "split": SPLIT,
            "mechanism": "perception_noise_sigma",
            "perception_noise_model": "logit_gaussian",
            "episodes_per_condition": EPISODES,
            "common_random_numbers": True,
            "pairing_identical_to_t4c2_additive": True,
            "config_source": str(CONFIG_PATH),
            "config_overrides": {
                "cognitive_bounds.perception_noise_model": "logit_gaussian",
                "cognitive_bounds.perception_noise_sigma": THETA,
            },
            "retraining_performed": False,
        },
    )
    (OUTPUT_DIR / "sensitivity_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "theta_values": [MINUS, THETA, PLUS],
                "scale_calibration": calibration["logit_selected"],
                "episode_return": {
                    "theta_minus_delta": minus_metrics["episode_return"]["value"],
                    "theta": base_metrics["episode_return"]["value"],
                    "theta_plus_delta": plus_metrics["episode_return"]["value"],
                    "response": responses["episode_return"],
                    "paired_inference": paired_inference,
                },
                "checkpoint_sha256": checkpoint_hash_before,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
