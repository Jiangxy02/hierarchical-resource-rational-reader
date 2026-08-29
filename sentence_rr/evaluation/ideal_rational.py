"""Independent S4d evaluation for the three ideal-rational checkpoints."""

from __future__ import annotations

import argparse
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from sentence_rr.configs.schema import ExperimentConfig, load_config
from sentence_rr.data.micro_tasks import (
    list_length_scaling_tasks,
    list_micro_tasks,
)
from sentence_rr.envs.sentence_rr_env import SentenceResourceRationalEnv
from sentence_rr.evaluation.metrics import compute_behavior_metrics
from sentence_rr.evaluation.rollout import rollout
from sentence_rr.training.ideal_accuracy import evaluate_checkpoint_agreement
from sentence_rr.training.train_ppo import load_ppo_model


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = (
    REPOSITORY_ROOT / "sentence_rr" / "configs" / "ideal_rational_reader.yaml"
)
DEFAULT_ARTIFACT_ROOT = REPOSITORY_ROOT / "artifacts" / "ideal_reference"
SEEDS = (42, 43, 44)
AGREEMENT_THRESHOLD = 0.90


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _describe(values: Sequence[float]) -> dict[str, int | float | None]:
    array = np.asarray(values, dtype=np.float64)
    if not array.size:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "sample_std": None,
            "min": None,
            "q1": None,
            "q3": None,
            "max": None,
        }
    return {
        "n": int(array.size),
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "sample_std": (
            float(np.std(array, ddof=1)) if array.size > 1 else 0.0
        ),
        "min": float(np.min(array)),
        "q1": float(np.quantile(array, 0.25)),
        "q3": float(np.quantile(array, 0.75)),
        "max": float(np.max(array)),
    }


def _cohens_d(skip_q: Sequence[float], read_q: Sequence[float]) -> float | None:
    skipped = np.asarray(skip_q, dtype=np.float64)
    read = np.asarray(read_q, dtype=np.float64)
    if skipped.size < 2 or read.size < 2:
        return None
    pooled_variance = (
        (skipped.size - 1) * np.var(skipped, ddof=1)
        + (read.size - 1) * np.var(read, ddof=1)
    ) / (skipped.size + read.size - 2)
    if pooled_variance <= 0.0:
        return None
    return float((np.mean(skipped) - np.mean(read)) / math.sqrt(pooled_variance))


def _decision_histogram(
    records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    edges = np.linspace(0.0, 1.0, 11)
    quality = np.asarray([float(record["q"]) for record in records])
    actions = np.asarray([str(record["action"]) for record in records])
    bins: list[dict[str, Any]] = []
    for index, (low, high) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        in_bin = (quality >= low) & (
            quality <= high if index == len(edges) - 2 else quality < high
        )
        read_count = int(np.count_nonzero(in_bin & (actions == "READ")))
        skip_count = int(np.count_nonzero(in_bin & (actions == "SKIP")))
        denominator = read_count + skip_count
        bins.append(
            {
                "q_min_inclusive": float(low),
                "q_max_inclusive": float(high) if index == 9 else None,
                "q_max_exclusive": None if index == 9 else float(high),
                "read": read_count,
                "skip": skip_count,
                "skip_fraction": skip_count / denominator if denominator else None,
            }
        )
    return bins


def estimate_empirical_threshold(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Fit the best monotone one-dimensional rule ``SKIP iff q >= t``.

    Missing-preview words are excluded because their usable preview signal is
    exactly zero regardless of the placeholder's latent raw q.  The returned
    fit accuracy makes non-threshold policy behavior visible instead of hiding
    it behind a single crossover estimate.
    """

    available = [record for record in records if bool(record["has_preview"])]
    q = np.asarray([float(record["q"]) for record in available], dtype=np.float64)
    skip = np.asarray(
        [str(record["action"]) == "SKIP" for record in available],
        dtype=np.bool_,
    )
    if not q.size or not np.any(skip) or np.all(skip):
        return {
            "estimated_q_threshold": None,
            "best_threshold_interval": None,
            "fit_accuracy": None,
            "states": int(q.size),
            "status": "undefined because preview-available READ and SKIP groups are both required",
        }

    unique = np.unique(q)
    candidates = np.concatenate(
        (
            np.asarray([0.0]),
            (unique[:-1] + unique[1:]) / 2.0,
            np.asarray([1.0]),
        )
    )
    accuracies = np.asarray(
        [np.mean((q >= threshold) == skip) for threshold in candidates],
        dtype=np.float64,
    )
    best = np.flatnonzero(accuracies == np.max(accuracies))
    low = float(candidates[int(best[0])])
    high = float(candidates[int(best[-1])])
    estimate = (low + high) / 2.0
    predicted = q >= estimate
    return {
        "estimated_q_threshold": estimate,
        "best_threshold_interval": [low, high],
        "fit_accuracy": float(np.mean(predicted == skip)),
        "states": int(q.size),
        "read_below_threshold": int(np.count_nonzero((~skip) & (q < estimate))),
        "read_at_or_above_threshold": int(
            np.count_nonzero((~skip) & (q >= estimate))
        ),
        "skip_below_threshold": int(np.count_nonzero(skip & (q < estimate))),
        "skip_at_or_above_threshold": int(
            np.count_nonzero(skip & (q >= estimate))
        ),
        "status": "estimated by maximum-accuracy monotone threshold on preview-available forward decisions",
    }


def _theoretical_threshold(config: ExperimentConfig) -> float:
    valuation = config.valuation
    extra_cost = (
        (valuation.read_duration_ms - valuation.skip_duration_ms)
        * valuation.time_cost_per_ms
        + valuation.read_effort_cost
        - valuation.skip_effort_cost
    )
    return float(
        (1.0 - extra_cost / valuation.comprehension_utility_weight_per_word)
        / config.cognitive_bounds.preview_strength
    )


def _forward_records(logs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for log in logs:
        summary = log["summary"]
        qualities = summary["preview_qualities"]
        availability = summary["effective_has_preview"]
        for transition in log["transitions"]:
            action = str(transition["action_name"])
            if not bool(transition["action_valid"]) or action not in {"READ", "SKIP"}:
                continue
            word_index = int(transition["cursor_after"])
            records.append(
                {
                    "sentence_id": str(log["sentence_id"]),
                    "word_index": word_index,
                    "q": float(qualities[word_index]),
                    "effective_q": (
                        float(qualities[word_index])
                        if bool(availability[word_index])
                        else 0.0
                    ),
                    "has_preview": bool(availability[word_index]),
                    "action": action,
                }
            )
    return records


def _action_counts(logs: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    counts = {"read": 0, "skip": 0, "regress": 0, "stop": 0, "invalid": 0}
    for log in logs:
        for transition in log["transitions"]:
            if not bool(transition["action_valid"]):
                counts["invalid"] += 1
            else:
                key = str(transition["action_name"]).lower()
                counts[key] += 1
    return counts


def _selectivity_record(
    logs: Sequence[Mapping[str, Any]],
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    actions = (
        _action_counts(logs)
        if logs
        else {
            "read": sum(record["action"] == "READ" for record in records),
            "skip": sum(record["action"] == "SKIP" for record in records),
            "regress": 0,
            "stop": 0,
            "invalid": 0,
        }
    )
    read_q = [float(record["q"]) for record in records if record["action"] == "READ"]
    skip_q = [float(record["q"]) for record in records if record["action"] == "SKIP"]
    forward_count = actions["read"] + actions["skip"]
    no_preview_records = [record for record in records if not record["has_preview"]]
    no_preview_keys = {
        (
            record.get("seed"),
            str(record["sentence_id"]),
            int(record["word_index"]),
        )
        for record in no_preview_records
    }
    no_preview_read_keys = {
        (
            record.get("seed"),
            str(record["sentence_id"]),
            int(record["word_index"]),
        )
        for record in no_preview_records
        if record["action"] == "READ"
    }
    all_no_preview_tokens = (
        sum(
            sum(
                not bool(value)
                for value in log["summary"]["effective_has_preview"]
            )
            for log in logs
        )
        if logs
        else len(no_preview_keys)
    )
    no_preview_reads = len(no_preview_read_keys)
    effect_size = _cohens_d(skip_q, read_q)
    result = {
        "episodes_completed": len(logs),
        "action_counts": actions,
        "read_rate": {
            "value": actions["read"] / forward_count if forward_count else 0.0,
            "numerator": actions["read"],
            "denominator": forward_count,
            "definition": "valid READ / (valid READ + valid SKIP) forward decisions",
        },
        "skip_rate_forward_only": {
            "value": actions["skip"] / forward_count if forward_count else 0.0,
            "numerator": actions["skip"],
            "denominator": forward_count,
            "definition": "valid SKIP / (valid READ + valid SKIP) forward decisions",
        },
        "preview_quality_by_forward_action": {
            "skipped_words": _describe(skip_q),
            "read_words": _describe(read_q),
        },
        "two_group_statistic": {
            "mean_difference_skip_minus_read": (
                float(np.mean(skip_q) - np.mean(read_q))
                if skip_q and read_q
                else None
            ),
            "cohens_d_skip_minus_read": effect_size,
            "status": (
                "defined with sample-standard-deviation pooled effect size"
                if effect_size is not None
                else "undefined because both groups need at least two observations and nonzero pooled variance"
            ),
        },
        "no_preview_words_read_rate": {
            "conditional_on_reached_forward_decision": {
                "numerator": no_preview_reads,
                "denominator": len(no_preview_keys),
                "value": (
                    no_preview_reads / len(no_preview_keys)
                    if no_preview_keys
                    else None
                ),
            },
            "across_all_test_tokens": {
                "numerator": no_preview_reads,
                "denominator": all_no_preview_tokens,
                "value": (
                    no_preview_reads / all_no_preview_tokens
                    if all_no_preview_tokens
                    else None
                ),
            },
        },
        "empirical_decision_threshold": estimate_empirical_threshold(records),
        "q_action_histogram": _decision_histogram(records),
        "selectivity_supported": actions["read"] > 0 and actions["skip"] > 0,
    }
    if logs:
        result["behavior_metrics"] = compute_behavior_metrics(logs)
    return result


def _agreement_payload(
    *,
    generated_at: str,
    config_path: Path,
    task_names: Sequence[str],
    seeds: Mapping[str, Any],
    scope: str,
    method: str,
) -> dict[str, Any]:
    return {
        "generated_at": generated_at,
        "config": str(config_path.resolve()),
        "config_sha256": _sha256(config_path),
        "threshold": AGREEMENT_THRESHOLD,
        "method": method,
        "scope": scope,
        "task_names": list(task_names),
        "seeds": dict(seeds),
        "all_seeds_meet_threshold": all(
            bool(record["meets_threshold"]) for record in seeds.values()
        ),
    }


def _write_threshold_plot(
    path: Path,
    seed_records: Mapping[str, Sequence[Mapping[str, Any]]],
    theoretical_threshold: float,
    selectivity: Mapping[str, Any],
) -> None:
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(15, 4), sharex=True, sharey=True)
    bins = np.linspace(0.0, 1.0, 21)
    for axis, (seed, records) in zip(axes, seed_records.items(), strict=True):
        read_q = [record["q"] for record in records if record["action"] == "READ"]
        skip_q = [record["q"] for record in records if record["action"] == "SKIP"]
        axis.hist(read_q, bins=bins, alpha=0.65, label="READ", color="#4477AA")
        axis.hist(skip_q, bins=bins, alpha=0.65, label="SKIP", color="#EE6677")
        axis.axvline(
            theoretical_threshold,
            color="black",
            linestyle="--",
            linewidth=1.5,
            label="theory 0.5997",
        )
        empirical = selectivity["seeds"][seed]["empirical_decision_threshold"][
            "estimated_q_threshold"
        ]
        if empirical is not None:
            axis.axvline(
                empirical,
                color="#228833",
                linestyle=":",
                linewidth=1.8,
                label=f"empirical {empirical:.3f}",
            )
        axis.set_title(f"seed {seed}")
        axis.set_xlabel("preview quality q")
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("forward decisions")
    axes[0].legend(fontsize=8)
    figure.suptitle("Ideal-rational policy READ/SKIP distributions")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def evaluate_runs(
    *,
    config_path: Path,
    artifact_root: Path,
    seeds: Sequence[int] = SEEDS,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    source_config = load_config(config_path)
    theory = _theoretical_threshold(source_config)
    generated_at = datetime.now().astimezone().isoformat(timespec="seconds")
    micro_results: dict[str, Any] = {}
    long_results: dict[str, Any] = {}
    selectivity_results: dict[str, Any] = {}
    seed_records: dict[str, list[dict[str, Any]]] = {}

    for seed in seeds:
        run_dir = artifact_root / f"seed_{seed}" / "ideal_rational"
        resolved_path = run_dir / "resolved_config.yaml"
        checkpoint_path = run_dir / "model.zip"
        metrics_path = run_dir / "metrics.json"
        config = load_config(resolved_path)
        if config.training.seed != seed:
            raise ValueError(f"seed {seed} resolved config records another seed")
        model = load_ppo_model(config, checkpoint_path, device="cpu")
        micro_results[str(seed)] = evaluate_checkpoint_agreement(
            config,
            model,
            seed=seed,
            task_names=list_micro_tasks(),
            config_name=config_path.stem,
        )
        long_results[str(seed)] = evaluate_checkpoint_agreement(
            config,
            model,
            seed=seed,
            task_names=list_length_scaling_tasks(),
            config_name=config_path.stem,
        )

        environment = SentenceResourceRationalEnv(config, split="test")
        try:
            logs = rollout(
                environment,
                model,
                len(environment._sentences),
                seed,
                sentence_indices=list(range(len(environment._sentences))),
            )
        finally:
            environment.close()
        records = _forward_records(logs)
        for action_record in records:
            action_record["seed"] = seed
        seed_records[str(seed)] = records
        record = _selectivity_record(logs, records)
        training_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        record.update(
            {
                "seed": seed,
                "checkpoint": str(checkpoint_path.resolve()),
                "checkpoint_sha256": _sha256(checkpoint_path),
                "checkpoint_reload": training_metrics["checkpoint_reload"],
                "training": training_metrics["training"],
                "micro_agreement": {
                    "matching_states": micro_results[str(seed)]["matching_states"],
                    "compared_states": micro_results[str(seed)]["compared_states"],
                    "value": micro_results[str(seed)]["agreement"],
                    "meets_threshold": micro_results[str(seed)]["meets_threshold"],
                },
                "long_agreement": {
                    "matching_states": long_results[str(seed)]["matching_states"],
                    "compared_states": long_results[str(seed)]["compared_states"],
                    "value": long_results[str(seed)]["agreement"],
                    "meets_threshold": long_results[str(seed)]["meets_threshold"],
                },
            }
        )
        empirical = record["empirical_decision_threshold"]
        empirical["theoretical_q_threshold"] = theory
        empirical["difference_empirical_minus_theoretical"] = (
            empirical["estimated_q_threshold"] - theory
            if empirical["estimated_q_threshold"] is not None
            else None
        )
        selectivity_results[str(seed)] = record

    micro = _agreement_payload(
        generated_at=generated_at,
        config_path=config_path,
        task_names=list_micro_tasks(),
        seeds=micro_results,
        scope="six_original_micro_tasks",
        method=(
            "Deterministic masked checkpoint action at every state on the exact "
            "solver shortest canonical optimal trajectory; any tied exact-optimal "
            "action counts as a match."
        ),
    )
    long = _agreement_payload(
        generated_at=generated_at,
        config_path=config_path,
        task_names=list_length_scaling_tasks(),
        seeds=long_results,
        scope="real_length_scaling_fixtures_L2_to_L8",
        method=(
            "The same state-level deterministic masked agreement method, applied "
            "to the seven stratified real-data length fixtures L=2..8."
        ),
    )
    pooled_records = [
        record for records in seed_records.values() for record in records
    ]
    pooled_logs_summary = {
        "seed_episode_pairs": 60 * len(seeds),
        "forward_records": len(pooled_records),
    }
    pooled = _selectivity_record([], pooled_records)
    pooled.pop("behavior_metrics", None)
    pooled.pop("episodes_completed", None)
    pooled["seed_episode_pairs"] = pooled_logs_summary["seed_episode_pairs"]
    pooled["action_counts"] = {
        name: sum(
            int(record["action_counts"][name])
            for record in selectivity_results.values()
        )
        for name in ("read", "skip", "regress", "stop", "invalid")
    }
    pooled_empirical = pooled["empirical_decision_threshold"]
    pooled_empirical["theoretical_q_threshold"] = theory
    pooled_empirical["difference_empirical_minus_theoretical"] = (
        pooled_empirical["estimated_q_threshold"] - theory
        if pooled_empirical["estimated_q_threshold"] is not None
        else None
    )
    selectivity = {
        "generated_at": generated_at,
        "config": str(config_path.resolve()),
        "config_sha256": _sha256(config_path),
        "protocol": {
            "split": "test",
            "sentences": "all 60 test sentence IDs exactly once in manifest order per seed",
            "deterministic": True,
            "preview_strength": source_config.cognitive_bounds.preview_strength,
            "theoretical_q_threshold": theory,
            "threshold_rule": "READ below q*, SKIP above q* when preview exists",
        },
        "seeds": selectivity_results,
        "pooled": pooled,
        "all_seeds_selective": all(
            bool(record["selectivity_supported"])
            for record in selectivity_results.values()
        ),
        "all_seeds_meet_micro_and_long_agreement": all(
            bool(record["micro_agreement"]["meets_threshold"])
            and bool(record["long_agreement"]["meets_threshold"])
            for record in selectivity_results.values()
        ),
    }
    return micro, long, selectivity


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--artifact-root", type=Path, default=DEFAULT_ARTIFACT_ROOT)
    args = parser.parse_args(argv)
    config_path = args.config.resolve()
    artifact_root = args.artifact_root.resolve()
    micro, long, selectivity = evaluate_runs(
        config_path=config_path,
        artifact_root=artifact_root,
    )
    output = artifact_root / "ideal_rational"
    micro_path = output / "agreement_with_exact.json"
    long_path = output / "agreement_with_exact_long.json"
    selectivity_path = output / "selectivity_analysis.json"
    plot_path = output / "decision_thresholds.png"
    _write_json(micro_path, micro)
    _write_json(long_path, long)
    _write_json(selectivity_path, selectivity)

    seed_records: dict[str, list[dict[str, Any]]] = {}
    for seed in SEEDS:
        run_dir = artifact_root / f"seed_{seed}" / "ideal_rational"
        config = load_config(run_dir / "resolved_config.yaml")
        model = load_ppo_model(config, run_dir / "model.zip", device="cpu")
        environment = SentenceResourceRationalEnv(config, split="test")
        try:
            logs = rollout(
                environment,
                model,
                len(environment._sentences),
                seed,
                sentence_indices=list(range(len(environment._sentences))),
            )
        finally:
            environment.close()
        seed_records[str(seed)] = _forward_records(logs)
    _write_threshold_plot(
        plot_path,
        seed_records,
        float(selectivity["protocol"]["theoretical_q_threshold"]),
        selectivity,
    )
    print(
        json.dumps(
            {
                "micro": str(micro_path),
                "long": str(long_path),
                "selectivity": str(selectivity_path),
                "plot": str(plot_path),
                "all_seeds_selective": selectivity["all_seeds_selective"],
                "all_seeds_meet_micro_and_long_agreement": selectivity[
                    "all_seeds_meet_micro_and_long_agreement"
                ],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
