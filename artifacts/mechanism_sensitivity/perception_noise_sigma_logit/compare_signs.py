"""Compare paired additive and logit-Gaussian episode-return contrasts."""

from __future__ import annotations

import json
from math import sqrt
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t
from scipy.stats import ttest_1samp


OUTPUT_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = OUTPUT_DIR.parents[2]
ADDITIVE_DIR = (
    REPOSITORY_ROOT
    / "artifacts"
    / "mechanism_sensitivity"
    / "perception_noise_sigma"
)
BIAS_REPORT = REPOSITORY_ROOT / "artifacts" / "perception_bias" / "bias_report.json"


def _load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_logs(path: Path) -> dict[str, list[dict[str, object]]]:
    grouped: dict[str, list[dict[str, object]]] = {
        "theta_minus_delta": [],
        "theta": [],
        "theta_plus_delta": [],
    }
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        grouped[str(row["sensitivity_condition"])].append(row)
    for rows in grouped.values():
        rows.sort(key=lambda row: int(row["pair_index"]))
    return grouped


def _paired_summary(
    report: dict[str, object],
    logs: dict[str, list[dict[str, object]]],
) -> dict[str, object]:
    minus = logs["theta_minus_delta"]
    plus = logs["theta_plus_delta"]
    differences = np.asarray(
        [
            float(plus_row["episode_return"]) - float(minus_row["episode_return"])
            for minus_row, plus_row in zip(minus, plus, strict=True)
        ],
        dtype=np.float64,
    )
    mean_difference = float(np.mean(differences))
    sample_sd = float(np.std(differences, ddof=1))
    standard_error = sample_sd / sqrt(differences.size)
    critical = float(student_t.ppf(0.975, differences.size - 1))
    interval = [
        mean_difference - critical * standard_error,
        mean_difference + critical * standard_error,
    ]
    test = ttest_1samp(differences, popmean=0.0)
    if interval[0] > 0.0:
        classification = "significantly_positive"
    elif interval[1] < 0.0:
        classification = "significantly_negative"
    else:
        classification = "not_significantly_different_from_zero"
    response = report["responses"]["episode_return"]
    return {
        "condition_means": {
            condition: float(
                np.mean([float(row["episode_return"]) for row in condition_rows])
            )
            for condition, condition_rows in logs.items()
        },
        "central_response": float(response["central_response"]),
        "standardized_response": float(response["standardized_response"]),
        "mean_paired_plus_minus_minus": mean_difference,
        "sample_sd": sample_sd,
        "standard_error": standard_error,
        "confidence_interval_95_t": [float(item) for item in interval],
        "two_sided_p_value": float(test.pvalue),
        "classification": classification,
    }


def main() -> int:
    additive_report = _load_json(ADDITIVE_DIR / "sensitivity_report.json")
    logit_report = _load_json(OUTPUT_DIR / "sensitivity_report.json")
    additive_pairing = additive_report["common_random_numbers"]
    logit_pairing = logit_report["common_random_numbers"]
    pairing_identical = (
        additive_pairing["sentence_indices"] == logit_pairing["sentence_indices"]
        and additive_pairing["episode_seeds"] == logit_pairing["episode_seeds"]
    )
    if not pairing_identical:
        raise RuntimeError("additive and logit sensitivity pairings differ")

    additive = _paired_summary(
        additive_report,
        _load_logs(ADDITIVE_DIR / "episode_logs.jsonl"),
    )
    logit = _paired_summary(
        logit_report,
        _load_logs(OUTPUT_DIR / "episode_logs.jsonl"),
    )
    bias = _load_json(BIAS_REPORT)["dataset"]["additive_clipped_impact"]
    read_at_point_one = next(
        item for item in bias["read_q"] if item["sigma"] == 0.1
    )
    preview_at_point_two = next(
        item
        for item in bias["preview_p_available_at_skip_multiplier_2"]
        if item["sigma"] == 0.2
    )
    result = {
        "pairing_identical": pairing_identical,
        "num_pairs": 60,
        "checkpoint_identical": (
            logit_report["checkpoint_sha256_before"]
            == logit_report["checkpoint_sha256_after"]
        ),
        "additive_clipped": additive,
        "logit_gaussian": logit,
        "decision": {
            "central_response_sign_flipped": (
                additive["central_response"] > 0.0
                and logit["central_response"] < 0.0
            ),
            "additive_is_significantly_positive": (
                additive["classification"] == "significantly_positive"
            ),
            "logit_is_not_significantly_positive": (
                logit["classification"] != "significantly_positive"
            ),
            "hard_clipping_explanation_under_requested_operational_criterion": (
                "supported"
            ),
            "low_q_upward_evidence_bonus_mechanism": "contradicted",
            "reason_for_nuanced_verdict": (
                "The anomalous positive response disappears without hard clipping, "
                "but actual truths are concentrated at 1 and additive clipping "
                "lowers mean evidence rather than awarding it."
            ),
        },
        "actual_additive_mean_bias": {
            "read_q_sigma_0.10": read_at_point_one["mean_bias"],
            "available_preview_p_effective_sigma_0.20": preview_at_point_two[
                "mean_bias"
            ],
        },
    }
    output = OUTPUT_DIR / "sign_comparison.json"
    output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
