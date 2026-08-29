"""Measure boundary-clipping bias and its scale in the locked sentence data."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import json
from math import erf, pi, sqrt
from pathlib import Path
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from sentence_rr.data.sentences import load_sentences


OUTPUT_DIR = Path(__file__).resolve().parent
Q_GRID = np.asarray([0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0])
SIGMA_GRID = np.asarray([0.0, 0.05, 0.08, 0.10, 0.12, 0.20, 0.24])
SAMPLES_PER_CELL = 500_000
RNG_SEED = 20260828
# This is over four standard errors in the noisiest endpoint cell.  The exact
# double-bound analytic result differs from the requested half-normal endpoint
# approximation by less than 1e-6 on this sigma grid.
ENDPOINT_ABS_TOLERANCE = 8.0e-4


@dataclass(frozen=True)
class DistributionSummary:
    """Compact distribution and additive-clipping impact summary."""

    count: int
    minimum: float
    median: float
    mean: float
    maximum: float
    proportion_lt_0_2: float


def _standard_normal_pdf(value: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * np.square(value)) / sqrt(2.0 * pi)


def _standard_normal_cdf(value: np.ndarray) -> np.ndarray:
    erf_values = np.fromiter(
        (erf(float(item) / sqrt(2.0)) for item in value.flat),
        dtype=np.float64,
        count=value.size,
    )
    return 0.5 * (1.0 + erf_values.reshape(value.shape))


def analytic_clipped_mean(values: np.ndarray, sigma: float) -> np.ndarray:
    """Return the exact mean of ``clip(values + N(0,sigma), 0, 1)``."""

    truths = np.asarray(values, dtype=np.float64)
    if sigma == 0.0:
        return truths.copy()
    lower = -truths / sigma
    upper = (1.0 - truths) / sigma
    middle_probability = _standard_normal_cdf(upper) - _standard_normal_cdf(lower)
    middle_first_moment = truths * middle_probability + sigma * (
        _standard_normal_pdf(lower) - _standard_normal_pdf(upper)
    )
    upper_atom = 1.0 - _standard_normal_cdf(upper)
    return middle_first_moment + upper_atom


def _summary(values: np.ndarray) -> DistributionSummary:
    return DistributionSummary(
        count=int(values.size),
        minimum=float(np.min(values)),
        median=float(np.median(values)),
        mean=float(np.mean(values)),
        maximum=float(np.max(values)),
        proportion_lt_0_2=float(np.mean(values < 0.2)),
    )


def _impact(values: np.ndarray, sigma: float) -> dict[str, float]:
    biases = analytic_clipped_mean(values, sigma) - values
    return {
        "sigma": float(sigma),
        "mean_bias": float(np.mean(biases)),
        "median_bias": float(np.median(biases)),
        "minimum_bias": float(np.min(biases)),
        "maximum_bias": float(np.max(biases)),
        "mean_truth": float(np.mean(values)),
        "mean_evidence": float(np.mean(values + biases)),
        "relative_mean_shift": (
            float(np.mean(biases) / np.mean(values))
            if float(np.mean(values)) != 0.0
            else 0.0
        ),
    }


def measure_grid() -> tuple[list[dict[str, float | int | bool]], np.ndarray]:
    """Run fixed-seed Monte Carlo independently in every requested grid cell."""

    seed_sequences = np.random.SeedSequence(RNG_SEED).spawn(
        int(Q_GRID.size * SIGMA_GRID.size)
    )
    rows: list[dict[str, float | int | bool]] = []
    bias_matrix = np.empty((Q_GRID.size, SIGMA_GRID.size), dtype=np.float64)
    cell = 0
    for q_index, q in enumerate(Q_GRID):
        for sigma_index, sigma in enumerate(SIGMA_GRID):
            if sigma == 0.0:
                samples = np.full(SAMPLES_PER_CELL, q, dtype=np.float64)
            else:
                rng = np.random.default_rng(seed_sequences[cell])
                samples = np.clip(
                    q + rng.normal(0.0, sigma, size=SAMPLES_PER_CELL),
                    0.0,
                    1.0,
                )
            cell += 1
            measured_mean = float(np.mean(samples))
            bias = measured_mean - float(q)
            exact_mean = float(
                analytic_clipped_mean(np.asarray([q]), float(sigma))[0]
            )
            endpoint_half_normal_mean = float("nan")
            endpoint_abs_error = float("nan")
            endpoint_within_tolerance = False
            if q == 0.0:
                endpoint_half_normal_mean = (
                    0.0 if sigma == 0.0 else float(sigma / sqrt(2.0 * pi))
                )
            elif q == 1.0:
                endpoint_half_normal_mean = (
                    1.0 if sigma == 0.0 else float(1.0 - sigma / sqrt(2.0 * pi))
                )
            if q in (0.0, 1.0):
                endpoint_abs_error = abs(measured_mean - endpoint_half_normal_mean)
                endpoint_within_tolerance = (
                    endpoint_abs_error <= ENDPOINT_ABS_TOLERANCE
                )
            rows.append(
                {
                    "q": float(q),
                    "sigma": float(sigma),
                    "sample_count": SAMPLES_PER_CELL,
                    "mc_mean": measured_mean,
                    "mc_bias": bias,
                    "exact_clipped_mean": exact_mean,
                    "mc_exact_abs_error": abs(measured_mean - exact_mean),
                    "endpoint_half_normal_mean": endpoint_half_normal_mean,
                    "endpoint_abs_error": endpoint_abs_error,
                    "endpoint_within_tolerance": endpoint_within_tolerance,
                }
            )
            bias_matrix[q_index, sigma_index] = bias
    return rows, bias_matrix


def write_bias_table(rows: list[dict[str, float | int | bool]]) -> Path:
    output_path = OUTPUT_DIR / "bias_table.csv"
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def write_heatmap(bias_matrix: np.ndarray) -> Path:
    output_path = OUTPUT_DIR / "bias_heatmap.png"
    bound = float(np.max(np.abs(bias_matrix)))
    fig, axis = plt.subplots(figsize=(9.0, 6.2), constrained_layout=True)
    image = axis.imshow(
        bias_matrix,
        cmap="RdBu_r",
        vmin=-bound,
        vmax=bound,
        aspect="auto",
        origin="lower",
    )
    axis.set_xticks(range(SIGMA_GRID.size), [f"{item:.2f}" for item in SIGMA_GRID])
    axis.set_yticks(range(Q_GRID.size), [f"{item:.2f}" for item in Q_GRID])
    axis.set_xlabel("additive noise sigma")
    axis.set_ylabel("bounded truth q")
    axis.set_title("Monte Carlo bias: E[clip(q + N(0, sigma), 0, 1)] - q")
    for row in range(Q_GRID.size):
        for column in range(SIGMA_GRID.size):
            value = bias_matrix[row, column]
            axis.text(
                column,
                row,
                f"{value:+.4f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if abs(value) > bound * 0.52 else "black",
            )
    fig.colorbar(image, ax=axis, label="bias")
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def dataset_summary() -> dict[str, object]:
    sentences = load_sentences()
    read_q = np.asarray(
        [
            value
            for sentence in sentences
            for value in sentence["ranked_word_integration_probability"]
        ],
        dtype=np.float64,
    )
    preview_p_all = np.asarray(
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
    preview_p_available = preview_p_all[has_preview]
    read_impacts = [_impact(read_q, sigma) for sigma in (0.08, 0.10, 0.12)]
    preview_impacts_available = [
        _impact(preview_p_available, sigma) for sigma in (0.16, 0.20, 0.24)
    ]
    preview_impacts_all_words = []
    for impact in preview_impacts_available:
        available_weight = float(np.mean(has_preview))
        weighted_bias = float(impact["mean_bias"] * available_weight)
        preview_impacts_all_words.append(
            {
                **impact,
                "mean_bias_over_all_words_with_missing_preview_forced_to_zero": (
                    weighted_bias
                ),
                "mean_evidence_over_all_words": float(
                    np.mean(preview_p_all) + weighted_bias
                ),
            }
        )
    return {
        "definitions": {
            "read_q": "ranked_word_integration_probability for every word",
            "preview_p_available": (
                "preview_integration_probability for words with at least one "
                "prediction candidate; this is the truth actually noised on SKIP"
            ),
            "preview_p_all": (
                "preview_integration_probability over all words, including exact "
                "structural zeros where missing candidates disable noise"
            ),
        },
        "read_q": asdict(_summary(read_q)),
        "preview_p_available": asdict(_summary(preview_p_available)),
        "preview_p_all": asdict(_summary(preview_p_all)),
        "preview_availability": {
            "available_count": int(np.count_nonzero(has_preview)),
            "missing_count": int(np.count_nonzero(~has_preview)),
            "available_proportion": float(np.mean(has_preview)),
            "missing_proportion": float(np.mean(~has_preview)),
        },
        "additive_clipped_impact": {
            "read_q": read_impacts,
            "preview_p_available_at_skip_multiplier_2": preview_impacts_available,
            "preview_p_all_words_at_skip_multiplier_2": preview_impacts_all_words,
        },
    }


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, bias_matrix = measure_grid()
    bias_table = write_bias_table(rows)
    heatmap = write_heatmap(bias_matrix)
    distributions = dataset_summary()
    endpoint_rows = [row for row in rows if row["q"] in (0.0, 1.0)]
    endpoint_pass = all(bool(row["endpoint_within_tolerance"]) for row in endpoint_rows)
    report = {
        "monte_carlo": {
            "rng_seed": RNG_SEED,
            "samples_per_cell": SAMPLES_PER_CELL,
            "endpoint_half_normal_formulas": {
                "q=0": "E = sigma / sqrt(2*pi)",
                "q=1": "E = 1 - sigma / sqrt(2*pi)",
            },
            "endpoint_absolute_tolerance": ENDPOINT_ABS_TOLERANCE,
            "all_endpoint_cells_within_tolerance": endpoint_pass,
            "maximum_endpoint_absolute_error": float(
                max(float(row["endpoint_abs_error"]) for row in endpoint_rows)
            ),
            "exact_double_bound_note": (
                "exact_clipped_mean includes both bounds; the requested half-normal "
                "endpoint formulas omit the exponentially tiny opposite-bound tail"
            ),
        },
        "dataset": distributions,
        "outputs": {
            "bias_table": str(bias_table),
            "heatmap": str(heatmap),
        },
    }
    report_path = OUTPUT_DIR / "bias_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({**report, "report": str(report_path)}, indent=2, ensure_ascii=False))
    if not endpoint_pass:
        raise RuntimeError("Monte Carlo endpoint check exceeded declared tolerance")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
