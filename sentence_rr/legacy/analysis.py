"""Analysis for the legacy word-skipping and regression baseline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import statsmodels.api as sm


BIN_COUNT_CONTINUOUS = 12
SIMULATION_COLOR = "#2ca02c"
REGRESSION_COLUMNS = [
    "panel_index",
    "panel_name",
    "series",
    "intercept",
    "slope",
    "r2",
    "n",
]

PANEL_SPECS = (
    {
        "panel_index": 1,
        "panel_name": "skip_vs_length",
        "x_col": "length",
        "y_col": "skip_probability",
        "x_label": "Word length",
        "y_label": "Skip probability",
        "integer_x": True,
    },
    {
        "panel_index": 2,
        "panel_name": "skip_vs_logit_predictability",
        "x_col": "logit_predictability",
        "y_col": "skip_probability",
        "x_label": "Logit predictability",
        "y_label": "Skip probability",
        "integer_x": False,
    },
    {
        "panel_index": 3,
        "panel_name": "skip_vs_log_frequency",
        "x_col": "log_frequency",
        "y_col": "skip_probability",
        "x_label": "Log frequency",
        "y_label": "Skip probability",
        "integer_x": False,
    },
    {
        "panel_index": 4,
        "panel_name": "regression_vs_difficulty",
        "x_col": "difficulty",
        "y_col": "regression_probability",
        "x_label": "Word difficulty",
        "y_label": "Regression probability",
        "integer_x": False,
    },
)


def aggregate_word_occurrences(word_level: pd.DataFrame) -> pd.DataFrame:
    """Match the legacy occurrence aggregation before plotting.

    ``analyze_sim_results_word_regression_and_skip_probabilities.py`` keys an
    occurrence by sentence id, word id, and cleaned token, averages continuous
    features across repeated episodes, and turns the two Boolean outcomes into
    probabilities.  Its length analysis explicitly uses ``len(word_clean)``.
    """

    required = {
        "sentence_id",
        "word_id",
        "word_clean",
        "frequency",
        "log_frequency",
        "difficulty",
        "predictability",
        "logit_predictability",
        "is_first_pass_skip",
        "is_regression_target",
    }
    missing = sorted(required.difference(word_level.columns))
    if missing:
        raise ValueError(f"word-level data is missing required columns: {missing}")

    work = word_level.copy()
    work["length"] = work["word_clean"].fillna("").astype(str).str.len()
    work["is_first_pass_skip"] = work["is_first_pass_skip"].astype(float)
    work["is_regression_target"] = work["is_regression_target"].astype(float)
    grouped = (
        work.groupby(
            ["sentence_id", "word_id", "word_clean"],
            as_index=False,
            sort=False,
            dropna=False,
        )
        .agg(
            length=("length", "first"),
            frequency=("frequency", "mean"),
            log_frequency=("log_frequency", "mean"),
            difficulty=("difficulty", "mean"),
            predictability=("predictability", "mean"),
            logit_predictability=("logit_predictability", "mean"),
            skip_probability=("is_first_pass_skip", "mean"),
            regression_probability=("is_regression_target", "mean"),
            total_occurrences=("word_id", "size"),
        )
    )
    return grouped


def bin_series(
    x: np.ndarray,
    y: np.ndarray,
    *,
    integer_x: bool,
    n_bins: int = BIN_COUNT_CONTINUOUS,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the exact integer/equal-width binning used by legacy ``plot.py``."""

    x_array = np.asarray(x, dtype=float)
    y_array = np.asarray(y, dtype=float)
    finite = np.isfinite(x_array) & np.isfinite(y_array)
    x_array = x_array[finite]
    y_array = y_array[finite]
    if x_array.size == 0:
        return np.asarray([], dtype=float), np.asarray([], dtype=float)

    if integer_x:
        integer_values = np.round(x_array).astype(int)
        x_binned: list[float] = []
        y_binned: list[float] = []
        for value in np.unique(integer_values):
            mask = integer_values == value
            x_binned.append(float(value))
            y_binned.append(float(np.mean(y_array[mask])))
        return np.asarray(x_binned), np.asarray(y_binned)

    lower = float(np.min(x_array))
    upper = float(np.max(x_array))
    if not np.isfinite(lower) or not np.isfinite(upper) or lower == upper:
        return np.asarray([], dtype=float), np.asarray([], dtype=float)
    edges = np.linspace(lower, upper, n_bins + 1)
    x_binned = []
    y_binned = []
    for index in range(len(edges) - 1):
        if index < len(edges) - 2:
            mask = (x_array >= edges[index]) & (x_array < edges[index + 1])
        else:
            mask = (x_array >= edges[index]) & (x_array <= edges[index + 1])
        if np.any(mask):
            x_binned.append(float((edges[index] + edges[index + 1]) / 2.0))
            y_binned.append(float(np.mean(y_array[mask])))
    return np.asarray(x_binned), np.asarray(y_binned)


def _fit_ols(x: np.ndarray, y: np.ndarray) -> Any:
    if len(x) < 3:
        raise ValueError(f"OLS requires at least three binned observations; got {len(x)}")
    design = sm.add_constant(np.asarray(x, dtype=float), has_constant="add")
    return sm.OLS(np.asarray(y, dtype=float), design).fit()


def _plot_panel(
    aggregated: pd.DataFrame, panel: dict[str, Any], output_dir: Path
) -> dict[str, Any]:
    x_binned, y_binned = bin_series(
        aggregated[panel["x_col"]].to_numpy(),
        aggregated[panel["y_col"]].to_numpy(),
        integer_x=bool(panel["integer_x"]),
    )
    model = _fit_ols(x_binned, y_binned)

    figure, axis = plt.subplots(figsize=(3.0, 3.0))
    axis.scatter(
        x_binned,
        y_binned,
        s=36,
        facecolor="none",
        edgecolor=SIMULATION_COLOR,
        linewidth=1.0,
    )
    x_line = np.linspace(float(np.min(x_binned)), float(np.max(x_binned)), 200)
    prediction_design = sm.add_constant(x_line, has_constant="add")
    prediction = model.get_prediction(prediction_design)
    prediction_frame = prediction.summary_frame(alpha=0.05)
    axis.fill_between(
        x_line,
        prediction_frame["mean_ci_lower"].to_numpy(),
        prediction_frame["mean_ci_upper"].to_numpy(),
        color=SIMULATION_COLOR,
        alpha=0.5,
    )
    axis.plot(
        x_line,
        prediction_frame["mean"].to_numpy(),
        "--",
        linewidth=2.0,
        color=SIMULATION_COLOR,
        label="Simulation",
    )
    axis.set_xlabel(panel["x_label"])
    axis.set_ylabel(panel["y_label"])
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(False)
    axis.xaxis.set_major_locator(
        MaxNLocator(nbins=6, integer=bool(panel["integer_x"]))
    )
    axis.yaxis.set_major_locator(MaxNLocator(nbins=6))
    axis.legend(loc="best", frameon=False)
    figure.savefig(
        output_dir / f"{panel['panel_name']}.png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.05,
    )
    plt.close(figure)

    return {
        "panel_index": int(panel["panel_index"]),
        "panel_name": str(panel["panel_name"]),
        "series": "simulation",
        "intercept": float(model.params[0]),
        "slope": float(model.params[1]),
        "r2": float(model.rsquared),
        "n": int(model.nobs),
    }


def analyze_word_level(
    word_level: pd.DataFrame, output_dir: str | Path
) -> list[dict[str, Any]]:
    """Create four PNG panels and the compact repository-compatible TSV."""

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    aggregated = aggregate_word_occurrences(word_level)
    records = [_plot_panel(aggregated, panel, destination) for panel in PANEL_SPECS]
    pd.DataFrame(records, columns=REGRESSION_COLUMNS).to_csv(
        destination / "regression_stats.tsv",
        sep="\t",
        index=False,
        float_format="%.6f",
    )
    return records
