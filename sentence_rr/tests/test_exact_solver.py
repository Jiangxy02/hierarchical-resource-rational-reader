from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest

from sentence_rr.configs.schema import load_config
from sentence_rr.data.micro_tasks import (
    list_length_scaling_tasks,
    list_micro_tasks,
)
from sentence_rr.envs.sentence_rr_env import Action
from sentence_rr.evaluation.exact_solver import (
    ExactSolver,
    action_names,
    build_critical_point_scan,
    build_length_gate_evidence,
    build_length_scaling_diagnosis,
    build_micro_problem,
    compare_solver_and_env,
)


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def _solve(config_name: str, task_name: str):
    config = load_config(CONFIG_DIR / f"{config_name}.yaml")
    problem = build_micro_problem(
        config,
        task_name,
        config_name=config_name,
    )
    return ExactSolver(problem).solve()


def test_exact_solver_reads_on_single_word_task() -> None:
    """T7a test 15: READ is the sole exact initial optimum."""

    solution = _solve("ideal_accuracy_sanity", "single_word_no_preview")

    assert solution.optimal_value == Fraction(100)
    assert solution.initial_optimal_actions == (Action.READ,)
    assert solution.optimal_sequence_count == 1
    assert solution.enumeration_complete
    assert action_names(solution.optimal_sequences[0]) == ["READ", "STOP"]


def test_exact_solver_allows_selective_skip() -> None:
    """T7a test 16: preview itself drives strict, selective SKIP."""

    solution = _solve("ideal_rational_reader", "one_valid_preview")
    problem = solution.solver.problem

    assert problem.words == ("seen", "opaque")
    assert problem.relevance_weights == (Fraction(1), Fraction(1))
    assert problem.preview_qualities[0] == Fraction(3, 4)
    assert problem.preview_values[0] == Fraction(9, 16)
    assert problem.preview_values[0] >= problem.understood_threshold
    assert solution.optimal_sequence_count == 1
    assert action_names(solution.optimal_sequences[0]) == [
        "SKIP",
        "READ",
        "STOP",
    ]
    all_read = (Action.READ, Action.READ, Action.STOP)
    assert not solution.solver.is_optimal_sequence(all_read)
    # S4c explicitly changed this semantic margin: per-word utility and the
    # recalibrated time price move the old mean-mode 13/200000 near-tie to a
    # robust preview-driven SKIP advantage of 4507/20000.
    assert (
        solution.optimal_value
        - solution.solver.evaluate_sequence(all_read).total_return
        == Fraction(4507, 20_000)
    )

    missing = _solve("ideal_rational_reader", "one_missing_preview")
    assert missing.solver.problem.has_preview[0] is False
    assert missing.initial_optimal_actions == (Action.READ,)
    assert action_names(missing.optimal_sequences[0]) == [
        "READ",
        "SKIP",
        "STOP",
    ]
    assert all(
        levels[0] == 2
        for levels in missing.optimal_terminal_information_levels
    )

    low_relevance = _solve("ideal_rational_reader", "one_low_relevance")
    low_problem = low_relevance.solver.problem

    assert low_problem.words == ("key", "aside", "answer")
    assert low_problem.preview_qualities[1] == Fraction(13, 20)
    assert low_relevance.optimal_sequence_count == 1
    assert action_names(low_relevance.optimal_sequences[0]) == [
        "READ",
        "SKIP",
        "READ",
        "STOP",
    ]
    low_all_read = (Action.READ, Action.READ, Action.READ, Action.STOP)
    assert not low_relevance.solver.is_optimal_sequence(low_all_read)

    sanity_config = load_config(CONFIG_DIR / "ideal_accuracy_sanity.yaml")
    rational_config = load_config(CONFIG_DIR / "ideal_rational_reader.yaml")
    scan = build_critical_point_scan(sanity_config, rational_config)
    audited = scan["baselines"]["audited_s3_attempt_2"]
    rollback = scan["baselines"]["effort_rollback_baseline"]
    assert audited["time_cost_per_ms"]["exact_threshold"]["exact"] == (
        "833/7800"
    )
    assert audited["preview_strength"]["extrapolated_exact_threshold"][
        "exact"
    ] == "4739/3750"
    assert not audited["preview_strength"]["feasible_flip_in_schema_domain"]
    assert not audited["understood_threshold"]["feasible_flip_in_schema_domain"]
    assert rollback["time_cost_per_ms"]["exact_threshold"]["exact"] == (
        "67/600"
    )
    assert scan["sanity_control"]["unaffected"]
    assert scan["selected_b7"]["satisfied"]
    assert scan["selected_b8"]["satisfied"]


@pytest.mark.parametrize(
    ("config_name", "task_name", "actions"),
    [
        (
            "ideal_accuracy_sanity",
            "single_word_no_preview",
            (Action.READ, Action.STOP),
        ),
        (
            "ideal_accuracy_sanity",
            "three_all_relevant",
            (Action.SKIP, Action.SKIP, Action.SKIP, Action.STOP),
        ),
        (
            "ideal_rational_reader",
            "one_low_relevance",
            (Action.READ, Action.SKIP, Action.READ, Action.STOP),
        ),
        (
            "ideal_rational_reader",
            "one_missing_preview",
            (Action.SKIP, Action.READ, Action.STOP),
        ),
        (
            "ideal_rational_reader",
            "skip_then_regress",
            (
                Action.SKIP,
                Action.READ,
                Action.REGRESS,
                Action.READ,
                Action.READ,
                Action.STOP,
            ),
        ),
    ],
)
def test_solver_return_matches_env_return(
    config_name: str,
    task_name: str,
    actions: tuple[Action, ...],
) -> None:
    config = load_config(CONFIG_DIR / f"{config_name}.yaml")
    comparison = compare_solver_and_env(
        config,
        config_name,
        task_name,
        actions,
    )

    assert comparison["pass"]
    assert comparison["total_absolute_error"] <= 1e-12
    assert max(comparison["step_absolute_errors"]) <= 1e-12


def test_all_skip_not_in_optimal_set() -> None:
    for config_name in (
        "ideal_accuracy_sanity",
        "ideal_rational_reader",
    ):
        for task_name in list_micro_tasks():
            solution = _solve(config_name, task_name)
            all_skip = (
                (Action.SKIP,) * solution.solver.problem.length
                + (Action.STOP,)
            )
            assert not solution.solver.is_optimal_sequence(all_skip), (
                config_name,
                task_name,
            )


def test_per_word_long_fixtures_pass_b9_and_b10() -> None:
    config = load_config(CONFIG_DIR / "ideal_rational_reader.yaml")
    solutions = {
        task_name: ExactSolver(
            build_micro_problem(
                config,
                task_name,
                config_name="ideal_rational_reader",
            )
        ).solve()
        for task_name in list_length_scaling_tasks()
    }
    evidence = build_length_gate_evidence(solutions)

    assert evidence["checks"] == {"B9": True, "B10": True}
    assert evidence["B10"]["skip_ratio_interval_width"]["exact"] == "1/6"
    for length in (6, 7, 8):
        row = evidence["by_task"][f"real_length_{length}"]
        assert row["all_skip_gap"]["decimal"] > 0.0
        assert row["all_read_gap"]["decimal"] > 0.0
        assert row["all_materialized_optima_mixed"]


def test_mean_length_diagnosis_attributes_collapse_to_environment() -> None:
    config = load_config(CONFIG_DIR / "ideal_rational_reader.yaml")
    diagnosis = build_length_scaling_diagnosis(config)

    curve = diagnosis["length_2_to_8_curve"]
    assert [row["length"] for row in curve] == list(range(2, 9))
    assert diagnosis["first_length_without_any_optimal_read"] == 6
    assert curve[4]["optimal_action_sequence"] == ["SKIP"] * 6 + ["STOP"]
    assert curve[5]["optimal_action_sequence"] == ["SKIP"] * 7 + ["STOP"]
    assert curve[6]["optimal_action_sequence"] == ["SKIP"] * 7 + ["STOP"]
    assert curve[6]["all_skip_gap"]["exact"] == "340001/100000"

    extrapolation = diagnosis["length_22_extrapolation"]
    assert extrapolation["strict_dominance_certificate_pass"]
    assert extrapolation["all_length_22_optima_use_no_read"]
    assert extrapolation[
        "all_length_22_optima_are_skip_only_prefix_or_immediate_stop"
    ]
    assert not extrapolation["literal_full_sentence_all_skip_is_always_optimal"]
    assert diagnosis["attribution"]["cause"] == (
        "environment_utility_scaling_defect"
    )
