"""Config-driven step costs and terminal utility."""

from __future__ import annotations

from enum import IntEnum
import math
from typing import Any

import numpy as np

from sentence_rr.configs.schema import ValuationConfig


_ACTION_FIELDS = {
    0: ("read_duration_ms", "read_effort_cost", "READ"),
    1: ("skip_duration_ms", "skip_effort_cost", "SKIP"),
    2: ("regress_duration_ms", "regression_effort_cost", "REGRESS"),
    3: ("stop_duration_ms", "stop_effort_cost", "STOP"),
}
_ACTION_NAMES = {fields[2]: code for code, fields in _ACTION_FIELDS.items()}


def _action_code(action: int | str | IntEnum) -> int:
    if isinstance(action, str):
        try:
            return _ACTION_NAMES[action.upper()]
        except KeyError as exc:
            raise ValueError(f"unknown action name {action!r}") from exc
    if isinstance(action, bool):
        raise ValueError("boolean is not an action")
    try:
        code = int(action)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"action must identify READ, SKIP, REGRESS, or STOP; got {action!r}") from exc
    if code not in _ACTION_FIELDS:
        raise ValueError(f"unknown action code {code}")
    return code


def step_reward(
    action: int | str | IntEnum,
    valuation: ValuationConfig,
) -> tuple[float, dict[str, float | str]]:
    """Return the action cost and a diagnostic decomposition.

    Duration and effort are looked up exclusively on ``valuation``.  The locked
    formula is ``-(time_cost_per_ms * duration + effort_cost)``.
    """

    if not isinstance(valuation, ValuationConfig):
        raise TypeError("valuation must be a ValuationConfig")
    code = _action_code(action)
    duration_field, effort_field, action_name = _ACTION_FIELDS[code]
    duration = float(getattr(valuation, duration_field))
    effort = float(getattr(valuation, effort_field))
    time_cost = float(valuation.time_cost_per_ms) * duration
    reward = -(time_cost + effort)
    return reward, {
        "action": action_name,
        "duration_ms": duration,
        "time_cost": time_cost,
        "effort_cost": effort,
        "time_penalty": -time_cost,
        "effort_penalty": -effort,
        "step_reward": reward,
    }


def terminal_reward(
    beliefs: np.ndarray | list[float] | tuple[float, ...],
    time_spent: float,
    time_budget: float,
    valuation: ValuationConfig,
    *,
    weights: np.ndarray | list[float] | tuple[float, ...] | None = None,
    truncated_by_time: bool = False,
    truncated_by_steps: bool = False,
) -> tuple[float, dict[str, float | bool | str]]:
    """Return terminal comprehension utility and its complete decomposition.

    Under v1, ``beliefs`` is the all-word posterior-belief vector and ``weights``
    is omitted, reproducing the arithmetic mean.  Under v2, the caller passes
    acquired-information values and task-relevance weights, so ``C`` is exactly
    ``sum(w_i*a_i)/sum(w_i)``.  In the backward-compatible ``mean`` utility
    mode, utility is based on normalized ``C``.  In ``per_word`` mode, linear
    utility is instead ``comprehension_utility_weight_per_word * sum(w_i*a_i)``;
    the marginal value of acquiring one fixed-weight word therefore no longer
    shrinks with sentence length.  ``U`` is the corresponding weighted fraction
    below ``understood_threshold``.  Overtime is
    ``max(0, time_spent - time_budget) / time_budget``.  With the ``linear``
    shape, comprehension utility is ``weight*C``.  With ``saturating``, it is
    ``weight*sigmoid(C)`` using the configured scale and shift.

    ``deadline_miss_cost`` is subtracted exactly once when
    ``truncated_by_time=True``.  This is a subjective task-failure valuation,
    not a cognitive or forgetting mechanism.  Pure step-limit truncation is an
    implementation guardrail and does not incur the cost.  If both flags are
    true, the cost applies because the time deadline was in fact missed.

    Saturation implements satisficing: once the agent's own comprehension is
    good enough for the task, further sampling has sharply diminishing
    marginal value.  That is a core resource-rational account of stopping in
    reading, not a term added merely to make the utility curve look smoother.
    """

    if not isinstance(valuation, ValuationConfig):
        raise TypeError("valuation must be a ValuationConfig")
    if type(truncated_by_time) is not bool:
        raise TypeError("truncated_by_time must be bool")
    if type(truncated_by_steps) is not bool:
        raise TypeError("truncated_by_steps must be bool")
    values = np.asarray(beliefs, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("beliefs must be a non-empty one-dimensional sequence")
    if not np.all(np.isfinite(values)) or np.any(values < 0.0) or np.any(values > 1.0):
        raise ValueError("beliefs must contain finite values in [0, 1]")
    if weights is None:
        relevance = np.ones(values.size, dtype=np.float64)
    else:
        relevance = np.asarray(weights, dtype=np.float64)
        if relevance.ndim != 1 or relevance.shape != values.shape:
            raise ValueError("weights must be one-dimensional and match beliefs")
        if not np.all(np.isfinite(relevance)) or np.any(relevance < 0.0):
            raise ValueError("weights must contain finite values >= 0")
        if float(np.sum(relevance)) <= 0.0:
            raise ValueError("weights must have a positive sum")
    spent = float(time_spent)
    budget = float(time_budget)
    if not np.isfinite(spent) or spent < 0.0:
        raise ValueError("time_spent must be finite and >= 0")
    if not np.isfinite(budget) or budget <= 0.0:
        raise ValueError("time_budget must be finite and > 0")

    relevance_sum = float(np.sum(relevance))
    weighted_information_sum = float(np.dot(relevance, values))
    comprehension = weighted_information_sum / relevance_sum
    missed_fraction = float(
        np.dot(
            relevance,
            values < float(valuation.understood_threshold),
        )
        / relevance_sum
    )
    overtime_ratio = max(0.0, spent - budget) / budget
    if valuation.comprehension_utility_shape == "linear":
        shaped_comprehension = comprehension
    else:
        logit = float(valuation.comprehension_sigmoid_scale) * (
            comprehension - float(valuation.comprehension_sigmoid_shift)
        )
        if logit >= 0.0:
            shaped_comprehension = 1.0 / (1.0 + math.exp(-logit))
        else:
            exp_logit = math.exp(logit)
            shaped_comprehension = exp_logit / (1.0 + exp_logit)
    if valuation.comprehension_utility_mode == "mean":
        utility = (
            float(valuation.comprehension_utility_weight)
            * shaped_comprehension
        )
    else:
        # ValuationConfig rejects the ambiguous saturating/per-word pairing.
        utility = (
            float(valuation.comprehension_utility_weight_per_word)
            * weighted_information_sum
        )
    missed_penalty = float(valuation.missed_information_cost) * missed_fraction
    overtime_penalty = float(valuation.overtime_cost) * overtime_ratio
    deadline_miss_penalty = (
        float(valuation.deadline_miss_cost) if truncated_by_time else 0.0
    )
    reward = utility - missed_penalty - overtime_penalty - deadline_miss_penalty
    return reward, {
        "terminal_comprehension": comprehension,
        "raw_comprehension": comprehension,
        "shaped_comprehension": shaped_comprehension,
        "weighted_information_sum": weighted_information_sum,
        "relevance_weight_sum": relevance_sum,
        "comprehension_utility_mode": valuation.comprehension_utility_mode,
        "missed_information_fraction": missed_fraction,
        "overtime_ratio": overtime_ratio,
        "comprehension_utility": utility,
        "missed_information_cost": missed_penalty,
        "overtime_cost": overtime_penalty,
        "deadline_miss_cost": deadline_miss_penalty,
        "missed_information_penalty": -missed_penalty,
        "overtime_penalty": -overtime_penalty,
        "deadline_miss_penalty": -deadline_miss_penalty,
        "truncated_by_time": truncated_by_time,
        "truncated_by_steps": truncated_by_steps,
        "terminal_reward": reward,
    }
