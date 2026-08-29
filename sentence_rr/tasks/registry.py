"""Factories for the two locked v1 task constraints."""

from __future__ import annotations

from collections.abc import Callable

from sentence_rr.configs.schema import TaskConfig


def ordinary_comprehension() -> TaskConfig:
    """Return the ordinary-comprehension task settings from plan section 6."""

    return TaskConfig(
        task_name="ordinary_comprehension",
        time_budget_ms_per_word=600.0,
        remaining_time_observable=False,
        stopping_allowed=True,
        target_coverage=None,
        overtime_is_truncation=False,
        max_steps_per_word=3.0,
    )


def time_pressure() -> TaskConfig:
    """Return the time-pressure task settings from plan section 6."""

    return TaskConfig(
        task_name="time_pressure",
        time_budget_ms_per_word=150.0,
        remaining_time_observable=True,
        stopping_allowed=True,
        target_coverage=None,
        overtime_is_truncation=True,
        max_steps_per_word=3.0,
    )


TASK_FACTORIES: dict[str, Callable[[], TaskConfig]] = {
    "ordinary_comprehension": ordinary_comprehension,
    "time_pressure": time_pressure,
}


def get_task_config(name: str) -> TaskConfig:
    """Construct a registered task config by name."""

    try:
        factory = TASK_FACTORIES[name]
    except KeyError as exc:
        raise ValueError(f"unknown task {name!r}; choices are {tuple(TASK_FACTORIES)}") from exc
    return factory()
