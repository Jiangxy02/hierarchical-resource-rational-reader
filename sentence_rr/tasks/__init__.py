"""Task definitions for the shared sentence environment."""

from sentence_rr.tasks.registry import (
    get_task_config,
    ordinary_comprehension,
    time_pressure,
)

__all__ = ["get_task_config", "ordinary_comprehension", "time_pressure"]
