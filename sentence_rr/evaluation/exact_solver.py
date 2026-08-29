"""Exact finite-horizon solver for deterministic ``v2_ideal`` micro tasks.

The solver uses the complete Markov state required by the locked T7a plan:
``(cursor, information_levels, ever_reached, steps, time_ticks)``.  Information
levels are the finite lattice ``{0, 1, 2}``, durations are integer multiples of
five milliseconds, and every cost, utility, comparison, and Bellman value uses
``fractions.Fraction``.  No continuous quantity is rounded or quantized.

Repeated SKIP at the same relative position is an exact information no-op when
the word is already at PREVIEW or FULL.  This mirrors
``mechanisms.information.update_information_level`` and is the explicit v2
modelling assumption that a second parafoveal glimpse from the same relative
position supplies no additional information.

The backward dynamic program memoizes every reachable state and retains every
action tied at the exact optimum.  A separate forward reachability certificate
performs safe dominance pruning: a prefix with strictly lower accumulated
reward and no less elapsed time is discarded only when cursor, lattice,
frontier bitmap, and step count are identical.  Equal prefixes are retained in
the path count, so ties are never destroyed.  When the number of optimal action
sequences exceeds the serialization limit, the exact count and complete
``is_optimal_sequence`` membership oracle replace materializing the full set.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from datetime import datetime
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

from sentence_rr.configs.schema import ExperimentConfig, load_config
from sentence_rr.data.micro_tasks import (
    list_length_scaling_tasks,
    list_micro_tasks,
    load_micro_task,
)
from sentence_rr.envs.sentence_rr_env import (
    Action,
    SentenceResourceRationalEnv,
)


TICK_MS = 5
SOLVER_VERSION = "t7a-exact-fraction-dp-v3-per-word"
DEFAULT_ENUMERATION_LIMIT = 100_000
DEFAULT_SEQUENCE_SAMPLE_LIMIT = 32
SCAN_EPSILON = Fraction(1, 1_000_000)


def _fraction(value: object, name: str) -> Fraction:
    """Convert a finite real/config scalar to its exact decimal rational."""

    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite real number")
    try:
        rendered = str(value)
        numeric = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite real number") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be a finite real number")
    return Fraction(rendered)


def _fraction_text(value: Fraction) -> str:
    return (
        str(value.numerator)
        if value.denominator == 1
        else f"{value.numerator}/{value.denominator}"
    )


def fraction_record(value: Fraction) -> dict[str, str | float]:
    """Return a JSON-safe exact/decimal representation of one rational."""

    return {
        "exact": _fraction_text(value),
        "decimal": float(value),
    }


def _normalize_action(action: Action | int | str) -> Action:
    if isinstance(action, Action):
        return action
    if isinstance(action, str):
        try:
            return Action[action.upper()]
        except KeyError as exc:
            raise ValueError(f"unknown action name {action!r}") from exc
    if isinstance(action, bool):
        raise ValueError("boolean is not an action")
    try:
        return Action(int(action))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"unknown action {action!r}") from exc


def action_names(actions: Iterable[Action | int | str]) -> list[str]:
    return [_normalize_action(action).name for action in actions]


@dataclass(frozen=True, slots=True)
class ExactState:
    """Complete finite Markov state for the exact v2 solver."""

    cursor: int
    info_levels: tuple[int, ...]
    ever_reached: int
    steps: int
    time_ticks: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "cursor": self.cursor,
            "info_levels": list(self.info_levels),
            "ever_reached_bitmap": self.ever_reached,
            "ever_reached_bits": format(
                self.ever_reached,
                f"0{len(self.info_levels)}b",
            ),
            "steps": self.steps,
            "time_ticks": self.time_ticks,
            "time_ms": self.time_ticks * TICK_MS,
        }


@dataclass(frozen=True, slots=True)
class ExactTransition:
    """One exact legal transition and its reward decomposition."""

    action: Action
    next_state: ExactState
    step_reward: Fraction
    terminal_reward: Fraction | None
    reward: Fraction
    terminated: bool
    truncated: bool
    truncated_by_time: bool
    truncated_by_steps: bool

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated


@dataclass(frozen=True, slots=True)
class SequenceEvaluation:
    """Exact evaluation of one complete or prefix action sequence."""

    actions: tuple[Action, ...]
    total_return: Fraction
    step_returns: tuple[Fraction, ...]
    final_state: ExactState
    terminated: bool
    truncated: bool


@dataclass(frozen=True, slots=True)
class ReachabilityStats:
    """Forward reachable-label and safe dominance-pruning certificate."""

    retained_states: int
    generated_nonterminal_arrivals: int
    exact_state_dominated_arrivals: int
    structural_dominated_arrivals: int
    removed_structural_states: int
    equal_prefix_merges: int

    def to_dict(self) -> dict[str, int]:
        return {
            "retained_states": self.retained_states,
            "generated_nonterminal_arrivals": self.generated_nonterminal_arrivals,
            "exact_state_dominated_arrivals": self.exact_state_dominated_arrivals,
            "structural_dominated_arrivals": self.structural_dominated_arrivals,
            "removed_structural_states": self.removed_structural_states,
            "equal_prefix_merges": self.equal_prefix_merges,
        }


@dataclass(frozen=True, slots=True)
class ExactProblem:
    """All exact, immutable inputs needed to reproduce one v2 episode."""

    task_name: str
    config_name: str
    words: tuple[str, ...]
    has_preview: tuple[bool, ...]
    preview_qualities: tuple[Fraction, ...]
    preview_values: tuple[Fraction, ...]
    relevance_weights: tuple[Fraction, ...]
    understood_threshold: Fraction
    comprehension_utility_mode: str
    comprehension_utility_weight: Fraction
    comprehension_utility_weight_per_word: Fraction
    missed_information_cost: Fraction
    overtime_cost: Fraction
    deadline_miss_cost: Fraction
    time_budget_ms: Fraction
    overtime_is_truncation: bool
    stopping_allowed: bool
    auto_return_after_regression: bool
    max_steps: int
    duration_ticks: tuple[int, int, int, int]
    step_costs: tuple[Fraction, Fraction, Fraction, Fraction]

    @property
    def length(self) -> int:
        return len(self.words)

    @property
    def initial_state(self) -> ExactState:
        return ExactState(
            cursor=-1,
            info_levels=(0,) * self.length,
            ever_reached=0,
            steps=0,
            time_ticks=0,
        )

    @classmethod
    def from_env(
        cls,
        env: SentenceResourceRationalEnv,
        *,
        config_name: str,
        task_name: str,
    ) -> "ExactProblem":
        """Freeze a reset deterministic environment into exact rational inputs."""

        if env.current_sentence is None:
            raise RuntimeError("env.reset() must be called before ExactProblem.from_env")
        config = env.config
        if config.environment_semantics_version != "v2_ideal":
            raise ValueError("exact solver supports only environment_semantics_version='v2_ideal'")
        if config.valuation.comprehension_utility_shape != "linear":
            raise ValueError(
                "exact Fraction solver requires comprehension_utility_shape='linear'"
            )
        if float(config.cognitive_bounds.perception_noise_sigma) != 0.0:
            raise ValueError("exact solver requires perception_noise_sigma=0")
        if float(config.cognitive_bounds.memory_retention_lambda) != 1.0:
            raise ValueError("exact solver requires memory_retention_lambda=1")

        strength = _fraction(
            config.cognitive_bounds.preview_strength,
            "preview_strength",
        )
        preview_qualities = tuple(
            _fraction(value, f"preview_quality[{index}]")
            for index, value in enumerate(env.preview_qualities.tolist())
        )
        has_preview = tuple(bool(value) for value in env.effective_has_preview)
        preview_values = tuple(
            strength * quality if available else Fraction(0)
            for quality, available in zip(
                preview_qualities,
                has_preview,
                strict=True,
            )
        )
        weights = tuple(
            _fraction(value, f"task_relevance_weight[{index}]")
            for index, value in enumerate(env.task_relevance_weights.tolist())
        )
        if sum(weights, Fraction(0)) <= 0:
            raise ValueError("task relevance weights must have a positive exact sum")

        valuation = config.valuation
        duration_fields = (
            "read_duration_ms",
            "skip_duration_ms",
            "regress_duration_ms",
            "stop_duration_ms",
        )
        effort_fields = (
            "read_effort_cost",
            "skip_effort_cost",
            "regression_effort_cost",
            "stop_effort_cost",
        )
        time_cost = _fraction(valuation.time_cost_per_ms, "time_cost_per_ms")
        durations: list[Fraction] = []
        ticks: list[int] = []
        costs: list[Fraction] = []
        for duration_field, effort_field in zip(
            duration_fields,
            effort_fields,
            strict=True,
        ):
            duration = _fraction(getattr(valuation, duration_field), duration_field)
            tick_value = duration / TICK_MS
            if tick_value.denominator != 1:
                raise ValueError(
                    f"{duration_field}={duration} is not divisible by {TICK_MS} ms"
                )
            effort = _fraction(getattr(valuation, effort_field), effort_field)
            durations.append(duration)
            ticks.append(tick_value.numerator)
            costs.append(-(time_cost * duration + effort))

        return cls(
            task_name=task_name,
            config_name=config_name,
            words=tuple(str(word) for word in env.current_sentence["words"]),
            has_preview=has_preview,
            preview_qualities=preview_qualities,
            preview_values=preview_values,
            relevance_weights=weights,
            understood_threshold=_fraction(
                valuation.understood_threshold,
                "understood_threshold",
            ),
            comprehension_utility_mode=valuation.comprehension_utility_mode,
            comprehension_utility_weight=_fraction(
                valuation.comprehension_utility_weight,
                "comprehension_utility_weight",
            ),
            comprehension_utility_weight_per_word=_fraction(
                valuation.comprehension_utility_weight_per_word,
                "comprehension_utility_weight_per_word",
            ),
            missed_information_cost=_fraction(
                valuation.missed_information_cost,
                "missed_information_cost",
            ),
            overtime_cost=_fraction(valuation.overtime_cost, "overtime_cost"),
            deadline_miss_cost=_fraction(
                valuation.deadline_miss_cost,
                "deadline_miss_cost",
            ),
            time_budget_ms=_fraction(env.time_budget_ms, "time_budget_ms"),
            overtime_is_truncation=bool(config.task.overtime_is_truncation),
            stopping_allowed=bool(config.task.stopping_allowed),
            auto_return_after_regression=bool(config.auto_return_after_regression),
            max_steps=int(env.max_steps),
            duration_ticks=tuple(ticks),  # type: ignore[arg-type]
            step_costs=tuple(costs),  # type: ignore[arg-type]
        )

    def legal_actions(self, state: ExactState) -> tuple[Action, ...]:
        if state.steps >= self.max_steps:
            return ()
        legal: list[Action] = []
        if state.cursor + 1 <= self.length - 1:
            legal.extend((Action.READ, Action.SKIP))
        if state.cursor - 1 >= 0:
            legal.append(Action.REGRESS)
        if self.stopping_allowed:
            legal.append(Action.STOP)
        if not legal:
            raise RuntimeError("exact state has no legal action")
        return tuple(legal)

    def acquired_values(self, levels: Sequence[int]) -> tuple[Fraction, ...]:
        values: list[Fraction] = []
        for index, level in enumerate(levels):
            if level == 0:
                values.append(Fraction(0))
            elif level == 1:
                values.append(self.preview_values[index])
            elif level == 2:
                values.append(Fraction(1))
            else:
                raise ValueError(f"information level must be 0, 1, or 2; got {level}")
        return tuple(values)

    def information_coverage(self, levels: Sequence[int]) -> Fraction:
        values = self.acquired_values(levels)
        denominator = sum(self.relevance_weights, Fraction(0))
        return sum(
            (
                weight * value
                for weight, value in zip(
                    self.relevance_weights,
                    values,
                    strict=True,
                )
            ),
            Fraction(0),
        ) / denominator

    def terminal_components(
        self,
        state: ExactState,
        *,
        truncated_by_time: bool,
        truncated_by_steps: bool,
    ) -> dict[str, Fraction | bool]:
        values = self.acquired_values(state.info_levels)
        denominator = sum(self.relevance_weights, Fraction(0))
        weighted_information_sum = sum(
            (
                weight * value
                for weight, value in zip(
                    self.relevance_weights,
                    values,
                    strict=True,
                )
            ),
            Fraction(0),
        )
        comprehension = weighted_information_sum / denominator
        missed_fraction = sum(
            (
                weight
                for weight, value in zip(
                    self.relevance_weights,
                    values,
                    strict=True,
                )
                if value < self.understood_threshold
            ),
            Fraction(0),
        ) / denominator
        spent_ms = Fraction(state.time_ticks * TICK_MS)
        overtime_ratio = max(
            Fraction(0),
            spent_ms - self.time_budget_ms,
        ) / self.time_budget_ms
        if self.comprehension_utility_mode == "mean":
            utility = self.comprehension_utility_weight * comprehension
        elif self.comprehension_utility_mode == "per_word":
            utility = (
                self.comprehension_utility_weight_per_word
                * weighted_information_sum
            )
        else:  # Defensive: schema validation should make this unreachable.
            raise ValueError(
                "unknown comprehension_utility_mode "
                f"{self.comprehension_utility_mode!r}"
            )
        missed_penalty = self.missed_information_cost * missed_fraction
        overtime_penalty = self.overtime_cost * overtime_ratio
        deadline_penalty = (
            self.deadline_miss_cost if truncated_by_time else Fraction(0)
        )
        reward = utility - missed_penalty - overtime_penalty - deadline_penalty
        return {
            "comprehension": comprehension,
            "weighted_information_sum": weighted_information_sum,
            "relevance_weight_sum": denominator,
            "missed_fraction": missed_fraction,
            "overtime_ratio": overtime_ratio,
            "comprehension_utility": utility,
            "missed_information_penalty": missed_penalty,
            "overtime_penalty": overtime_penalty,
            "deadline_miss_penalty": deadline_penalty,
            "reward": reward,
            "truncated_by_time": truncated_by_time,
            "truncated_by_steps": truncated_by_steps,
        }

    def transition(
        self,
        state: ExactState,
        action: Action | int | str,
    ) -> ExactTransition:
        resolved = _normalize_action(action)
        legal = self.legal_actions(state)
        if resolved not in legal:
            raise ValueError(
                f"illegal {resolved.name} at cursor={state.cursor}, steps={state.steps}; "
                f"legal actions are {action_names(legal)}"
            )

        cursor = state.cursor
        levels = list(state.info_levels)
        reached = state.ever_reached
        if resolved in (Action.READ, Action.SKIP):
            target = state.cursor + 1
            cursor = target
            reached |= 1 << target
            if resolved is Action.READ:
                levels[target] = 2
            elif levels[target] == 0 and self.has_preview[target]:
                levels[target] = 1
        elif resolved is Action.REGRESS:
            target = state.cursor - 1
            reached |= 1 << target
            levels[target] = 2
            cursor = state.cursor if self.auto_return_after_regression else target

        next_state = ExactState(
            cursor=cursor,
            info_levels=tuple(levels),
            ever_reached=reached,
            steps=state.steps + 1,
            time_ticks=state.time_ticks + self.duration_ticks[int(resolved)],
        )
        terminated = resolved is Action.STOP
        truncated_by_steps = False
        truncated_by_time = False
        if not terminated:
            truncated_by_steps = next_state.steps >= self.max_steps
            truncated_by_time = self.overtime_is_truncation and (
                Fraction(next_state.time_ticks * TICK_MS) > self.time_budget_ms
            )
        truncated = truncated_by_steps or truncated_by_time
        step_reward = self.step_costs[int(resolved)]
        terminal_reward: Fraction | None = None
        if terminated or truncated:
            terminal_reward = self.terminal_components(
                next_state,
                truncated_by_time=truncated_by_time,
                truncated_by_steps=truncated_by_steps,
            )["reward"]  # type: ignore[assignment]
        total = step_reward + (
            terminal_reward if terminal_reward is not None else Fraction(0)
        )
        return ExactTransition(
            action=resolved,
            next_state=next_state,
            step_reward=step_reward,
            terminal_reward=terminal_reward,
            reward=total,
            terminated=terminated,
            truncated=truncated,
            truncated_by_time=truncated_by_time,
            truncated_by_steps=truncated_by_steps,
        )


def micro_config(
    config: ExperimentConfig,
    task_name: str,
) -> ExperimentConfig:
    """Return ``config`` pointed at one deterministic micro task."""

    return replace(
        config,
        data={
            **config.data,
            "dataset_source": "micro",
            "micro_task_name": task_name,
        },
    )


def build_micro_env(
    config: ExperimentConfig,
    task_name: str,
    *,
    seed: int = 0,
) -> SentenceResourceRationalEnv:
    env = SentenceResourceRationalEnv(micro_config(config, task_name))
    env.reset(seed=seed, options={"sentence_idx": 0})
    return env


def build_micro_problem(
    config: ExperimentConfig,
    task_name: str,
    *,
    config_name: str,
) -> ExactProblem:
    env = build_micro_env(config, task_name)
    return ExactProblem.from_env(
        env,
        config_name=config_name,
        task_name=task_name,
    )


class ExactSolver:
    """Memoized exact Bellman solver retaining all tied optimal actions."""

    def __init__(
        self,
        problem: ExactProblem,
        *,
        enumeration_limit: int = DEFAULT_ENUMERATION_LIMIT,
        sequence_sample_limit: int = DEFAULT_SEQUENCE_SAMPLE_LIMIT,
    ) -> None:
        if enumeration_limit < 1 or sequence_sample_limit < 1:
            raise ValueError("sequence limits must be positive")
        self.problem = problem
        self.enumeration_limit = enumeration_limit
        self.sequence_sample_limit = sequence_sample_limit
        self._value_cache: dict[ExactState, Fraction] = {}
        self._choice_cache: dict[ExactState, tuple[Action, ...]] = {}
        self._action_value_cache: dict[
            ExactState,
            dict[Action, Fraction],
        ] = {}
        self._count_cache: dict[ExactState, int] = {}
        self._cache_hits = 0
        self._transitions_evaluated = 0
        self._terminal_transitions: set[tuple[ExactState, Action, ExactState]] = set()
        self._reachability_stats: ReachabilityStats | None = None

    @property
    def initial_state(self) -> ExactState:
        return self.problem.initial_state

    def _value(self, state: ExactState) -> Fraction:
        cached = self._value_cache.get(state)
        if cached is not None:
            self._cache_hits += 1
            return cached
        action_values: dict[Action, Fraction] = {}
        for action in self.problem.legal_actions(state):
            transition = self.problem.transition(state, action)
            self._transitions_evaluated += 1
            if transition.done:
                value = transition.reward
                self._terminal_transitions.add((state, action, transition.next_state))
            else:
                value = transition.reward + self._value(transition.next_state)
            action_values[action] = value
        if not action_values:
            raise RuntimeError(f"nonterminal state has no action: {state}")
        optimum = max(action_values.values())
        choices = tuple(
            action for action in Action if action_values.get(action) == optimum
        )
        self._value_cache[state] = optimum
        self._choice_cache[state] = choices
        self._action_value_cache[state] = action_values
        return optimum

    def solve(self) -> "ExactSolution":
        optimum = self._value(self.initial_state)
        optimal_count = self._count(self.initial_state)
        complete = optimal_count <= self.enumeration_limit
        materialize_limit = (
            optimal_count if complete else self.sequence_sample_limit
        )
        sequences = tuple(
            self._iter_optimal_sequences(self.initial_state, materialize_limit)
        )
        reachability = self._forward_reachability_certificate()
        terminal_levels = self.optimal_terminal_information_levels()
        return ExactSolution(
            solver=self,
            optimal_value=optimum,
            optimal_sequence_count=optimal_count,
            optimal_sequences=sequences,
            enumeration_complete=complete,
            reachability=reachability,
            optimal_terminal_information_levels=terminal_levels,
        )

    def action_values(self, state: ExactState) -> dict[Action, Fraction]:
        self._value(state)
        return dict(self._action_value_cache[state])

    def optimal_actions(self, state: ExactState) -> tuple[Action, ...]:
        self._value(state)
        return self._choice_cache[state]

    def _count(self, state: ExactState) -> int:
        cached = self._count_cache.get(state)
        if cached is not None:
            return cached
        total = 0
        for action in self.optimal_actions(state):
            transition = self.problem.transition(state, action)
            total += 1 if transition.done else self._count(transition.next_state)
        self._count_cache[state] = total
        return total

    def _iter_optimal_sequences(
        self,
        state: ExactState,
        limit: int,
    ) -> Iterator[tuple[Action, ...]]:
        emitted = 0

        def visit(current: ExactState) -> Iterator[tuple[Action, ...]]:
            nonlocal emitted
            if emitted >= limit:
                return
            for action in self.optimal_actions(current):
                if emitted >= limit:
                    return
                transition = self.problem.transition(current, action)
                if transition.done:
                    emitted += 1
                    yield (action,)
                else:
                    for suffix in visit(transition.next_state):
                        yield (action,) + suffix

        yield from visit(state)

    def evaluate_sequence(
        self,
        actions: Sequence[Action | int | str],
        *,
        require_terminal: bool = True,
    ) -> SequenceEvaluation:
        normalized = tuple(_normalize_action(action) for action in actions)
        state = self.initial_state
        rewards: list[Fraction] = []
        total = Fraction(0)
        done = False
        terminated = False
        truncated = False
        for index, action in enumerate(normalized):
            if done:
                raise ValueError(
                    f"sequence contains action after episode end at position {index}"
                )
            transition = self.problem.transition(state, action)
            rewards.append(transition.reward)
            total += transition.reward
            state = transition.next_state
            done = transition.done
            terminated = transition.terminated
            truncated = transition.truncated
        if require_terminal and not done:
            raise ValueError("action sequence does not terminate or truncate the episode")
        return SequenceEvaluation(
            actions=normalized,
            total_return=total,
            step_returns=tuple(rewards),
            final_state=state,
            terminated=terminated,
            truncated=truncated,
        )

    def state_after(
        self,
        actions: Sequence[Action | int | str],
    ) -> ExactState:
        return self.evaluate_sequence(actions, require_terminal=False).final_state

    def is_optimal_sequence(
        self,
        actions: Sequence[Action | int | str],
    ) -> bool:
        """Decide exact membership in the complete tied-optimal sequence set."""

        try:
            evaluation = self.evaluate_sequence(actions, require_terminal=True)
        except ValueError:
            return False
        return evaluation.total_return == self._value(self.initial_state)

    def optimal_terminal_information_levels(self) -> tuple[tuple[int, ...], ...]:
        levels: set[tuple[int, ...]] = set()
        visited: set[ExactState] = set()
        stack = [self.initial_state]
        while stack:
            state = stack.pop()
            if state in visited:
                continue
            visited.add(state)
            for action in self.optimal_actions(state):
                transition = self.problem.transition(state, action)
                if transition.done:
                    levels.add(transition.next_state.info_levels)
                else:
                    stack.append(transition.next_state)
        return tuple(sorted(levels))

    def optimal_edge_witnesses(
        self,
    ) -> Iterator[tuple[ExactState, tuple[Action, ...], Action, ExactTransition]]:
        """Yield every unique state/action edge on some globally optimal path."""

        visited: set[ExactState] = set()
        stack: list[tuple[ExactState, tuple[Action, ...]]] = [
            (self.initial_state, ())
        ]
        while stack:
            state, prefix = stack.pop()
            if state in visited:
                continue
            visited.add(state)
            for action in reversed(self.optimal_actions(state)):
                transition = self.problem.transition(state, action)
                yield state, prefix, action, transition
                if not transition.done:
                    stack.append((transition.next_state, prefix + (action,)))

    def witness_prefixes(self) -> dict[ExactState, tuple[Action, ...]]:
        """Return one legal reachable prefix for every state in the DP graph."""

        parents: dict[ExactState, tuple[Action, ...]] = {self.initial_state: ()}
        frontier = [self.initial_state]
        while frontier:
            next_frontier: list[ExactState] = []
            for state in frontier:
                prefix = parents[state]
                for action in self.problem.legal_actions(state):
                    transition = self.problem.transition(state, action)
                    if transition.done or transition.next_state in parents:
                        continue
                    parents[transition.next_state] = prefix + (action,)
                    next_frontier.append(transition.next_state)
            frontier = next_frontier
        return parents

    def _forward_reachability_certificate(self) -> ReachabilityStats:
        if self._reachability_stats is not None:
            return self._reachability_stats

        # Each label stores the best accumulated step reward and the number of
        # equal prefixes attaining it.  Terminal utility is deliberately not
        # included until the transition that ends the episode.
        frontier: dict[ExactState, tuple[Fraction, int]] = {
            self.initial_state: (Fraction(0), 1)
        }
        retained_states = 1
        generated = 0
        exact_dominated = 0
        structural_dominated = 0
        removed_structural = 0
        equal_merges = 0
        while frontier:
            candidates: dict[ExactState, tuple[Fraction, int]] = {}
            for state, (prefix_reward, path_count) in frontier.items():
                for action in self.problem.legal_actions(state):
                    transition = self.problem.transition(state, action)
                    if transition.done:
                        continue
                    generated += 1
                    candidate_reward = prefix_reward + transition.step_reward
                    existing = candidates.get(transition.next_state)
                    if existing is None:
                        candidates[transition.next_state] = (
                            candidate_reward,
                            path_count,
                        )
                    elif candidate_reward > existing[0]:
                        exact_dominated += 1
                        candidates[transition.next_state] = (
                            candidate_reward,
                            path_count,
                        )
                    elif candidate_reward < existing[0]:
                        exact_dominated += 1
                    else:
                        equal_merges += 1
                        candidates[transition.next_state] = (
                            existing[0],
                            existing[1] + path_count,
                        )

            # Safe cross-time dominance.  Strictly greater accumulated reward
            # plus no greater time guarantees a strictly greater final return:
            # future actions are identical and overtime is monotone in time.
            groups: dict[
                tuple[int, tuple[int, ...], int, int],
                list[ExactState],
            ] = {}
            for state in candidates:
                key = (
                    state.cursor,
                    state.info_levels,
                    state.ever_reached,
                    state.steps,
                )
                groups.setdefault(key, []).append(state)
            removed: set[ExactState] = set()
            for states in groups.values():
                for candidate in states:
                    if candidate in removed:
                        continue
                    candidate_reward = candidates[candidate][0]
                    for other in states:
                        if other == candidate or other in removed:
                            continue
                        other_reward = candidates[other][0]
                        if (
                            other.time_ticks <= candidate.time_ticks
                            and other_reward > candidate_reward
                        ):
                            removed.add(candidate)
                            structural_dominated += 1
                            break
                        if (
                            candidate.time_ticks <= other.time_ticks
                            and candidate_reward > other_reward
                        ):
                            removed.add(other)
                            removed_structural += 1
            for state in removed:
                candidates.pop(state, None)
            retained_states += len(candidates)
            frontier = candidates

        self._reachability_stats = ReachabilityStats(
            retained_states=retained_states,
            generated_nonterminal_arrivals=generated,
            exact_state_dominated_arrivals=exact_dominated,
            structural_dominated_arrivals=structural_dominated,
            removed_structural_states=removed_structural,
            equal_prefix_merges=equal_merges,
        )
        return self._reachability_stats

    def policy_table(self) -> list[dict[str, Any]]:
        self._value(self.initial_state)
        rows: list[dict[str, Any]] = []
        for state in sorted(
            self._value_cache,
            key=lambda item: (
                item.steps,
                item.time_ticks,
                item.cursor,
                item.info_levels,
                item.ever_reached,
            ),
        ):
            rows.append(
                {
                    "state": state.to_dict(),
                    "value": fraction_record(self._value_cache[state]),
                    "optimal_actions": action_names(self._choice_cache[state]),
                    "action_values": {
                        action.name: fraction_record(value)
                        for action, value in self._action_value_cache[state].items()
                    },
                }
            )
        return rows

    def state_space_stats(self) -> dict[str, Any]:
        self._value(self.initial_state)
        compact_states = {
            (
                state.cursor,
                sum(
                    1 << index
                    for index, level in enumerate(state.info_levels)
                    if level == 2
                ),
                state.steps,
            )
            for state in self._value_cache
        }
        theoretical_sanity_bound = (
            (self.problem.length + 1)
            * (2 ** self.problem.length)
            * (self.problem.max_steps + 1)
        )
        return {
            "memoized_nonterminal_states": len(self._value_cache),
            "terminal_transitions": len(self._terminal_transitions),
            "transitions_evaluated": self._transitions_evaluated,
            "memo_cache_hits": self._cache_hits,
            "compact_cursor_readmask_steps_states": len(compact_states),
            "compact_sanity_theoretical_bound": theoretical_sanity_bound,
        }


@dataclass(frozen=True, slots=True)
class ExactSolution:
    solver: ExactSolver
    optimal_value: Fraction
    optimal_sequence_count: int
    optimal_sequences: tuple[tuple[Action, ...], ...]
    enumeration_complete: bool
    reachability: ReachabilityStats
    optimal_terminal_information_levels: tuple[tuple[int, ...], ...]

    @property
    def initial_optimal_actions(self) -> tuple[Action, ...]:
        return self.solver.optimal_actions(self.solver.initial_state)

    def summary_dict(self, *, include_policy_table: bool = False) -> dict[str, Any]:
        problem = self.solver.problem
        all_read = (Action.READ,) * problem.length + (Action.STOP,)
        all_skip = (Action.SKIP,) * problem.length + (Action.STOP,)
        immediate_stop = (Action.STOP,)
        read_eval = self.solver.evaluate_sequence(all_read)
        skip_eval = self.solver.evaluate_sequence(all_skip)
        stop_eval = self.solver.evaluate_sequence(immediate_stop)
        result: dict[str, Any] = {
            "config": problem.config_name,
            "task": problem.task_name,
            "comprehension_utility_mode": problem.comprehension_utility_mode,
            "comprehension_utility_weight": fraction_record(
                problem.comprehension_utility_weight
            ),
            "comprehension_utility_weight_per_word": fraction_record(
                problem.comprehension_utility_weight_per_word
            ),
            "words": list(problem.words),
            "word_inputs": [
                {
                    "index": index,
                    "word": word,
                    "has_preview": problem.has_preview[index],
                    "preview_quality": fraction_record(
                        problem.preview_qualities[index]
                    ),
                    "preview_acquired_information": fraction_record(
                        problem.preview_values[index]
                    ),
                    "task_relevance_weight": fraction_record(
                        problem.relevance_weights[index]
                    ),
                }
                for index, word in enumerate(problem.words)
            ],
            "max_steps": problem.max_steps,
            "optimal_value": fraction_record(self.optimal_value),
            "initial_optimal_actions": action_names(self.initial_optimal_actions),
            "optimal_sequence_count": self.optimal_sequence_count,
            "enumeration_complete": self.enumeration_complete,
            "optimal_action_sequences": [
                action_names(sequence) for sequence in self.optimal_sequences
            ],
            "sequence_serialization_note": (
                "all tied optimal sequences are listed"
                if self.enumeration_complete
                else (
                    "optimal sequence count is exact; only representatives are "
                    "listed because the count exceeds the serialization limit; "
                    "ExactSolver.is_optimal_sequence is a complete exact membership oracle"
                )
            ),
            "optimal_terminal_information_levels": [
                list(levels)
                for levels in self.optimal_terminal_information_levels
            ],
            "named_policies": {
                "all_skip": {
                    "actions": action_names(all_skip),
                    "value": fraction_record(skip_eval.total_return),
                    "gap_to_optimal": fraction_record(
                        self.optimal_value - skip_eval.total_return
                    ),
                    "in_optimal_set": self.solver.is_optimal_sequence(all_skip),
                },
                "all_read": {
                    "actions": action_names(all_read),
                    "value": fraction_record(read_eval.total_return),
                    "gap_to_optimal": fraction_record(
                        self.optimal_value - read_eval.total_return
                    ),
                    "in_optimal_set": self.solver.is_optimal_sequence(all_read),
                },
                "immediate_stop": {
                    "actions": action_names(immediate_stop),
                    "value": fraction_record(stop_eval.total_return),
                    "gap_to_optimal": fraction_record(
                        self.optimal_value - stop_eval.total_return
                    ),
                    "in_optimal_set": self.solver.is_optimal_sequence(
                        immediate_stop
                    ),
                },
            },
            "state_space": self.solver.state_space_stats(),
            "reachability_with_dominance": self.reachability.to_dict(),
        }
        if include_policy_table:
            result["complete_state_policy"] = self.solver.policy_table()
        return result


def compare_solver_and_env(
    config: ExperimentConfig,
    config_name: str,
    task_name: str,
    actions: Sequence[Action | int | str],
    *,
    tolerance: float = 1e-12,
) -> dict[str, Any]:
    """Compare every per-step and total return against the real environment."""

    env = build_micro_env(config, task_name, seed=20260829)
    problem = ExactProblem.from_env(
        env,
        config_name=config_name,
        task_name=task_name,
    )
    solver = ExactSolver(problem)
    exact = solver.evaluate_sequence(actions)
    env_step_returns: list[float] = []
    terminated = False
    truncated = False
    for action in exact.actions:
        _, reward, terminated, truncated, _ = env.step(action)
        env_step_returns.append(reward)
    if not (terminated or truncated):
        raise AssertionError("alignment sequence did not finish the real environment")
    exact_step_floats = [float(value) for value in exact.step_returns]
    step_errors = [
        abs(expected - actual)
        for expected, actual in zip(
            exact_step_floats,
            env_step_returns,
            strict=True,
        )
    ]
    total_error = abs(float(exact.total_return) - env.episode_return)
    passed = all(error <= tolerance for error in step_errors) and total_error <= tolerance
    return {
        "config": config_name,
        "task": task_name,
        "actions": action_names(exact.actions),
        "solver_step_returns_exact": [
            _fraction_text(value) for value in exact.step_returns
        ],
        "solver_step_returns_float": exact_step_floats,
        "env_step_returns": env_step_returns,
        "step_absolute_errors": step_errors,
        "solver_total_exact": _fraction_text(exact.total_return),
        "solver_total_float": float(exact.total_return),
        "env_total": env.episode_return,
        "total_absolute_error": total_error,
        "tolerance": tolerance,
        "pass": passed,
    }


def _canonical_movement_summary(
    solution: ExactSolution,
) -> dict[str, Any]:
    """Summarize the first exact optimum and audit tied skip ratios."""

    if not solution.optimal_sequences:
        raise RuntimeError("exact solution did not materialize an optimum")
    sequences = solution.optimal_sequences
    ratio_records: list[Fraction] = []
    mixed_records: list[bool] = []
    for sequence in sequences:
        movements = tuple(
            action
            for action in sequence
            if action in (Action.READ, Action.SKIP)
        )
        if not movements:
            ratio = Fraction(0)
        else:
            ratio = Fraction(
                sum(action is Action.SKIP for action in movements),
                len(movements),
            )
        ratio_records.append(ratio)
        mixed_records.append(
            Action.READ in movements and Action.SKIP in movements
        )
    return {
        "canonical_actions": action_names(sequences[0]),
        "canonical_skip_ratio": fraction_record(ratio_records[0]),
        "all_materialized_skip_ratios": [
            fraction_record(value) for value in ratio_records
        ],
        "all_optimal_sequences_materialized": solution.enumeration_complete,
        "all_materialized_optima_mixed": all(mixed_records),
    }


def build_length_gate_evidence(
    length_solutions: Mapping[str, ExactSolution],
) -> dict[str, Any]:
    """Build B9/B10 evidence over the real L=2--8 fixtures."""

    rows: dict[str, dict[str, Any]] = {}
    ratios: list[Fraction] = []
    for task_name in list_length_scaling_tasks():
        solution = length_solutions[task_name]
        problem = solution.solver.problem
        all_read = (Action.READ,) * problem.length + (Action.STOP,)
        all_skip = (Action.SKIP,) * problem.length + (Action.STOP,)
        movement = _canonical_movement_summary(solution)
        ratio = Fraction(
            str(movement["canonical_skip_ratio"]["exact"])
        )
        ratios.append(ratio)
        fixture = load_micro_task(task_name)
        rows[task_name] = {
            "length": problem.length,
            "diagnostic_source": fixture["diagnostic_source"],
            "preview_quality_mean": fraction_record(
                sum(problem.preview_qualities, Fraction(0)) / problem.length
            ),
            "has_preview_count": sum(problem.has_preview),
            "has_preview_ratio": fraction_record(
                Fraction(sum(problem.has_preview), problem.length)
            ),
            "optimal_value": fraction_record(solution.optimal_value),
            **movement,
            "all_skip_gap": fraction_record(
                solution.optimal_value
                - solution.solver.evaluate_sequence(all_skip).total_return
            ),
            "all_read_gap": fraction_record(
                solution.optimal_value
                - solution.solver.evaluate_sequence(all_read).total_return
            ),
            "all_skip_in_optimal_set": solution.solver.is_optimal_sequence(
                all_skip
            ),
            "all_read_in_optimal_set": solution.solver.is_optimal_sequence(
                all_read
            ),
        }

    long_rows = [
        row for row in rows.values() if int(row["length"]) in (6, 7, 8)
    ]
    b9 = bool(long_rows) and all(
        not row["all_skip_in_optimal_set"]
        and not row["all_read_in_optimal_set"]
        and row["all_materialized_optima_mixed"]
        and row["all_optimal_sequences_materialized"]
        for row in long_rows
    )
    ratio_min = min(ratios)
    ratio_max = max(ratios)
    ratio_width = ratio_max - ratio_min
    b10 = ratio_width <= Fraction(1, 4)
    return {
        "checks": {"B9": b9, "B10": b10},
        "B9": {
            "lengths": [6, 7, 8],
            "criterion": (
                "all-SKIP and all-READ are both strictly suboptimal and every "
                "exact optimum mixes READ with SKIP"
            ),
            "satisfied": b9,
        },
        "B10": {
            "lengths": list(range(2, 9)),
            "criterion": "max optimal skip ratio - min optimal skip ratio <= 1/4",
            "minimum_skip_ratio": fraction_record(ratio_min),
            "maximum_skip_ratio": fraction_record(ratio_max),
            "skip_ratio_interval_width": fraction_record(ratio_width),
            "threshold": fraction_record(Fraction(1, 4)),
            "satisfied": b10,
        },
        "by_task": rows,
    }


def build_length_scaling_diagnosis(
    rational_config: ExperimentConfig,
    *,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Reproduce the S4b mean-utility collapse and extrapolate to L=22.

    The L=2--8 points are full Bellman solves.  At L=22, exhaustive DP would
    be needlessly exponential: an exact dominance bound first removes READ and
    REGRESS, after which every remaining policy is one of the 23 SKIP-prefix +
    STOP sequences and each is evaluated by the same Fraction transition code.
    """

    timestamp = generated_at or datetime.now().astimezone().isoformat(
        timespec="seconds"
    )
    mean_config = replace(
        rational_config,
        valuation=replace(
            rational_config.valuation,
            comprehension_utility_mode="mean",
            comprehension_utility_weight=Fraction(100),
            time_cost_per_ms=Fraction(111667, 1_000_000),
        ),
    )
    curve: list[dict[str, Any]] = []
    for task_name in list_length_scaling_tasks():
        problem = build_micro_problem(
            mean_config,
            task_name,
            config_name="ideal_rational_reader_s4b_mean_counterfactual",
        )
        solver = ExactSolver(
            problem,
            enumeration_limit=1,
            sequence_sample_limit=1,
        )
        optimal_value = solver._value(problem.initial_state)
        sequence = _completion_from(solver, problem.initial_state)
        all_skip = (Action.SKIP,) * problem.length + (Action.STOP,)
        all_read = (Action.READ,) * problem.length + (Action.STOP,)
        fixture = load_micro_task(task_name)
        movements = [
            action for action in sequence if action in (Action.READ, Action.SKIP)
        ]
        curve.append(
            {
                "task": task_name,
                "length": problem.length,
                "diagnostic_source": fixture["diagnostic_source"],
                "words": list(problem.words),
                "preview_quality_mean": fraction_record(
                    sum(problem.preview_qualities, Fraction(0)) / problem.length
                ),
                "has_preview_ratio": fraction_record(
                    Fraction(sum(problem.has_preview), problem.length)
                ),
                "optimal_value": fraction_record(optimal_value),
                "optimal_action_sequence": action_names(sequence),
                "optimal_movement_actions": action_names(movements),
                "contains_read": Action.READ in movements,
                "contains_skip": Action.SKIP in movements,
                "stops_before_sentence_end": len(movements) < problem.length,
                "all_skip_gap": fraction_record(
                    optimal_value
                    - solver.evaluate_sequence(all_skip).total_return
                ),
                "all_read_gap": fraction_record(
                    optimal_value
                    - solver.evaluate_sequence(all_read).total_return
                ),
                "memoized_nonterminal_states": len(solver._value_cache),
            }
        )

    valuation = mean_config.valuation
    read_cost = _fraction(valuation.time_cost_per_ms, "time_cost") * _fraction(
        valuation.read_duration_ms, "read_duration"
    ) + _fraction(valuation.read_effort_cost, "read_effort")
    skip_cost = _fraction(valuation.time_cost_per_ms, "time_cost") * _fraction(
        valuation.skip_duration_ms, "skip_duration"
    ) + _fraction(valuation.skip_effort_cost, "skip_effort")
    regress_cost = _fraction(
        valuation.time_cost_per_ms, "time_cost"
    ) * _fraction(
        valuation.regress_duration_ms, "regress_duration"
    ) + _fraction(valuation.regression_effort_cost, "regress_effort")
    length_22 = 22
    max_one_word_terminal_gain = (
        _fraction(valuation.comprehension_utility_weight, "utility_weight")
        + _fraction(valuation.missed_information_cost, "missed_cost")
    ) / length_22
    read_over_skip_cost = read_cost - skip_cost
    dominance_holds = (
        max_one_word_terminal_gain < read_over_skip_cost
        and max_one_word_terminal_gain < regress_cost
    )

    l22_rows: list[dict[str, Any]] = []
    real_env = SentenceResourceRationalEnv(mean_config, split="train")
    try:
        for sentence_index, sentence in enumerate(real_env._sentences):
            if len(sentence["words"]) != length_22:
                continue
            real_env.reset(seed=0, options={"sentence_idx": sentence_index})
            problem = ExactProblem.from_env(
                real_env,
                config_name="ideal_rational_reader_s4b_mean_counterfactual",
                task_name=f"real_train_sentence_{sentence['sentence_id']}",
            )
            solver = ExactSolver(problem)
            prefix_values = [
                solver.evaluate_sequence(
                    (Action.SKIP,) * skipped + (Action.STOP,)
                ).total_return
                for skipped in range(length_22 + 1)
            ]
            optimum = max(prefix_values)
            optimal_prefix_lengths = [
                index
                for index, value in enumerate(prefix_values)
                if value == optimum
            ]
            l22_rows.append(
                {
                    "sentence_id": str(sentence["sentence_id"]),
                    "optimal_skip_prefix_lengths": optimal_prefix_lengths,
                    "optimal_action_sequence": action_names(
                        (Action.SKIP,) * optimal_prefix_lengths[0]
                        + (Action.STOP,)
                    ),
                    "optimal_value": fraction_record(optimum),
                    "full_all_skip_gap": fraction_record(
                        optimum - prefix_values[-1]
                    ),
                    "immediate_stop_gap": fraction_record(
                        optimum - prefix_values[0]
                    ),
                }
            )
    finally:
        real_env.close()

    collapse_from_length = min(
        row["length"] for row in curve if not row["contains_read"]
    )
    return {
        "solver_version": SOLVER_VERSION,
        "generated_at": timestamp,
        "purpose": "T7a S4c attribution before changing utility scale",
        "pre_fix_configuration": {
            "historical_config_sha256": (
                "e9b463d839be77a9b3c23c6acc5b1a859db43df766b7a8bb811ee5eba40fda38"
            ),
            "comprehension_utility_mode": "mean",
            "comprehension_utility_weight": fraction_record(Fraction(100)),
            "time_cost_per_ms": fraction_record(Fraction(111667, 1_000_000)),
            "read_cost": fraction_record(read_cost),
            "skip_cost": fraction_record(skip_cost),
            "read_over_skip_cost": fraction_record(read_over_skip_cost),
        },
        "fixture_selection": {
            "method": (
                "independent contiguous real-data windows, one per length; "
                "preview-quality mean nearest the corpus mean subject to a "
                "real missing-preview token and a mixed high/low-quality profile"
            ),
            "dataset_sha256": load_micro_task("real_length_8")[
                "diagnostic_source"
            ]["dataset_sha256"],
            "corpus_preview_quality_mean_decimal": 0.4747784845896582,
            "corpus_has_preview_ratio_decimal": 0.8810138108969494,
        },
        "length_2_to_8_curve": curve,
        "first_length_without_any_optimal_read": collapse_from_length,
        "length_22_extrapolation": {
            "equal_relevance_length": length_22,
            "maximum_one_word_terminal_gain": fraction_record(
                max_one_word_terminal_gain
            ),
            "read_over_skip_cost": fraction_record(read_over_skip_cost),
            "regress_cost": fraction_record(regress_cost),
            "strict_dominance_certificate_pass": dominance_holds,
            "certificate": (
                "READ has the same forward cursor effect as SKIP but can improve "
                "only one word; its maximum utility-plus-missed-cost gain is "
                "115/L. REGRESS also upgrades at most one word and unlocks no "
                "forward state. At L=22 both bounds are below their resource costs."
            ),
            "exact_train_sentences_of_length_22": l22_rows,
            "all_length_22_optima_use_no_read": dominance_holds,
            "all_length_22_optima_are_skip_only_prefix_or_immediate_stop": (
                dominance_holds and bool(l22_rows)
            ),
            "literal_full_sentence_all_skip_is_always_optimal": all(
                row["full_all_skip_gap"]["exact"] == "0" for row in l22_rows
            ),
        },
        "attribution": {
            "technical_lead_counter_hypothesis": "SUPPORTED_WITH_NUANCE",
            "nuance": (
                "The exact optimum is the observed degenerate class: no READ, "
                "and only SKIP before an early STOP. A literal full-sentence "
                "all-SKIP sweep is often worse than stopping even earlier."
            ),
            "cause": "environment_utility_scaling_defect",
            "s4b_training_failure_attribution_overturned": True,
        },
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _completion_from(
    solver: ExactSolver,
    state: ExactState,
) -> tuple[Action, ...]:
    sequence: list[Action] = []
    current = state
    while True:
        action = solver.optimal_actions(current)[0]
        sequence.append(action)
        transition = solver.problem.transition(current, action)
        if transition.done:
            return tuple(sequence)
        current = transition.next_state


def _find_b1_witnesses(
    rational: Mapping[str, ExactSolution],
) -> list[dict[str, Any]]:
    witnesses: list[dict[str, Any]] = []
    for task_name, solution in rational.items():
        solver = solution.solver
        problem = solver.problem
        for state, prefix, action, transition in solver.optimal_edge_witnesses():
            if action is not Action.SKIP:
                continue
            word_index = state.cursor + 1
            if state.info_levels[word_index] != 0:
                continue
            preview_value = problem.preview_values[word_index]
            if not problem.has_preview[word_index]:
                continue
            if preview_value < problem.understood_threshold:
                continue
            suffix = () if transition.done else _completion_from(
                solver,
                transition.next_state,
            )
            witnesses.append(
                {
                    "task": task_name,
                    "word_index": word_index,
                    "word": problem.words[word_index],
                    "preview_quality": fraction_record(
                        problem.preview_qualities[word_index]
                    ),
                    "preview_acquired_information": fraction_record(preview_value),
                    "understood_threshold": fraction_record(
                        problem.understood_threshold
                    ),
                    "state": state.to_dict(),
                    "optimal_sequence_witness": action_names(
                        prefix + (action,) + suffix
                    ),
                }
            )
    unique: dict[tuple[str, int], dict[str, Any]] = {}
    for witness in witnesses:
        unique[(str(witness["task"]), int(witness["word_index"]))] = witness
    return [unique[key] for key in sorted(unique)]


def _find_b2_witness(
    rational: Mapping[str, ExactSolution],
) -> dict[str, Any] | None:
    # The last word in one_valid_preview has unit relevance and no preview.
    solution = rational["one_valid_preview"]
    solver = solution.solver
    index = 1
    if solver.problem.has_preview[index]:
        return None
    if any(
        levels[index] != 2
        for levels in solution.optimal_terminal_information_levels
    ):
        return None
    for state, prefix, action, transition in solver.optimal_edge_witnesses():
        target = (
            state.cursor + 1
            if action is Action.READ
            else state.cursor - 1
            if action is Action.REGRESS
            else None
        )
        if target != index or action is not Action.READ:
            continue
        suffix = () if transition.done else _completion_from(
            solver,
            transition.next_state,
        )
        return {
            "task": "one_valid_preview",
            "word_index": index,
            "word": solver.problem.words[index],
            "has_preview": False,
            "task_relevance_weight": fraction_record(
                solver.problem.relevance_weights[index]
            ),
            "state": state.to_dict(),
            "required_full_level_in_every_optimal_terminal": True,
            "optimal_sequence_witness": action_names(
                prefix + (action,) + suffix
            ),
        }
    return None


def _find_b3_witness(
    solution: ExactSolution,
) -> dict[str, Any] | None:
    solver = solution.solver
    prefixes = solver.witness_prefixes()
    candidates: list[tuple[Fraction, ExactState, dict[Action, Fraction]]] = []
    for state in solver._value_cache:
        values = solver.action_values(state)
        if Action.REGRESS not in values:
            continue
        non_regress = [
            value for action, value in values.items() if action is not Action.REGRESS
        ]
        if not non_regress:
            continue
        advantage = values[Action.REGRESS] - max(non_regress)
        if advantage > 0:
            candidates.append((advantage, state, values))
    if not candidates:
        return None
    advantage, state, values = max(
        candidates,
        key=lambda item: (item[0], -item[1].steps, -item[1].time_ticks),
    )
    best_non_regress = max(
        value for action, value in values.items() if action is not Action.REGRESS
    )
    return {
        "task": solution.solver.problem.task_name,
        "reachable_prefix": action_names(prefixes[state]),
        "state": state.to_dict(),
        "regress_value": fraction_record(values[Action.REGRESS]),
        "best_non_regress_value": fraction_record(best_non_regress),
        "regress_advantage": fraction_record(advantage),
        "all_action_values": {
            action.name: fraction_record(value)
            for action, value in values.items()
        },
    }


def _find_b4_witness(
    rational: Mapping[str, ExactSolution],
) -> dict[str, Any] | None:
    for task_name, solution in rational.items():
        solver = solution.solver
        problem = solver.problem
        for state, prefix, action, transition in solver.optimal_edge_witnesses():
            if action is not Action.STOP:
                continue
            values = problem.acquired_values(state.info_levels)
            if any(
                value < problem.understood_threshold
                for value in values
            ):
                continue
            action_values_at_state = solver.action_values(state)
            # Prefer a non-trivial stopping decision over a sentence-boundary
            # state where STOP is literally the only legal action.
            if not any(
                candidate is not Action.STOP
                for candidate in action_values_at_state
            ):
                continue
            return {
                "task": task_name,
                "reachable_optimal_prefix": action_names(prefix),
                "state": state.to_dict(),
                "information_coverage": fraction_record(
                    problem.information_coverage(state.info_levels)
                ),
                "stop_value": fraction_record(action_values_at_state[Action.STOP]),
                "stop_is_optimal": Action.STOP in solver.optimal_actions(state),
                "all_action_values": {
                    candidate.name: fraction_record(value)
                    for candidate, value in action_values_at_state.items()
                },
            }
    return None


def _evaluate_b7(solution: ExactSolution) -> dict[str, Any]:
    """Evaluate preview-driven SKIP on the equal-weight preview fixture.

    The counterfactual changes only preview availability for the target word.
    This is stronger than merely finding a SKIP somewhere: the observed task
    must choose SKIP strictly, retain PREVIEW information at the end, and flip
    to READ when that same word has no preview.
    """

    solver = solution.solver
    problem = solver.problem
    word_index = 0
    initial_values = solver.action_values(solver.initial_state)
    equal_task_weights = len(set(problem.relevance_weights)) == 1
    strict_skip = solution.initial_optimal_actions == (Action.SKIP,)
    preview_retained = bool(solution.optimal_terminal_information_levels) and all(
        levels[word_index] == 1
        for levels in solution.optimal_terminal_information_levels
    )

    counterfactual_has_preview = list(problem.has_preview)
    counterfactual_preview_values = list(problem.preview_values)
    counterfactual_has_preview[word_index] = False
    counterfactual_preview_values[word_index] = Fraction(0)
    counterfactual_problem = replace(
        problem,
        task_name=f"{problem.task_name}:target_preview_removed",
        has_preview=tuple(counterfactual_has_preview),
        preview_values=tuple(counterfactual_preview_values),
    )
    counterfactual = ExactSolver(counterfactual_problem).solve()
    counterfactual_values = counterfactual.solver.action_values(
        counterfactual.solver.initial_state
    )
    counterfactual_reads = counterfactual.initial_optimal_actions == (Action.READ,)
    skip_advantage = initial_values[Action.SKIP] - initial_values[Action.READ]
    counterfactual_read_advantage = (
        counterfactual_values[Action.READ]
        - counterfactual_values[Action.SKIP]
    )
    satisfied = bool(
        problem.task_name == "one_valid_preview"
        and problem.has_preview[word_index]
        and equal_task_weights
        and strict_skip
        and skip_advantage > 0
        and preview_retained
        and counterfactual_reads
        and counterfactual_read_advantage > 0
    )
    return {
        "satisfied": satisfied,
        "task": problem.task_name,
        "word_index": word_index,
        "word": problem.words[word_index],
        "has_preview": problem.has_preview[word_index],
        "preview_quality": fraction_record(problem.preview_qualities[word_index]),
        "preview_acquired_information": fraction_record(
            problem.preview_values[word_index]
        ),
        "understood_threshold": fraction_record(problem.understood_threshold),
        "task_relevance_weights": [
            fraction_record(value) for value in problem.relevance_weights
        ],
        "all_task_relevance_weights_equal": equal_task_weights,
        "initial_optimal_actions": action_names(solution.initial_optimal_actions),
        "optimal_action_sequences": [
            action_names(sequence) for sequence in solution.optimal_sequences
        ],
        "optimal_terminal_information_levels": [
            list(levels) for levels in solution.optimal_terminal_information_levels
        ],
        "target_remains_preview_in_every_optimum": preview_retained,
        "skip_value": fraction_record(initial_values[Action.SKIP]),
        "read_value": fraction_record(initial_values[Action.READ]),
        "strict_skip_advantage": fraction_record(skip_advantage),
        "no_preview_counterfactual": {
            "changed_field": "has_preview[0]: true -> false; preview_value[0] -> 0",
            "initial_optimal_actions": action_names(
                counterfactual.initial_optimal_actions
            ),
            "optimal_action_sequences": [
                action_names(sequence)
                for sequence in counterfactual.optimal_sequences
            ],
            "read_value": fraction_record(counterfactual_values[Action.READ]),
            "skip_value": fraction_record(counterfactual_values[Action.SKIP]),
            "strict_read_advantage": fraction_record(
                counterfactual_read_advantage
            ),
        },
    }


def _evaluate_b8(solution: ExactSolution) -> dict[str, Any]:
    """Require the no-preview word in ``one_missing_preview`` to be READ."""

    solver = solution.solver
    problem = solver.problem
    word_index = 0
    initial_values = solver.action_values(solver.initial_state)
    full_in_every_optimum = bool(
        solution.optimal_terminal_information_levels
    ) and all(
        levels[word_index] == 2
        for levels in solution.optimal_terminal_information_levels
    )
    sole_initial_read = solution.initial_optimal_actions == (Action.READ,)
    satisfied = bool(
        problem.task_name == "one_missing_preview"
        and not problem.has_preview[word_index]
        and sole_initial_read
        and full_in_every_optimum
    )
    return {
        "satisfied": satisfied,
        "task": problem.task_name,
        "word_index": word_index,
        "word": problem.words[word_index],
        "has_preview": problem.has_preview[word_index],
        "initial_optimal_actions": action_names(solution.initial_optimal_actions),
        "optimal_action_sequences": [
            action_names(sequence) for sequence in solution.optimal_sequences
        ],
        "optimal_terminal_information_levels": [
            list(levels) for levels in solution.optimal_terminal_information_levels
        ],
        "required_full_level_in_every_optimum": full_in_every_optimum,
        "read_value": fraction_record(initial_values[Action.READ]),
        "skip_value": fraction_record(initial_values[Action.SKIP]),
        "strict_read_advantage": fraction_record(
            initial_values[Action.READ] - initial_values[Action.SKIP]
        ),
    }


def _parameter_point(
    parameter: Fraction,
    solution: ExactSolution,
    *,
    schema_feasible: bool = True,
) -> dict[str, Any]:
    """Serialize one exact ``one_valid_preview`` scan point."""

    values = solution.solver.action_values(solution.solver.initial_state)
    return {
        "parameter": fraction_record(parameter),
        "schema_feasible": schema_feasible,
        "initial_optimal_actions": action_names(solution.initial_optimal_actions),
        "optimal_value": fraction_record(solution.optimal_value),
        "optimal_action_sequences": [
            action_names(sequence) for sequence in solution.optimal_sequences
        ],
        "optimal_terminal_information_levels": [
            list(levels) for levels in solution.optimal_terminal_information_levels
        ],
        "initial_action_values": {
            action.name: fraction_record(value)
            for action, value in values.items()
        },
        "skip_minus_read": fraction_record(
            values[Action.SKIP] - values[Action.READ]
        ),
    }


def _solve_with_time_cost(
    config: ExperimentConfig,
    time_cost_per_ms: Fraction,
) -> ExactSolution:
    candidate = replace(
        config,
        valuation=replace(
            config.valuation,
            time_cost_per_ms=time_cost_per_ms,
        ),
    )
    return ExactSolver(
        build_micro_problem(
            candidate,
            "one_valid_preview",
            config_name="critical_point_scan",
        )
    ).solve()


def _solve_with_preview_strength(
    base_problem: ExactProblem,
    preview_strength: Fraction,
) -> ExactSolution:
    # Values outside the schema domain are used only to locate and label an
    # extrapolated crossing. They never enter an environment or a config.
    preview_values = tuple(
        preview_strength * quality if available else Fraction(0)
        for quality, available in zip(
            base_problem.preview_qualities,
            base_problem.has_preview,
            strict=True,
        )
    )
    return ExactSolver(
        replace(base_problem, preview_values=preview_values)
    ).solve()


def _solve_with_understood_threshold(
    base_problem: ExactProblem,
    understood_threshold: Fraction,
) -> ExactSolution:
    return ExactSolver(
        replace(base_problem, understood_threshold=understood_threshold)
    ).solve()


def _linear_crossing(
    left_parameter: Fraction,
    left_gap: Fraction,
    right_parameter: Fraction,
    right_gap: Fraction,
) -> Fraction:
    """Return the exact zero of an affine gap on a verified bracket."""

    if left_parameter >= right_parameter:
        raise ValueError("critical-point bracket must be ordered")
    if left_gap == right_gap or left_gap * right_gap > 0:
        raise ValueError("critical-point bracket does not straddle an affine zero")
    return left_parameter - left_gap * (
        right_parameter - left_parameter
    ) / (right_gap - left_gap)


def _rational_policy_snapshot(
    config: ExperimentConfig,
    *,
    config_name: str,
) -> dict[str, Any]:
    solutions = {
        task_name: ExactSolver(
            build_micro_problem(
                config,
                task_name,
                config_name=config_name,
            )
        ).solve()
        for task_name in list_micro_tasks()
    }
    tasks: dict[str, Any] = {}
    for task_name, solution in solutions.items():
        problem = solution.solver.problem
        all_read = (Action.READ,) * problem.length + (Action.STOP,)
        tasks[task_name] = {
            "optimal_value": fraction_record(solution.optimal_value),
            "optimal_action_sequences": [
                action_names(sequence) for sequence in solution.optimal_sequences
            ],
            "optimal_terminal_information_levels": [
                list(levels)
                for levels in solution.optimal_terminal_information_levels
            ],
            "all_read_gap": fraction_record(
                solution.optimal_value
                - solution.solver.evaluate_sequence(all_read).total_return
            ),
        }
    missing = solutions["one_missing_preview"]
    return {
        "tasks": tasks,
        "one_missing_preview_no_preview_word_is_read": (
            missing.initial_optimal_actions == (Action.READ,)
            and all(
                levels[0] == 2
                for levels in missing.optimal_terminal_information_levels
            )
        ),
        "b3_strict_regress_witness": _find_b3_witness(
            solutions["skip_then_regress"]
        ),
    }


def _single_baseline_critical_scan(
    config: ExperimentConfig,
    *,
    label: str,
) -> dict[str, Any]:
    """Scan all three requested knobs around their exact policy boundaries."""

    base_time = _fraction(
        config.valuation.time_cost_per_ms,
        f"{label}.time_cost_per_ms",
    )
    base_preview = _fraction(
        config.cognitive_bounds.preview_strength,
        f"{label}.preview_strength",
    )
    base_threshold = _fraction(
        config.valuation.understood_threshold,
        f"{label}.understood_threshold",
    )
    base_problem = build_micro_problem(
        config,
        "one_valid_preview",
        config_name=f"critical_point_scan:{label}",
    )

    time_left = Fraction(1, 10)
    time_right = Fraction(3, 25)
    time_left_solution = _solve_with_time_cost(config, time_left)
    time_right_solution = _solve_with_time_cost(config, time_right)
    time_left_values = time_left_solution.solver.action_values(
        time_left_solution.solver.initial_state
    )
    time_right_values = time_right_solution.solver.action_values(
        time_right_solution.solver.initial_state
    )
    time_root = _linear_crossing(
        time_left,
        time_left_values[Action.SKIP] - time_left_values[Action.READ],
        time_right,
        time_right_values[Action.SKIP] - time_right_values[Action.READ],
    )
    time_scan_values = (
        base_time,
        time_left,
        time_root - SCAN_EPSILON,
        time_root,
        time_root + SCAN_EPSILON,
        time_right,
    )
    time_points = [
        _parameter_point(value, _solve_with_time_cost(config, value))
        for value in dict.fromkeys(time_scan_values)
    ]
    time_at_root = _solve_with_time_cost(config, time_root)
    time_root_values = time_at_root.solver.action_values(
        time_at_root.solver.initial_state
    )
    if time_root_values[Action.SKIP] != time_root_values[Action.READ]:
        raise RuntimeError("exact time-cost crossing did not produce a tie")
    critical_config = replace(
        config,
        valuation=replace(config.valuation, time_cost_per_ms=time_root),
    )

    # A coarse extrapolation can cross a Bellman kink where the suffix changes
    # from READ+REGRESS to READ+STOP. Locate adjacent 0.001 grid points first,
    # then reconstruct the affine root only inside that local policy segment.
    preview_bracket: tuple[
        Fraction,
        Fraction,
        Fraction,
        Fraction,
    ] | None = None
    preview_left = Fraction(6, 5)
    preview_left_solution = _solve_with_preview_strength(base_problem, preview_left)
    preview_left_values = preview_left_solution.solver.action_values(
        preview_left_solution.solver.initial_state
    )
    preview_left_gap = (
        preview_left_values[Action.SKIP] - preview_left_values[Action.READ]
    )
    for numerator in range(1201, 1401):
        preview_right = Fraction(numerator, 1000)
        preview_right_solution = _solve_with_preview_strength(
            base_problem,
            preview_right,
        )
        preview_right_values = preview_right_solution.solver.action_values(
            preview_right_solution.solver.initial_state
        )
        preview_right_gap = (
            preview_right_values[Action.SKIP]
            - preview_right_values[Action.READ]
        )
        if preview_left_gap <= 0 <= preview_right_gap:
            preview_bracket = (
                preview_left,
                preview_left_gap,
                preview_right,
                preview_right_gap,
            )
            break
        preview_left = preview_right
        preview_left_gap = preview_right_gap
    if preview_bracket is None:
        raise RuntimeError("preview-strength scan found no crossing in [1.2, 1.4]")
    (
        preview_left,
        preview_left_gap,
        preview_right,
        preview_right_gap,
    ) = preview_bracket
    preview_root = _linear_crossing(
        preview_left,
        preview_left_gap,
        preview_right,
        preview_right_gap,
    )
    preview_points: list[dict[str, Any]] = []
    for value in (
        Fraction(0),
        base_preview,
        Fraction(9, 10),
        Fraction(999_999, 1_000_000),
        Fraction(1),
        preview_root,
    ):
        preview_points.append(
            _parameter_point(
                value,
                _solve_with_preview_strength(base_problem, value),
                schema_feasible=Fraction(0) <= value < Fraction(1),
            )
        )
    preview_root_solution = _solve_with_preview_strength(
        base_problem,
        preview_root,
    )
    preview_root_values = preview_root_solution.solver.action_values(
        preview_root_solution.solver.initial_state
    )
    if preview_root_values[Action.SKIP] != preview_root_values[Action.READ]:
        raise RuntimeError("extrapolated preview-strength crossing did not tie")

    threshold_hinge = base_problem.preview_values[0]
    threshold_points = [
        _parameter_point(
            value,
            _solve_with_understood_threshold(base_problem, value),
        )
        for value in (
            Fraction(0),
            base_threshold,
            threshold_hinge,
            threshold_hinge + SCAN_EPSILON,
            Fraction(1),
        )
    ]
    best_threshold_gap = max(
        Fraction(str(point["skip_minus_read"]["exact"]))
        for point in threshold_points
    )

    return {
        "label": label,
        "held_fixed": {
            "time_cost_per_ms": fraction_record(base_time),
            "preview_strength": fraction_record(base_preview),
            "understood_threshold": fraction_record(base_threshold),
            "read_effort_cost": fraction_record(
                _fraction(config.valuation.read_effort_cost, "read_effort_cost")
            ),
            "skip_effort_cost": fraction_record(
                _fraction(config.valuation.skip_effort_cost, "skip_effort_cost")
            ),
            "regression_effort_cost": fraction_record(
                _fraction(
                    config.valuation.regression_effort_cost,
                    "regression_effort_cost",
                )
            ),
            "regress_duration_ms": fraction_record(
                _fraction(config.valuation.regress_duration_ms, "regress_duration_ms")
            ),
        },
        "time_cost_per_ms": {
            "feasible_flip_in_schema_domain": True,
            "direction": "READ below; exact tie at threshold; SKIP above",
            "exact_threshold": fraction_record(time_root),
            "strict_probe_delta": fraction_record(SCAN_EPSILON),
            "affine_bracket": [
                fraction_record(time_left),
                fraction_record(time_right),
            ],
            "scan_points": time_points,
            "policies_at_exact_threshold": _rational_policy_snapshot(
                critical_config,
                config_name=f"critical_point_scan:{label}:time_threshold",
            ),
        },
        "preview_strength": {
            "schema_domain": "[0, 1)",
            "feasible_flip_in_schema_domain": False,
            "direction": (
                "READ throughout the legal domain; the affine crossing is "
                "an explicitly infeasible extrapolation above 1"
            ),
            "extrapolated_exact_threshold": fraction_record(preview_root),
            "local_affine_bracket": [
                fraction_record(preview_left),
                fraction_record(preview_right),
            ],
            "legal_domain_supremum_skip_minus_read": preview_points[-2][
                "skip_minus_read"
            ],
            "scan_points": preview_points,
        },
        "understood_threshold": {
            "schema_domain": "[0, 1]",
            "feasible_flip_in_schema_domain": False,
            "direction": (
                "no initial-action crossing: through the preview-value hinge "
                "the payoff is unchanged; above it the best SKIP suffix uses "
                "REGRESS to avoid the added missed-information penalty, leaving "
                "the same strict READ advantage"
            ),
            "preview_value_discontinuity": fraction_record(threshold_hinge),
            "best_skip_minus_read": fraction_record(best_threshold_gap),
            "scan_points": threshold_points,
        },
    }


def build_critical_point_scan(
    sanity_config: ExperimentConfig,
    rational_config: ExperimentConfig,
    *,
    generated_at: str | None = None,
    sanity_config_sha256: str | None = None,
) -> dict[str, Any]:
    """Build the requested exact three-knob sensitivity certificate."""

    timestamp = generated_at or datetime.now().astimezone().isoformat(
        timespec="seconds"
    )
    audited_s3 = replace(
        rational_config,
        cognitive_bounds=replace(
            rational_config.cognitive_bounds,
            preview_strength=Fraction(3, 4),
        ),
        valuation=replace(
            rational_config.valuation,
            # This artifact remains the historical S3/S3b mean-utility scan;
            # S4c's per-word diagnosis is serialized separately.
            comprehension_utility_mode="mean",
            comprehension_utility_weight=100,
            time_cost_per_ms=Fraction(1, 125),
            read_effort_cost=Fraction(11, 10),
            skip_effort_cost=Fraction(1, 20),
            regression_effort_cost=Fraction(5, 4),
            understood_threshold=Fraction(9, 20),
            read_duration_ms=225,
            skip_duration_ms=30,
            regress_duration_ms=275,
        ),
    )
    rollback_effort = replace(
        audited_s3,
        valuation=replace(
            audited_s3.valuation,
            read_effort_cost=Fraction(3, 20),
            regression_effort_cost=Fraction(3, 10),
        ),
    )
    audited_scan = _single_baseline_critical_scan(
        audited_s3,
        label="audited_s3_attempt_2",
    )
    rollback_scan = _single_baseline_critical_scan(
        rollback_effort,
        label="effort_rollback_baseline",
    )

    sanity_solutions = {
        task_name: ExactSolver(
            build_micro_problem(
                sanity_config,
                task_name,
                config_name="ideal_accuracy_sanity",
            )
        ).solve()
        for task_name in list_micro_tasks()
    }
    sanity_all = sanity_solutions["three_all_relevant"]
    sanity_checks = {
        "A1": sanity_solutions[
            "single_word_no_preview"
        ].initial_optimal_actions == (Action.READ,),
        "A2": all(
            all(level == 2 for level in levels)
            for levels in sanity_all.optimal_terminal_information_levels
        ),
        "A3": not sanity_all.solver.is_optimal_sequence(
            (Action.SKIP, Action.SKIP, Action.SKIP, Action.STOP)
        ),
        "A4": not sanity_all.solver.is_optimal_sequence((Action.STOP,)),
    }

    final_snapshot = _rational_policy_snapshot(
        rational_config,
        config_name="selected_s3b",
    )
    final_valid = ExactSolver(
        build_micro_problem(
            rational_config,
            "one_valid_preview",
            config_name="selected_s3b",
        )
    ).solve()
    final_missing = ExactSolver(
        build_micro_problem(
            rational_config,
            "one_missing_preview",
            config_name="selected_s3b",
        )
    ).solve()

    return {
        "solver_version": SOLVER_VERSION,
        "generated_at": timestamp,
        "task": "one_valid_preview",
        "target_word_index": 0,
        "target_word": "seen",
        "target_task_relevance_weights": ["1", "1"],
        "scan_method": (
            "Fraction Bellman solves at every listed point; affine crossings "
            "are reconstructed from exact bracketing gaps and re-solved at the root"
        ),
        "baselines": {
            "audited_s3_attempt_2": audited_scan,
            "effort_rollback_baseline": rollback_scan,
        },
        "sensitivity_comparison": {
            "smallest_feasible_single_knob": "time_cost_per_ms",
            "audited_s3_time_threshold": audited_scan["time_cost_per_ms"][
                "exact_threshold"
            ],
            "rollback_time_threshold": rollback_scan["time_cost_per_ms"][
                "exact_threshold"
            ],
            "preview_strength": (
                "no legal crossing: both extrapolated roots exceed the strict upper bound 1"
            ),
            "understood_threshold": (
                "no crossing: it is payoff-neutral at or below 9/16 and hurts SKIP above 9/16"
            ),
            "interpretation": (
                "time price is the only individually feasible knob, but its threshold is "
                "more than thirteen times the original 0.008 and therefore represents "
                "strong time pressure rather than a small perturbation"
            ),
        },
        "sanity_control": {
            "config": "ideal_accuracy_sanity",
            "config_sha256": sanity_config_sha256,
            "time_cost_per_ms": fraction_record(
                _fraction(
                    sanity_config.valuation.time_cost_per_ms,
                    "sanity.time_cost_per_ms",
                )
            ),
            "checks": sanity_checks,
            "all_optimal_values": {
                name: fraction_record(solution.optimal_value)
                for name, solution in sanity_solutions.items()
            },
            "unaffected": all(sanity_checks.values())
            and all(
                solution.optimal_value == 100
                for solution in sanity_solutions.values()
            ),
            "reason": (
                "the scan mutates only in-memory rational-reader copies; the "
                "separate sanity config retains time_cost_per_ms=0"
            ),
        },
        "selected_parameters": {
            "time_cost_per_ms": fraction_record(
                _fraction(
                    rational_config.valuation.time_cost_per_ms,
                    "selected.time_cost_per_ms",
                )
            ),
            "preview_strength": fraction_record(
                _fraction(
                    rational_config.cognitive_bounds.preview_strength,
                    "selected.preview_strength",
                )
            ),
            "understood_threshold": fraction_record(
                _fraction(
                    rational_config.valuation.understood_threshold,
                    "selected.understood_threshold",
                )
            ),
            "read_effort_cost": fraction_record(
                _fraction(
                    rational_config.valuation.read_effort_cost,
                    "selected.read_effort_cost",
                )
            ),
            "regression_effort_cost": fraction_record(
                _fraction(
                    rational_config.valuation.regression_effort_cost,
                    "selected.regression_effort_cost",
                )
            ),
            "regress_duration_ms": fraction_record(
                _fraction(
                    rational_config.valuation.regress_duration_ms,
                    "selected.regress_duration_ms",
                )
            ),
        },
        "selected_policy_snapshot": final_snapshot,
        "selected_b7": _evaluate_b7(final_valid),
        "selected_b8": _evaluate_b8(final_missing),
    }


def solve_gate(
    *,
    sanity_config_path: Path,
    rational_config_path: Path,
    output_dir: Path,
    include_policy_tables: bool = True,
) -> dict[str, Any]:
    """Solve all micro tasks, verify propositions, and write gate artifacts."""

    sanity_config = load_config(sanity_config_path)
    rational_config = load_config(rational_config_path)
    task_names = list_micro_tasks()
    length_task_names = list_length_scaling_tasks()
    by_config: dict[str, dict[str, ExactSolution]] = {
        "ideal_accuracy_sanity": {},
        "ideal_rational_reader": {},
    }
    length_by_config: dict[str, dict[str, ExactSolution]] = {
        "ideal_accuracy_sanity": {},
        "ideal_rational_reader": {},
    }
    for config_name, config in (
        ("ideal_accuracy_sanity", sanity_config),
        ("ideal_rational_reader", rational_config),
    ):
        for task_name in task_names:
            problem = build_micro_problem(
                config,
                task_name,
                config_name=config_name,
            )
            by_config[config_name][task_name] = ExactSolver(problem).solve()
        for task_name in length_task_names:
            problem = build_micro_problem(
                config,
                task_name,
                config_name=config_name,
            )
            length_by_config[config_name][task_name] = ExactSolver(
                problem
            ).solve()

    sanity = by_config["ideal_accuracy_sanity"]
    rational = by_config["ideal_rational_reader"]
    sanity_single = sanity["single_word_no_preview"]
    sanity_all = sanity["three_all_relevant"]

    a1 = sanity_single.initial_optimal_actions == (Action.READ,)
    a2 = bool(sanity_all.optimal_terminal_information_levels) and all(
        all(level == 2 for level in levels)
        for levels in sanity_all.optimal_terminal_information_levels
    )
    sanity_all_skip = (Action.SKIP,) * 3 + (Action.STOP,)
    a3 = not sanity_all.solver.is_optimal_sequence(sanity_all_skip)
    a4 = not sanity_all.solver.is_optimal_sequence((Action.STOP,))

    b1_witnesses = _find_b1_witnesses(rational)
    b2_witness = _find_b2_witness(rational)
    b3_witness = _find_b3_witness(rational["skip_then_regress"])
    b4_witness = _find_b4_witness(rational)
    b5_by_task = {
        task_name: not solution.solver.is_optimal_sequence(
            (Action.SKIP,) * solution.solver.problem.length + (Action.STOP,)
        )
        for task_name, solution in rational.items()
    }
    rational_summaries = {
        task_name: solution.summary_dict()
        for task_name, solution in rational.items()
    }
    all_read_gaps = {
        task_name: solution.optimal_value
        - solution.solver.evaluate_sequence(
            (Action.READ,) * solution.solver.problem.length + (Action.STOP,)
        ).total_return
        for task_name, solution in rational.items()
    }
    any_optimal_skip = any(
        action is Action.SKIP
        for solution in rational.values()
        for _, _, action, _ in solution.solver.optimal_edge_witnesses()
    )
    b6 = any_optimal_skip and any(gap > 0 for gap in all_read_gaps.values())
    b7_evidence = _evaluate_b7(rational["one_valid_preview"])
    b8_evidence = _evaluate_b8(rational["one_missing_preview"])
    length_evidence = build_length_gate_evidence(
        length_by_config["ideal_rational_reader"]
    )

    checks = {
        "A1": a1,
        "A2": a2,
        "A3": a3,
        "A4": a4,
        "B1": bool(b1_witnesses),
        "B2": b2_witness is not None,
        "B3": b3_witness is not None,
        "B4": b4_witness is not None,
        "B5": all(b5_by_task.values()),
        "B6": b6,
        "B7": bool(b7_evidence["satisfied"]),
        "B8": bool(b8_evidence["satisfied"]),
        "B9": bool(length_evidence["checks"]["B9"]),
        "B10": bool(length_evidence["checks"]["B10"]),
    }

    alignment: list[dict[str, Any]] = []
    for config_name, config in (
        ("ideal_accuracy_sanity", sanity_config),
        ("ideal_rational_reader", rational_config),
    ):
        for task_name in task_names:
            length = by_config[config_name][task_name].solver.problem.length
            for actions in (
                (Action.STOP,),
                (Action.READ,) * length + (Action.STOP,),
                (Action.SKIP,) * length + (Action.STOP,),
            ):
                alignment.append(
                    compare_solver_and_env(
                        config,
                        config_name,
                        task_name,
                        actions,
                    )
                )
        for task_name in length_task_names:
            length = length_by_config[config_name][task_name].solver.problem.length
            for actions in (
                (Action.STOP,),
                (Action.READ,) * length + (Action.STOP,),
                (Action.SKIP,) * length + (Action.STOP,),
            ):
                alignment.append(
                    compare_solver_and_env(
                        config,
                        config_name,
                        task_name,
                        actions,
                    )
                )
    regression_actions = (
        Action.SKIP,
        Action.READ,
        Action.REGRESS,
        Action.READ,
        Action.READ,
        Action.STOP,
    )
    for config_name, config in (
        ("ideal_accuracy_sanity", sanity_config),
        ("ideal_rational_reader", rational_config),
    ):
        alignment.append(
            compare_solver_and_env(
                config,
                config_name,
                "skip_then_regress",
                regression_actions,
            )
        )
    alignment_pass = all(item["pass"] for item in alignment)
    failed_checks = [name for name, passed in checks.items() if not passed]
    blocking_failed_checks = list(failed_checks)
    passed = not blocking_failed_checks and alignment_pass
    if passed:
        reason = (
            "All fourteen exact-policy propositions, including preview-driven "
            "B7, no-preview B8, mixed long-fixture B9, length-invariant B10, "
            "and all solver/environment per-step alignment checks passed."
        )
    else:
        parts: list[str] = []
        if blocking_failed_checks:
            parts.append(
                "failed blocking checks: " + ", ".join(blocking_failed_checks)
            )
        if not alignment_pass:
            parts.append("one or more solver/environment alignment checks failed")
        reason = "; ".join(parts)

    generated_at = datetime.now().astimezone().isoformat(timespec="seconds")
    output_dir.mkdir(parents=True, exist_ok=True)
    for task_name in task_names + length_task_names:
        source = by_config if task_name in task_names else length_by_config
        task_payload = {
            "solver_version": SOLVER_VERSION,
            "generated_at": generated_at,
            "task": task_name,
            "solutions": {
                config_name: source[config_name][task_name].summary_dict(
                    include_policy_table=include_policy_tables
                )
                for config_name in by_config
            },
        }
        (output_dir / f"solution_{task_name}.json").write_text(
            json.dumps(task_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    evidence = {
        "A1": {
            "task": "single_word_no_preview",
            "initial_optimal_actions": action_names(
                sanity_single.initial_optimal_actions
            ),
        },
        "A2": {
            "task": "three_all_relevant",
            "optimal_terminal_information_levels": [
                list(levels)
                for levels in sanity_all.optimal_terminal_information_levels
            ],
        },
        "A3": {
            "task": "three_all_relevant",
            "all_skip_in_optimal_set": not a3,
        },
        "A4": {
            "task": "three_all_relevant",
            "immediate_stop_in_optimal_set": not a4,
        },
        "B1": b1_witnesses,
        "B2": b2_witness,
        "B3": b3_witness,
        "B4": b4_witness,
        "B5": b5_by_task,
        "B6": {
            "any_optimal_skip": any_optimal_skip,
            "all_read_gap_by_task": {
                task_name: fraction_record(gap)
                for task_name, gap in all_read_gaps.items()
            },
        },
        "B7": b7_evidence,
        "B8": b8_evidence,
        "B9": length_evidence["B9"],
        "B10": length_evidence["B10"],
        "length_scaling": length_evidence["by_task"],
    }
    (output_dir / "checks_evidence.json").write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    alignment_payload = {
        "pass": alignment_pass,
        "tolerance": 1e-12,
        "comparison_count": len(alignment),
        "max_step_absolute_error": max(
            error
            for item in alignment
            for error in item["step_absolute_errors"]
        ),
        "max_total_absolute_error": max(
            item["total_absolute_error"] for item in alignment
        ),
        "comparisons": alignment,
    }
    (output_dir / "alignment.json").write_text(
        json.dumps(alignment_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    critical_scan = build_critical_point_scan(
        sanity_config,
        rational_config,
        generated_at=generated_at,
        sanity_config_sha256=_sha256(sanity_config_path),
    )
    (output_dir / "critical_point_scan.json").write_text(
        json.dumps(critical_scan, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    length_diagnosis = build_length_scaling_diagnosis(
        rational_config,
        generated_at=generated_at,
    )
    (output_dir / "length_scaling_diagnosis.json").write_text(
        json.dumps(length_diagnosis, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    gate = {
        "pass": passed,
        "b7_satisfied": bool(checks["B7"]),
        "reason": reason,
        "checks": checks,
        "config_sha256": {
            sanity_config_path.name: _sha256(sanity_config_path),
            rational_config_path.name: _sha256(rational_config_path),
        },
        "solver_version": SOLVER_VERSION,
        "generated_at": generated_at,
    }
    (output_dir / "gate.json").write_text(
        json.dumps(gate, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "gate": gate,
        "evidence": evidence,
        "alignment": alignment_payload,
        "critical_point_scan": critical_scan,
        "length_scaling_diagnosis": length_diagnosis,
        "solutions": by_config,
        "length_solutions": length_by_config,
        "rational_summaries": rational_summaries,
    }


def _default_paths() -> tuple[Path, Path, Path]:
    package_root = Path(__file__).resolve().parents[1]
    worktree_root = package_root.parent
    return (
        package_root / "configs" / "ideal_accuracy_sanity.yaml",
        package_root / "configs" / "ideal_rational_reader.yaml",
        worktree_root / "artifacts" / "ideal_reference" / "exact_solver",
    )


def main(argv: Sequence[str] | None = None) -> int:
    default_sanity, default_rational, default_output = _default_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sanity-config", type=Path, default=default_sanity)
    parser.add_argument("--rational-config", type=Path, default=default_rational)
    parser.add_argument("--output-dir", type=Path, default=default_output)
    parser.add_argument(
        "--omit-policy-tables",
        action="store_true",
        help="omit the otherwise complete state/value/action policy tables",
    )
    args = parser.parse_args(argv)
    result = solve_gate(
        sanity_config_path=args.sanity_config,
        rational_config_path=args.rational_config,
        output_dir=args.output_dir,
        include_policy_tables=not args.omit_policy_tables,
    )
    print(json.dumps(result["gate"], indent=2, sort_keys=True))
    alignment = result["alignment"]
    print(
        "alignment: "
        f"{alignment['comparison_count']} sequences, "
        f"max step error={alignment['max_step_absolute_error']:.3g}, "
        f"max total error={alignment['max_total_absolute_error']:.3g}"
    )
    return 0 if result["gate"]["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
