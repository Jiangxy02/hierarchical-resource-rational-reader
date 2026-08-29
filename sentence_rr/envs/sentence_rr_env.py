"""Independent single-layer sentence resource-rational Gymnasium environment.

Warning: the default ``evidence_source`` is BERT bidirectional masked-language-
model ranked integration.  It includes right-side future context around the
target word, so this environment must not be described as a fully cognitively
plausible online-reading model.  ``legacy_feature_mode`` controls only legacy
observation composition and does not make the evidence source leakage-free.

The new action numbering is ``READ=0, SKIP=1, REGRESS=2, STOP=3``.  It is not
the legacy numbering.  The environment contains one policy decision level and
does not delegate word recognition or text comprehension to other environments.
"""

from __future__ import annotations

from copy import deepcopy
from enum import IntEnum
from pathlib import Path
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from sentence_rr.configs.schema import ExperimentConfig
from sentence_rr.data.sentences import load_sentence_map, resolve_dataset_path
from sentence_rr.data.splits import load_split
from sentence_rr.envs.reward import step_reward, terminal_reward
from sentence_rr.mechanisms.belief_update import update_belief
from sentence_rr.mechanisms.memory import WorkingMemory, decay_step
from sentence_rr.mechanisms.perception import sample_evidence


class Action(IntEnum):
    """Locked v1 action identifiers."""

    READ = 0
    SKIP = 1
    REGRESS = 2
    STOP = 3


READ = Action.READ
SKIP = Action.SKIP
REGRESS = Action.REGRESS
STOP = Action.STOP


class SentenceResourceRationalEnv(gym.Env[np.ndarray, int]):
    """A single RL policy allocating reading time within one sentence.

    The default evidence is ``bidirectional_bert_ranked_integration`` and
    contains target-word right-side future context.  Selecting
    ``causal_left_context`` is rejected until causal-LM preprocessing exists.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        config: ExperimentConfig,
        split: str = "train",
        dataset_path: str | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(config, ExperimentConfig):
            raise TypeError("config must be an ExperimentConfig")
        if config.evidence_source == "causal_left_context":
            raise NotImplementedError(
                "evidence_source='causal_left_context' is not implemented; "
                "rerun causal language-model preprocessing to generate "
                "left-context-only evidence before enabling it"
            )
        self.config = config
        self.env_version = config.env_version
        self.observation_schema_version = config.observation_schema_version
        self.split = split
        configured_dataset = dataset_path or str(config.data["dataset_path"])
        self.dataset_path: Path = resolve_dataset_path(configured_dataset)
        sentence_map = load_sentence_map(self.dataset_path)
        split_ids = load_split(split, str(config.data["split_manifest_path"]))
        missing = [identifier for identifier in split_ids if identifier not in sentence_map]
        if missing:
            raise ValueError(
                f"split {split!r} references IDs absent from {self.dataset_path}: "
                + ", ".join(missing[:10])
            )
        self._sentences = [sentence_map[identifier] for identifier in split_ids]
        if not self._sentences:
            raise ValueError(f"split {split!r} is empty")

        self.action_space = spaces.Discrete(len(Action))
        self.observation_space = spaces.Box(
            low=np.zeros(9, dtype=np.float32),
            high=np.ones(9, dtype=np.float32),
            dtype=np.float32,
        )

        self.current_sentence: dict[str, Any] | None = None
        self.sentence_id = ""
        self.sentence_len = 0
        self.idx = -1
        self.previous_cursor_idx: int | None = None
        self.beliefs = np.zeros(0, dtype=np.float64)
        self.visited_indices: set[int] = set()
        self.working_memory = WorkingMemory(
            self.config.cognitive_bounds.memory_capacity_k
        )
        self.steps = 0
        self.max_steps = 10
        self.time_spent_ms = 0.0
        self.time_budget_ms = 1.0
        self.invalid_action_count = 0
        self.skip_count = 0
        self.skip_on_no_preview_count = 0
        self.regression_count = 0
        self.read_count = 0
        self.stop_step: int | None = None
        self.episode_return = 0.0
        self.truncated_by_time = False
        self.truncated_by_steps = False
        self._episode_done = False
        self._episode_steps: list[dict[str, Any]] = []
        self._last_info: dict[str, Any] = {}

    @property
    def cursor_index(self) -> int:
        """Expose the current cursor using the name used in diagnostics."""

        return self.idx

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Start one episode, optionally choosing a split-local ``sentence_idx``."""

        super().reset(seed=seed)
        options = {} if options is None else dict(options)
        unknown_options = sorted(set(options) - {"sentence_idx"})
        if unknown_options:
            raise ValueError(f"unknown reset option(s): {', '.join(unknown_options)}")

        if "sentence_idx" in options:
            requested = options["sentence_idx"]
            if isinstance(requested, bool):
                raise ValueError("sentence_idx must be an integer position or string ID")
            if isinstance(requested, (int, np.integer)):
                position = int(requested)
                if not 0 <= position < len(self._sentences):
                    raise ValueError(
                        f"sentence_idx must be in [0, {len(self._sentences) - 1}]"
                    )
            elif isinstance(requested, str):
                positions = {
                    sentence["sentence_id"]: index
                    for index, sentence in enumerate(self._sentences)
                }
                if requested not in positions:
                    raise ValueError(
                        f"sentence ID {requested!r} is not in split {self.split!r}"
                    )
                position = positions[requested]
            else:
                raise ValueError("sentence_idx must be an integer position or string ID")
        else:
            position = int(self.np_random.integers(0, len(self._sentences)))

        self.current_sentence = self._sentences[position]
        self.sentence_id = str(self.current_sentence["sentence_id"])
        self.sentence_len = len(self.current_sentence["words"])
        self.idx = -1
        self.previous_cursor_idx = None
        self.beliefs = np.zeros(self.sentence_len, dtype=np.float64)
        self.visited_indices = set()
        self.working_memory = WorkingMemory(
            self.config.cognitive_bounds.memory_capacity_k
        )
        self.steps = 0
        self.max_steps = max(
            10,
            round(self.config.task.max_steps_per_word * self.sentence_len),
        )
        self.time_spent_ms = 0.0
        self.time_budget_ms = (
            self.config.task.time_budget_ms_per_word * self.sentence_len
        )
        self.invalid_action_count = 0
        self.skip_count = 0
        self.skip_on_no_preview_count = 0
        self.regression_count = 0
        self.read_count = 0
        self.stop_step = None
        self.episode_return = 0.0
        self.truncated_by_time = False
        self.truncated_by_steps = False
        self._episode_done = False
        self._episode_steps = []
        self._last_info = self._build_info(action_valid=True)
        observation = self._observation()
        return observation, deepcopy(self._last_info)

    def step(
        self,
        action: int,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Apply one locked transition and return the Gymnasium five-tuple.

        An invalid action does not move the cursor, sample evidence, or update
        working memory.  It still pays its configured duration and effort cost
        and still executes exactly one ``decay_step`` because decay is the fixed,
        action-independent per-step memory process.
        """

        if self.current_sentence is None:
            raise RuntimeError("reset() must be called before step()")
        if self._episode_done:
            raise RuntimeError("episode is done; call reset() before another step()")
        if not self.action_space.contains(action):
            raise ValueError(f"action must be one of {[item.value for item in Action]}")
        resolved_action = Action(int(action))
        cursor_before = self.idx
        evidence_events: list[dict[str, float | int | str]] = []
        accessed_indices: list[int] = []

        # 1. Resolve the action and whether its boundary/task precondition is valid.
        action_valid, target, skipped = self._resolve_transition(resolved_action)
        if not action_valid:
            self.invalid_action_count += 1

        # 2. Move the cursor for valid spatial actions; invalid actions do not move it.
        moved = action_valid and resolved_action in {
            Action.READ,
            Action.SKIP,
            Action.REGRESS,
        }
        if moved:
            self.previous_cursor_idx = self.idx if self.idx >= 0 else None
            if target is None:
                raise RuntimeError("valid movement must have a target")
            self.idx = target

        # 3. Sample read/preview evidence using this Env's seeded generator only.
        if action_valid and resolved_action in {Action.READ, Action.REGRESS}:
            if target is None:
                raise RuntimeError("valid fixation must have a target")
            evidence_events.append(
                self._sample_event(target, level="read", gain_name="read_gain")
            )
            accessed_indices.append(target)
        elif action_valid and resolved_action is Action.SKIP:
            if skipped is None or target is None:
                raise RuntimeError("valid skip must have skipped and landing indices")
            evidence_events.append(
                self._sample_event(skipped, level="preview", gain_name="skip_gain")
            )
            evidence_events.append(
                self._sample_event(target, level="read", gain_name="read_gain")
            )
            accessed_indices.extend((skipped, target))
            if not bool(self.current_sentence["has_preview"][skipped]):
                self.skip_on_no_preview_count += 1

        # 4. Update beliefs with bounded incremental accumulation, never certainty assignment.
        for event in evidence_events:
            word_index = int(event["word_index"])
            gain = float(getattr(self.config.cognitive_bounds, str(event["gain_name"])))
            self.beliefs[word_index] = update_belief(
                self.beliefs[word_index], float(event["evidence"]), gain
            )

        if (
            action_valid
            and resolved_action is Action.REGRESS
            and self.config.auto_return_after_regression
        ):
            self.previous_cursor_idx = self.idx
            self.idx = cursor_before

        # 5. Update working-memory recency in evidence-access order (SKIP: crossed then landing).
        for word_index in accessed_indices:
            self.visited_indices.add(word_index)
            self.working_memory.access(word_index)

        # 6. Decay exactly once on every step. STOP/invalid steps protect no new fixation.
        # "Invalid state unchanged" applies to movement, evidence, and WM access.
        # It still pays time/effort below, while the locked action-independent
        # memory process advances exactly once in this fixed location.
        protected_index = self.idx if moved else None
        decay_step(
            self.beliefs,
            self.working_memory.indices,
            protected_index,
            self.config.cognitive_bounds.memory_retention_lambda,
            self.config.cognitive_bounds.out_of_memory_decay_exponent,
        )

        # 7. Charge config-sourced duration/effort, update counters, and form step reward.
        reward, step_components = step_reward(resolved_action, self.config.valuation)
        self.steps += 1
        self.time_spent_ms += float(step_components["duration_ms"])
        if action_valid:
            if resolved_action is Action.READ:
                self.read_count += 1
            elif resolved_action is Action.SKIP:
                self.skip_count += 1
            elif resolved_action is Action.REGRESS:
                self.regression_count += 1

        # 8. Decide mutually exclusive termination/truncation and settle terminal utility.
        terminated = action_valid and resolved_action is Action.STOP
        truncated = False
        truncated_by_time = False
        truncated_by_steps = False
        if terminated:
            self.stop_step = self.steps
        else:
            truncated_by_steps = self.steps >= self.max_steps
            truncated_by_time = (
                self.config.task.overtime_is_truncation
                and self.time_spent_ms > self.time_budget_ms
            )
            truncated = truncated_by_steps or truncated_by_time
        self.truncated_by_time = truncated_by_time
        self.truncated_by_steps = truncated_by_steps

        reward_components: dict[str, Any] = {"step": step_components}
        if terminated or truncated:
            final_reward, final_components = terminal_reward(
                self.beliefs,
                self.time_spent_ms,
                self.time_budget_ms,
                self.config.valuation,
                truncated_by_time=truncated_by_time,
                truncated_by_steps=truncated_by_steps,
            )
            reward += final_reward
            reward_components["terminal"] = final_components
            self._episode_done = True

        self.episode_return += float(reward)
        info = self._build_info(
            action_valid=action_valid,
            reward_components=reward_components,
        )
        self._last_info = info
        self._episode_steps.append(
            {
                "step": self.steps,
                "action": int(resolved_action),
                "action_name": resolved_action.name,
                "action_valid": action_valid,
                "cursor_before": cursor_before,
                "cursor_after": self.idx,
                "evidence": deepcopy(evidence_events),
                "working_memory": list(self.working_memory.indices),
                "beliefs": self.beliefs.tolist(),
                "reward": float(reward),
                "reward_components": deepcopy(reward_components),
                "terminated": terminated,
                "truncated": truncated,
                "truncated_by_time": truncated_by_time,
                "truncated_by_steps": truncated_by_steps,
            }
        )

        # 9. Generate, clip, and explicitly cast the 9-dimensional observation.
        observation = self._observation()
        return observation, float(reward), terminated, truncated, deepcopy(info)

    def _resolve_transition(
        self, action: Action
    ) -> tuple[bool, int | None, int | None]:
        if action is Action.READ:
            target = self.idx + 1
            return target <= self.sentence_len - 1, target, None
        if action is Action.SKIP:
            skipped = self.idx + 1
            target = self.idx + 2
            return target <= self.sentence_len - 1, target, skipped
        if action is Action.REGRESS:
            target = self.idx - 1
            return target >= 0, target, None
        return self.config.task.stopping_allowed, None, None

    def _sample_event(
        self,
        word_index: int,
        *,
        level: str,
        gain_name: str,
    ) -> dict[str, float | int | str]:
        if self.current_sentence is None:
            raise RuntimeError("no current sentence")
        if level == "read":
            true_value = float(
                self.current_sentence["ranked_word_integration_probability"][word_index]
            )
            sigma = self.config.cognitive_bounds.perception_noise_sigma
        elif level == "preview":
            true_value = float(
                self.current_sentence["preview_integration_probability"][word_index]
            )
            # Missing candidates are missing evidence, not a noisy zero-valued
            # observation: the adjudicated consequence is evidence exactly 0.
            sigma = (
                self.config.cognitive_bounds.perception_noise_sigma
                * self.config.cognitive_bounds.skip_noise_multiplier
                if bool(self.current_sentence["has_preview"][word_index])
                else 0.0
            )
        else:
            raise ValueError(f"unknown evidence level {level!r}")
        evidence = sample_evidence(true_value, sigma, self.np_random)
        return {
            "word_index": word_index,
            "level": level,
            "true_value": true_value,
            "evidence": float(evidence),
            "gain_name": gain_name,
        }

    def _coverage(self) -> float:
        return float(np.count_nonzero(self.beliefs > 0.0) / self.sentence_len)

    def _terminal_comprehension(self) -> float:
        return float(np.mean(self.beliefs))

    def _observation(self) -> np.ndarray:
        if self.current_sentence is None:
            raise RuntimeError("no current sentence")
        current_belief = self.beliefs[self.idx] if self.idx >= 0 else 0.0
        previous_belief = (
            self.beliefs[self.previous_cursor_idx]
            if self.previous_cursor_idx is not None
            else 0.0
        )
        next_index = self.idx + 1
        if (
            next_index <= self.sentence_len - 1
            and bool(self.current_sentence["has_preview"][next_index])
        ):
            preview_truth = float(
                self.current_sentence["preview_integration_probability"][next_index]
            )
            preview_sigma = (
                self.config.cognitive_bounds.perception_noise_sigma
                * self.config.cognitive_bounds.skip_noise_multiplier
            )
            preview_signal = sample_evidence(
                preview_truth,
                preview_sigma,
                self.np_random,
            )
        else:
            preview_signal = 0.0
        visited = (
            self.beliefs[np.asarray(sorted(self.visited_indices), dtype=np.int64)]
            if self.visited_indices
            else np.asarray([], dtype=np.float64)
        )
        minimum_visited = float(np.min(visited)) if visited.size else 1.0
        remaining_time = (
            float(np.clip(1.0 - self.time_spent_ms / self.time_budget_ms, 0.0, 1.0))
            if self.config.task.remaining_time_observable
            else 1.0
        )
        observation = np.asarray(
            [
                (self.idx + 1) / self.sentence_len,
                self._coverage(),
                current_belief,
                previous_belief,
                preview_signal,
                self._terminal_comprehension(),
                minimum_visited,
                remaining_time,
                self.steps / self.max_steps,
            ]
        )
        return np.clip(observation, 0.0, 1.0).astype(np.float32)

    def _build_info(
        self,
        *,
        action_valid: bool,
        reward_components: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "invalid_action_count": self.invalid_action_count,
            "time_spent_ms": float(self.time_spent_ms),
            "coverage": self._coverage() if self.sentence_len else 0.0,
            "terminal_comprehension": (
                self._terminal_comprehension() if self.sentence_len else 0.0
            ),
            "skip_count": self.skip_count,
            "skip_on_no_preview_count": self.skip_on_no_preview_count,
            "no_preview_word_ratio": (
                float(np.mean(np.logical_not(self.current_sentence["has_preview"])))
                if self.current_sentence is not None
                else 0.0
            ),
            "regression_count": self.regression_count,
            "read_count": self.read_count,
            "stop_step": self.stop_step,
            "sentence_id": self.sentence_id,
            "sentence_len": self.sentence_len,
            "beliefs": self.beliefs.tolist(),
            "steps": self.steps,
            "max_steps": self.max_steps,
            "time_budget_ms": float(self.time_budget_ms),
            "cursor_index": self.idx,
            "action_valid": action_valid,
            "truncated_by_time": self.truncated_by_time,
            "truncated_by_steps": self.truncated_by_steps,
            "reward_components": deepcopy(reward_components or {}),
        }

    def get_episode_log(self) -> dict[str, Any]:
        """Return a serialization-ready copy of the current episode trace."""

        return {
            "sentence_id": self.sentence_id,
            "sentence_len": self.sentence_len,
            "task_name": self.config.task.task_name,
            "episode_return": float(self.episode_return),
            "terminated_or_truncated": self._episode_done,
            "summary": deepcopy(self._last_info),
            "transitions": deepcopy(self._episode_steps),
        }
