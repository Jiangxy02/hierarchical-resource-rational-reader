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
from sentence_rr.data.micro_tasks import load_micro_task
from sentence_rr.data.sentences import load_sentence_map, resolve_dataset_path
from sentence_rr.data.splits import load_split
from sentence_rr.envs.reward import step_reward, terminal_reward
from sentence_rr.mechanisms.belief_update import update_belief
from sentence_rr.mechanisms.information import (
    FULL,
    UNACQUIRED,
    acquired_information_values,
    length_frequency_causal_placeholder,
    posterior_belief,
    sample_preview_evidence_strength,
    update_information_level,
    validate_evidence_order,
    weighted_information_coverage,
)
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
        self.environment_semantics_version = config.environment_semantics_version
        self.env_version = config.env_version
        self.observation_schema_version = config.observation_schema_version
        self.split = split
        configured_dataset = dataset_path or str(config.data["dataset_path"])
        self.dataset_path: Path = resolve_dataset_path(configured_dataset)
        if config.data["dataset_source"] == "micro":
            self._sentences = [load_micro_task(str(config.data["micro_task_name"]))]
        else:
            sentence_map = load_sentence_map(self.dataset_path)
            split_ids = load_split(split, str(config.data["split_manifest_path"]))
            missing = [
                identifier for identifier in split_ids if identifier not in sentence_map
            ]
            if missing:
                raise ValueError(
                    f"split {split!r} references IDs absent from {self.dataset_path}: "
                    + ", ".join(missing[:10])
                )
            self._sentences = [sentence_map[identifier] for identifier in split_ids]
        if not self._sentences:
            raise ValueError(f"split {split!r} is empty")

        self.action_space = spaces.Discrete(len(Action))
        observation_size = 9 if self.environment_semantics_version == "v1" else 10
        self.observation_space = spaces.Box(
            low=np.zeros(observation_size, dtype=np.float32),
            high=np.ones(observation_size, dtype=np.float32),
            dtype=np.float32,
        )

        self.current_sentence: dict[str, Any] | None = None
        self.sentence_id = ""
        self.sentence_len = 0
        self.idx = -1
        self.previous_cursor_idx: int | None = None
        self.priors = np.zeros(0, dtype=np.float64)
        self.beliefs = np.zeros(0, dtype=np.float64)
        self.information_levels = np.zeros(0, dtype=np.int8)
        self.preview_qualities = np.zeros(0, dtype=np.float64)
        self.effective_has_preview = np.zeros(0, dtype=np.bool_)
        self.task_relevance_weights = np.zeros(0, dtype=np.float64)
        self.read_evidence_values = np.zeros(0, dtype=np.float64)
        self.ever_reached = np.zeros(0, dtype=np.bool_)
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
        self._prepare_sentence_information()
        self.beliefs = (
            np.zeros(self.sentence_len, dtype=np.float64)
            if self.environment_semantics_version == "v1"
            else self.priors.copy()
        )
        self.information_levels = np.full(
            self.sentence_len,
            int(UNACQUIRED),
            dtype=np.int8,
        )
        self.ever_reached = np.zeros(self.sentence_len, dtype=np.bool_)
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
            self.ever_reached[target] = True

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
                raise RuntimeError("valid skip must identify its previewed word")
            evidence_events.append(
                self._sample_event(skipped, level="preview", gain_name="skip_gain")
            )
            accessed_indices.append(skipped)
            if self.environment_semantics_version == "v1":
                evidence_events.append(
                    self._sample_event(target, level="read", gain_name="read_gain")
                )
                accessed_indices.append(target)
            if not bool(self.effective_has_preview[skipped]):
                self.skip_on_no_preview_count += 1

        # 4. Keep posterior belief and acquired-information state separate.
        for event in evidence_events:
            word_index = int(event["word_index"])
            prior_i = float(self.beliefs[word_index])
            if self.environment_semantics_version == "v1":
                gain = float(
                    getattr(self.config.cognitive_bounds, str(event["gain_name"]))
                )
                evidence_strength = gain * float(event["evidence"])
                posterior_i = update_belief(
                    prior_i,
                    float(event["evidence"]),
                    gain,
                )
            else:
                evidence_strength = float(event["evidence"])
                posterior_i = posterior_belief(prior_i, evidence_strength)
            event["prior_i"] = prior_i
            event["evidence_strength"] = evidence_strength
            event["posterior_belief_i"] = posterior_i
            self.beliefs[word_index] = posterior_i

        if action_valid and resolved_action in {Action.READ, Action.REGRESS}:
            if target is None:
                raise RuntimeError("valid fixation must have a target")
            self.information_levels[target] = int(
                update_information_level(
                    self.information_levels[target],
                    resolved_action.name,
                    has_preview=bool(self.effective_has_preview[target]),
                )
            )
        elif action_valid and resolved_action is Action.SKIP:
            if skipped is None:
                raise RuntimeError("valid skip must identify its previewed word")
            self.information_levels[skipped] = int(
                update_information_level(
                    self.information_levels[skipped],
                    "SKIP",
                    has_preview=bool(self.effective_has_preview[skipped]),
                )
            )
            if self.environment_semantics_version == "v1":
                if target is None:
                    raise RuntimeError("v1 skip must have a landing target")
                self.information_levels[target] = int(FULL)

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
            terminal_values = (
                self.beliefs
                if self.environment_semantics_version == "v1"
                else self._acquired_information_values()
            )
            final_reward, final_components = terminal_reward(
                terminal_values,
                self.time_spent_ms,
                self.time_budget_ms,
                self.config.valuation,
                weights=(
                    None
                    if self.environment_semantics_version == "v1"
                    else self.task_relevance_weights
                ),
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
                "information_levels": self.information_levels.tolist(),
                "acquired_information": self._acquired_information_values().tolist(),
                "ever_reached": self.ever_reached.tolist(),
                "reward": float(reward),
                "reward_components": deepcopy(reward_components),
                "terminated": terminated,
                "truncated": truncated,
                "truncated_by_time": truncated_by_time,
                "truncated_by_steps": truncated_by_steps,
            }
        )

        # 9. Generate, clip, and explicitly cast the versioned observation.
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
            target = (
                self.idx + 2
                if self.environment_semantics_version == "v1"
                else skipped
            )
            return target <= self.sentence_len - 1, target, skipped
        if action is Action.REGRESS:
            target = self.idx - 1
            return target >= 0, target, None
        return self.config.task.stopping_allowed, None, None

    def action_masks(self) -> np.ndarray:
        """Return legal actions as ``bool[4]`` with ``True`` meaning legal.

        This method lives on the environment itself so subprocess/vectorized
        MaskablePPO workers can query legality without an external wrapper.
        Direct calls to :meth:`step` remain explicit: an action whose entry is
        false still pays its configured cost, does not move or sample evidence,
        and increments ``invalid_action_count``; it is never remapped.
        """

        if self.current_sentence is None:
            raise RuntimeError("reset() must be called before action_masks()")
        mask = np.asarray(
            [self._resolve_transition(action)[0] for action in Action],
            dtype=np.bool_,
        )
        if mask.shape != (4,):
            raise RuntimeError(f"action mask must have shape (4,); got {mask.shape}")
        if not bool(np.any(mask)):
            raise RuntimeError(
                "no legal action is available: READ/SKIP are past the sentence "
                "boundary, REGRESS has no history word, and STOP is disabled"
            )
        return mask

    def _prepare_sentence_information(self) -> None:
        """Resolve per-word v1/v2 information inputs without using future q in v2."""

        if self.current_sentence is None:
            raise RuntimeError("no current sentence")

        def vector(field: str, fallback: list[float] | list[bool]) -> np.ndarray:
            raw = self.current_sentence.get(field, fallback)
            values = np.asarray(raw)
            if values.ndim != 1 or values.size != self.sentence_len:
                raise ValueError(
                    f"sentence {self.sentence_id!r} field {field!r} must have "
                    f"length {self.sentence_len}"
                )
            return values

        self.priors = vector("prior", [0.0] * self.sentence_len).astype(
            np.float64
        )
        if not np.all(np.isfinite(self.priors)) or np.any(self.priors < 0.0) or np.any(
            self.priors > 1.0
        ):
            raise ValueError("per-word prior values must be finite and in [0, 1]")

        self.task_relevance_weights = vector(
            "task_relevance_weight",
            [1.0] * self.sentence_len,
        ).astype(np.float64)
        if not np.all(np.isfinite(self.task_relevance_weights)) or np.any(
            self.task_relevance_weights < 0.0
        ):
            raise ValueError("task_relevance_weight values must be finite and >= 0")
        if float(np.sum(self.task_relevance_weights)) <= 0.0:
            raise ValueError("task_relevance_weight values must have a positive sum")

        raw_has_preview = vector(
            "has_preview",
            [False] * self.sentence_len,
        )
        if any(type(value) not in (bool, np.bool_) for value in raw_has_preview):
            raise ValueError("has_preview values must be boolean")

        source = self.config.preview_quality_source
        if source == "none":
            self.preview_qualities = np.zeros(self.sentence_len, dtype=np.float64)
            self.effective_has_preview = np.zeros(
                self.sentence_len,
                dtype=np.bool_,
            )
        elif source == "legacy_bidirectional_q":
            self.preview_qualities = vector(
                "preview_integration_probability",
                [0.0] * self.sentence_len,
            ).astype(np.float64)
            self.effective_has_preview = raw_has_preview.astype(np.bool_)
        else:
            if self.config.data["dataset_source"] == "micro":
                # Synthetic micro fixtures explicitly own their preview qualities.
                self.preview_qualities = vector(
                    "preview_quality",
                    [0.0] * self.sentence_len,
                ).astype(np.float64)
            else:
                lengths = vector("length", [0.0] * self.sentence_len)
                log_frequencies = vector(
                    "log_frequency",
                    [0.0] * self.sentence_len,
                )
                self.preview_qualities = np.asarray(
                    [
                        length_frequency_causal_placeholder(length, log_frequency)
                        for length, log_frequency in zip(
                            lengths,
                            log_frequencies,
                            strict=True,
                        )
                    ],
                    dtype=np.float64,
                )
            self.effective_has_preview = raw_has_preview.astype(np.bool_)
        if not np.all(np.isfinite(self.preview_qualities)) or np.any(
            self.preview_qualities < 0.0
        ) or np.any(self.preview_qualities > 1.0):
            raise ValueError("preview qualities must be finite and in [0, 1]")

        if self.config.data["dataset_source"] == "micro":
            self.read_evidence_values = vector(
                "read_evidence",
                [1.0] * self.sentence_len,
            ).astype(np.float64)
        elif self.config.evidence_source == "ideal_full_read":
            self.read_evidence_values = np.ones(
                self.sentence_len,
                dtype=np.float64,
            )
        else:
            self.read_evidence_values = vector(
                "ranked_word_integration_probability",
                [0.0] * self.sentence_len,
            ).astype(np.float64)
        if not np.all(np.isfinite(self.read_evidence_values)) or np.any(
            self.read_evidence_values < 0.0
        ) or np.any(self.read_evidence_values > 1.0):
            raise ValueError("read evidence values must be finite and in [0, 1]")

        if self.environment_semantics_version == "v2_ideal":
            strength = float(self.config.cognitive_bounds.preview_strength)
            for index in np.flatnonzero(self.effective_has_preview):
                validate_evidence_order(
                    strength * float(self.preview_qualities[index]),
                    float(self.read_evidence_values[index]),
                )

    def _sample_event(
        self,
        word_index: int,
        *,
        level: str,
        gain_name: str,
    ) -> dict[str, float | int | str]:
        if self.current_sentence is None:
            raise RuntimeError("no current sentence")
        if self.environment_semantics_version == "v1" and level == "read":
            true_value = float(
                self.current_sentence["ranked_word_integration_probability"][word_index]
            )
            sigma = self.config.cognitive_bounds.perception_noise_sigma
            evidence = sample_evidence(true_value, sigma, self.np_random)
        elif self.environment_semantics_version == "v1" and level == "preview":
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
            evidence = sample_evidence(true_value, sigma, self.np_random)
        elif level == "read":
            true_value = float(self.read_evidence_values[word_index])
            sigma = self.config.cognitive_bounds.perception_noise_sigma
            evidence = sample_evidence(true_value, sigma, self.np_random)
        elif level == "preview":
            preview_quality = float(self.preview_qualities[word_index])
            true_value = (
                float(self.config.cognitive_bounds.preview_strength) * preview_quality
                if bool(self.effective_has_preview[word_index])
                else 0.0
            )
            sigma = (
                self.config.cognitive_bounds.perception_noise_sigma
                * self.config.cognitive_bounds.skip_noise_multiplier
            )
            evidence = sample_preview_evidence_strength(
                has_preview=bool(self.effective_has_preview[word_index]),
                preview_strength=self.config.cognitive_bounds.preview_strength,
                causal_preview_quality_i=preview_quality,
                full_read_evidence=float(self.read_evidence_values[word_index]),
                sigma=sigma,
                rng=self.np_random,
            )
        else:
            raise ValueError(f"unknown evidence level {level!r}")
        return {
            "word_index": word_index,
            "level": level,
            "true_value": true_value,
            "evidence": float(evidence),
            "gain_name": gain_name,
        }

    def _legacy_coverage(self) -> float:
        return float(np.count_nonzero(self.beliefs > 0.0) / self.sentence_len)

    def _coverage(self) -> float:
        """Return the versioned compatibility alias named ``coverage``."""

        if self.environment_semantics_version == "v1":
            return self._legacy_coverage()
        return self._information_coverage()

    def _frontier_coverage(self) -> float:
        return float(np.count_nonzero(self.ever_reached) / self.sentence_len)

    def _cursor_position(self) -> float:
        return float(np.clip((self.idx + 1) / self.sentence_len, 0.0, 1.0))

    def _acquired_information_values(self) -> np.ndarray:
        return acquired_information_values(
            self.information_levels,
            preview_strength=self.config.cognitive_bounds.preview_strength,
            causal_preview_qualities=self.preview_qualities,
        )

    def _information_coverage(self) -> float:
        return weighted_information_coverage(
            self._acquired_information_values(),
            self.task_relevance_weights,
        )

    def _terminal_comprehension(self) -> float:
        if self.environment_semantics_version == "v1":
            return float(np.mean(self.beliefs))
        return self._information_coverage()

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
        if self.environment_semantics_version == "v1":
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
        elif next_index <= self.sentence_len - 1:
            preview_signal = float(
                self._sample_event(
                    next_index,
                    level="preview",
                    gain_name="direct_evidence",
                )["evidence"]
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
        if self.environment_semantics_version == "v1":
            observation_values = [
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
        else:
            acquired = self._acquired_information_values()
            reached_acquired = acquired[self.ever_reached]
            minimum_reached_information = (
                float(np.min(reached_acquired)) if reached_acquired.size else 1.0
            )
            posterior_mean = float(
                np.dot(self.task_relevance_weights, self.beliefs)
                / np.sum(self.task_relevance_weights)
            )
            observation_values = [
                self._cursor_position(),
                self._frontier_coverage(),
                self._information_coverage(),
                current_belief,
                previous_belief,
                preview_signal,
                posterior_mean,
                minimum_reached_information,
                remaining_time,
                self.steps / self.max_steps,
            ]
        observation = np.asarray(observation_values)
        return np.clip(observation, 0.0, 1.0).astype(np.float32)

    def _build_info(
        self,
        *,
        action_valid: bool,
        reward_components: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        acquired = self._acquired_information_values()
        information_weight_sum = float(np.sum(self.task_relevance_weights))
        information_weighted_sum = float(
            np.dot(self.task_relevance_weights, acquired)
        )
        info = {
            "environment_semantics_version": self.environment_semantics_version,
            "invalid_action_count": self.invalid_action_count,
            "time_spent_ms": float(self.time_spent_ms),
            "coverage": self._coverage() if self.sentence_len else 0.0,
            "frontier_coverage": (
                self._frontier_coverage() if self.sentence_len else 0.0
            ),
            "cursor_position": self._cursor_position() if self.sentence_len else 0.0,
            "information_coverage": (
                information_weighted_sum / information_weight_sum
                if information_weight_sum
                else 0.0
            ),
            "comprehension_score": (
                self._terminal_comprehension() if self.sentence_len else 0.0
            ),
            "terminal_comprehension": (
                self._terminal_comprehension() if self.sentence_len else 0.0
            ),
            "skip_count": self.skip_count,
            "skip_on_no_preview_count": self.skip_on_no_preview_count,
            "no_preview_word_ratio": (
                float(np.mean(np.logical_not(self.effective_has_preview)))
                if self.current_sentence is not None
                else 0.0
            ),
            "regression_count": self.regression_count,
            "read_count": self.read_count,
            "stop_step": self.stop_step,
            "sentence_id": self.sentence_id,
            "sentence_len": self.sentence_len,
            "priors": self.priors.tolist(),
            "beliefs": self.beliefs.tolist(),
            "information_levels": self.information_levels.tolist(),
            "acquired_information": acquired.tolist(),
            "preview_qualities": self.preview_qualities.tolist(),
            "effective_has_preview": self.effective_has_preview.tolist(),
            "task_relevance_weights": self.task_relevance_weights.tolist(),
            "information_weighted_sum": information_weighted_sum,
            "information_weight_sum": information_weight_sum,
            "ever_reached": self.ever_reached.tolist(),
            "steps": self.steps,
            "max_steps": self.max_steps,
            "time_budget_ms": float(self.time_budget_ms),
            "cursor_index": self.idx,
            "action_valid": action_valid,
            "truncated_by_time": self.truncated_by_time,
            "truncated_by_steps": self.truncated_by_steps,
            "reward_components": deepcopy(reward_components or {}),
        }
        info["action_mask"] = self.action_masks().copy()
        return info

    def get_episode_log(self) -> dict[str, Any]:
        """Return a serialization-ready copy of the current episode trace."""

        summary = deepcopy(self._last_info)
        action_mask = summary.get("action_mask")
        if isinstance(action_mask, np.ndarray):
            summary["action_mask"] = action_mask.tolist()
        return {
            "sentence_id": self.sentence_id,
            "sentence_len": self.sentence_len,
            "task_name": self.config.task.task_name,
            "episode_return": float(self.episode_return),
            "terminated_or_truncated": self._episode_done,
            "summary": summary,
            "transitions": deepcopy(self._episode_steps),
        }
