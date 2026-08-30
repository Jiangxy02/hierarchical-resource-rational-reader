# Reading baseline audit

## Frozen baseline

- branch: `single-sentence-reader-ideal-reference`
- commit: `3f266317a3cc7e1e48382274b58d453b20243b92`
- current no-op branch point: `exp/unified-cogrl-noop@3f26631`

## Native parameter inventory

- `perception_noise_sigma`: current repo-native perceptual noise control; candidate future mapping to unified `P2`, not duplicated.
- `memory_retention_lambda`: current repo-native per-step retention control; requires evidence-backed time conversion before any unified `B1` mapping.
- `memory_capacity_k`: native working-memory capacity limit; explicitly not auto-merged into unified `B1`.
- `perceptual_span_words`: fixed at `1` in env v1; not currently a shared-Core mechanism.
- `read_gain` / `skip_gain`: native evidence-strength controls; explicitly not renamed to unified `B2` in this phase.
- `ent_coef`: training hyperparameter only; explicitly excluded from unified `R2`.

## Time observations

- v1 ordinary/time-pressure configs keep `READ=225 ms`, `SKIP=235 ms`, `REGRESS=275 ms`, `STOP=0 ms`.
- v2 ideal configs currently use `READ=225 ms`, `SKIP=30 ms`, `REGRESS=250 ms`, `STOP=0 ms`.
- Because those schedules differ, this branch only preserves native timings exactly; it does not infer a unified E1 mapping.

## No-op baseline requirement

All-off adapter identity is checked against the existing environment by replaying the same seed and action sequence and comparing exact observation, action mask, reward, termination/truncation, and episode log content.

## Clean-worktree reproducibility defect

The Ubuntu cognitive suite passes (`4 passed in 0.16s`). The complete suite on this clean worktree currently reports `166 passed, 1 failed in 35.48s`. The failure is the pre-existing `test_reward_ledger_artifact_components_strictly_sum`: tracked `artifacts/ideal_reference/all_skip_reward_ledger/summary.json` records SHA-256 values for four `ledger_*.jsonl` files, while `.gitignore` intentionally excludes those files and the frozen commit does not contain them. The dirty historical worktree happened to retain matching local copies; this branch does not copy them or skip the assertion. Baseline packaging must be made self-contained or the artifact test contract must be redesigned before this branch can claim a completely green clean-clone baseline.
