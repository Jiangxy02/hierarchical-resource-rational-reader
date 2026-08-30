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
