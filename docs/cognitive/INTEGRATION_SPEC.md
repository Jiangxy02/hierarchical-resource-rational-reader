# Reading no-op integration spec

## Scope

This branch adds only a transparent reading-task adapter scaffold around the existing
`SentenceResourceRationalEnv`. The scaffold must not change native observation,
action-mask, reward, termination, deterministic action, elapsed time, native trace,
or RNG flow when all Core-8 mechanisms are disabled.

## Adapter boundary

- The adapter may read values already emitted by `SentenceResourceRationalEnv` and its `info` payload.
- The adapter may not call `env._observation()` or any second evidence-sampling path.
- The adapter may not clear, remap, or replace existing native parameters such as
  `perception_noise_sigma`, `memory_retention_lambda`, `memory_capacity_k`,
  `perceptual_span_words`, `read_gain`, or `skip_gain`.
- `elapsed_s` is a pure `duration_ms / 1000.0` conversion taken from the already-executed native step.
- The adapter may not import the shared Core during Phase 1; it only pins the future branch/tag/commit placeholder.

## Local profile names

- `legacy_equivalent`: records the current native config as the equivalence target.
- `cognitive_ideal`: reserves the future unified-Core ideal profile name without enabling any Core mechanism.
- `cognitive_bounded`: reserves the future unified-Core bounded profile name without enabling any Core mechanism.

All three profiles clone the native `ExperimentConfig` and keep Core-8 disabled by default.

## Verification target

- v2 `SKIP` semantics remain unchanged.
- `MaskablePPO` legality masks remain unchanged.
- Adapter trace is a serialization of the already-produced native trajectory, not a new transition system.
