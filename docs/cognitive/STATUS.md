# Reading cognitive status

- phase: `Phase 1 no-op scaffold`
- branch: `exp/unified-cogrl-noop`
- baseline: `single-sentence-reader-ideal-reference@3f266317a3cc7e1e48382274b58d453b20243b92`
- shared_core_status: `feat/contract-v1-noop@448d099985e55e87c099162105a3c3100adc35e3 (feature branch snapshot, not merged to main)`
- adapter_status: `transparent wrapper scaffold added; no shared-Core import`
- training_status: `NO`
- smoke_training_status: `NO`
- formal_mechanism_enablement: `NO`

## Completed in this branch

- Added branch-local `AGENTS.md` and `AGENT_LOG.md`.
- Added `docs/cognitive/` contract pin, baseline, status, handoff, and open questions.
- Added `sentence_rr.cognitive` no-op profile/config, adapter, and diagnostics helpers.
- Added regression tests that lock v2 no-op equivalence, mask preservation, and profile locality.

## Still blocked

- `memory_retention_lambda` to seconds-based `B1` mapping is not resolved.
- The provenance of the `225/235/275 ms` versus `225/30/250 ms` timing split still needs source-backed adjudication.
