# Reading cognitive status

- phase: `Phase 1 no-op scaffold`
- branch: `exp/unified-cogrl-noop`
- baseline: `single-sentence-reader-ideal-reference@3f266317a3cc7e1e48382274b58d453b20243b92`
- shared_core_status: `feat/contract-v1-noop@98481976b73309c6e1ba431edd99fd7492713d44 (Python 3.10 verified, fail-closed feature-branch snapshot; not merged to main)`
- adapter_status: `transparent wrapper scaffold added; no shared-Core import`
- training_status: `NO`
- smoke_training_status: `NO`
- formal_mechanism_enablement: `NO`

## Completed in this branch

- Added branch-local `AGENTS.md` and `AGENT_LOG.md`.
- Added `docs/cognitive/` contract pin, baseline, status, handoff, and open questions.
- Added `sentence_rr.cognitive` no-op profile/config, adapter, and diagnostics helpers.
- Added regression tests that lock v2 no-op equivalence, mask preservation, and profile locality.
- Ubuntu project environment: `4 passed in 0.16s` for `sentence_rr/tests/cognitive`.

## Still blocked

- `memory_retention_lambda` to seconds-based `B1` mapping is not resolved.
- The provenance of the `225/235/275 ms` versus `225/30/250 ms` timing split still needs source-backed adjudication.
- The clean frozen branch is not self-contained for its pre-existing reward-ledger test: tracked `summary.json` references four intentionally ignored `ledger_*.jsonl` files, so the complete clean-worktree suite currently ends at `166 passed, 1 failed`.
