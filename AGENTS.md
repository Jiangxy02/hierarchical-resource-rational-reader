# Reading repository rules

This repository owns the `sentence_rr` reading task only.

- Read the newest entries at the top of `AGENT_LOG.md` before editing.
- Use only the current dedicated worktree/branch for cognitive-RL integration work.
- Keep `docs/cognitive/` aligned with the governance contract snapshot in the separate governance repository.
- Phase 1 is limited to baseline audit, contract pinning, no-op adapter scaffolding, and regression tests.
- Do not import or implement the shared Core before its contract freeze is recorded in `docs/cognitive/CONTRACT_PIN.md`.
- Do not change reward semantics, action semantics, RNG flow, or native environment behavior while the adapter is in all-off no-op mode.
