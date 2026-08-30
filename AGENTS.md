# Reading repository rules

This repository owns the `sentence_rr` reading task only.

- Work only in `wt-cogrl-reading` on `exp/unified-cogrl-noop`; never copy changes from the dirty historical worktree.
- Read the newest `AGENT_LOG.md` and `docs/cognitive/{CONTRACT_PIN,BASELINE,STATUS,INTEGRATION_SPEC}.md` before editing.
- Current scope is clean-baseline repair and all-off audit; formal Core wiring, mechanism enablement, smoke training, and full training are NO.
- Keep reward/action/SKIP semantics, MaskablePPO masks, native timing, RNG order, and environment behavior unchanged.
- Do not add a second perception/memory mechanism or clear existing native cognitive parameters in no-op mode.
- Run cognitive tests with the project interpreter: `python -m pytest sentence_rr/tests/cognitive -q -p no:cacheprovider`.
- Also run `python -m pytest sentence_rr/tests -q -p no:cacheprovider`; do not skip or weaken the known missing-ledger failure.
- Finish by updating `docs/cognitive/HANDOFF.md` and prepending a complete `AGENT_LOG.md` entry.
