"""Thin CLI wrapper for the frozen legacy sentence-reading baseline."""

from sentence_rr.legacy.run_legacy import main


if __name__ == "__main__":
    raise SystemExit(main(entrypoint="sentence_rr.scripts.reproduce_legacy"))
