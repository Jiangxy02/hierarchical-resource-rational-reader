"""Dataset extraction and deterministic sentence splits."""

from sentence_rr.data.sentences import (
    DEFAULT_DATASET_PATH,
    load_sentence_map,
    load_sentences,
)
from sentence_rr.data.micro_tasks import load_micro_task, list_micro_tasks


def load_split(name: str, manifest_path=None):
    """Load a split lazily so the split generator remains directly executable."""

    from sentence_rr.data.splits import load_split as _load_split

    return _load_split(name, manifest_path)

__all__ = [
    "DEFAULT_DATASET_PATH",
    "list_micro_tasks",
    "load_micro_task",
    "load_sentence_map",
    "load_sentences",
    "load_split",
]
