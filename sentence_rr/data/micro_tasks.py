"""Deterministic length-1--8 fixtures for exact and transition-level checks.

Every task supplies its word count and every per-word quantity used by the
v2 environment directly: ``preview_quality``, ``has_preview``,
``task_relevance_weight``, and ``read_evidence``.  The six original fixtures
are synthetic.  The S4c length-scaling fixtures are immutable contiguous
windows from the processed dataset; their preview quality is the rational
configuration's causal length/frequency placeholder evaluated on the retained
real ``length`` and ``log_frequency`` fields.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any


_LENGTH_SCALING_DATASET_SHA256 = (
    "100dcdfb32904029c0322dac96725f9268ae0d5105ae6ee2088a955fb31571f8"
)


_MICRO_TASKS: dict[str, dict[str, Any]] = {
    # (1) The one-word/no-preview boundary case.
    "single_word_no_preview": {
        "sentence_id": "micro:single_word_no_preview",
        "word_count": 1,
        "words": ["solo"],
        "length": [4],
        "log_frequency": [2.0],
        "preview_quality": [0.0],
        "has_preview": [False],
        "task_relevance_weight": [1.0],
        "read_evidence": [1.0],
        # Non-zero left-context prior makes belief/information separation testable.
        "prior": [0.60],
    },
    # (2) Three words, all equally task relevant.
    "three_all_relevant": {
        "sentence_id": "micro:three_all_relevant",
        "word_count": 3,
        "words": ["all", "words", "matter"],
        "length": [3, 5, 6],
        "log_frequency": [3.0, 2.0, 1.0],
        "preview_quality": [0.80, 0.55, 0.25],
        "has_preview": [True, True, True],
        "task_relevance_weight": [1.0, 1.0, 1.0],
        "read_evidence": [1.0, 1.0, 1.0],
        "prior": [0.0, 0.0, 0.0],
    },
    # (3) Exactly one word has an effective preview.
    "one_valid_preview": {
        "sentence_id": "micro:one_valid_preview",
        "word_count": 2,
        "words": ["seen", "opaque"],
        "length": [4, 6],
        "log_frequency": [3.5, 0.5],
        "preview_quality": [0.75, 0.0],
        "has_preview": [True, False],
        "task_relevance_weight": [1.0, 1.0],
        "read_evidence": [1.0, 1.0],
        "prior": [0.0, 0.0],
    },
    # (4) Exactly one word lacks preview while its neighbour has one.
    "one_missing_preview": {
        "sentence_id": "micro:one_missing_preview",
        "word_count": 2,
        "words": ["opaque", "seen"],
        "length": [6, 4],
        "log_frequency": [0.5, 3.5],
        "preview_quality": [0.0, 0.75],
        "has_preview": [False, True],
        "task_relevance_weight": [1.0, 1.0],
        "read_evidence": [1.0, 1.0],
        "prior": [0.0, 0.0],
    },
    # (5) The middle word has low, but non-zero, task relevance.
    "one_low_relevance": {
        "sentence_id": "micro:one_low_relevance",
        "word_count": 3,
        "words": ["key", "aside", "answer"],
        "length": [3, 5, 6],
        "log_frequency": [2.5, 2.0, 1.5],
        "preview_quality": [0.50, 0.65, 0.35],
        "has_preview": [True, True, True],
        "task_relevance_weight": [1.0, 0.10, 1.0],
        "read_evidence": [1.0, 1.0, 1.0],
        "prior": [0.0, 0.0, 0.0],
    },
    # (6) SKIP word 0, READ word 1, then REGRESS to fully acquire word 0.
    "skip_then_regress": {
        "sentence_id": "micro:skip_then_regress",
        "word_count": 3,
        "words": ["return", "after", "skip"],
        "length": [6, 5, 4],
        "log_frequency": [1.0, 3.0, 2.0],
        "preview_quality": [0.40, 0.70, 0.50],
        "has_preview": [True, True, True],
        "task_relevance_weight": [1.0, 1.0, 1.0],
        "read_evidence": [1.0, 1.0, 1.0],
        "prior": [0.0, 0.0, 0.0],
    },
}


def _real_length_fixture(
    length: int,
    *,
    source_sentence_id: str,
    source_word_offset: int,
    words: list[str],
    word_lengths: list[int],
    log_frequencies: list[float],
    preview_qualities: list[float],
    has_preview: list[bool],
) -> dict[str, Any]:
    """Build one frozen real-data diagnostic without loading data at import."""

    return {
        "sentence_id": f"diagnostic:real_length_{length}",
        "word_count": length,
        "words": words,
        "length": word_lengths,
        "log_frequency": log_frequencies,
        "preview_quality": preview_qualities,
        "has_preview": has_preview,
        "task_relevance_weight": [1.0] * length,
        "read_evidence": [1.0] * length,
        "prior": [0.0] * length,
        "diagnostic_source": {
            "dataset_sha256": _LENGTH_SCALING_DATASET_SHA256,
            "source_sentence_id": source_sentence_id,
            "source_word_offset_zero_based": source_word_offset,
            "window_length": length,
            "preview_quality_source": "length_frequency_causal_placeholder",
        },
    }


# Each window is selected independently to keep its placeholder preview-quality
# mean close to the full 6,589-token corpus mean (0.474778...) while retaining
# at least one real missing-preview token.  This makes the L=2--8 curve a
# stratified length diagnostic rather than a padded synthetic micro task.
_LENGTH_SCALING_TASKS: dict[str, dict[str, Any]] = {
    "real_length_2": _real_length_fixture(
        2,
        source_sentence_id="22",
        source_word_offset=21,
        words=["pedophile,", "he"],
        word_lengths=[9, 2],
        log_frequencies=[0.13033376849500614, 3.882934163885178],
        preview_qualities=[0.08082506370799888, 0.8680261521577745],
        has_preview=[False, True],
    ),
    "real_length_3": _real_length_fixture(
        3,
        source_sentence_id="228",
        source_word_offset=5,
        words=["was", "Kerry's", "mother.)"],
        word_lengths=[3, 6, 6],
        log_frequencies=[3.75241187322089, 0.0, 2.6811688489293988],
        preview_qualities=[
            0.826605940044114,
            0.12485542684453015,
            0.4728067158883976,
        ],
        has_preview=[True, False, True],
    ),
    "real_length_4": _real_length_fixture(
        4,
        source_sentence_id="4",
        source_word_offset=2,
        words=["culminated", "in", "1896", "with"],
        word_lengths=[10, 2, 4, 4],
        log_frequencies=[-1.0, 3.9900461180481677, 0.0, 3.7031477361914535],
        preview_qualities=[
            0.05852393922375151,
            0.8745618611426376,
            0.18901873857518126,
            0.7786764005392208,
        ],
        has_preview=[True, True, False, True],
    ),
    "real_length_5": _real_length_fixture(
        5,
        source_sentence_id="68",
        source_word_offset=8,
        words=["business,", "the", "Einsteins", "moved", "from"],
        word_lengths=[8, 3, 9, 5, 4],
        log_frequencies=[
            2.506505032404872,
            4.469073206544746,
            0.0,
            1.8409212001987718,
            3.309430005221756,
        ],
        preview_qualities=[
            0.2974874099185343,
            0.8784205046101242,
            0.0776919734214332,
            0.3929188734406959,
            0.7274217804377894,
        ],
        has_preview=[True, True, False, True, True],
    ),
    "real_length_6": _real_length_fixture(
        6,
        source_sentence_id="52",
        source_word_offset=15,
        words=["American", "Jezebel:", "The", "Uncommon", "Life", "of"],
        word_lengths=[8, 7, 3, 8, 4, 2],
        log_frequencies=[
            2.009535876619218,
            -0.17392519729917352,
            4.469073206544746,
            0.3344537511509309,
            2.9012675604748184,
            4.063605036452092,
        ],
        preview_qualities=[
            0.22919493394915424,
            0.09703455832819277,
            0.8784205046101242,
            0.10083279891858594,
            0.6644045768986672,
            0.878772340637019,
        ],
        has_preview=[True, False, True, True, True, True],
    ),
    "real_length_7": _real_length_fixture(
        7,
        source_sentence_id="96",
        source_word_offset=4,
        words=[
            "Dorchester",
            "County,",
            "Maryland,",
            "the",
            "second",
            "son",
            "of",
        ],
        word_lengths=[10, 6, 8, 3, 6, 3, 2],
        log_frequencies=[
            0.0,
            1.5284024379536174,
            0.5024271199844327,
            4.469073206544746,
            2.4541891138747682,
            2.613588145185502,
            4.063605036452092,
        ],
        preview_qualities=[
            0.06969314384251743,
            0.2746212611935426,
            0.10813036857399705,
            0.8784205046101242,
            0.4299381537956125,
            0.6845612921987807,
            0.878772340637019,
        ],
        has_preview=[False, True, True, True, True, True, True],
    ),
    "real_length_8": _real_length_fixture(
        8,
        source_sentence_id="226",
        source_word_offset=6,
        words=[
            "Award",
            "for",
            "Best",
            "Supporting",
            "Actress",
            "for",
            "The",
            "Godfather,",
        ],
        word_lengths=[5, 3, 4, 10, 7, 3, 3, 9],
        log_frequencies=[
            1.1099158630237933,
            3.8385405691533854,
            2.6067789280323503,
            0.6618126855372612,
            1.2046625117482188,
            3.8385405691533854,
            4.469073206544746,
            0.7363965022766424,
        ],
        preview_qualities=[
            0.2736595546190907,
            0.8341959597931713,
            0.6135406413494493,
            0.08400213202747389,
            0.18598568939185,
            0.8341959597931713,
            0.8784205046101242,
            0.10043386226989412,
        ],
        has_preview=[True, True, True, True, True, True, True, False],
    ),
}


def _validate_task(name: str, task: dict[str, Any]) -> None:
    required = {
        "sentence_id",
        "word_count",
        "words",
        "length",
        "log_frequency",
        "preview_quality",
        "has_preview",
        "task_relevance_weight",
        "read_evidence",
        "prior",
    }
    missing = sorted(required - set(task))
    if missing:
        raise RuntimeError(f"micro task {name!r} is missing: {', '.join(missing)}")
    word_count = len(task["words"])
    if task["word_count"] != word_count:
        raise RuntimeError(f"micro task {name!r} has an incorrect word_count")
    if not 1 <= word_count <= 8:
        raise RuntimeError(f"micro task {name!r} must contain 1--8 words")
    for field in required - {"sentence_id", "word_count"}:
        if len(task[field]) != word_count:
            raise RuntimeError(
                f"micro task {name!r} field {field!r} has wrong length"
            )
    if any(type(value) is not bool for value in task["has_preview"]):
        raise RuntimeError(f"micro task {name!r} has non-boolean has_preview")
    if any(float(value) < 0.0 for value in task["task_relevance_weight"]):
        raise RuntimeError(f"micro task {name!r} has a negative relevance weight")
    if sum(float(value) for value in task["task_relevance_weight"]) <= 0.0:
        raise RuntimeError(f"micro task {name!r} must have positive total relevance")
    for field in ("preview_quality", "read_evidence", "prior"):
        if any(not 0.0 <= float(value) <= 1.0 for value in task[field]):
            raise RuntimeError(f"micro task {name!r} field {field!r} is not bounded")


for _name, _task in {**_MICRO_TASKS, **_LENGTH_SCALING_TASKS}.items():
    _validate_task(_name, _task)


def list_micro_tasks() -> tuple[str, ...]:
    """Return all deterministic micro-task names in stable insertion order."""

    return tuple(_MICRO_TASKS)


def list_length_scaling_tasks() -> tuple[str, ...]:
    """Return the seven stratified real-data diagnostics in length order."""

    return tuple(_LENGTH_SCALING_TASKS)


def load_micro_task(name: str) -> dict[str, Any]:
    """Return an isolated copy of one named micro task."""

    try:
        task = {**_MICRO_TASKS, **_LENGTH_SCALING_TASKS}[name]
    except KeyError as exc:
        raise ValueError(
            "unknown micro task "
            f"{name!r}; choices are "
            f"{list_micro_tasks() + list_length_scaling_tasks()}"
        ) from exc
    return deepcopy(task)
