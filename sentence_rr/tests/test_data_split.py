from __future__ import annotations

import json
from pathlib import Path

from sentence_rr.data.sentences import (
    DEFAULT_DATASET_PATH,
    dataset_sha256,
    load_sentences,
)
from sentence_rr.data.splits import DEFAULT_MANIFEST_PATH, load_split


def test_processed_dataset_extracts_all_required_fields() -> None:
    sentences = load_sentences()
    assert len(sentences) == 300
    required = {
        "words",
        "word_clean",
        "length",
        "frequency",
        "log_frequency",
        "difficulty",
        "predictability",
        "logit_predictability",
        "ranked_word_integration_probability",
        "preview_predictability",
        "preview_integration_probability",
        "has_preview",
    }
    assert required <= set(sentences[0])
    length = len(sentences[0]["words"])
    assert all(len(sentences[0][field]) == length for field in required)


def test_preview_uses_max_probability_candidate_and_empty_lists_are_zero() -> None:
    sentences = load_sentences()
    first = sentences[0]
    assert first["preview_predictability"][0] == 0.9203560930808697
    assert first["preview_integration_probability"][0] == 1.0
    assert first["has_preview"][0] is True
    assert any(
        probability == 0.0 and integration == 0.0
        for sentence in sentences
        for probability, integration in zip(
            sentence["preview_predictability"],
            sentence["preview_integration_probability"],
        )
    )
    assert sum(
        not has_preview
        for sentence in sentences
        for has_preview in sentence["has_preview"]
    ) == 784
    assert sum(len(sentence["has_preview"]) for sentence in sentences) == 6589
    assert all(
        type(has_preview) is bool
        for sentence in sentences
        for has_preview in sentence["has_preview"]
    )


def test_splits_are_disjoint_and_cover_entire_dataset() -> None:
    train = set(load_split("train"))
    validation = set(load_split("validation"))
    test = set(load_split("test"))
    assert len(train) == 180
    assert len(validation) == 60
    assert len(test) == 60
    assert train.isdisjoint(validation)
    assert train.isdisjoint(test)
    assert validation.isdisjoint(test)
    all_ids = {sentence["sentence_id"] for sentence in load_sentences()}
    assert train | validation | test == all_ids


def test_manifest_records_seed_ratios_hash_time_and_total() -> None:
    manifest = json.loads(Path(DEFAULT_MANIFEST_PATH).read_text(encoding="utf-8"))
    assert manifest["seed"] == 20260828
    assert manifest["ratios"] == {"train": 0.6, "validation": 0.2, "test": 0.2}
    assert manifest["total_sentences"] == 300
    assert manifest["dataset_sha256"] == dataset_sha256(DEFAULT_DATASET_PATH)
    assert manifest["generated_at"]
