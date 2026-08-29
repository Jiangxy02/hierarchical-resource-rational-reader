"""Deterministic 60/20/20 stimulus splits for the 300-sentence dataset."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from numpy.random import default_rng

from sentence_rr.data.sentences import (
    DEFAULT_DATASET_PATH,
    REPOSITORY_ROOT,
    dataset_sha256,
    load_sentences,
    resolve_dataset_path,
)


SPLIT_SEED = 20260828
SPLIT_RATIOS = {"train": 0.6, "validation": 0.2, "test": 0.2}
DEFAULT_MANIFEST_PATH = (
    Path(__file__).resolve().parent
    / "splits"
    / "split_manifest_seed20260828.json"
)


def resolve_manifest_path(path: str | Path | None = None) -> Path:
    """Resolve a manifest path, including repository-relative config paths."""

    if path is None:
        return DEFAULT_MANIFEST_PATH
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate
    working_directory_candidate = Path.cwd() / candidate
    if working_directory_candidate.exists():
        return working_directory_candidate
    return REPOSITORY_ROOT / candidate


def build_split_manifest(
    dataset_path: str | Path | None = None,
    *,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Build the locked split manifest without writing it."""

    resolved_dataset = resolve_dataset_path(dataset_path)
    sentences = load_sentences(resolved_dataset)
    sentence_ids = [sentence["sentence_id"] for sentence in sentences]
    total = len(sentence_ids)
    if total != 300:
        raise ValueError(f"locked v1 split requires exactly 300 sentences; got {total}")

    generator = default_rng(SPLIT_SEED)
    shuffled = generator.permutation(sentence_ids).tolist()
    train_end = int(total * SPLIT_RATIOS["train"])
    validation_end = train_end + int(total * SPLIT_RATIOS["validation"])
    split_ids = {
        "train": shuffled[:train_end],
        "validation": shuffled[train_end:validation_end],
        "test": shuffled[validation_end:],
    }
    timestamp = generated_at or datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(
        timespec="seconds"
    )
    return {
        "seed": SPLIT_SEED,
        "ratios": dict(SPLIT_RATIOS),
        "split_ids": split_ids,
        "dataset_sha256": dataset_sha256(resolved_dataset),
        "generated_at": timestamp,
        "total_sentences": total,
        "dataset_path": str(resolved_dataset.relative_to(REPOSITORY_ROOT)),
    }


def write_split_manifest(
    manifest_path: str | Path | None = None,
    dataset_path: str | Path | None = None,
    *,
    generated_at: str | None = None,
) -> Path:
    """Generate and write the deterministic split manifest."""

    output_path = resolve_manifest_path(manifest_path)
    manifest = build_split_manifest(dataset_path, generated_at=generated_at)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return output_path


def load_split(
    name: str,
    manifest_path: str | Path | None = None,
) -> list[str]:
    """Load one of ``train``, ``validation``, or ``test`` as stable IDs."""

    if name not in SPLIT_RATIOS:
        raise ValueError(
            f"unknown split {name!r}; expected one of {tuple(SPLIT_RATIOS)}"
        )
    path = resolve_manifest_path(manifest_path)
    with path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    try:
        identifiers = manifest["split_ids"][name]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"manifest {path} has no valid {name!r} ID list") from exc
    if not isinstance(identifiers, list) or not all(
        isinstance(identifier, str) for identifier in identifiers
    ):
        raise ValueError(f"manifest {path} has a malformed {name!r} ID list")
    return list(identifiers)


if __name__ == "__main__":
    print(write_split_manifest(dataset_path=DEFAULT_DATASET_PATH))
