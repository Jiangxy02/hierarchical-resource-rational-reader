"""Shared writers for reproducible sentence-RR run artifacts.

Every training, evaluation, and sensitivity CLI writes through
``write_run_artifacts`` so the resolved configuration, metrics, episode traces,
and provenance manifest cannot silently drift between commands.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import platform
import shlex
import subprocess
import sys
from typing import Any, Iterable, Mapping

import gymnasium
import numpy as np
import stable_baselines3
import torch

from sentence_rr.configs.schema import ExperimentConfig, save_resolved_config
from sentence_rr.data.splits import resolve_manifest_path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
_RESERVED_MANIFEST_FIELDS = {
    "seed",
    "checkpoint",
    "env_version",
    "observation_schema_version",
    "split_manifest_path",
    "split_manifest_sha256",
    "library_versions",
    "git_commit",
    "command_line",
    "timestamp",
}


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_commit() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPOSITORY_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if is_dataclass(value):
        return asdict(value)
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            default=_json_default,
        )
        + "\n",
        encoding="utf-8",
    )


def _normalise_checkpoint(checkpoint: object) -> str | None:
    if checkpoint is None:
        return None
    if not isinstance(checkpoint, (str, Path)):
        raise TypeError("manifest checkpoint must be a path string, Path, or None")
    return str(Path(checkpoint).expanduser().resolve())


def write_run_artifacts(
    out_dir: str | Path,
    cfg: ExperimentConfig,
    metrics: Mapping[str, Any],
    episode_logs: Iterable[Mapping[str, Any]],
    manifest_extra: Mapping[str, Any] | None,
) -> dict[str, Path]:
    """Write the locked four-file run bundle and return its paths.

    ``manifest_extra`` supplies run-specific metadata such as ``checkpoint`` and
    ``split``.  Core provenance fields are owned here; only ``seed``,
    ``checkpoint``, ``command_line``, and ``timestamp`` have intentional
    per-run overrides.
    """

    if not isinstance(cfg, ExperimentConfig):
        raise TypeError("cfg must be an ExperimentConfig")
    if not isinstance(metrics, Mapping):
        raise TypeError("metrics must be a mapping")
    extra = dict(manifest_extra or {})

    seed = extra.pop("seed", cfg.training.seed)
    checkpoint = _normalise_checkpoint(extra.pop("checkpoint", None))
    command_line = extra.pop(
        "command_line", shlex.join([sys.executable, *sys.argv])
    )
    timestamp = extra.pop(
        "timestamp", datetime.now().astimezone().isoformat(timespec="seconds")
    )
    forbidden = sorted(set(extra) & _RESERVED_MANIFEST_FIELDS)
    if forbidden:
        raise ValueError(
            "manifest_extra cannot override core field(s): " + ", ".join(forbidden)
        )

    output = Path(out_dir).expanduser()
    output.mkdir(parents=True, exist_ok=True)
    resolved_path = output / "resolved_config.yaml"
    metrics_path = output / "metrics.json"
    logs_path = output / "episode_logs.jsonl"
    manifest_path = output / "run_manifest.json"

    save_resolved_config(cfg, resolved_path)
    _write_json(metrics_path, dict(metrics))
    with logs_path.open("w", encoding="utf-8") as handle:
        for episode_log in episode_logs:
            if not isinstance(episode_log, Mapping):
                raise TypeError("each episode log must be a mapping")
            handle.write(
                json.dumps(
                    dict(episode_log),
                    ensure_ascii=False,
                    allow_nan=False,
                    default=_json_default,
                )
                + "\n"
            )

    split_manifest = resolve_manifest_path(str(cfg.data["split_manifest_path"]))
    manifest: dict[str, Any] = {
        "seed": int(seed),
        "checkpoint": checkpoint,
        "env_version": cfg.env_version,
        "observation_schema_version": cfg.observation_schema_version,
        "split_manifest_path": str(split_manifest.resolve()),
        "split_manifest_sha256": _sha256(split_manifest),
        "library_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "gymnasium": gymnasium.__version__,
            "sb3": stable_baselines3.__version__,
        },
        "git_commit": _git_commit(),
        "command_line": str(command_line),
        "timestamp": str(timestamp),
        **extra,
    }
    _write_json(manifest_path, manifest)
    return {
        "resolved_config": resolved_path,
        "metrics": metrics_path,
        "episode_logs": logs_path,
        "run_manifest": manifest_path,
    }
