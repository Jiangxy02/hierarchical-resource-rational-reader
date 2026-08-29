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
import sb3_contrib
import stable_baselines3
import torch

from sentence_rr.configs.schema import ExperimentConfig, save_resolved_config
from sentence_rr.data.splits import resolve_manifest_path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXACT_SOLVER_GATE_PATH = (
    REPOSITORY_ROOT / "artifacts" / "ideal_reference" / "exact_solver" / "gate.json"
)
_RESERVED_MANIFEST_FIELDS = {
    "seed",
    "checkpoint",
    "algorithm",
    "environment_semantics_version",
    "exact_solver_gate",
    "env_version",
    "observation_schema_version",
    "preview_quality_source",
    "split_manifest_path",
    "split_manifest_sha256",
    "library_versions",
    "git_commit",
    "command_line",
    "timestamp",
}


class ExactSolverGateError(RuntimeError):
    """Raised when v2 training is not authorized by the exact-solver gate."""


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def exact_solver_gate_record(
    gate_path: str | Path = DEFAULT_EXACT_SOLVER_GATE_PATH,
    *,
    require_pass: bool,
) -> dict[str, Any]:
    """Read one gate and return the immutable provenance stored in manifests.

    ``require_pass=True`` is used only by the v2 training entry point.  A JSON
    boolean ``true`` is required exactly; truthy substitutes such as ``1`` are
    rejected so the gate remains machine-executable rather than advisory.
    """

    resolved = Path(gate_path).expanduser().resolve()
    if not resolved.is_file():
        reason = f"exact-solver gate file does not exist: {resolved}"
        if require_pass:
            raise ExactSolverGateError(reason)
        return {
            "path": str(resolved),
            "pass": None,
            "sha256": None,
            "reason": reason,
        }
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        reason = f"exact-solver gate cannot be read as JSON: {resolved}: {exc}"
        if require_pass:
            raise ExactSolverGateError(reason) from exc
        return {
            "path": str(resolved),
            "pass": None,
            "sha256": _sha256(resolved),
            "reason": reason,
        }
    if not isinstance(payload, Mapping):
        reason = f"exact-solver gate must contain a JSON object: {resolved}"
        if require_pass:
            raise ExactSolverGateError(reason)
        return {
            "path": str(resolved),
            "pass": None,
            "sha256": _sha256(resolved),
            "reason": reason,
        }

    passed = payload.get("pass") is True
    gate_reason = str(payload.get("reason", "no reason supplied"))
    record = {
        "path": str(resolved),
        "pass": passed,
        "sha256": _sha256(resolved),
        "reason": gate_reason,
    }
    if require_pass and not passed:
        observed = repr(payload.get("pass", "<missing>"))
        raise ExactSolverGateError(
            "exact-solver gate refused v2_ideal training: expected pass=true, "
            f"observed pass={observed} in {resolved}; reason: {gate_reason}"
        )
    return record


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
    ``split``.  Core provenance fields are owned here; ``seed``, ``checkpoint``,
    ``exact_solver_gate``, ``command_line``, and ``timestamp`` have intentional
    per-run overrides.
    """

    if not isinstance(cfg, ExperimentConfig):
        raise TypeError("cfg must be an ExperimentConfig")
    if not isinstance(metrics, Mapping):
        raise TypeError("metrics must be a mapping")
    extra = dict(manifest_extra or {})

    seed = extra.pop("seed", cfg.training.seed)
    checkpoint = _normalise_checkpoint(extra.pop("checkpoint", None))
    gate_record = extra.pop("exact_solver_gate", None)
    if gate_record is None and cfg.environment_semantics_version == "v2_ideal":
        gate_record = exact_solver_gate_record(require_pass=False)
    if gate_record is not None and not isinstance(gate_record, Mapping):
        raise TypeError("manifest exact_solver_gate must be a mapping or None")
    normalized_gate_record = (
        dict(gate_record) if isinstance(gate_record, Mapping) else None
    )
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

    split_manifest = (
        None
        if cfg.data["dataset_source"] == "micro"
        else resolve_manifest_path(str(cfg.data["split_manifest_path"]))
    )
    manifest: dict[str, Any] = {
        "seed": int(seed),
        "checkpoint": checkpoint,
        "algorithm": cfg.training.algorithm,
        "environment_semantics_version": cfg.environment_semantics_version,
        "exact_solver_gate": normalized_gate_record,
        "env_version": cfg.env_version,
        "observation_schema_version": cfg.observation_schema_version,
        "preview_quality_source": cfg.preview_quality_source,
        "split_manifest_path": (
            str(split_manifest.resolve()) if split_manifest is not None else None
        ),
        "split_manifest_sha256": (
            _sha256(split_manifest) if split_manifest is not None else None
        ),
        "library_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "gymnasium": gymnasium.__version__,
            "sb3": stable_baselines3.__version__,
            "sb3_contrib": sb3_contrib.__version__,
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
