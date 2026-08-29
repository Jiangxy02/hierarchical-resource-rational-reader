"""Load and verify the frozen legacy sentence-reading PPO checkpoint."""

from __future__ import annotations

import importlib
import io
import subprocess
import sys
import traceback
import zipfile
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import torch as th
from stable_baselines3 import PPO


EXPECTED_TOTAL_PARAMETERS = 660_997
EXPECTED_OBSERVATION_SHAPE = (7,)
EXPECTED_ACTION_COUNT = 4
EXPECTED_FIXED_INPUT_LOGITS = np.asarray(
    [17.029284, 14.157189, 16.238279, -83.222336], dtype=np.float64
)
EXPECTED_FIXED_INPUT_VALUE = 75.166710
EXPECTED_FIXED_INPUT_ACTION = 0
FORWARD_ATOL = 1e-4


def _resolve_wt_root(wt_root: str | Path | None) -> Path:
    if wt_root is None:
        return Path(__file__).resolve().parents[2]
    return Path(wt_root).expanduser().resolve()


def _prepend_import_paths(wt_root: Path) -> None:
    entries = [str(wt_root), str(wt_root / "step5")]
    sys.path[:] = entries + [entry for entry in sys.path if entry not in entries]


def _import_repository_stb3rl(wt_root: Path) -> ModuleType:
    _prepend_import_paths(wt_root)
    sys.modules.pop("STB3RL", None)
    importlib.invalidate_caches()
    return importlib.import_module("STB3RL")


def _register_fallback_stb3rl() -> ModuleType:
    sys.modules.pop("STB3RL", None)
    module = importlib.import_module("sentence_rr.legacy.stb3rl_symbols")
    sys.modules["STB3RL"] = module
    return module


def _git_value(wt_root: Path, revision: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(wt_root), "rev-parse", revision],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _read_checkpoint_metadata(checkpoint: Path) -> tuple[str, str, dict[str, th.Tensor]]:
    with zipfile.ZipFile(checkpoint, "r") as archive:
        sb3_version = archive.read("_stable_baselines3_version").decode("utf-8").strip()
        system_info = archive.read("system_info.txt").decode("utf-8")
        policy_bytes = archive.read("policy.pth")
    embedded_state = th.load(
        io.BytesIO(policy_bytes), map_location="cpu", weights_only=True
    )
    if not isinstance(embedded_state, dict):
        raise TypeError(
            "checkpoint policy.pth did not deserialize to a state-dict mapping: "
            f"{type(embedded_state)!r}"
        )
    return sb3_version, system_info, embedded_state


def _strict_state_dict_verification(
    model: PPO, embedded_state: dict[str, th.Tensor]
) -> dict[str, Any]:
    policy = model.policy
    current_state = policy.state_dict()

    embedded_keys = list(embedded_state.keys())
    current_keys = list(current_state.keys())
    keys_match = embedded_keys == current_keys
    shapes_match = keys_match and all(
        tuple(embedded_state[key].shape) == tuple(current_state[key].shape)
        for key in current_keys
    )
    tensor_values_match = shapes_match and all(
        th.equal(
            embedded_state[key].detach().cpu(), current_state[key].detach().cpu()
        )
        for key in current_keys
    )

    embedded_result = policy.load_state_dict(embedded_state, strict=True)
    self_result = policy.load_state_dict(policy.state_dict(), strict=True)
    embedded_missing = list(embedded_result.missing_keys)
    embedded_unexpected = list(embedded_result.unexpected_keys)
    self_missing = list(self_result.missing_keys)
    self_unexpected = list(self_result.unexpected_keys)

    if not keys_match or not shapes_match or not tensor_values_match:
        raise RuntimeError(
            "loaded policy differs from checkpoint policy.pth: "
            f"keys_match={keys_match}, shapes_match={shapes_match}, "
            f"tensor_values_match={tensor_values_match}"
        )
    if embedded_missing or embedded_unexpected or self_missing or self_unexpected:
        raise RuntimeError(
            "strict state-dict verification failed: "
            f"embedded missing={embedded_missing}, embedded unexpected={embedded_unexpected}, "
            f"self missing={self_missing}, self unexpected={self_unexpected}"
        )

    return {
        "policy_pth_keys_match": keys_match,
        "policy_pth_shapes_match": shapes_match,
        "policy_pth_tensor_values_match": tensor_values_match,
        "embedded_missing_keys": embedded_missing,
        "embedded_unexpected_keys": embedded_unexpected,
        "self_roundtrip_missing_keys": self_missing,
        "self_roundtrip_unexpected_keys": self_unexpected,
    }


def _forward_policy(model: PPO, observation: np.ndarray) -> dict[str, Any]:
    policy = model.policy
    policy.set_training_mode(False)
    obs = np.asarray(observation, dtype=np.float32)
    obs_tensor, _ = policy.obs_to_tensor(obs)

    with th.no_grad():
        base_features = policy.extract_features(obs_tensor, policy.features_extractor)
        if policy.share_features_extractor:
            pi_features = base_features
            vf_features = base_features
            latent_pi, latent_vf = policy.mlp_extractor(base_features)
        else:
            pi_features = policy.extract_features(
                obs_tensor, policy.pi_features_extractor
            )
            vf_features = policy.extract_features(
                obs_tensor, policy.vf_features_extractor
            )
            latent_pi = policy.mlp_extractor.forward_actor(pi_features)
            latent_vf = policy.mlp_extractor.forward_critic(vf_features)
        logits = policy.action_net(latent_pi)
        value = policy.value_net(latent_vf)

    deterministic_action, _ = model.predict(obs, deterministic=True)
    return {
        "input": obs.tolist(),
        "features_extractor_output": base_features.detach().cpu().numpy().reshape(-1).tolist(),
        "pi_features_extractor_output": pi_features.detach().cpu().numpy().reshape(-1).tolist(),
        "vf_features_extractor_output": vf_features.detach().cpu().numpy().reshape(-1).tolist(),
        "logits": logits.detach().cpu().numpy().reshape(-1).tolist(),
        "value": float(value.detach().cpu().numpy().reshape(-1)[0]),
        "deterministic_action": int(np.asarray(deterministic_action).item()),
    }


def _verify_fixed_input(probe: dict[str, Any]) -> None:
    actual_logits = np.asarray(probe["logits"], dtype=np.float64)
    actual_value = float(probe["value"])
    actual_action = int(probe["deterministic_action"])
    logits_match = np.allclose(
        actual_logits, EXPECTED_FIXED_INPUT_LOGITS, rtol=0.0, atol=FORWARD_ATOL
    )
    value_match = np.isclose(
        actual_value, EXPECTED_FIXED_INPUT_VALUE, rtol=0.0, atol=FORWARD_ATOL
    )
    action_match = actual_action == EXPECTED_FIXED_INPUT_ACTION
    if not logits_match or not value_match or not action_match:
        raise RuntimeError(
            "legacy checkpoint fixed-input regression mismatch: "
            f"logits={actual_logits.tolist()} expected={EXPECTED_FIXED_INPUT_LOGITS.tolist()}, "
            f"value={actual_value} expected={EXPECTED_FIXED_INPUT_VALUE}, "
            f"action={actual_action} expected={EXPECTED_FIXED_INPUT_ACTION}, "
            f"atol={FORWARD_ATOL}"
        )


def load_legacy_ppo(
    ckpt_path: str | Path,
    device: str | th.device = "cpu",
    wt_root: str | Path | None = None,
) -> tuple[PPO, dict[str, Any]]:
    """Load the legacy PPO through repository symbols, with a recorded shim fallback.

    Path A imports the real ``step5/STB3RL.py`` after putting the worktree and
    ``step5`` at the front of ``sys.path``.  If either that import or checkpoint
    deserialization fails, its complete traceback is retained in
    ``path_a_exception`` before Path B registers the minimal compatible module.
    The returned model is accepted only after strict state-dict and fixed-input
    numerical checks pass.
    """

    checkpoint = Path(ckpt_path).expanduser().resolve(strict=True)
    root = _resolve_wt_root(wt_root)
    if not (root / "step5" / "STB3RL.py").is_file():
        raise FileNotFoundError(f"worktree root does not contain step5/STB3RL.py: {root}")

    path_a_exception: str | None = None
    stb3rl_module: ModuleType
    try:
        stb3rl_module = _import_repository_stb3rl(root)
        model = PPO.load(str(checkpoint), device=device)
        load_path_used = "A"
    except Exception:
        path_a_exception = traceback.format_exc()
        stb3rl_module = _register_fallback_stb3rl()
        model = PPO.load(str(checkpoint), device=device)
        load_path_used = "B"

    checkpoint_model_seed = getattr(model, "seed", None)
    if checkpoint_model_seed is not None:
        checkpoint_model_seed = int(checkpoint_model_seed)

    checkpoint_sb3_version, checkpoint_system_info, embedded_state = (
        _read_checkpoint_metadata(checkpoint)
    )
    strict_report = _strict_state_dict_verification(model, embedded_state)

    observation_space = model.observation_space
    action_space = model.action_space
    if tuple(observation_space.shape) != EXPECTED_OBSERVATION_SHAPE:
        raise RuntimeError(
            f"unexpected observation shape {observation_space.shape}; "
            f"expected {EXPECTED_OBSERVATION_SHAPE}"
        )
    if np.dtype(observation_space.dtype) != np.dtype(np.float32):
        raise RuntimeError(
            f"unexpected observation dtype {observation_space.dtype}; expected float32"
        )
    if getattr(action_space, "n", None) != EXPECTED_ACTION_COUNT:
        raise RuntimeError(
            f"unexpected action count {getattr(action_space, 'n', None)}; "
            f"expected {EXPECTED_ACTION_COUNT}"
        )

    total_parameters = sum(parameter.numel() for parameter in model.policy.parameters())
    if total_parameters != EXPECTED_TOTAL_PARAMETERS:
        raise RuntimeError(
            f"unexpected policy parameter count {total_parameters}; "
            f"expected {EXPECTED_TOTAL_PARAMETERS}"
        )

    fixed_input = np.linspace(0.0, 1.0, 7, dtype=np.float32)
    fixed_probe = _forward_policy(model, fixed_input)
    _verify_fixed_input(fixed_probe)

    probe_rng = np.random.default_rng(20260828)
    random_inputs = [
        probe_rng.uniform(0.0, 1.0, size=7).astype(np.float32)
        for _ in range(5)
    ]
    forward_probes = [fixed_probe] + [
        _forward_policy(model, observation) for observation in random_inputs
    ]

    state_dict_keys_and_shapes = [
        {"key": key, "shape": list(tensor.shape)}
        for key, tensor in model.policy.state_dict().items()
    ]
    report: dict[str, Any] = {
        "load_path_used": load_path_used,
        "path_a_exception": path_a_exception,
        "stb3rl_module_file": str(Path(stb3rl_module.__file__).resolve()),
        "stb3rl_source_lines": "step5/STB3RL.py:186-198",
        "stb3rl_source_blob": _git_value(root, "HEAD:step5/STB3RL.py"),
        "total_parameters": total_parameters,
        "state_dict_keys_and_shapes": state_dict_keys_and_shapes,
        "strict_state_dict_verification": strict_report,
        "observation_space": str(observation_space),
        "action_space": str(action_space),
        "checkpoint_sb3_version": checkpoint_sb3_version,
        "checkpoint_system_info": checkpoint_system_info,
        "model_seed_from_checkpoint": checkpoint_model_seed,
        "fixed_input": fixed_probe["input"],
        "fixed_input_logits": fixed_probe["logits"],
        "fixed_input_value": fixed_probe["value"],
        "fixed_input_deterministic_action": fixed_probe["deterministic_action"],
        "fixed_input_tolerance": FORWARD_ATOL,
        "forward_probes": forward_probes,
        "git_commit": _git_value(root, "HEAD"),
    }
    return model, report
