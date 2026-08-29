"""Run SB3's checker plus locked dtype, bound, seed, and action-space checks."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import traceback
import warnings

from gymnasium import spaces
import numpy as np
from stable_baselines3.common.env_checker import check_env as sb3_check_env

from sentence_rr.configs.schema import load_config, save_resolved_config
from sentence_rr.envs.sentence_rr_env import Action, SentenceResourceRationalEnv


def _observation_record(label: str, observation: np.ndarray) -> dict[str, object]:
    is_array = isinstance(observation, np.ndarray)
    dtype_ok = is_array and observation.dtype == np.dtype(np.float32)
    finite = is_array and bool(np.all(np.isfinite(observation)))
    in_bounds = is_array and bool(
        np.all(observation >= 0.0) and np.all(observation <= 1.0)
    )
    return {
        "label": label,
        "dtype": str(observation.dtype) if is_array else type(observation).__name__,
        "shape": list(observation.shape) if is_array else None,
        "minimum": float(np.min(observation)) if is_array else None,
        "maximum": float(np.max(observation)) if is_array else None,
        "dtype_is_strict_float32": bool(dtype_ok),
        "all_finite": bool(finite),
        "all_dimensions_in_closed_unit_interval": bool(in_bounds),
        "passed": bool(dtype_ok and finite and in_bounds),
    }


def run_check(config_path: Path) -> tuple[object, dict[str, object]]:
    """Return the resolved config and a complete checker report."""

    cfg = load_config(config_path)
    env = SentenceResourceRationalEnv(cfg, split="train")
    caught_warnings: list[dict[str, object]] = []
    checker_error: dict[str, str] | None = None
    try:
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            try:
                sb3_check_env(env, warn=True)
            except BaseException as exc:
                checker_error = {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                }
            for item in captured:
                caught_warnings.append(
                    {
                        "category": item.category.__name__,
                        "message": str(item.message),
                        "formatted": warnings.formatwarning(
                            str(item.message),
                            item.category,
                            item.filename,
                            item.lineno,
                            line=item.line,
                        ).rstrip(),
                    }
                )

        reproducibility_seed = cfg.training.seed
        first_obs, first_info = env.reset(seed=reproducibility_seed)
        second_obs, second_info = env.reset(seed=reproducibility_seed)
        reset_reproducible = bool(
            np.array_equal(first_obs, second_obs) and first_info == second_info
        )

        observation_records = [_observation_record("reset", second_obs)]
        observation, _ = env.reset(seed=reproducibility_seed)
        for action in (Action.READ, Action.SKIP, Action.REGRESS, Action.STOP):
            observation, _, terminated, truncated, _ = env.step(action)
            observation_records.append(
                _observation_record(f"step_{action.name}", observation)
            )
            if terminated or truncated:
                break

        action_space_exact = bool(
            type(env.action_space) is spaces.Discrete
            and env.action_space.n == 4
            and int(env.action_space.start) == 0
        )
        observation_checks_passed = all(
            bool(record["passed"]) for record in observation_records
        )
        passed = bool(
            checker_error is None
            and observation_checks_passed
            and reset_reproducible
            and action_space_exact
        )
        report: dict[str, object] = {
            "config_path": str(config_path.resolve()),
            "passed": passed,
            "sb3_check_env": {
                "passed": checker_error is None,
                "warn": True,
                "error": checker_error,
            },
            "warnings": caught_warnings,
            "warning_count": len(caught_warnings),
            "checks": {
                "observations": {
                    "passed": observation_checks_passed,
                    "records": observation_records,
                },
                "reset_seed_reproducibility": {
                    "passed": reset_reproducible,
                    "seed": reproducibility_seed,
                    "criterion": (
                        "Two reset(seed=k) calls return bitwise-equal observations "
                        "and equal info dictionaries."
                    ),
                    "first_observation": first_obs.tolist(),
                    "second_observation": second_obs.tolist(),
                    "first_info": deepcopy(first_info),
                    "second_info": deepcopy(second_info),
                },
                "action_space": {
                    "passed": action_space_exact,
                    "observed": repr(env.action_space),
                    "expected": "Discrete(4, start=0)",
                },
            },
        }
        return cfg, report
    finally:
        env.close()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    cfg, report = run_check(args.config)
    out_dir = args.out or Path("artifacts") / "check_env" / args.config.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    save_resolved_config(cfg, out_dir / "resolved_config.yaml")
    (out_dir / "check_env_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print(f"config: {args.config}")
    print(f"output: {out_dir.resolve()}")
    print(f"SB3 check_env warnings: {report['warning_count']}")
    for item in report["warnings"]:
        print(item["formatted"])
    print(f"overall_passed: {str(report['passed']).lower()}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
