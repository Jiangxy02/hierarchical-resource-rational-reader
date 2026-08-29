"""Executable source-tree acceptance greps from locked plan section 15."""

from __future__ import annotations

import ast
from hashlib import sha256
import json
from pathlib import Path

from gymnasium import spaces
import yaml

from sentence_rr.configs.schema import load_config
from sentence_rr.data.sentences import resolve_dataset_path
from sentence_rr.data.splits import resolve_manifest_path
from sentence_rr.envs.sentence_rr_env import Action, SentenceResourceRationalEnv


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PACKAGE_ROOT.parent
CONFIG_DIR = PACKAGE_ROOT / "configs"
NEW_MODE_CONFIGS = (
    "mechanism_v1_ordinary.yaml",
    "mechanism_v1_time_pressure.yaml",
    "mechanism_v1_smoke.yaml",
)

# Assemble audit needles so this test source is not itself a raw-grep hit.
STEP5_PREFIX = "step" + "5"
FORBIDDEN_HIERARCHICAL_TERMS = (
    "word_" + "activation_v0218",
    "text_" + "comprehension_v05",
    "Supervisory" + "ControllerEnv",
    "SentenceLevel" + "ControllerEnv",
    "GeneralOculomotor" + "ControllerEnv",
    "OculomotorController" + "RLEnv",
    "STB" + "3RL",
)
FORBIDDEN_ACTION_REWARD_TERMS = (
    "read_" + "bonus",
    "read " + "bonus",
    "skip_" + "penalty",
    "skip " + "penalty",
)


def _new_mode_source_files() -> list[Path]:
    """Return every production .py file, recursively, except legacy code.

    Tests are harness code rather than new-mode production source; in particular,
    ``test_legacy_checkpoint.py`` must import the legacy hierarchy to perform its
    compatibility test.  All other package directories are included recursively.
    """

    files: list[Path] = []
    for path in PACKAGE_ROOT.rglob("*.py"):
        relative = path.relative_to(PACKAGE_ROOT)
        if relative.parts[0] in {"legacy", "tests"}:
            continue
        files.append(path)
    return sorted(files)


def _parse(path: Path) -> ast.AST:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _dotted_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _dotted_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else None
    return None


def _imported_modules(tree: ast.AST) -> list[tuple[int, str]]:
    imported: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.append((node.lineno, node.module or ""))
    return imported


def _target_mentions_belief_subscript(node: ast.AST) -> bool:
    if not isinstance(node, ast.Subscript):
        return False
    dotted = _dotted_name(node.value)
    return dotted is not None and "belief" in dotted.lower()


def _is_numeric_one(node: ast.AST | None) -> bool:
    return bool(
        isinstance(node, ast.Constant)
        and not isinstance(node.value, bool)
        and isinstance(node.value, (int, float))
        and float(node.value) == 1.0
    )


def _file_line(path: Path, line: int, detail: str) -> str:
    return f"{path.relative_to(PACKAGE_ROOT)}:{line}: {detail}"


def test_new_mode_source_has_no_step5_import() -> None:
    violations: list[str] = []
    for path in _new_mode_source_files():
        for line, module in _imported_modules(_parse(path)):
            if module == STEP5_PREFIX or module.startswith(f"{STEP5_PREFIX}."):
                violations.append(_file_line(path, line, module))
    assert not violations, "\n".join(violations)


def test_new_mode_source_has_no_forbidden_hierarchical_symbols() -> None:
    violations: list[str] = []
    for path in _new_mode_source_files():
        source = path.read_text(encoding="utf-8")
        for term in FORBIDDEN_HIERARCHICAL_TERMS:
            if term in source:
                violations.append(f"{path.relative_to(PACKAGE_ROOT)}: {term}")
    assert not violations, "\n".join(violations)


def test_new_mode_source_has_no_direct_belief_certainty_assignment() -> None:
    violations: list[str] = []
    for path in _new_mode_source_files():
        for node in ast.walk(_parse(path)):
            if isinstance(node, ast.Assign):
                targets = node.targets
                value = node.value
            elif isinstance(node, ast.AnnAssign):
                targets = [node.target]
                value = node.value
            else:
                continue
            if _is_numeric_one(value) and any(
                _target_mentions_belief_subscript(target) for target in targets
            ):
                violations.append(_file_line(path, node.lineno, "belief[...] = 1.0"))
    assert not violations, "\n".join(violations)


def test_new_mode_source_has_no_global_rng_calls() -> None:
    violations: list[str] = []
    for path in _new_mode_source_files():
        for node in ast.walk(_parse(path)):
            if not isinstance(node, ast.Attribute):
                continue
            dotted = _dotted_name(node)
            if dotted is None:
                continue
            if dotted.startswith(("np.random.", "numpy.random.", "random.")):
                violations.append(_file_line(path, node.lineno, dotted))
    assert not violations, "\n".join(violations)


def test_action_space_is_discrete_four_and_training_uses_one_policy_class() -> None:
    env = SentenceResourceRationalEnv(
        load_config(CONFIG_DIR / "mechanism_v1_ordinary.yaml")
    )
    try:
        assert type(env.action_space) is spaces.Discrete
        assert env.action_space.n == 4
        assert int(env.action_space.start) == 0
        assert tuple(int(action) for action in Action) == (0, 1, 2, 3)
    finally:
        env.close()

    policy_specs: list[tuple[Path, int, str]] = []
    custom_policy_classes: list[tuple[Path, int, str]] = []
    for path in _new_mode_source_files():
        tree = _parse(path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and _dotted_name(node.func) == "PPO":
                if node.args and isinstance(node.args[0], ast.Constant):
                    policy_specs.append((path, node.lineno, str(node.args[0].value)))
            elif isinstance(node, ast.ClassDef):
                base_names = [_dotted_name(base) or "" for base in node.bases]
                if any(name.rsplit(".", 1)[-1].endswith("Policy") for name in base_names):
                    custom_policy_classes.append((path, node.lineno, node.name))

    observed = [spec for _, _, spec in policy_specs]
    assert observed == ["MlpPolicy"], policy_specs
    assert not custom_policy_classes, custom_policy_classes


def test_three_configs_reference_valid_split_manifest() -> None:
    """Validate all three config references and the manifest's three split lists."""

    checked_references: list[Path] = []
    for config_name in NEW_MODE_CONFIGS:
        config = load_config(CONFIG_DIR / config_name)
        manifest_path = resolve_manifest_path(config.data["split_manifest_path"])
        dataset_path = resolve_dataset_path(config.data["dataset_path"])
        assert manifest_path.is_file(), f"{config_name}: missing {manifest_path}"
        assert dataset_path.is_file(), f"{config_name}: missing {dataset_path}"

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert set(manifest["split_ids"]) == {"train", "validation", "test"}
        recorded_dataset = resolve_dataset_path(manifest["dataset_path"])
        assert recorded_dataset.resolve() == dataset_path.resolve()
        assert manifest["dataset_sha256"] == sha256(dataset_path.read_bytes()).hexdigest()
        checked_references.append(manifest_path)

    assert len(checked_references) == 3


def test_v2_reward_has_no_read_bonus_or_skip_penalty_special_case() -> None:
    violations: list[str] = []
    for path in _new_mode_source_files():
        source = path.read_text(encoding="utf-8").lower()
        for term in FORBIDDEN_ACTION_REWARD_TERMS:
            if term in source:
                violations.append(f"{path.relative_to(PACKAGE_ROOT)}: {term}")

    reward_path = PACKAGE_ROOT / "envs" / "reward.py"
    reward_tree = _parse(reward_path)
    step_reward_nodes = [
        node
        for node in ast.walk(reward_tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "step_reward"
    ]
    assert len(step_reward_nodes) == 1
    for node in ast.walk(step_reward_nodes[0]):
        if isinstance(node, (ast.If, ast.IfExp)):
            selector = node.test
        elif isinstance(node, ast.Match):
            selector = node.subject
        else:
            continue
        selector_names = {
            child.id for child in ast.walk(selector) if isinstance(child, ast.Name)
        }
        if selector_names & {"action", "code", "action_name"}:
            violations.append(
                _file_line(
                    reward_path,
                    node.lineno,
                    f"action-specific reward branch: {ast.unparse(selector)}",
                )
            )
    assert not violations, "\n".join(violations)


def test_frontier_coverage_is_absent_from_reward_calculation_paths() -> None:
    needle = "frontier_" + "coverage"
    reward_paths = (
        PACKAGE_ROOT / "envs" / "reward.py",
        PACKAGE_ROOT / "evaluation" / "exact_solver.py",
    )
    violations = [
        str(path.relative_to(PACKAGE_ROOT))
        for path in reward_paths
        if needle in path.read_text(encoding="utf-8")
    ]

    env_path = PACKAGE_ROOT / "envs" / "sentence_rr_env.py"
    env_tree = _parse(env_path)
    step_nodes = [
        node
        for node in ast.walk(env_tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "step"
    ]
    assert len(step_nodes) == 1
    step_source = ast.get_source_segment(
        env_path.read_text(encoding="utf-8"), step_nodes[0]
    )
    assert step_source is not None
    if needle in step_source:
        violations.append(_file_line(env_path, step_nodes[0].lineno, needle))

    reward_calls = [
        node
        for node in ast.walk(step_nodes[0])
        if isinstance(node, ast.Call)
        and (_dotted_name(node.func) or "").rsplit(".", 1)[-1]
        in {"step_reward", "terminal_reward"}
    ]
    assert len(reward_calls) == 2
    for call in reward_calls:
        if needle in ast.unparse(call):
            violations.append(_file_line(env_path, call.lineno, ast.unparse(call)))
    assert not violations, "\n".join(violations)


def test_all_source_configs_explicitly_declare_environment_semantics() -> None:
    expected = {
        "mechanism_v1_ordinary.yaml": "v1",
        "mechanism_v1_time_pressure.yaml": "v1",
        "mechanism_v1_smoke.yaml": "v1",
        "ideal_accuracy_sanity.yaml": "v2_ideal",
        "ideal_rational_reader.yaml": "v2_ideal",
    }
    for filename, semantics in expected.items():
        path = CONFIG_DIR / filename
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert "environment_semantics_version" in raw, filename
        assert raw["environment_semantics_version"] == semantics, filename


def test_three_ideal_seed_configs_explicitly_declare_environment_semantics() -> None:
    for seed in (42, 43, 44):
        path = (
            REPOSITORY_ROOT
            / "artifacts"
            / "ideal_reference"
            / f"seed_{seed}"
            / "ideal_accuracy"
            / "resolved_config.yaml"
        )
        assert path.is_file(), f"missing trained ideal config: {path}"
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert "environment_semantics_version" in raw, path
        assert raw["environment_semantics_version"] == "v2_ideal", path
        assert raw["training"]["seed"] == seed, path
