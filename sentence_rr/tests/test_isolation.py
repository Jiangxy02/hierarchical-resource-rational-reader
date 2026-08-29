from __future__ import annotations

import ast
from pathlib import Path

from sentence_rr.configs.schema import load_config
from sentence_rr.envs.sentence_rr_env import Action, SentenceResourceRationalEnv


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PACKAGE_ROOT / "configs" / "mechanism_v1_ordinary.yaml"

# Build audit terms from pieces so this audit file does not make raw source scans
# report its own test constants as violations.
FORBIDDEN_IMPORT_TERMS = (
    "step" + "5",
    "word_" + "activation_v0218",
    "text_" + "comprehension_v0516",
    "text_" + "comprehension_v0523",
    "Supervisory" + "ControllerEnv",
    "SentenceLevel" + "ControllerEnv",
    "GeneralOculomotor" + "ControllerEnv",
    "OculomotorController" + "RLEnv",
    "STB" + "3RL",
)


def _production_python_files() -> list[Path]:
    files = []
    for path in PACKAGE_ROOT.rglob("*.py"):
        relative = path.relative_to(PACKAGE_ROOT)
        if "legacy" in relative.parts or "legacy" in path.stem:
            continue
        files.append(path)
    return sorted(files)


def _root_name(node: ast.AST) -> str | None:
    while isinstance(node, ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _subscript_mentions_belief(node: ast.AST) -> bool:
    if not isinstance(node, ast.Subscript):
        return False
    value = node.value
    while isinstance(value, ast.Attribute):
        if "belief" in value.attr.lower():
            return True
        value = value.value
    return isinstance(value, ast.Name) and "belief" in value.id.lower()


def test_new_mode_has_no_forbidden_imports() -> None:
    violations: list[str] = []
    for path in _production_python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            imported: list[str] = []
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.append(node.module or "")
            for module in imported:
                if any(term in module for term in FORBIDDEN_IMPORT_TERMS):
                    violations.append(f"{path}:{node.lineno}: {module}")
    assert not violations, "\n".join(violations)


def test_new_mode_uses_no_global_random_state_calls() -> None:
    violations: list[str] = []
    for path in _production_python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "random":
                        violations.append(f"{path}:{node.lineno}: import random")
            elif isinstance(node, ast.ImportFrom):
                if node.module == "numpy" and any(
                    alias.name == "random" for alias in node.names
                ):
                    violations.append(f"{path}:{node.lineno}: numpy random module")
            elif isinstance(node, ast.Attribute):
                root = _root_name(node)
                if root == "random":
                    violations.append(f"{path}:{node.lineno}: global random call")
                if (
                    root == "np"
                    and isinstance(node.value, ast.Attribute)
                    and node.value.attr == "random"
                ):
                    violations.append(f"{path}:{node.lineno}: numpy global random call")
    assert not violations, "\n".join(violations)


def test_new_mode_never_assigns_belief_certainty_directly() -> None:
    violations: list[str] = []
    for path in _production_python_files():
        if "tests" in path.relative_to(PACKAGE_ROOT).parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            targets: list[ast.AST] = []
            value: ast.AST | None = None
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = list(node.targets) if isinstance(node, ast.Assign) else [node.target]
                value = node.value
            if (
                value is not None
                and isinstance(value, ast.Constant)
                and isinstance(value.value, float)
                and value.value == float(1)
                and any(_subscript_mentions_belief(target) for target in targets)
            ):
                violations.append(f"{path}:{node.lineno}")
    assert not violations, "\n".join(violations)


def test_environment_exposes_exactly_one_four_action_policy_space() -> None:
    env = SentenceResourceRationalEnv(load_config(CONFIG_PATH))
    assert env.action_space.n == 4
    assert tuple(action.name for action in Action) == ("READ", "SKIP", "REGRESS", "STOP")
