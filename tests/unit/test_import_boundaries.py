"""AST import boundary tests enforcing AGPL-3.0, headless, and GPU/NVML isolation."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCAN_DIRS = ("src", "tests", "eval", "ops")

FORBIDDEN_ROOT_MODULES = frozenset({"ultralytics"})
HEAVY_ML_MODULES = frozenset(
    {"torch", "torchvision", "tensorrt", "transformers", "accelerate", "bitsandbytes", "sam2"}
)
NVML_ALLOWED_FILES = frozenset({"src/ov_analytics/runtime/nvml_probe.py"})


def _iter_python_files() -> list[Path]:
    files: list[Path] = []
    for rel_dir in SCAN_DIRS:
        base = ROOT / rel_dir
        if not base.exists():
            continue
        files.extend(sorted(base.rglob("*.py")))
    return files


def _const_str(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _check_file(path: Path) -> list[str]:
    rel = path.relative_to(ROOT).as_posix()
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
    violations: list[str] = []

    # Verify top-level imports in nvml_probe.py do not pull pynvml eagerly.
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                root_pkg = alias.name.split(".", 1)[0]
                if root_pkg == "pynvml":
                    violations.append(f"{rel}:{stmt.lineno} top-level import pynvml is forbidden")
        elif isinstance(stmt, ast.ImportFrom) and stmt.module:
            root_pkg = stmt.module.split(".", 1)[0]
            if root_pkg == "pynvml":
                violations.append(f"{rel}:{stmt.lineno} top-level from pynvml import is forbidden")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".", 1)[0]
                if root_pkg in FORBIDDEN_ROOT_MODULES:
                    violations.append(f"{rel}:{node.lineno} forbidden import {alias.name}")
                if root_pkg in HEAVY_ML_MODULES:
                    violations.append(f"{rel}:{node.lineno} isolated ML import {alias.name}")
                if root_pkg == "pynvml" and rel not in NVML_ALLOWED_FILES:
                    violations.append(f"{rel}:{node.lineno} pynvml outside nvml_probe.py")

        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root_pkg = mod.split(".", 1)[0]
            if root_pkg in FORBIDDEN_ROOT_MODULES:
                violations.append(f"{rel}:{node.lineno} forbidden from-import {mod}")
            if root_pkg in HEAVY_ML_MODULES:
                violations.append(f"{rel}:{node.lineno} isolated ML from-import {mod}")
            if root_pkg == "pynvml" and rel not in NVML_ALLOWED_FILES:
                violations.append(f"{rel}:{node.lineno} pynvml outside nvml_probe.py")
            if root_pkg == "cv2" and any(a.name == "imshow" for a in node.names):
                violations.append(f"{rel}:{node.lineno} cv2.imshow is banned")

        elif isinstance(node, ast.Attribute):
            if (
                node.attr == "imshow"
                and isinstance(node.value, ast.Name)
                and node.value.id == "cv2"
            ):
                violations.append(f"{rel}:{node.lineno} cv2.imshow attribute access is banned")

        elif isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Name)
                and node.func.id == "getattr"
                and len(node.args) >= 2
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id == "cv2"
                and _const_str(node.args[1]) == "imshow"
            ):
                violations.append(f"{rel}:{node.lineno} getattr(cv2, 'imshow') is banned")

            if isinstance(node.func, ast.Name) and node.func.id == "__import__" and node.args:
                target = _const_str(node.args[0])
                if target and target.split(".", 1)[0] in (
                    FORBIDDEN_ROOT_MODULES | HEAVY_ML_MODULES | {"pynvml"}
                ):
                    violations.append(f"{rel}:{node.lineno} dynamic __import__({target!r})")

            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "import_module"
                and node.args
            ):
                target = _const_str(node.args[0])
                if target and target.split(".", 1)[0] in (
                    FORBIDDEN_ROOT_MODULES | HEAVY_ML_MODULES | {"pynvml"}
                ):
                    violations.append(f"{rel}:{node.lineno} importlib.import_module({target!r})")

    return violations


def test_import_boundaries() -> None:
    """Enforce zero AGPL/GUI leaks and strict ML/NVML isolation across the repository."""
    all_violations: list[str] = []
    for py_file in _iter_python_files():
        all_violations.extend(_check_file(py_file))
    assert not all_violations, "Import boundary violations:\n" + "\n".join(all_violations)
