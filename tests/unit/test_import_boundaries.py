"""AST import boundary tests enforcing AGPL-3.0, headless, and GPU/NVML isolation."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCAN_DIRS = ("src", "tests", "eval", "ops")

FORBIDDEN_ROOT_MODULES = frozenset({"ultralytics"})
HEAVY_ML_MODULES = frozenset(
    {
        "torch",
        "torchvision",
        "tensorrt",
        "transformers",
        "accelerate",
        "bitsandbytes",
        "sam2",
        "PIL",
        "huggingface_hub",
        "safetensors",
        "sentencepiece",
    }
)
ML_ALLOWED_FILES = frozenset(
    {
        "src/ov_analytics/adapters/edge_grounder.py",
        "src/ov_analytics/adapters/grounding_dino.py",
        "src/ov_analytics/adapters/omdet_support.py",
        "src/ov_analytics/adapters/omdet_trt.py",
        "src/ov_analytics/adapters/owlv2.py",
        "src/ov_analytics/adapters/sam2_tracker.py",
        "src/ov_analytics/adapters/siglip2.py",
        "src/ov_analytics/adapters/smolvlm2.py",
    }
)
# NVML pynvml is fully delegated to cv-edge-sdk.runtime.nvml_probe.
NVML_ALLOWED_FILES: frozenset[str] = frozenset()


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


def _build_parent_map(tree: ast.AST) -> dict[int, ast.AST]:
    parents: dict[int, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[id(child)] = parent
    return parents


def _inside_function_def(node: ast.AST, parents: dict[int, ast.AST]) -> bool:
    cur: ast.AST | None = node
    while cur is not None:
        cur = parents.get(id(cur))
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return True
    return False


def _check_file(path: Path) -> list[str]:
    rel = path.relative_to(ROOT).as_posix()
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
    parents = _build_parent_map(tree)
    violations: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".", 1)[0]
                if root_pkg in FORBIDDEN_ROOT_MODULES:
                    violations.append(f"{rel}:{node.lineno} forbidden import {alias.name}")
                if root_pkg in HEAVY_ML_MODULES:
                    if rel not in ML_ALLOWED_FILES:
                        violations.append(f"{rel}:{node.lineno} isolated ML import {alias.name}")
                    elif not _inside_function_def(node, parents):
                        violations.append(
                            f"{rel}:{node.lineno} module-scope ML import {alias.name} is forbidden"
                        )
                if root_pkg == "pynvml":
                    if rel not in NVML_ALLOWED_FILES:
                        violations.append(f"{rel}:{node.lineno} pynvml outside nvml_probe.py")
                    elif not _inside_function_def(node, parents):
                        violations.append(
                            f"{rel}:{node.lineno} module-scope import pynvml is forbidden"
                        )

        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root_pkg = mod.split(".", 1)[0]
            if root_pkg in FORBIDDEN_ROOT_MODULES:
                violations.append(f"{rel}:{node.lineno} forbidden from-import {mod}")
            if root_pkg in HEAVY_ML_MODULES:
                if rel not in ML_ALLOWED_FILES:
                    violations.append(f"{rel}:{node.lineno} isolated ML from-import {mod}")
                elif not _inside_function_def(node, parents):
                    violations.append(
                        f"{rel}:{node.lineno} module-scope ML from-import {mod} is forbidden"
                    )
            if root_pkg == "pynvml":
                if rel not in NVML_ALLOWED_FILES:
                    violations.append(f"{rel}:{node.lineno} pynvml outside nvml_probe.py")
                elif not _inside_function_def(node, parents):
                    violations.append(
                        f"{rel}:{node.lineno} module-scope from pynvml import is forbidden"
                    )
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
    """Enforce zero AGPL/GUI leaks and strict lazy ML/NVML isolation across the repository."""
    all_violations: list[str] = []
    for py_file in _iter_python_files():
        all_violations.extend(_check_file(py_file))
    assert not all_violations, "Import boundary violations:\n" + "\n".join(all_violations)
