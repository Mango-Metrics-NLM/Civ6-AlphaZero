"""The SDK stays outside the product (charter carve-out CO-1).

It may use ``alpha_zero`` through its adapter, but no training, evaluation or
deployment code may depend on it.
"""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SDK_PACKAGE = REPO_ROOT / "alpha_zero" / "strategic"
SDK_IMPORTS = ("src", "alpha_zero.strategic")


def _imports(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = "." * node.level + (node.module or "")
            names.add(module)
            names.update(f"{module}.{alias.name}" for alias in node.names)
    return names


def _uses_sdk(path: Path) -> bool:
    return any(
        name == sdk or name.startswith(f"{sdk}.") for name in _imports(path) for sdk in SDK_IMPORTS
    )


def test_the_product_does_not_import_the_sdk() -> None:
    files = [
        path
        for folder in ("alpha_zero", "scripts", "infra")
        for path in (REPO_ROOT / folder).rglob("*.py")
        if SDK_PACKAGE not in path.parents
    ]
    assert len(files) > 200
    assert [str(p.relative_to(REPO_ROOT)) for p in files if _uses_sdk(p)] == []


def test_the_check_sees_an_sdk_import(tmp_path: Path) -> None:
    planted = tmp_path / "planted.py"
    planted.write_text("from alpha_zero import strategic\n", encoding="utf-8")
    assert _uses_sdk(planted)
