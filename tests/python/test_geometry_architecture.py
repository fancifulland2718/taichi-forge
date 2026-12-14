"""Dependency direction for the shared foundations, including deferred imports."""

import ast
from pathlib import Path

import taichi_forge as ti


def test_geometry_layers():
    root = Path(ti.geometry.__file__).parent
    allowed = {
        "_core": set(),
        "_queries": {"_core"},
        "_index": {"_core", "_queries"},
        "_material": {"_core", "_queries", "_index"},
        "_differential": {"_core"},
        "_processing": {"_core", "_queries"},
        "_paths": {"_core", "_queries", "_index", "_material"},
        "_mesh": {"_core", "_queries", "_index"},
        "_collision": {"_core", "_queries", "_index", "_processing", "_mesh"},
        "_terrain": {"_core", "_queries", "_collision"},
    }
    bad = []
    for package, lower in allowed.items():
        for path in (root / package).glob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf8"))):
                if isinstance(node, ast.ImportFrom):
                    target = node.module or ""
                    if node.level == 2:
                        target = "taichi_forge.geometry." + target
                    elif node.level:
                        continue
                    imports = (
                        [target]
                        if not target.endswith(".")
                        else [target + n.name for n in node.names]
                    )
                elif isinstance(node, ast.Import):
                    imports = [n.name for n in node.names]
                else:
                    continue
                for name in imports:
                    if name == "taichi_forge.geometry":
                        bad.append((str(path.relative_to(root)), node.lineno, name))
                    if name.startswith("taichi_forge.geometry."):
                        dest = name.split(".")[2]
                        if dest != package and dest not in lower:
                            bad.append((str(path.relative_to(root)), node.lineno, name))
    assert not bad
