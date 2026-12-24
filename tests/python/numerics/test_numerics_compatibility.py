import ast
from pathlib import Path

import taichi_forge as ti
from taichi_forge import _funcs
from taichi_forge.math import mathimpl


def test_original_numerical_entry_points():
    for name in ("solve", "svd", "polar_decompose", "eig", "sym_eig"):
        impl = getattr(ti.linalg, name)
        assert impl is getattr(ti, name) is getattr(_funcs, name)
        assert impl.__module__.startswith("taichi_forge.linalg.")
    assert ti.linalg.small.solve is not ti.solve
    assert ti.randn is _funcs.randn is ti.math.randn
    for name in ("rot_by_axis", "rotation2d", "rotation3d", "rot_yaw_pitch_roll"):
        impl = getattr(ti.math.rotation, name)
        assert impl is getattr(ti.math, name) is getattr(mathimpl, name)
    tree = ast.parse(Path(_funcs.__file__).read_text(encoding="utf8"))
    assert not any(
        isinstance(n, (ast.FunctionDef, ast.ClassDef)) for n in ast.walk(tree)
    )
