import ast
import subprocess
import sys
from pathlib import Path

import taichi_forge as ti


def test_geometry_benchmark_entry_points_import():
    # Resolve the repository's module entry points without initializing a device.
    subprocess.run(
        [sys.executable, "-c", "from benchmarks import geometry_hinge, geometry_tri3, geometry_turn"],
        cwd=Path(__file__).resolve().parents[3],
        check=True,
    )


def test_experimental_import_is_lazy():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import taichi_forge as ti

assert ti.geometry.Mesh is ti.Mesh
assert 'experimental' in dir(ti.geometry)
from taichi_forge.geometry import (
    interpolate, scatter_add, perspective, perspective_jvp, perspective_vjp, segment_box_interval,
    brown_conrady, project_brown_conrady, cylinder_path,
    curve, dihedral_angle, hinge, hinge_jvp, hinge_vjp, principal_stretches, turning_angle,
)
assert curve is ti.geometry.curve
assert curve.turning_angle is turning_angle
assert curve.dihedral_angle is dihedral_angle
assert 'taichi_forge.geometry._differential.camera' not in sys.modules
assert 'taichi_forge.geometry._material.world_surface' not in sys.modules
assert 'taichi_forge.geometry.experimental' not in sys.modules
assert 'taichi_forge.geometry._collision.compound' not in sys.modules
namespace = ti.geometry.experimental
from taichi_forge.geometry import experimental
assert namespace is experimental
assert 'taichi_forge.geometry._collision.compound' not in sys.modules
""",
        ],
        check=True,
    )


def test_first_geometry_lookup_inside_kernel(tmp_path):
    # Earlier host queries in the same process would mask a lazy import failure.
    script = tmp_path / "first_lookup.py"
    script.write_text(
        """
import sys

import taichi_forge as ti

ti.init(arch=ti.cpu, offline_cache=False, enable_fallback=False)


@ti.kernel
def key(x: ti.i32) -> ti.u32:
    return ti.geometry.morton30(ti.Vector([x, 1, 1]))


assert "taichi_forge.geometry._index.morton" not in sys.modules
assert key(2) == 14
assert ti.geometry.morton30_numpy([2, 1, 1]) == 14
""",
        encoding="utf8",
    )
    subprocess.run([sys.executable, str(script)], cwd=tmp_path, check=True)


def test_examples_use_geometry_entry_points():
    examples = Path(ti.__file__).parent / "examples"
    violations = []
    for name in (
        "linear_contact",
        "segment_contact",
        "material_history",
        "box_candidates",
    ):
        path = examples / "features" / f"{name}.py"
        for node in ast.walk(ast.parse(path.read_text(encoding="utf8"))):
            if isinstance(node, ast.ImportFrom):
                targets = [f"{node.module}.{n.name}" for n in node.names]
            elif isinstance(node, ast.Import):
                targets = [n.name for n in node.names]
            else:
                continue
            for name in targets:
                if name.startswith("taichi_forge.geometry.") and any(
                    part.startswith("_") for part in name.split(".")[2:]
                ):
                    violations.append(
                        (str(path.relative_to(examples)), node.lineno, name)
                    )
    assert not violations
