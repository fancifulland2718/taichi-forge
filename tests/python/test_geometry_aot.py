"""Public geometry functions in a frozen kernel with live lens and path inputs."""

import importlib
import sys

import numpy as np
import taichi_forge as ti

from tests import test_utils


@test_utils.test(arch=ti.x64, fast_math=False, offline_cache=False)
def test_geometry_package(tmp_path, monkeypatch):
    from taichi_forge_runtime.aot import load_package

    source = tmp_path / "src"
    source.mkdir()
    (source / "geometry_fixture.py").write_text(
        """
import taichi_forge as ti

@ti.kernel
def query(k: ti.math.vec4, lens: ti.types.vector(5, ti.f32), side: ti.i32) -> ti.math.vec4:
    q, J = ti.geometry.brown_conrady(ti.math.vec2(0.5, 0), k)
    p = ti.geometry.project_brown_conrady(
        ti.math.vec3(1, 0, 2), ti.math.vec2(200), ti.math.vec2(10), lens, 1.0)
    h = ti.geometry.cylinder_path(ti.math.vec3(2, 0, 0), ti.math.vec3(0, 2, 0), 1.0, side)
    result = ti.math.vec4(0)
    if p.valid and h.valid:
        result = ti.math.vec4(q.x, J[0, 0], p.pixel.x, h.length)
    return result
""", encoding="utf8")
    monkeypatch.syspath_prepend(str(source))
    monkeypatch.delitem(sys.modules, "geometry_fixture", raising=False)
    model = importlib.import_module("geometry_fixture")
    output = tmp_path / "package"
    ti.aot.export_package(model, output, arch=["x64"], source_root=source,
                          artifact_format="unified-bitcode-library", build_cache=None)
    with ti.aot.borrow_runtime() as runtime, load_package(runtime, output) as package:
        query = package.module("geometry_fixture").query
        for k1, k3, side, sweep in ((0., 0., 1, 11 * np.pi / 6), (0.2, -0.1, -1, 5 * np.pi / 6)):
            result = query([k1, 0, 0, 0], [0, 0, 0, 0, k3], side)
            expected = [0.5 + k1 / 8, 1 + 3 * k1 / 4, 110 + 100 * k3 / 64, 2 * np.sqrt(3) + sweep]
            np.testing.assert_allclose(result, expected, rtol=1e-6)
        np.testing.assert_array_equal(query([0] * 4, [0] * 5, 0), np.zeros(4))
