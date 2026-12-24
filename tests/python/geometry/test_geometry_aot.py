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


@test_utils.test(arch=ti.x64, fast_math=False, offline_cache=False)
def test_local_geometry_replay(tmp_path, monkeypatch):
    from taichi_forge_runtime.aot import load_package

    source = tmp_path / "src"
    source.mkdir()
    (source / "geometry_local.py").write_text(
        """
import taichi_forge as ti


@ti.kernel
def local(scale: ti.f32, rest: ti.f32) -> ti.types.vector(8, ti.f32):
    a = ti.math.vec3(0)
    b = ti.math.vec3(1, 0, 0)
    c = ti.math.vec3(0, 1, 0)
    d = ti.math.vec3(1, 0, 1)
    h = ti.geometry.hinge(a, b, c, d, rest)
    t = ti.geometry.dihedral_angle(c, a, b, d, rest)
    rate = ti.geometry.hinge_jvp(h, a, a, d - b, a)
    ga, gb, gc, gd = ti.geometry.hinge_vjp(h, 0., 0., 0., 1.)
    bend = ti.geometry.turning_angle(-b, a, b + scale * c)
    s = ti.geometry.principal_stretches(ti.Matrix.cols([b, scale * c]))
    return ti.Vector([h.relative, t.relative, rate.relative, gc.z,
                      bend.angle, bend.d0[1, 1], s.minimum, ti.cast(s.valid, ti.f32)])
""", encoding="utf8")
    monkeypatch.syspath_prepend(str(source))
    monkeypatch.delitem(sys.modules, "geometry_local", raising=False)
    model = importlib.import_module("geometry_local")
    output = tmp_path / "package"
    ti.aot.export_package(model, output, arch=["x64"], source_root=source,
                          artifact_format="unified-bitcode-library", build_cache=None)
    with ti.aot.borrow_runtime() as runtime, load_package(runtime, output) as package:
        query = package.module("geometry_local").local
        for scale, rest in ((0., 0.), (1e-4, 0.25), (-0.3, -0.5)):
            expected = [-np.pi / 2 - rest, np.pi / 2 - rest, -1, -1,
                        np.arctan(abs(scale)), -1, abs(scale), float(scale != 0)]
            np.testing.assert_allclose(query(scale, rest), expected, rtol=2e-6, atol=1e-9)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_turning_vector_replay(tmp_path, monkeypatch):
    import subprocess
    from pathlib import Path

    from taichi_forge_runtime.aot import load_package

    from tests.python.geometry.aot_curve_probe import check_turn

    source = tmp_path / "src"
    source.mkdir()
    (source / "curve_fixture.py").write_text(
        """
import taichi_forge as ti


@ti.kernel
def turn(left: ti.f32, x: ti.f32, y: ti.f32) -> ti.types.vector(8, ti.f32):
    o = ti.math.vec3(0.)
    e = ti.math.vec3(0., 1., 0.)
    first = ti.geometry.curve.segment(ti.math.vec3(-left, 0., 0.), o)
    second = ti.geometry.curve.segment(o, ti.math.vec3(x, y, 0.))
    h = ti.geometry.curve.turning_angle_from_tangents(
        first.tangent, second.tangent, first.length, second.length)
    r = ti.geometry.curve.turning_vector(h)
    j = ti.geometry.curve.turning_vector_jvp(r, o, o, e)
    a, b, c = ti.geometry.curve.turning_vector_vjp(r, e)
    return ti.Vector([h.angle, r.value.x, r.value.y, j.y, c.y,
                      ti.cast(r.valid, ti.f32), ti.cast(h.smooth, ti.f32), ti.cast(r.smooth, ti.f32)])
""", encoding="utf8")
    monkeypatch.syspath_prepend(str(source))
    monkeypatch.delitem(sys.modules, "curve_fixture", raising=False)
    model = importlib.import_module("curve_fixture")
    output = tmp_path / "package"
    arch = ti.cfg.arch.name
    options = (dict(arch=arch) if ti.cfg.arch == ti.vulkan else
               dict(arch=[arch], artifact_format="unified-bitcode-library"))
    ti.aot.export_package(model, output, source_root=source, build_cache=None, **options)
    with ti.aot.borrow_runtime() as runtime, load_package(runtime, output) as package:
        check_turn(package.module("curve_fixture").turn)
    probe = Path(__file__).with_name("aot_curve_probe.py")
    subprocess.run([sys.executable, str(probe), arch, str(output)], cwd=tmp_path, check=True)
