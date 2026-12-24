import math

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


@pytest.mark.parametrize("precision", ["f32", "f64"])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_bicgstab_warm_start_shadow(precision):
    b, x = [ti.field(getattr(ti, precision), shape=2) for _ in range(2)]

    @ti.kernel
    def identity(src: ti.template(), dst: ti.template()):
        for i in range(2):
            dst[i] = src[i]

    op = ti.linalg.FieldLinearOperator(identity)
    for first in (1, 0):
        b.from_numpy(np.array([first, 0], dtype="float" + precision[1:]))
        x.from_numpy(np.array([first, 1], dtype="float" + precision[1:]))
        assert ti.linalg.MatrixFreeBICGSTAB(op, b, x, tol=1e-6, maxiter=1)
        np.testing.assert_array_equal(x.to_numpy(), [first, 0])


@pytest.mark.parametrize("method", ["MatrixFreeCG", "MatrixFreeBICGSTAB"])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_field_solver_verifies_candidate(method):
    solve = getattr(ti.linalg, method)
    b, x, d, ax = [ti.field(ti.f32, shape=2) for _ in range(4)]

    @ti.kernel
    def diagonal(src: ti.template(), dst: ti.template()):
        for i in range(2):
            dst[i] = d[i] * src[i]

    calls = []

    def apply(src, dst):
        calls.append(src is x)
        diagonal(src, dst)

    op = ti.linalg.FieldLinearOperator(apply)
    b.fill(100)
    for j in (2, 11, 21):
        x.fill(0)
        d.from_numpy(np.array([1, j], np.float32))
        calls.clear()
        ok = solve(op, b, x, tol=1e-6, maxiter=15)
        assert calls[0] and calls[-1]
        diagonal(x, ax)
        error = math.hypot(*(100.0 - ax.to_numpy().astype(float)))
        assert ok == (error <= 1e-6)
        if method == "MatrixFreeCG" and j == 2:
            assert ok  # (100, 50) is representable.
        calls.clear()
        original = x.to_numpy()
        assert solve(op, b, x, tol=1e-6, maxiter=0) == ok
        assert calls == [True]
        np.testing.assert_array_equal(x.to_numpy(), original)


@pytest.mark.parametrize("precision", ["f32", "f64"])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_field_solver_residual_and_step_range(precision):
    if ti.cfg.arch == ti.vulkan and precision == "f64":
        if not ti.lang.impl.get_runtime().prog.get_device_caps().get("spirv_has_float64"):
            pytest.skip("Vulkan requires f64")
    t = getattr(ti, precision)
    fp = np.float32 if t == ti.f32 else np.float64
    tiny, large, scale = (-80, 70, -60) if t == ti.f32 else (-550, 520, -400)
    x, b = [ti.field(t, shape=2) for _ in range(2)]

    @ti.kernel
    def scaled(src: ti.template(), dst: ti.template(), s: t):
        for i in range(2):
            dst[i] = s * src[i]

    @ti.kernel
    def swap(src: ti.template(), dst: ti.template()):
        for i in range(2):
            dst[i] = src[1 - i]

    for solve in (ti.linalg.MatrixFreeCG, ti.linalg.MatrixFreeBICGSTAB):
        x.fill(0)
        factor = 1.0
        op = ti.linalg.FieldLinearOperator(lambda src, dst: scaled(src, dst, factor))
        for exponent in (tiny, large, np.finfo(fp).maxexp - 1):
            value = 2.0**exponent
            b.from_numpy(np.array([value, 0], fp))
            assert not solve(op, b, x, tol=value / 4, maxiter=0)
            assert solve(op, b, x, tol=value * 1.5, maxiter=0)
            np.testing.assert_array_equal(x.to_numpy(), [0, 0])

        factor = 2.0**scale
        b.from_numpy(np.array([factor, 0], fp))
        assert solve(op, b, x, tol=factor / 4, maxiter=5)
        np.testing.assert_array_equal(x.to_numpy(), [1, 0])

    b.from_numpy(np.array([1, 0], fp))
    x.fill(0)
    assert not ti.linalg.MatrixFreeBICGSTAB(ti.linalg.FieldLinearOperator(swap), b, x, maxiter=5)
    np.testing.assert_array_equal(x.to_numpy(), [0, 0])
