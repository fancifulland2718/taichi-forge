"""Control-flow derivatives must keep boolean history and respect the selected arm."""

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


@pytest.mark.parametrize("flatten,advanced", [(False, False), (True, False), (True, True)])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_inactive_singular_derivatives(flatten, advanced, monkeypatch):
    ti.cfg.flatten_if = flatten
    ti.cfg.advanced_optimization = advanced
    monkeypatch.setenv("TI_VULKAN_VALIDATE_SPIRV", "1")
    data = np.array([-4, -0.25, 0, 0.25, 1, 4], np.float32)
    x = ti.field(ti.f32, shape=len(data), needs_grad=True, needs_dual=True)
    y = ti.field(ti.f32, shape=len(data), needs_grad=True, needs_dual=True)

    @ti.kernel
    def evaluate(kind: ti.template()):
        for i in x:
            v = x[i]
            value = 2 * v
            if v > 0:
                if ti.static(kind == 0):
                    value = ti.sqrt(v)
                elif ti.static(kind == 1):
                    value = ti.log(v)
                else:
                    value = 1 / v
            y[i] = value

    x.from_numpy(data)
    positive = data[data > 0]
    derivatives = (0.5 / np.sqrt(positive), 1 / positive, -1 / (positive * positive))
    for kind, derivative in enumerate(derivatives):
        expected = np.full_like(data, 2)
        expected[data > 0] = derivative
        with ti.ad.FwdMode(loss=y, param=x, seed=[1.0] * len(data)):
            evaluate(kind)
        np.testing.assert_allclose(y.dual.to_numpy(), expected, rtol=1e-6)
        x.grad.fill(0)
        y.grad.fill(1)
        evaluate.grad(kind)
        np.testing.assert_allclose(x.grad.to_numpy(), expected, rtol=1e-6)


@test_utils.test(arch=ti.vulkan, fast_math=False, offline_cache=False)
def test_reverse_branch_boolean_history(monkeypatch):
    # Force multiple invocations to save different predicates on their AD stacks.
    monkeypatch.setenv("TI_VULKAN_VALIDATE_SPIRV", "1")
    x = ti.field(ti.f32, shape=3, needs_grad=True)
    y = ti.field(ti.f32, shape=3, needs_grad=True)

    @ti.kernel
    def piecewise(n: ti.i32):
        for i in x:
            v = x[i]
            for j in range(n):
                if v > j:
                    v = v * 2
                else:
                    v = v - 1
            y[i] = v

    x.from_numpy(np.array([-1, 0.25, 2], np.float32))
    y.grad.fill(1)
    piecewise.grad(3)
    np.testing.assert_array_equal(x.grad.to_numpy(), [1, 2, 8])
