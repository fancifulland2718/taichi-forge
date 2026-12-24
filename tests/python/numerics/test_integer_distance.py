import math

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


@pytest.mark.parametrize("name", ["i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64"])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_integer_distances_and_norms(name):
    bits = int(name[1:])
    if ti.cfg.arch == ti.vulkan and bits != 32:
        caps = ti.lang.impl.get_runtime().prog.get_device_caps()
        if not caps.get(f"spirv_has_int{bits}") or (bits < 32 and not caps.get(f"spirv_has_int{bits}_storage")):
            pytest.skip(f"Vulkan requires {bits}-bit integers")

    dtype = getattr(ti, name)
    host = np.dtype(name[0] + str(bits // 8))
    low, high = int(np.iinfo(host).min), int(np.iinfo(host).max)
    values = [(3, 4, 4, 3), (high, high - 1, high - 1, high), (low, high, high, low)]
    values += [(0, v, 0, 0) for v in (100, 256, 46341, 65536) if v <= high]

    @ti.kernel
    def distances(src: ti.types.ndarray(dtype, 2), output: ti.types.ndarray(ti.f32, 2)):
        for i in range(src.shape[0]):
            a = ti.Vector([src[i, 0], src[i, 1]])
            b = ti.Vector([src[i, 2], src[i, 3]])
            output[i, 0] = ti.math.distance(a, b)
            output[i, 1] = ti.math.distance(b, a)
            output[i, 2] = ti.math.length(a)
            output[i, 3] = a.norm_inv()

    out = np.empty((len(values), 4), np.float32)
    distances(np.array(values, host), out)
    # Form the differences before converting large adjacent coordinates to float.
    reference = []
    for x, y, u, v in values:
        d = math.hypot(x - u, y - v)
        length = math.hypot(x, y)
        reference.append([d, d, length, 1 / length])
    np.testing.assert_allclose(out, reference, rtol=2e-6)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_component_integer_math_uses_static_type_predicates():
    from tests.python.aot.components.test_aot_component_dense import _DenseModel, _environment

    @ti.data_oriented
    class Model(_DenseModel):
        @ti.kernel
        def step(self, coord: ti.u32):
            a = ti.Vector([coord, ti.u32(0)])
            b = ti.Vector([coord + ti.u32(3), ti.u32(4)])
            weight = ti.math.smoothstep(ti.u32(2), ti.u32(4), coord)
            v = ti.Matrix([[2, 0], [0, 1]]) @ ti.Vector([3, 4])
            self.v[0] = ti.Vector([ti.math.distance(a, b), weight, ti.f32(v[0])])
            self.v[1] = ti.Vector([a.norm(), a.norm_inv(), self.v[0].norm()])

    model, env = Model(3, 3), _environment()
    code = env.compile(model.step, 1)
    for coord, weight in ((1, 0), (3, 0.5)):
        code.run(env, model, coord)
        expected = np.array([5.0, weight, 6.0], np.float32)
        np.testing.assert_allclose(model.v.to_numpy()[:2], [expected, [coord, 1 / coord, np.linalg.norm(expected)]], rtol=2e-6)
