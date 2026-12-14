"""Isolated CUDA lowering probe. Run as a subprocess. This may abort LLVM."""

import sys

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._queries.triangle import _ray_dispatch as _geo_ray_dispatch
from taichi_forge.geometry._queries.triangle import _ray_policy as _geo_ray_policy

ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
distinct = "--distinct" in sys.argv
policy = _geo_ray_policy("mixed")


@ti.kernel
def count(x: ti.types.ndarray(ti.math.vec3, 1), out: ti.types.ndarray(ti.i32, 1)):
    for j in range(out.shape[0]):
        risk, integer = False, False
        if ti.static(distinct):
            _ok, _t, _w, _front, risk, integer = _geo_ray_dispatch(
                x[3], x[4], x[0], x[1], x[2], 0.0, 1.0, policy
            )
        else:
            _, _, _, _, risk, integer = _geo_ray_dispatch(x[3], x[4], x[0], x[1], x[2], 0.0, 1.0, policy)
        out[j] = ti.cast(risk, ti.i32) + ti.cast(integer, ti.i32)


x = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.25, 0.25, 1.0], [0.0, 0.0, -1.0]], np.float32)
out = np.zeros(1, np.int32)
count(x, out)
assert out[0] == 2
