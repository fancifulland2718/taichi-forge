"""Conservative candidates for a bounded-error signed distance grid.

The caller owns the error estimate, mask, domain and fallback. The f32
arithmetic margin here is empirical. Never use these bounds for density.
"""

import sys

import numpy as np
import taichi_forge as ti


@ti.func
def classify(p, first, h, v: ti.template(), trusted: ti.template(), error, band, mode: ti.template()):
    """Return -1 inside, +1 outside or 0 for the caller's exact test.

    v and trusted have the same shape. error bounds every trusted sample,
    including its registration error. All data must describe one solid.
    """
    s = ti.geometry.grid_stencil(p, first, h, ti.math.ivec3(v.shape))
    result = 0
    same_shape = True
    for k in ti.static(range(3)):
        same_shape = same_shape and v.shape[k] == trusted.shape[k]
    if s.covered and same_shape and 0.0 <= error < ti.math.inf:
        scale = ti.abs(p).max() + ti.abs(first).max() + h.max()
        eps = 32.0 * 2.0**-23
        if ti.static(mode == "intersection"):
            lower, upper = -ti.math.inf, ti.math.inf
            for i, j, k in ti.static(ti.ndrange(2, 2, 2)):
                node = s.base + ti.math.ivec3(i, j, k)
                v0 = v[node]
                if trusted[node] != 0 and (ti.bit_cast(v0, ti.i32) & 0x7F800000) != 0x7F800000:
                    radius = (p - (first + ti.cast(node, ti.f32) * h)).norm()
                    width = radius + error + eps * (scale + ti.abs(v0) + error)
                    lower = ti.max(lower, v0 - width)
                    upper = ti.min(upper, v0 + width)
            if lower <= upper:
                if lower > 0.0:
                    result = 1
                elif upper < 0.0:
                    result = -1
        else:
            sample = ti.geometry.sample_grid(v, s, trusted)
            if sample.valid:
                decisive = ti.abs(sample.value) >= band and sample.value != 0.0
                if ti.static(mode == "variance"):
                    f = s.fraction
                    spread = ti.sqrt((h * h).dot(f * (1.0 - f)))
                    # Pay for reconstruction mismatch as well as the assumed
                    # corner error. The variance term uses all nonzero weights.
                    mismatch = (p - (first + (ti.cast(s.base, ti.f32) + f) * h)).norm()
                    width = spread + mismatch + error + eps * (scale + ti.abs(sample.value) + error)
                    decisive = ti.abs(sample.value) > width
                if decisive:
                    result = ti.select(sample.value < 0.0, -1, 1)
    return result


@ti.kernel
def prefilter(
    points: ti.types.ndarray(ti.math.vec3, 1),
    first: ti.math.vec3,
    h: ti.math.vec3,
    v: ti.types.ndarray(ti.f32, 3),
    trusted: ti.types.ndarray(ti.i32, 3),
    error: ti.f32,
    band: ti.f32,
    mode: ti.template(),
    decisions: ti.types.ndarray(ti.i32, 1),
):
    for i in range(points.shape[0]):
        decisions[i] = classify(points[i], first, h, v, trusted, error, band, mode)


@ti.kernel
def inspect_grid(
    v: ti.types.ndarray(ti.f32, 3), first: ti.math.vec3, h: ti.math.vec3, p: ti.math.vec3
) -> ti.types.vector(5, ti.f32):
    s = ti.geometry.grid_stencil(p, first, h, ti.math.ivec3(v.shape))
    r = ti.geometry.sample_grid(v, s, gradient=True)
    valid = r.valid and r.gradient_valid.min() == 1
    return ti.Vector([ti.cast(valid, ti.f32), r.value, r.gradient.x, r.gradient.y, r.gradient.z])


def example():
    # An analytic ball, with a caller-provided exact fallback.
    first = np.full(3, -1, np.float32)
    h = np.full(3, 1 / 16, np.float32)
    xyz = np.moveaxis(np.indices((33,) * 3), 0, -1) * h + first
    grid = (np.linalg.norm(xyz, axis=-1) - 0.62).astype("f")
    trusted = np.ones(grid.shape, np.int32)
    q = np.array([[0, 0, 0], [0.62, 0, 0], [0.8, 0.3, 0], [1.2, 0, 0]], np.float32)
    print("valid, value and physical gradient", inspect_grid(grid, first, h, [0.31, 0.1, 0.2]))
    result = np.empty(len(q), np.int32)
    prefilter(q, first, h, grid, trusted, 1e-7, 0.0, "intersection", result)
    fallback = result == 0
    result[fallback] = np.sign(np.linalg.norm(q[fallback].astype(float), axis=1) - 0.62)
    print("inside", result < 0, "fallback", fallback)


if __name__ == "__main__":
    arch = getattr(ti, sys.argv[1] if len(sys.argv) > 1 else "cpu")
    ti.init(arch=arch, offline_cache=False, enable_fallback=False)
    assert ti.cfg.arch == arch
    example()
