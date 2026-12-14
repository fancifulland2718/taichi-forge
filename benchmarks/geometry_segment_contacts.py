"""One-shot integer device filter with a host decision for unsupported batches."""

import argparse
from math import prod
import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._index.box_index import _BoxIndex
from taichi_forge.geometry._queries.triangle import _integer_rays
from taichi_forge.examples.features.segment_contacts import (
    _prepare,
    _resolve,
    segment_contacts,
    CLEAR,
    TOUCH,
    BLOCKED,
    RECHECK,
)
from taichi_forge.examples.features.reference_visibility import visibility


def _shifts(x):
    # Smallest binary exponent in use along each axis, ignoring zero.
    m, e = np.frexp(np.abs(x.astype(np.float64)))
    bits = (m * 2**24).astype(np.int64)
    low = np.frexp(bits & -bits)[1] - 1
    shifts = np.where(bits != 0, 24 - e - low, -512).max(axis=0)
    return np.where(shifts == -512, 0, shifts)


def _lattice(vertices, targets):
    """Scale each axis exactly, giving the target one extra common factor.

    Each determinant has at most one target-dependent row. Keeping the
    other two rows in vertex units avoids cubing the extra scale.
    """
    shift = _shifts(vertices)
    extra = max(0, int(max(_shifts(targets) - shift)))
    if extra > 60:
        return None
    v = np.ldexp(vertices.astype(np.float64), shift)
    q = np.ldexp(targets.astype(np.float64), shift)
    bounds = np.ceil(np.maximum(abs(v).max(0), abs(q).max(0)))
    lift = 1 << extra
    # Also bound intermediate pair products, even in a flat coordinate.
    if 6 * lift * prod(max(1, 2 * int(b)) for b in bounds) >= 2**63:
        return None
    return v.astype(np.int64), (q * lift).astype(np.int64), lift


i3 = ti.types.vector(3, ti.i64)


@ti.func
def sign(a, b, c):
    z = a.dot(b.cross(c))
    return ti.cast(z > 0, ti.i32) - ti.cast(z < 0, ti.i32)


@ti.func
def classify(o, q, a, b, c, lift):
    n0 = sign(b - a, c - a, o - a)
    n1 = sign(b - a, c - a, q - lift * a)
    code = CLEAR
    if n0 == 0 and n1 == 0:
        code = RECHECK
        # A box can overlap only at the excluded endpoint.
        lower, upper = ti.min(a, b, c), ti.max(a, b, c)
        if (((o == lower) & (q < lift * o)) | ((o == upper) & (q > lift * o))).any():
            code = CLEAR
    elif n0 != 0 and n0 != n1:
        x, y, z = a - o, b - o, c - o
        delta = q - lift * o
        r, s, t = sign(delta, x, y), sign(delta, y, z), sign(delta, z, x)
        if ti.min(r, s, t) >= 0 or ti.max(r, s, t) <= 0:
            code = BLOCKED
            if n1 == 0 or r == 0 or s == 0 or t == 0:
                code = TOUCH
    return code


@ti.kernel
def _run(
    index: ti.template(),
    vertices: ti.types.ndarray(ti.math.vec3, 1),
    faces: ti.types.ndarray(ti.math.ivec3, 1),
    vi: ti.types.ndarray(i3, 1),
    source: ti.types.ndarray(ti.i32, 1),
    targets: ti.types.ndarray(ti.math.vec3, 1),
    qi: ti.types.ndarray(i3, 1),
    lift: ti.i64,
    out: ti.types.ndarray(ti.i32, 1),
):
    for i in range(source.shape[0]):
        j = source[i]
        o, q = vertices[j], targets[i]
        lo, hi = ti.min(o, q), ti.max(o, q)
        code, cursor = CLEAR, 1
        while cursor:
            hit = index.next_overlap(cursor, lo, hi)
            cursor = hit.cursor
            if hit.row >= 0:
                f = faces[hit.source]
                code = ti.max(code, classify(vi[j], qi[i], vi[f.x], vi[f.y], vi[f.z], lift))
                if code == BLOCKED:
                    break
        if (o == q).all():
            code = TOUCH
        out[i] = code


def _upload(a):
    item = ti.i64 if a.dtype == np.int64 else ti.i32 if a.dtype == np.int32 else ti.f32
    x = ti.ndarray(item, len(a)) if a.ndim == 1 else ti.Vector.ndarray(3, item, len(a))
    x.from_numpy(np.ascontiguousarray(a))
    return x


def _build(v, t, s, q):
    v, t, s, q, lo, hi = _prepare(v, t, s, q)
    grid = _lattice(v, q)
    if grid is None or not _integer_rays():
        return None
    if max(len(v), len(t), len(s)) > np.iinfo(np.int32).max:
        raise ValueError("device indices require i32")
    vi, qi, lift = grid
    # Reverse box storage and change leaf order independently. The source
    # returned by next_overlap still indexes the logical triangle table.
    ids = np.arange(len(t), dtype="i")[::-1].copy()
    boxes = np.stack((lo, hi), axis=1)[ids].reshape(-1, 3)
    index = _BoxIndex(_upload(boxes), ids, order=np.roll(ids, 3))
    return (
        index,
        _upload(v),
        _upload(t.astype("i")),
        _upload(vi),
        _upload(s.astype("i")),
        _upload(q),
        _upload(qi),
        lift,
        ti.ndarray(ti.i32, len(q)),
    )


def compare(p, t, s, q):
    host = segment_contacts(p, t, s, q)
    expected = np.empty(len(q), np.int8)
    for i in np.unique(s):
        mask = s == i
        expected[mask] = visibility(p, t, i, q[mask])
    np.testing.assert_array_equal(host, expected)
    args = _build(p, t, s, q)
    if args is None:
        print("Host batch only, unsupported integer range or capability", len(q))
        return host
    _run(*args)
    raw = args[-1].to_numpy()
    pending = raw == RECHECK
    np.testing.assert_array_equal(raw[~pending], expected[~pending])
    result = _resolve(p, t, s, q, raw)
    np.testing.assert_array_equal(result, expected)
    print("device", len(q), "host rechecks", pending.sum(), "clear, touch, blocked", np.bincount(result, minlength=3))
    return result


def examples():
    d = ti.geometry.SurfaceData.box([1.0, 1.0, 1.0])
    p = d.positions.copy()
    p[:, 0] -= 1
    right = d.positions.copy()
    right[:, 0] = np.where(right[:, 0] < 0, 2.0**-28, 1.0)
    p = np.vstack([p, right])
    t = np.vstack([d.triangles, 8 + d.triangles])
    far = np.flatnonzero((p == [-2, -1, 1]).all(1))[0]
    near = np.flatnonzero((p == [0, -1, 1]).all(1))[0]
    q = np.array(
        [[-(2.0**-27), 0.25, 0.125], [2.0**-27, 0.25, 0.125], [0.75, 0.25, 0.125], [0.0, 0.2, 0.3]], np.float32
    )
    assert np.array_equal(q[0] - p[far], q[1] - p[far])
    result = compare(p, t, np.array([far, far, near, near]), q)
    assert result.tolist() == [CLEAR, BLOCKED, BLOCKED, TOUCH]
    # A connected concave surface with a much wider range of binary exponents.
    d = ti.geometry.SurfaceData.washer(0.5, 1.0, 0.125, segments=17)
    compare(d.positions, d.triangles, np.arange(4), q)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arch", choices=("cpu", "cuda", "vulkan"))
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    arch = getattr(ti, args.arch)
    ti.init(arch=arch, enable_fallback=False, offline_cache=False, fast_math=not args.strict)
    assert ti.cfg.arch == arch
    examples()
