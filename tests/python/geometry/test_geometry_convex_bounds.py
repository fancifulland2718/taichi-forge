"""Unordered local convex hulls at two explicit poses, without Compound storage."""

import itertools
import os

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.geometry._core.capabilities import has_f64, has_i64
from taichi_forge.geometry.experimental import convex_distance_bounds

from tests import test_utils

_ARCHS = [ti.cpu, ti.cuda, ti.vulkan]
_I3 = ti.types.vector(3, ti.i32)


def _kernel(dtype):
    @ti.kernel
    def pair(
        x: ti.types.ndarray(ti.types.vector(3, dtype), 1),
        y: ti.types.ndarray(ti.types.vector(3, dtype), 1),
        spans: ti.types.ndarray(_I3, 2),
        pose: ti.types.ndarray(ti.f64, 3),
        limits: ti.types.ndarray(ti.f64, 2),
        out: ti.types.ndarray(ti.f64, 2),
    ):
        for i in range(out.shape[0]):
            ra = ti.Matrix([[pose[i, 0, 3 * j + k] for k in ti.static(range(3))] for j in ti.static(range(3))])
            rb = ti.Matrix([[pose[i, 1, 3 * j + k] for k in ti.static(range(3))] for j in ti.static(range(3))])
            ca = ti.Vector([pose[i, 0, 9 + k] for k in ti.static(range(3))])
            cb = ti.Vector([pose[i, 1, 9 + k] for k in ti.static(range(3))])
            state, lo, hi, axis, a, b, ia, ib, w, calls, reason, error = convex_distance_bounds(
                x, y, spans[i, 0], spans[i, 1], ca, ra, cb, rb,
                limits[i, 0], limits[i, 1], ti.cast(limits[i, 2], ti.i32),
            )
            out[i, 0], out[i, 1], out[i, 2] = state, lo, hi
            out[i, 3], out[i, 4], out[i, 5] = calls, reason, error
            for k in ti.static(range(3)):
                out[i, 6 + k], out[i, 9 + k], out[i, 12 + k] = axis[k], a[k], b[k]
            for k in ti.static(range(4)):
                out[i, 15 + k], out[i, 19 + k], out[i, 23 + k] = ia[k], ib[k], w[k]

    return pair


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _reference(a, b, edges, faces):
    # Exhaustively project onto vertices, segments and triangles of the
    # Minkowski cloud. An exterior closest point lies in a boundary face
    # of dimension <= 2, and its plane must support every cloud vertex.
    v = (a[:, None, :] - b[None, :, :]).reshape(-1, 3)
    p, q = v[edges].transpose(1, 0, 2)
    e = q - p
    seg = p + np.clip(-_dot(p, e) / _dot(e, e), 0., 1.)[:, None] * e
    p, q, r = v[faces].transpose(1, 0, 2)
    e, f = q - p, r - p
    n = np.cross(e, f)
    den = _dot(n, n)
    u, t = _dot(np.cross(-p, f), n), _dot(np.cross(e, -p), n)
    inside = (den > 0.) & (u >= 0.) & (t >= 0.) & (u + t <= den)
    tri = n[inside] * (_dot(p, n)[inside] / den[inside])[:, None]
    points = np.concatenate((v, seg, tri))
    z = points[_dot(points, points).argmin()]
    return 0. if (v @ z).min() < 0. else np.linalg.norm(z)


def _random_inputs(dtype, n=48):
    rng = np.random.default_rng(20261220)
    spans = np.tile(np.array([[1, 5, 2], [2, 6, 3]], "i"), (n, 1, 1))
    buffers = []
    for s in range(2):
        offset, count, stride = spans[0, s]
        buf = np.full((n * count * stride, 3), np.nan, dtype=dtype)
        buf[offset::stride] = rng.normal(size=(n * count, 3))
        spans[:, s, 0] += np.arange(n, dtype="i") * count * stride
        buffers.append(buf)
    pose = np.zeros((n, 2, 12))
    for row in pose:
        for side in row:
            rot = np.linalg.qr(rng.normal(size=(3, 3)))[0]
            side[:9] = rot.ravel()
            side[9:] = rng.uniform(-1., 1., 3)
    pose[::2, 1, 9] += 3.5
    return buffers[0], buffers[1], spans, pose, np.tile([.25, 1.e-8, 48], (n, 1))


def _verify(x, y, spans, pose, limits, result):
    edges, faces = (np.asarray(list(itertools.combinations(range(30), k))) for k in (2, 3))
    for i, out in enumerate(result):
        state, lo, hi, calls, _, error = out[:6]
        axis, weights = out[6:9], out[23:27]
        assert weights.min() >= 0 and weights.sum() == 1.
        active = weights > 0.
        world = []
        for j, buf in enumerate((x, y)):
            start, count, stride = spans[i, j]
            local = buf[start + stride * np.arange(count)].astype(float)
            r = pose[i, j]
            points = local @ r[:9].reshape(3, 3).T + r[9:]
            world.append(points)
            ids = out[15 + 4 * j : 19 + 4 * j].astype(int)
            assert (ids[~active] == -1).all() and ((0 <= ids[active]) & (ids[active] < count)).all()
            witness = weights[active] @ points[ids[active]]
            np.testing.assert_allclose(out[9 + 3 * j : 12 + 3 * j], witness, atol=2.e-14, rtol=0)
        distance = _reference(*world, edges, faces)
        assert 0. <= lo <= distance <= hi
        assert 1 <= calls <= limits[i, 2] and hi - lo <= limits[i, 1]
        assert state == int(distance <= limits[i, 0])
        assert np.linalg.norm(out[9:12] - out[12:15]) <= hi + error
        if lo > 0.:
            assert abs(np.linalg.norm(axis) - 1.) < 2.e-14
            assert (world[1] @ axis).min() - (world[0] @ axis).max() >= lo
        else:
            np.testing.assert_array_equal(axis, 0.)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@test_utils.test(arch=_ARCHS, fast_math=False, offline_cache=False)
def test_posed_hull_reference_swap_and_stride(dtype):
    if not has_f64():
        pytest.skip("requires native f64")
    x, y, spans, pose, limits = _random_inputs(dtype)
    run = _kernel(ti.f32 if dtype == np.float32 else ti.f64)
    out = np.empty((len(spans), 27))
    run(x, y, spans, pose, limits, out)
    _verify(x, y, spans, pose, limits, out)
    assert set(out[:, 0]) == {0, 1}
    rev = np.empty_like(out)
    run(y, x, spans[:, ::-1].copy(), pose[:, ::-1].copy(), limits, rev)
    np.testing.assert_array_equal(out[:, 0], rev[:, 0])
    np.testing.assert_allclose(out[:, 1:3], rev[:, 1:3], atol=2.e-13, rtol=0)
    np.testing.assert_allclose(out[:, 6:9], -rev[:, 6:9], atol=2.e-13, rtol=0)
    np.testing.assert_allclose(out[:, 9:12], rev[:, 12:15], atol=2.e-13, rtol=0)
    np.testing.assert_allclose(out[:, 12:15], rev[:, 9:12], atol=2.e-13, rtol=0)
    if dtype == np.float32:
        # Raw bits bypass host rounding. A flushed load must neither certify
        # contact for a positive gap nor certify separation for equal points.
        tiny = np.array([[7 << 20, 0, 0]], np.uint32).view(np.float32)
        gap = 7. * 2.0**-129
        spans = np.tile(np.array([[0, 1, 1], [0, 1, 1]], "i"), (2, 1, 1))
        pose = np.zeros((2, 2, 12))
        pose[:, :, :9] = np.eye(3).ravel()
        pose[1, 1, 9] = gap
        run(tiny, np.zeros_like(tiny), spans, pose, np.tile([1.e-39, 0., 8], (2, 1)), out[:2])
        assert (out[:2, 1] <= [gap, 0.]).all() and (out[:2, 2] >= [gap, 0.]).all()
        np.testing.assert_array_equal(out[:2, 0], -1)


@test_utils.test(arch=_ARCHS, fast_math=False, offline_cache=False)
def test_posed_hull_repeated_discarded_endpoint():
    if not has_f64():
        pytest.skip("requires native f64")
    # The second endpoint minimizes x, but its segment weight is below
    # the 2**-44 barycentric grid. Re-adding it would recreate the edge.
    x = np.array([[1., 0., 0.], [1. - 2.0**-46, 1., 0.]])
    spans = np.tile(np.array([[0, 2, 1], [0, 1, 1]], "i"), (4, 1, 1))
    pose = np.zeros((4, 2, 12))
    pose[:, :, :9] = np.eye(3).ravel()
    limits = np.array([[0., 0., 2], [0., 0., 128], [1., 0., 128], [2., 0., 128]])
    out = np.empty((4, 27))
    _kernel(ti.f64)(x, np.zeros((1, 3)), spans, pose, limits, out)
    np.testing.assert_array_equal(out[:, 0], [0, 0, -1, 1])
    np.testing.assert_array_equal(out[:, 3], [2, 3, 3, 3])
    np.testing.assert_array_equal(out[:, 4].astype(int) & 7, [4, 5, 5, 5])
    # The early exit preserves both bounds, the axis and the best witnesses.
    for cols in (slice(1, 3), slice(5, None)):
        np.testing.assert_array_equal(out[:, cols], np.tile(out[0, cols], (4, 1)))


@test_utils.test(arch=_ARCHS, fast_math=False, offline_cache=False)
def test_posed_hull_decisions_and_invalid_spans():
    if not has_f64():
        pytest.skip("requires native f64")
    n = 23
    box = np.asarray(list(itertools.product((-1., 1.), repeat=3)))
    x = np.vstack([box, box[0], [np.nan, 0., 0.]])
    spans = np.tile(np.array([[0, 8, 1], [0, 8, 1]], "i"), (n, 1, 1))
    pose = np.zeros((n, 2, 12))
    pose[:, :, :9] = np.eye(3).ravel()
    pose[:, 1, 9] = 3.
    limits = np.tile([0., 1.e-9, 32], (n, 1))
    pose[:2, 1, 9] = 2.
    limits[1, 0], limits[2, 0], limits[3, 2], limits[4, 1] = 1.e-7, 1., 1, 0.
    spans[5:8, :, 1] = np.array([[1], [2], [4]])  # point, edge, plane
    spans[8, 0, 1] = 9  # repeated vertex
    spans[9:17, 0] = [
        [0, 10, 1], [0, 0, 1], [0, 3, -1], [0, 2, 0], [-1, 1, 1],
        [10, 1, 1], [1, 2**31 - 1, 4], [1, 3, 2**31 - 1],
    ]
    limits[17:19, 2] = [0, 129]
    limits[19, 0], limits[20, 1] = -1., np.nan
    pose[21, 1, 4], pose[22, 0, 10] = np.inf, np.nan
    out = np.empty((n, 27))
    _kernel(ti.f64)(x, box, spans, pose, limits, out)
    # Zero margin and equality within the roundoff interval are undecided.
    np.testing.assert_array_equal(out[:9, 0], [-1, 1, -1, -1, 0, 0, 0, 0, 0])
    assert out[0, 1] == 0 < out[0, 2] and out[0, 4] == 2
    assert out[2, 1] < 1 < out[2, 2]
    assert out[3, 3] == 1 and out[3, 4] == 4
    assert out[4, 4] == 5 and out[4, 1] > 0.
    assert np.all(out[5:8, 4].astype(int) & 8)
    expected = [3., 3., 3., 1.]
    assert (out[5:9, 1] <= expected).all() and (out[5:9, 2] >= expected).all()
    np.testing.assert_array_equal(out[9:, 0], -2)
    np.testing.assert_array_equal(out[9:, 3], 0)


@ti.data_oriented
class _FieldPairs:
    def __init__(self, rows):
        self.rows = rows
        builder = ti.FieldsBuilder()
        scope = ti.experimental.ResourceScope(self, builder=builder)
        n = scope.dim("rows")
        scope.vertices = scope.vector_field(3, ti.f32, shape=n * 16)
        scope.result = scope.vector_field(3, ti.f64, shape=n)
        self.tree = builder.finalize()

    @ti.kernel
    def query(self):
        for i in range(self.rows):
            span = ti.Vector([i * 16 + 1, 8, 2])
            scale = -ti.cast(self.vertices[span[0]][0], ti.f64)
            ca = ti.Vector.zero(ti.f64, 3)
            cb = ti.Vector([3., 0., 0.]) * scale
            rot = ti.Matrix.identity(ti.f64, 3)
            state, lo, hi, axis, a, b, ia, ib, w, calls, reason, error = convex_distance_bounds(
                self.vertices, self.vertices, span, span, ca, rot, cb, rot, 0., 1.e-8 * scale, 8,
            )
            self.result[i] = ti.Vector([ti.cast(state, ti.f64), lo, hi])

    def record(self, builder):
        builder.dispatch(self.query, template_args={"self": self})


@test_utils.test(arch=_ARCHS, fast_math=False, offline_cache=False)
def test_posed_hull_shared_field_and_aot_resize(tmp_path):
    from taichi_forge_runtime.aot import Runtime

    if not has_f64():
        pytest.skip("requires native f64")
    caps = []
    if ti.cfg.arch == ti.vulkan:
        if not has_i64():
            pytest.skip("the f64 storage ABI requires shaderInt64")
        caps = [ti.DeviceCapability.spirv_has_float64, ti.DeviceCapability.spirv_has_int64]
    scales = np.exp2(np.array([-80, -20, 0, 20, 80, 120])).astype(np.float32)
    n = len(scales)
    box = np.asarray(list(itertools.product((-1., 1.), repeat=3)))
    packed = np.full((n, 8, 2, 3), np.nan, np.float32)
    packed[:, :, 1] = scales[:, None, None] * box

    def check(out, expected):
        np.testing.assert_array_equal(out[:, 0], 0)
        assert (out[:, 1] <= expected).all() and (out[:, 2] >= expected).all()
        assert (out[:, 2] - out[:, 1] <= 1.e-8 * expected).all()

    original = _FieldPairs(2)
    original.vertices.from_numpy(packed[:2].reshape(-1, 3))
    original.query()
    check(original.result.to_numpy(), scales[:2])
    graph = ti.aot.Component.from_owner(original).compile_graph(original.record)
    module = ti.aot.Module(caps=caps)
    graph.export(module, "pairs")
    path = tmp_path / "pairs.tcm"
    module.archive(str(path))
    arch = ti.cfg.arch.name
    ti.reset()
    device = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", 0)) if arch == "vulkan" else 0
    with Runtime(arch, device_index=device) as runtime, runtime.load_module(path) as loaded:
        with loaded.component("pairs").instantiate(dict(rows=n)) as instance:
            instance.initialize({"vertices": packed.tobytes()}, zero=("result",))
            with instance.prepare() as call:
                call.run()
            result = np.frombuffer(instance.resource("result").read(), np.float64).reshape(n, 3)
            check(result, scales)
