import array
import numpy as np

import taichi_forge as ti
from tests import test_utils

ARCHS = [ti.cpu, ti.cuda, ti.vulkan]


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_grid_gradient_preserves_representable_slopes():
    field = ti.field(ti.f32, shape=(2, 2, 2))

    @ti.kernel
    def probe(x: ti.types.ndarray(ti.f32, 2), out: ti.types.ndarray(ti.f32, 2), h: ti.f32):
        for i in range(x.shape[0]):
            p = ti.math.vec3(x[i, 0], x[i, 1], x[i, 2]) * h
            st = ti.geometry.grid_stencil(p, ti.math.vec3(0), ti.math.vec3(h), ti.math.ivec3(2))
            s = ti.geometry.sample_grid(field, st, gradient=True)
            for j in ti.static(range(3)):
                out[i, j] = s.gradient[j]
            out[i, 3] = ti.cast(s.valid and s.gradient_valid.min() == 1, ti.f32)

    x = np.random.default_rng(30).random((256, 3), dtype=np.float32)
    x[0] = [.920936525, .710331738, .444440007]
    x[1] = [.079960398, .045493595, .812894702]
    out = np.empty((len(x), 4), np.float32)
    for h in (1/1024, 1/8):
        for slopes in ((0, 0, 0), (1, 0, 0), (-2, 3, 1)):
            samples = np.einsum("i,ijkl->jkl", slopes, np.indices((2, 2, 2))) / 128
            for bias in (0, 101325):
                field.from_numpy((bias + samples).astype("f"))
                probe(x, out, h)
                expected = np.r_[np.array(slopes) / (128*h), 1]
                np.testing.assert_allclose(out, np.tile(expected, (len(x), 1)), rtol=1e-6, atol=0)


@test_utils.test(arch=ARCHS, fast_math=False, offline_cache=False)
def test_grid_gradient_preserves_representable_slopes():
    field = ti.field(ti.f32, shape=(2, 2, 2))

    @ti.kernel
    def probe(x: ti.types.ndarray(ti.f32, 2), out: ti.types.ndarray(ti.f32, 2), h: ti.f32):
        for i in range(x.shape[0]):
            p = ti.math.vec3(x[i, 0], x[i, 1], x[i, 2]) * h
            st = ti.geometry.grid_stencil(p, ti.math.vec3(0), ti.math.vec3(h), ti.math.ivec3(2))
            s = ti.geometry.sample_grid(field, st, gradient=True)
            for j in ti.static(range(3)):
                out[i, j] = s.gradient[j]
            out[i, 3] = ti.cast(s.valid and s.gradient_valid.min() == 1, ti.f32)

    x = np.random.default_rng(30).random((256, 3), dtype=np.float32)
    x[0] = [.920936525, .710331738, .444440007]
    x[1] = [.079960398, .045493595, .812894702]
    out = np.empty((len(x), 4), np.float32)
    for h in (1/1024, 1/8):
        for slopes in ((0, 0, 0), (1, 0, 0), (-2, 3, 1)):
            samples = np.einsum("i,ijkl->jkl", slopes, np.indices((2, 2, 2))) / 128
            for bias in (0, 101325):
                field.from_numpy((bias + samples).astype("f"))
                probe(x, out, h)
                expected = np.r_[np.array(slopes) / (128*h), 1]
                np.testing.assert_allclose(out, np.tile(expected, (len(x), 1)), rtol=1e-6, atol=0)


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_grid_boundary_and_independent_dependencies():
    x = ti.field(ti.f32, shape=(4, 3, 2))
    mask = ti.field(ti.i32, shape=x.shape)

    @ti.kernel
    def query(points: ti.types.ndarray(ti.math.vec3, 1), result: ti.types.ndarray(ti.f32, 2)):
        for i in range(points.shape[0]):
            s = ti.geometry.grid_stencil(points[i], ti.math.vec3(0), ti.math.vec3(0.25, 0.5, 2), ti.math.ivec3(x.shape))
            a = ti.geometry.sample_grid(x, s, fill=-7.0)
            b = ti.geometry.sample_grid(x, s, mask, True, -9.0, True)
            result[i, 0] = a.value
            result[i, 1] = b.value
            result[i, 2] = ti.cast(s.covered, ti.f32)
            result[i, 3] = ti.cast(b.valid, ti.f32)
            for j in ti.static(range(3)):
                result[i, 4 + j] = b.gradient[j]
                result[i, 7 + j] = ti.cast(b.gradient_valid[j], ti.f32)
            result[i, 10] = ti.cast(s.base.x, ti.f32)
            result[i, 11] = s.fraction.x

    i, j, k = np.indices(x.shape, dtype="f")
    v = i * i + j + 2 * k
    x.from_numpy(v)
    mask.fill(1)
    end = np.float32(0.75)
    xs = [
        0,
        0.25,
        end,
        np.nextafter(end, np.float32(0)),
        np.nextafter(end, np.float32(1)),
        -0.125,
        1e35,
        -1e35,
        np.nan,
        np.inf,
        -np.inf,
    ]
    pts = np.array([[a, 0, 0] for a in xs], np.float32)
    out = np.empty((len(pts), 12), np.float32)
    query(pts, out)
    np.testing.assert_array_equal(out[:3, :7], [[0, 0, 1, 1, 4, 2, 1], [1, 1, 1, 1, 12, 2, 1], [9, 9, 1, 1, 20, 2, 1]])
    np.testing.assert_array_equal(out[2, 10:], [2, 1])
    assert out[3, 2] == 1 and out[3, 11] < 1
    np.testing.assert_array_equal(out[4:8, :5], [[-7, a, 0, 1, 0] for a in [9, 0, 9, 0]])
    np.testing.assert_array_equal(out[8:, :4], [[-7, -9, 0, 0]] * 3)
    assert np.isfinite(out).all()
    # At the first node the x neighbour affects only dx. The opposite
    # corner contributes neither to the value nor to any derivative.
    v[1, 0, 0] = np.nan
    v[1, 1, 1] = np.inf
    x.from_numpy(v)
    query(pts, out)
    np.testing.assert_array_equal(out[0, :10], [0, 0, 1, 1, 0, 2, 1, 0, 1, 1])
    np.testing.assert_array_equal(out[1, :4], [-7, -9, 1, 0])


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_grid_bindings_and_archive(tmp_path):
    @ti.kernel
    def read_grid(v: ti.types.ndarray(ti.f32, 3), m: ti.types.ndarray(ti.i32, 3), y: ti.types.ndarray(ti.f32, 1)):
        for i in range(2):
            p = ti.math.vec3(0.5 * i, 0, 0)
            s = ti.geometry.grid_stencil(p, ti.math.vec3(0), ti.math.vec3(1), ti.math.ivec3(v.shape))
            r = ti.geometry.sample_grid(v, s, m, fill=-5.0, gradient=True)
            y[4 * i] = r.value
            y[4 * i + 1] = ti.cast(r.valid, ti.f32)
            y[4 * i + 2] = r.gradient.x
            y[4 * i + 3] = ti.cast(r.gradient_valid.x, ti.f32)

    def arg(name, dtype, n):
        return ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, dtype, ndim=n)

    builder = ti.graph.GraphBuilder()
    builder.dispatch(read_grid, arg("v", ti.f32, 3), arg("m", ti.i32, 3), arg("y", ti.f32, 1))
    graph = builder.compile()
    shape = (2, 2, 2)
    a, b = [ti.ndarray(ti.f32, shape) for _ in range(2)]
    ma, mb = [ti.ndarray(ti.i32, shape) for _ in range(2)]
    y = ti.ndarray(ti.f32, 8)
    ma.fill(1)
    mask = np.ones(shape, np.int32)
    mask[1, 0, 0] = 0
    mb.from_numpy(mask)
    b.from_numpy(np.arange(8, dtype=np.float32).reshape(shape) + 10)
    for replay in [False, True]:

        def check(v, m, expected):
            if replay:
                graph.run(dict(v=v, m=m, y=y))
            else:
                read_grid(v, m, y)
            np.testing.assert_array_equal(y.to_numpy(), expected)

        a.from_numpy(np.arange(8, dtype=np.float32).reshape(shape))
        check(a, ma, [0, 1, 4, 1, 2, 1, 4, 1])
        check(b, mb, [10, 1, 0, 0, -5, 0, 0, 0])
        # The stale all-ones mask admits a value the producer disowned.
        check(b, ma, [10, 1, 4, 1, 12, 1, 4, 1])
        check(a, ma, [0, 1, 4, 1, 2, 1, 4, 1])
        a.fill(7)
        check(a, ma, [7, 1, 0, 1, 7, 1, 0, 1])
        ma.from_numpy(mask)
        check(a, ma, [7, 1, 0, 0, -5, 0, 0, 0])
        ma.fill(1)

    arch = ti.cfg.arch
    if arch == ti.vulkan:
        module = ti.aot.Module()
    else:
        module = ti.aot.Module(artifact_format="ptx" if arch == ti.cuda else "bc")
    module.add_execution_plan("sample", graph)
    artifact = tmp_path / "grid.tcm"
    module.archive(str(artifact))
    with ti.aot.borrow_runtime() as rt, rt.load_module(str(artifact)) as loaded:
        inputs = dict(v=rt.ndarray("f32", shape), m=rt.ndarray("i32", shape), y=rt.ndarray("f32", 8))
        inputs["v"].write(array.array("f", range(8)))
        inputs["m"].write(array.array("i", [1] * 8))
        with loaded.prepare_execution("sample", inputs) as run:
            run()
            assert list(array.array("f", inputs["y"].read())) == [0, 1, 4, 1, 2, 1, 4, 1]


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_grid_rounded_nodes():
    # Reconstruct the exact node coordinates as stored by an f32 producer.
    @ti.kernel
    def locate(data: ti.types.ndarray(ti.f32, 2), out: ti.types.ndarray(ti.f32, 2)):
        for i in range(data.shape[0]):
            s = ti.geometry.grid_stencil(
                ti.math.vec3(data[i, 0]),
                ti.math.vec3(data[i, 1]),
                ti.math.vec3(data[i, 2]),
                ti.math.ivec3(ti.cast(data[i, 3], ti.i32)),
            )
            out[i, 0] = ti.cast(s.base.x, ti.f32)
            out[i, 1] = s.fraction.x
            out[i, 2] = ti.cast(s.covered, ti.f32)
            out[i, 3] = ti.cast(s.valid, ti.f32)

    rng = np.random.default_rng(346)
    first = rng.uniform(-0.8, 0.8, 2400).astype("f")
    h = rng.uniform(0.039, 0.09, len(first)).astype("f")
    index = np.arange(len(first), dtype="f") % 24
    p = first + h * index
    values = np.column_stack((p, first, h, np.full_like(p, 24)))
    bad = np.array(
        [[0, 0, 1, 1], [0, 0, 0, 3], [0, 0, -1, 3], [0, 0, np.nan, 2], [0, np.inf, 1, 8], [2**26, 2**26, 1, 16]],
        np.float32,
    )
    out = np.empty((len(p) + len(bad), 4), "f")
    locate(np.vstack((values, bad)), out)
    np.testing.assert_array_equal(out[: len(p), 0], np.minimum(index, 22))
    np.testing.assert_array_equal(out[: len(p), 1], index == 23)
    assert np.all(out[: len(p), 2:] == 1) and np.all(out[len(p) :, 2:] == 0)


@test_utils.test(arch=ARCHS, offline_cache=False)
def test_grid_local_residual_and_mask():
    # An offset next to the central plane survives storage, but vanishes
    # when the global quotient is rounded. Use the Y axis for this probe.
    @ti.kernel
    def sample(
        v: ti.types.ndarray(ti.f32, 3),
        m: ti.types.ndarray(ti.i32, 3),
        first: ti.f32,
        step: ti.f32,
        points: ti.types.ndarray(ti.f32, 1),
        out: ti.types.ndarray(ti.f32, 2),
    ):
        for i in range(points.shape[0]):
            s = ti.geometry.grid_stencil(
                ti.math.vec3(0, points[i], 0),
                ti.math.vec3(0, first, 0),
                ti.math.vec3(1, step, 1),
                ti.math.ivec3(v.shape),
            )
            a = ti.geometry.sample_grid(v, s, m, gradient=True)
            out[i, 0] = a.value
            out[i, 1] = ti.cast(a.valid, ti.f32)
            for k in ti.static(range(3)):
                out[i, 2 + k] = ti.cast(a.gradient_valid[k], ti.f32)

    for center, step in [(512, 2**-9), (16, 0.125), (83, 0.017)]:
        h = np.float32(step)
        first = -np.float32(center * h)
        nodes = first + np.arange(2 * center + 1, dtype="f") * h
        assert nodes[center] == 0
        q = np.array([0, 2**-25, -(2**-24), -1e-12], np.float32)
        v = np.zeros((2, len(nodes), 2), "f")
        v[:, center + 1, :] = 1
        m = np.ones_like(v, dtype=np.int32)
        out = np.empty((len(q), 5), "f")
        sample(v, m, first, h, q, out)
        np.testing.assert_allclose(out[:3, 0], [0, float(q[1]) / nodes[center + 1], 0], rtol=1e-6)
        assert out[:3, 1:].all()
        # A non-node with a residual too small for 1-f32(frac)
        # cannot safely use a zero coefficient.
        assert not out[3, 1:].any()
        for neighbour, expected in [((0, 1, 0), [0, 0, 0, 0]), ((1, 1, 0), [1, 0, 1, 1]), ((0, 1, 1), [1, 1, 1, 0])]:
            m.fill(1)
            dx, dy, dz = neighbour
            m[dx, center + dy, dz] = 0
            sample(v, m, first, h, q, out)
            np.testing.assert_array_equal(out[1, 1:], expected)
            np.testing.assert_array_equal(out[0, 1:], [1, 1, int(dx + dz != 0), 1])
        m.fill(1)
        m[0, center - 1, 0] = 0
        sample(v, m, first, h, q, out)
        assert not out[2, 1:].any() and out[0, 1:].all()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan])
def test_grid_corner_clamped_support():
    @ti.kernel
    def sample(base: ti.math.ivec3, f: ti.math.vec3) -> ti.math.vec4:
        s = ti.math.vec4(0.)
        for i, j, k in ti.static(ti.ndrange(2, 2, 2)):
            idx, w = ti.geometry.grid_corner(base, f, ti.math.ivec3(4, 3, 1), ti.math.ivec3(i, j, k))
            s += w * ti.Vector([ti.cast(idx[0], ti.f32), ti.cast(idx[1], ti.f32), ti.cast(idx[2], ti.f32), 1.])
        return s

    for base, f in [([0, 0, 0], [.5, .75, .25]), ([3, 2, 0], [.5, .75, 1.]),
                    ([1, 1, 0], [0., 1., 0.]), ([0, 0, 0], [1.e-9, 0., 0.])]:
        want = np.minimum(np.add(base, f), [3., 2., 0.])
        np.testing.assert_allclose(sample(base, f), np.append(want, 1.), rtol=1.e-6, atol=0.)
