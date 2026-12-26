"""Numerical and binding contracts for device-generated height bounds."""

from contextlib import closing

import numpy as np
import pytest

import taichi_forge as ti
from taichi_forge.examples.graph.height_bounds import build_graph
from tests import test_utils


@ti.kernel
def _query(
    lower: ti.types.texture(2),
    upper: ti.types.texture(2),
    rects: ti.types.ndarray(ti.i32, 2),
    out: ti.types.ndarray(ti.f32, 2),
):
    for i in range(rects.shape[0]):
        begin = ti.Vector([rects[i, 0], rects[i, 1]])
        end = ti.Vector([rects[i, 2], rects[i, 3]])
        lo, hi, valid = ti.algorithms.height_bounds(lower, upper, ti.Vector([11, 5]), 4, begin, end, rects[i, 4])
        out[i, 0], out[i, 1], out[i, 2] = lo, hi, ti.cast(valid, ti.f32)


def _results(lower, upper, cases):
    rects = ti.ndarray(ti.i32, (len(cases), 5))
    rects.from_numpy(np.array(cases, np.int32))
    out = ti.ndarray(ti.f32, (len(cases), 3))
    _query(lower, upper, rects, out)
    return out.to_numpy()


def _chains(data):
    pixels = ti.ndarray(ti.f32, data.shape)
    pixels.from_numpy(data)
    lower, upper = (ti.Texture(ti.Format.r32f, data.shape, mip_levels=4) for _ in range(2))
    lower.generate_mips(pixels, reduction="min")
    upper.generate_mips(pixels, reduction="max")
    return lower, upper


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_height_bounds_coverage_and_refresh():
    data = np.arange(55, dtype=np.float32).reshape(11, 5) - 28
    lower, upper = _chains(data)
    # Reference groups come from recursively pairing, folding the final odd
    # element. This checks every rectangle, including every one-texel query.
    cases, expected = [], []
    xs, ys = list(range(12)), list(range(6))
    for level in range(4):
        for x in range(11):
            for xx in range(x + 1, 12):
                i = max(k for k in xs if k <= x)
                j = min(k for k in xs if k >= xx)
                for y in range(5):
                    for yy in range(y + 1, 6):
                        a = max(k for k in ys if k <= y)
                        b = min(k for k in ys if k >= yy)
                        block = data[i:j, a:b]
                        cases.append([x, y, xx, yy, level])
                        expected.append([block.min(), block.max(), 1])
        xs = xs[:-2:2] + [11] if len(xs) > 2 else xs
        ys = ys[:-2:2] + [5] if len(ys) > 2 else ys
    np.testing.assert_array_equal(_results(lower, upper, cases), expected)

    # Replace L1 and keep L0 intact. Each chain reads its own new values.
    middle = ti.ndarray(ti.f32, (5, 2))
    for image, value, op in ((lower, -41, "min"), (upper, -2, "max")):
        middle.fill(value)
        image.from_ndarray(middle, mip_level=1)
        image.generate_mips(source_level=1, reduction=op)
    np.testing.assert_array_equal(
        _results(lower, upper, [[0, 0, 11, 5, i] for i in range(4)]), [[-28, 26, 1]] + [[-41, -2, 1]] * 3
    )


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_height_bounds_bits_and_unknowns():
    data = np.full((11, 5), 2, np.float32)
    data[:2, :2] = 0.0
    data[0, 0] = -0.0
    tiny = np.nextafter(np.float32(0), np.float32(1))
    data[2:4, :2] = tiny
    data[2, 0] = -tiny
    data[4, 0] = np.nextafter(np.float32(2), np.float32(3))
    data[4, 1] = -np.finfo(np.float32).max
    data[10, 4], data[7, 4], data[7, 0] = np.nan, np.inf, -np.inf
    lower, upper = _chains(data)
    cases = [[0, 0, 1, 1, 1], [3, 0, 4, 1, 1], [4, 1, 6, 2, 1]]
    expected = np.array([[-0.0, 0, 1], [-tiny, tiny, 1], [data[4, 1], data[4, 0], 1]], np.float32)
    np.testing.assert_array_equal(_results(lower, upper, cases).view(np.uint32), expected.view(np.uint32))

    invalid = [[10, 4, 11, 5, i] for i in range(4)] + [
        [7, 4, 8, 5, 1],
        [7, 0, 8, 1, 1],
        [0, 0, 0, 1, 0],
        [-1, 0, 1, 1, 0],
        [0, 0, 12, 5, 0],
        [0, 0, 1, 1, -1],
        [0, 0, 1, 1, 4],
    ]
    np.testing.assert_array_equal(_results(lower, upper, invalid), [[-np.inf, np.inf, 0]] * len(invalid))
    np.testing.assert_array_equal(_results(upper, lower, [cases[2]]), [[-np.inf, np.inf, 0]])


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_height_bounds_binding_guards():
    image = ti.Texture(ti.Format.r32f, (11, 5), mip_levels=4)
    with pytest.raises(ValueError, match="reduction"):
        image.generate_mips(ti.ndarray(ti.f32, image.shape), reduction="median")
    with pytest.raises(RuntimeError, match="initialization"):
        image.generate_mips(source_level=1, reduction="max")
    with closing(build_graph()) as graph:
        inputs = dict(corner=ti.ndarray(ti.f32, 1), output=ti.ndarray(ti.f32, (5, 3)))
        with pytest.raises((ValueError, RuntimeError), match="distinct|alias"):
            graph.bind(dict(lower=image, upper=image, **inputs))
        with pytest.raises((ValueError, RuntimeError), match="distinct|alias"):
            ti.aot.Module().add_execution_plan("bounds", graph, source_bindings=dict(lower=image, upper=image))
        with pytest.raises((ValueError, RuntimeError), match="matching|mip"):
            graph.bind(dict(lower=image, upper=ti.Texture(ti.Format.r32f, image.shape, mip_levels=3), **inputs))
        upper = ti.Texture(ti.Format.r32f, image.shape, mip_levels=4)
        bound = graph.bind(dict(lower=image, upper=upper, **inputs))
        inputs["corner"].fill(9)
        inputs["output"].fill(-17)
        revision = bound.revision
        with pytest.raises((ValueError, RuntimeError), match="distinct|alias"):
            bound.update(upper=image)
        assert bound.revision == revision
        np.testing.assert_array_equal(inputs["output"].to_numpy(), -17)
        graph.submit(bound).wait()
        np.testing.assert_array_equal(inputs["output"].to_numpy()[1], [2, 9, 0])


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=True)
def test_mip_reduction_plan_identity():
    arg, kind = ti.graph.Arg, ti.graph.ArgKind
    image = arg(kind.TEXTURE, "image", ndim=2)
    pixels = arg(kind.NDARRAY, "pixels", ti.f32, ndim=2)
    texture = ti.Texture(ti.Format.r32f, (1, 5), mip_levels=3)
    data = ti.ndarray(ti.f32, texture.shape)
    data.from_numpy(np.array([[-3, -4, -1, -2, -8]], np.float32))

    @ti.kernel
    def last(image: ti.types.texture(2)) -> ti.f32:
        return image.fetch(ti.Vector([0, 0]), 2).x

    ids = {}
    for op, expected in (("min", -8), ("max", -1), ("mean", (-3.5 - 11 / 3) / 2), ("min", -8)):
        builder = ti.graph.GraphBuilder()
        builder.generate_mips(image, pixels, shape=texture.shape, mip_levels=3, reduction=op)
        with closing(builder.compile()) as graph:
            plan = graph._executable_optimization_space.semantic_plan_id
            assert ids.setdefault(op, plan) == plan
            graph.run(dict(image=texture, pixels=data))
            np.testing.assert_allclose(last(texture), expected, rtol=1e-6)
    assert len(set(ids.values())) == 3


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_ip=ti.i64, require=ti.extension.data64, offline_cache=False)
def test_height_keys_stay_32_bit():
    data = np.full((11, 5), 2, np.float32)
    data[10, 4] = -5
    lower, upper = _chains(data)
    np.testing.assert_array_equal(_results(lower, upper, [[9, 3, 11, 5, 2]]), [[-5, 2, 1]])


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_cpu_height_bounds_missing_level_is_unknown():
    image = ti.Texture(ti.Format.r32f, (11, 5), mip_levels=4)
    lower, upper = _chains(np.zeros((11, 5), np.float32))
    cases = [[9, 3, 11, 5, 2]]
    for pair in ((lower, image), (image, upper)):
        np.testing.assert_array_equal(_results(*pair, cases), [[-np.inf, np.inf, 0]])
    level = ti.ndarray(ti.f32, image.mip_shape(2))
    level.fill(0)
    image.from_ndarray(level, mip_level=2)
    np.testing.assert_array_equal(_results(lower, image, cases), [[0, 0, 1]])
