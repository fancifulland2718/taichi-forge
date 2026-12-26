"""Original-index, numerical and binding contracts for scalar arg reductions."""

from contextlib import closing

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from tests.python.graph.test_graph_reduction_recipe import _require_extrema_capabilities


def _symbol(name, dtype=ti.i32):
    return ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, dtype, ndim=1)


def _check(array, expected):
    actual = array.to_numpy()
    np.testing.assert_array_equal(actual, expected)
    if np.issubdtype(actual.dtype, np.floating):
        zeros = actual == 0
        np.testing.assert_array_equal(np.signbit(actual[zeros]), np.signbit(np.asarray(expected)[zeros]))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
@pytest.mark.parametrize(
    "dtype,scalar",
    [
        (ti.f32, np.float32),
        (ti.i32, np.int32),
        (ti.u32, np.uint32),
        (ti.f64, np.float64),
        (ti.i64, np.int64),
        (ti.u64, np.uint64),
    ],
)
def test_extremum_location(dtype, scalar):
    _require_extrema_capabilities(dtype)
    # 97 active items give four stripes. Index 4 is visited before 3 in the
    # merge. The first extremum is still 3. Index 97 is outside both domains.
    data = np.full(98, 7, scalar)
    layout = ti.algorithms.SegmentedLayout.from_offsets(np.array([0, 3, 3, 5, 97], np.int32), capacity=98)
    values, whole, origin = ti.ndarray(dtype, 98), ti.ndarray(dtype, 2), ti.ndarray(ti.i32, 2)
    segments, origins = ti.ndarray(dtype, 4), ti.ndarray(ti.i32, 4)
    floating = np.issubdtype(scalar, np.floating)
    for op, locate in (("min", ti.algorithms.argmin), ("max", ti.algorithms.argmax)):
        minimum = op == "min"
        if floating:
            empty = np.nan
            boundary = np.inf if minimum else -np.inf
            winner = np.nextafter(scalar(7), scalar(6 if minimum else 8))
            outside = -boundary
        else:
            limits = np.iinfo(scalar)
            boundary = empty = limits.max if minimum else limits.min
            winner = limits.min + 1 if minimum else limits.max - 1
            outside = limits.min if minimum else limits.max
        data[:3], data[3:5], data[-1] = boundary, winner, outside
        values.from_numpy(data)
        whole.fill(42)
        origin.fill(42)
        expected = np.array([boundary, empty, winner, 7], scalar)

        def check():
            _check(whole, np.array([winner, 42], scalar))
            _check(origin, [3, 42])
            _check(segments, expected)
            _check(origins, [0, -1, 3, 5])

        locate(values, whole, origin, count=97)
        workspace = ti.algorithms.experimental_segmented_reduce(values, layout, segments, op=op)
        _check(segments, expected)
        ti.algorithms.experimental_segmented_reduce(
            values, layout, segments, op=op, indices=origins, workspace=workspace
        )
        check()
        builder = ti.graph.GraphBuilder()
        builder.reduce(_symbol("values", dtype), _symbol("whole", dtype), indices=_symbol("origin"), op=op, count=97)
        builder.segmented_reduce(values, layout, segments, indices=origins, op=op)
        with closing(builder.compile()) as graph:
            bound = graph.bind(dict(values=values, whole=whole, origin=origin))
            values.fill(7)
            graph.submit(bound).wait()
            _check(origin, [0, 42])
            values.from_numpy(data)
            graph.submit(bound).wait()
            check()
            if floating:
                data.fill(np.nan)
                data[1], data[2] = (0.0, -0.0) if minimum else (-0.0, 0.0)
                values.from_numpy(data)
                graph.submit(bound).wait()
                _check(whole, [data[2], 42])
                _check(origin, [2, 42])
                _check(origins, [2, -1, -1, -1])
                values.from_numpy(np.full(98, np.nan, scalar))
                graph.submit(bound).wait()
                _check(whole, [np.nan, 42])
                _check(origin, [-1, 42])
                _check(origins, [-1] * 4)
                _check(segments, [np.nan] * 4)
                data.fill(7)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_location_recipe_contracts():
    from taichi_forge.graph._optimization import _GraphReductionRecipeManifest

    v, r, i = _symbol("v", ti.u64), _symbol("r", ti.u64), _symbol("i")
    identities = set()
    for op, indices in (("min", None), ("min", i), ("max", i)):
        builder = ti.graph.GraphBuilder()
        builder.reduce(v, r, indices=indices, count=97, op=op)
        (source,) = builder.freeze()._runtime_spec._graph_reduction_sources
        (manifest,) = source.manifests()
        identities.add(manifest.recipe_id)
        payload = manifest.to_dict()
        if indices is not None:
            assert payload["workspace"] == dict(
                ownership="graph_instance", exclusive_submission=True, elements=8, bytes=48
            )
            del payload["recipe_id"]
            payload["symbolic_abi"][-1]["dtype"] = "u64"
            with pytest.raises(ValueError, match="symbolic ABI"):
                _GraphReductionRecipeManifest.from_payload(payload)
    assert len(identities) == 3

    values, spans, origins = ti.ndarray(ti.i32, 6), ti.ndarray(ti.i32, 2), ti.ndarray(ti.i32, 2)
    identities = set()
    for mid, op, indices in ((3, "min", None), (3, "min", origins), (3, "max", origins), (4, "min", origins)):
        layout = ti.algorithms.SegmentedLayout.from_offsets(np.array([0, mid, 6], np.int32))
        builder = ti.graph.GraphBuilder()
        builder.segmented_reduce(values, layout, spans, indices=indices, op=op)
        (source,) = builder.freeze()._runtime_spec._graph_native_algorithm_sources
        (manifest,) = source.manifests()
        identities.add(manifest.recipe_id)
    assert len(identities) == 4


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_extremum_binding_rejections():
    values, result, index = (ti.ndarray(ti.i32, 4) for _ in range(3))
    layout = ti.algorithms.SegmentedLayout.from_offsets(np.arange(5, dtype=np.int32))
    result.fill(71)
    index.fill(72)
    with pytest.raises(ValueError, match="alias"):
        ti.algorithms.argmin(values, result, result)
    with pytest.raises(ValueError, match="count"):
        ti.algorithms.argmax(values, result, index, count=5)
    with pytest.raises(TypeError, match="i32"):
        ti.algorithms.argmin(values, result, ti.ndarray(ti.u32, 1))
    with pytest.raises(ValueError, match="alias"):
        ti.algorithms.experimental_segmented_reduce(values, layout, result, indices=values, op="max")
    with pytest.raises(ValueError, match="alias"):
        ti.graph.GraphBuilder().segmented_reduce(values, layout, result, indices=result, op="min")
    with pytest.raises(ValueError, match="segment count"):
        ti.graph.GraphBuilder().segmented_reduce(values, layout, result, indices=ti.ndarray(ti.i32, 3), op="min")
    with pytest.raises(ValueError, match="min or max"):
        ti.graph.GraphBuilder().reduce(_symbol("v"), _symbol("r"), indices=_symbol("i"), count=4)
    with pytest.raises(ValueError, match="capacity"):
        short = ti.graph.GraphBuilder()
        short.reduce(values, result, indices=index, op="min", count=5)
    with pytest.raises(ValueError, match="capacity"):
        short = ti.graph.GraphBuilder()
        source = short.private_ndarray("short", ti.i32, 3)
        short.reduce(source, _symbol("r"), indices=_symbol("i"), op="max", count=4)
    mixed = ti.graph.GraphBuilder()
    mixed.reduce(values, _symbol("r"), indices=_symbol("i"), op="max", count=4)
    with closing(mixed.compile()) as graph:
        with pytest.raises((RuntimeError, ValueError), match="disjoint|alias"):
            graph.run(dict(r=result, i=values))
    builder = ti.graph.GraphBuilder()
    builder.reduce(_symbol("v"), _symbol("r"), indices=_symbol("i"), op="min", count=4)
    with closing(builder.compile()) as graph:
        for bad in (
            dict(v=values, r=values, i=index),
            dict(v=values, r=result, i=result),
            dict(v=values, r=result, i=values),
            dict(v=ti.ndarray(ti.i32, 3), r=result, i=index),
        ):
            with pytest.raises((ValueError, RuntimeError)):
                graph.bind(bad)
    _check(result, [71] * 4)
    _check(index, [72] * 4)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_extremum_scratch_and_consumer_with_private_results():
    @ti.kernel
    def publish(r: ti.types.ndarray(ti.i32, 1), i: ti.types.ndarray(ti.i32, 1), out: ti.types.ndarray(ti.i32, 1)):
        out[0], out[1] = r[0], i[0]

    builder = ti.graph.GraphBuilder()
    r = builder.private_ndarray("value", ti.i32, 1)
    i = builder.private_ndarray("index", ti.i32, 1)
    builder.reduce(_symbol("v"), r, indices=i, count=97, op="min")
    builder.dispatch(publish, r, i, _symbol("out"))
    definition = builder.freeze()
    with definition.materialize(definition.recipe_catalog().baseline.recipe) as selected:
        values, out = ti.ndarray(ti.i32, 97), ti.ndarray(ti.i32, 2)
        graph = selected.executor
        bound = graph.bind(dict(v=values, out=out))
        for winner in (96, 3):
            data = np.full(97, 17, np.int32)
            data[winner] = -2
            values.from_numpy(data)
            graph.submit(bound).wait()
            _check(out, [-2, winner])
