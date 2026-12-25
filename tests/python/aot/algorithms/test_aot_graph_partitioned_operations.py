"""Fixed Graph arrays become runtime bindings while segment offsets stay in the archive."""

import numpy as np
import pytest
import taichi_forge as ti
from tests import test_utils
from tests.python.aot.algorithms.aot_scan_probe import reject


def _reduce(items, op):
    if items.size or op == "sum":
        return getattr(np, op)(items)
    if np.issubdtype(items.dtype, np.floating):
        return np.nan
    limits = np.iinfo(items.dtype)
    return limits.max if op == "min" else limits.min


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
@pytest.mark.parametrize("dtype,op", ((ti.f32, "sum"), (ti.f32, "min"), (ti.i32, "max")))
def test_graph_partitioned_operations_aot_replay(dtype, op, tmp_path):
    offsets = np.array([0, 0, 2, 5, 6], np.int32)
    capacity, groups = 8, len(offsets) - 1
    layout = ti.algorithms.SegmentedLayout.from_offsets(offsets, capacity=capacity)
    sources = dict(
        values=ti.ndarray(dtype, capacity),
        keys=ti.ndarray(ti.i32, capacity),
        inclusive=ti.ndarray(dtype, capacity),
        exclusive=ti.ndarray(dtype, capacity),
        reduced=ti.ndarray(dtype, groups),
        grouped=ti.ndarray(dtype, groups),
    )
    builder = ti.graph.GraphBuilder()
    values = sources["values"]
    builder.segmented_reduce(values, layout, sources["reduced"], op=op)
    builder.segmented_scan(values, layout, sources["inclusive"], inclusive=True, op=op)
    builder.segmented_scan(values, layout, sources["exclusive"], inclusive=False, op=op)
    builder.keyed_reduce(sources["keys"], values, sources["grouped"], op=op)

    @ti.kernel
    def consume(
        reduced: ti.types.ndarray(dtype, 1),
        grouped: ti.types.ndarray(dtype, 1),
        inclusive: ti.types.ndarray(dtype, 1),
        exclusive: ti.types.ndarray(dtype, 1),
        result: ti.types.ndarray(dtype, 1),
    ):
        for i in range(groups):
            result[i] = reduced[i]
            result[groups + i] = grouped[i]
            result[2 * groups + i] = inclusive[i]
            result[3 * groups + i] = exclusive[i]

    ports = ("reduced", "grouped", "inclusive", "exclusive", "result")
    builder.dispatch(consume, *(ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, dtype, ndim=1) for name in ports))
    module = ti.aot.Module()
    graph = builder.compile()
    plan = module.add_execution_plan("step", graph, source_bindings=sources)
    assert set(plan.argument_names) == set(sources) | {"result"}
    artifact = tmp_path / "partitioned.tcm"
    module.archive(str(artifact))
    graph.close()

    np_dtype = np.float32 if dtype == ti.f32 else np.int32
    with ti.aot.borrow_runtime() as runtime, runtime.load_module(artifact) as loaded:
        arrays = {name: runtime.ndarray(str(a.dtype), a.shape) for name, a in sources.items()}
        arrays["result"] = runtime.ndarray(str(dtype), 4 * groups)
        reject(lambda: loaded.prepare_execution("step", dict(arrays, inclusive=arrays["values"])))
        with loaded.prepare_execution("step", arrays) as call:
            for factor, keys in ((1, [2, 0, 2, -1, 4, 0, -1, 4]), (-2, [1, 3, 3, 2, 1, 3, 4, -1])):
                keys = np.asarray(keys, np.int32)
                data = np.array([3, -1, 4, -2, 7, -4, 97, -81], np_dtype) * factor
                if dtype == ti.f32:
                    data *= 0.5
                arrays["keys"].write(keys.tobytes())
                arrays["values"].write(data.tobytes())
                inclusive = np.full(capacity, 73 * factor, np_dtype)
                exclusive = np.full(capacity, -17 * factor, np_dtype)
                arrays["inclusive"].write(inclusive.tobytes())
                arrays["exclusive"].write(exclusive.tobytes())
                for name in ("reduced", "grouped"):
                    arrays[name].write(np.full(groups, 101, np_dtype).tobytes())
                call()

                reduced = []
                for lo, hi in zip(offsets, offsets[1:]):
                    segment = data[lo:hi]
                    reduced.append(_reduce(segment, op))
                    for index in range(lo, hi):
                        inclusive[index] = _reduce(data[lo : index + 1], op)
                        exclusive[index] = _reduce(data[lo:index], op)
                grouped = [_reduce(data[keys == key], op) for key in range(groups)]
                expected = np.concatenate((reduced, grouped, inclusive[:groups], exclusive[:groups]))
                for name, host in (("inclusive", inclusive), ("exclusive", exclusive), ("result", expected)):
                    np.testing.assert_array_equal(np.frombuffer(arrays[name].read(), np_dtype), host)
                assert arrays["values"].read() == data.tobytes()
                assert arrays["keys"].read() == keys.tobytes()


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_graph_keyed_sum_exports_selected_cuda_strategies(tmp_path):
    from taichi_forge.graph import compileiq_recipe_search

    sources = {name: ti.ndarray(ti.i32, 6) for name in ("keys", "values", "output")}
    builder = ti.graph.GraphBuilder()
    builder.keyed_reduce(sources["keys"], sources["values"], sources["output"])
    graph = builder.compile()
    search = compileiq_recipe_search(graph)
    module = ti.aot.Module()
    sources["keys"].fill(0)
    sources["values"].fill(1)
    module.add_execution_plan("cold", graph, source_bindings=sources)
    strategies = set()
    with graph.definition.materialization_context() as context:
        for recipe in search.recipe_ids:
            strategy = search.recipe_manifest(recipe)["native_algorithm_recipe_manifest"]["strategy"]
            strategies.add(strategy)
            params = dict(recipe_id=recipe, domain_fingerprint=search.domain_fingerprint)
            with search.materialize(params, context=context) as selected:
                selected.executor.run({})
                ti.sync()
                module.add_execution_plan(strategy, selected.executor, source_bindings=sources)
    assert strategies == {"global_atomic", "block_shared_dense"}
    graph.close()
    artifact = tmp_path / "keyed.tcm"
    module.archive(str(artifact))
    with ti.aot.borrow_runtime() as runtime, runtime.load_module(artifact) as loaded:
        arrays = {name: runtime.ndarray("i32", 6) for name in sources}
        arrays["values"].write(np.arange(1, 7, dtype=np.int32).tobytes())
        for plan in ("cold", *sorted(strategies)):
            for name in ("keys", "values"):
                reject(lambda: loaded.prepare_execution(plan, dict(arrays, output=arrays[name])))
            with loaded.prepare_execution(plan, arrays) as execute:
                for keys in ([3, 2, 3, 6, -1, 0], [1, -1, 4, 1, 5, 4]):
                    arrays["keys"].write(np.asarray(keys, np.int32).tobytes())
                    execute()
                    expected = [sum(i for i, k in enumerate(keys, 1) if k == group) for group in range(6)]
                    np.testing.assert_array_equal(np.frombuffer(arrays["output"].read(), np.int32), expected)
