"""Public pair resolution, storage ranges and Graph identity."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.examples.graph import array_disjoint as ex
from taichi_forge.examples.graph.complete_recipe_provider import AffineProvider, make_builder
from tests import test_utils


@test_utils.test(arch=ti.cpu)
def test_pair_resolution():
    a, b = ex.symbol("a"), ex.symbol("b")
    for invalid, error in (
        (a, ValueError),
        (ex.symbol("unrecorded"), ValueError),
        (ex.symbol("b", ti.f32), ValueError),
        (ti.ndarray(ti.i32, 4), ValueError),
        (ti.graph.Arg(ti.graph.ArgKind.SCALAR, "b", ti.i32), TypeError),
        ("b", TypeError),
    ):
        with pytest.raises(error, match="disjoint"):
            ex.rotation(False).require_disjoint(a, invalid).freeze()
    # Declaring before recording is fine. Duplicates are unordered.
    builder = ti.graph.GraphBuilder()
    builder.require_disjoint(b, a)
    builder.dispatch(ex.rotate, a, b)
    single = builder.freeze()
    assert single.semantic_graph_id == builder.require_disjoint(a, b).freeze().semantic_graph_id
    with closing(single.compile()) as graph:
        with pytest.raises(ti.TaichiRuntimeError, match="add_execution_plan"):
            ti.aot.Module().add_graph("unprotected", graph)


@test_utils.test(arch=ti.cpu)
def test_range_and_cache_isolation():
    builder = ex.rotation(False)
    legacy = builder.freeze()
    guarded = builder.require_disjoint(ex.symbol("a"), ex.symbol("b")).freeze()
    assert legacy.semantic_graph_id != guarded.semantic_graph_id
    assert "declared_disjoint" not in legacy.to_dict()
    storage = ti.ndarray(ti.i32, 8)
    storage.from_numpy(np.arange(8, dtype=np.int32))
    view = ti.experimental.ndarray_view
    ports = dict(a=view(storage, slices=slice(0, 4)), b=view(storage, slices=slice(2, 6)),
                 c=ti.ndarray(ti.i32, 4), marker=ti.ndarray(ti.i32, 4))
    with closing(legacy.compile()) as plain, closing(guarded.compile()) as graph:
        plain.bind(ports)
        ports["marker"].fill(-1)
        with pytest.raises(ti.TaichiRuntimeError, match="disjoint.*'a'.*'b'"):
            graph.run(ports)
        np.testing.assert_array_equal(ports["marker"].to_numpy(), [-1]*4)
        np.testing.assert_array_equal(storage.to_numpy(), np.arange(8))
        with pytest.raises(ti.TaichiRuntimeError, match="disjoint"):
            graph.bind(dict(ports, b=view(storage, slices=slice(None, None, 2))))
        with pytest.raises(ti.TaichiRuntimeError, match="'b'"):
            graph.bind(dict(ports, b=np.arange(4, dtype=np.int32)))
        for invalid in (ti.ndarray(ti.f32, 4), ti.ndarray(ti.i32, (2, 2))):
            with pytest.raises(ti.TaichiRuntimeError, match="disjoint.*'b'"):
                graph.run(dict(ports, b=invalid))
            np.testing.assert_array_equal(ports["marker"].to_numpy(), [-1]*4)
        graph.run(dict(ports, b=view(storage, slices=slice(4, 8))))
        np.testing.assert_array_equal(storage.to_numpy(), [0, 1, 2, 3, 1, 2, 3, 0])
        plain.bind(ports)


@test_utils.test(arch=ti.cpu)
def test_replacement_cannot_erase_declared_pairs():
    definition = make_builder().require_disjoint(ex.symbol("source"), ex.symbol("output")).freeze()
    catalog = definition.recipe_catalog(providers=(AffineProvider(definition),))
    recipe, = (entry.recipe for entry in catalog.entries(stage="single-region"))
    with definition.materialization_context(provider_set=catalog.provider_set) as context:
        with pytest.raises(RuntimeError, match="declared disjoint"):
            context.materialize(recipe)
        with context.materialize() as baseline:
            a = ti.ndarray(ti.i32, 4)
            with pytest.raises(ti.TaichiRuntimeError, match="disjoint"):
                baseline.executor.bind(dict(source=a, output=a))
