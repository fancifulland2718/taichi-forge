"""Shape conflicts, identity, selection and legacy export boundaries."""

from contextlib import closing
import json

import pytest
import taichi_forge as ti
from taichi_forge.examples.graph import array_shape as ex
from taichi_forge.examples.graph.complete_recipe_provider import AffineProvider, make_builder
from tests import test_utils


def source(dtype=ti.i32):
    return ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "source", dtype, ndim=2)


@test_utils.test(arch=ti.cpu)
def test_require_shape_resolution():
    for kwargs in ({}, dict(exact=(2, 3), minimum=(1, 1)), dict(exact=3), dict(minimum=()),
                   dict(minimum=(True, 2)), dict(exact=(2, -1)), dict(minimum=(1, 1 << 31))):
        with pytest.raises(ValueError, match="require_shape"):
            ex.tile().require_shape(source(), **kwargs)
    for port, axes, error in (
        (source(), (6,), ValueError),
        (source(ti.f32), (2, 3), ValueError),
        (ex.pairs.symbol("unknown"), (4,), ValueError),
        ("source", (2, 3), TypeError),
        (ti.ndarray(ti.i32, (2, 3)), (2, 3), TypeError),
        (ti.graph.Arg(ti.graph.ArgKind.SCALAR, "source", ti.i32), (1,), TypeError),
        (source(ti.types.vector(2, ti.i32)), (2, 3), ValueError),
    ):
        with pytest.raises(error, match="rank|require_shape"):
            ex.tile().require_shape(port, minimum=axes).freeze()
    for axes in ((1, 6), (3, 2)):
        with pytest.raises(ValueError, match="Conflicting.*source"):
            ex.tile().require_shape(source(), exact=axes).freeze()
    with pytest.raises(ValueError, match="Conflicting.*marker"):
        ex.tile().require_shape(ex.pairs.symbol("marker"), exact=(5,)).freeze()

    @ti.kernel
    def touch(a: ti.types.ndarray(ti.i64, 2)):
        a[0, 0] = 1

    builder = ti.graph.GraphBuilder()
    arg = source(ti.i64)
    builder.dispatch(touch, arg)
    builder.require_shape(arg, minimum=(1, 0x7fffffff))
    with pytest.raises(ValueError, match="overflows"):
        builder.require_shape(arg, minimum=(0x7fffffff, 1)).freeze()


@test_utils.test(arch=ti.cpu)
def test_shape_semantics_and_legacy_graph():
    s = source()
    builder = ti.graph.GraphBuilder()
    builder.dispatch(ex.gather, s, ex.pairs.symbol("out"))
    plain = builder.freeze()
    axes = [2, 1]
    builder.require_shape(s, minimum=axes)
    axes[0] = 99
    minimum = builder.require_shape(s, minimum=(1, 3)).freeze()
    assert "declared_shapes" not in plain.to_dict()
    assert minimum.to_dict()["declared_shapes"][0]["minimum_shape"] == [2, 3]
    assert minimum.semantic_graph_id == builder.require_shape(s, minimum=(2, 3)).freeze().semantic_graph_id
    exact = builder.require_shape(s, exact=(2, 3)).freeze()
    assert len({plain.semantic_graph_id, minimum.semantic_graph_id, exact.semantic_graph_id}) == 3
    args = dict(source=ti.ndarray(ti.i32, (2, 4)), out=ti.ndarray(ti.i32, 6))
    with closing(plain.compile()) as old, closing(minimum.compile()) as flexible, closing(exact.compile()) as fixed:
        old.bind(args)
        flexible.bind(args)
        with pytest.raises(ti.TaichiRuntimeError, match="source.*exact.*2, 3"):
            fixed.bind(args)
        fixed.bind(dict(args, source=ti.ndarray(ti.i32, (2, 3))))
        with pytest.raises(ti.TaichiRuntimeError, match="add_execution_plan"):
            ti.aot.Module().add_graph("tile", flexible)
        with pytest.raises(ValueError, match="Conflicting.*source"):
            ti.aot.Module().add_execution_plan("bad", flexible, source_bindings={"source": ti.ndarray(ti.i32, (3, 2))})
        plan = ti.aot.Module().add_execution_plan("named", flexible, source_bindings={"source": args["source"]})
        constraints = json.loads(plan.to_json())["constraints"]
        assert any(c.get("exact_shape") == [2, 4] and c["array"] == "source" for c in constraints)
        assert any(c.get("minimum_shape") == [2, 3] and c["array"] == "source" for c in constraints)


@test_utils.test(arch=ti.cpu)
def test_replacement_cannot_drop_shape():
    definition = make_builder().require_shape(ex.pairs.symbol("source"), minimum=(4,)).freeze()
    catalog = definition.recipe_catalog(providers=(AffineProvider(definition),))
    recipe, = (entry.recipe for entry in catalog.entries(stage="single-region"))
    with definition.materialization_context(provider_set=catalog.provider_set) as context:
        with pytest.raises(RuntimeError, match="declared array shapes"):
            context.materialize(recipe)
        with context.materialize() as baseline:
            with pytest.raises(ti.TaichiRuntimeError, match="source.*minimum.*4"):
                baseline.executor.bind(dict(source=ti.ndarray(ti.i32, 3), output=ti.ndarray(ti.i32, 4)))
