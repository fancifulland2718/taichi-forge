"""Full element identity, byte span and declaration-only storage checks."""

from contextlib import closing
import json

import pytest
import taichi_forge as ti
from taichi_forge.examples.graph import tensor_arrays as ex
from tests import test_utils


@test_utils.test(arch=ti.cpu)
def test_matrix_signature_and_storage_only():
    mat = ti.types.matrix(2, 3, ti.f32)

    @ti.kernel
    def copy(x: ti.types.ndarray(mat, 1), y: ti.types.ndarray(mat, 1)):
        y[0] = x[0]

    x, y = ex.port("x", mat), ex.port("y", mat)
    builder = ti.graph.GraphBuilder()
    builder.dispatch(copy, x, y)
    legacy = builder.freeze()
    for dtype in (ti.types.matrix(3, 2, ti.f32), ti.types.vector(6, ti.f32)):
        other = ex.port("x", dtype)
        bad = ti.graph.GraphBuilder()
        bad.dispatch(copy, x, y)
        with pytest.raises(ValueError, match="require_shape.*'x'"):
            bad.require_shape(other, exact=(1,)).freeze()
    guarded = builder.require_disjoint(x, y).freeze()
    assert guarded.semantic_graph_id != legacy.semantic_graph_id
    src, dst = (ti.Matrix.ndarray(2, 3, ti.f32, 1) for _ in range(2))
    with closing(legacy.compile()) as plain, closing(guarded.compile()) as graph:
        plain.bind(dict(x=src, y=src))
        with pytest.raises(ti.TaichiRuntimeError, match="disjoint"):
            graph.bind(dict(x=src, y=src))
        with pytest.raises(ti.TaichiRuntimeError, match="x.*element shape"):
            graph.bind(dict(x=ti.Matrix.ndarray(3, 2, ti.f32, 1), y=dst))
        graph.bind(dict(x=src, y=dst))
        plan = ti.aot.Module().add_execution_plan("move", graph)
        rules = json.loads(plan.to_json())["constraints"]
        assert dict(kind="array_layout", array="x", element_shape=[2, 3], dtype="f32",
                    record_bytes=24, alignment=4, minimum_shape=[0]) in rules
    exact = builder.require_shape(x, exact=(1,)).freeze()
    assert exact.semantic_graph_id != guarded.semantic_graph_id
    with pytest.raises(ValueError, match="Conflicting.*x"):
        builder.require_shape(x, minimum=(2,)).freeze()


@test_utils.test(arch=ti.cpu)
def test_vector_axes_and_storage_span():
    grid = ex.port("grid", ex.Cell, 2)
    with pytest.raises(ValueError, match="rank"):
        ex.tile().require_shape(grid, minimum=(2, 3, 3)).freeze()
    with pytest.raises(ValueError, match="grid.*overflows"):
        # A scalar i32 grid of this shape would fit a uint64 byte span.
        ex.tile().require_shape(grid, minimum=(0x7fffffff, 0x7fffffff)).freeze()
    with closing(ex.tile().compile()) as graph:
        with pytest.raises(ValueError, match="Conflicting.*grid"):
            swapped = ti.Vector.ndarray(3, ti.i32, (3, 2))
            ti.aot.Module().add_execution_plan("bad", graph, source_bindings={"grid": swapped})
