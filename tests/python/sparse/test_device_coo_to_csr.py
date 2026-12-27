"""Storage, precision and independent dispatch contracts for COO assembly."""

from contextlib import closing
import math

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.examples.graph.device_csr_batch import upload
from tests import test_utils


def buffers(slots=1, rows=2, inputs=4, outputs=2, dtype=ti.f32, *, batch=False):
    sizes = dict(row_indices=inputs, column_indices=inputs, row_offsets=rows + 1, csr_columns=outputs, status=1)
    a = {k: ti.ndarray(ti.i32, slots * n) for k, n in sizes.items()}
    a.update(values=ti.ndarray(dtype, slots * inputs), csr_values=ti.ndarray(dtype, slots * outputs))
    if batch:
        a.update(orders=ti.ndarray(ti.i32, slots), states=ti.ndarray(ti.i32, 2 * slots),
                 output_states=ti.ndarray(ti.i32, 2 * slots))
    else:
        a.update(extent=ti.DeviceExtent(inputs), output_extent=ti.DeviceExtent(outputs), ncols=3)
    return a


@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_exact_capacity_and_checked_sums(dtype):
    if ti.cfg.arch == ti.vulkan and dtype == ti.f64:
        caps = ti.lang.impl.get_runtime().prog.get_device_caps()
        if not (caps.get("spirv_has_int64") and caps.get("spirv_has_float64")):
            pytest.skip("Vulkan f64 requires shaderFloat64 and shaderInt64")
    a = buffers(dtype=dtype)
    a["ncols"] = 2**31 - 1
    # These column numbers alias if a key is rounded to f32.
    hi = 2**31 - 2
    upload(a, dict(row_indices=[1, 1, 1, 1], column_indices=[hi, hi - 1, hi, hi - 1]))
    minimum = 2.0**(-126 if dtype == ti.f32 else -1022)
    ulp = 2.0**(-23 if dtype == ti.f32 else -52)
    integer, floating = (np.uint32, np.float32) if dtype == ti.f32 else (np.uint64, np.float64)
    with closing(ti.graph.GraphBuilder().device_coo_to_csr(**a).compile()) as graph:
        bound = graph.bind({})
        for count, overflow, values, code in (
            (4, 0, [3, 2, -3, -1], 0),  # Both final entries are duplicates, one sum cancels.
            (-1, 0, [1, 2, 3, 4], 4),
            (2**31 - 1, 0, [1, 2, 3, 4], 4),
            (2, -1, [1, 2, 3, 4], 4),
            (4, 0, [1, math.nan, -1, 0], 3),
            (4, 0, None, 3),
            (4, 0, [minimum * (1 + ulp), 1, -minimum, 1], 3),
            (4, 0, [3, 2, -3, -1], 0),
        ):
            if values is None:
                # Creating a subnormal by host arithmetic or a float cast may
                # flush it before the input reaches the assembly kernel.
                words = np.ones(4, dtype=floating).view(integer)
                words[0] = 1
                a["values"].from_numpy(words.view(floating))
                assert a["values"].to_numpy().view(integer)[0] == 1
            else:
                upload(a, dict(values=values))
            upload({"input": a["extent"].state}, dict(input=[count, overflow]))
            graph.submit(bound).wait()
            assert a["status"][0] == code, values
            assert a["output_extent"].state.to_numpy().tolist() == ([0, 1] if code else [2, 0])
            assert a["row_offsets"].to_numpy().tolist() == ([0, 0, 0] if code else [0, 0, 2])
            assert a["csr_columns"].to_numpy().tolist() == ([-1, -1] if code else [hi - 1, hi])
            assert a["csr_values"].to_numpy().tolist() == ([0, 0] if code else [1, 0])


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_batch_is_one_dispatch():
    for slots in (1, 257):
        a = buffers(slots, batch=True)
        upload(a, dict(
            orders=[2] * slots, states=[4, 0] * slots, row_indices=[1, 0, 1, 0] * slots,
            column_indices=[0, 1, 0, 1] * slots,
            values=[v for i in range(slots) for v in (i, 1, -i, i)],
        ))
        if slots > 1:
            a["row_indices"][4] = -1
            a["column_indices"][4 * (slots - 1)] = 2**31 - 1
        with closing(ti.graph.GraphBuilder().device_coo_batch_to_csr(**a).compile()) as graph:
            assert [n.executable.backend_command_plan.command_count for n in graph._spec.nodes] == [1]
            graph.submit(graph.bind({})).wait()
            bad = {1, slots - 1} if slots > 1 else set()
            assert a["status"].to_numpy().tolist() == [2 if i in bad else 0 for i in range(slots)]
            assert a["csr_values"].to_numpy().tolist() == [
                v for i in range(slots) for v in (0 if i in bad else i + 1, 0)
            ]


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_binding_and_plan_identity():
    a = buffers(dtype=ti.f64, inputs=2)
    b = buffers(2, batch=True)
    a["status"].fill(42)
    b["status"].fill(42)
    for owner in (ti.linalg, ti.graph.GraphBuilder()):
        op = owner.device_coo_to_csr
        for change in (
            dict(column_indices=a["row_indices"]), dict(csr_values=a["values"]), dict(output_extent=a["extent"]),
            dict(upstream_status=a["status"]),
        ):
            with pytest.raises(ValueError, match="alias"):
                op(**dict(a, **change))
        for change in (
            dict(extent=ti.DeviceExtent(1)), dict(output_extent=ti.DeviceExtent(3)),
            dict(row_offsets=ti.ndarray(ti.i32, 1)), dict(row_indices=ti.ndarray(ti.i32, 1)),
            dict(csr_columns=ti.ndarray(ti.i32, 3)), dict(upstream_status=ti.ndarray(ti.i32, 2)),
        ):
            with pytest.raises(ValueError):
                op(**dict(a, **change))
        for ncols in (0, -1, 2**31, True, 2.5):
            with pytest.raises(ValueError, match="ncols"):
                op(**dict(a, ncols=ncols))
        for change in (dict(values=ti.ndarray(ti.i32, 2)), dict(csr_values=ti.ndarray(ti.f32, 2)),
                       dict(column_indices=ti.ndarray(ti.i64, 2)), dict(extent=a["extent"].state)):
            with pytest.raises(TypeError):
                op(**dict(a, **change))
        for key, size in (("values", 2**28), ("csr_values", 2**28), ("row_offsets", 2**29)):
            shape = a[key].shape
            try:
                a[key].shape = (size,)
                with pytest.raises(ValueError, match="byte range"):
                    op(**a)
            finally:
                a[key].shape = shape
        for change in (
            dict(orders=b["status"]), dict(states=b["output_states"]), dict(states=ti.ndarray(ti.i32, 3)),
            dict(row_offsets=ti.ndarray(ti.i32, 5)), dict(csr_values=ti.ndarray(ti.f32, 3)),
        ):
            with pytest.raises(ValueError):
                owner.device_coo_batch_to_csr(**dict(b, **change))
    ids = set()
    for variant in (
        a, dict(a, ncols=4), dict(a, upstream_status=ti.ndarray(ti.i32, 1)),
        buffers(), buffers(outputs=3), buffers(inputs=2), buffers(rows=3),
        dict(buffers(), ncols=2), buffers(batch=True), b,
    ):
        builder = ti.graph.GraphBuilder()
        if "orders" in variant:
            builder.device_coo_batch_to_csr(**variant)
        else:
            builder.device_coo_to_csr(**variant)
        with closing(builder.compile()) as graph:
            ids.add(graph._spec.nodes[0].executable.graph_physical_plan_id)
    assert len(ids) == 10
    assert a["status"][0] == b["status"][0] == 42
