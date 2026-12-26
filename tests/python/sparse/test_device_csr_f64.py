"""Double precision sparse products, candidate checks and plan isolation."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from tests import test_utils


DELTA = 2**-33


def require_double():
    if ti.cfg.arch == ti.vulkan:
        caps = ti.lang.impl.get_runtime().prog.get_device_caps()
        if not (caps.get("spirv_has_float64") and caps.get("spirv_has_int64")):
            pytest.skip("Vulkan f64 arrays need shaderFloat64 and shaderInt64")


def buffer(dtype, values):
    a = ti.ndarray(dtype, len(values))
    a.from_numpy(np.asarray(values, {ti.f32: np.float32, ti.f64: np.float64, ti.i32: np.int32}[dtype]))
    return a


def scalar_system(box, dtype=ti.f64):
    extent = ti.DeviceExtent(1)
    extent.state.from_numpy(np.array([1, 0], np.int32))
    args = dict(
        row_offsets=buffer(ti.i32, [0, 1]), column_indices=buffer(ti.i32, [0]), values=buffer(dtype, [1]),
        b=buffer(dtype, [2]), weights=buffer(dtype, [1]), x=buffer(dtype, [42]), gradient=buffer(dtype, [42]),
        limit=buffer(ti.i32, [4]), status=buffer(ti.i32, [42]), iterations=buffer(ti.i32, [42]),
        extent=extent, mu=1.0, atol=1e-13,
    )
    if box:
        args.update(
            lower=buffer(dtype, [0]), upper=buffer(dtype, [2]), scale=buffer(dtype, [42]), error=buffer(dtype, [42])
        )
    else:
        args["direction"] = buffer(dtype, [42])
    return args


def solver(owner, box):
    return owner.device_csr_box_least_squares if box else owner.device_csr_least_squares


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_double_csr_plans():
    require_double()
    for box in (False, True):
        ids = set()
        for dtype, mu, atol in (
            (ti.f32, 1.0, 1e-13),
            (ti.f64, 1.0, 1e-13),
            (ti.f64, 1 + DELTA, 1e-13),
            (ti.f64, 1.0, 1.0),
            (ti.f64, 1.0, 1 + DELTA),
        ):
            a = dict(scalar_system(box, dtype), mu=mu, atol=atol)
            if atol >= 1:
                a["limit"][0] = 0
                a["b"][0] = 1 + DELTA / 2
            with closing(solver(ti.graph.GraphBuilder(), box)(**a).compile()) as graph:
                op = graph._spec.nodes[0].executable
                assert op.debug_info["dtype"] == str(dtype)
                ids.add(op.graph_physical_plan_id)
                bound = graph.bind({})
                assert a["x"][0] == a["status"][0] == 42
                graph.submit(bound).wait()
                if atol >= 1:
                    assert a["status"][0] == int(atol == 1.0)
                    assert a["gradient"][0] == -(1 + DELTA / 2)
                else:
                    assert a["status"][0] == 0
                    assert abs(a["x"][0] - 2 / (1 + mu)) < 1e-15
        assert len(ids) == 5


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_double_csr_stagnation():
    require_double()
    a = scalar_system(True)
    a["initial"] = buffer(ti.f64, [1])
    # At x = 1 the true gradient is 1. The projected step rounds away.
    for value, code in ((2**28, 3), (np.inf, 2), (1.0, 0)):
        a["values"][0] = value
        a["b"][0] = value
        solver(ti.linalg, True)(**a)
        assert a["status"][0] == code
        assert a["initial"][0] == 1
        if code:
            assert a["x"][0] == a["gradient"][0] == 0 and a["error"][0] == -1
        else:
            assert a["x"][0] == 0.5 and a["error"][0] == 0


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_double_csr_unmerged_products():
    require_double()
    extent = ti.DeviceExtent(6)
    extent.state.from_numpy(np.array([5, 0], np.int32))
    offsets = buffer(ti.i32, [0, 4, 5])
    columns = buffer(ti.i32, [0, 0, 0, 1, 2, -1])
    values = buffer(ti.f64, [1, DELTA, -1, 2, 3, np.nan])
    v, u = buffer(ti.f64, [1, 0.5, -1]), buffer(ti.f64, [1, 2])
    y, z = ti.ndarray(ti.f64, 2), ti.ndarray(ti.f64, 3)
    sy, sz = ti.ndarray(ti.i32, 1), ti.ndarray(ti.i32, 1)
    for col, value, code in ((2, 3, 0), (3, 3, 3), (2, np.nan, 4), (2, 1e308, 4), (2, 3, 0)):
        columns[4], values[4] = col, value
        ti.linalg.device_csr_matvec(offsets, columns, values, v, y, sy, extent=extent)
        ti.linalg.device_csr_transpose_matvec(offsets, columns, values, u, z, sz, extent=extent)
        assert sz[0] == code
        assert z.to_numpy().tolist() == ([0] * 3 if code else [DELTA, 2, 6])
        if value == 1e308:
            assert sy[0] == 0 and y[1] == -1e308
        else:
            assert sy[0] == code
            assert y.to_numpy().tolist() == ([0, 0] if code else [1 + DELTA, -3])


@test_utils.test(arch=ti.cpu, default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_double_csr_contract():
    for box in (False, True):
        a = scalar_system(box)
        if box:
            a["initial"] = buffer(ti.f64, [0])
        for owner in (ti.linalg, ti.graph.GraphBuilder()):
            solve = solver(owner, box)
            for key in ("values", "b", "gradient", "weights", "x", "scale" if box else "direction"):
                with pytest.raises(TypeError, match="same dtype"):
                    solve(**dict(a, **{key: ti.ndarray(ti.f32, 1)}))
            if box:
                for key in ("initial", "error", "lower", "upper"):
                    with pytest.raises(TypeError, match="same dtype"):
                        solve(**dict(a, **{key: ti.ndarray(ti.f32, 1)}))
            with pytest.raises(ValueError, match="alias"):
                solve(**dict(a, gradient=a["x"]))
            for key in ("mu", "atol"):
                for value in (0, -1.0, np.inf, np.nan, 2**1024):
                    with pytest.raises(ValueError, match=key):
                        solve(**dict(a, **{key: value}))
            # Test byte arithmetic without allocating two GiB.
            values = a["values"]
            try:
                values.shape = (2**28,)
                with pytest.raises(ValueError, match="byte range"):
                    solve(**a)
            finally:
                values.shape = (1,)
        assert a["x"][0] == a["gradient"][0] == a["status"][0] == 42
        solver(ti.linalg, box)(**dict(a, mu=1e50, atol=1e-50))
        assert a["status"][0] == 0 and abs(a["x"][0] / 2e-50 - 1) < 1e-15
