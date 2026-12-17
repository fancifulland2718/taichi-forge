import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from taichi_forge.lang._storage_view import describe_storage


@pytest.mark.parametrize("n", [1, 65537])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_field_infinite_extrema(n):
    # The larger case uses private chunks with a one-element tail.
    values = ti.field(ti.f32, shape=n, offset=3)
    output = ti.field(ti.f32, shape=())
    for op, identity in [("min", np.inf), ("max", -np.inf)]:
        host = np.full(n, identity, np.float32)
        for last in (identity, 7):
            host[-1] = last
            values.from_numpy(host)
            for method in ("auto", "field_atomic"):
                ti.algorithms.experimental_reduce(values, output, op=op, method=method)
                assert output[None] == last


@pytest.mark.parametrize("src,dst", [(0, 0), (7, -3)])
@pytest.mark.parametrize("name", ["i32", "u32", "i64", "u64"])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_consecutive_keys_with_origins(name, src, dst):
    if ti.cfg.arch == ti.vulkan and name.endswith("64"):
        if not ti.lang.impl.get_runtime().prog.get_device_caps().get("spirv_has_int64"):
            pytest.skip("Vulkan requires i64 support")
    dtype = getattr(ti, name)
    host = np.dtype(name[0] + str(int(name[1:]) // 8))
    values = ti.field(dtype, shape=8, offset=src)
    keys = ti.field(dtype, shape=8, offset=dst)
    payload = ti.field(ti.i32, shape=8, offset=-4)
    extra = ti.field(ti.i32, shape=8, offset=5)
    count = ti.field(ti.i32, shape=())
    values.from_numpy(np.array([1, 1, 2, 3, 3, 1, 1, 1], host))
    payload.from_numpy(np.arange(10, 18, dtype=np.int32))
    assert describe_storage(values).supported == (src == 0)
    assert describe_storage(keys).supported == (dst == 0)

    for method in ("auto", "field_scan"):
        for solve, args, expected in [
            (ti.algorithms.experimental_unique, (values, keys), None),
            (ti.algorithms.experimental_run_length_encode, (values, keys, extra), [2, 1, 2, 3]),
            (ti.algorithms.experimental_unique_by_key, (values, payload, keys, extra), [10, 12, 13, 15]),
        ]:
            count[None] = -1
            keys.fill(0)
            solve(*args, count, method=method)
            assert count[None] == 4
            np.testing.assert_array_equal(keys.to_numpy()[:4], [1, 2, 3, 1])
            if expected is not None:
                np.testing.assert_array_equal(extra.to_numpy()[:4], expected)
