"""Narrow integer JIT and prepared unified kernels preserve width and signedness.

Run with TI_WANTED_ARCHS=cpu,cuda,vulkan using
python -B -m pytest -p no:cacheprovider -q tests/python/numerics/test_narrow_integer_extrema.py
against a matching producer and runtime. Each case checks 65,536 pairs.
The prepared call must also accept new inputs without another preparation.
"""

from contextlib import ExitStack, closing

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


_TYPES = [
    (ti.i8, np.int8, "i8"),
    (ti.u8, np.uint8, "u8"),
    (ti.i16, np.int16, "i16"),
    (ti.u16, np.uint16, "u16"),
]


def _cases(host_type):
    info = np.iinfo(host_type)
    values = np.arange(info.min, info.max + 1, dtype=np.int32).astype(host_type)
    if info.bits == 8:
        # Every ordered pair, including comparisons across the high bit.
        return np.column_stack((np.repeat(values, values.size), np.tile(values, values.size)))
    # All 16-bit values and the opposite end of the range in each row.
    return np.column_stack((values, values[::-1]))


def _expected(pairs):
    x, y = pairs.astype(np.int32).T
    magnitude = np.abs(x)
    info = np.iinfo(pairs.dtype)
    if info.min < 0:
        # Same-width two's complement abs(INT_MIN) returns INT_MIN. Widen
        # the computed result in the kernel so a wider abs cannot pass by
        # narrowing only at the store.
        magnitude[x == info.min] = info.min
    return np.column_stack((magnitude, np.minimum(x, y), np.maximum(x, y), np.minimum(x, 7), np.maximum(x, 7)))


def _kernel(dtype):
    @ti.kernel
    def extrema(pairs: ti.types.ndarray(dtype, 2), result: ti.types.ndarray(ti.i32, 2)):
        for i in range(pairs.shape[0]):
            x, y = pairs[i, 0], pairs[i, 1]
            seven = ti.cast(7, dtype)
            result[i, 0] = ti.i32(ti.abs(x))
            result[i, 1] = ti.i32(ti.min(x, y))
            result[i, 2] = ti.i32(ti.max(x, y))
            result[i, 3] = ti.i32(ti.min(x, seven))
            result[i, 4] = ti.i32(ti.max(x, seven))

    return extrema


def _require_storage(host_type):
    if ti.cfg.arch == ti.vulkan:
        bits = np.iinfo(host_type).bits
        caps = ti.lang.impl.get_runtime().prog.get_device_caps()
        if not (caps.get(f"spirv_has_int{bits}") and caps.get(f"spirv_has_int{bits}_storage")):
            pytest.skip(f"Vulkan device needs {bits}-bit arithmetic and storage")


@pytest.mark.parametrize("dtype,host_type,name", _TYPES)
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_narrow_integer_extrema(dtype, host_type, name):
    _require_storage(host_type)
    pairs = _cases(host_type)
    result = np.empty((len(pairs), 5), np.int32)
    _kernel(dtype)(pairs, result)
    np.testing.assert_array_equal(result, _expected(pairs), err_msg=name)


@pytest.mark.parametrize("dtype,host_type,name", _TYPES)
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_unified_narrow_integer_extrema(tmp_path, dtype, host_type, name):
    from taichi_forge_runtime.aot import Runtime

    _require_storage(host_type)
    package = ti.aot.Module(artifact_format="unified-bc-library")
    package.add_kernel(_kernel(dtype))
    path = tmp_path / "extrema.tcm"
    package.archive(str(path))
    arch = ti.cfg.arch.name
    ti.reset()

    pairs = _cases(host_type)
    with ExitStack() as stack:
        runtime = stack.enter_context(Runtime(arch))
        library = stack.enter_context(runtime.load_module(path))
        inputs = stack.enter_context(closing(runtime.ndarray(name, pairs.shape)))
        output = stack.enter_context(closing(runtime.ndarray("i32", (len(pairs), 5))))
        with library.kernel("extrema").bind(inputs, output).prepare(specialize=True) as prepared:
            for data in (pairs, pairs[::-1]):
                inputs.write(data.tobytes())
                prepared.submit().wait()
                result = np.frombuffer(output.read(), np.int32).reshape(len(data), 5)
                np.testing.assert_array_equal(result, _expected(data), err_msg=name)
