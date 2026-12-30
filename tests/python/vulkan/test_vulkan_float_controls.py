"""Classify the actual arithmetic result in both JIT and standalone AOT."""

import numpy as np
import pytest

import taichi_forge as ti
from taichi_forge_runtime.aot import Runtime
from tests import test_utils


@pytest.mark.parametrize("precision", ["f32", "f64"])
@test_utils.test(arch=ti.vulkan, debug=False, offline_cache=False)
def test_compound_rejection_after_arithmetic(tmp_path, precision):
    caps = []
    if precision == "f64":
        caps = ["spirv_has_float64", "spirv_has_int64"]
        with ti.aot.borrow_runtime() as runtime:
            available = runtime.device_capabilities()
        if not all(available.get(cap) for cap in caps):
            pytest.skip("FP64 bit inspection requires float64 and int64")
        dtype, bits, mask, host = ti.f64, ti.u64, 0x7FF0000000000000, np.float64
    else:
        dtype, bits, mask, host = ti.f32, ti.i32, 0x7F800000, np.float32

    @ti.kernel
    def check(data: ti.types.ndarray(dtype, 1), out: ti.types.ndarray(dtype, 1),
              rejected: ti.types.ndarray(ti.i32, 0), root: ti.template()):
        rejected[None] = 0
        for i in data:
            value = data[i]
            if ti.static(root):
                value = ti.sqrt(value)
            else:
                value += 1.0
            out[i] = value
            # Keep one compound predicate. Splitting the branches hides the bug.
            if value < 0 or (ti.bit_cast(value, bits) & bits(mask)) == bits(mask):
                ti.atomic_or(rejected[None], 1)

    def verify(write, launch, read, reason):
        for root in (False, True):
            for x in (np.nan, np.inf, -np.inf, -2.0, -1.0, 0.0, 3.0):
                write(np.array([x], dtype=host))
                launch(root)
                expected = (np.nan if x < 0 else np.sqrt(x)) if root else x + 1
                np.testing.assert_allclose(read(), [expected], equal_nan=True)
                assert reason() == int(not np.isfinite(expected) or expected < 0), (root, x)

    data, out = ti.ndarray(dtype, 1), ti.ndarray(dtype, 1)
    rejected = ti.ndarray(ti.i32, ())
    verify(data.from_numpy, lambda root: check(data, out, rejected, root), out.to_numpy, lambda: rejected[None])

    module = ti.aot.Module(caps=caps)
    for root in (False, True):
        module.add_kernel(check, template_args={"root": root}, name="root" if root else "add")
    module.save(str(tmp_path))
    with Runtime("vulkan") as runtime:
        loaded = runtime.load_module(tmp_path)
        data, out = runtime.ndarray(precision, 1), runtime.ndarray(precision, 1)
        rejected = runtime.ndarray("i32", ())

        def launch(root):
            loaded.kernel("root" if root else "add")(data, out, rejected)
            runtime.wait()

        verify(lambda x: data.write(x.tobytes()), launch, out.to_numpy, lambda: rejected.to_numpy().item())
