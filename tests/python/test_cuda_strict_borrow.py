"""Strict external CUDA array submission refuses ordinary host staging."""

import numpy as np
import pytest

import taichi_forge as ti
from taichi_forge.lang import impl
from tests import test_utils


@test_utils.test(arch=ti.cuda)
def test_strict_cuda_borrow_never_stages_a_host_pointer():
    @ti.kernel
    def fill(x: ti.types.ndarray(ti.i32, 1)):
        x[0] = 7

    x = np.zeros(1, dtype=np.int32)
    kernel = fill._primal
    compiled = kernel.compiled_kernels[kernel.ensure_compiled(x)]
    context = compiled.make_launch_context()
    context._set_arg_cuda_array((0,), x.ctypes.data, x.nbytes, x.shape)
    prog = impl.get_runtime().prog
    with pytest.raises(RuntimeError, match="requires CUDA device memory"):
        prog.compile_and_launch_kernel(prog.config(), prog.get_device_caps(), compiled, context)
    assert x[0] == 0
    fill(x)
    assert x[0] == 7
