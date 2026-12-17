"""LLVM offload failures must reach Python without terminating the process."""

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import taichi_forge as ti


_CASES = ("parallel", "fixed_range", "branch")


def _exercise_worker_failure(case):
    from taichi_forge._lib.utils import _runtime_bitcode_dir
    from taichi_forge.lang.source_builder import SourceBuilder

    ti.init(arch=ti.x64, enable_fallback=False, offline_cache=False, num_compile_threads=2)
    # Use the installed, valid bitcode so only the deliberately absent symbol
    # fails during LLVM lowering. No external compiler or malformed IR needed.
    bitcode = Path(_runtime_bitcode_dir()) / "runtime_x64.bc"
    with SourceBuilder.from_file(str(bitcode)) as external:

        @ti.kernel
        def broken(dst: ti.types.ndarray(dtype=ti.i32, ndim=1)):
            if ti.static(case == "parallel"):
                # A failing serial offload between independent range tasks.
                for i in range(dst.shape[0]):
                    dst[i] = i
                external.missing_llvm_worker_test_symbol()
                for i in range(dst.shape[0]):
                    dst[i] += 1
            else:
                # A single offload fails with its loop/branch IR unfinished.
                # The function guard must not verify it during unwinding.
                for i in range(16):
                    if ti.static(case == "branch"):
                        if dst[i] < 0:
                            external.missing_llvm_worker_test_symbol(i)
                    else:
                        external.missing_llvm_worker_test_symbol(i)
                    dst[i] = i

        @ti.kernel
        def healthy(dst: ti.types.ndarray(dtype=ti.i32, ndim=1)):
            for i in range(dst.shape[0]):
                dst[i] = i
            for i in range(dst.shape[0]):
                dst[i] += 1

        dst = np.full(16, -1, np.int32)
        with pytest.raises(RuntimeError, match="missing_llvm_worker_test_symbol is not found"):
            broken(dst)
        np.testing.assert_array_equal(dst, -1)
        # Reuse the same Program and compilation pool after the failed batch.
        healthy(dst)
        np.testing.assert_array_equal(dst, np.arange(1, 17))
    ti.reset()


@pytest.mark.parametrize("case", _CASES)
def test_llvm_offload_failure_returns_to_caller(case):
    if ti.cpu != ti.x64:
        pytest.skip("The external bitcode API requires x64")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(Path(ti.__file__).parents[1]), env.get("PYTHONPATH", "")])
    result = subprocess.run(
        [sys.executable, "-B", __file__, case], env=env, capture_output=True, text=True, timeout=90
    )
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    for selected in sys.argv[1:] or _CASES:
        _exercise_worker_failure(selected)
