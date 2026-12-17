"""Cross-process cache policy of the standalone unified compiler."""
import csv
import os
import subprocess
import sys
import textwrap

import pytest
import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=ti.vulkan, offline_cache=False)
@pytest.mark.parametrize("specialize", [True, False])
def test_standalone_vulkan_reuses_unified_code_by_default(tmp_path, specialize):
    @ti.kernel
    def fill(data: ti.types.ndarray(ti.i32, 1), bias: ti.i32):
        for i in range(data.shape[0]):
            data[i] = bias + i + data.shape[0]

    module = ti.aot.Module(artifact_format="unified-bc-library")
    module.add_kernel(fill)
    archive = tmp_path / "fill.tcm"
    module.archive(str(archive))
    ti.reset()

    consumer = textwrap.dedent("""
        from array import array
        from contextlib import closing
        import sys
        from taichi_forge_runtime.aot import Runtime, Scalar

        path, bias = sys.argv[1], int(sys.argv[2])
        with Runtime("vulkan") as runtime, runtime.load_module(path) as library:
            with closing(runtime.ndarray("i32", (4,))) as data:
                bound = library.kernel("fill").bind(data, Scalar("i32", bias))
                with bound.prepare(specialize=sys.argv[3] == "True") as ready:
                    ready.submit().wait()
                assert array("i", data.read()).tolist() == [bias + i + 4 for i in range(4)]
        assert not {"taichi", "taichi_forge"}.intersection(sys.modules)
    """)
    cache = tmp_path / "runtime cache"

    def consume(bias, enabled=None):
        # Fresh processes exclude in-memory and driver-level code reuse from
        # the compiler invocation count. No ti.init() runs in the consumer.
        trace = tmp_path / f"compile-{bias}"
        env = dict(os.environ, TI_OFFLINE_CACHE_FILE_PATH=str(cache), TI_COMPILE_PROFILE=str(trace))
        if enabled is None:
            env.pop("TI_OFFLINE_CACHE", None)
        else:
            env["TI_OFFLINE_CACHE"] = enabled
        result = subprocess.run([sys.executable, "-c", consumer, str(archive), str(bias), str(specialize)],
                                env=env, capture_output=True, text=True, timeout=90)
        assert result.returncode == 0, result.stdout + result.stderr
        with trace.with_suffix(".csv").open(encoding="utf8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        def count(stage):
            return sum(int(row["calls"]) for row in rows if row["path"].split("/")[-1] == stage)

        assert count("cpp.unified.prepare.inspect_arguments") == 1
        assert count("cpp.unified.prepare.read_kernel") == count("cpp.compile.kernel")
        return count("cpp.compile.kernel")

    assert consume(1) == 1
    artifact, = cache.rglob("*.tic")
    assert consume(2) == 0
    assert consume(3, "0") == 1
    artifact.write_bytes(b"incomplete")
    assert consume(4, "1") == 1
    assert consume(5) == 0
