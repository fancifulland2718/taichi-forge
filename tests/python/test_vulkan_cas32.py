"""Exercise the same AOT cache with both SSBO CAS code generation policies."""

from contextlib import ExitStack, closing
import os
import struct
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import pytest
import taichi_forge as ti
from tests import test_utils


def _check_shader(artifact, count, add_zero):
    with ZipFile(artifact) as archive:
        (shader,) = (name for name in archive.namelist() if name.endswith(".spv"))
        data = archive.read(shader)
    words = struct.unpack(f"<{len(data) // 4}I", data)
    offset = 5
    bindings, zero = set(), set()
    loads = seeds = exchanges = 0
    while offset < len(words):
        size, op = divmod(words[offset], 65536)
        assert size and offset + size <= len(words)
        args = words[offset + 1 : offset + size]
        offset += size
        if op == 59 and args[2] == 12:  # OpVariable StorageBuffer
            bindings.add(args[1])
        if op == 46 or (op == 43 and args[2:] == (0,)):
            zero.add(args[1])
        if op == 234:  # OpAtomicIAdd
            assert args[-1] in zero
            seeds += 1
        loads += op == 227
        exchanges += op == 230
    assert len(bindings) == count
    assert exchanges == count - 1
    assert (loads, seeds) == ((0, exchanges) if add_zero else (exchanges, 0))


def _producer(count):
    # The final SSBO captures all pre-update values from the first slot.
    arguments = ", ".join(f"v{i}: ti.types.ndarray(ti.f32, 1)" for i in range(count))
    body = [f"v{count - 1}[i] = ti.atomic_add(v0[i % 16], 1.0)"]
    body.extend(f"ti.atomic_add(v{j}[i % 16], {j + 1}.0)" for j in range(1, count - 1))
    updates = "\n        ".join(body)
    return f"""import sys
import taichi_forge as ti
cache, target, warm = sys.argv[1:]
ti.init(arch=ti.vulkan, enable_fallback=False, offline_cache=True,
        offline_cache_file_path=cache, fast_math=False)

@ti.kernel
def scatter({arguments}):
    ti.loop_config(block_dim=64)
    for i in range(1024):
        {updates}

frontend = ti.lang.impl.get_runtime()
frontend.set_kernel_executable_lifecycle_telemetry_enabled(True)
frontend.debug_kernel_executable_lifecycle_stats(True)
module = ti.aot.Module(caps=[])
module.add_kernel(scatter)
module.archive(target)
stats = frontend.debug_kernel_executable_lifecycle_stats()
assert stats["compiler_invocations"] == 1 - int(warm), stats
assert stats["disk_loads"] == int(warm), stats
ti.reset()
"""


@pytest.mark.parametrize("count", [15, 16, 21, 24])
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_cas32_storage_slots_and_cache(tmp_path, count):
    script = tmp_path / "producer.py"
    script.write_text(_producer(count), encoding="utf8")
    cache = tmp_path / "cache"
    device = ti.tools.vulkan_runtime_diagnostics()["device"]
    lx = (device["vendor_id"], device["device_id"]) == (0x4C54, 0x5004)
    for flag, warm in ((0, 0), (1, 0), (1, 1), (0, 1)):
        artifact = tmp_path / f"cas-{flag}-{warm}.tcm"
        subprocess.run(
            [sys.executable, str(script), str(cache), str(artifact), str(warm)],
            env=dict(os.environ, TI_VULKAN_CAS32_ADD_ZERO=str(flag)),
            check=True, timeout=120,
        )
        _check_shader(artifact, count, flag)
        if lx and not flag:
            continue  # Compile the control, but do not execute a known unsafe variant.
        with (
            ti.aot.borrow_runtime() as runtime,
            runtime.load_module(artifact) as module,
            ExitStack() as stack,
        ):
            arrays = [stack.enter_context(closing(runtime.ndarray("f32", (16,)))) for _ in range(count - 1)]
            previous = stack.enter_context(closing(runtime.ndarray("f32", (1024,))))
            with module.kernel("scatter").prepare(*arrays, previous) as call:
                for _ in range(10):
                    for data in arrays:
                        data.write(bytes(16 * 4))
                    call()
                    for slot, data in enumerate(arrays, 1):
                        np.testing.assert_array_equal(np.frombuffer(data.read(), np.float32), slot * 64)
                    old = np.frombuffer(previous.read(), np.float32).reshape(64, 16)
                    expected = np.broadcast_to(np.arange(64)[:, None], old.shape)
                    np.testing.assert_array_equal(np.sort(old, axis=0), expected)
