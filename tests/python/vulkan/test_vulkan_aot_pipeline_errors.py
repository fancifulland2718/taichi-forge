"""Vulkan AOT must report the first layout error at the prepare boundary."""

import ctypes as C
import json

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge_runtime.aot import AotError, Runtime
from tests import test_utils


@test_utils.test(arch=ti.vulkan, offline_cache=False, debug=True)
def test_prepare_preserves_third_task_error(tmp_path):
    @ti.kernel
    def reset_buffers(out: ti.types.ndarray(ti.i32, 1)):
        out[0] = 0

    module = ti.aot.Module()
    module.add_kernel(reset_buffers)
    module.save(tmp_path)
    ti.reset()

    # Use an ordinary unpacked shader. Only the third task violates the
    # contiguous-set contract, independently of the driver's actual limits.
    path = tmp_path / "metadata.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    (kernel,) = metadata["kernels"]
    (task,) = kernel["tasks_attribs"]
    payload = (tmp_path / (task["name"] + ".spv")).read_bytes()
    words = np.frombuffer(payload, dtype="<u4").copy()
    index = 5
    changed = 0
    while index < len(words):
        count, opcode = divmod(int(words[index]), 1 << 16)
        assert count and index + count <= len(words)
        if opcode == 71 and words[index + 2] == 34:  # OpDecorate DescriptorSet
            assert words[index + 3] == 0
            words[index + 3] = 1
            changed += 1
        index += count
    assert changed
    for name, code in (("valid_task", payload), ("failing_task", words.tobytes())):
        kernel["tasks_attribs"].append(dict(task, name=name))
        (tmp_path / (name + ".spv")).write_bytes(code)
    path.write_text(json.dumps(metadata), encoding="utf-8")

    with Runtime("vulkan") as runtime, runtime.load_module(tmp_path) as loaded:
        entry = loaded.kernel("reset_buffers")
        output = runtime.ndarray("i32", 1)
        bound = entry.bind(output)
        api = runtime._api
        api.ti_set_last_error(0, None)
        handle = api.ti_prepare_kernel_ext(
            runtime._handle,
            entry._handle,
            len(bound._arguments),
            bound._arguments,
            len(bound._bindings),
            bound._bindings,
        )
        assert not handle
        message = C.create_string_buffer(2048)
        size = C.c_uint64(len(message))
        assert api.ti_get_last_error(C.byref(size), message) == -9
        reason = message.value.decode()
        assert "kernel 'reset_buffers', task 2 ('failing_task')" in reason
        assert "start with 0" in reason
        assert "range_check" not in reason
        with pytest.raises(AotError) as failure:
            bound.prepare()
        assert failure.value.code == -9
        assert reason in str(failure.value)
