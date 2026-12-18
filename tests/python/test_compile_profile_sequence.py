import json

import taichi_forge as ti

from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.vulkan], offline_cache=False)
def test_serial_compile_trace_preserves_epoch_microseconds(tmp_path):
    @ti.kernel
    def invoke(offset: ti.template()) -> ti.i32:
        return offset + 1

    with ti.compile_profile() as profile:
        for i in range(5):
            assert invoke(i) == i + 1
    path = tmp_path / "trace.json"
    profile.dump_chrome_trace(str(path))
    events = json.loads(path.read_text())
    kernels = [event for event in events if event["name"] == "cpp.compile.kernel"]
    assert len(kernels) == 5
    for a, b in zip(kernels, kernels[1:]):
        assert a["ts"] < b["ts"]
        assert a["ts"] + a["dur"] <= b["ts"] + 1
