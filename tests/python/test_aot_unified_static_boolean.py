"""Portable short-circuit selections must lose unreachable device-only loops."""

import importlib
import sys

import numpy as np
import taichi_forge as ti
from taichi_forge_runtime.aot import Runtime, load_package
from tests import test_utils


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_unified_short_circuit_folds_device_ranges_and_preserves_integer_values(tmp_path, monkeypatch):
    name = "portable_boolean_fixture"
    (tmp_path / (name + ".py")).write_text("""
import taichi_forge as ti

@ti.data_oriented
class Sweep:
    def __init__(self, active, policy):
        self.active, self.policy = active, policy
        scope = ti.experimental.ResourceScope(self)
        scope.static("active", choices=(False, True))
        scope.value("policy", ti.i32, affects_plan=True)
        scope.out = scope.field(ti.i32, shape=32)

    @ti.kernel
    def update(self):
        if ti.static(ti.lang.impl.current_cfg().arch == ti.cuda and True and self.active):
            ti.loop_config(block_dim=32)
            for i in range(32):
                self.out[i] = ti.simt.warp.any_nonzero(ti.u32(0xFFFFFFFF), ti.cast(i != 0, ti.i32))
        else:
            for i in range(32):
                self.out[i] = i + ti.static(self.policy or 7) + ti.static(self.policy > 0 or -4)

    @ti.kernel
    def reverse(self):
        if ti.static(ti.lang.impl.current_cfg().arch != ti.cuda or False or not self.active):
            for i in range(32):
                self.out[i] = i + ti.static(self.policy and -9) + ti.static(self.policy > 0 and 8)
        else:
            ti.loop_config(block_dim=32)
            for i in range(32):
                self.out[i] = ti.simt.warp.all_nonzero(ti.u32(0xFFFFFFFF), ti.cast(i == 0, ti.i32))
""", encoding="utf8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, name, raising=False)
    source = importlib.import_module(name)
    sdk = tmp_path / "sdk"
    # No instance or sample call is needed to produce either definition.
    manifest = ti.aot.export_package(source, sdk, artifact_format="unified-bitcode-library")
    assert len(manifest["base"]["entries"]) == 2
    ti.reset()
    with Runtime("x64") as runtime, load_package(runtime, sdk) as code:
        for active, policy in ((False, -3), (True, 0), (True, 5)):
            owner = code.host.Sweep(active, policy)
            owner.update()
            expected = np.arange(32) + (policy or 7) + (policy > 0 or -4)
            np.testing.assert_array_equal(owner.out.to_numpy(), expected)
            builder = code.graph_builder()
            builder.dispatch(owner.reverse)
            graph = builder.compile()
            try:
                graph.run({})
                expected = np.arange(32) + (policy and -9) + (policy > 0 and 8)
                np.testing.assert_array_equal(owner.out.to_numpy(), expected)
            finally:
                graph.close()
