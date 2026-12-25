"""Vulkan recursion budgets at the point where SPIR-V is generated."""

import pytest

import taichi_forge as ti
from taichi_forge_runtime.aot import AotError, Runtime, load_package

from tests import test_utils
from tests.python.aot_package.support.fixtures import _source_package


_SOURCE = """
import taichi_forge as ti

@ti.real_func
def total(n: ti.i32, x: ti.f32) -> ti.f32:
    if n <= 0:
        return 1.0
    return x + total(n - 1, x + 1.0)

@ti.kernel
def run(n: ti.i32) -> ti.f32:
    return total(n, 0.25)
"""


def _check(run, sync, capacity, error):
    # One saved f32 per level. The sum is exact for the test inputs.
    assert run(capacity) == 1 + capacity * (capacity - 1) / 2 + capacity / 4
    sync()
    with pytest.raises(error, match=rf"real_func stack overflow.*capacity {capacity} "):
        run(capacity + 1)
        sync()
    assert run(2) == 2.5
    sync()


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_stack_limit_device_export_and_cache(tmp_path, monkeypatch, capsys):
    package = _source_package(tmp_path, monkeypatch, _SOURCE, initializer="from .model import run\n")
    monkeypatch.setenv("TI_AOT_BUILD_LOG", "1")
    cache = tmp_path / "cache"
    for limit in (67, 8192):
        ti.init(arch=ti.vulkan, enable_fallback=False, offline_cache=True,
                offline_cache_file_path=str(tmp_path / "objects"), vulkan_stack_limit=limit)
        assert ti.cfg.vulkan_stack_limit == limit
        _check(package.run, ti.sync, limit // 4, RuntimeError)
        sdk = tmp_path / str(limit)
        capsys.readouterr()
        ti.aot.export_package(package.model, sdk, artifact_format="vulkan-spirv", build_cache=cache)
        assert "whole package reused" not in capsys.readouterr().err
        repeated = tmp_path / f"{limit}-repeat"
        ti.aot.export_package(package.model, repeated, artifact_format="vulkan-spirv", build_cache=cache)
        assert "whole package reused" in capsys.readouterr().err
        assert (sdk / "code.tcm").read_bytes() == (repeated / "code.tcm").read_bytes()
        ti.reset()
        # A device package already contains the frame arrays. Neither the
        # compiler environment nor an unrelated active program may resize them.
        with monkeypatch.context() as env:
            env.setenv("TI_VULKAN_STACK_LIMIT", "12")
            with Runtime("vulkan") as runtime, load_package(runtime, repeated) as code:
                _check(code.module("definition_fixture.model").run, runtime.wait, limit // 4, AotError)


@test_utils.test(arch=ti.vulkan, offline_cache=False, vulkan_stack_limit=100)
def test_vulkan_stack_limit_unified_consumer(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, _SOURCE, initializer="from .model import run\n")
    sdk = tmp_path / "sdk"
    ti.aot.export_package(package.model, sdk, arch=ti.vulkan, artifact_format="unified-bc-library")
    monkeypatch.setenv("TI_VULKAN_STACK_LIMIT", "12")
    with ti.aot.borrow_runtime() as runtime, load_package(runtime, sdk) as code:
        _check(code.module("definition_fixture.model").run, runtime.wait, 25, AotError)
    ti.reset()
    # Unified Prepare must key its own compilation by the consumer policy.
    monkeypatch.setenv("TI_OFFLINE_CACHE", "1")
    monkeypatch.setenv("TI_OFFLINE_CACHE_FILE_PATH", str(tmp_path / "consumer-cache"))
    for limit in (256, 36):
        monkeypatch.setenv("TI_VULKAN_STACK_LIMIT", str(limit))
        with Runtime("vulkan") as runtime, load_package(runtime, sdk) as code:
            _check(code.module("definition_fixture.model").run, runtime.wait, limit // 4, AotError)


@test_utils.test(arch=ti.vulkan, offline_cache=False, vulkan_stack_limit=3)
def test_vulkan_stack_limit_requires_one_frame(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, _SOURCE, initializer="from .model import run\n")

    @ti.real_func
    def tail(n: ti.i32, acc: ti.i32) -> ti.i32:
        if n <= 0:
            return acc
        return tail(n - 1, acc + n)

    @ti.kernel
    def folded(n: ti.i32) -> ti.i32:
        return tail(n, 0)

    assert folded(4096) == 4096 * 4097 // 2
    with pytest.raises(RuntimeError, match="vulkan_stack_limit=3.*4 bytes required"):
        package.run(1)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_vulkan_stack_limit_only_partitions_vulkan_cache():
    from taichi_forge._lib import core
    from taichi_forge.lang import impl

    cfg = impl.current_cfg()
    caps = impl.get_runtime().prog.get_device_caps()
    for aot in (False, True):
        cfg.vulkan_stack_limit = 0
        baseline = core._build_cache_config_key(cfg, caps, aot)
        cfg.vulkan_stack_limit = 16384
        changed = core._build_cache_config_key(cfg, caps, aot)
        assert (baseline != changed) == (cfg.arch == ti.vulkan)
