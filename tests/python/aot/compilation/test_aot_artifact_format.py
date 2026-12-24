import importlib
import json
import sys
from zipfile import ZipFile

import pytest
import taichi_forge as ti
from taichi_forge_runtime.aot import load_package

from tests import test_utils


@pytest.mark.parametrize("legacy, qualified", [
    ("bc", "x64-bitcode"), ("bc-library", "x64-bitcode-library"),
])
@test_utils.test(arch=ti.x64, offline_cache=True)
def test_qualified_package_format_reuses_legacy_cache(tmp_path, monkeypatch, legacy, qualified):
    from taichi_forge.aot import _package

    ti.lang.impl.current_cfg().offline_cache_file_path = str(tmp_path / "cache")
    source = tmp_path / "source"
    source.mkdir()
    (source / "format_fixture.py").write_text(
        "import taichi_forge as ti\n"
        "@ti.kernel\ndef run(value: ti.i32) -> ti.i32:\n    return value + 7\n"
    )
    monkeypatch.syspath_prepend(str(source))
    monkeypatch.delitem(sys.modules, "format_fixture", raising=False)
    model = importlib.import_module("format_fixture")
    cold, warm = tmp_path / "cold", tmp_path / "warm"
    ti.aot.export_package(model, cold, arch="x64", artifact_format=legacy)
    with monkeypatch.context() as guard:
        guard.setattr(_package, "_preflight_package", lambda *a, **kw: pytest.fail("cache miss after format rename"))
        ti.aot.export_package(model, warm, arch="x64", artifact_format=qualified)
        # A qualified target must be checked even when its encoding has a warm cache.
        mismatch = "cuda-bitcode" if legacy == "bc" else "cuda-bitcode-library"
        with pytest.raises(ti.TaichiRuntimeError, match="requires arch=cuda"):
            ti.aot.export_package(model, tmp_path / "mismatch", arch="x64", artifact_format=mismatch)
    assert (cold / "code.tcm").read_bytes() == (warm / "code.tcm").read_bytes()
    with ZipFile(warm / "code.tcm") as archive:
        assert json.loads(archive.read("aot_metadata.json"))["kernel_format"] == legacy
    with ti.aot.borrow_runtime() as runtime, load_package(runtime, warm) as loaded:
        assert loaded.module("format_fixture").run(5) == 12


@test_utils.test(arch=ti.x64, offline_cache=False)
def test_qualified_module_target_is_explicit(monkeypatch):
    def unexpected_builder():
        pytest.fail("mismatched format reached resource finalization")

    monkeypatch.setattr(ti.lang.impl.get_runtime(), "_finalize_root_fb_for_aot", unexpected_builder)
    for name in ("arm64-bitcode", "cuda-bitcode", "cuda-bitcode-library", "cuda-ptx", "cuda-cubin", "vulkan-spirv"):
        with pytest.raises(ti.TaichiRuntimeError, match="export target is x64"):
            ti.aot.Module(artifact_format=name)
    for name in ("x86-bitcode", "arm64-bitcode-library"):
        with pytest.raises(ValueError, match="AOT artifact_format must be"):
            ti.aot.Module(artifact_format=name)


@test_utils.test(arch=ti.x64, offline_cache=False)
def test_qualified_unified_package_keeps_consumer_target_list(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "unified_format_fixture.py").write_text(
        "import taichi_forge as ti\n"
        "@ti.kernel\ndef run(value: ti.i32) -> ti.i32:\n    return value * 3\n"
    )
    monkeypatch.syspath_prepend(str(source))
    monkeypatch.delitem(sys.modules, "unified_format_fixture", raising=False)
    model = importlib.import_module("unified_format_fixture")
    output = tmp_path / "package"
    ti.aot.export_package(model, output, arch=["x64"], source_root=source,
                          artifact_format="unified-bitcode-library", build_cache=None)
    with ZipFile(output / "code.tcm") as archive:
        assert "unified_llvm.json" in archive.namelist()
    with ti.aot.borrow_runtime() as runtime, load_package(runtime, output) as loaded:
        assert loaded.module("unified_format_fixture").run(5) == 15
