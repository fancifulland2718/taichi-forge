"""Unified builds can discover a project without initializing it in the caller."""

import importlib
import sys

import pytest
import taichi_forge as ti
from taichi_forge.aot import _unified_package
from taichi_forge_build import export_indexed_library
from taichi_forge_runtime import ExecutionSession
from taichi_forge_runtime.aot import open_indexed_library


def test_discovery_names_stay_in_producer(tmp_path, monkeypatch):
    src = tmp_path / "src"
    pkg = src / "named_app"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("from .api import step\n")
    (pkg / "api.py").write_text("from .private import twice\ndef step(x): return twice(x) + 1\n")
    (pkg / "private.py").write_text("""import taichi_forge as ti
@ti.kernel
def twice(x: ti.i32) -> ti.i32:
    return 2 * x
""")
    options = dict(source_root=src, arch=["x64"], build_cache=tmp_path / "cache",
                   distribution=dict(name="example.app", exports=["named_app"], default="named_app"))
    before = sys.path.copy()
    first = export_indexed_library(["named_app", "named_app"], tmp_path / "first", **options)
    with monkeypatch.context() as guard:
        guard.setattr(_unified_package, "_spawn_worker", lambda *_: pytest.fail("unexpected production"))
        summary = ti.aot.export_package("named_app", tmp_path / "again", artifact_format="unified-bitcode-library",
                                        files_only=True, **options)
    assert summary["base"]["distribution"]["exports"] == {"named_app": "named_app"}
    assert "module_roots" not in summary["base"]
    assert open_indexed_library(tmp_path / "again").build_metadata()["module_roots"] == ["named_app"]
    assert sys.path == before
    assert not any(n == "named_app" or n.startswith("named_app.") for n in sys.modules)
    assert open_indexed_library(tmp_path / "again").document == first
    with ExecutionSession(mode="aot", arch="cpu", package_paths=[tmp_path / "again"]) as session:
        from named_app import step

        assert step(3) == 7
        with pytest.raises(ModuleNotFoundError):
            session.module("named_app.private")
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module("named_app.api")

    monkeypatch.syspath_prepend(str(src))
    try:
        app = importlib.import_module("named_app")
        options["build_cache"] = tmp_path / "cold"
        assert export_indexed_library(app, tmp_path / "imported", **options) == first
    finally:
        for name in ("named_app", "named_app.api", "named_app.private"):
            sys.modules.pop(name, None)


def test_named_discovery_requires_local_unambiguous_modules(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "named_app.py").write_text("raise AssertionError('caller imported application')")
    (src / "taichi.py").write_text("")
    out = tmp_path / "out"
    contract = dict(name="example", exports=["named_app"], default="named_app")
    with pytest.raises(TypeError, match="imported"):
        export_indexed_library("named_app", out, source_root=src)
    with pytest.raises(TypeError, match="imported"):
        export_indexed_library(["named_app", ti], out, source_root=src, distribution=contract)
    for name in ("Named_app", "../named_app", "taichi", "sys", "missing"):
        with pytest.raises(ValueError, match="Unknown application source module"):
            export_indexed_library(name, out, source_root=src, distribution=contract)
    (src / "named_app").mkdir()
    (src / "named_app/__init__.py").write_text("")
    with pytest.raises(ValueError, match="Ambiguous"):
        export_indexed_library("named_app", out, source_root=src, distribution=contract)
    assert not out.exists()
