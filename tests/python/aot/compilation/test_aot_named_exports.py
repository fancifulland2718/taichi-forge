"""Exercise private numerical selection independently of normal discovery."""
import importlib
import json
import sys

import pytest
import taichi_forge as ti
from taichi_forge.aot._named_exports import PackageExportError, _NamedExports
from taichi_forge_runtime.aot import Runtime, load_package


PLAIN = """import taichi_forge as ti

@ti.kernel
def plain(x: ti.i32) -> ti.i32:
    return x + 1

def wrapper(x):
    return plain(x)
"""

MODEL = PLAIN + """
@ti.kernel
def tune(x: ti.i32, scale: ti.template()) -> ti.i32:
    return x * scale
"""


@pytest.fixture
def model(tmp_path, monkeypatch):
    src = tmp_path / "src"
    src.mkdir()
    path = src / "named_filters.py"
    monkeypatch.syspath_prepend(str(src))
    monkeypatch.delitem(sys.modules, path.stem, raising=False)

    def reload(source):
        sys.modules.pop(path.stem, None)
        path.write_text(source, encoding="utf8")
        return importlib.import_module(path.stem)

    try:
        yield src, reload
    finally:
        sys.modules.pop(path.stem, None)


def test_request_validation(model, tmp_path):
    src, reload = model
    mod = reload(MODEL)
    writer = _NamedExports(mod)
    for args in (None, {}, {"x": 2}, {"scale": 2, "x": 3}):
        with pytest.raises(PackageExportError, match="exactly"):
            writer.add_kernel(mod.tune, args)
    for value in (float("nan"), float("inf"), object(), (1,)):
        with pytest.raises(PackageExportError, match="finite"):
            writer.add_kernel(mod.tune, {"scale": value})
    for name in ("plain", "wrapper", "ti", "for", "_hidden", "a.b", ""):
        with pytest.raises(PackageExportError):
            writer.add_kernel(mod.tune, {"scale": 1}, name)
    writer.add_kernel(mod.tune, {"scale": 2}, "double")
    for scale in (2, 3):
        with pytest.raises(PackageExportError, match="Duplicate"):
            writer.add_kernel(mod.tune, {"scale": scale}, "double")
    mod.tune = mod.plain
    with pytest.raises(PackageExportError, match="changed"):
        writer._export(tmp_path / "stale", source_root=src)


def test_named_selection_is_local_to_one_delivery(model, tmp_path):
    src, reload = model
    mod = reload(PLAIN)
    cache = tmp_path / "cache"
    opts = dict(arch=[ti.cpu], source_root=src, build_cache=cache)
    writer = _NamedExports(mod)
    writer.add_kernel(mod.plain, name="increment")
    for label in ("first", "default", "last"):
        dest = tmp_path / label
        if label == "default":
            ti.aot.export_package(mod, dest, artifact_format="unified-bc-library", **opts)
        else:
            writer._export(dest, **opts)
        with Runtime("cpu") as rt, load_package(rt, dest) as pkg:
            if label == "default":
                assert pkg.host.wrapper(2) == pkg.host.plain(2) == 3
                assert not hasattr(pkg.host, "increment")
            else:
                assert pkg.host.increment(2) == 3
                assert not hasattr(pkg.host, "wrapper")
                assert not hasattr(pkg.host, "plain")


def test_named_rebinding_and_body_changes(model, tmp_path):
    src, reload = model
    edited = MODEL.replace("x * scale", "x * scale + 1")
    cache = tmp_path / "cache"
    try:
        for label, source, scales in (
            ("initial", MODEL, (2, 3)),
            ("alias", MODEL, (2, 3, 3)),
            ("swap", MODEL, (3, 2)),
            ("edit", edited, (3, 2)),
            ("combined", MODEL, (2, 3)),
            ("clean", edited, (3, 2)),
        ):
            ti.init(arch=ti.cpu, offline_cache=False, enable_fallback=False)
            mod = reload(source)
            extra = int(source == edited)
            assert mod.tune(4, 7) == 28 + extra
            writer = _NamedExports(mod)
            names = ("one", "two", "also")
            for name, scale in zip(names, scales):
                writer.add_kernel(mod.tune, {"scale": scale}, name)
            dest = tmp_path / label
            if label == "combined":
                # Test rebinding and changing the body, not a publication hit.
                (tmp_path / "initial").rename(tmp_path / "retired")
            if label == "clean":
                cache = tmp_path / "fresh"
            data = writer._export(dest, source_root=src, build_cache=cache, arch=[ti.cpu])
            assert len(data["base"]["entries"]) == 2
            assert mod.tune(4, 11) == 44 + extra
            ti.reset()
            stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
            if label in ("alias", "swap"):
                assert stats["rebuilt_public_root"] == mod.__name__
                assert stats["unified_root_emissions"] == 0
            if label == "combined":
                assert stats["rebuilt_public_root"] == mod.__name__
                assert stats["unified_root_emissions"] == 2
            if label == "edit":
                assert stats["rebuilt_kernel"] == mod.__name__ + ".tune"
                assert stats["unified_root_emissions"] == 2
            with Runtime("cpu") as rt, load_package(rt, dest) as pkg:
                for name, scale in zip(names, scales):
                    assert getattr(pkg.host, name)(4) == 4 * scale + extra
                assert hasattr(pkg.host, "also") == (label == "alias")
                for name in ("plain", "wrapper", "tune"):
                    assert not hasattr(pkg.host, name)
    finally:
        ti.reset()
    for name in ("code.tcm", "package.json"):
        assert (tmp_path / "combined" / name).read_bytes() == (tmp_path / "retired" / name).read_bytes()
        assert (tmp_path / "edit" / name).read_bytes() == (tmp_path / "clean" / name).read_bytes()
