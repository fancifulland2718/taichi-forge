"""Application publication is independent of numerical discovery."""

import importlib
import json
import sys

import pytest
import taichi_forge as ti
from taichi_forge_runtime import ExecutionSession
from taichi_forge_runtime.aot import Runtime, load_package, open_indexed_library


@pytest.fixture
def application(tmp_path, monkeypatch):
    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    names = ("dist_solver", "dist_query", "dist_internal")
    for name in names:
        monkeypatch.delitem(sys.modules, name, raising=False)
    (src / "dist_internal.py").write_text("""import taichi_forge as ti
@ti.kernel
def compute(x: ti.i32) -> ti.i32:
    return x * 3
""")
    (src / "dist_solver.py").write_text("""from dist_internal import compute
def step(x):
    return compute(x) + 1
""")
    (src / "dist_query.py").write_text("""import taichi_forge as ti
@ti.kernel
def query(x: ti.i32) -> ti.i32:
    return x + 4
""")
    roots = [importlib.import_module(name) for name in names]
    for name in names:
        sys.modules.pop(name, None)

    def build(label, order, exports, *, default="engine.solve", name="engine", cache=False):
        out = tmp_path / label
        contract = dict(name=name, exports=exports, default=default)
        ti.aot.export_package([roots[i] for i in order], out, source_root=src, arch=["x64"],
                              artifact_format="unified-bitcode-library", build_cache=cache, distribution=contract)
        return out

    return build


def test_distribution_keeps_private_host_and_public_aliases_separate(application):
    exports = {"engine.query": "dist_query", "engine.solve": "dist_solver", "short_solve": "dist_solver"}
    first = application("first", [0, 1], exports)
    second = application("second", [1, 0, 1, 2], dict(reversed(exports.items())))
    for path in (first, second):
        lib = open_indexed_library(path)
        assert lib.browse()["distribution"]["default"] == "engine.solve"
        assert not lib._sections
        assert lib.distribution["exports"] == exports
        assert lib.public_module("short_solve") == lib.public_module("engine.solve")
        assert lib.public_module("engine.query")["host"] == "host/dist_query.py"
        assert lib.public_module("engine.query")["scope"]["functions"] == {"query": 1}
        trace = lib.trace_public("engine.query", "query", "cpu")
        assert trace["definition"] == "dist_query.query"
        assert trace["storage"]["entry_locations"].keys() == trace["implementations"].keys()
        with pytest.raises(KeyError):
            lib.trace_public("engine.query", "dist_internal.compute", "cpu")
        assert "module_root" not in lib.section("context")
        assert "entry_module" not in lib.section("host")
        with Runtime("cpu") as rt, load_package(rt, path) as package:
            assert package.module("engine.query").query(1) == 5
            assert package._name + ".dist_solver" not in sys.modules
            assert package.host is package.module("short_solve")
            assert package.host.step(3) == 10
            with pytest.raises(ModuleNotFoundError):
                package.module("dist_internal")
        with ExecutionSession(mode="aot", arch="cpu", package_paths=[path]) as session:
            from engine import solve, query
            import short_solve
            assert solve.step(query.query(1)) == 16
            assert short_solve.step is solve.step
            with pytest.raises(ModuleNotFoundError):
                session.module("dist_internal")
    assert (first / "code.tcm").read_bytes() == (second / "code.tcm").read_bytes()


def test_distribution_revocation_and_ownership(application, tmp_path):
    aliases = {"engine.solve": "dist_solver", "engine.core": "dist_internal"}
    cache = tmp_path / "cache"
    old = application("old", [0, 1], aliases, cache=cache)
    current = application("current", [0, 1], {"engine.solve": "dist_solver"}, cache=cache)
    packet, installed = tmp_path / "edition.upd", tmp_path / "installed"
    previous = open_indexed_library(old)
    assert previous.trace_public("engine.core", "compute", "cpu")["implementations"]
    open_indexed_library(current).write_update(old, packet)
    previous.apply_update(packet, installed)
    with pytest.raises(KeyError):
        open_indexed_library(installed).public_module("engine.core")
    with ExecutionSession(mode="aot", arch="cpu", package_paths=[installed]) as session:
        assert session.module("engine.solve").step(4) == 13
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module("engine.core")
    with pytest.raises(ValueError, match="Ambiguous AOT distribution"):
        with ExecutionSession(mode="aot", arch="cpu", package_paths=[old, current]):
            pass
    peer = application("peer", [0, 1], {"engine.solve": "dist_query"}, name="peer")
    with ExecutionSession(mode="aot", arch="cpu", package_paths=[current, peer]) as session:
        with pytest.raises(ValueError, match="Ambiguous AOT package"):
            session.module("engine.solve")
    with pytest.raises(ValueError, match="default"):
        application("invalid", [0], {})
    with pytest.raises(ValueError, match="Unresolved public Host module"):
        application("missing", [0], {"engine.solve": "missing"})
    data = json.loads((current / "package.json").read_bytes())
    data["distribution"]["exports"]["engine.solve"] = "dist_internal"
    (current / "package.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Changed distribution"):
        open_indexed_library(current).discovery_manifest("x64")


def test_independent_distributions_can_retain_the_same_private_modules(application):
    first = application("solver", [0, 1], {"engine.solve": "dist_solver"})
    second = application("reader", [1, 0], {"engine.read": "dist_query"}, name="reader", default="engine.read")
    with ExecutionSession(mode="aot", arch="cpu", package_paths=[second, first]) as session:
        from engine import solve, read

        assert solve.step(read.query(2)) == 19
        assert set(session.loaded_packages) == {first, second}
        with pytest.raises(ModuleNotFoundError):
            session.module("dist_solver")
    doc = (first / "package.json").read_text()
    (first / "package.json").write_text(doc.replace('"engine.solve":', '"engine.solve":"dist_query","engine.solve":'))
    with pytest.raises(ValueError):
        with ExecutionSession(mode="aot", arch="cpu", package_paths=[first]):
            pass


def test_original_module_names_need_no_alias_table(application):
    names = ["dist_query", "dist_solver"]
    path = application("direct", [1, 0], names, default="dist_solver")
    lib = open_indexed_library(path)
    assert lib.browse()["exports"] == names
    with Runtime("cpu") as rt, load_package(rt, path) as package:
        assert package.host is package.module("dist_solver")
        assert package.host.step(package.module("dist_query").query(1)) == 16
        with pytest.raises(ModuleNotFoundError):
            package.module("dist_internal")
