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
    names = ("dist_solver", "dist_query", "dist_internal", "dist_math")
    for name in names:
        monkeypatch.delitem(sys.modules, name, raising=False)
    (src / "dist_math.py").write_text("""import taichi_forge as ti
@ti.func
def triple(x):
    return x * 3
""")
    (src / "dist_internal.py").write_text("""import taichi_forge as ti
from dist_math import triple
@ti.kernel
def compute(x: ti.i32) -> ti.i32:
    return triple(x)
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


def test_session_skips_unrelated_wheel_paths_and_rediscovers_installed_packages(application, monkeypatch, tmp_path):
    from importlib import metadata

    target = application("sdk,local", [0], {"engine.solve": "dist_solver"})
    info = tmp_path / "sdk-1.dist-info"
    info.mkdir()
    record = info / "RECORD"
    record.write_text("ordinary/file.py,,1\n", encoding="utf8")
    wheel = metadata.PathDistribution(info)

    class Provider(metadata.PathDistribution):
        @property
        def files(self):
            return [metadata.PackagePath("sdk,local/package.json")]

    installed = [wheel]
    monkeypatch.setattr(metadata, "distributions", lambda: iter(installed))
    with monkeypatch.context() as check:
        check.setattr(metadata.PathDistribution, "files", property(lambda self: pytest.fail("expanded unrelated wheel")))
        with pytest.raises(ModuleNotFoundError, match="No definition packages"):
            with ExecutionSession(mode="aot", arch="cpu"):
                pass

    # A new edition can appear between sessions. Quoted names still use
    # importlib's full CSV reader and retain normal validation on discovery.
    record.write_text('"sdk,local/package.json",,\n', encoding="utf8")
    with ExecutionSession(mode="aot", arch="cpu") as session:
        assert session.module("engine.solve").step(2) == 7
        assert session.loaded_packages == (target,)
    record.write_text("ordinary/file.py,,1\n", encoding="utf8")
    installed.append(Provider(info))
    with ExecutionSession(mode="aot", arch="cpu") as session:
        assert session.module("engine.solve").step(3) == 10
    (target / "package.json").write_bytes(b"{")
    with pytest.raises(ValueError, match="Cannot read package manifest"):
        with ExecutionSession(mode="aot", arch="cpu"):
            pass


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


def test_public_imports_share_live_host_state_only_within_their_package(application, tmp_path):
    src = tmp_path / "src/dist_solver.py"
    src.write_text(src.read_text() + """
factor = 1
lookups = []
def __getattr__(key):
    lookups.append(key)
    if key == "current":
        return factor
    raise AttributeError(key)

def configure(value):
    global factor
    factor = value

def execute(x):
    return step(x) * factor
""")
    routes = {"engine.solve": "dist_solver", "short_solve": "dist_solver"}
    first = application("first", [0], routes)
    second = application("second", [0], {"other.solve": "dist_solver"}, name="other", default="other.solve")
    for _ in range(2):
        with ExecutionSession(mode="aot", arch="cpu", package_paths=[first, second]) as session:
            from engine import solve
            import short_solve
            import other.solve as peer

            owner = session.module("short_solve")
            assert solve.__name__ == "engine.solve" and short_solve.__spec__.name == "short_solve"
            assert solve.factor == short_solve.factor == 1
            assert "__all__" not in owner.lookups
            assert solve.current == 1
            solve.configure(4)
            assert short_solve.factor == owner.factor == 4
            assert solve.current == 4
            assert vars(solve)["factor"] == 4
            short_solve.factor = 3
            assert solve.execute(2) == 21 and peer.execute(2) == 7
            owner.factor = 2
            assert solve.factor == short_solve.factor == 2
            solve.extra = 5
            assert short_solve.extra == 5 and "extra" in dir(short_solve)
            del short_solve.extra
            assert not hasattr(solve, "extra") and not hasattr(owner, "extra")
            exports = {}
            exec("from short_solve import *", exports)
            assert exports["factor"] == 2 and exports["step"] is solve.step


def test_only_publication_changes_skip_production(application, tmp_path, monkeypatch):
    from taichi_forge.aot import _unified_package

    def inventory(root):
        return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}

    cache = tmp_path / "cache"
    private = {"engine.solve": "dist_solver"}
    public = dict(private, math_alias="dist_math")
    first = application("initial", [0, 1], public, cache=cache)
    clean = application("cold", [0, 1], private, cache=tmp_path / "clean")
    native = cache / "unified/latest.json"
    original = native.read_bytes()

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected full producer")

    monkeypatch.setattr(_unified_package, "_spawn_worker", unexpected)
    old = open_indexed_library(first)
    assert "dist_math" not in old.discovery_manifest("x64").get("jit_dependency_modules", [])
    assert "dist_math" in old.section("host")["jit_dependency_modules"]
    second = application("second", [1, 0], private, cache=cache)
    new = open_indexed_library(second)
    assert "dist_math" in new.discovery_manifest("x64")["jit_dependency_modules"]
    assert inventory(second) == inventory(clean)
    for i in range(6):
        application(f"edition{i}", [0, 1], dict(private, extra="dist_query"), default="extra",
                    name=f"edition{i}", cache=cache)
    pins = list(cache.rglob("producer-*-1"))
    assert len(pins) == 1
    with monkeypatch.context() as guard:
        from taichi_forge_build import FrozenBuildCache

        guard.setattr(FrozenBuildCache, "_republish", unexpected)
        restored = application("rollback", [0, 1], dict(private, extra="dist_query"), default="extra",
                               name="edition3", cache=cache)
        assert inventory(restored) == inventory(tmp_path / "edition3")
    assert native.read_bytes() == original
    source = tmp_path / "src/dist_math.py"
    source.write_text(source.read_text().replace("x * 3", "x * 5"))
    edited = application("edited", [0, 1], dict(private, extra="dist_query"), default="extra",
                         name="edition3", cache=cache)
    with Runtime("cpu") as rt, load_package(rt, edited) as package:
        assert package.host.query(1) == 5
        assert package.module("engine.solve").step(4) == 21


def test_discovery_starts_track_the_current_import_audit(application, tmp_path, monkeypatch):
    from taichi_forge.aot import _unified_package

    monkeypatch.setenv("TI_OFFLINE_CACHE", "1")
    monkeypatch.setenv("TI_OFFLINE_CACHE_FILE_PATH", str(tmp_path / "index"))
    routes = {"engine.solve": "dist_solver"}
    initial = application("initial", [0, 1], routes, cache=True)
    clean = application("clean", [3, 1, 0], routes, cache=tmp_path / "cold")

    def inventory(directory):
        return {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()}

    def unexpected(*args, **kwargs):
        pytest.fail("discovery-only update invoked the compiler")

    monkeypatch.setattr(_unified_package, "_spawn_worker", unexpected)
    extra = application("extra", [0, 3, 1, 3], routes, cache=True)
    assert inventory(extra) == inventory(clean)
    before = open_indexed_library(initial)
    after = open_indexed_library(extra)
    assert after.build_metadata()["module_roots"] == ["dist_math", "dist_query", "dist_solver"]
    sections = before.document["sections"]
    assert [k for k in sections if sections[k] != after.document["sections"][k]] == ["provenance"]
    assert before.distribution == after.distribution
    for label, order in (("internal", [0, 1, 2]), ("both", [0, 1, 2, 3]), ("solver", [0, 1])):
        path = application(label, order, dict(routes, alt="dist_query"), cache=True)
        lib = open_indexed_library(path)
        assert len(lib.build_metadata()["module_roots"]) == len(order)
        assert lib.document["tcm_sha256"] == before.document["tcm_sha256"]
        assert lib.public_module("alt")["source"] == "dist_query"
    assert len(list((tmp_path / "index").rglob("source-export/last-build"))) == 1


def test_same_roots_refresh_import_sites_without_production(application, tmp_path, monkeypatch):
    from taichi_forge.aot import _unified_package

    routes = {"engine.solve": "dist_solver"}
    cache = tmp_path / "cache"
    old = application("before", [0], routes, cache=cache)
    solver = tmp_path / "src/dist_solver.py"
    solver.write_text("# module documentation\n\n" + solver.read_text())
    with monkeypatch.context() as guard:
        guard.setattr(_unified_package, "_spawn_worker", lambda *_: pytest.fail("unexpected production"))
        moved = application("moved", [0], routes, cache=cache)
    clean = application("clean", [0], routes, cache=tmp_path / "cold")
    lib = open_indexed_library(moved)
    assert lib.document == open_indexed_library(clean).document
    edges = lib.build_metadata()["dependencies"]["import_edges"]
    assert [e["line"] for e in edges if e["importer"] == "dist_solver"] == [3]
    initial = open_indexed_library(old).document
    assert initial["tcm_sha256"] == lib.document["tcm_sha256"]
    assert {k for k, v in initial["sections"].items() if lib.document["sections"][k] != v} == {"provenance"}


def test_discovery_and_helper_change_reuse_only_verified_consumers(application, tmp_path, monkeypatch):
    from taichi_forge.aot import _unified_package

    cache = tmp_path / "cache"
    routes = {"engine.solve": "dist_solver"}
    application("initial", [0, 1, 2], routes, cache=cache)
    src = tmp_path / "src/dist_math.py"
    src.write_text(src.read_text().replace("x * 3", "x * 9"))
    routes["lookup"] = "dist_query"
    with monkeypatch.context() as guard:
        guard.setattr(_unified_package, "_spawn_worker", lambda *_: pytest.fail("unexpected full production"))
        new = application("new", [0, 1, 3], routes, cache=cache)
        stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
        assert stats["standalone_value_functions"] == ["dist_math.triple"]
        assert not stats["unified_root_emissions"]
    clean = application("clean", [0, 1, 3], routes, cache=tmp_path / "cold")
    assert open_indexed_library(new).build_metadata() == open_indexed_library(clean).build_metadata()
    for path in (new, clean):
        with Runtime("cpu") as rt, load_package(rt, path) as pkg:
            assert pkg.host.step(pkg.module("lookup").query(1)) == 46
            with pytest.raises(ModuleNotFoundError):
                pkg.module("dist_math")


def test_rediscovery_and_structural_edit_preserve_unrelated_entries(application, tmp_path, monkeypatch):
    from taichi_forge.aot import _unified_package

    cache = tmp_path / "cache"
    routes = {"engine.solve": "dist_solver", "lookup": "dist_query"}
    first = application("first", [0, 1], routes, cache=cache)
    query = tmp_path / "src/dist_query.py"
    query.write_text(query.read_text().replace("def query(", "def revised(").replace("x + 4", "x + 11"))
    with monkeypatch.context() as guard:
        guard.setattr(_unified_package, "_spawn_worker", lambda *_: pytest.fail("unexpected full production"))
        current = application("current", [3, 0, 1], routes, cache=cache)
        stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
        assert stats["rebuilt_public_root"] == "dist_query"
        assert stats["unified_root_emissions"] == 1
    clean = application("clean", [0, 1, 3], routes, cache=tmp_path / "cold")
    kept = open_indexed_library(first).implementations("dist_internal.compute")
    for path in (current, clean):
        lib = open_indexed_library(path)
        assert lib.implementations("dist_internal.compute") == kept
        assert lib.build_metadata() == open_indexed_library(clean).build_metadata()
        with Runtime("cpu") as rt, load_package(rt, path) as pkg:
            assert pkg.host.step(pkg.module("lookup").revised(1)) == 37
            assert not hasattr(pkg.module("lookup"), "query")


def test_independent_declaration_tail_rechecks_routes(application, tmp_path, monkeypatch):
    from taichi_forge.aot import _unified_package

    cache = tmp_path / "cache"
    routes = {"engine.solve": "dist_solver"}
    application("initial", [0], routes, cache=cache)
    producer = _unified_package._spawn_worker
    calls = []

    def observe(request):
        calls.append([name for name, _ in request["roots"]])
        return producer(request)

    monkeypatch.setattr(_unified_package, "_spawn_worker", observe)
    extended = dict(routes, lookup="dist_query")
    expanded = application("expanded", [1, 0], extended, cache=cache)
    assert not calls
    stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
    assert stats["rebuilt_modules"] == ["dist_query"]
    assert stats["unified_root_emissions"] == 1
    reduced = application("reduced", [0, 2], routes, cache=cache)
    assert not calls
    stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
    assert stats["retired_modules"] == ["dist_query"]
    assert stats["unified_root_emissions"] == 0
    assert not (reduced / "host/dist_query.py").exists()
    assert open_indexed_library(reduced).build_metadata()["module_roots"] == ["dist_internal", "dist_solver"]
    cold = application("cold", [2, 0], routes, cache=tmp_path / "cold-cache")
    assert open_indexed_library(reduced).build_metadata() == open_indexed_library(cold).build_metadata()
    with Runtime("cpu") as rt, load_package(rt, reduced) as pkg:
        assert pkg.host.step(3) == 10
        with pytest.raises(ModuleNotFoundError):
            pkg.module("lookup")
    clean = application("expanded-cold", [0, 1], extended, cache=tmp_path / "expanded-cache")
    assert open_indexed_library(expanded).document == open_indexed_library(clean).document
    calls.clear()
    with pytest.raises(ValueError, match="Unresolved public Host module"):
        application("invalid", [0, 2], extended, cache=cache)
    assert calls[-1] == ["dist_internal", "dist_solver"]
    assert not (tmp_path / "invalid").exists()
    with Runtime("cpu") as rt, load_package(rt, expanded) as pkg:
        assert pkg.host.step(pkg.module("lookup").query(1)) == 16


@pytest.mark.parametrize("change", ["initialization", "simultaneous", "dynamic"])
def test_discovery_extension_requires_an_independent_import_suffix(application, tmp_path, monkeypatch, change):
    from taichi_forge.aot import _unified_package

    src = tmp_path / "src"
    query = src / "dist_query.py"
    solver = src / "dist_solver.py"
    if change == "initialization":
        query.write_text("probe = tuple(range(4))\n" + query.read_text())
    if change == "dynamic":
        solver.write_text("import importlib\nimportlib.import_module('dist_' + 'query')\n" + solver.read_text())
    cache = tmp_path / "cache"
    routes = {"engine.solve": "dist_solver"}
    application("initial", [0], routes, cache=cache)
    if change == "simultaneous":
        query.write_text(query.read_text().replace("x + 4", "x + 5"))
    producer = _unified_package._spawn_worker
    calls = []

    def observe(request):
        calls.append([name for name, _ in request["roots"]])
        return producer(request)

    monkeypatch.setattr(_unified_package, "_spawn_worker", observe)
    expanded = application("expanded", [1, 0], dict(routes, lookup="dist_query"), cache=cache)
    assert calls == [["dist_query", "dist_solver"]]
    with Runtime("cpu") as rt, load_package(rt, expanded) as pkg:
        assert pkg.module("lookup").query(2) == (7 if change == "simultaneous" else 6)


def test_host_dimensions_compose_with_shared_computation(tmp_path, monkeypatch):
    from taichi_forge.aot import _unified_package

    src = tmp_path / "src"
    src.mkdir()
    helper = src / "value.py"
    helper.write_text("""import taichi_forge as ti
@ti.func
def scale(x):
    return x * 2
""")
    template = """import taichi_forge as ti
from value import scale

@ti.data_oriented
class State:
    def __init__(self, n):
        self.size = n
        scope = ti.experimental.ResourceScope(self)
        scope.out = scope.field(ti.i32, shape=scope.dim("size"), initialization="zero")

    @ti.kernel
    def step(self, x: ti.i32):
        for i in range(self.size):
            self.out[i] = scale(i+x)

    @ti.kernel
    def read(self, i: ti.i32) -> ti.i32:
        return self.out[i]

def make():
    return State(n=4)
"""
    cache = tmp_path / "cache"

    def export(label, source, cache=cache):
        (src / "state.py").write_text(source)
        out = tmp_path / label
        ti.aot.export_package(["state"], out, source_root=src, arch=["x64"], files_only=True,
                              artifact_format="unified-bc-library", build_cache=cache,
                              distribution=dict(name="solver", exports={"flow": "state"}, default="flow"))
        return out, json.loads((cache / "unified/latest.json").read_bytes())["produce"]

    initial, _ = export("initial", template)
    with monkeypatch.context() as guard:
        guard.setattr(_unified_package, "_spawn_worker", lambda *_: pytest.fail("unexpected full production"))
        resized, stats = export("resized", template.replace("n=4", "n=7"))
        assert (initial / "code.tcm").read_bytes() == (resized / "code.tcm").read_bytes()
        assert stats["compiled_definitions"] == [] and stats["value_function_emissions"] == 0
        helper.write_text(helper.read_text().replace("x * 2", "x * 3"))
        both = template.replace("n=4", "n=9")
        edited, stats = export("both", both)
        assert stats["standalone_value_functions"] == ["value.scale"]
        assert stats["value_function_emissions"] == 1 and stats["unified_root_emissions"] == 0
        assert stats["helper_caller_relinks"] == 0
        # Changing the declaration itself must run the structural producer.
        rebound, stats = export("rebound", both.replace("self.size = n", "self.size = n + 1"))
        assert stats["rebuilt_public_root"] == "state"

    clean, _ = export("clean", both, tmp_path / "empty")
    for path, size, factor in [(resized, 7, 2), (edited, 9, 3), (clean, 9, 3), (rebound, 10, 3)]:
        with Runtime("cpu") as rt, load_package(rt, path) as pkg:
            first, second = pkg.host.make(), pkg.host.make()
            assert first.size == size
            first.step(2)
            assert first.read(size - 1) == (size + 1) * factor
            assert second.read(0) == 0


def test_dimension_projection_needs_a_local_declared_dimension(tmp_path, monkeypatch):
    import ast
    import hashlib
    from taichi_forge_build import _indexed
    from taichi_forge_build._host_arguments import projected_kernel_calls

    host = tmp_path / "host"
    host.mkdir()
    edges = []
    slot = {"kind": "dimension"}

    class Reader:
        def build_metadata(self):
            return {"dependencies": {"import_edges": edges}}

        def section(self, name):
            assert name == "resources"
            return {"owners": {"flow.State": {"size": slot}}}

    monkeypatch.setattr(_indexed, "IndexedLibrary", lambda path: Reader())

    def project(value="7", params="", extra="", assign="n"):
        source = f"""@_forge_package_runtime.managed_class
class State:
    def __init__(self, n):
        self.size = {assign}
def make({params}):
    return State(4)
{extra}
"""
        (host / "flow.py").write_text(source)
        digest = hashlib.sha256(ast.dump(ast.parse(source)).encode()).hexdigest()
        revised = source.replace("State(4)", f"State({value})")
        return projected_kernel_calls(revised.encode(), tmp_path, "flow.py", digest)

    assert b"return State(7)" in project()
    for value in ("True", "-1", "0", "1.0", "2147483648", "other()", "*sizes", "other=3"):
        assert project(value) is None
    assert project(params="State") is None
    assert project(extra="alias = make") is None
    assert project(extra="State = other") is None
    assert project(assign="n + 1") is None
    assert project(assign="n\n        self.other = n") is None
    edges.append({"module": "flow", "importer": "another"})
    assert project() is None
    edges.clear()
    slot["kind"] = "static"
    assert project() is None


def test_publication_composes_with_proven_local_changes(application, tmp_path, monkeypatch):
    from taichi_forge.aot import _unified_package

    cache = tmp_path / "cache"
    routes = {"engine.solve": "dist_solver"}
    application("initial", [0, 1], routes, cache=cache)
    helper = tmp_path / "src/dist_math.py"
    helper.write_text(helper.read_text().replace("x * 3", "x * 7"))
    published = dict(routes, lookup="dist_query")
    with monkeypatch.context() as guard:
        guard.setattr(_unified_package, "_spawn_worker", lambda *_: pytest.fail("unexpected full production"))
        edited = application("both", [0, 1], published, default="lookup", cache=cache)
        stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
        assert stats["standalone_value_functions"] == ["dist_math.triple"]
        assert stats["value_function_emissions"] == 1
        assert not stats["rebuilt_kernels"] and not stats["unified_root_emissions"]
        host = tmp_path / "src/dist_solver.py"
        host.write_text("# revised source location\n" + host.read_text())
        final = application("host", [0, 1], routes, cache=cache)
        stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
        assert not stats["unified_root_emissions"]
        again = application("again", [0, 1], routes, cache=cache)
    with Runtime("cpu") as rt, load_package(rt, edited) as pkg:
        assert pkg.host.query(1) == 5
        assert pkg.module("engine.solve").step(4) == 29
    clean = application("clean", [0, 1], routes, cache=tmp_path / "clean-cache")
    # A typed helper can be selected via an override in a retained caller.
    # The clean caller embeds that same selected implementation directly.
    def selected(library):
        row, = library.implementations("dist_internal.compute").values()
        call, = row["calls"]
        assert call["helper"] == "dist_math.triple"
        return call["signature"], call["selected"]

    reference = open_indexed_library(clean)
    assert (final / "code.tcm").read_bytes() == (edited / "code.tcm").read_bytes()
    assert (final / "package.json").read_bytes() == (again / "package.json").read_bytes()
    for path in (final, again, clean):
        with Runtime("cpu") as rt, load_package(rt, path) as pkg:
            assert pkg.host.step(4) == 29
            with pytest.raises(ModuleNotFoundError):
                pkg.module("lookup")
        library = open_indexed_library(path)
        assert library.distribution == reference.distribution
        assert selected(library) == selected(reference)
        assert library.build_metadata()["sources"] == reference.build_metadata()["sources"]


@pytest.mark.parametrize("change", ["source", "package", "root", "missing"])
def test_publication_needs_complete_input_and_output_proofs(application, tmp_path, monkeypatch, change):
    from taichi_forge.aot import _unified_package

    cache = tmp_path / "cache"
    public = {"engine.solve": "dist_solver"}
    if change == "root":
        # This module initializes application state. Removing it still needs
        # the full producer even when its kernels were never publicly routed.
        query = tmp_path / "src/dist_query.py"
        query.write_text("probe = tuple(range(4))\n" + query.read_text())
    first = application("initial", [0, 1], public, cache=cache)
    if change == "source":
        (tmp_path / "src/new_input.txt").write_text("untracked build input")
    elif change == "package":
        (first / "code.tcm").write_bytes(b"truncated")

    class NeedsProducer(Exception):
        pass

    def worker(*args, **kwargs):
        raise NeedsProducer

    monkeypatch.setattr(_unified_package, "_spawn_worker", worker)
    with pytest.raises(NeedsProducer):
        application("next", [0] if change == "root" else [0, 1],
                    dict(public, extra="missing" if change == "missing" else "dist_internal"), cache=cache)
    assert not (tmp_path / "next").exists()


def test_consumer_audit_checks_published_routes_without_host_or_native_loading(application, tmp_path, capsys):
    from taichi_forge.tools import _host_inventory
    from taichi_forge_runtime.aot._indexed_library import IndexedLibrary

    library = application("delivery", [0], {"engine.solve": "dist_solver"})
    spec = tmp_path / "host.json"
    spec.write_text(json.dumps(dict(version=1, source_root="src", modules={"dist_solver": "dist_solver.py"},
                                    toolchain={})))
    script = tmp_path / "consumer.py"
    script.write_text("from engine import solve\nimport engine.other\n")
    args = ["--spec", str(spec), "--library", str(library), "--consumer", str(script)]
    capsys.readouterr()
    with pytest.MonkeyPatch.context() as patch:
        def fail(*args):
            pytest.fail("unexpected execution or loading of unrelated records")

        patch.setattr(IndexedLibrary, "_entries", fail)
        patch.setattr(IndexedLibrary, "_native", property(fail))
        assert _host_inventory.main(args) == 0
        result = json.loads(capsys.readouterr().out)
        assert [x["requested"] for x in result["blocked"]] == ["engine.other"]
        assert result["imports"][-1]["source"] == "dist_solver"
        assert _host_inventory.main([*args, "--fail-on-missing"]) == 1
        script.write_text("from engine.solve import step\n")
        assert _host_inventory.main([*args, "--fail-on-missing"]) == 0

    path = library / "package.json"
    doc = json.loads(path.read_bytes())
    doc["distribution"]["exports"]["engine.other"] = "dist_solver"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="Changed distribution contract"):
        _host_inventory.main(args)


def test_child_import_uses_the_export_under_its_public_parent(tmp_path):
    from taichi_forge_build import export_indexed_library

    src, out = tmp_path / "src", tmp_path / "release"
    pkg = src / "dist_family"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("from . import work\nfrom .work import apply\n")
    (pkg / "work.py").write_text("""import taichi_forge as ti
@ti.kernel
def apply(x: ti.i32) -> ti.i32:
    return x + 1
""")
    routes = {"dist_family": "dist_family", "dist_family.work": "dist_family.work",
              "engine.family": "dist_family", "engine.family.work": "dist_family.work"}
    export_indexed_library(["dist_family"], out, source_root=src, arch=["x64"],
                           distribution=dict(name="sample", default="engine.family", exports=routes))
    for direct_first in (False, True):
        with ExecutionSession(mode="aot", arch="cpu", package_paths=[out]) as session:
            import dist_family.work as original
            import engine.family as family

            if direct_first:
                importlib.import_module("engine.family.work")
            from engine.family import work
            direct = importlib.import_module("engine.family.work")
            assert work is direct is family.work and work is not original
            assert work.__name__ == work.__spec__.name == "engine.family.work"
            assert work.apply is original.apply is family.apply
            assert work.apply(4) == 5
            assert session.module("engine.family.work") is session.module("dist_family.work")
        assert routes.keys().isdisjoint(sys.modules)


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
