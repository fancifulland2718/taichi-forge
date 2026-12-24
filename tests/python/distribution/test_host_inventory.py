"""Static audit contracts without executing private application imports."""

import json
from pathlib import Path
import runpy
import sqlite3

import pytest


@pytest.fixture
def audit(monkeypatch):
    tools = Path(__file__).resolve().parents[3] / "python/taichi_forge/tools"
    monkeypatch.syspath_prepend(str(tools))
    return runpy.run_path(str(tools / "_host_inventory.py"))


def fixture_spec(tmp_path, files, selected, aliases=None):
    source = tmp_path / "src"
    for relative, text in files.items():
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    spec = tmp_path / "host.json"
    spec.write_text(
        json.dumps(dict(version=1, source_root="src", modules=selected, aliases=aliases or {}, toolchain={}))
    )
    return spec


@pytest.mark.parametrize("entry, expects_solver", [
    ("from family.packet import Packet", False),
    ("from family import Solver", True),
    ("import family.packet\nSolver = family.Solver", True),
    ("from family.packet import Packet\nfrom later import Solver", True),
])
def test_lazy_package_exports_follow_the_imported_interface(tmp_path, audit, entry, expects_solver):
    files = {
        "app.py": entry,
        "family/__init__.py": (
            "from .eager import default\n"
            "def __getattr__(name):\n"
            "    if name == 'Solver':\n"
            "        from .solver import Solver\n"
            "        return Solver\n"
            "    raise AttributeError(name)\n"
        ),
        "family/eager.py": "default = 0",
        "family/packet.py": "class Packet: pass",
        "family/solver.py": "class Solver: pass",
        "later.py": "from nested import Solver",
        "nested.py": "from family import Solver",
    }
    fixture_spec(tmp_path, files, {"app": "app.py"})
    available = audit["source_inventory"](tmp_path / "src")
    visited = audit["audit_source_imports"](available, roots=["app"], include_type_checking=False)["visited"]
    assert {"family", "family.eager"} <= set(visited)
    assert ("family.solver" in visited) == expects_solver


def test_cached_imports_resolve_against_current_inventory(tmp_path, audit, monkeypatch):
    rules = Path(audit["__file__"])
    index_type = runpy.run_path(str(rules.parents[1] / "aot/_package_export/compilation/preflight_cache.py"))["PreflightIndex"]
    src, cache = tmp_path / "src", tmp_path / "cache"
    fixture_spec(tmp_path, {"app.py": "from family import child", "family/__init__.py": ""}, {"app": "app.py"})
    scan = audit["audit_source_imports"]
    original = scan.__globals__["_import_requests"]
    scanned = []

    def track(tree, name, *args, **kwargs):
        scanned.append(name)
        return original(tree, name, *args, **kwargs)

    monkeypatch.setitem(scan.__globals__, "_import_requests", track)

    def check(expected):
        available = audit["source_inventory"](src)
        reference = scan(available, roots=["app"], include_type_checking=False)
        scanned.clear()
        with index_type(cache, rules) as index:
            result = scan(available, roots=["app"], include_type_checking=False, import_index=index)
        assert result == reference
        assert set(scanned) == set(expected)
        return result

    check(["app", "family"])
    check([])
    child = src / "family/child.py"
    child.write_text("x=1")
    assert "family.child" in check(["family.child"])["visited"]
    child.write_text("x=2")
    check(["family.child"])
    child.unlink()
    assert "family.child" not in check([])["visited"]
    with sqlite3.connect(cache / "preflight.sqlite3") as database:
        database.execute("UPDATE queries SET facts=? WHERE unit='imports/app'", (b"[]",))
    check(["app"])


def test_audit_follows_lazy_imports_through_selected_modules_without_execution(tmp_path, audit):
    spec = fixture_spec(
        tmp_path,
        {
            "app/__init__.py": "raise RuntimeError('must not import')",
            "app/entry.py": "from . import selected\n",
            "app/selected.py": "def build():\n    from .lazy import value\n",
            "app/lazy.py": "from . import leaf\nvalue=3\n",
            "app/leaf.py": "import numpy\n",
        },
        {"app": "app/__init__.py", "app.entry": "app/entry.py", "app.selected": "app/selected.py"},
    )
    before = spec.read_bytes()
    report = audit["audit_imports"](spec, roots=["app.entry"])
    assert set(report["missing_modules"]) == {"app.lazy", "app.leaf"}
    assert report["external_imports"] == ["numpy"]
    assert any(
        e["module"] == "app.lazy" and e["importer"] == "app.selected" and e["line"] == 2 for e in report["import_edges"]
    )
    assert spec.read_bytes() == before


def test_audit_uses_frozen_selected_bytes_and_exact_member_case(tmp_path, audit):
    spec = fixture_spec(
        tmp_path,
        {
            "app/__init__.py": "",
            "app/entry.py": "from . import Coupler\nfrom . import coupler\n",
        },
        {"app": "app/__init__.py", "app.entry": "app/entry.py"},
    )
    candidates = tmp_path / "live"
    (candidates / "app").mkdir(parents=True)
    (candidates / "app/entry.py").write_text("import accidentally_new_version\n")
    (candidates / "app/coupler.py").write_text("class Coupler: pass\n")
    report = audit["audit_imports"](spec, source_root=candidates, roots=["app.entry"])
    assert set(report["missing_modules"]) == {"app.coupler"}
    assert not report["external_imports"]
    assert not report["unresolved_local_imports"]


def test_audit_alias_initializers_optional_and_dynamic_sites(tmp_path, audit):
    spec = fixture_spec(
        tmp_path,
        {
            "app/__init__.py": "from . import registration\n",
            "app/registration.py": "",
            "app/target.py": "if False:\n    import app.optional\nimport importlib\nimportlib.import_module(name)\nfrom .optional import *\n",
            "app/optional.py": "",
        },
        {"app": "app/__init__.py", "app.target": "app/target.py"},
        {"public": dict(target="app.target", registered_by="app")},
    )
    report = audit["audit_imports"](spec, roots=["public"])
    assert set(report["missing_modules"]) == {"app.registration", "app.optional"}
    assert report["dynamic_import_sites"] == [dict(module="app.target", line=4)]
    assert report["wildcard_import_sites"] == [dict(module="app.target", line=5, imported="app.optional")]


def test_audit_namespaces_and_unresolved_local_imports(tmp_path, audit):
    spec = fixture_spec(
        tmp_path, {"ns/entry.py": "import ns.absent\nimport ns.child\n", "ns/child.py": ""}, {"ns.entry": "ns/entry.py"}
    )
    report = audit["audit_imports"](spec)
    assert set(report["missing_modules"]) == {"ns.child"}
    assert report["unresolved_local_imports"] == [dict(module="ns.absent", importer="ns.entry", line=1)]
    with pytest.raises(ValueError, match="Audit root"):
        audit["audit_imports"](spec, roots=["unknown"])


def test_audit_cli_is_advisory_unless_explicitly_strict(tmp_path, audit, capsys):
    spec = fixture_spec(tmp_path, {"entry.py": "import missing\n", "missing.py": ""}, {"entry": "entry.py"})
    assert audit["main"](["--spec", str(spec)]) == 0
    assert "missing" in json.loads(capsys.readouterr().out)["missing_modules"]
    assert audit["main"](["--spec", str(spec), "--fail-on-missing"]) == 1
    assert "missing" in json.loads(capsys.readouterr().out)["missing_modules"]


def test_consumer_audit_distinguishes_namespace_children_and_module_attributes(tmp_path, audit):
    client = tmp_path / "client.py"
    client.write_text("""from typing import TYPE_CHECKING
from importlib import import_module
if TYPE_CHECKING:
    import geom.hints
from family import step
from family import Solver
from geom import Box, parts
import geom.parts
import outside
import_module("geom.hidden")
import_module(variable)
from . import nearby
raise AssertionError("must not run")
""")
    routes = {"geom": "geom", "family.step": "internal.compute", "alias.parts": "geom.parts"}
    result = audit["audit_public_imports"]([client], routes, retained={"geom.hidden", "geom.parts"},
                                           host_modules={"geom.parts", "outside"})
    blocked = {row["requested"]: row for row in result["blocked"]}
    assert set(blocked) == {"family.Solver", "geom.parts", "geom.hidden"}
    assert blocked["geom.parts"] == dict(file=str(client), line=8, kind="import", requested="geom.parts",
                                         host_file=True, retained=True, owner="blocked", aliases=["alias.parts"])
    assert blocked["geom.hidden"]["kind"] == "literal_dynamic"
    owners = {row["requested"]: row["owner"] for row in result["imports"]}
    assert owners["family"] == "namespace" and owners["family.step"] == "distribution"
    assert owners["outside"] == "python"
    assert {row["kind"] for row in result["review"]} == {"from_member", "relative", "dynamic"}
    assert {row["requested"] for row in result["review"] if row["kind"] == "from_member"} == {
        "geom.Box", "geom.parts"}
    client.write_text("from geom import *\n")
    wildcard = audit["audit_public_imports"]([client], routes)
    assert not wildcard["blocked"] and wildcard["review"][0]["kind"] == "wildcard"


def test_audit_rejects_ambiguous_module_and_package_candidates(tmp_path, audit):
    spec = fixture_spec(tmp_path, {"entry.py": "", "other.py": "", "other/__init__.py": ""}, {"entry": "entry.py"})
    with pytest.raises(ValueError, match="Ambiguous module/package candidate: other"):
        audit["audit_imports"](spec)


@pytest.mark.parametrize('import_line,guard', [
    ('from typing import TYPE_CHECKING', 'TYPE_CHECKING'),
    ('from typing import TYPE_CHECKING as TC', 'TC'),
    ('import typing as t', 't.TYPE_CHECKING'),
])
def test_runtime_imports_skip_only_proven_type_checking_arms(tmp_path, audit, import_line, guard):
    fixture_spec(tmp_path, {'app.py': f'''{import_line}
if {guard}:
    import dead
else:
    import live
if not {guard}:
    def lazy():
        import late
if unknown:
    import optional
''', **{name + '.py': "raise RuntimeError('must not execute')" for name in ('dead', 'live', 'late', 'optional')}},
                 {'app': 'app.py'})
    sources = audit['source_inventory'](tmp_path/'src')
    broad = audit['audit_source_imports'](sources, roots=['app'])
    runtime = audit['audit_source_imports'](sources, roots=['app'], include_type_checking=False)
    assert set(broad['visited']) == {'app', 'dead', 'live', 'late', 'optional'}
    assert set(runtime['visited']) == {'app', 'live', 'late', 'optional'}


@pytest.mark.parametrize('shadow', [
    'TC = True', 'def caller(TC):\n    pass', 'from custom import value as TC',
    'match {}:\n    case {**TC}:\n        pass',
])
def test_runtime_imports_keep_rebound_type_checking_names(tmp_path, audit, shadow):
    fixture_spec(tmp_path, {'app.py': 'from typing import TYPE_CHECKING as TC\n' + shadow +
                 '\nif TC:\n    import needed\n', 'needed.py': ''}, {'app': 'app.py'})
    report = audit['audit_source_imports'](audit['source_inventory'](tmp_path/'src'),
                                           roots=['app'], include_type_checking=False)
    assert set(report['visited']) == {'app', 'needed'}


def test_runtime_imports_keep_local_typing_module(tmp_path, audit):
    fixture_spec(tmp_path, {'app.py': 'from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import needed\n',
                            'typing.py': 'TYPE_CHECKING = True', 'needed.py': ''}, {'app': 'app.py'})
    report = audit['audit_source_imports'](audit['source_inventory'](tmp_path/'src'),
                                           roots=['app'], include_type_checking=False)
    assert set(report['visited']) == {'app', 'typing', 'needed'}


def test_runtime_imports_keep_mutated_typing_attribute(tmp_path, audit):
    fixture_spec(tmp_path, {'app.py': 'import typing\ntyping.TYPE_CHECKING = True\n'
                            'from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import needed\n',
                            'needed.py': ''}, {'app': 'app.py'})
    report = audit['audit_source_imports'](audit['source_inventory'](tmp_path/'src'),
                                           roots=['app'], include_type_checking=False)
    assert set(report['visited']) == {'app', 'needed'}
