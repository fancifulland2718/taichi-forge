"""A root replacement must relink empty inherited methods, including typed calls."""

import json
import os
import subprocess
import sys

import pytest
from taichi_forge_runtime.aot import Runtime, load_package, open_indexed_library


def _model(child, bias):
    return f"""import taichi_forge as ti

@ti.data_oriented
class Base:
    def __init__(self, enabled):
        self.enabled = enabled
        scope = ti.experimental.ResourceScope(self)
        scope.static("enabled", choices=(False, True))
        scope.value_out = scope.field(ti.i32, shape=())
        if self.enabled:
            scope.history = scope.field(ti.i32, shape=())

    @ti.kernel
    def write(self, value: ti.i32):
        self.value_out[None] = value + {bias}

    @ti.kernel
    def record(self):
        self.history[None] = self.value_out[None]

    @ti.kernel
    def record_shifted(self, offset: ti.template()):
        self.history[None] = self.value_out[None] + offset

    def save(self):
        self.record_shifted(3)

@ti.data_oriented
class {child}(Base):
    def __init__(self):
        self.enabled = False
        scope = ti.experimental.ResourceScope(self)
        scope.static("enabled", choices=(False,))
        scope.value_out = scope.field(ti.i32, shape=())
        if self.enabled:
            scope.history = scope.field(ti.i32, shape=())
"""


def _empty_families(package):
    base = open_indexed_library(package).unified_document()["base"]
    return {symbol for symbol, row in base["entry_families"].items() if row.get("variants") == []}


def test_frozen_root_replaces_empty_inherited_families(tmp_path, monkeypatch):
    src = tmp_path / "src"
    src.mkdir()
    edited = src / "left_owner.py"
    edited.write_text(_model("Before", 1), encoding="utf8")
    (src / "right_owner.py").write_text(_model("Kept", 7), encoding="utf8")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(src), os.environ.get("PYTHONPATH", ""))))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    script = """
from pathlib import Path
import sys, left_owner, right_owner, taichi_forge as ti
from taichi_forge_build import FrozenBuildCache

src, cache, out = map(Path, sys.argv[1:])
build = FrozenBuildCache(cache / "frozen", inputs=[src], toolchain=[], settings="families", unified_library=(src, cache))
ti.aot.export_package([left_owner, right_owner], out, source_root=src, arch=["cpu"],
                      build_cache=build, artifact_format="unified-bc-library")
"""

    def export(label, cache):
        output = tmp_path / label
        subprocess.run([sys.executable, "-B", "-c", script, str(src), str(cache), str(output)], check=True)
        return output

    cache = tmp_path / "cache"
    before = _empty_families(export("seed", cache))
    # Renaming the receiver changes both the direct Host slot and its typed registration.
    edited.write_text(_model("After", 5), encoding="utf8")
    changed = export("changed", cache)
    report = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
    assert report["rebuilt_public_root"] == "left_owner"
    after = _empty_families(changed)
    assert len(before) == len(after) == 4
    assert len(before & after) == 2  # Only the two registrations of Kept survive.

    def files(path):
        return {p.relative_to(path): p.read_bytes() for p in path.rglob("*") if p.is_file()}

    assert files(changed) == files(export("cold", tmp_path / "independent"))
    with Runtime("cpu") as runtime, load_package(runtime, changed) as package:
        for name, child, bias in (("left_owner", "After", 5), ("right_owner", "Kept", 7)):
            module = package.module(name)
            active = module.Base(True)
            active.write(11)
            active.record()
            assert active.history[None] == 11 + bias
            active.save()
            assert active.history[None] == 14 + bias
            disabled = getattr(module, child)()
            disabled.write(17)
            assert disabled.value_out[None] == 17 + bias
            assert not hasattr(disabled, "history")
            for call in (disabled.record, disabled.save):
                with pytest.raises(ValueError, match="missing or ambiguous"):
                    call()


def test_empty_dispatch_requires_unambiguous_users():
    from taichi_forge_build._root_update import _symbols, belongs

    def select(users, families=None):
        table = {"unused": dict(variants=[], arguments=[], domain={})}
        table.update(families or {})
        manifest = dict(entries={}, entry_families=table, function_entries=users)
        return _symbols(manifest, lambda name: belongs(name, "left"))

    def cases(owner, symbol="unused"):
        return dict(owners={owner: [dict(symbol=symbol)]})

    assert select({"left.Base.apply": cases("left.Child")}) == (set(), {"unused"})
    assert select({"right.Base.apply": cases("right.Child")}) == (set(), set())
    assert select({"left.Base.apply": cases("left.Child", "wrapper")},
                  {"wrapper": dict(owner_inputs={"left.Child": "unused"})}) == (set(), {"unused", "wrapper"})
    with pytest.raises(ValueError, match="empty dispatch"):
        select({})
    with pytest.raises(ValueError, match="empty dispatch"):
        select({"left.Base.apply": cases("right.Child")})
    with pytest.raises(ValueError, match="empty dispatch"):
        select({"left.apply": cases("left.Owner"), "right.apply": cases("right.Owner")})
    with pytest.raises(ValueError, match="empty dispatch"):
        select({"left.Base.apply": cases("left.Child", "wrapper")},
               {"wrapper": dict(owner_inputs={"right.Child": "unused"})})


def test_storage_updates_keep_shared_tree_ids_and_retire_only_owned_entries():
    from types import SimpleNamespace
    from taichi_forge_build._root_update import _root_storage, belongs

    def view(entries, *, trees=("a", "b"), group=True):
        groups = {"left.Model:root": {"slots": [0]}} if group else {}
        return SimpleNamespace(
            manifest={"native_storage_groups": groups},
            index={"members": {"unified_storage.json": "table"}},
            read=lambda name: json.dumps(dict(entries=entries, trees=trees, schemas={"a": {}, "b": {}})).encode(),
        )

    prior = view({"old": [0], "external": [1], "accessor": [0]})

    def link(incoming):
        return _root_storage(prior, incoming, lambda n: belongs(n, "left"), {"old"}, {"new"})

    output = json.loads(link(view({"new": [1], "accessor": [0]})))
    assert output["entries"] == {"new": [1], "external": [1], "accessor": [0]}
    assert json.loads(prior.read("unified_storage.json"))["entries"]["old"] == [0]
    for incompatible in (
        view({"new": [0]}, trees=("b", "a")),
        view({"new": [2]}),
        view({"new": [1]}, group=False),
        view({"new": [0], "external": [0]}),
        view({"new": [0], "accessor": [1]}),
        None,
    ):
        with pytest.raises(ValueError, match="storage"):
            link(incompatible)
