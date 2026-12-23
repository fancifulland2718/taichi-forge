"""Loop-local template choices in ordinary definition packages."""

import importlib
import json
import sys

import pytest
import taichi_forge as ti
from taichi_forge_runtime.aot import Runtime, load_package


MODEL = """import taichi_forge as ti

@ti.data_oriented
class Model:
    def __init__(self):
        scope = ti.experimental.ResourceScope(self)
        scope.bias = scope.field(ti.i32, shape=(), initialization="zero")

    @ti.kernel
    def evaluate(self, x: ti.i32, scale: ti.template(), negate: ti.template()) -> ti.i32:
        y = (x + self.bias[None]) * scale
        if ti.static(negate):
            y = -y
        return y

    def collect(self, x):
        result = []
        for row in ROWS:
            CALL
        return result
"""


@pytest.fixture
def produce(tmp_path, monkeypatch):
    src = tmp_path / "src"
    src.mkdir()
    path = src / "scheduled.py"
    monkeypatch.syspath_prepend(str(src))
    monkeypatch.delitem(sys.modules, path.stem, raising=False)

    def build(label, rows, call, *, helper="", fresh=False, source=MODEL):
        path.write_text(source.replace("ROWS", rows).replace("CALL", call) + helper, encoding="utf8")
        cache = tmp_path / ("other" if fresh else "cache")
        dest = tmp_path / label
        try:
            data = ti.aot.export_package(importlib.import_module(path.stem), dest, arch=[ti.cpu],
                                         artifact_format="unified-bc-library", source_root=src, build_cache=cache)
        finally:
            sys.modules.pop(path.stem, None)
        return dest, data["base"], json.loads((cache / "unified/latest.json").read_bytes())["produce"]

    return build


def test_legal_rows_and_live_scalar_implementations_are_independent(produce):
    source = MODEL.replace("(x + self.bias[None]) * scale", "x + self.bias[None]").replace("y = -y", "y = -y * scale")
    initial = ((2, False), (3, False), (2, True))
    extra = (*initial, (4, False))
    active = (*extra, (4, True))
    for label, rows, restores, emissions in (
        ("initial", initial, 0, 2),
        ("extra", extra, 2, 0),
        ("active", active, 2, 1),
        ("back", initial, 2, 0),
        ("clean", active, 0, 3),
    ):
        dest, base, stats = produce(label, repr(rows), "result.append(self.evaluate(x, row[0], row[1]))",
                                    fresh=label == "clean", source=source)
        cases = base["function_entries"]["scheduled.Model.evaluate"]["owners"]["scheduled.Model"]
        assert len(cases) == len(rows)
        assert len(base["entries"]) == restores + emissions
        assert stats["unified_capture_restores"] == restores
        assert stats["unified_root_emissions"] == emissions
        if label not in ("initial", "clean"):
            assert stats["rebuilt_public_root"] == "scheduled"
        with Runtime("cpu") as rt, load_package(rt, dest) as package:
            model = package.host.Model()
            assert model.collect(7) == [-7 * scale if negate else 7 for scale, negate in rows]
            for scale, negate in set((*active, (5, False), (3, True))) - set(rows):
                with pytest.raises(ValueError, match="definition-proven domain"):
                    model.evaluate(7, scale, negate)
    root = dest.parent
    assert (root / "initial/code.tcm").read_bytes() == (root / "extra/code.tcm").read_bytes()
    assert (root / "initial/package.json").read_bytes() != (root / "extra/package.json").read_bytes()
    for member in ("code.tcm", "package.json"):
        for left, right in (("active", "clean"), ("initial", "back")):
            assert (root / left / member).read_bytes() == (root / right / member).read_bytes()


@pytest.mark.parametrize("keyword", [False, True])
def test_method_value_edits_skip_declaration_discovery(produce, monkeypatch, keyword):
    import subprocess

    # The template preceding x is absent from the numerical ABI.
    source = MODEL.replace("x: ti.i32, scale: ti.template()", "scale: ti.template(), x: ti.i32")
    rows = ((2, True), (3, False))
    for label, x, choices, host_only in (
        ("base", 5, rows, False),
        ("value", 7, rows, True),
        ("back", 5, rows, True),
        ("mixed", 7, (*rows, (2, False)), False),
        ("clean", 7, rows, False),
    ):
        arguments = f"row[0], {x}, row[1]" if not keyword else f"row[0], negate=row[1], x={x}"
        with monkeypatch.context() as scoped:
            if host_only:
                def no_worker(*args, **kwargs):
                    raise AssertionError("a scalar value edit launched the producer")

                scoped.setattr(subprocess, "Popen", no_worker)
            dest, _, stats = produce(label, repr(choices), f"result.append(self.evaluate({arguments}))",
                                     fresh=label == "clean", source=source)
        if host_only:
            assert stats["compiled_definitions"] == []
            assert stats["unified_root_emissions"] == 0
        if label == "mixed":
            assert stats["rebuilt_public_root"] == "scheduled"
            assert stats["unified_root_emissions"] == 1
        with Runtime("cpu") as rt, load_package(rt, dest) as package:
            model = package.host.Model()
            assert model.collect(0) == [x * (-s if n else s) for s, n in choices]
            with pytest.raises(ValueError, match="definition-proven domain"):
                model.evaluate(3, x, True)
    for member in ("code.tcm", "package.json", "host/scheduled.py"):
        for left, right in (("value", "clean"), ("back", "base")):
            assert (dest.parent / left / member).read_bytes() == (dest.parent / right / member).read_bytes()


def test_value_edits_in_independent_model_modules(tmp_path, monkeypatch):
    import subprocess

    src = tmp_path / "src"
    package = src / "independent_values"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    monkeypatch.syspath_prepend(str(src))
    ordinary = MODEL.split("    @ti.kernel")[0] + """    @ti.kernel
    def add(self, x: ti.i32) -> ti.i32:
        return self.bias[None] + x

    def read(self):
        return self.add(VALUE)
"""
    group = MODEL.replace("ROWS", "((2, True), (3, False))").replace(
        "CALL", "result.append(self.evaluate(VALUE, row[0], row[1]))")
    for label, x, y in (("base", 2, 3), ("one", 7, 3), ("both", 2, 8), ("clean", 2, 8)):
        (package / "plain.py").write_text(ordinary.replace("VALUE", str(x)), encoding="utf8")
        (package / "group.py").write_text(group.replace("VALUE", str(y)), encoding="utf8")
        try:
            with monkeypatch.context() as scoped:
                if label in ("one", "both"):
                    def no_worker(*args, **kwargs):
                        raise AssertionError("an unrelated model forced declaration discovery")

                    scoped.setattr(subprocess, "Popen", no_worker)
                ti.aot.export_package(importlib.import_module(package.name), tmp_path / label, arch=[ti.cpu],
                                      artifact_format="unified-bc-library", source_root=src,
                                      build_cache=tmp_path / ("other" if label == "clean" else "cache"))
        finally:
            for name in (package.name, package.name + ".plain", package.name + ".group"):
                sys.modules.pop(name, None)
        with Runtime("cpu") as rt, load_package(rt, tmp_path / label) as loaded:
            assert loaded.module("independent_values.plain").Model().read() == x
            assert loaded.module("independent_values.group").Model().collect(0) == [-2 * y, 3 * y]
    for member in ("code.tcm", "package.json"):
        assert (tmp_path / "both" / member).read_bytes() == (tmp_path / "clean" / member).read_bytes()


def test_method_value_projection_requires_an_unambiguous_abi(tmp_path):
    import ast
    import hashlib
    from taichi_forge_build._host_arguments import projected_kernel_calls

    host = tmp_path / "host"
    host.mkdir()
    method = """
    def run(self):
        return self.apply(True, 3)
"""
    source = """import taichi_forge as ti
@ti.data_oriented
class Model:
    @ti.kernel
    def apply(self, sign: ti.template(), x: ti.i32) -> ti.i32:
        return x
""" + method
    (host / "m.py").write_text(
        "class Model:\n    apply = _forge_package_runtime.method_entry('m.Model.apply')\n" + method, encoding="utf8")
    family = dict(receiver="self", parameters=["self", "sign", "x"], templates=["self", "sign"],
                  owners={"m.Model": [{"symbol": "a"}, {"symbol": "b"}]})
    deps = dict(dynamic_import_sites=[], wildcard_import_sites=[], unresolved_local_imports=[], import_edges=[])
    entries = {key: dict(definition="m.Model.apply", arguments=[dict(name="x", kind="value", dtype="i32")])
               for key in ("a", "b")}
    base = dict(owners={"m.Model": {}, "other.Unrelated": {}}, dependencies=deps, entries=entries,
                function_entries={"m.Model.apply": family})
    digest = hashlib.sha256(ast.dump(ast.parse(source)).encode()).hexdigest()

    def project(args="True, 7"):
        (tmp_path / "package.json").write_text(json.dumps({"base": base}), encoding="utf8")
        updated = source.replace("True, 3", args).encode()
        return projected_kernel_calls(updated, tmp_path, "m.py", digest)

    assert b"self.apply(True, 7)" in project()
    for args in ("False, 7", "True, 7.0", "True, 1 + 6", "True, 7, 1", "True, *args"):
        assert project(args) is None
    entries["b"]["arguments"][0]["dtype"] = "f32"
    assert project() is None
    entries["b"]["arguments"][0]["dtype"] = "i32"
    family["templates"].append("x")
    assert project() is None
    family["templates"].pop()
    for key in ("dynamic_import_sites", "wildcard_import_sites", "unresolved_local_imports", "import_edges"):
        deps[key].append({"module": "m", "importer": "other"})
        assert project() is None
        deps[key].clear()
    base["owners"]["m.Derived"] = {}
    assert project() is None


def test_iteration_rows_preserve_correlations_and_order(produce):
    call = """scale, negate = row
            gain = scale
            selected = (gain, negate)
            result.append(self.evaluate(x, selected[0], selected[1]))"""
    first = ((2, True), (3, False), (2, True))
    second = ((3, False), (2, True), (2, False))
    for label, rows, hits, emitted in (
        ("first", first, 0, 2),
        ("more", second, 2, 1),
        ("back", first, 2, 0),
        ("clean", second, 0, 3),
    ):
        dest, base, stats = produce(label, repr(rows), call, fresh=label == "clean")
        cases = base["function_entries"]["scheduled.Model.evaluate"]["owners"]["scheduled.Model"]
        assert len(cases) == len(set(rows))
        if label in ("more", "back"):
            assert stats["rebuilt_public_root"] == "scheduled"
        assert stats["unified_capture_restores"] == hits
        assert stats["unified_root_emissions"] == emitted
        with Runtime("cpu") as rt, load_package(rt, dest) as package:
            model = package.host.Model()
            for x in (1, 7):
                assert model.collect(x) == [x * (-s if n else s) for s, n in rows]
            for scale, flag in {(2, True), (3, True), (2, False), (3, False)} - set(rows):
                with pytest.raises(ValueError, match="definition-proven domain"):
                    model.evaluate(3, scale, flag)
    for member in ("code.tcm", "package.json"):
        for left, right in (("more", "clean"), ("first", "back")):
            assert (dest.parent / left / member).read_bytes() == (dest.parent / right / member).read_bytes()


UNPACK = """
    def dispatch(self, x, row):
        scale, negate = row
        return self.evaluate(x, scale, negate)
"""


@pytest.mark.parametrize("helper", [UNPACK, """
    def dispatch(self, x, row):
        return self.evaluate(x, row[0], row[1])
"""])
def test_iteration_row_survives_host_forwarding(produce, helper):
    # Both columns retain exactly the same values. Only the pairing changes.
    for label, rows, expected, missing in (
        ("schedule", ((2, True), (3, False)), [-8, 12], ((2, False), (3, True))),
        ("swapped", ((2, False), (3, True)), [8, -12], ((2, True), (3, False))),
    ):
        dest, _, stats = produce(label, repr(rows), "result.append(self.dispatch(x, row))", helper=helper)
        assert stats["unified_capture_restores"] == 0
        assert stats["unified_root_emissions"] == 2
        if label == "swapped":
            assert stats["rebuilt_public_root"] == "scheduled"
        with Runtime("cpu") as rt, load_package(rt, dest) as package:
            model = package.host.Model()
            assert model.collect(4) == expected
            for row in missing:
                with pytest.raises(ValueError, match="definition-proven domain"):
                    model.dispatch(4, row)


@pytest.mark.parametrize("rows", ["((2, True), (3, False, 1))", "((2, True), (x, False))"])
def test_forwarded_unpack_requires_every_row_to_match(produce, tmp_path, rows):
    with pytest.raises(ti.aot.PackageExportError, match="unproven template|definition-proven"):
        produce("invalid", rows, "result.append(self.dispatch(x, row))", helper=UNPACK)
    assert not (tmp_path / "invalid").exists()


@pytest.mark.parametrize("rows,call", [
    ("((2, True), (3, False))", "result.append(self.evaluate(x, row[x], row[1]))"),
    ("((2, True), (3, False))", "result.append(self.evaluate(x, row[2], row[1]))"),
    ("((2, True), (3, False))", "gain = row[0]\n            gain = x\n            result.append(self.evaluate(x, gain, row[1]))"),
    ("((2, True), (x, False))", "result.append(self.evaluate(x, row[0], row[1]))"),
    ("([2, True], [3, False])", "result.append(self.evaluate(x, row[0], row[1]))"),
])
def test_unproven_iteration_does_not_publish_a_partial_domain(produce, tmp_path, rows, call):
    with pytest.raises(ti.aot.PackageExportError, match="unproven template|definition-proven"):
        produce("invalid", rows, call)
    assert not (tmp_path / "invalid").exists()
