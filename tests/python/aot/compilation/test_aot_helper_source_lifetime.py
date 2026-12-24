"""A device compile must not consume a live helper's portable definition."""
from array import array
from contextlib import closing
from zipfile import ZipFile

import pytest
import taichi_forge as ti
from tests import test_utils


def _source_copies(profile):
    return sum(int(row["calls"]) for row in profile.records()
               if row["path"].endswith("cpp.compile.function.preserve_source_ir"))


def _export(path, entries, artifact_format="unified-bitcode-library"):
    producer = ti.aot.Module(artifact_format=artifact_format)
    for entry in entries:
        producer.add_kernel(entry)
    producer.archive(str(path))
    return path


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("first", ["jit", "device", "unified"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_unified_export_after_device_lowering(tmp_path, deferred, first):
    ti.lang.impl.get_runtime().jit_function_library = deferred
    decorate = ti.func if deferred else ti.real_func

    @decorate
    def set_value(out: ti.types.ndarray(ti.i32, 1), value: ti.i32):
        out[0] = value + 7

    @decorate
    def leaf(value: ti.i32) -> ti.i32:
        return value * 3 + 1

    @decorate
    def middle(value: ti.i32) -> ti.i32:
        return leaf(value) + 2

    @ti.func
    def fill(out: ti.types.ndarray(ti.i32, 1)):
        for i in out:
            out[i] = middle(i)

    @ti.kernel
    def thin(out: ti.types.ndarray(ti.i32, 1)):
        set_value(out, 5)

    @ti.kernel
    def mixed(out: ti.types.ndarray(ti.i32, 1)):
        set_value(out, 5)
        out[1] = out[0] + 10

    @ti.kernel
    def wrapper(out: ti.types.ndarray(ti.i32, 1)):
        fill(out)

    entries = (thin, mixed, wrapper)
    data = ti.ndarray(ti.i32, 4)

    def jit():
        thin(data)
        assert data[0] == 12
        mixed(data)
        assert data[1] == 22
        wrapper(data)
        assert data.to_numpy().tolist() == [3, 6, 9, 12]

    def consume(path):
        with ti.aot.borrow_runtime() as runtime, runtime.load_module(path) as module:
            with closing(runtime.ndarray("i32", 4)) as out:
                module.kernel("thin")(out)
                assert array("i", out.read())[0] == 12
                module.kernel("mixed")(out)
                assert array("i", out.read())[:2] == array("i", [12, 22])
                module.kernel("wrapper")(out)
                assert array("i", out.read()).tolist() == [3, 6, 9, 12]

    with ti.compile_profile() as initial:
        if first == "jit":
            jit()
        else:
            fmt = "bc-library" if first == "device" else "unified-bitcode-library"
            consume(_export(tmp_path / "first.tcm", entries, fmt))
        # Ensure the helpers have reached device IR even for unified-first.
        jit()
    if deferred:
        assert any(row["path"] == "python.func.real_transform:leaf"
                   for row in initial.python_events())

    with ti.compile_profile() as subsequent:
        for name, fmt in (("unified", "unified-bitcode-library"),
                          ("device", "bc"), ("again", "unified-bitcode-library")):
            consume(_export(tmp_path / f"{name}.tcm", entries, fmt))
        jit()
    assert _source_copies(initial) > 0
    assert _source_copies(subsequent) == 0
    # No order-induced new definition, signature, helper, or root bytecode.
    with ZipFile(tmp_path / "unified.tcm") as left, ZipFile(tmp_path / "again.tcm") as right:
        assert {name: left.read(name) for name in left.namelist()} == {
            name: right.read(name) for name in right.namelist()}


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_unified_reuses_captured_nested_helpers_after_jit(tmp_path):
    settings = {"bias": 1}

    def define():
        @ti.real_func
        def leaf(value: ti.i32) -> ti.i32:
            return value + settings["bias"]

        @ti.real_func
        def parent(value: ti.i32) -> ti.i32:
            return leaf(value) + 10

        @ti.kernel
        def thin(value: ti.i32) -> ti.i32:
            return parent(value)

        @ti.kernel
        def mixed(value: ti.i32) -> ti.i32:
            return parent(value) + 2

        return leaf, thin, mixed

    leaf, thin, mixed = define()
    sealed = _export(tmp_path / "sealed.tcm", (thin,))
    assert thin(8) == 19
    settings["bias"] = 99
    with ti.compile_profile() as shared:
        # A new caller of the same specialization must not recapture bias=99.
        assert mixed(8) == 21
        repeated = _export(tmp_path / "repeated.tcm", (thin,))
        both = _export(tmp_path / "both.tcm", (thin, mixed))
    assert _source_copies(shared) == 0
    with ZipFile(sealed) as left, ZipFile(repeated) as right:
        assert {name: left.read(name) for name in left.namelist()} == {
            name: right.read(name) for name in right.namelist()}

    _, fresh_thin, fresh_mixed = define()
    fresh = _export(tmp_path / "fresh.tcm", (fresh_thin, fresh_mixed))
    with ti.aot.borrow_runtime() as runtime:
        for path, expected in ((both, [19, 21]), (fresh, [117, 119])):
            with runtime.load_module(path) as module:
                assert [module.kernel(name).run(8) for name in ("thin", "mixed")] == expected
    assert thin(8) == 19
    native, = leaf.func.taichi_functions.values()
    # Retirement releases the source as well as device IR; it must not leave
    # an exportable zombie definition behind cached machine code.
    assert native._emit_unified_value_function(True).startswith(b"BC\xc0\xde")
    native._retire_definition()
    assert native._definition_retired()
    with pytest.raises(RuntimeError, match="Expected typed frontend AST"):
        native._emit_unified_value_function(True)
    assert thin(8) == 19
