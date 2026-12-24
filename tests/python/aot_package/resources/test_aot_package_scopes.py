"""Resource scope values, arrays, aliases and constraint paths."""

import json
import sys
import textwrap
import zipfile

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from taichi_forge_runtime.aot import Runtime, load_package

from tests.python.aot_package.support.fixtures import _package_runtime_env, _run_package_probe, _source_package
from tests.python.aot_package.support.resources import (
    RESOURCE_FACTORY_SOURCE,
    SCOPE_FIELDS_SOURCE,
    _resource_context_fixture,
)

SCOPE_VALUES_SOURCE = """
import taichi_forge as ti
constructors = 0
@ti.data_oriented
class Model:
    def __init__(self, gain, shift, transform):
        global constructors
        constructors += 1
        self.gain, self.shift, self.transform = gain, shift, transform
        self.unused = 11
        scope = ti.experimental.ResourceScope(self)
        scope.value('gain', ti.f32)
        scope.value('shift', ti.types.vector(2, ti.f32))
        scope.value('transform', ti.types.matrix(2, 2, ti.f32))
        scope.value('unused', ti.i32)

    @ti.kernel
    def compute(self, x: ti.f32) -> ti.f32:
        value = self.transform @ ti.Vector([x, self.gain]) + self.shift
        return value[0] + value[1]

    @ti.kernel
    def independent(self, x: ti.i32) -> ti.i32:
        return x + 5
"""


@pytest.mark.parametrize("forwarded", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_scope_values_reuse_local_type_declarations(tmp_path, monkeypatch, forwarded):
    source = SCOPE_VALUES_SOURCE.replace(
        "        scope.value('shift', ti.types.vector(2, ti.f32))",
        "        vector_type = ti.types.vector(2, ti.f32)\n"
        "        scope.value('shift', vector_type)",
    ).replace(
        "        scope.value('transform', ti.types.matrix(2, 2, ti.f32))",
        "        matrix_type = ti.types.matrix(2, 2, ti.f32)\n"
        "        scope.value('transform', matrix_type)",
    )
    if forwarded:
        source = source.replace("scope.value('shift', vector_type)", "declare_shift(scope, vector_type)")
        source += "\ndef declare_shift(scope, dtype):\n    scope.value('shift', dtype)\n"
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    normal = package.Model(2.0, ti.Vector([1.0, 3.0]), ti.Matrix([[2.0, 1.0], [0.0, 4.0]]))
    expected = normal.compute(3.0)
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        model = code.host.Model(2.0, [1.0, 3.0], [[2.0, 1.0], [0.0, 4.0]])
        assert model.compute(3.0) == expected == 20.0
        model.shift = [5.0, 7.0]
        assert model.compute(3.0) == 28.0


@pytest.mark.parametrize("host_tensor", [False, True])
@pytest.mark.parametrize("scope_form", ["assigned", "inline", "factory_inline"])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_resource_scope_values_preserve_compound_captures(tmp_path, monkeypatch, host_tensor, scope_form):
    source = SCOPE_VALUES_SOURCE
    if scope_form != "assigned":
        expression = "resource_scope(self)" if scope_form == "factory_inline" else "ti.experimental.ResourceScope(self)"
        source = source.replace("        scope = ti.experimental.ResourceScope(self)\n", "")
        source = source.replace("scope.value(", expression + ".value(")
        if scope_form == "factory_inline":
            source = RESOURCE_FACTORY_SOURCE + source
    if host_tensor:
        source = "from taichi_forge import Matrix as MatrixValue\n" + source.replace(
            "self.gain, self.shift, self.transform = gain, shift, transform",
            "self.gain = gain\n        self.shift = ti.Vector(shift, dt=ti.f32)\n        self.transform = MatrixValue(transform, ti.f32)",
        )
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    original = sys.modules["definition_fixture.model"]
    assert manifest["version"] == (8 if host_tensor else 5) and original.constructors == 0
    entries = {entry["definition"].rsplit(".", 1)[-1]: entry for entry in manifest["entries"].values()}
    captures = {item["name"]: item for item in entries["compute"]["captures"]}
    assert set(captures) == {"gain", "shift", "transform"}
    assert captures["shift"]["element_shape"] == [2]
    assert captures["transform"]["element_shape"] == [2, 2]
    assert not entries["independent"]["captures"]
    shift, transform = [1.0, 3.0], [[2.0, 1.0], [0.0, 4.0]]
    reference = original.Model(
        2.0, shift if host_tensor else ti.Vector(shift), transform if host_tensor else ti.Matrix(transform)
    )
    assert reference.compute(3.0) == 20.0
    probe = tmp_path / "consume_scope_values.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib.abc
        import sys
        class NoPrivateSource(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, NoPrivateSource())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            a = code.host.Model(2.0, [1.0, 3.0], [[2.0, 1.0], [0.0, 4.0]])
            b = code.host.Model(-1.0, [0.0, 0.0], [[1.0, 0.0], [0.0, 1.0]])
            assert a.compute(3.0) == 20.0 and b.compute(3.0) == 2.0
            if sys.argv[3] == 'True':
                assert a.shift.get_shape() == (2,) and a.transform.get_shape() == (2, 2)
                assert a.shift.x == 1 and a.shift.y == 3
                assert a.transform[0, 1] == 1
                assert a.shift.to_numpy().dtype.name == 'float32'
                assert a.transform.to_list() == [[2, 1], [0, 4]]
                a.shift.x = 2
                assert a.compute(3.0) == 21.0 and b.compute(3.0) == 2.0
                try:
                    a.shift + 1
                except TypeError:
                    pass
                else:
                    raise AssertionError('Unimplemented Host algebra must not silently change semantics')
            a.shift = [10.0, -3.0]
            assert a.compute(3.0) == 23.0 and b.compute(3.0) == 2.0
            assert a.independent(7) == 12
        print('SCOPE_VALUES_SOURCE_FREE_OK')
    """),
        encoding="utf8",
    )
    env = _package_runtime_env(resolve=True, no_bytecode=True)
    result = _run_package_probe(
        probe,
        str(tmp_path / 'sdk'),
        manifest['target'],
        str(host_tensor),
        cwd=tmp_path,
        env=env,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "SCOPE_VALUES_SOURCE_FREE_OK" in result.stdout


@pytest.mark.parametrize(
    "replacement,diagnostic",
    [
        ("if gain > 0:\n            scope.value('gain', ti.f32)", "unconditional declared boolean owner static"),
        ("alias = scope\n        scope.value('gain', ti.f32)", "unconditional supported resource declaration"),
        ("scope = ti.experimental.ResourceScope(self)\n        scope.value('gain', ti.f32)", "must not be reassigned"),
        ("scope.array = scope.field(ti.f32, shape=2, placement=None)", "placement must retain"),
        (
            "scope.value('gain', ti.f32)\n        self.note = getattr(scope, 'missing', None)",
            "unconditional supported resource declaration",
        ),
        (
            "scope.value('gain', ti.f32)\n        getattr = lambda *args: args\n"
            "        self.note = getattr(scope, 'gain', None)",
            "unconditional supported resource declaration",
        ),
    ],
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_resource_scope_rejects_unproven_roles(tmp_path, monkeypatch, replacement, diagnostic):
    package = _source_package(
        tmp_path, monkeypatch, SCOPE_VALUES_SOURCE.replace("scope.value('gain', ti.f32)", replacement)
    )
    with pytest.raises(ti.aot.PackageExportError, match=diagnostic):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()


@pytest.mark.parametrize(
    "binding",
    [
        "scope = ti.experimental.ResourceScope(self) if gain else None",
        "scope: object = ti.experimental.ResourceScope(self)",
        "scope = (ti.experimental.ResourceScope(self),)[0]",
        "scope = identity(ti.experimental.ResourceScope(self))",
    ],
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_rejects_unprojected_scope_construction(tmp_path, monkeypatch, binding):
    source = SCOPE_VALUES_SOURCE.replace("scope = ti.experimental.ResourceScope(self)", binding)
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="ResourceScope construction requires"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()


@pytest.mark.parametrize(
    "binding",
    [
        "scope = resource_scope(self) if gain else None",
        "scope = (resource_scope(self),)[0]",
        "scope = identity(resource_scope(self))",
        "resource_scope(self).child = self\n        scope = ti.experimental.ResourceScope(self)",
    ],
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_rejects_unprojected_scope_factories(tmp_path, monkeypatch, binding):
    source = SCOPE_VALUES_SOURCE.replace("scope = ti.experimental.ResourceScope(self)", binding)
    source = source.replace(
        "constructors = 0",
        "constructors = 0\ndef resource_scope(owner):\n    return ti.experimental.ResourceScope(owner)",
    )
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="ResourceScope factory construction requires"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
@pytest.mark.parametrize("nested", [False, True])
def test_package_free_preparation_reuses_selected_backend_contract(tmp_path, monkeypatch, nested):
    source = """
import taichi_forge as ti
from resource_contexts import resource_group
def allocate(owner):
    if ti.lang.impl.current_cfg().arch == ti.cuda:
        with resource_group(owner, 'values') as scope:
            scope.values = scope.field(ti.i32, shape=scope.dim('n'))
    else:
        with resource_group(owner, 'values') as scope:
            scope.values = scope.field(ti.f32, shape=(scope.dim('n'), 2))
@ti.data_oriented
class Model:
    def __init__(self, n):
        self.n = n
        allocate(self)
    @ti.kernel
    def step(self, offset: ti.i32):
        for index in ti.grouped(self.values):
            self.values[index] = index.sum() + offset
"""
    if nested:
        source = (
            source.replace(
                "    if ti.lang.impl.current_cfg().arch == ti.cuda:\n"
                "        with resource_group(owner, 'values') as scope:\n"
                "            scope.values = scope.field(ti.i32, shape=scope.dim('n'))\n"
                "    else:\n"
                "        with resource_group(owner, 'values') as scope:\n"
                "            scope.values = scope.field(ti.f32, shape=(scope.dim('n'), 2))",
                "    with resource_group(owner, 'values') as scope:\n"
                "        scope.static('enabled', choices=(False, True))\n"
                "        scope.header = scope.field(ti.i32, shape=())\n"
                "        if owner.enabled:\n"
                "            if ti.lang.impl.current_cfg().arch == ti.cuda:\n"
                "                scope.values = scope.field(ti.i32, shape=scope.dim('n'))\n"
                "            else:\n"
                "                scope.values = scope.field(ti.f32, shape=(scope.dim('n'), 2))",
            )
            .replace("        self.n = n", "        self.n = n\n        self.enabled = True")
            .replace(
                "        for index in ti.grouped(self.values):\n            self.values[index] = index.sum() + offset",
                "        if ti.static(self.enabled):\n"
                "            for index in ti.grouped(self.values):\n                self.values[index] = index.sum() + offset",
            )
        )
    package, _ = _resource_context_fixture(tmp_path, monkeypatch, model=source)
    normal = package.Model(7)
    normal.step(3)
    expected = normal.values.to_numpy()
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    choices = manifest["target_selections"]["definition_fixture.model"]
    assert len(choices) == 1 and choices[0]["taken"] is (manifest["target"] == "cuda")
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(7), code.host.Model(13)
        a.step(3)
        b.step(-1)
        np.testing.assert_array_equal(a.values.to_numpy(), expected)
        expected_b = np.arange(13) - 1
        if manifest["target"] != "cuda":
            expected_b = expected_b[:, None] + np.arange(2)
        np.testing.assert_array_equal(b.values.to_numpy(), expected_b)


SCOPED_ARRAY_SOURCE = """
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int, active: bool):
        self.n, self.active = n, active
        scope = ti.experimental.ResourceScope(self, initialization='zero')
        scope.static('active', choices=(False, True))
        count = scope.dim('n')
        scope.values = scope.ndarray(ti.i32, shape=count)
        if self.active:
            scope.extra = scope.ndarray(ti.types.vector(2, ti.i32), shape=count)
        if n == 4:
            raise ValueError('failed construction')
    def step(self, offset):
        self.fill(self.values, offset)
        if self.active:
            self.fill_extra(self.extra, offset)
    @ti.kernel
    def fill(self, values: ti.types.ndarray(ti.i32, 1), offset: ti.i32):
        for i in range(values.shape[0]):
            values[i] = i + offset
            if ti.static(self.active):
                values[i] += i
    @ti.kernel
    def fill_extra(self, extra: ti.types.ndarray(ti.types.vector(2, ti.i32), 1), offset: ti.i32):
        for i in range(extra.shape[0]):
            extra[i] = ti.Vector([i, offset])
    @ti.kernel
    def common(self, values: ti.types.ndarray(ti.i32, 1), offset: ti.i32):
        for i in range(values.shape[0]):
            values[i] = offset
"""


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_scoped_array_dtype_uses_original_static_choice(tmp_path, monkeypatch):
    source = """
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n, active, unsigned):
        self.n, self.active, self.unsigned = n, active, unsigned
        scope = ti.experimental.ResourceScope(self)
        scope.static('active', choices=(False, True))
        scope.static('unsigned', choices=(False, True))
        if self.active:
            scope.keys = scope.ndarray(ti.u32 if self.unsigned else ti.f32,
                                       shape=scope.dim('n'), initialization='zero')
    def fill(self, offset):
        if self.active:
            if self.unsigned:
                self.fill_u32(self.keys, offset)
            else:
                self.fill_f32(self.keys, offset)
    @ti.kernel
    def fill_u32(self, keys: ti.types.ndarray(ti.u32, 1), offset: ti.i32):
        for i in range(keys.shape[0]):
            keys[i] = i + offset
    @ti.kernel
    def fill_f32(self, keys: ti.types.ndarray(ti.f32, 1), offset: ti.i32):
        for i in range(keys.shape[0]):
            keys[i] = i + offset
    @ti.kernel
    def independent(self, value: ti.i32) -> ti.i32:
        return value + 1
"""
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] == 77
    assert sum(entry["definition"].endswith(".independent") for entry in manifest["entries"].values()) == 1
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        for n, active, unsigned in ((7, True, False), (19, True, True), (11, False, True)):
            normal, loaded = package.Model(n, active, unsigned), code.host.Model(n, active, unsigned)
            for model in (normal, loaded):
                assert model.independent(5) == 6
                model.fill(3)
                if active:
                    np.testing.assert_array_equal(model.keys.to_numpy(), np.arange(n) + 3)
                    assert model.keys.to_numpy().dtype == np.dtype('uint32' if unsigned else 'float32')
                model.fill(5)
                if active:
                    np.testing.assert_array_equal(model.keys.to_numpy(), np.arange(n) + 5)
            if active:
                np.testing.assert_array_equal(loaded.keys.to_numpy(), normal.keys.to_numpy())
    manifest["version"] = 76
    (tmp_path / "sdk/package.json").write_text(json.dumps(manifest), encoding="utf8")
    with Runtime(manifest["target"]) as runtime, pytest.raises(ValueError, match="format 77"):
        load_package(runtime, tmp_path / "sdk")


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
@pytest.mark.parametrize("preparation", [False, True])
def test_package_scoped_arrays_keep_dynamic_extents_and_instance_ownership(tmp_path, monkeypatch, preparation):
    source = SCOPED_ARRAY_SOURCE
    if preparation:
        source = source.replace(
            "        scope = ti.experimental.ResourceScope(self, initialization='zero')",
            "        self._allocate()\n    def _allocate(self):\n"
            "        scope = ti.experimental.ResourceScope(self, initialization='zero')",
        ).replace("if n == 4:", "if self.n == 4:")
    package = _source_package(tmp_path, monkeypatch, source)
    references = {}
    for n, active in ((3, False), (19, True)):
        value = package.Model(n, active)
        value.step(7)
        references[n] = value.values.to_numpy()
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] == 71
    assert sum(entry["definition"].endswith(".Model.common") for entry in manifest["entries"].values()) == 1
    assert not manifest["field_groups"]
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(3, False), code.host.Model(19, True)
        assert not hasattr(a, "extra")
        np.testing.assert_array_equal(a.values.to_numpy(), np.zeros(3, dtype=np.int32))
        np.testing.assert_array_equal(b.extra.to_numpy(), np.zeros((19, 2), dtype=np.int32))
        for value in (a, b):
            value.step(7)
            np.testing.assert_array_equal(value.values.to_numpy(), references[value.n])
        a.common(a.values, -5)
        np.testing.assert_array_equal(b.values.to_numpy(), references[19])
        registered = set(runtime._resources)
        with pytest.raises(ValueError, match="failed construction"):
            code.host.Model(4, True)
        assert runtime._resources == registered
        empty = code.host.Model(0, False)
        empty.step(1)
        assert empty.values.shape == (0,)
    probe = tmp_path / "consume_scoped_arrays.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib.abc
        import sys
        import numpy as np
        class NoPrivateSource(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, NoPrivateSource())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            a, b = code.host.Model(7, True), code.host.Model(31, False)
            a.step(2)
            b.step(-3)
            np.testing.assert_array_equal(a.values.to_numpy(), 2 * np.arange(7) + 2)
            np.testing.assert_array_equal(b.values.to_numpy(), np.arange(31) - 3)
            a.values.close()
            b.common(b.values, 11)
            np.testing.assert_array_equal(b.values.to_numpy(), np.full(31, 11))
        print('SCOPED_ARRAY_SOURCE_FREE_OK')
    """),
        encoding="utf8",
    )
    env = _package_runtime_env(resolve=True, no_bytecode=True)
    result = _run_package_probe(
        probe,
        str(tmp_path / 'sdk'),
        manifest['target'],
        cwd=tmp_path,
        env=env,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "SCOPED_ARRAY_SOURCE_FREE_OK" in result.stdout


@test_utils.test(arch=[ti.cpu], offline_cache=False)
@pytest.mark.parametrize("shape", ["self.n + unknown", "(count, unknown)"])
def test_package_scoped_arrays_reject_unproven_shapes(tmp_path, monkeypatch, shape):
    source = SCOPED_ARRAY_SOURCE.replace("shape=count", "shape=" + shape, 1)
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="declared dimensions"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()


@pytest.mark.parametrize("declared", [True, False])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_extent_uses_declared_final_integer(tmp_path, monkeypatch, declared):
    source = "from typing import Final\n" + SCOPE_FIELDS_SOURCE
    annotation = ': "Final[int]"' if declared else ""
    source = source.replace("constructors = 0", f"WIDTH{annotation} = 2\nconstructors = 0")
    source = source.replace("(rows + 1) * 2", "(rows + 1) * WIDTH")
    package = _source_package(tmp_path, monkeypatch, source)
    if not declared:
        with pytest.raises(ti.aot.PackageExportError, match="shape|extent|dimension"):
            ti.aot.export_package(package, tmp_path / "sdk")
        return
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as loaded:
        model = loaded.host.Model(3, 4)
        model.step(1.0)
        np.testing.assert_array_equal(model.a.to_numpy(), np.arange(8) + 3)


@pytest.mark.parametrize("trigger", ["extra", "base"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_constraint_follows_resource_presence(tmp_path, monkeypatch, trigger):
    source = """
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int, enabled: bool):
        self.n, self.enabled = n, enabled
        scope = ti.experimental.ResourceScope(self)
        scope.static('enabled', choices=(False, True))
        n = scope.dim('n')
        scope.base = scope.field(ti.i32, shape=())
        if self.enabled:
            scope.extra = scope.field(ti.i32, shape=n)
            scope.require_le('fits', n, 4, when='TRIGGER')
    @ti.kernel
    def write(self):
        self.base[None] = 1
        if ti.static(self.enabled):
            self.extra[0] = 7
""".replace("TRIGGER", trigger)
    package = _source_package(tmp_path, monkeypatch, source)
    if trigger == "base":
        with pytest.raises(ti.aot.PackageExportError, match="whenever its trigger"):
            ti.aot.export_package(package, tmp_path / "sdk")
        return
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as loaded:
        disabled = loaded.host.Model(6, False)
        disabled.write()
        assert disabled.base[None] == 1
        enabled = loaded.host.Model(3, True)
        enabled.write()
        assert enabled.extra[0] == 7
        with pytest.raises(ValueError, match="fits"):
            invalid = loaded.host.Model(6, True)
            invalid.write()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_derived_dimension_uses_only_selected_layout(tmp_path, monkeypatch):
    source = """
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n, denominator, direct):
        self.n, self.denominator, self.direct = n, denominator, direct
        self.capacity = n if direct else n // denominator
        scope = ti.experimental.ResourceScope(self)
        scope.static('direct', choices=(False, True))
        length, divisor = scope.dim('n'), scope.dim('denominator')
        chosen = length if self.direct else length // divisor
        capacity = scope.derived_dim('capacity', chosen)
        scope.out = scope.field(ti.i32, shape=capacity)
    @ti.kernel
    def write(self):
        for i in range(self.capacity):
            self.out[i] = i + 1
"""
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        for direct, divisor, count in ((True, 0, 8), (False, 2, 4)):
            model = code.host.Model(8, divisor, direct)
            model.write()
            np.testing.assert_array_equal(model.out.to_numpy(), np.arange(count) + 1)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_shape_tuple_composition_keeps_model_extents(tmp_path, monkeypatch):
    source = """
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int, m: int):
        self.n, self.m = n, m
        scope = ti.experimental.ResourceScope(self)
        rows, width = scope.dim('n'), scope.dim('m')
        grid = (width + 1,) * 3
        shape = (rows,) + grid
        scope.values = scope.field(ti.i32, shape=shape)
    @ti.kernel
    def fill(self):
        for p, i, j, k in self.values:
            self.values[p, i, j, k] = 1000 * p + 100 * i + 10 * j + k
"""
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as library:
        for n, m in ((2, 3), (1, 1)):
            original, packaged = package.Model(n, m), library.host.Model(n, m)
            original.fill()
            packaged.fill()
            assert packaged.values.shape == (n, m + 1, m + 1, m + 1)
            np.testing.assert_array_equal(packaged.values.to_numpy(), original.values.to_numpy())


@pytest.mark.parametrize("explicit_builders", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_sequential_scope_aliases_preserve_allocation_boundaries(tmp_path, monkeypatch, explicit_builders):
    source = """
import taichi_forge as ti
constructors = 0
@ti.data_oriented
class Model:
    def __init__(self, n: int, m: int):
        global constructors
        constructors += 1
        self.n, self.m = n, m
        scope = ti.experimental.ResourceScope(self, initialization='zero')
        rows = scope.dim('n')
        scope.a = scope.field(ti.i32, shape=rows)
        scope = ti.experimental.ResourceScope(self, initialization='consumer_explicit')
        scope.b = scope.field(ti.i32, shape=scope.dim('m'), initialization='zero')
        scope = ti.experimental.ResourceScope(self)
        scope.value('gain', ti.i32)
    @ti.kernel
    def step(self):
        for i in self.a:
            self.a[i] += self.gain
        for i in self.b:
            self.b[i] += 2 * self.gain
""".replace("        self.n, self.m = n, m", "        self.n, self.m = n, m\n        self.gain = 3")
    if explicit_builders:
        source = (
            source.replace(
                "scope = ti.experimental.ResourceScope(self, initialization='zero')",
                "first = ti.FieldsBuilder()\n        scope = ti.experimental.ResourceScope(self, builder=first, initialization='zero')",
            )
            .replace(
                "scope = ti.experimental.ResourceScope(self, initialization='consumer_explicit')",
                "self.first_tree = first.finalize()\n        second = ti.FieldsBuilder()\n"
                "        scope = ti.experimental.ResourceScope(self, builder=second, initialization='consumer_explicit')",
            )
            .replace(
                "        scope = ti.experimental.ResourceScope(self)\n",
                "        self.second_tree = second.finalize()\n        scope = ti.experimental.ResourceScope(self)\n",
            )
        )
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert len(manifest["field_groups"]) == (2 if explicit_builders else 1)
    assert len(manifest["entries"]) == 2  # The fixture also has an unimported public kernel.
    original = package.Model(7, 5)
    original.step()
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(7, 5), code.host.Model(3, 19)
        assert (a.a._group_owner is a.b._group_owner) != explicit_builders
        assert a.a._group_owner is not b.a._group_owner
        a.step()
        b.gain = -2
        b.step()
        np.testing.assert_array_equal(a.a.to_numpy(), original.a.to_numpy())
        np.testing.assert_array_equal(a.b.to_numpy(), original.b.to_numpy())
        np.testing.assert_array_equal(b.a.to_numpy(), -2)
        np.testing.assert_array_equal(b.b.to_numpy(), -4)
        if explicit_builders:
            a.first_tree.destroy()
            np.testing.assert_array_equal(a.b.to_numpy(), 6)
    if not explicit_builders:
        probe = tmp_path / "consume_scope_aliases.py"
        probe.write_text(
            """
import importlib.abc, sys
import numpy as np
from taichi_forge_runtime.aot import Runtime, load_package
class RejectSource(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
            raise ImportError('Numerical source unavailable: ' + fullname)
sys.meta_path.insert(0, RejectSource())
with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
    a, b = code.host.Model(13, 17), code.host.Model(3, 7)
    a.step()
    b.gain = -5
    b.step()
    np.testing.assert_array_equal(a.a.to_numpy(), 3)
    np.testing.assert_array_equal(a.b.to_numpy(), 6)
    np.testing.assert_array_equal(b.b.to_numpy(), -10)
print('SOURCE_FREE_SCOPE_ALIASES_OK')
""",
            encoding="utf8",
        )
        result = _run_package_probe(
            probe,
            str(tmp_path / 'sdk'),
            manifest['target'],
            cwd=tmp_path,
            env=_package_runtime_env(resolve=False, no_bytecode=False),
            timeout=90,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "SOURCE_FREE_SCOPE_ALIASES_OK" in result.stdout


@pytest.mark.parametrize("change", ["conditional", "ordinary", "delete", "capture", "global", "import"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_sequential_scope_aliases_reject_ambiguous_lifetimes(tmp_path, monkeypatch, change):
    binding = "        scope = ti.experimental.ResourceScope(self)"
    source = SCOPE_FIELDS_SOURCE.replace(
        "        self.total = ti.field(ti.f32, shape=())",
        "        self.total = ti.field(ti.f32, shape=())\n" + binding,
    )
    if change == "conditional":
        source = source.replace(binding, "        if n:\n    " + binding, 1)
    elif change == "ordinary":
        source = source.replace("        scope.v =", "        scope = object()\n        scope.v =")
    elif change == "delete":
        source = source.replace("        scope.v =", "        del scope\n        scope.v =")
    elif change == "global":
        source = source.replace("        global constructors", "        global constructors, scope")
    elif change == "import":
        source = source.replace("        scope.v =", "        import math as scope\n        scope.v =")
    else:
        source = source.replace("        scope.v =", "        captured = lambda: scope\n        scope.v =")
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="ResourceScope"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()


@pytest.mark.parametrize("construction_method", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_scope_fields_share_dimension_and_native_layout_rules(tmp_path, monkeypatch, construction_method):
    from tests.python.aot.storage.test_aot_dense_snode_group import _compiled_nodes

    source = SCOPE_FIELDS_SOURCE
    if construction_method:
        source = source.replace(
            "        scope = ti.experimental.ResourceScope(self)",
            "        self._allocate()\n        self.after_allocation = self.a.shape\n"
            "    def _allocate(self):\n        scope = ti.experimental.ResourceScope(self)",
        )
    package = _source_package(tmp_path, monkeypatch, source)
    original = package.Model(7, 3)
    original.step(2.0)
    expected = {name: getattr(original, name).to_numpy() for name in ("a", "v", "mat", "total")}
    root = ti.lang.impl.get_runtime().prog.get_snode_root(original.a.snode.ptr.get_snode_tree_id())
    layout = _compiled_nodes(root)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] == 5
    assert sys.modules["definition_fixture.model"].constructors == 1
    assert len(manifest["field_groups"]) == 1
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as library:
        a, b = library.host.Model(7, 3), library.host.Model(0, 5)
        assert a.a._group_owner.layout["nodes"] == layout
        assert a.a._group_owner is a.v._group_owner is a.mat._group_owner is a.total._group_owner
        assert a.a._group_owner is not b.a._group_owner
        assert a.a.shape == (16,) and b.a.shape == (2,) and b.v.shape == (1, 5)
        if construction_method:
            assert a.after_allocation == (16,) and b.after_allocation == (2,)
        a.step(2.0)
        b.step(-3.0)
        for name, values in expected.items():
            np.testing.assert_array_equal(
                np.frombuffer(getattr(a, name).read(), np.float32).reshape(values.shape), values
            )
        np.testing.assert_array_equal(np.frombuffer(b.a.read(), np.float32), [0.0, -3.0])
        assert np.frombuffer(b.total.read(), np.float32).item() == -15.0
        registered = set(runtime._resources)
        with pytest.raises((ValueError, RuntimeError)):
            library.host.Model(-1, 2)
        assert runtime._resources == registered
    probe = tmp_path / "consume_scope_fields.py"
    probe.write_text(
        textwrap.dedent("""
        import importlib.abc
        import sys
        import numpy as np
        class NoPrivateSource(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, NoPrivateSource())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
            a, b = code.host.Model(3, 2), code.host.Model(19, 1)
            a.step(2.0)
            b.step(-1.0)
            np.testing.assert_array_equal(np.frombuffer(a.a.read(), np.float32), 2 * (np.arange(8) + 3))
            np.testing.assert_array_equal(np.frombuffer(b.a.read(), np.float32), -(np.arange(40) + 19))
            assert a.v.shape == (3, 2) and b.v.shape == (19, 1)
            assert a.a._group_owner is not b.a._group_owner
        print('SCOPE_FIELDS_SOURCE_FREE_OK')
    """),
        encoding="utf8",
    )
    env = _package_runtime_env(resolve=True, no_bytecode=True)
    result = _run_package_probe(
        probe,
        str(tmp_path / 'sdk'),
        manifest['target'],
        cwd=tmp_path,
        env=env,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "SCOPE_FIELDS_SOURCE_FREE_OK" in result.stdout


@pytest.mark.parametrize("declaration", ["direct", "scope", "builder", "selected"])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_field_index_order_uses_original_native_layout(tmp_path, monkeypatch, declaration):
    from tests.python.aot.storage.test_aot_dense_snode_group import _compiled_nodes

    source = """
import taichi_forge as ti
constructors = 0
@ti.data_oriented
class Model:
    def __init__(self, n: int, m: int):
        global constructors
        constructors += 1
        self.n, self.m = n, m
        self.a = ti.field(ti.i32, shape=(n, 3, m), order='kij')
        self.v = ti.Vector.field(3, ti.f32, shape=(n, m), order='ji')
        self.mat = ti.Matrix.field(2, 2, ti.f32, shape=(n, m), order='ij')
    @ti.kernel
    def step(self, gain: ti.f32):
        for i, j, k in self.a:
            self.a[i, j, k] = 100 * i + 10 * j + k
        for i, j in self.v:
            self.v[i, j] = gain * ti.Vector([i, j, i + j])
            self.mat[i, j] = ti.Matrix([[gain, i], [j, gain + i + j]])
"""
    if declaration != "direct":
        setup = "        scope = ti.experimental.ResourceScope(self)\n"
        if declaration in ("builder", "selected"):
            setup = "        builder = ti.FieldsBuilder()\n        scope = ti.experimental.ResourceScope(self, builder=builder)\n"
        if declaration == "selected":
            source = source.replace(
                "n: int, m: int):", "n: int, m: int, island_local: bool=True, alternate: bool=False):"
            )
            source = source.replace("class Model:\n", "class Model:\n    width = 3\n")
            setup = "        self.island_local, self.alternate = island_local, alternate\n" + setup
            setup += "        scope.static('island_local', choices=(False, True))\n        scope.static('alternate', choices=(False, True))\n        scope.constant('width')\n"
            source = source.replace("shape=(n, 3, m)", "shape=(n, self.width, m)")
            source = source.replace("ti.Vector.field(3,", "ti.Vector.field(self.width,")
            for order in ("kij", "ji"):
                source = source.replace("order='" + order + "'", "order='" + order + "' if self.island_local else None")
            source = source.replace("order='ij'", "order=None if self.alternate else 'ij'")
            source += """
    def graph(self):
        graph = ti.graph.GraphBuilder()
        graph.dispatch(self.step, ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'gain', ti.f32), template_args={'self': self})
        return graph.compile()
"""
        setup += "        n, m = scope.dim('n'), scope.dim('m')\n"
        source = source.replace("        self.a =", setup + "        self.a =", 1)
        source = source.replace("ti.field(", "scope.field(").replace("ti.Vector.field(", "scope.vector_field(")
        source = source.replace("ti.Matrix.field(", "scope.matrix_field(")
        if declaration in ("builder", "selected"):
            source = source.replace("    @ti.kernel", "        self.tree = builder.finalize()\n    @ti.kernel", 1)
    package = _source_package(tmp_path, monkeypatch, source)
    original = package.Model(5, 7)
    original.step(2.0)
    root = ti.lang.impl.get_runtime().prog.get_snode_root(original.a.snode.ptr.get_snode_tree_id())
    layout = _compiled_nodes(root)
    expected = {name: getattr(original, name).to_numpy() for name in ("a", "v", "mat")}
    if declaration == "selected":
        other = package.Model(3, 11, False, True)
        other.step(-3.0)
        other_root = ti.lang.impl.get_runtime().prog.get_snode_root(other.a.snode.ptr.get_snode_tree_id())
        other_layout = _compiled_nodes(other_root)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == (2 if declaration == "selected" else 1)
    with zipfile.ZipFile(tmp_path / "sdk/code.tcm") as archive:
        assert len([name for name in archive.namelist() if name.endswith((".ll", ".bc", ".spv"))]) == 2
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a = code.host.Model(5, 7)
        b = code.host.Model(3, 11, False, True) if declaration == "selected" else code.host.Model(3, 11)
        assert a.a._group_owner.layout["nodes"] == layout
        assert a.a._group_owner is a.v._group_owner is a.mat._group_owner
        assert b.a._group_owner is not a.a._group_owner
        if declaration == "selected":
            assert b.a._group_owner.layout["nodes"] == other_layout
        a.step(2.0)
        b.step(-3.0)
        for name, value in expected.items():
            np.testing.assert_array_equal(getattr(a, name).to_numpy(), value)
        grid = np.indices((3, 3, 11))
        np.testing.assert_array_equal(b.a.to_numpy(), grid[0] * 100 + grid[1] * 10 + grid[2])
        i, j = np.indices((3, 11))
        np.testing.assert_array_equal(b.v.to_numpy(), -3 * np.stack((i, j, i + j), axis=-1))
        if declaration == "selected":
            pa, pb = a.graph().bind({"gain": 5.0}), b.graph().bind({"gain": -2.0})
            a.island_local = False
            with pytest.raises(ValueError, match="layout configuration changed"):
                a.step(3.0)
            pa.run()
            pb.run()
            i, j = np.indices((5, 7))
            np.testing.assert_array_equal(a.v.to_numpy(), 5 * np.stack((i, j, i + j), axis=-1))
            i, j = np.indices((3, 11))
            np.testing.assert_array_equal(b.v.to_numpy(), -2 * np.stack((i, j, i + j), axis=-1))
    if declaration in ("builder", "selected"):
        probe = tmp_path / "consume_ordered.py"
        probe.write_text(
            textwrap.dedent("""
            import importlib.abc
            import sys
            import numpy as np
            class Block(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                        raise AssertionError(fullname)
            sys.meta_path.insert(0, Block())
            from taichi_forge_runtime.aot import Runtime, load_package
            with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
                a, b = code.host.Model(19, 2), code.host.Model(2, 13)
                a.step(4.0)
                b.step(-1.0)
                grid = np.indices((19, 3, 2))
                np.testing.assert_array_equal(a.a.to_numpy(), grid[0]*100 + grid[1]*10 + grid[2])
                i, j = np.indices((2, 13))
                np.testing.assert_array_equal(b.v.to_numpy(), -np.stack((i,j,i+j),axis=-1))
            print('ORDERED_FIELDS_SOURCE_FREE_OK')
        """),
            encoding="utf8",
        )
        if declaration == "selected":
            probe.write_text(
                probe.read_text()
                .replace("code.host.Model(19, 2)", "code.host.Model(19, 2, False)")
                .replace("code.host.Model(2, 13)", "code.host.Model(2, 13, True, True)")
            )
        env = _package_runtime_env(resolve=True, no_bytecode=True)
        result = _run_package_probe(
            probe,
            str(tmp_path / 'sdk'),
            manifest['target'],
            cwd=tmp_path,
            env=env,
            timeout=90,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "ORDERED_FIELDS_SOURCE_FREE_OK" in result.stdout
