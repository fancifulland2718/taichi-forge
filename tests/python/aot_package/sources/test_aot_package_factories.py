"""Factory templates, cache reuse and incremental source tracking."""

import sys
import textwrap

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from taichi_forge_runtime.aot import Runtime, load_package

from tests.python.aot_package.support.fixtures import _package_runtime_env, _run_package_probe, _source_package
from tests.python.aot_package.support.inventory import TEMPLATE_FACTORY_SOURCE

CACHED_FACTORY_SOURCE = """
import taichi_forge as ti
from functools import lru_cache, cache

@lru_cache(maxsize=8)
def make_update(field, stage, tier):
    if stage == 'positive':
        @ti.kernel(opt_level=tier)
        def positive(gain: ti.f32):
            for i in field:
                field[i] = gain + i
        return positive
    @ti.kernel(opt_level=tier)
    def negative(gain: ti.f32):
        for i in field:
            field[i] = -gain - i
    return negative

class Model:
    def __init__(self, n: int):
        self.n = n
        builder = ti.FieldsBuilder()
        scope = ti.experimental.ResourceScope(self, builder=builder)
        scope.values = scope.field(ti.f32, shape=scope.dim('n'))
        self.tree = builder.finalize()
        self.fast = make_update(self.values, 'positive', 'fast')
        self.full = make_update(self.values, 'positive', 'full')
        self.negative = make_update(self.values, 'negative', 'fast')
        self.same_negative = make_update(self.values, 'another_label', 'fast')
"""


@pytest.mark.parametrize("cache", ["lru_cache(maxsize=8)", "cache"])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_cached_conditional_factory_shares_definitions_and_checks_options(tmp_path, monkeypatch, cache):
    package = _source_package(tmp_path, monkeypatch, CACHED_FACTORY_SOURCE.replace("lru_cache(maxsize=8)", cache))
    original = sys.modules["definition_fixture.model"]
    forbidden = {original.Model.__init__.__code__, original.make_update.__wrapped__.__code__}
    previous = sys.getprofile()

    def no_sample(frame, event, arg):
        if event == "call" and frame.f_code in forbidden:
            raise AssertionError("export executed a cached factory or model")

    sys.setprofile(no_sample)
    try:
        manifest = ti.aot.export_package(package, tmp_path / "sdk")
    finally:
        sys.setprofile(previous)
    assert original.make_update.cache_info().currsize == 0
    assert manifest["version"] == 31
    assert len(manifest["entries"]) == 4  # 3 numerical definitions/options plus the fixture's unrelated kernel.
    assert len(manifest["closure_entries"]) == 2
    negative = manifest["closure_entries"]["definition_fixture.model.make_update.negative"]
    assert len({entry["symbol"] for entry in negative}) == 1
    positive = manifest["closure_entries"]["definition_fixture.model.make_update.positive"]
    assert len({entry["symbol"] for entry in positive}) == 2
    assert all(set(entry["bindings"]) == {"field"} and set(entry["options"]) == {"opt_level"} for entry in positive)
    host = (tmp_path / "sdk/host/model.py").read_text(encoding="utf8")
    assert "if stage == 'positive'" in host and "field[i] =" not in host
    reference = original.Model(5)
    reference.full(7.0)
    np.testing.assert_array_equal(reference.values.to_numpy(), np.arange(5) + 7)
    probe = tmp_path / "consume_cached_factory.py"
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
            a, b = code.host.Model(3), code.host.Model(7)
            factory = code.host.model.make_update
            assert a.fast is factory(a.values, 'positive', 'fast')
            a.fast(2.0)
            b.full(5.0)
            np.testing.assert_array_equal(a.values.to_numpy(), np.arange(3) + 2)
            np.testing.assert_array_equal(b.values.to_numpy(), np.arange(7) + 5)
            a.same_negative(9.0)
            np.testing.assert_array_equal(a.values.to_numpy(), -np.arange(3) - 9)
            try:
                factory(a.values, 'positive', 'balanced')
            except ValueError as error:
                assert 'unambiguous declared source/type binding' in str(error)
            else:
                raise AssertionError('unbuilt compile option accepted')
            old = a.values
            a.values = b.values
            a.full(11.0)
            np.testing.assert_array_equal(old.to_numpy(), np.arange(3) + 11)
            np.testing.assert_array_equal(b.values.to_numpy(), np.arange(7) + 5)
            a.tree.destroy()
            try:
                a.fast(0.0)
            except (ValueError, RuntimeError) as error:
                assert 'closed' in str(error) or 'retired' in str(error)
            else:
                raise AssertionError('cached retired resource accepted')
            b.negative(4.0)
            np.testing.assert_array_equal(b.values.to_numpy(), -np.arange(7) - 4)
        print('CACHED_FACTORY_OK')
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
    assert "CACHED_FACTORY_OK" in result.stdout


def test_dense_member_relocation_preserves_alias_classes():
    from taichi_forge.aot._component import _same_member_aliases

    before = {"a": (0,), "b": (0,), "c": (1,)}
    moved = {"a": (3,), "b": (3,), "c": (0,)}
    assert _same_member_aliases(before, moved)
    assert not _same_member_aliases(before, {**moved, "b": (1,)})
    assert not _same_member_aliases(before, {**moved, "c": (3,)})


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_template_factory_keeps_shared_code_and_instance_bindings(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, TEMPLATE_FACTORY_SOURCE)
    original = sys.modules["definition_fixture.model"]
    forbidden = {original.make_update.__wrapped__.__code__, original.Model.__init__.__code__}
    previous = sys.getprofile()

    def no_sample(frame, event, arg):
        if event == "call" and frame.f_code in forbidden:
            raise AssertionError("export executed an application constructor/factory")

    sys.setprofile(no_sample)
    try:
        manifest = ti.aot.export_package(package, tmp_path / "sdk")
    finally:
        sys.setprofile(previous)
    assert original.make_update.cache_info().currsize == 0
    assert manifest["version"] == 32 and len(manifest["entries"]) == 4
    for candidates in manifest["closure_entries"].values():
        assert all(candidate["template_owner"] and not candidate["bindings"] for candidate in candidates)
    a = original.Model(3, 2.0)
    a.fast(a, 4.0)
    np.testing.assert_array_equal(a.values.to_numpy(), np.arange(3) + 6)
    probe = tmp_path / "consume_template_factory.py"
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
            a, b = code.host.Model(3, 2.0), code.host.Model(9, 7.0)
            assert a.fast is b.fast
            a.fast(self=a, gain=4.0)
            b.full.__get__(b, type(b))(5.0)
            np.testing.assert_array_equal(a.values.to_numpy(), np.arange(3) + 6)
            np.testing.assert_array_equal(b.values.to_numpy(), np.arange(9) + 12)
            for operation in (lambda: a.fast(None, 1.0), lambda: a.fast(a, self=b, gain=1.0)):
                try:
                    operation()
                except (ValueError, TypeError):
                    pass
                else:
                    raise AssertionError('invalid receiver accepted')
            ga, gb = a.graph(), b.graph()
            with ga.bind({'gain': 11.0}) as pa, gb.bind({'gain': 17.0}) as pb:
                a.offset, b.offset = -99.0, -101.0
                pb.run()
                pa.run()
                pb.run()
                np.testing.assert_array_equal(a.values.to_numpy(), np.arange(3) + 13)
                np.testing.assert_array_equal(b.values.to_numpy(), np.arange(9) + 24)
                a.negative(a, 1.0)
                np.testing.assert_array_equal(a.values.to_numpy(), np.arange(3) - 100)
                pa.run()
                np.testing.assert_array_equal(a.values.to_numpy(), np.arange(3) + 13)
            with load_package(runtime, sys.argv[1]) as other:
                foreign = other.host.Model(2, 1.0)
                try:
                    a.fast(foreign, 1.0)
                except ValueError as error:
                    assert 'same package' in str(error)
                else:
                    raise AssertionError('foreign package receiver accepted')
            a.tree.destroy()
            try:
                a.fast(a, 0.0)
            except (ValueError, RuntimeError) as error:
                assert 'closed' in str(error) or 'retired' in str(error)
            else:
                raise AssertionError('retired receiver accepted')
            b.fast(b, 2.0)
            np.testing.assert_array_equal(b.values.to_numpy(), np.arange(9) - 99)
        print('TEMPLATE_FACTORY_OK')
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
    assert "TEMPLATE_FACTORY_OK" in result.stdout


SEQUENCE_FACTORY_SOURCE = (
    TEMPLATE_FACTORY_SOURCE.replace(
        "def __init__(self, n: int, offset: float):",
        "def __init__(self, n: int, offset: float, first='fast', second='full', biased=False):",
    )
    .replace(
        "        self.fast = make_update('positive', 'fast')\n"
        "        self.full = make_update('positive', 'full')\n"
        "        self.negative = make_update('negative', 'fast')",
        "        self.first, self.second, self.biased = first, second, biased\n"
        "        scope.static('first', choices=(None, 'fast', 'full'))\n"
        "        scope.static('second', choices=(None, 'fast', 'full'))\n"
        "        scope.static('biased', choices=(False, True))\n"
        "        tiers = (self.first, self.second)\n"
        "        self.selected = tuple(None if tier is None else make_update(stage, tier)\n"
        "                              for stage, tier in zip(('positive', 'negative'), tiers))",
    )
    .replace(
        "            self.values[i] = gain + i + self.offset",
        "            self.values[i] = gain + i + self.offset\n"
        "            if ti.static(self.biased):\n"
        "                self.values[i] += 10",
    )
    .replace(
        "        graph.dispatch(self.fast, ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'gain', ti.f32), template_args={'self': self})",
        "        for kernel in self.selected:\n"
        "            if kernel is not None:\n"
        "                graph.dispatch(kernel, ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'gain', ti.f32), template_args={'self': self})",
    )
)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_factory_sequence_projects_each_stage_domain(tmp_path, monkeypatch):
    source = SEQUENCE_FACTORY_SOURCE.replace(
        "        tiers = (self.first, self.second)",
        # A Host observation of another tuple must not invalidate the builtin
        # binding used below to construct the declared numerical factory pool.
        "        counts = tuple((1, 2))\n"
        "        self.observed_count = sum(counts)\n"
        "        tiers = (self.first, self.second)",
    )
    package = _source_package(tmp_path, monkeypatch, source)
    original = sys.modules["definition_fixture.model"]
    forbidden = {original.Model.__init__.__code__, original.make_update.__wrapped__.__code__}
    previous = sys.getprofile()

    def no_sample(frame, event, arg):
        if event == "call" and frame.f_code in forbidden:
            raise AssertionError("export executed model/factory code")

    sys.setprofile(no_sample)
    try:
        manifest = ti.aot.export_package(package, tmp_path / "sdk")
    finally:
        sys.setprofile(previous)
    # Each stage and compile tier owns one portable body. The numerical
    # predicate is fixed by the consuming instance at prepare.
    assert len(manifest["entries"]) == 5 and not manifest["entry_families"]
    for candidates in manifest["closure_entries"].values():
        assert len(candidates) == 2
        assert len({candidate["symbol"] for candidate in candidates}) == 2
        for candidate in candidates:
            option = candidate["options"]["opt_level"][1]
            entry = manifest["entries"][candidate["symbol"]]
            assert entry["compile_options"]["opt_level"] == option
            bias = next(arg for arg in entry["captures"] if arg["name"] == "biased")
            assert {tuple(value) for value in bias["prepare_static"]} == {("bool", False), ("bool", True)}
    assert original.make_update.cache_info().currsize == 0
    reference = original.Model(3, 2.0, "fast", "full", True)
    assert reference.observed_count == 3
    reference.selected[1](reference, 5.0)
    np.testing.assert_array_equal(reference.values.to_numpy(), np.arange(3) + 7)
    probe = tmp_path / "consume_factory_sequence.py"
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
            a = code.host.Model(3, 2., 'fast', 'full', True)
            b = code.host.Model(17, 7., 'full', 'fast', False)
            c = code.host.Model(5, 3., 'full', None, False)
            assert c.selected[1] is None
            ga, gb, gc = a.graph(), b.graph(), c.graph()
            with ga.bind({'gain': 5.}) as pa, gb.bind({'gain': 11.}) as pb:
                a.offset, a.biased = -100., False
                b.offset, b.biased = 100., True
                pb.run()
                pa.run()
                pb.run()
                np.testing.assert_array_equal(a.values.to_numpy(), np.arange(3) + 7)
                np.testing.assert_array_equal(b.values.to_numpy(), np.arange(17) - 4)
            gc.run({'gain': 4.})
            np.testing.assert_array_equal(c.values.to_numpy(), np.arange(5) + 7)
            try:
                code.host.Model(1, 0., 'balanced', 'fast')
            except ValueError:
                pass
            else:
                raise AssertionError('undeclared option accepted')
        print('FACTORY_SEQUENCE_OK')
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
    assert "FACTORY_SEQUENCE_OK" in result.stdout


@pytest.mark.parametrize(
    "change",
    [
        "runtime_sequence",
        "rebound",
        "mutation",
        "mutating_call",
        "alias_mutation",
        "shadowed_zip",
        "shadowed_tuple",
        "shadowed_factory",
        "filtered",
        "kernel_only",
    ],
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_factory_sequence_rejects_unproven_input_domains(tmp_path, monkeypatch, change):
    source = SEQUENCE_FACTORY_SOURCE
    if change == "runtime_sequence":
        source = source.replace("tiers = (self.first, self.second)", "tiers = range(n)")
    elif change == "rebound":
        source = source.replace(
            "tiers = (self.first, self.second)", "tiers = (self.first, self.second)\n        tiers = ('fast', 'fast')"
        )
    elif change == "mutation":
        source = source.replace(
            "tiers = (self.first, self.second)", "tiers = [self.first, self.second]\n        tiers[0] = 'full'"
        )
    elif change == "mutating_call":
        source = source.replace(
            "tiers = (self.first, self.second)", "tiers = [self.first, self.second]\n        tiers.reverse()"
        )
    elif change == "alias_mutation":
        source = source.replace(
            "tiers = (self.first, self.second)",
            "tiers = [self.first, self.second]\n        alias = tiers\n        alias[0] = 'full'",
        )
    elif change == "shadowed_zip":
        source = source.replace(
            "import taichi_forge as ti", "import taichi_forge as ti\ndef zip(*args):\n    raise AssertionError()"
        )
    elif change == "shadowed_tuple":
        source = source.replace("biased=False):", "biased=False, tuple=tuple):")
    elif change == "shadowed_factory":
        source = source.replace("biased=False):", "biased=False, make_update=None):")
    elif change == "filtered":
        source = source.replace("'negative'), tiers))", "'negative'), tiers) if tier is not None)")
    else:
        source = source.replace("choices=(None, 'fast', 'full')", "choices=(None, 'fast', 'full'), kernel_only=True")
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()


@pytest.mark.parametrize("change", ["extra_template", "mixed_lexical"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_template_factory_rejects_ambiguous_receiver_sources(tmp_path, monkeypatch, change):
    source = TEMPLATE_FACTORY_SOURCE
    if change == "extra_template":
        source = source.replace("self: ti.template(), gain", "self: ti.template(), other: ti.template(), gain")
    else:
        source = CACHED_FACTORY_SOURCE.replace("(gain: ti.f32)", "(self: ti.template(), gain: ti.f32)")
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="template receiver"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()


@pytest.mark.parametrize("change", ["wrapper", "cache_argument", "condition", "side_effect"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_cached_factory_rejects_unproven_control(tmp_path, monkeypatch, change):
    source = CACHED_FACTORY_SOURCE
    if change == "wrapper":
        source = source.replace("@lru_cache(maxsize=8)", "def identity(f):\n    return f\n\n@identity")
    elif change == "cache_argument":
        source = source.replace("@lru_cache(maxsize=8)", "limit = 8\n@lru_cache(maxsize=limit)")
    elif change == "condition":
        source = source.replace("stage == 'positive'", "len(field) > 1")
    else:
        source = source.replace("    if stage ==", "    print('factory side effect')\n    if stage ==")
    package = _source_package(tmp_path, monkeypatch, source)
    original = sys.modules["definition_fixture.model"]
    factory = getattr(original.make_update, "__wrapped__", original.make_update)
    previous = sys.getprofile()

    def no_sample(frame, event, arg):
        if event == "call" and frame.f_code in (factory.__code__, original.Model.__init__.__code__):
            raise AssertionError("export executed an unproven factory")

    sys.setprofile(no_sample)
    try:
        with pytest.raises(ti.aot.PackageExportError, match="factory|Cold"):
            ti.aot.export_package(package, tmp_path / "sdk")
    finally:
        sys.setprofile(previous)
    assert not (tmp_path / "sdk").exists()


COLD_FACTORY_SOURCE = """
import taichi_forge as ti
def make_upload(fields):
    pose_fields = tuple(fields)
    field_count = len(pose_fields)
    if field_count <= 0:
        raise ValueError('empty fields')
    pose_type = ti.types.vector(field_count * 3, ti.f32)
    @ti.kernel
    def upload(pose: pose_type):
        for index in ti.static(range(field_count)):
            base = index * 3
            pose_fields[index][None] = ti.Vector([pose[base], pose[base + 1], pose[base + 2]])
    return upload

class Model:
    def __init__(self):
        builder = ti.FieldsBuilder()
        scope = ti.experimental.ResourceScope(self, builder=builder)
        scope.position = scope.vector_field(3, dtype=ti.f32, shape=())
        scope.direction = scope.vector_field(3, dtype=ti.f32, shape=())
        self.tree = builder.finalize()
        self.upload = make_upload((self.position, self.direction))
        self.same_upload = make_upload((self.position, self.direction))
    def update(self, values):
        self.upload(ti.Vector(values))
"""


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_cold_factory_uses_definitions_and_retains_lexical_instance_snapshot(tmp_path, monkeypatch):
    package = _source_package(tmp_path, monkeypatch, "\ufeff" + COLD_FACTORY_SOURCE)
    original = sys.modules["definition_fixture.model"]
    forbidden = {original.Model.__init__.__code__, original.make_upload.__code__}
    previous = sys.getprofile()

    def no_sample(frame, event, arg):
        if event == "call" and frame.f_code in forbidden:
            raise AssertionError("export executed an application constructor/factory")

    sys.setprofile(no_sample)
    try:
        manifest = ti.aot.export_package(package, tmp_path / "sdk")
    finally:
        sys.setprofile(previous)
    assert manifest["version"] == 25
    assert len(manifest["entries"]) == 2 and len(manifest["field_groups"]) == 1
    assert len(manifest["closure_entries"]) == 1
    assert len({item["symbol"] for item in next(iter(manifest["closure_entries"].values()))}) == 1
    host = (tmp_path / "sdk/host/model.py").read_text()
    assert "def make_upload" in host and "field_count = len(pose_fields)" in host
    assert "pose_fields[index][None]" not in host and "@ti.kernel" not in host
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(), code.host.Model()
        a.update([1, 2, 3, 4, 5, 6])
        a.same_upload([1, 2, 3, 4, 5, 6])
        b.update([-1, -2, -3, -4, -5, -6])
        old = a.position
        a.position = b.position
        a.update([7, 8, 9, 10, 11, 12])
        np.testing.assert_array_equal(old.to_numpy(), [7, 8, 9])
        np.testing.assert_array_equal(b.position.to_numpy(), [-1, -2, -3])
        with pytest.raises(ValueError, match="declared source/type binding"):
            code.host.model.make_upload((b.position, a.direction))
        a.tree.destroy()
        with pytest.raises((RuntimeError, ValueError), match="closed|retired"):
            a.update([0] * 6)
        b.update([1] * 6)
    reference = original.Model()
    reference.update([1, 2, 3, 4, 5, 6])
    np.testing.assert_array_equal(reference.position.to_numpy(), [1, 2, 3])


@pytest.mark.parametrize(
    "before,after,diagnostic",
    [
        ("pose_fields = tuple(fields)", "print('side effect')\n    pose_fields = tuple(fields)", "side effect"),
        ("make_upload((self.position, self.direction))", "make_upload(())", "input guard"),
        ("make_upload((self.position, self.direction))", "make_upload(self.unknown)", "declared Field"),
        ("pose_fields = tuple(fields)", "pose_fields = sorted(fields)", "Unproven cold factory"),
        ("return upload", "upload(0)\n    return upload", "must return its numerical definition"),
    ],
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_cold_factory_rejects_unproven_inputs_without_execution(
    tmp_path, monkeypatch, before, after, diagnostic
):
    package = _source_package(tmp_path, monkeypatch, COLD_FACTORY_SOURCE.replace(before, after))
    original = sys.modules["definition_fixture.model"]
    forbidden = {original.Model.__init__.__code__, original.make_upload.__code__}
    previous = sys.getprofile()

    def no_sample(frame, event, arg):
        if event == "call" and frame.f_code in forbidden:
            raise AssertionError("export executed an unproven constructor/factory")

    sys.setprofile(no_sample)
    try:
        with pytest.raises(ti.aot.PackageExportError, match=diagnostic):
            ti.aot.export_package(package, tmp_path / "sdk")
    finally:
        sys.setprofile(previous)
    assert not (tmp_path / "sdk").exists()
