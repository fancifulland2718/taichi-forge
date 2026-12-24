"""Graph receivers, declarations, resource filters and callback templates."""

import json
import subprocess
import sys

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils
from taichi_forge_runtime.aot import Runtime, load_package

from tests.python.aot_package.support.fixtures import _package_runtime_env, _run_package_probe, _source_package
from tests.python.aot_package.support.owners import FREE_RECEIVER_SOURCE

FREE_GRAPH_RECEIVER_SOURCE = (
    FREE_RECEIVER_SOURCE.replace(
        "def forward(receiver, gain):\n    publish(gain, solver=receiver)",
        "def forward(builder, kernel, inputs, *arguments):\n    builder.dispatch(kernel, *arguments, template_args=inputs)",
    )
    .replace(
        "alias = self\n        forward(alias, gain)",
        "graph = self.graph()\n        graph.run({'gain': gain})",
    )
    .replace(
        "builder.dispatch(publish, gain, template_args={'solver': self})",
        "region = builder.create_sequential()\n        inputs = {'solver': self}\n"
        "        forward(region, publish, inputs, gain)\n        builder.append(region)",
    )
)


@pytest.mark.parametrize('change', ['ordinary', 'aliased', 'unknown_type', 'rebound'])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_public_typed_graph_receiver(tmp_path, monkeypatch, change):
    source = FREE_RECEIVER_SOURCE
    source = source.replace('def forward(receiver, gain):\n    publish(gain, solver=receiver)\n', '')
    start, end = source.index('    def update('), source.index('    def record(')
    source = source[:start] + source[end:]
    start, end = source.index('    def writes('), source.index('\nclass Derived')
    source = source[:start] + source[end:]
    source = source.replace('def record(self, builder):', 'def record(self, builder: ti.graph.GraphBuilder):')
    if change == 'aliased':
        source = 'import taichi_forge as frontend\n' + source
        source = source.replace('builder: ti.graph.GraphBuilder', 'builder: frontend.graph.GraphBuilder')
    elif change == 'unknown_type':
        source = source.replace('builder: ti.graph.GraphBuilder', 'builder: object')
    elif change == 'rebound':
        source = source.replace("        gain = ti.graph.Arg", "        builder = object()\n        gain = ti.graph.Arg")
    # No package Host method constructs a builder or calls record().
    package = _source_package(tmp_path, monkeypatch, source)
    if change in ('unknown_type', 'rebound'):
        with pytest.raises(ti.aot.PackageExportError, match='receiver|template input'):
            ti.aot.export_package(package, tmp_path / 'sdk')
        assert package.model.constructors == 0
        return
    manifest = ti.aot.export_package(package, tmp_path / 'sdk')
    assert package.model.constructors == 0
    with Runtime(manifest['target']) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        for n, gain in ((5, 2), (19, 3)):
            normal, loaded = package.Model(n), code.host.Model(n)
            jit_builder, aot_builder = ti.graph.GraphBuilder(), code.graph_builder()
            normal.record(jit_builder)
            loaded.record(aot_builder)
            jit_builder.compile().run({'gain': gain})
            aot_builder.compile().run({'gain': gain})
            np.testing.assert_array_equal(loaded.values.to_numpy(), normal.values.to_numpy())
            np.testing.assert_array_equal(loaded.values.to_numpy(), gain * (np.arange(n) + n))


@pytest.mark.parametrize("mapping", ["direct", "filtered", "unpacked"])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_graph_only_free_receiver_is_discovered_without_recording(tmp_path, monkeypatch, mapping):
    source = FREE_GRAPH_RECEIVER_SOURCE
    if mapping == "unpacked":
        source = source.replace("template_args=inputs)", "template_args={**inputs})")
    if mapping == "filtered":
        source = source.replace(
            "def forward(builder, kernel, inputs, *arguments):\n    builder.dispatch(kernel, *arguments, template_args=inputs)",
            "class Adapter:\n    pass\n\ndef forward(builder, kernel, inputs, *arguments):\n"
            "    compile_args = {name: item.source if isinstance(item, Adapter) else item for name, item in inputs.items()}\n"
            "    named = {name: item.source for name, item in inputs.items() if isinstance(item, Adapter)}\n"
            "    scratch = []\n    scratch.append(named)\n"
            "    builder.dispatch(kernel, *arguments, template_args=compile_args)",
        )
    package = _source_package(tmp_path, monkeypatch, source)

    def no_recording(*args, **kwargs):
        raise AssertionError("Input discovery executed a Graph")

    with monkeypatch.context() as guard:
        guard.setattr(ti.graph.GraphBuilder, "__init__", no_recording)
        manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    owners = manifest["function_entries"]["definition_fixture.model.publish"]["owners"]
    assert len({case["symbol"] for cases in owners.values() for case in cases}) == 1
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(7), code.host.model.Derived(13)
        a.update(3)
        prepared = a.graph().bind(dict(gain=5))
        b.update(11)
        prepared.run()
        prepared.close()
        np.testing.assert_array_equal(a.values.to_numpy(), 5 * (np.arange(7) + 7))
        np.testing.assert_array_equal(b.values.to_numpy(), 11 * (np.arange(13) + 13))
    probe = tmp_path / "graph_only_consume.py"
    probe.write_text(
        """
import importlib.abc, sys
import numpy as np
from taichi_forge_runtime.aot import Runtime, load_package
class NoSource(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
            raise ImportError(fullname)
sys.meta_path.insert(0, NoSource())
with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
    a, b = code.host.Model(17), code.host.model.Derived(129)
    prepared = a.graph().bind(dict(gain=2))
    b.update(3)
    prepared.run()
    prepared.close()
    np.testing.assert_array_equal(a.values.to_numpy(), 2 * (np.arange(17) + 17))
    np.testing.assert_array_equal(b.values.to_numpy(), 3 * (np.arange(129) + 129))
print('GRAPH_FREE_RECEIVER_OK')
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
    assert "GRAPH_FREE_RECEIVER_OK" in result.stdout


@pytest.mark.parametrize(
    "change", ["mutation", "escape", "fake_builder", "alias_mutation", "fake_dispatch", "known_mutator"]
)
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_graph_free_receiver_rejects_unproven_forwarding(tmp_path, monkeypatch, change):
    source = FREE_GRAPH_RECEIVER_SOURCE
    if change == "mutation":
        source = source.replace(
            "inputs = {'solver': self}", "inputs = {'solver': self}\n        inputs['solver'] = object()"
        )
    elif change == "escape":
        source = source.replace("inputs = {'solver': self}", "inputs = {'solver': self}\n        mutate(inputs)")
    elif change == "alias_mutation":
        source = source.replace(
            "inputs = {'solver': self}", "inputs = {'solver': self}\n        other = inputs\n        other.clear()"
        )
    elif change == "fake_dispatch":
        source = source.replace(
            "inputs = {'solver': self}", "inputs = {'solver': self}\n        object().dispatch(inputs)"
        )
    elif change == "known_mutator":
        source += "\ndef mutate(inputs):\n    inputs.clear()\n"
        source = source.replace("inputs = {'solver': self}", "inputs = {'solver': self}\n        mutate(inputs)")
    else:
        source = source.replace("builder = ti.graph.GraphBuilder()", "builder = fake_builder()")
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="receiver|template input"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()


FREE_STATIC_INPUT_SOURCE = (
    FREE_RECEIVER_SOURCE.replace(
        "def publish(gain: ti.f32, solver: ti.template()):",
        "def publish(gain: ti.f32, solver: ti.template(), enabled: ti.template(), increment: ti.template(), note: ti.template()):",
    )
    .replace(
        "solver.values[i] = gain * (i + solver.n)",
        "factor = gain\n        if ti.static(enabled):\n            factor += increment\n        solver.values[i] = factor * (i + solver.n)",
    )
    .replace(
        "publish(gain, solver=receiver)",
        "publish(gain, receiver, False, 2, 'first')\n    publish(gain, receiver, False, 17, 'second')",
    )
    .replace(
        "template_args={'solver': self}",
        "template_args={'solver': self, 'enabled': True, 'increment': 3, 'note': 'graph'}",
    )
    .replace(
        "    def writes(self):",
        "    def offset(self, gain):\n        publish(gain, self, True, 3, 'offset')\n"
        "    def other_offset(self, gain):\n        publish(gain, self, True, 7, 'offset')\n"
        "    def writes(self):",
    )
)


@pytest.mark.parametrize("placement", ["free", "method", "mixin"])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_free_static_input_tuples_share_only_actual_numerical_variants(tmp_path, monkeypatch, placement):
    from zipfile import ZipFile

    source = FREE_STATIC_INPUT_SOURCE
    definition = "definition_fixture.model.publish"
    if placement != "free":
        start, stop = source.index("@ti.kernel"), source.index("\ndef forward")
        numerical = source[start:stop].replace(
            "def publish(gain: ti.f32, solver: ti.template(),", "def publish(self, gain: ti.f32,"
        )
        numerical = numerical.replace("solver.", "self.")
        numerical = "\n".join("    " + line if line else "" for line in numerical.splitlines())
        source = source[:start] + source[stop:]
        if placement == "method":
            source = source.replace("class Model:\n", "class Model:\n" + numerical + "\n")
            definition = "definition_fixture.model.Model.publish"
        else:
            source = source.replace(
                "@ti.data_oriented\nclass Model:",
                "class NumericalMixin:\n" + numerical + "\n\n@ti.data_oriented\nclass Model(NumericalMixin):",
            )
            definition = "definition_fixture.model.NumericalMixin.publish"
        source = source.replace("publish(gain, receiver,", "receiver.publish(gain,").replace(
            "publish(gain, self,", "self.publish(gain,"
        )
        source = source.replace("builder.dispatch(publish,", "builder.dispatch(self.publish,").replace(
            "'solver': self, ", ""
        )
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    assert manifest["version"] >= (50 if placement == "free" else 51)
    assert sys.modules["definition_fixture.model"].constructors == 0
    function = manifest["function_entries"][definition]
    assert function["templates"] == ["solver" if placement == "free" else "self", "enabled", "increment", "note"]
    cases = function["owners"]["definition_fixture.model.Model"]
    # Five actual call tuples, rather than enabled x increment x note products.
    assert len(cases) == 5
    assert len({case["symbol"] for case in cases}) == 3
    assert len([item for item in manifest["entries"].values() if item["definition"].endswith(".publish")]) == 3
    with ZipFile(tmp_path / "sdk/code.tcm") as archive:
        # The automatic Field accessor is a distinct required numerical entry.
        assert len([name for name in archive.namelist() if name.endswith(".bc")]) == len(manifest["entries"]) == 4
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(11), code.host.model.Derived(29)
        a.update(2)
        np.testing.assert_array_equal(a.values.to_numpy(), 2 * (np.arange(11) + 11))
        prepared = a.graph().bind(dict(gain=5))
        b.other_offset(2)
        prepared.run()
        prepared.close()
        np.testing.assert_array_equal(a.values.to_numpy(), 8 * (np.arange(11) + 11))
        np.testing.assert_array_equal(b.values.to_numpy(), 9 * (np.arange(29) + 29))
        for enabled, increment, note in ((True, 9, "graph"), (1, 3, "graph"), (True, 3, object())):
            with pytest.raises(ValueError, match="definition-proven domain|immutable"):
                if placement == "free":
                    code.host.model.publish(1, a, enabled, increment, note)
                else:
                    a.publish(1, enabled, increment, note)
        if placement != "free":
            saved = a.publish
            code.host.model.Model.publish(b, 2, True, 7, "offset")
            saved(4, True, 3, "offset")
            np.testing.assert_array_equal(a.values.to_numpy(), 7 * (np.arange(11) + 11))
            np.testing.assert_array_equal(b.values.to_numpy(), 9 * (np.arange(29) + 29))
            builder = code.host.model.ti.graph.GraphBuilder()
            gain = code.host.model.ti.graph.Arg(code.host.model.ti.graph.ArgKind.SCALAR, "gain", code.host.model.ti.f32)
            with pytest.raises(ValueError, match="bound instance"):
                builder.dispatch(
                    a.publish, gain, template_args={"self": b, "enabled": True, "increment": 3, "note": "graph"}
                )
    probe = tmp_path / "static_input_consume.py"
    probe.write_text(
        """
import importlib.abc, sys
import numpy as np
from taichi_forge_runtime.aot import Runtime, load_package
class NoSource(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
            raise ImportError(fullname)
sys.meta_path.insert(0, NoSource())
with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
    a, b = code.host.Model(17), code.host.model.Derived(65)
    prepared = a.graph().bind(dict(gain=5))
    b.other_offset(4)
    prepared.run()
    prepared.close()
    np.testing.assert_array_equal(a.values.to_numpy(), 8 * (np.arange(17) + 17))
    np.testing.assert_array_equal(b.values.to_numpy(), 11 * (np.arange(65) + 65))
print('STATIC_INPUT_SOURCE_FREE_OK')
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
    assert "STATIC_INPUT_SOURCE_FREE_OK" in result.stdout


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_method_templates_reject_model_driven_static_inputs(tmp_path, monkeypatch):
    source = """
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.values = scope.field(ti.f32, shape=scope.dim('n'))
    @ti.kernel
    def fill(self, gain: ti.template()):
        for i in self.values:
            self.values[i] = gain
    def known(self):
        self.fill(2)
    def unknown(self, gain):
        self.fill(gain)
"""
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="unproven template input"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()


RESOURCE_INPUT_SOURCE = """
import taichi_forge as ti
constructors = 0
@ti.kernel
def transfer(gain: ti.f32, solver: ti.template(), source: ti.template(), target: ti.template()):
    for i in source:
        target[i] = source[i] * gain + solver.n

def forward(owner, source, target, gain):
    transfer(gain, owner, source, target)

@ti.data_oriented
class Model:
    def __init__(self, n: int):
        global constructors
        constructors += 1
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.left = scope.field(ti.f32, shape=scope.dim('n'))
        scope.right = scope.field(ti.f32, shape=scope.dim('n'))
    def update(self, gain):
        forward(self, self.left, self.right, gain)
    def reverse(self, gain):
        forward(self, self.right, self.left, gain)
    def graph(self):
        builder = ti.graph.GraphBuilder()
        gain = ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'gain', ti.f32)
        builder.dispatch(transfer, gain, template_args={'solver': self, 'source': self.left, 'target': self.right})
        return builder.compile()
class Derived(Model):
    pass
"""


RECORD_INPUT_SOURCE = """
from dataclasses import dataclass
factories = 0
@dataclass(frozen=True)
class FieldPair:
    source: object
    target: object
@dataclass(frozen=True)
class Inputs:
    owner: object
    fields: FieldPair
def make_inputs(owner, source, target):
    global factories
    factories += 1
    pair = FieldPair(source, target)
    return Inputs(owner, pair)
def forward_inputs(inputs, gain):
    transfer(gain, inputs.owner, getattr(inputs.fields, 'source'), inputs.fields.target)
"""


FILTERED_RESOURCE_GRAPH_SOURCE = """
class Adapter:
    pass
def filtered_forward(builder, kernel, inputs, *arguments):
    compile_args = {name: item.source if isinstance(item, Adapter) else item for name, item in inputs.items()}
    named = {name: item.source for name, item in inputs.items() if isinstance(item, Adapter)}
    scratch = []
    scratch.append(named)
    builder.dispatch(kernel, *arguments, template_args=compile_args)
"""


def _filtered_resource_graph_source():
    return RESOURCE_INPUT_SOURCE.replace(
        "constructors = 0", "constructors = 0\n" + FILTERED_RESOURCE_GRAPH_SOURCE
    ).replace(
        "builder.dispatch(transfer, gain, template_args={'solver': self, 'source': self.left, 'target': self.right})",
        "check, body = builder.create_sequential(), builder.create_sequential()\n"
        "        filtered_forward(body, transfer, {'solver': self, 'source': self.left, 'target': self.right}, gain)\n"
        "        builder.append(check)\n        builder.append(body)",
    )


@pytest.mark.parametrize("change", ["custom_instance_check", "field_subtype", "shadowed_builtin"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_filtered_field_inputs_require_proven_type_tests(tmp_path, monkeypatch, change):
    source = _filtered_resource_graph_source()
    if change == "custom_instance_check":
        source = source.replace(
            "class Adapter:",
            "class Checks(type):\n    def __instancecheck__(cls, value):\n"
            "        raise AssertionError('Exporter must not execute instance checks')\n"
            "class Adapter(metaclass=Checks):",
        )
    elif change == "field_subtype":
        source = source.replace("isinstance(item, Adapter)", "isinstance(item, ti.MatrixField)")
    else:
        source = source.replace("class Adapter:", "isinstance = lambda value, cls: False\nclass Adapter:")
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="proven|template"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert not (tmp_path / "sdk").exists()


@pytest.mark.parametrize("callback", [False, True, "record", "filtered_graph"])
@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_resource_template_inputs_bind_actual_owner_paths(tmp_path, monkeypatch, callback):
    source = RESOURCE_INPUT_SOURCE
    if callback == "record":
        source = source.replace("constructors = 0", "constructors = 0\n" + RECORD_INPUT_SOURCE)
        source = source.replace(
            "    transfer(gain, owner, source, target)",
            "    inputs = make_inputs(owner, source, target)\n    forward_inputs(inputs, gain)",
        )
    elif callback == "filtered_graph":
        source = _filtered_resource_graph_source()
    elif callback:
        source = source.replace(
            "    def update(self, gain):",
            "    def profile(self, callback):\n        return callback()\n    def update(self, gain):",
        )
        source = source.replace(
            "        forward(self, self.left, self.right, gain)",
            "        self.profile(lambda: forward(self, self.left, self.right, gain))",
        )
        source = source.replace(
            "        forward(self, self.right, self.left, gain)",
            "        self.profile(lambda: forward(self, self.right, self.left, gain))",
        )
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    # Resource-path binding requires v52; later compile-contract revisions
    # apply to all packages without changing this input-binding behavior.
    assert manifest["version"] >= 52
    assert sys.modules["definition_fixture.model"].constructors == 0
    if callback == "record":
        assert sys.modules["definition_fixture.model"].factories == 0
    function = manifest["function_entries"]["definition_fixture.model.transfer"]
    assert len(function["owners"]["definition_fixture.model.Model"]) == 2
    # Existing compiler resource-slot contracts still distinguish a path swap.
    # Inheritance and sizes do not add numerical copies to those two ABIs.
    assert len([e for e in manifest["entries"].values() if e["definition"].endswith(".transfer")]) == 2
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        a, b = code.host.Model(11), code.host.model.Derived(29)
        a.left.from_numpy(np.arange(11, dtype=np.float32))
        b.right.from_numpy(np.arange(29, dtype=np.float32))
        prepared = a.graph().bind(dict(gain=3))
        b.reverse(2)
        prepared.run()
        prepared.close()
        np.testing.assert_array_equal(a.right.to_numpy(), np.arange(11) * 3 + 11)
        np.testing.assert_array_equal(b.left.to_numpy(), np.arange(29) * 2 + 29)
        with pytest.raises(ValueError, match="definition-proven domain"):
            code.host.model.transfer(3, a, b.left, a.right)
        with pytest.raises(ValueError, match="definition-proven domain"):
            code.host.model.transfer(3, a, a.left, a.left)
    probe = tmp_path / "resource_input_consume.py"
    probe.write_text(
        """
import importlib.abc, sys
import numpy as np
from taichi_forge_runtime.aot import Runtime, load_package
class NoSource(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
            raise ImportError(fullname)
sys.meta_path.insert(0, NoSource())
with Runtime(sys.argv[2]) as runtime, load_package(runtime, sys.argv[1]) as code:
    a, b = code.host.Model(17), code.host.model.Derived(65)
    a.left.from_numpy(np.arange(17, dtype=np.float32))
    b.right.from_numpy(np.arange(65, dtype=np.float32))
    call = a.graph().bind(dict(gain=5))
    b.reverse(7)
    call.run()
    call.close()
    np.testing.assert_array_equal(a.right.to_numpy(), np.arange(17) * 5 + 17)
    np.testing.assert_array_equal(b.left.to_numpy(), np.arange(65) * 7 + 65)
print('RESOURCE_INPUT_SOURCE_FREE_OK')
""",
        encoding="utf8",
    )
    result = subprocess.run(
        [sys.executable, "-B", str(probe), str(tmp_path / "sdk"), manifest["target"]],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=90,
        env=_package_runtime_env(resolve=False, no_bytecode=False),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "RESOURCE_INPUT_SOURCE_FREE_OK" in result.stdout


@pytest.mark.parametrize("change", ["mutable", "post_init", "mutated", "ambiguous", "implicit_none"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_record_input_factories_reject_unproven_members(tmp_path, monkeypatch, change):
    records = RECORD_INPUT_SOURCE
    if change == "mutable":
        records = records.replace("@dataclass(frozen=True)", "@dataclass", 1)
    elif change == "post_init":
        records = records.replace(
            "    target: object", "    target: object\n    def __post_init__(self):\n        pass"
        )
    elif change == "mutated":
        records = records.replace(
            "    return Inputs(owner, pair)",
            "    object.__setattr__(pair, 'source', target)\n    return Inputs(owner, pair)",
        )
    elif change == "ambiguous":
        records = records.replace(
            "    return Inputs(owner, pair)",
            "    if owner.n > 3:\n        return Inputs(owner, FieldPair(target, source))\n    return Inputs(owner, pair)",
        )
    else:
        records = records.replace("    return Inputs(owner, pair)",
                                  "    if owner.n > 3:\n        return Inputs(owner, pair)")
    source = RESOURCE_INPUT_SOURCE.replace("constructors = 0", "constructors = 0\n" + records).replace(
        "    transfer(gain, owner, source, target)",
        "    inputs = make_inputs(owner, source, target)\n    forward_inputs(inputs, gain)",
    )
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="proven|template"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()
    assert sys.modules["definition_fixture.model"].constructors == 0
    assert sys.modules["definition_fixture.model"].factories == 0


@pytest.mark.parametrize("change", ["argument", "rebind", "walrus"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_callback_template_inputs_require_stable_closed_sources(tmp_path, monkeypatch, change):
    bodies = {
        "argument": "        callback = lambda owner: transfer(1., owner, owner.left, owner.right)\n        return callback(other)",
        "rebind": "        owner = self\n        callback = lambda: transfer(1., owner, owner.left, owner.right)\n        owner = other\n        return callback()",
        "walrus": "        return (lambda: transfer(1., (owner := other), self.left, self.right))()",
    }
    source = RESOURCE_INPUT_SOURCE.replace(
        "    def update(self, gain):",
        "    def unresolved(self, other):\n" + bodies[change] + "\n    def update(self, gain):",
    )
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ti.aot.PackageExportError, match="proven|template"):
        ti.aot.export_package(package, tmp_path / "sdk")
    assert not (tmp_path / "sdk").exists()


@pytest.mark.parametrize("change", ["unknown", "foreign_path", "undeclared", "swapped_abi"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_resource_template_inputs_reject_unproven_or_wrong_paths(tmp_path, monkeypatch, change):
    source = RESOURCE_INPUT_SOURCE
    if change == "unknown":
        source = source.replace(
            "    def update(self, gain):",
            "    def unknown(self, source, gain):\n"
            "        forward(self, source, self.right, gain)\n"
            "    def update(self, gain):",
        )
    if change == "foreign_path":
        source = source[: source.index("@ti.data_oriented")] + """
class Child:
    def __init__(self, n: int):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.left = scope.field(ti.f32, shape=scope.dim('n'))
        scope.right = scope.field(ti.f32, shape=scope.dim('n'))
class Model:
    def __init__(self, n: int):
        scope = ti.experimental.ResourceScope(self)
        scope.a = Child(n)
        scope.b = Child(n)
    def update(self, gain):
        transfer(gain, self.a, self.b.left, self.a.right)
"""
    package = _source_package(tmp_path, monkeypatch, source)
    if change in ("unknown", "foreign_path"):
        # The foreign-path fixture also retains an uncalled, untyped forwarder;
        # accepting a declared field port does not prove that separate call.
        with pytest.raises(ti.aot.PackageExportError, match="unproven template input|no proven receiver context"):
            ti.aot.export_package(package, tmp_path / "sdk")
        assert not (tmp_path / "sdk").exists()
        return
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    case = manifest["function_entries"]["definition_fixture.model.transfer"]["owners"][
        "definition_fixture.model.Model"
    ][0]
    case["resources"]["source"] = ["missing"] if change == "undeclared" else case["resources"]["target"]
    (tmp_path / "sdk/package.json").write_text(json.dumps(manifest), encoding="utf8")
    with Runtime(manifest["target"]) as runtime:

        def must_not_load(*args, **kwargs):
            raise AssertionError("Invalid resource binding reached native loading")

        monkeypatch.setattr(runtime, "load_module", must_not_load)
        with pytest.raises(ValueError, match="resource path"):
            load_package(runtime, tmp_path / "sdk")


@pytest.mark.parametrize("change", ["dynamic", "duplicate_case", "template_signature", "invalid_value"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_static_input_domains_reject_unknown_and_malformed_sources(tmp_path, monkeypatch, change):
    source = FREE_STATIC_INPUT_SOURCE
    if change == "dynamic":
        source = source.replace(
            "publish(gain, receiver, False, 2, 'first')", "publish(gain, receiver, False, gain, 'first')"
        )
    package = _source_package(tmp_path, monkeypatch, source)
    if change == "dynamic":
        with pytest.raises(ti.aot.PackageExportError, match="unproven template input"):
            ti.aot.export_package(package, tmp_path / "sdk")
        assert not (tmp_path / "sdk").exists()
        return
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    function = manifest["function_entries"]["definition_fixture.model.publish"]
    cases = function["owners"]["definition_fixture.model.Model"]
    if change == "duplicate_case":
        cases.append(cases[0])
    elif change == "template_signature":
        function["templates"].remove("enabled")
    else:
        cases[0]["values"]["enabled"] = ["bool", 1]
    (tmp_path / "sdk/package.json").write_text(json.dumps(manifest), encoding="utf8")
    with Runtime(manifest["target"]) as runtime:

        def must_not_load(*args, **kwargs):
            raise AssertionError("Malformed static cases reached native loading")

        monkeypatch.setattr(runtime, "load_module", must_not_load)
        with pytest.raises(ValueError, match="template input|static value"):
            load_package(runtime, tmp_path / "sdk")


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_package_model_launch_extent_retains_static_selector(tmp_path, monkeypatch):
    source = '''
import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int, width: int, selected: bool):
        self.n, self.width, self.selected = n, width, selected
        scope = ti.experimental.ResourceScope(self)
        scope.dim('n')
        scope.dim('width')
        scope.static('selected', choices=(False, True))
        scope.out = scope.field(ti.i32, shape=scope.dim('n'))
    @ti.kernel
    def step(self):
        width = ti.static(self.width if self.selected else 256)
        ti.loop_config(block_dim=width)
        for i in range(self.n):
            self.out[i] = i % width
'''
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / "sdk")
    with Runtime(manifest["target"]) as runtime, load_package(runtime, tmp_path / "sdk") as code:
        for selected, width in ((False, 64), (True, 32), (True, 128)):
            original = package.Model(259, width, selected)
            original.step()
            model = code.host.Model(259, width, selected)
            model.step()
            np.testing.assert_array_equal(model.out.to_numpy(), original.out.to_numpy())
            np.testing.assert_array_equal(model.out.to_numpy(), np.arange(259) % (width if selected else 256))
