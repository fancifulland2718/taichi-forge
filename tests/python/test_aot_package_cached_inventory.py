"""Write inspection composes cached Host recipes at Graph preparation."""

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge_runtime.aot import Runtime, load_package
from tests import test_utils
from tests.python.test_aot_package import CYCLIC_WRITE_INVENTORY_SOURCE, RECORD_INVENTORY_RECIPE, _source_package


def _cached_recipe(*, outlined=False):
    recipe = RECORD_INVENTORY_RECIPE.split("def named(")[0] + """
def append_step(solver, builder):
    recipe = solver.operations
    record_operations(builder, recipe)

def record_operations(builder, steps):
    for _, operation in steps:
        if isinstance(operation, Operation):
            operation.append_graph(builder)
        else:
            builder.dispatch(operation)
"""
    source = CYCLIC_WRITE_INVENTORY_SOURCE.replace(
        "def append_step(solver, builder):\n    builder.dispatch(solver.step)", recipe)
    source = source.replace("class Model:", """class Model:
    @cached_property
    def operations(self):
        if self.n > 16:
            return (("step", self.step),)
        if self.n == 5:
            direct = Directed(self.unrelated)
            return (("composite", Operation(self.unrelated, direct.record, self.step)),)
        sequence = []
        for sweep in range(self.n):
            sequence.append(self.step if sweep % 2 else self.unrelated)
        return tuple((op.__name__, op) for op in sequence)
""")
    source = source.replace("scope.dim('n')", "scope.dim('n')\n        scope.control = scope.field(ti.f32, shape=self.n)")
    source = source.replace("self.values[i] += 1" if outlined else "self.update(i)", "self.values[i] += 1 + self.control[i]")
    return "from functools import cached_property\n" + source


@pytest.mark.parametrize("outlined", (False, True))
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_forwarded_cached_recipe_uses_prepared_writes(tmp_path, monkeypatch, outlined):
    package = _source_package(tmp_path, monkeypatch, _cached_recipe(outlined=outlined))
    before = ti.lang.impl.get_runtime().get_num_compiled_functions()
    assert ti.aot.check_package(package)["declaration_check"] == "passed"
    assert package.model.constructors == 0
    assert ti.lang.impl.get_runtime().get_num_compiled_functions() == before
    out = tmp_path / "sdk"
    manifest = ti.aot.export_package(package, out, artifact_format="unified-bitcode-library")

    def effects(method):
        definition = "definition_fixture.model.Model." + method
        (entry,) = [e for e in manifest["base"]["entries"].values() if definition in e["definitions"]]
        return entry["resource_effects"]

    # Some compilers cannot prove effects across an outlined numerical call.
    # Keep all of that selected kernel's captures, never other operations.
    assert effects("unrelated")["precision"] == "compiler_proven"
    step_effects = effects("step")
    conservative = step_effects["precision"] == "conservative"
    if conservative:
        assert outlined and "opaque" in step_effects["arguments"].values()
    else:
        assert "read" in step_effects["arguments"].values()
    step_names = ("values", "control") if conservative else ("values",)
    ti.reset()
    with Runtime("x64") as runtime, load_package(runtime, out) as code:
        for n, names in ((5, ("unused",)), (19, step_names), (8, (*step_names, "unused"))):
            model = code.host.Model(n)
            assert model.operations is model.operations
            assert model.step.__name__ == "step" and model.unrelated.__name__ == "unrelated"
            copies = model.checkpoint.copies
            assert len(copies) == len(names)
            assert {id(c.source) for c in copies} == {id(getattr(model, name)) for name in names}
            model.control.from_numpy(np.ones(n, np.float32))
            model.values.from_numpy(np.zeros(n, np.float32))
            model.unused.from_numpy(np.zeros(n, np.int32))
            for checkpoint in copies:
                checkpoint.save()
            model.step()
            model.unrelated()
            for checkpoint in copies:
                checkpoint.restore()
            np.testing.assert_array_equal(model.values.to_numpy(), np.full(n, 0 if "values" in names else 2))
            np.testing.assert_array_equal(model.unused.to_numpy(), np.full(n, 0 if "unused" in names else 3))


@pytest.mark.parametrize("change", ("mutable", "unknown", "shadowed", "effect"))
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_forwarded_cached_recipe_rejects_unproven_sources(tmp_path, monkeypatch, change):
    source = _cached_recipe()
    if change == "mutable":
        source = source.replace("return tuple((op.__name__, op) for op in sequence)", "return sequence")
    elif change == "unknown":
        source = source.replace("self.step if sweep", "self.unknown if sweep")
    elif change == "shadowed":
        source = source.replace("scope.checkpoint = Checkpoint(self)", "self.operations = ()\n        scope.checkpoint = Checkpoint(self)")
    else:
        source = source.replace("sequence = []", "print('opaque')\n        sequence = []")
    package = _source_package(tmp_path, monkeypatch, source)
    with pytest.raises(ValueError, match="write inventory dispatch has no proven Kernel"):
        ti.aot.check_package(package)
    assert package.model.constructors == 0
