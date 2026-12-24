import numpy as np
import pytest

import taichi_forge as ti
from taichi_forge_runtime._dimensions import evaluate_extent, extent_dependencies, freeze_extent, validate_extent
from tests import test_utils


@pytest.mark.parametrize("failure", [False, True])
def test_dimension_visitors_release_resolvers_without_gc(failure):
    import gc
    import types
    import weakref

    def visitors():
        return sum(isinstance(item, types.FunctionType) and item.__module__ == evaluate_extent.__module__
                   and "<locals>" in item.__qualname__ for item in gc.get_objects())

    automatic = gc.isenabled()
    gc.disable()
    try:
        before = visitors()
        for _ in range(32):
            expression = ["add", ["dim", "n"], ["const", 1]]
            resolver = lambda name: -1 if failure else 3
            reference = weakref.ref(resolver)
            if failure:
                with pytest.raises(ValueError, match="intermediate range"):
                    evaluate_extent(expression, resolver)
                expression[2] = ["invalid"]
                for operation in (validate_extent, freeze_extent):
                    with pytest.raises(ValueError, match="Invalid dimension"):
                        operation(expression)
            else:
                validate_extent(expression)
                assert freeze_extent(expression) == ("add", ("dim", "n"), ("const", 1))
                assert evaluate_extent(expression, resolver) == 4
            del resolver
            assert reference() is None
        assert visitors() == before
    finally:
        if automatic:
            gc.enable()


def test_power_of_two_relation_validates_arity_and_integer_range():
    expression = freeze_extent(["ceil_pow2", ["dim", "count"]])
    assert extent_dependencies(expression) == {"count"}
    for count, expected in ((0, 1), (1, 1), (2, 2), (3, 4), (32, 32), (33, 64)):
        assert evaluate_extent(expression, lambda _: count) == expected
    with pytest.raises(ValueError, match="nonnegative"):
        evaluate_extent(expression, lambda _: -1)
    with pytest.raises(ValueError, match="i64"):
        evaluate_extent(expression, lambda _: 2**62 + 1)
    for invalid in (("ceil_pow2",), ("ceil_pow2", ("const", 1), ("const", 2))):
        with pytest.raises(ValueError, match="Invalid dimension"):
            freeze_extent(invalid)


@ti.data_oriented
class _Table:
    def __init__(self, count):
        self.count = count
        self.capacity = 1 << (max(2, 2 * count) - 1).bit_length()
        builder = ti.FieldsBuilder()
        scope = ti.experimental.ResourceScope(self, builder=builder)
        capacity = scope.power_of_two_dim("capacity", (scope.dim("count") * 2).maximum(2))
        scope.table = scope.field(ti.i32, shape=capacity)
        scope.tail = scope.field(ti.i32, shape=scope.dim("count").maximum(1))
        self.tree = builder.finalize()

    @ti.kernel
    def fill(self):
        for i in range(self.capacity):
            self.table[i] = (i + self.count) & (self.capacity - 1)
        for i in self.tail:
            self.tail[i] = self.table[self.capacity - 1] + i

    def record(self, builder):
        builder.dispatch(self.fill)


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_power_of_two_capacity_reuses_code_and_frozen_consumer_relation(tmp_path):
    from taichi_forge_runtime.aot import Runtime

    producer = _Table(3)
    env = ti.aot.Component.from_owner(producer)
    code = env.compile(producer.fill)
    other = _Table(17)
    other_env = ti.aot.Component.from_owner(other)
    assert other_env.compile(other.fill) is code
    code.run(other_env, other)
    np.testing.assert_array_equal(other.table.to_numpy(), (np.arange(64) + 17) & 63)
    np.testing.assert_array_equal(other.tail.to_numpy(), np.arange(17) + 16)
    other.capacity -= 1
    with pytest.raises(ti.TaichiCompilationError, match="Derived dimension self.capacity"):
        code.run(other_env, other)
    other.capacity += 1
    module = ti.aot.Module()
    env.compile_graph(producer.record).export(module, "table")
    archive = tmp_path / "table.tcm"
    module.archive(str(archive))
    backend = "cuda" if ti.cfg.arch == ti.cuda else "cpu"
    ti.reset()
    with Runtime(backend) as runtime:
        component = runtime.load_module(archive).component("table")
        with pytest.raises(ValueError, match="dimension inputs differ"):
            component.instantiate(dict(count=37, capacity=75))
        for count in (0, 37):
            capacity = 1 << (max(2, 2 * count) - 1).bit_length()
            with component.instantiate(dict(count=count)) as instance:
                instance.initialize(zero=component.contract["resources"])
                with instance.prepare() as prepared:
                    prepared.run()
                np.testing.assert_array_equal(
                    np.frombuffer(instance.resource("table").read(), dtype=np.int32),
                    (np.arange(capacity) + count) & (capacity - 1),
                )
                np.testing.assert_array_equal(
                    np.frombuffer(instance.resource("tail").read(), dtype=np.int32),
                    np.arange(max(count, 1)) + ((capacity - 1 + count) & (capacity - 1)),
                )


def test_plan_dimension_exp2_requires_a_bounded_integer_exponent():
    from taichi_forge_runtime._dimensions import Extent

    expr = Extent(("dim", "depth")).exp2().expression
    assert extent_dependencies(expr) == {"depth"}
    for depth in (0, 1, 4, 30):
        assert evaluate_extent(expr, lambda _: depth) == 1 << depth
        assert Extent(("const", depth)).exp2().expression == ("const", 1 << depth)
    for depth in (-1, 31, 2**31 - 1):
        with pytest.raises(ValueError, match="exponent"):
            evaluate_extent(expr, lambda _: depth, min_value=-1)
    with pytest.raises(ValueError, match="Invalid dimension"):
        validate_extent(("exp2", ("const", 1), ("const", 2)))


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_plan_dimension_stays_symbolic_until_the_graph_is_recorded(tmp_path, monkeypatch):
    import importlib
    import sys
    from taichi_forge_runtime.aot import Runtime, load_package

    source = """\
import taichi_forge as ti

@ti.data_oriented
class Tree:
    def __init__(self, count, steps):
        self.count = count
        self.steps = steps
        scope = ti.experimental.ResourceScope(self)
        width = scope.dim("count")
        plan = scope.dim("steps", affects_plan=True)
        scope.values = scope.field(ti.i32, shape=width)
        scope.require_le("fits", width, plan.exp2(), when="values")
        scope.require_le("covered", plan.exp2(), width, when="values")

    @ti.kernel
    def increment(self):
        for j in range(self.count):
            self.values[j] += 1

    def schedule(self):
        builder = ti.graph.GraphBuilder()
        for _ in range(self.steps):
            builder.dispatch(self.increment)
        return builder

    def record(self, builder):
        for _ in range(self.steps):
            builder.dispatch(self.increment)
"""
    path = tmp_path / "plan_fixture.py"
    path.write_text(source, encoding="utf8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, path.stem, raising=False)
    fixture = importlib.import_module(path.stem)
    with pytest.raises(ValueError, match="fits"):
        fixture.Tree(9, 3)
    def module(name, text):
        (tmp_path / (name + ".py")).write_text(text, encoding="utf8")
        monkeypatch.delitem(sys.modules, name, raising=False)
        return importlib.import_module(name)

    bad = module("dynamic_policy", source.replace("affects_plan=True", "affects_plan=steps > 0"))
    with pytest.raises(ValueError, match="affects_plan requires a literal bool"):
        ti.aot.check_package(bad)
    ordinary = module("ordinary_dim", source.replace(", affects_plan=True", "").replace("plan.exp2()", "8"))
    old = ti.aot.export_package(ordinary, tmp_path / "ordinary", build_cache=False)
    assert old["version"] < 105

    out = tmp_path / "library"
    manifest = ti.aot.export_package(fixture, out, build_cache=False)
    assert manifest["version"] == 105
    assert len(manifest["entries"]) == 1 and not manifest["entry_families"]
    tree = fixture.Tree(8, 3)
    module = ti.aot.Module()
    component = ti.aot.Component.from_owner(tree)
    tree.steps = 1
    with pytest.raises(ti.TaichiCompilationError, match="Plan dimension .* changed"):
        component.compile_graph(tree.record)
    tree.steps = 3
    component.compile_graph(tree.record).export(module, "tree")
    archive = tmp_path / "frozen.tcm"
    module.archive(str(archive))
    ti.reset()
    with Runtime("cpu") as runtime, load_package(runtime, tmp_path / "ordinary") as package:
        package.host.Tree(8, 3)
    with Runtime("cpu") as runtime, load_package(runtime, out) as package:
        for steps in (3, 4):
            owner = package.host.Tree(1 << steps, steps)
            owner.values.fill(0)
            graph = owner.schedule().compile()
            graph.run({})
            np.testing.assert_array_equal(owner.values.to_numpy(), np.full(1 << steps, steps))
            builder = owner.schedule()
            owner.steps += 1
            with pytest.raises(ValueError, match="Plan parameter|Dimension constraint"):
                builder.compile()
        with pytest.raises(ValueError, match="covered"):
            package.host.Tree(7, 3)
        frozen = runtime.load_module(archive).component("tree")
        for count, reason in ((7, "covered"), (9, "fits")):
            with pytest.raises(ValueError, match=reason):
                frozen.instantiate(dict(count=count), configuration=dict(steps=3))
        with pytest.raises(ValueError, match="steps"):
            frozen.instantiate(dict(count=16), configuration=dict(steps=4))

    # A plan declaration cannot be reinterpreted under an older dimension contract.
    import json
    from taichi_forge_runtime.aot._package_manifest import decode_manifest, materialize_manifest

    file = out / "package.json"
    downgraded = materialize_manifest(decode_manifest(json.loads(file.read_bytes())))
    downgraded["version"] = 104
    file.write_text(json.dumps(downgraded), encoding="utf8")
    with Runtime("cpu") as runtime, pytest.raises(ValueError, match="version 105"):
        load_package(runtime, out)
