"""Variant coverage, actual code reuse, bounded builds and cold selection."""

import json
import os
import struct
import subprocess
import sys
from zipfile import ZipFile

import pytest
import taichi_forge as ti
from taichi_forge.aot import BuildBudget, Component, ComponentBuildError, RootOption, Variant, build_variants
from taichi_forge.lang import kernel_impl
from taichi_forge_runtime.aot import Runtime, inspect_component_variants
from tests import test_utils
from tests.python.aot.components.test_aot_component_configuration import _ConfiguredModel, _configured


def test_package_variant_frontier_keeps_one_pending_copy_per_selection(monkeypatch):
    from collections import deque
    from types import SimpleNamespace
    from taichi_forge.aot._package_export.compilation import variants
    from taichi_forge_runtime._static_values import static_key

    queued = set()

    class UniqueFrontier(deque):
        def append(self, selection):
            identity = tuple(sorted(selection.items()))
            assert identity not in queued, "Repeated selections retain duplicate frontier work"
            queued.add(identity)
            super().append(selection)

        def __init__(self, items):
            super().__init__()
            for item in items:
                self.append(item)

    monkeypatch.setattr(variants, "deque", UniqueFrontier)
    owner = SimpleNamespace(a=True, b=True, c=True, unused=True)
    schema = {name: dict(kind="static", choices=[static_key(False), static_key(True)])
              for name in vars(owner)}
    calls = []

    class Compiler:
        def compile(self, entry, *args, owner, template_args):
            reads = ("a", "b", "c") if owner.a else ("a",)
            captured = {name: static_key(getattr(owner, name)) for name in reads}
            calls.append(captured)
            return SimpleNamespace(static=captured, objects={})

    codes = variants.compile_static_variants(Compiler(), SimpleNamespace(_primal=None), (), owner, schema)
    assert len(codes) == len(calls) == 5
    assert len(queued) <= 8 and all("unused" not in dict(item) for item in queued)
    assert vars(owner) == dict(a=True, b=True, c=True, unused=True)
    assert {(tuple(code.static["b"]), tuple(code.static["c"])) for code in codes if "b" in code.static} == {
        (tuple(static_key(b)), tuple(static_key(c))) for b in (False, True) for c in (False, True)
    }


@pytest.mark.parametrize("optional_record", [False, True])
def test_package_variant_frontier_reuses_missing_resource_proof(optional_record):
    from collections import Counter
    from types import SimpleNamespace
    from taichi_forge.aot._component import _DefinitionMissingResource
    from taichi_forge.aot._package_export.compilation.variants import compile_static_variants
    from taichi_forge_runtime._static_values import static_key

    workspace = SimpleNamespace() if optional_record else True
    owner = SimpleNamespace(use=False, a=True, b=True, workspace=workspace)
    schema = {name: dict(kind="static", choices=[static_key(False), static_key(True)])
              for name in vars(owner)}
    if optional_record:
        schema['workspace'] = dict(kind='record', optional=True)
    failures = Counter()

    class Compiler:
        def compile(self, entry, *args, owner, template_args):
            static, objects = {'use': static_key(owner.use)}, {}
            if owner.use:
                present = owner.workspace is not None if optional_record else owner.workspace
                if optional_record:
                    objects['workspace'] = present
                else:
                    static['workspace'] = static_key(present)
                if not present:
                    failures['missing'] += 1
                    raise _DefinitionMissingResource('workspace', SimpleNamespace(static=static, objects=objects))
            else:
                static.update((name, static_key(getattr(owner, name))) for name in ('a', 'b'))
            return SimpleNamespace(static=static, objects=objects)

    codes = compile_static_variants(Compiler(), SimpleNamespace(_primal=None), (), owner, schema)
    assert len(codes) == 5 and failures['missing'] == 1
    assert len([code for code in codes if code.static['use'] == static_key(True)]) == 1
    assert {tuple(code.static[name][1] for name in ('a', 'b'))
            for code in codes if 'a' in code.static} == {(a, b) for a in (False, True) for b in (False, True)}
    assert not owner.use and owner.a and owner.b and owner.workspace is workspace


def test_package_reference_frontier_keeps_unrelated_owners_independent():
    from types import SimpleNamespace
    from taichi_forge.aot._package_export.compilation.variants import compile_static_variants
    from taichi_forge_runtime._static_values import static_key

    owner = SimpleNamespace(flag=True, child=SimpleNamespace(parent=SimpleNamespace(flag=True)),
                            other=SimpleNamespace(flag=True))
    schema = {
        name: dict(kind="static", path=path, choices=[static_key(False), static_key(True)])
        for name, path in (("flag", ["flag"]), ("borrowed", ["child", "parent", "flag"]),
                           ("independent", ["other", "flag"]))
    }
    schema['reference'] = dict(kind='owner_input', path=['child', 'parent'], reference_path=[])

    class Compiler:
        def compile(self, entry, *args, owner, template_args):
            assert owner.flag == owner.child.parent.flag
            return SimpleNamespace(static={name: static_key(value) for name, value in (
                ('flag', owner.flag), ('borrowed', owner.child.parent.flag), ('independent', owner.other.flag))},
                objects={})

    codes = compile_static_variants(Compiler(), SimpleNamespace(_primal=None), (), owner, schema)
    assert len(codes) == 4
    assert {(code.static['flag'][1], code.static['independent'][1]) for code in codes} == {
        (a, b) for a in (False, True) for b in (False, True)}
    assert owner.flag and owner.child.parent.flag and owner.other.flag


@pytest.mark.parametrize("constrained", [False, True])
@pytest.mark.parametrize("referenced", [False, True])
def test_fixed_layout_restricts_inner_static_choices(constrained, referenced):
    from types import SimpleNamespace
    from taichi_forge.aot._package_export.compilation.variants import compile_static_variants
    from taichi_forge_runtime._static_values import static_key

    owner = SimpleNamespace(layout=constrained, events=False)
    schema = {name: dict(kind="static", choices=[static_key(False), static_key(True)]) for name in vars(owner)}
    schema["events"]["excluded_static_pairs"] = [("layout", True, True)]
    if referenced:
        owner.child = SimpleNamespace(parent=owner)
        schema["parent"] = dict(kind="owner_input", path=["child", "parent"], reference_path=[])
        schema["borrowed"] = dict(schema["layout"], path=["child", "parent", "layout"])
    visited = []

    class Compiler:
        def compile(self, entry, *args, owner, template_args):
            visited.append((owner.layout, owner.events))
            assert not (owner.layout and owner.events)
            return SimpleNamespace(static={"events": static_key(owner.events)}, objects={})

    rejected = []
    compile_static_variants(Compiler(), SimpleNamespace(_primal=None), (), owner, schema,
                            fixed={"layout": constrained}, rejected=rejected)
    assert visited == ([(True, False)] if constrained else [(False, False), (False, True)])
    assert rejected == ([{"layout": static_key(True)}] if constrained else [])


@pytest.mark.parametrize("source", [None, False, True])
@pytest.mark.parametrize("dependent", [None, False, True])
def test_static_exclusion_survives_fixing_either_layout_axis(source, dependent):
    from itertools import product
    from types import SimpleNamespace
    from taichi_forge.aot._package_export.compilation.variants import compile_static_variants
    from taichi_forge_runtime._static_values import static_key

    owner = SimpleNamespace(source=False, dependent=False)
    schema = {n: dict(kind="static", choices=[static_key(False), static_key(True)]) for n in vars(owner)}
    schema["dependent"]["excluded_static_pairs"] = [("source", True, True)]
    fixed = {n: v for n, v in zip(vars(owner), (source, dependent)) if v is not None}
    seen = []

    class Compiler:
        def compile(self, entry, *args, owner, template_args):
            seen.append((owner.source, owner.dependent))
            return SimpleNamespace(static={n: static_key(v) for n, v in vars(owner).items()}, objects={})

    rejected = []
    compile_static_variants(Compiler(), SimpleNamespace(_primal=None), (), owner, schema, fixed=fixed, rejected=rejected)
    assert sorted(seen) == [(a, b) for a, b in product((False, True), repeat=2)
                            if (source is None or source is a) and (dependent is None or dependent is b)
                            and not (a and b)]
    if fixed and all(fixed.values()):
        assert rejected == [{n: static_key(v) for n, v in fixed.items()}]
    assert not owner.source and not owner.dependent


@pytest.mark.parametrize("fixed", [{}, {"a": False}, {"a": True}, {"a": False, "b": False}])
def test_joint_static_exclusion_keeps_legal_neighbors(fixed):
    from itertools import product
    from types import SimpleNamespace
    from taichi_forge.aot._package_export.compilation.variants import compile_static_variants
    from taichi_forge_runtime._static_values import static_key

    owner = SimpleNamespace(a=False, b=False, c=False, grouped=False)
    schema = {name: dict(kind="static", choices=[static_key(False), static_key(True)]) for name in vars(owner)}
    guards = ("a", "b", "c")
    schema["grouped"]["excluded_static_pairs"] = [(name, True, False) for name in guards]
    schema["grouped"]["excluded_static_groups"] = [(guards, False, True)]
    seen = []

    class Compiler:
        def compile(self, entry, *args, owner, template_args):
            assert owner.grouped == (owner.a or owner.b or owner.c)
            seen.append(tuple(vars(owner).values()))
            return SimpleNamespace(static={n: static_key(v) for n, v in vars(owner).items()}, objects={})

    compile_static_variants(Compiler(), SimpleNamespace(_primal=None), (), owner, schema, fixed=fixed, rejected=[])
    expected = [(*values, any(values)) for values in product((False, True), repeat=3)
                if fixed.items() <= dict(zip(guards, values)).items()]
    assert sorted(seen) == expected
    assert not any(vars(owner).values())


@pytest.mark.parametrize("fixed,projection", [
    ({"enabled": True, "skip": False}, None),
    ({"enabled": True, "skip": False, "mesh": True}, None),
    ({"enabled": False, "skip": False}, None),
    ({"enabled": True, "skip": True}, None),
    ({"enabled": True}, None),
    ({}, None),
    ({"enabled": True, "skip": False}, "prepare_static"),
    ({"enabled": True, "skip": False}, "dynamic_storage_condition"),
])
def test_nested_static_exclusion_requires_all_layout_premises(fixed, projection):
    from itertools import product
    from types import SimpleNamespace
    from taichi_forge.aot._package_export.compilation.variants import compile_static_variants
    from taichi_forge_runtime._static_values import static_key

    owner = SimpleNamespace(enabled=False, skip=False, mesh=False, narrow=False)
    # Both choices initially True: discarding this invalid default without
    # visiting both neighbors would lose legal layouts.
    schema = {n: dict(kind="static", choices=[static_key(True), static_key(False)]) for n in vars(owner)}
    schema["mesh"]["conditions"] = {"enabled": True}
    schema["narrow"].update(conditions={"skip": False}, excluded_static_pairs=[("mesh", True, True)])
    if projection:
        schema["enabled"][projection] = True
    calls = []

    class Compiler:
        def compile(self, entry, *args, owner, template_args):
            calls.append((owner.mesh, owner.narrow))
            return SimpleNamespace(static={n: static_key(getattr(owner, n)) for n in ("mesh", "narrow")}, objects={})

    rejected = []
    compile_static_variants(Compiler(), SimpleNamespace(_primal=None), (), owner, schema,
                            fixed=fixed, rejected=rejected)
    active = fixed.get("enabled") is True and fixed.get("skip") is False and not projection
    assert sorted(calls) == [(mesh, narrow) for mesh, narrow in product((False, True), repeat=2)
                             if fixed.get("mesh", mesh) is mesh and not (active and mesh and narrow)]
    assert rejected == ([{n: static_key(v) for n, v in fixed.items()}] if active else [])
    assert not any(vars(owner).values())


@pytest.mark.parametrize("indirect", [False, True])
def test_nested_group_keeps_layout_dependencies_on_replay(indirect):
    from itertools import product
    from types import SimpleNamespace
    from taichi_forge.aot._package_export.compilation.variants import compile_static_variants
    from taichi_forge_runtime._static_values import static_key

    owner = SimpleNamespace(enabled=False, a=True, b=True, grouped=True)
    schema = {n: dict(kind="static", choices=[static_key(False), static_key(True)]) for n in vars(owner)}
    schema["grouped"].update(conditions={"enabled": True},
                             excluded_static_pairs=[("a", True, False), ("b", True, False)],
                             excluded_static_groups=[(("a", "b"), False, True)])
    owner.child = SimpleNamespace(parent=owner)
    schema["ref"] = dict(kind="owner_input", path=["child", "parent"], reference_path=[])
    schema["borrowed"] = dict(schema["enabled"], path=["child", "parent", "enabled"])
    fixed = {"borrowed" if indirect else "enabled": True}
    families = {}
    cache = SimpleNamespace(capture_scope=lambda *args: "scope", family_key=lambda *args: "old",
                            previous_family=families.get, remember_family=families.__setitem__, entry_family_hits=0)
    compilation = SimpleNamespace(static_preparation=None, capture_cache=cache, portable=False, object_kernel=None,
                                  symbol=lambda code: code._package_capture_digest)
    entry = SimpleNamespace(_primal=SimpleNamespace(_package_compilation=compilation, _component_candidates=[]))
    seen = []

    class Compiler:
        def compile(self, entry, *args, owner, template_args):
            return self._compile(entry, args, owner, template_args, cached_entry=None)

        def _compile(self, entry, args, owner, template_args, cached_entry):
            assert owner.enabled
            values = owner.a, owner.b, owner.grouped
            seen.append((cached_entry is not None, values))
            if cached_entry:
                assert cached_entry == (str(values), str(values))
            static = {n: static_key(getattr(owner, n)) for n in ("a", "b", "grouped")}
            return SimpleNamespace(static=static, objects={}, _package_capture_digest=str(values))

    for warm in (False, True):
        seen.clear()
        rejected = []
        compile_static_variants(Compiler(), entry, (), owner, schema, fixed=fixed, rejected=rejected)
        # A reference-only selection does not prove the parent's own layout.
        assert sorted(seen) == [(warm, values) for values in product((False, True), repeat=3)
                                if indirect or values[2] == (values[0] or values[1])]
        assert rejected == ([] if indirect else [{"enabled": static_key(True)}])
        assert not owner.enabled and owner.a and owner.b and owner.grouped
    assert ("old" in families) == indirect
    assert cache.entry_family_hits == 1


def test_consumer_choices_follow_references_without_changing_the_source():
    from taichi_forge.aot._component import _capture_id
    from taichi_forge.aot._package_export.compilation.variants import _consumer_schema
    from taichi_forge_runtime._static_values import static_key

    full = [static_key(False), static_key(True)]
    a, b = (_capture_id((n, "active")) for n in ("body", "alias"))
    schema = {
        "body": dict(kind="owner_input", owner_static_choices={"active": (static_key(True),)}),
        "alias": dict(kind="owner_input", reference_path=["body"]),
        a: dict(kind="static", choices=full, path=["body", "active"]),
        b: dict(kind="static", choices=full, path=["alias", "active"]),
    }
    projected = _consumer_schema(schema)
    for key in (a, b):
        assert projected[key]["choices"] == [static_key(True)]
        assert schema[key]["choices"] == full


def test_package_owner_frontier_deduplicates_shared_child_choices(monkeypatch):
    from collections import deque
    from types import SimpleNamespace
    from taichi_forge.aot._package_export.compilation import variants
    from taichi_forge_runtime._static_values import static_key

    queued = set()

    class UniqueFrontier(deque):
        def append(self, selection):
            key = tuple(sorted(selection.items()))
            assert key not in queued, "Numerical variants queued the same child choice repeatedly"
            queued.add(key)
            super().append(selection)

        def __init__(self, items):
            super().__init__()
            for item in items:
                self.append(item)

    calls = []
    kernel = object()

    class Graph:
        def entry_query_paths(self, identity, method, schema, paths):
            assert (identity, method) == ("Parent", "step")
            return frozenset(), frozenset()

        def context(self, identity, selection):
            calls.append(dict(selection))
            selected = selection.get(("flag",), False)
            schema = {
                "flag": dict(kind="static", choices=[static_key(False), static_key(True)]),
                "child": dict(
                    kind="owner", owner_type="B" if selected else "A",
                    choice_guards={"flag": selected},
                    owner_alternatives=[dict(conditions={"flag": value}) for value in (False, True)],
                ),
            }
            environment = SimpleNamespace(
                _paths={"flag": ("flag",), "child_value": ("child", "value")}, _source_scope_paths={}
            )
            return SimpleNamespace(flag=selected), None, environment, schema

    def compile_choices(environment, entry, arguments, owner, schema, **kwargs):
        # Several numerical implementations discover the same owner choices.
        assert kwargs["owner_type"] == "Parent"
        return [
            SimpleNamespace(kernel=kernel, key=(owner.flag, i), static={"flag": static_key(owner.flag)},
                            objects={}, used={"child_value"}, fixed_dependencies={})
            for i in range(3)
        ]

    monkeypatch.setattr(variants, "deque", UniqueFrontier)
    monkeypatch.setattr(variants, "compile_static_variants", compile_choices)
    entry = SimpleNamespace(_primal=SimpleNamespace(func=SimpleNamespace(__name__="step")))
    results = variants.compile_owner_variants(Graph(), "Parent", entry, ())
    assert calls == [{}, {("flag",): True}]  # The default already selected False.
    assert {code.key for code, *_ in results} == {(value, i) for value in (False, True) for i in range(3)}
    assert len(results) == 6 and len(queued) == 2


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_candidate_static_rejection_precedes_storage_validation(monkeypatch):
    from taichi_forge.aot import _component

    owner, environment = _ConfiguredModel(7), _configured()
    code = environment.compile(owner.evaluate)

    def storage_validation(*args, **kwargs):
        raise ValueError("storage validation is still required for matching candidates")

    monkeypatch.setattr(_component, "_dimension_value", storage_validation)
    owner.scale = False
    assert code.dependency_mismatch(environment, owner) == "static value 'scale'"
    owner.scale = True
    with pytest.raises(ValueError, match="storage validation is still required"):
        code.dependency_mismatch(environment, owner)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_candidate_lookup_filters_static_choices_but_rechecks_bindings(monkeypatch):
    from taichi_forge.aot import _component

    owner, environment = _ConfiguredModel(7), _configured()
    scaled = environment.compile(owner.evaluate)
    owner.scale = False
    plain = environment.compile(owner.evaluate)
    checks = []
    original = _component._ComponentCode.dependency_mismatch

    def checked(code, *args, **kwargs):
        checks.append(code)
        return original(code, *args, **kwargs)

    monkeypatch.setattr(_component._ComponentCode, "dependency_mismatch", checked)
    assert environment.compile(owner.evaluate) is plain
    assert checks == [plain]
    checks.clear()
    owner.scale = True
    assert environment.compile(owner.evaluate) is scaled
    assert checks == [scaled]
    # A later lookup must reread configuration and validate the selected
    # candidate's real storage. The rejection filter grants no admission.
    owner.active = owner.capacity + 1
    with pytest.raises(ti.TaichiCompilationError, match="capacity|extent|active"):
        environment.compile(owner.evaluate)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_candidate_lookup_keeps_absent_nested_static_paths_unread():
    from types import SimpleNamespace
    from taichi_forge.aot._component import Array, Record, StaticValue

    @ti.data_oriented
    class Model:
        @ti.kernel
        def evaluate(self):
            value = 3
            if ti.static(self.options is not None):
                if ti.static(self.options.scale):
                    value = 7
            self.out[0] = value

    owner = Model()
    owner.out = ti.ndarray(ti.i32, 1)
    owner.options = SimpleNamespace(scale=True)
    environment = Component(options=Record(optional=True, scale=StaticValue()), out=Array(ti.i32, 1))
    present = environment.compile(owner.evaluate)
    owner.options = None
    absent = environment.compile(owner.evaluate)
    assert absent is not present
    for options, expected, code in ((SimpleNamespace(scale=True), 7, present), (None, 3, absent)):
        owner.options = options
        assert environment.compile(owner.evaluate) is code
        code.run(environment, owner)
        assert owner.out[0] == expected


@ti.data_oriented
class _VariantModel(_ConfiguredModel):
    def record_options(self, builder, *, include_capacity=False):
        builder.dispatch(self.evaluate)
        if include_capacity:
            builder.dispatch(self.capacity_pass)

    def record_configuration(self, builder, *, configuration):
        builder.dispatch(self.evaluate)


def _requests():
    env = Component(**_configured().declarations, include_capacity=RootOption(choices=(False, True)))
    first, other = _VariantModel(7), _VariantModel(37, unused_mode="b")
    return [
        Variant(env, first.record_options),
        Variant(env, first.record_options, include_capacity=True),
        Variant(env, other.record_options, include_capacity=True),
    ]


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_variant_family_collects_distinct_declared_domains_without_cartesian_coverage(tmp_path):
    models = [_VariantModel(7, unused_mode=mode) for mode in ("a", "b")]
    built = build_variants([
        Variant(_configured(scale=(True,), unused=(model.unused_mode,)), model.record)
        for model in models
    ])
    assert len(built.report["kernel_variants"]) == 1
    module = ti.aot.Module()
    manifest = built.export(module, "collected")
    assert manifest["version"] == 2
    assert manifest["required_capabilities"] == ["component_variant_selection_v2"]
    assert len(manifest["cases"]) == 2
    assert len(manifest["exported_kernel_entries"]) == 1
    artifact = tmp_path / "collected.tcm"
    module.archive(str(artifact))
    built.close()
    info = inspect_component_variants(artifact, "collected")
    with Runtime("cpu") as runtime, runtime.load_module(artifact) as loaded:
        family = loaded.component_variants("collected")
        detached = family.contract_view()
        for selector in (info, family):
            view = selector.contract_view()
            assert view == manifest and list(view) == list(selector.contract)
            view["cases"].clear()
            view["domain"].clear()
            assert selector.contract == selector.contract_view() == manifest
        for mode in ("a", "b"):
            configuration = dict(scale=True, extra_stage=False, unused_mode=mode)
            code = family.select(configuration)
            assert code.contract == info.select(configuration).contract
            assert code.contract["configuration"]["unused_mode"]["choices"] == [["str", mode]]
            with code.instantiate(dict(capacity=11, active=9), configuration=configuration) as instance:
                instance.initialize(zero=code.contract["resources"])
                with instance.prepare(values=dict(gravity=[3, 0, 0])) as call:
                    call.run()
                assert struct.unpack("<11f", instance.resource("x").read()) == (6,) * 9 + (0,) * 2
        for selector in (info, family):
            with pytest.raises(ValueError, match="No exported component variant.*extra_stage"):
                selector.select(dict(scale=True, extra_stage=True, unused_mode="a"))
            with pytest.raises(ValueError, match="outside its declared domain"):
                selector.select(dict(scale=1, extra_stage=False, unused_mode="a"))
    assert detached == info.contract
    with pytest.raises(RuntimeError):
        family.contract_view()
    # A family cannot broaden its domain independently of its compiled roots.
    invalid = tmp_path / "invented_domain.tcm"
    with ZipFile(artifact) as source, ZipFile(invalid, "w") as target:
        for name in source.namelist():
            data = source.read(name)
            if name == "component_families/collected.json":
                facts = json.loads(data)
                facts["domain"]["unused_mode"].append(["str", "invented"])
                data = json.dumps(facts)
            target.writestr(name, data)
    with pytest.raises(ValueError, match="domain differs from its actual compiled roots"):
        inspect_component_variants(invalid, "collected")
    with Runtime("cpu") as runtime, runtime.load_module(invalid) as loaded:
        with pytest.raises(ValueError, match="domain differs from its actual compiled roots"):
            loaded.component_variants("collected")


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_build_has_no_implicit_configuration_or_kernel_limit():
    # Cross the former default configuration ceiling while compiling just one
    # numerical entry. Host choices still have an explicit finite legal domain.
    choices = tuple(range(65))
    env = Component(**_configured().declarations, configuration=RootOption(choices=choices))
    model = _VariantModel(2)
    built = build_variants(Variant(env, model.record_configuration, configuration=value) for value in choices)
    report = built.report
    assert len(report["completed_configurations"]) == 65
    assert len(report["kernel_variants"]) == 1
    assert next(iter(report["kernel_variants"].values()))["uses"] == 65
    assert report["budget"] == dict(max_configurations=None, max_kernel_variants=None, max_seconds=None)
    assert not report["missing_configurations"]


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_variant_coverage_uses_existing_code_and_execution_plans(tmp_path):
    built = build_variants(_requests(), budget=BuildBudget(max_configurations=3, max_kernel_variants=2))
    assert len(built.report["kernel_variants"]) == 2
    assert sorted(row["uses"] for row in built.report["kernel_variants"].values()) == [2, 3]
    assert not built.report["missing_configurations"]
    module = ti.aot.Module()
    manifest = built.export(module, "configured")
    assert len(manifest["cases"]) == 3 and len(manifest["exported_kernel_entries"]) == 2
    artifact = tmp_path / "variants.tcm"
    module.archive(str(artifact))
    built.close()
    built.close()
    with pytest.raises(RuntimeError, match="family is closed"):
        built.select({})
    with pytest.raises(RuntimeError, match="family is closed"):
        built.export(module, "closed_family")
    info = inspect_component_variants(artifact, "configured")
    assert info.target == "x64"
    assert info.contract == manifest
    with Runtime("cpu") as runtime:
        loaded = runtime.load_module(artifact)
        variants = loaded.component_variants("configured")
        assert variants.configuration_sources() == info.configuration_sources()
        base = dict(scale=True, extra_stage=False, unused_mode="a", include_capacity=False)
        with pytest.raises(ValueError, match="No exported component variant"):
            variants.select({**base, "unused_mode": "b"})
        with pytest.raises(ValueError, match="outside its declared domain"):
            variants.select({**base, "scale": 1})
        for mode, capacity in (("a", False), ("b", True)):
            configuration = {**base, "unused_mode": mode, "include_capacity": capacity}
            selected = variants.select(configuration)
            assert info.select(configuration).contract == selected.contract
            with variants.instantiate(dict(capacity=41, active=37), configuration=configuration) as instance:
                instance.initialize(zero=selected.contract["resources"])
                with instance.prepare(values=dict(gravity=[5, 7, 9])) as call:
                    call.run()
                assert struct.unpack("<41f", instance.resource("x").read()) == tuple([10] * 37 + [0] * 4)
                if capacity:
                    assert struct.unpack("<41f", instance.resource("y").read()) == tuple(range(41))
        loaded.close()
        with pytest.raises(RuntimeError, match="closed"):
            variants.select(base)
    # JSON formatting is not an ABI limit. Reuse the compiled artifact to cross
    # the former 4 MiB ceiling without generating thousands of numerical entries.
    large = tmp_path / "large_contract.tcm"
    with ZipFile(artifact) as source, ZipFile(large, "w") as target:
        for name in source.namelist():
            data = source.read(name)
            if name == "component_families/configured.json":
                data += b"\n" * (4 * 1024 * 1024)
            target.writestr(name, data)
    with Runtime("cpu") as runtime:
        assert len(runtime.load_module(large).component_variants("configured").contract["cases"]) == 3
    # The selector validates references/coverage against actual root contracts.
    bad = tmp_path / "inconsistent.tcm"
    with ZipFile(artifact) as source, ZipFile(bad, "w") as target:
        for name in source.namelist():
            data = source.read(name)
            if name == "component_families/configured.json":
                contract = json.loads(data)
                contract["cases"][0]["semantic_key"] = "wrong"
                data = json.dumps(contract)
            target.writestr(name, data)
    with Runtime("cpu") as runtime:
        with pytest.raises(ValueError, match="actual compiled root"):
            runtime.load_module(bad).component_variants("configured")
    with pytest.raises(ValueError, match="actual compiled root"):
        inspect_component_variants(bad, "configured")


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_family_inspection_preserves_cold_selection_and_source_provenance(tmp_path):
    built = build_variants(_requests())
    module = ti.aot.Module()
    manifest = built.export(module, "configured")
    artifact = tmp_path / "variants.tcm"
    module.archive(str(artifact), shared_component_contracts=True, shared_execution_plans=True)
    info = inspect_component_variants(artifact, "configured")
    base = dict(scale=True, extra_stage=False, unused_mode="a", include_capacity=False)
    with pytest.raises(ValueError, match="configuration inputs differ"):
        info.select({"scale": True})
    with pytest.raises(ValueError, match="outside its declared domain"):
        info.select({**base, "scale": 1})
    with pytest.raises(ValueError, match="No exported component variant"):
        info.select({**base, "unused_mode": "b"})
    sources = info.configuration_sources()
    sources["scale"]["path"].append("changed")
    assert info.configuration_sources()["scale"]["path"] == ["scale"]
    info.contract["cases"].clear()
    assert len(info.contract["cases"]) == 3
    with ZipFile(artifact) as archive:
        directory = tmp_path / "directory"
        archive.extractall(directory)
    assert inspect_component_variants(directory, "configured").select(base).contract == info.select(base).contract
    # A fresh consumer cannot import the numerical frontend or load native code.
    probe = r'''
import ctypes, importlib.abc, sys
class NoFrontend(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in ('taichi', 'taichi_forge'):
            raise AssertionError('numerical frontend imported')
sys.meta_path.insert(0, NoFrontend())
def no_native(*args, **kwargs):
    raise AssertionError('native library loaded')
ctypes.CDLL = no_native
if hasattr(ctypes, 'WinDLL'):
    ctypes.WinDLL = no_native
from taichi_forge_runtime.aot import inspect_component_variants
family = inspect_component_variants(sys.argv[1], 'configured')
configuration = dict(scale=True, extra_stage=False, unused_mode='a', include_capacity=False)
assert family.configuration_sources()['scale']['path'] == ['scale']
family.select(configuration).check_configuration(configuration)
'''
    import taichi_forge_runtime
    from pathlib import Path
    env = dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent))
    subprocess.run([sys.executable, "-B", "-c", probe, str(artifact)], env=env,
                   check=True, capture_output=True, text=True)

    family_path = directory / "component_families/configured.json"
    changed = json.loads(json.dumps(manifest))
    changed["build_report"]["completed_configurations"].pop()
    family_path.write_text(json.dumps(changed), encoding="utf8")
    with pytest.raises(ValueError, match="coverage"):
        inspect_component_variants(directory, "configured")
    family_path.write_text(json.dumps(manifest), encoding="utf8")
    # Use ordinary decoded documents to isolate provenance from storage checks.
    from taichi_forge_runtime._static_values import read_static_key
    for case in manifest["cases"]:
        values = {name: read_static_key(value) for name, value in case["configuration"].items()}
        facts = info.select(values).contract
        if case is manifest["cases"][0]:
            facts["compilation"]["configuration_sources"]["scale"]["path"] = ["other_scale"]
        (directory / "components" / (case["root"] + ".json")).write_text(json.dumps(facts), encoding="utf8")
    changed_info = inspect_component_variants(directory, "configured")
    changed_info.select(base).check_configuration(base)
    with pytest.raises(ValueError, match="different configuration source paths"):
        changed_info.configuration_sources()
    # Do not weaken loaded Plan/kernel validation to match the cold query scope.
    changed = json.loads(json.dumps(manifest))
    changed["exported_kernel_entries"] = []
    family_path.write_text(json.dumps(changed), encoding="utf8")
    inspect_component_variants(directory, "configured").select(base)
    with Runtime("cpu") as runtime, runtime.load_module(directory) as loaded:
        with pytest.raises(ValueError, match="coverage"):
            loaded.component_variants("configured")


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_build_budget_reports_missing_cases_and_reuses_complete_definitions(monkeypatch):
    requests = _requests()
    lowerings = []
    original = kernel_impl.transform_tree

    def observe(tree, ctx):
        if ctx.is_kernel:
            lowerings.append(ctx.func.func.__name__)
        return original(tree, ctx)

    monkeypatch.setattr(kernel_impl, "transform_tree", observe)
    with pytest.raises(ComponentBuildError, match="kernel variant budget") as caught:
        build_variants(requests, budget=BuildBudget(max_kernel_variants=1))
    report = caught.value.report
    assert report["request_admission_complete"]
    assert report["blocked_variant"]["entry"][1].endswith("capacity_pass")
    assert len(report["completed_configurations"]) == 1 and len(report["missing_configurations"]) == 2
    assert lowerings == ["evaluate", "capacity_pass"]
    retry = build_variants(requests, budget=BuildBudget(max_kernel_variants=2))
    assert len(retry.report["kernel_variants"]) == 2 and not retry.report["missing_configurations"]
    assert lowerings == ["evaluate", "capacity_pass"]
    with pytest.raises(ComponentBuildError, match="configuration budget") as caught:
        build_variants(requests, budget=BuildBudget(max_configurations=1))
    assert not caught.value.report["request_admission_complete"]
    with pytest.raises(ComponentBuildError, match="time budget"):
        build_variants(requests, budget=BuildBudget(max_seconds=1e-12))
    with pytest.raises(ComponentBuildError, match="recording argument 'include_capacity'.*outside its declared domain"):
        build_variants([Variant(requests[0].component, requests[0].record, include_capacity=1)])
