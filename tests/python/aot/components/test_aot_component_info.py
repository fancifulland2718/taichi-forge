"""Cold artifact selection reuses loaded-component static admission rules."""
import json
import subprocess
import sys
from zipfile import ZipFile

import pytest
import taichi_forge as ti
from taichi_forge_runtime.aot import Runtime, inspect_component
from tests import test_utils
from tests.python.aot.components.test_aot_component_configuration import _ConfiguredModel, _configured


@pytest.mark.parametrize("sort_keys", [False, True])
def test_repeated_large_section_reads_keep_json_copy_semantics(sort_keys, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from copy import deepcopy
    from taichi_forge_runtime.aot._component_info import _ContractSections, _SectionSnapshot

    row = {"z": [1, "路径", -0.0], "b": (False, None, 2**70), "a": {"nested": []}}
    source = {"resources": [row] * 1024, "compilation": {"entries": [row] * 256}}
    sections = _ContractSections(source, sort_keys=sort_keys)
    expected = json.dumps(source, sort_keys=sort_keys)
    row["z"].clear()
    view = sections.view()
    with ThreadPoolExecutor(max_workers=4) as workers:
        copies = list(workers.map(lambda _: sections.read(["resources"]), range(8)))
    copies[0]["resources"][0]["a"]["nested"].append(4)
    assert not copies[0]["resources"][1]["a"]["nested"]
    assert not copies[1]["resources"][0]["a"]["nested"]
    assert type(copies[1]["resources"][0]["b"]) is list
    assert isinstance(sections._parts["compilation"]._parts["entries"]._data, str)
    snapshot = sections._parts["resources"]
    assert isinstance(snapshot._data, bytes)
    assert len(snapshot._data) < len(json.dumps(copies[1]["resources"]))
    with monkeypatch.context() as patch:
        patch.setattr(json, "loads", lambda *_: pytest.fail("reparsed a packed section"))
        view["resources"][0]["z"].clear()
        assert sections.read(["resources"]) == copies[1]
    assert json.dumps(sections.read()) == expected
    assert json.dumps(deepcopy(sections).read()) == expected
    assert view["resources"][0]["z"] == [] and view["resources"][1]["z"]
    assert view["compilation"]["entries"][0]["z"]
    with pytest.raises(TypeError):
        _SectionSnapshot(snapshot._data)


def test_flat_sections_skip_string_walk(monkeypatch):
    from taichi_forge_runtime.aot import _component_info

    def unexpected(*args):
        pytest.fail("walked a flat array")

    monkeypatch.setattr(_component_info, "_share_snapshot_strings", unexpected)
    for value in ([0] * 24000, [f'key-{{"{i}' for i in range(6000)]):
        snapshot = _component_info._SectionSnapshot(value)
        assert len(snapshot._data) >= 65536
        assert snapshot.read() == value
        assert snapshot.read() == value


def test_large_snapshot_shares_only_immutable_values():
    import marshal
    from taichi_forge_runtime.aot._component_info import _SectionSnapshot

    text = "repeated compiler symbol / 接触状态" * 3
    record = {"name": text, "args": [text, {"value": text}], "empty": []}
    source = [record] * 1024 + [{"key": f"unique-{i}"} for i in range(4200)] + [record]
    document = json.dumps(source)
    snapshot = _SectionSnapshot(source)
    first = snapshot.read()
    assert json.dumps(first) == document
    assert len(snapshot._data) < len(marshal.dumps(json.loads(document)))
    first[0]["args"][1]["value"] = "edited"
    first[0]["empty"].append("x")
    assert first[-1] == record
    second = snapshot.read()
    assert json.dumps(second) == document
    assert type(second) is list and type(second[0]) is dict
    second[-1]["args"].clear()
    assert second[0] == record
    assert json.dumps(snapshot.read()) == document


def test_contract_view_decodes_only_selected_sections(monkeypatch):
    from taichi_forge_runtime.aot._component_info import _ContractSections

    document = dict(target="cuda", resources={"x": [1]}, compilation=dict(
        input_sources={"x": "src"}, entries=[{"body": "unused"}], extra=None))
    for sort_keys in (False, True):
        sections = _ContractSections(document, sort_keys=sort_keys)
        before = sections.read()
        loaded = []
        loads = json.loads

        def trace(text):
            loaded.append(text)
            return loads(text)

        with monkeypatch.context() as patch:
            patch.setattr(json, "loads", trace)
            view = sections.view()
            assert list(view) == list(before) and len(view) == len(before)
            assert "resources" in view and view.get("missing") is None
            with pytest.raises(KeyError):
                view["missing"]
            compilation = view["compilation"]
            assert list(compilation) == list(before["compilation"])
            assert "entries" in compilation and not loaded
            sources = compilation["input_sources"]
            assert sources == {"x": "src"}
            assert view["compilation"]["input_sources"] is sources
            assert len(loaded) == 1
            with pytest.raises(TypeError):
                compilation["entries"] = []
            assert compilation["extra"] is None
            assert len(loaded) == 2

        assert view == before == document
        sources.clear()
        view["resources"]["x"].append(2)
        assert sections.view() == sections.read() == document
        assert sections.read(["compilation"]) == {"compilation": document["compilation"]}
        assert type(sections.read()["compilation"]) is dict


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_contract_reader_reuses_paths_across_models_without_pinning_storage(tmp_path):
    import struct
    import weakref

    model = _ConfiguredModel(7)
    root = _configured().compile_graph(model.record)
    module = ti.aot.Module()
    root.export(module, "step")
    path = tmp_path / "reader.tcm"
    module.archive(str(path))
    info = inspect_component(path, "step")
    selection = info.contract_view()["compilation"]["configuration_sources"]
    with Runtime("cpu") as runtime, runtime.load_module(path) as loaded:
        code = loaded.component("step")
        facts = code.contract_view()
        sources = facts["compilation"]["input_sources"]
        # Another reader can edit its paths without changing either stage.
        other = code.contract_view()["compilation"]
        other["input_sources"]["dimensions"].clear()
        other["configuration_sources"]["scale"]["path"].clear()
        assert selection["scale"]["path"] == ["scale"]
        assert facts["compilation"]["configuration_sources"]["scale"]["path"] == ["scale"]

        def bind(capacity, scale):
            values = dict(capacity=capacity, active=capacity - 1, scale=scale, extra_stage=False, unused_mode="a")
            config = {name: values[src["path"][0]] for name, src in selection.items()}
            info.check_configuration(config)
            dims = {name: values[src["path"][0]] for name, src in sources["dimensions"].items()}
            return code.instantiate(dims, configuration=config)

        baseline = set(runtime._resources)
        with bind(7, True) as old:
            old.initialize(zero=facts["resources"])
            with old.prepare(values=dict(gravity=[2, 0, 0])) as call:
                with pytest.raises(ValueError, match="different compiled variant"):
                    bind(13, False)
                with bind(13, True) as new:
                    new.initialize(zero=facts["resources"])
                    ref = weakref.ref(new.resource("x"))
                    with new.prepare(values=dict(gravity=[5, 0, 0])) as second:
                        second.run()
                    assert struct.unpack("<13f", new.resource("x").read()) == (10,) * 12 + (0,)
                assert ref() is None
                call.run()
                assert struct.unpack("<7f", old.resource("x").read()) == (4,) * 6 + (0,)
        assert set(runtime._resources) == baseline
    assert facts["compilation"]["input_sources"] is sources


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_component_inspection_without_native_load(tmp_path):
    model = _ConfiguredModel(7)
    root = _configured().compile_graph(model.record)
    module = ti.aot.Module()
    root.export(module, "step")
    artifact = tmp_path / "model.tcm"
    module.archive(str(artifact))
    with ZipFile(artifact) as archive:
        contents = {name: archive.read(name) for name in archive.namelist()}
        directory = tmp_path / "directory"
        archive.extractall(directory)
    configuration = dict(scale=True, extra_stage=False, unused_mode="a")
    info = inspect_component(artifact, "step")
    assert info.contract == inspect_component(directory, "step").contract
    assert info.semantic_key == root.contract["semantic_key"]
    assert info.target == "x64"
    with pytest.raises(NotImplementedError, match="Vulkan"):
        info.required_device_capabilities()
    info.check_configuration(configuration)
    copy = info.contract
    copy["configuration"].clear()
    sources = info.configuration_sources()
    sources["scale"]["path"].append("changed")
    assert info.configuration_sources()["scale"]["path"] == ["scale"]
    with Runtime("cpu") as runtime, runtime.load_module(artifact) as loaded:
        component = loaded.component("step")
        assert component.contract == info.contract
        detached = component.contract_view()
        for item in (info, component):
            view = item.contract_view()
            assert view == item.contract
            view["compilation"]["input_sources"].clear()
            view["configuration"].clear()
            assert item.contract_view() == item.contract == info.contract
            assert item.input_sources() == info.contract["compilation"]["input_sources"]
            subset = item.contract_sections("target", "configuration", "absent")
            assert subset == dict(target=info.target, configuration=info.contract["configuration"])
            subset["configuration"].clear()
            assert item.contract_sections("configuration")["configuration"] == info.contract["configuration"]
            assert item.contract_sections() == {}
            provenance = item.input_sources()
            assert provenance == info.contract["compilation"]["input_sources"]
            provenance.clear()
            assert item.input_sources() == info.contract["compilation"]["input_sources"]
        assert component.configuration_sources() == info.configuration_sources()
        for supplied, message in (
            ({}, "configuration inputs differ"),
            ({**configuration, "scale": 1}, "outside its declared domain"),
            ({**configuration, "scale": False}, "different compiled variant"),
        ):
            with pytest.raises(ValueError, match=message):
                info.check_configuration(supplied)
            with pytest.raises(ValueError, match=message):
                component.instantiate(dict(capacity=13, active=11), configuration=supplied)
    assert detached == info.contract
    with pytest.raises(RuntimeError):
        component.contract_view()
    # Import and query in a fresh process. Native loading and the numerical
    # frontend are forbidden; this does not borrow the producer's module state.
    probe = r'''
import ctypes, importlib.abc, sys
class NoFrontend(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname == 'taichi_forge' or fullname.startswith('taichi_forge.'):
            raise AssertionError('numerical frontend imported')
sys.meta_path.insert(0, NoFrontend())
def no_native(*args, **kwargs):
    raise AssertionError('native library loaded')
ctypes.CDLL = no_native
if hasattr(ctypes, 'WinDLL'):
    ctypes.WinDLL = no_native
from taichi_forge_runtime.aot import inspect_component
info = inspect_component(sys.argv[1], 'step')
assert info.contract_view()['compilation']['input_sources'] == info.input_sources()
info.check_configuration(dict(scale=True, extra_stage=False, unused_mode='a'))
assert info.configuration_sources()['scale']['path'] == ['scale']
'''
    subprocess.run([sys.executable, "-c", probe, str(artifact)], check=True, capture_output=True, text=True)

    def changed(label, mutate):
        contract = json.loads(contents["components/step.json"])
        mutate(contract)
        path = tmp_path / (label + ".tcm")
        with ZipFile(path, "w") as archive:
            for name, payload in contents.items():
                archive.writestr(name, json.dumps(contract) if name == "components/step.json" else payload)
        return path

    for label, mutate, message in (
        ("version", lambda c: c.update(version=999), "Unsupported component"),
        ("source", lambda c: c["compilation"]["configuration_sources"]["scale"].update(path=["../scale"]),
         "source path"),
        ("static", lambda c: c["configuration"]["scale"].update(selected=["bool", False]),
         "differs from compiled static dependencies"),
    ):
        with pytest.raises(ValueError, match=message):
            inspect_component(changed(label, mutate), "step")
    legacy = changed("legacy", lambda c: c["compilation"].pop("configuration_sources"))
    with pytest.raises(ValueError, match="rebuild it"):
        inspect_component(legacy, "step").configuration_sources()
    duplicate = tmp_path / "duplicate.tcm"
    with ZipFile(duplicate, "w") as archive:
        archive.writestr("components/step.json", contents["components/step.json"])
        with pytest.warns(UserWarning, match="Duplicate name"):
            archive.writestr("components/step.json", contents["components/step.json"])
    with pytest.raises(ValueError, match="exactly once"):
        inspect_component(duplicate, "step")
    # Inspection is not full resource/device admission. Keep the loaded
    # component's independent capability rejection intact.
    unsupported = changed("capability", lambda c: c["required_capabilities"].append("future_capability"))
    inspect_component(unsupported, "step").check_configuration(configuration)
    with Runtime("cpu") as runtime, runtime.load_module(unsupported) as loaded:
        with pytest.raises(ValueError, match="capabilit"):
            loaded.component("step")


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_component_device_requirements_use_module_metadata(tmp_path):
    model = _ConfiguredModel(7)
    root = _configured().compile_graph(model.record)
    capability = "spirv_has_atomic_float_add"
    with ti.aot.borrow_runtime() as runtime:
        available = runtime.device_capabilities()
        if not available.get(capability, 0):
            pytest.skip("Requires a device with native float atomic addition")
        for label, caps in (("portable", []), ("native", [capability])):
            module = ti.aot.Module(caps=caps)
            root.export(module, "step")
            artifact = tmp_path / (label + ".tcm")
            module.archive(str(artifact))
            info = inspect_component(artifact, "step")
            with ZipFile(artifact) as archive:
                contents = {name: archive.read(name) for name in archive.namelist()}
                metadata = json.loads(contents["metadata.json"])
                directory = tmp_path / label
                archive.extractall(directory)
            expected = {item["key"]: item["value"] for item in metadata["required_caps"]}
            assert info.required_device_capabilities() == expected
            assert inspect_component(directory, "step").required_device_capabilities() == expected
            assert bool(expected.get(capability, 0)) == bool(caps)
            info.check_device_capabilities(available)
            copy = info.required_device_capabilities()
            copy["spirv_version"] = 0
            assert info.required_device_capabilities() == expected
            without_native = {key: value for key, value in available.items() if key != capability}
            if caps:
                with pytest.raises(ValueError, match=capability):
                    info.check_device_capabilities(without_native)
            else:
                info.check_device_capabilities(without_native)
            with pytest.raises(ValueError, match="spirv_version"):
                info.check_device_capabilities({**available, "spirv_version": 0})
            # Native loading remains an independent admission step.
            with runtime.load_module(artifact) as loaded:
                assert loaded.component("step").contract == info.contract

    probe = r'''
import ctypes, importlib.abc, sys
class NoFrontend(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname == 'taichi_forge' or fullname.startswith('taichi_forge.'):
            raise AssertionError('numerical frontend imported')
sys.meta_path.insert(0, NoFrontend())
def no_native(*args, **kwargs):
    raise AssertionError('native library loaded')
ctypes.CDLL = no_native
if hasattr(ctypes, 'WinDLL'): ctypes.WinDLL = no_native
from taichi_forge_runtime.aot import inspect_component
info = inspect_component(sys.argv[1], 'step')
assert info.required_device_capabilities()['spirv_has_atomic_float_add'] == 1
info.check_device_capabilities(info.required_device_capabilities())
'''
    subprocess.run([sys.executable, "-c", probe, str(artifact)], check=True, capture_output=True, text=True)
    for label, entries in (
        ("missing", None),
        ("duplicate", [{"key": capability, "value": 1}] * 2),
        ("negative", [{"key": capability, "value": -1}]),
        ("overflow", [{"key": capability, "value": 2**32}]),
        ("boolean", [{"key": capability, "value": True}]),
    ):
        changed = dict(metadata)
        if entries is None:
            del changed["required_caps"]
        else:
            changed["required_caps"] = entries
        path = tmp_path / (label + ".tcm")
        with ZipFile(path, "w") as archive:
            for name, payload in contents.items():
                archive.writestr(name, json.dumps(changed) if name == "metadata.json" else payload)
        with pytest.raises(ValueError, match="capability requirements"):
            inspect_component(path, "step")

    # Unknown required names survive inspection and cannot disappear during
    # selection. Updating a compiler must not silently weaken an old consumer.
    metadata["required_caps"].append({"key": "future_required_feature", "value": 1})
    (directory / "metadata.json").write_text(json.dumps(metadata))
    unknown = inspect_component(directory, "step")
    with pytest.raises(ValueError, match="future_required_feature"):
        unknown.check_device_capabilities(available)
    assert info.required_device_capabilities() == expected  # Original snapshot.
