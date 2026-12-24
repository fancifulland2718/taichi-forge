"""Read compiler-produced component facts without loading native code.

Inspection shares header/static validation with Component. It does not admit
device execution, allocate resources, or interpret layouts or execution plans.
"""
from collections import Counter
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
import hashlib
import json
import marshal
from pathlib import Path
from urllib.parse import quote
from ._archive import Archive, Budget, read_bytes

from .._static_values import read_static_key, static_key
from ._component_storage import decode_contract_document
from ._entry_blocks import BLOCK_LIMIT, BLOCK_PREFIX, ENTRY_PREFIX, read_entry
from ._entry_catalog import CATALOG, PREFIX, device_catalog, load_catalog


def _valid_source_path(path, *, indexed=False):
    # Attribute segments remain identifiers; integers explicitly denote a
    # position in a declared ordinary owner sequence. Never evaluate a getter.
    return (isinstance(path, list) and bool(path)
            and isinstance(path[0], str) and path[0].isidentifier()
            and all(isinstance(part, str) and part.isidentifier()
                    or indexed and type(part) is int and part >= 0 for part in path))


@contextmanager
def _document_reader(path, *, module=None):
    path = Path(path).resolve(strict=True)
    budget = Budget()
    with (nullcontext() if path.is_dir() else Archive(path, budget=budget, defer_duplicates=True)) as archive:
        if archive is None:
            exists = lambda name: (path / name).is_file()
            size = lambda name: (path / name).stat().st_size
            def load(name):
                length = size(name)
                budget.reserve(length)
                return read_bytes(path / name, length)
        else:
            counts = Counter(archive.namelist())
            exists = counts.__contains__
            size = lambda name: archive.getinfo(name).file_size

            def load(name):
                if counts[name] != 1:
                    raise ValueError(f"Artifact document must occur exactly once: {name!r}")
                return archive.read(name)

        def read_device_catalog():
            names = counts if archive is not None else (
                item.relative_to(path).as_posix() for item in path.rglob("*") if item.is_file())
            return device_catalog(names, load)

        members = None
        if module is not None:
            if not hasattr(module, "_document_members"):
                catalog = None
                if exists("unified_llvm.json"):
                    from ._unified_library import select_records

                    index = json.loads(load("unified_llvm.json"))
                    if isinstance(index, dict) and index.get("version") in (2, 3, 4, 5):
                        members = index["members"]
                        catalog = load_catalog(index, load)
                    elif isinstance(index, dict):
                        arch = module._runtime.arch
                        target = "x64" if arch == "cpu" else arch
                        members = select_records(index["base"], index["targets"][target])["members"]
                elif exists(CATALOG):
                    catalog = read_device_catalog()
                module._entry_catalog = catalog
                module._document_members = members
            members = module._document_members

        def read_member(relative):
            name = relative if members is None else members[relative]
            if members is not None and (len(name) != 72 or not name.startswith("records/")
                                        or any(c not in "0123456789abcdef" for c in name[8:])):
                raise ValueError(f"Invalid unified record for {relative!r}")
            if (relative.startswith((BLOCK_PREFIX, PREFIX)) and relative.endswith(".bin")
                    and exists(name) and size(name) > BLOCK_LIMIT):
                raise ValueError("Oversized packed component entry block")
            data = load(name)
            if members is not None and hashlib.sha256(data).hexdigest() != name[8:]:
                raise ValueError(f"Changed unified record for {relative!r}")
            return data

        def read(relative):
            if relative.startswith(ENTRY_PREFIX):
                if module is not None and module._entry_catalog is not None:
                    return module._entry_catalog.read(relative, read_member)
                if module is None and exists(CATALOG):
                    return read_device_catalog().read(relative, read_member)
                return read_entry(relative, read_member, members.__contains__ if members is not None else exists)
            return read_member(relative)

        yield read


def _read_document(path, relative, *, module=None):
    with _document_reader(path, module=module) as read:
        return json.loads(read(relative))


def _read_contract(path, name, *, module=None):
    from ._runtime import _name

    _name(name)
    with _document_reader(path, module=module) as read:
        document = json.loads(read("components/" + quote(name, safe="-_.") + ".json"))
        contract = decode_contract_document(document, read)
    _validate_header(contract, name)
    return contract


def _read_device_requirements(path):
    # GFX's serialized map is the native loader's authority, including entries
    # other than the inspected component. Do not infer requirements from SPIR-V
    # or copy them into a second component schema.
    metadata = _read_document(path, "metadata.json")
    entries = metadata.get("required_caps") if isinstance(metadata, dict) else None
    if not isinstance(entries, list):
        raise ValueError("Artifact has no queryable device capability requirements; rebuild it")
    result = {}
    for entry in entries:
        if (
            not isinstance(entry, dict) or set(entry) != {"key", "value"}
            or not isinstance(entry["key"], str) or not entry["key"]
            or type(entry["value"]) is not int or not 0 <= entry["value"] <= 0xFFFFFFFF
            or entry["key"] in result
        ):
            raise ValueError("Invalid module device capability requirements")
        result[entry["key"]] = entry["value"]
    return result


def _validate_header(contract, name):
    required = {
        "version",
        "groups",
        "dimensions",
        "resources",
        "values",
        "bindings",
        "explicit",
        "entries",
        "required_capabilities",
        "semantic_key",
        "name",
        "execution",
        "execution_entries",
        "target",
    }
    if contract.get("version") in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11):
        required.add("compilation")
    if contract.get("version") in (3, 4, 5, 6, 7, 8, 9, 10, 11):
        required.add("configuration")
    if contract.get("version") in (4, 5, 6, 7, 8, 9, 10, 11):
        required.update(("control", "internal_arguments", "execution_fingerprint"))
    if contract.get("version") in (5, 6, 7, 8, 9, 10, 11):
        required.add("constraints")
    if contract.get("version") in (6, 7, 8, 9, 10, 11):
        required.update(("fixed_groups", "fixed_bindings"))
    if contract.get("version") in (7, 8, 9, 10, 11):
        required.update(("field_io", "field_io_bindings"))
    if contract.get("version") in (8, 9, 10, 11):
        required.add("lifecycle")
    if contract.get("version") in (9, 10, 11):
        required.add("setup_bindings")
    if contract.get("version") in (10, 11):
        required.add("operation_bindings")
    host_resource_capability = "component_host_resources_v1" in contract.get("required_capabilities", ())
    if host_resource_capability:
        required.add("host_resources")
    if "component_host_resource_sets_v1" in contract.get("required_capabilities", ()):
        required.add("host_resource_sets")
    private_shape_capability = "component_private_array_extents_v1" in contract.get("required_capabilities", ())
    if private_shape_capability:
        required.add("private_shapes")
    if "component_private_scalar_values_v1" in contract.get("required_capabilities", ()):
        required.add("private_scalars")
    if "component_local_tensor_workspaces_v1" in contract.get("required_capabilities", ()):
        required.add("local_tensor_workspaces")
    if "component_model_static_ranges_v1" in contract.get("required_capabilities", ()):
        required.add("model_static_ranges")
    if set(contract) != required or contract["version"] not in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11) or contract["name"] != name:
        raise ValueError("Unsupported component contract")


def _configuration(contract):
    result = {}
    if contract["version"] == 3 or (contract["version"] >= 4 and contract["configuration"]):
        if not isinstance(contract["configuration"], dict) or not contract["configuration"]:
            raise ValueError("Invalid component configuration domain")
        for key, spec in contract["configuration"].items():
            if not key.isidentifier() or set(spec) != {"selected", "choices"} or not spec["choices"]:
                raise ValueError("Invalid component static choice declaration")
            selected = static_key(read_static_key(spec["selected"]))
            choices = tuple(static_key(read_static_key(value)) for value in spec["choices"])
            if len(set(choices)) != len(choices) or selected not in choices:
                raise ValueError("Component selected configuration is outside its domain")
            for entry in contract["entries"]:
                for dependency, value in entry["static"]:
                    if dependency == key and static_key(read_static_key(value)) != selected:
                        raise ValueError("Component configuration differs from compiled static dependencies")
            result[key] = (selected, choices)
    configuration_sources = contract.get("compilation", {}).get("configuration_sources")
    if "configuration_sources" in contract.get("compilation", {}):
        if not isinstance(configuration_sources, dict) or set(configuration_sources) != set(result):
            raise ValueError("Component configuration sources must cover the admitted inputs")
        for source in configuration_sources.values():
            if (
                not isinstance(source, dict) or set(source) != {"kind", "path"}
                or source["kind"] not in ("attribute", "recording_argument", "sequence_length")
                or source["kind"] == "sequence_length" and
                    "component_owner_sequence_sources_v1" not in contract["required_capabilities"]
                or not _valid_source_path(source["path"], indexed=(
                    "component_owner_sequence_sources_v1" in contract["required_capabilities"]))
                or source["kind"] == "recording_argument" and len(source["path"]) != 1
            ):
                raise ValueError("Invalid component configuration source path")
    return result


def _check_configuration(expected, configuration):
    supplied = dict(configuration or {})
    if set(supplied) != set(expected):
        raise ValueError(
            "Component configuration inputs differ: "
            f"missing={sorted(set(expected)-set(supplied))}, "
            f"extra={sorted(set(supplied)-set(expected))}"
        )
    for name, value in supplied.items():
        selected, choices = expected[name]
        actual = static_key(value)
        if actual not in choices:
            raise ValueError(f"Component configuration {name!r} is outside its declared domain")
        if actual != selected:
            raise ValueError(f"Component configuration {name!r} requires a different compiled variant")


def _share_snapshot_strings(value, strings):
    """Let marshal encode repeated string values as references within one section."""
    if type(value) is dict:
        items = value.items()
    elif type(value) is list:
        items = enumerate(value)
    else:
        return
    for key, item in items:
        if type(item) is str:
            # JSON already shares object keys. Avoid interning artifact text
            # globally or growing scratch space with a stream of unique names.
            if len(item) > 3:
                if len(strings) < 4096:
                    value[key] = strings.setdefault(item, item)
                else:
                    value[key] = strings.get(item, item)
        elif type(item) is dict or type(item) is list:
            _share_snapshot_strings(item, strings)


class _SectionSnapshot:
    """One private snapshot, with a fresh mutable result for each reader."""

    __slots__ = ("_data",)

    def __init__(self, value, *, sort_keys=False):
        self._data = json.dumps(value, sort_keys=sort_keys)

    def read(self):
        data = self._data
        if isinstance(data, bytes):
            # Only bytes created below in this interpreter. Artifact records
            # always go through JSON, including normalization of repeated
            # mutable subtrees into independent containers.
            return marshal.loads(data)
        result = json.loads(data)
        if len(data) >= 4096:
            # Avoid a second retained copy and do no work for unread entries.
            # Concurrent first readers may independently encode the same
            # section. Publish one complete immutable value before returning.
            try:
                # Only walk sections containing nonempty JSON objects. Flat
                # arrays can pay for this walk on every read if packing loses.
                if len(data) >= 65536 and '{"' in data:
                    _share_snapshot_strings(result, {})
                packed = marshal.dumps(result)
            except (ValueError, OverflowError, RecursionError):
                return result  # Exceeds the interpreter's encoding limits.
            if len(packed) < len(data):
                self._data = packed
        return result

    def __reduce__(self):
        # Do not carry interpreter-specific bytes across processes.
        return type(self), (self.read(),)


class _ContractView(Mapping):
    """One reader's section copies, independent of module and device lifetime."""

    def __init__(self, parts):
        self._parts = parts
        self._copies = {}

    def __len__(self):
        return len(self._parts)

    def __iter__(self):
        return iter(self._parts)

    def __contains__(self, key):
        return key in self._parts

    def __getitem__(self, key):
        if key in self._copies:
            return self._copies[key]
        part = self._parts[key]
        value = part.view() if isinstance(part, _ContractSections) else part.read()
        return self._copies.setdefault(key, value)


class _ContractSections:
    """Keep a single serialized snapshot, split at compiler document boundaries."""

    def __init__(self, contract, *, sort_keys=False, split_compilation=True):
        self._parts = {}
        for name in sorted(contract) if sort_keys else contract:
            value = contract[name]
            # Provenance and compiler entry records have different consumers.
            # Keep the original order at both boundaries, including inspection.
            if split_compilation and name == "compilation" and isinstance(value, dict):
                part = _ContractSections(value, sort_keys=sort_keys, split_compilation=False)
            else:
                part = _SectionSnapshot(value, sort_keys=sort_keys)
            self._parts[name] = part

    def view(self):
        return _ContractView(self._parts)

    def read(self, names=None):
        selected = self._parts if names is None else dict.fromkeys(names)
        result = {}
        for key in selected:
            if key in self._parts:
                result[key] = self._parts[key].read()
        return result


class ComponentInfo:
    """Immutable inspection snapshot; matching static inputs is not admission.

    Loading through Runtime/Module and instantiate/prepare must still validate
    target capabilities, numerical entries, layouts, resources and lifetimes.
    The returned dictionaries are copies of the actual artifact document.
    """

    def __init__(self, path, name):
        contract = _read_contract(path, name)
        self._configuration = _configuration(contract)
        self._sections = _ContractSections(contract, sort_keys=True)
        # Source queries preserve artifact order, unlike the sorted public contract.
        compilation = contract.get("compilation", {})
        self._input_sources = _SectionSnapshot(compilation.get("input_sources"))
        self._sources = _SectionSnapshot(compilation.get("configuration_sources"))
        self._target = contract["target"]
        self._semantic_key = contract["semantic_key"]
        self._device_requirements = _read_device_requirements(path) if self._target == "vulkan" else None

    @property
    def target(self):
        return self._target

    @property
    def semantic_key(self):
        return self._semantic_key

    @property
    def contract(self):
        return self._sections.read()

    def contract_view(self):
        """Read a detached mapping, decoding sections on first access.

        Top-level keys and compilation keys are fixed. Their decoded values
        are local to this view. Use contract for a complete mutable dict.
        """
        return self._sections.view()

    def contract_sections(self, *names):
        """Copy only the requested top-level keys present in the artifact."""
        return self._sections.read(names)

    def input_sources(self):
        """Copy input provenance without decoding the compilation entries."""
        sources = self._input_sources.read()
        if sources is None:
            raise ValueError("Artifact has no input source paths; rebuild it to query model provenance")
        return sources

    def configuration_sources(self):
        sources = self._sources.read()
        if sources is None:
            raise ValueError("Artifact has no configuration source paths; rebuild it to query model provenance")
        return sources

    def required_device_capabilities(self):
        """Return module-wide Vulkan requirements from native GFX metadata.

        This is separate from component protocol capabilities. Other targets
        currently have no equivalent query here; absence of a query must not
        be interpreted as requiring no device capabilities.
        """
        if self._device_requirements is None:
            raise NotImplementedError("Device requirement inspection currently supports Vulkan artifacts")
        return dict(self._device_requirements)

    def check_device_capabilities(self, capabilities):
        """Filter cold candidates against Runtime.device_capabilities().

        Missing capabilities have level zero. Native load/prepare still perform
        admission; satisfying this query does not validate layouts or limits.
        """
        required = self.required_device_capabilities()
        available = dict(capabilities)
        if any(type(level) is not int or not 0 <= level <= 0xFFFFFFFF for level in available.values()):
            raise ValueError("Device capability levels must be uint32 integers")
        missing = [
            f"{name}: requires {level}, available {available.get(name, 0)}"
            for name, level in sorted(required.items()) if available.get(name, 0) < level
        ]
        if missing:
            raise ValueError("Module device capabilities are not satisfied: " + "; ".join(missing))

    def check_configuration(self, configuration=None):
        """Check exact declared static inputs using instantiate's existing rule.

        This is a cold selection aid. Dynamic dimension/resource compatibility
        and native capability admission remain the loaded component's task.
        """
        _check_configuration(self._configuration, configuration)


def inspect_component(path, name):
    """Inspect one exported root in a TCM/directory without creating a Runtime."""
    return ComponentInfo(path, name)
