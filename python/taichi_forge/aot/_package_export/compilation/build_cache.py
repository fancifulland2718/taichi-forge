"""Producer warm start and dependency-based reuse of native package objects."""

import ast
import base64
import builtins
from functools import cached_property
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import textwrap
from types import ModuleType
from typing import Final, get_args, get_origin
import warnings
import zlib
import zipfile

from taichi_forge.lang._build_cache import BuildIdentity, file_digest, unchanged_file_digest, value_digest


class _UntrackedInput(Exception):
    pass


def _supported(arch, artifact_format):
    if artifact_format == "unified-bc-library":
        return arch in ("x64", "cuda", "vulkan")
    return ((arch in ("x64", "cuda") and artifact_format == "bc-library")
            or (arch in ("x64", "arm64") and artifact_format == "bc")
            or (arch == "vulkan" and artifact_format is None))


def default_cache_directory(package, source_root, arch, artifact_format, *, distribution=None):
    """Partition the configured offline cache by the build request, independent of its output slot."""
    from taichi_forge.lang import impl
    from ..sources.discovery import package_roots

    live = impl.get_runtime().prog is not None
    cfg = impl.current_cfg() if live else impl.default_cfg()
    enabled = cfg.offline_cache if live else int(os.environ.get("TI_OFFLINE_CACHE") or "1")
    directory = cfg.offline_cache_file_path
    if not live:
        directory = os.environ.get("TI_OFFLINE_CACHE_FILE_PATH") or directory
    if not enabled or not directory:
        return None
    if artifact_format == "unified-bc-library":
        target = "unified"
    else:
        if arch is None:
            arch = cfg.arch
        target = getattr(arch, "name", arch)
        if target == "cpu":
            from taichi_forge import cpu
            target = cpu.name
        if target == "x64" and artifact_format is None:
            artifact_format = "bc-library"
        if not _supported(target, artifact_format):
            return None
    # A lookup partition is not an input proof. Keep an explicit project's
    # successive discovery requests together; the receipt checks each request.
    if isinstance(distribution, dict) and isinstance(distribution.get("name"), str):
        partition = ("distribution", distribution["name"])
    else:
        partition = [(m.__name__, str(Path(m.__file__).resolve())) for m in package_roots(package, source_root)]
    key = value_digest([partition, str(Path(source_root).resolve()) if source_root else None, target, artifact_format])
    return Path(directory).resolve() / "aot-packages" / key


# Consumed by the Host source rewriter after declaration resolution. The
# numerical capture uses the resolved declaration, including its binding path.
_HOST_SOURCE_POSITIONS = frozenset((
    "scope_allocation", "scope_allocations", "allocation", "static_declaration",
    "constant_declaration", "value_declaration", "sequence_declaration",
    "reference_declaration", "reference_assignment", "borrow_declaration",
))

_DIRECT_OPTION_KEYS = _HOST_SOURCE_POSITIONS | {
    "kind", "choices", "excluded_static_pairs", "kernel_only", "declaration_module", "declaration_owner",
    "excluded_static_groups",
}
_PREPARED_OPTION_KEYS = _DIRECT_OPTION_KEYS | {
    "prepare_static", "prepare_when", "dynamic_storage_condition", "input_presence_attribute", "nested_query_input",
}


def _capture_declaration(item):
    result = {key: value for key, value in item.items() if key not in _HOST_SOURCE_POSITIONS}
    if "group_builder" in result:
        result["group_builder"] = {k: v for k, v in result["group_builder"].items()
                                   if k not in ("allocation", "finalization")}
    if "placement" in result:
        # The Host builder locates this dense node by source position. Its
        # resolved binding and layout are already part of numerical capture.
        result["placement"] = {k: v for k, v in result["placement"].items() if k != "declaration"}
    if "storage_nodes" in result:
        # Host projection locates each assignment by line and column. Device
        # capture depends on the ordered named nodes and their layout.
        result["storage_nodes"] = [
            {k: v for k, v in node.items() if k != "declaration"} for node in result["storage_nodes"]
        ]
    if "_device_declarations" in result:
        result["_device_declarations"] = {
            target: _capture_declaration(view) if view is not None else None
            for target, view in item["_device_declarations"].items()
        }
    return result


def _declaration_digest(value):
    def syntax(node):
        if isinstance(node, ast.AST):
            return ast.dump(node)
        raise TypeError("Untracked producer declaration")

    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=syntax)
    return hashlib.sha256(encoded.encode("ascii")).hexdigest()


def _capture_digest(scope_key, symbol, compressed):
    digest = hashlib.sha256(scope_key.encode("ascii") + symbol.encode("ascii") + b"\0")
    digest.update(compressed)
    return digest.hexdigest()


def _map_layout_facts(facts, convert):
    maps = facts["maps"]
    groups = [(name, convert(layout)) for name, layout in maps["groups"]]
    return {**facts, "maps": {**maps, "groups": groups}}


def _map_entry_layouts(entry, convert):
    contract = entry["contract"]
    groups = {name: convert(layout) for name, layout in contract["groups"].items()}
    return {**entry, "contract": {**contract, "groups": groups}}


def _rebind_allocation(code, facts, updates):
    for group, (layout, members) in updates.items():
        code.groups[group] = layout
        if members:
            code.member_paths.update(members)
    facts["maps"]["groups"] = list(code.groups.items())
    facts["maps"]["member_paths"] = list(code.member_paths.items())


class _CaptureScope:
    def __init__(self, key, fields, configuration_key):
        self.key = key
        self.fields = fields
        self.configuration_key = configuration_key
        self._indices = {}
        self._field_digests = {}
        self.native_miss = None

    def field_inputs(self, code):
        # Owner reads (including nested typed owners) go through _Capture.attribute.
        # A newly declared field or option can also shadow a previously resolved method.
        names = (code.used.keys() | code.methods.keys() | set(code.resource_templates.values())) & self.fields.keys()
        return self.field_digest(names)

    def field_digest(self, names):
        names = frozenset(names)
        if names not in self._field_digests:
            self._field_digests[names] = _declaration_digest({
                name: (_capture_declaration(self.fields[name][0]), self.fields[name][1]) for name in names
            })
        return self._field_digests[names]

    def candidates(self, kind, records, signature, resources, layouts):
        from taichi_forge.aot._component import _ComponentCandidateIndex
        from .capture_cache import _tuples

        if len(records) < 2:
            return records.items()
        if kind not in self._indices:
            index = _ComponentCandidateIndex()
            try:
                for name, record in records.items():
                    templates, expected, slots, static = record["variant"]
                    index.add_variant(frozenset(map(_tuples, templates)), _tuples(expected),
                                      dict(map(_tuples, slots)), dict(map(_tuples, static)), (name, record))
            except (KeyError, TypeError, ValueError):
                # Older or incomplete optional hints still use the authoritative object.
                index = None
            self._indices[kind] = index
        index = self._indices[kind]
        return records.items() if index is None else index.find(signature, resources, layouts)


def _scalar_kernel_inputs(kernel, modules, *, capture_helpers=False):
    """Dependency identity for free, lexically closed scalar numerical code.

    Inspect syntax as well as live code: Python bytecode can fold a branch
    that the Taichi frontend still reads. A Host callable, arbitrary attribute
    lookup or closure needs a richer dependency contract and uses capture.
    """
    from taichi_forge._lib import core
    from taichi_forge.aot._component import _code_definition, _final_global
    from taichi_forge.lang.exception import TaichiCompilationError

    seen = {}

    def visit(function, annotations):
        if (function.__module__ not in modules or function.__closure__
                or function.__globals__ is not vars(modules[function.__module__])
                or function.__qualname__ != function.__name__
                or function.__defaults__ or function.__kwdefaults__):
            raise _UntrackedInput()
        if function in seen:
            return
        node = ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]
        if not isinstance(node, ast.FunctionDef) or node.name != function.__name__:
            raise _UntrackedInput()
        if not all(isinstance(item, core.DataType) for item in annotations):
            raise _UntrackedInput()
        facts = {}
        seen[function] = (function.__module__, function.__qualname__, ast.dump(node),
                          _code_definition(function.__code__), list(map(str, annotations)), facts)
        local = set(function.__code__.co_varnames)
        for statement in node.body:
            for use in ast.walk(statement):
                if isinstance(use, (ast.Attribute, ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)):
                    raise _UntrackedInput()
                if not isinstance(use, ast.Name) or not isinstance(use.ctx, ast.Load) or use.id in local:
                    continue
                name = use.id
                value = function.__globals__.get(name, function.__builtins__.get(name))
                if inspect.isfunction(value) and getattr(value, "_is_taichi_function", False):
                    helper = value.func
                    # Unified exports need the typed call sites for subsequent
                    # helper edits. Their capture cache also restores the root.
                    if capture_helpers or helper.is_real_function or helper.pyfunc:
                        raise _UntrackedInput()
                    target = helper.func
                    facts[name] = (target.__module__, target.__qualname__)
                    visit(target, [arg.annotation for arg in helper.arguments] + list(helper.return_type or ()))
                elif type(value) in (int, bool, str, float) and name in function.__globals__:
                    facts[name] = (type(value).__name__, repr(value), _final_global(function, name))
                elif name in ("range", "int", "float", "abs", "min", "max") and value is getattr(builtins, name):
                    facts[name] = ("builtin", name)
                else:
                    raise _UntrackedInput()

    try:
        if kernel.template_slot_locations:
            return None
        visit(kernel.func, [arg.annotation for arg in kernel.arguments] + list(kernel.return_type or ()))
        return value_digest([kernel.opt_level, list(seen.values())])
    except (_UntrackedInput, TaichiCompilationError, OSError, TypeError, SyntaxError, ValueError):
        return None


def _namespace_inputs(modules):
    """Snapshot source-defined bindings, including live globals and closures.

    Opaque instances and undeclared external Python modules are cache misses,
    not repr/object-address identities. Ordinary export still supports them.
    """
    from taichi_forge.aot._component import _code_definition
    from taichi_forge._lib import core
    from taichi_forge.lang.matrix import MatrixType
    from taichi_forge.lang.struct import StructType
    from taichi_forge.types.ndarray_type import NdarrayType
    from taichi_forge.types._argument_descriptor import describe_annotation

    active = set()
    # Keep shared numerical callees bounded by the number of definitions,
    # even for a deep DAG with many paths to the same helper.
    numerical_digests = {}

    def framework(name):
        return any(name == root or name.startswith(root + ".")
                   for root in ("taichi_forge", "taichi_forge_runtime"))

    def numerical_bindings(wrapper):
        # A whole-package hit bypasses Component's lexical guards. Follow the
        # same literal module paths without running module __getattr__ hooks.
        from taichi_forge.aot._component import _module_member, _module_path

        function = wrapper.func
        try:
            tree, _ = wrapper._definition.acquire(cache=True)
        except (OSError, TypeError, SyntaxError) as error:
            raise _UntrackedInput(function.__qualname__) from error
        result = {}
        for node in ast.walk(tree.body[0]):
            if not isinstance(node, (ast.Name, ast.Attribute)) or not isinstance(node.ctx, ast.Load):
                continue
            path = _module_path(node)
            if not path or path[0] in function.__code__.co_varnames:
                continue
            target = _module_member(function.__globals__.get(path[0]), path[1:])
            if inspect.isfunction(target) and getattr(target, "_is_taichi_function", False):
                result[".".join(path)] = encode(target)
        return result

    def encode(value):
        if value is Final:
            return ("declaration", "typing.Final")
        if get_origin(value) is Final:
            return ("final", encode(get_args(value)))
        if value is None or type(value) in (bool, int, str):
            return (type(value).__name__, value)
        if type(value) is float:
            return ("float", value.hex())
        if type(value) is bytes:
            return ("bytes", value.hex())
        if isinstance(value, core.DataType):
            return ("dtype", str(value))
        if isinstance(value, MatrixType):
            return ("matrix", value.n, value.m, encode(value.dtype))
        if isinstance(value, StructType):
            return ("struct", encode(value.members))
        if isinstance(value, NdarrayType):
            return ("ndarray", describe_annotation(value).structural_key(), str(value.boundary), str(value.layout))
        if isinstance(value, ModuleType):
            name = value.__name__
            if name in modules or framework(name):
                return ("module", name)
            # These modules supply immutable language/numeric declarations.
            # Environment/I/O/provider modules need a later explicit input contract.
            if name in ("math", "typing", "enum", "dataclasses", "builtins"):
                return ("module", name, file_digest(value.__file__) if getattr(value, "__file__", None) else None)
            raise _UntrackedInput(name)
        if isinstance(value, (staticmethod, classmethod)):
            return (type(value).__name__, encode(value.__func__))
        if isinstance(value, property):
            return ("property", encode(value.fget), encode(value.fset), encode(value.fdel))
        origin = getattr(value, "__module__", "") or ""
        numerical = inspect.isfunction(value) and (
            getattr(value, "_is_wrapped_kernel", False) or getattr(value, "_is_taichi_function", False)
        )
        if numerical and value in numerical_digests:
            return numerical_digests[value]
        if (not numerical and framework(origin)) or origin in ("builtins", "typing", "enum", "dataclasses", "math"):
            if inspect.isclass(value) or inspect.isroutine(value):
                return ("external", origin, value.__qualname__)
        if id(value) in active:
            if inspect.isclass(value) or inspect.isfunction(value):
                return ("reference", origin, value.__qualname__)
            raise _UntrackedInput(type(value).__name__)
        active.add(id(value))
        try:
            if type(value) in (list, tuple):
                return (type(value).__name__, [encode(item) for item in value])
            if type(value) is dict:
                return ("dict", sorted(((encode(k), encode(v)) for k, v in value.items()), key=repr))
            if type(value) in (set, frozenset):
                return (type(value).__name__, sorted((encode(item) for item in value), key=repr))
            if inspect.isclass(value) and origin in modules:
                return ("class", origin, value.__qualname__, [encode(base) for base in value.__bases__],
                        {k: encode(v) for k, v in vars(value).items()
                         if k not in ("__dict__", "__weakref__", "__doc__", "__module__")})
            if inspect.isfunction(value):
                function, options = value, None
                if getattr(value, "_is_wrapped_kernel", False):
                    function = value._primal.func
                    options = value._primal.opt_level
                elif getattr(value, "_is_taichi_function", False):
                    function = value.func.func
                    options = (value.func.pyfunc, value.func.is_real_function)
                if function.__module__ not in modules and not (numerical and framework(function.__module__)):
                    raise _UntrackedInput(function.__module__ + "." + function.__qualname__)
                if numerical:
                    options = options, numerical_bindings(getattr(value, "_primal", None) or value.func)
                definition = (
                    "function", function.__module__, function.__qualname__,
                    _code_definition(function.__code__), options,
                    encode(function.__annotations__), encode(function.__defaults__),
                    encode(function.__kwdefaults__),
                    [encode(cell.cell_contents) for cell in function.__closure__ or ()],
                )
                if numerical:
                    numerical_digests[value] = ("numerical", value_digest(definition))
                    return numerical_digests[value]
                return definition
            raise _UntrackedInput(type(value).__name__)
        finally:
            active.remove(id(value))

    return {name: value_digest({key: encode(value) for key, value in vars(module).items()
                               if key == "__annotations__" or not (key.startswith("__") and key.endswith("__"))})
            for name, module in modules.items()}


def _producer_inputs(previous, current, *, unified):
    import taichi_forge
    import taichi_forge_runtime
    from taichi_forge._lib import core, utils
    from taichi_forge_build._toolchain import WHEEL_ONLY_SOURCES, _DECLARATION_PASSES, source_identity

    result = {}
    for module in (taichi_forge, taichi_forge_runtime):
        root = Path(module.__file__).resolve().parent
        wheel_source = WHEEL_ONLY_SOURCES.get(module.__name__)
        files = {}
        for path in root.rglob("*.py"):
            name = path.relative_to(root).as_posix()
            if name == wheel_source:
                continue
            # Unified production emits a bind_module import into projected Host
            # code. These two binding implementations execute only on consumption.
            if unified and module is taichi_forge_runtime and name in {"aot/_package.py", "aot/_package_closures.py"}:
                continue
            if unified and module is taichi_forge and (name in _DECLARATION_PASSES or name.startswith("examples/")):
                continue
            digest = unchanged_file_digest(path, previous, current)
            if unified:
                digest = source_identity(path, name, digest, current, capture=True,
                                         runtime=module is taichi_forge_runtime)
            files[name] = digest
        result[module.__name__] = value_digest(files)
    native = getattr(utils, "_loaded_native_runtime_path", None)
    if not native:
        # Some checkout launchers preload the same explicit split runtime.
        directory = os.environ.get("TAICHI_NATIVE_RUNTIME_DIR")
        native = Path(directory) / utils._native_runtime_library_name() if directory else None
    if not native or not Path(native).is_file():
        raise _UntrackedInput("native Runtime provenance")
    result["native"] = unchanged_file_digest(native, previous, current)
    result["shim"] = unchanged_file_digest(core.__file__, previous, current)
    runtime_dir = Path(utils._runtime_bitcode_dir())
    result["runtime_bitcode"] = value_digest({path.name: unchanged_file_digest(path, previous, current)
                                              for path in sorted(runtime_dir.glob("*.bc"))})
    result["python"] = sys.implementation.cache_tag + ":" + sys.version
    return result


class PackageBuildCache:
    def __init__(self, directory, sources, modules, packages, caps, artifact_format, *, discovery=None, assets=None,
                 toolchain_files=None, previous=None):
        from taichi_forge._lib import core
        from taichi_forge.lang import impl

        self.directory = Path(directory).resolve()
        self.identity = None
        self.inputs = None
        self.modules = modules
        self.objects = {}
        self.captures = {}
        self.rejections = {}
        self.call_projections = None
        self.inactive_rejection_hits = 0
        self.unreplayable_callables = set()
        self.layout_records = {}
        self._layout_keys = {}
        self.method_inputs = {}
        self.syntax_records = {}
        self.entry_projections = {}
        self.entry_projection_hits = 0
        self.single_entry_hits = 0
        self.entry_families = {}
        self.entry_family_hits = 0
        self.capture_object_attempts = 0
        self.capture_object_hits = 0
        self.capture_syntax = {}
        self.relinker = None
        self.recover_root = None
        self.call_offsets = {}
        self.object_context = None
        self.native_context = None
        self.toolchain_files = {}
        self.resolved_sources = None
        # An isolated linker can lend its verified baseline to the producer.
        # Keep it read-only until the linker has checked all replacements.
        if previous is None:
            try:
                previous = json.loads((self.directory / "latest.json").read_text(encoding="utf8"))
            except (OSError, ValueError):
                previous = None
        self.previous = previous if isinstance(previous, dict) and previous.get("version") == 1 else {}
        self.reason = "miss"
        arch = impl.current_cfg().arch
        if not _supported(arch.name, artifact_format):
            raise ValueError("build_cache requires x64/CUDA bc-library, CPU bc, Vulkan default export or unified-bc-library")
        self.objects_enabled = impl.current_cfg().offline_cache and (
            arch in (core.x64, core.arm64, core.vulkan) or artifact_format == "unified-bc-library"
        )
        self.vulkan_values = (
            {} if self.objects_enabled and arch == core.vulkan and artifact_format != "unified-bc-library" else None
        )
        self.build_settings = dict(
            config=core._build_cache_config_key(impl.current_cfg(), impl.get_runtime().prog.get_device_caps(), True),
            option_sources=core._get_compile_option_sources(impl.current_cfg()),
            caps=sorted(caps or ()), artifact_format=artifact_format,
        )
        try:
            if artifact_format == "unified-bc-library":
                # Unified production restores individual captures and leaf
                # units. No consumer of this route looks up a package key.
                self._compiler_inputs(toolchain_files)
                return
            namespaces = _namespace_inputs(modules)
            self.inputs = dict(
                **self._compiler_inputs(),
                sources={name: (str(path), str(relative), hashlib.sha256(text.encode("utf8")).hexdigest())
                         for name, path, relative, text, *_ in sources},
                namespaces=namespaces,
                roots=[item.__name__ for item in packages],
                discovery=discovery,
            )
            if assets:
                self.inputs["assets"] = {name: hashlib.sha256(data).hexdigest() for name, data in assets.items()}
            self.identity = BuildIdentity.create("aot-package", 1,
                                                 {key: value_digest(value) for key, value in self.inputs.items()})
        except _UntrackedInput as error:
            self.reason = "untracked input: " + str(error)
            if artifact_format == "unified-bc-library":
                self.objects_enabled = False

    def _compiler_inputs(self, toolchain_files=None):
        previous = self.previous.get("toolchain_files", {})
        if toolchain_files:
            # Each inherited stamp is rechecked against this worker's installation.
            previous = {**previous, **toolchain_files}
        producer = _producer_inputs(
            previous, self.toolchain_files,
            unified=self.build_settings["artifact_format"] == "unified-bc-library",
        )
        context = dict(producer=producer, **self.build_settings)
        self.object_context = value_digest(context)
        if self.build_settings["artifact_format"] == "unified-bc-library":
            # Native leaf lookup has its own key over the newly captured AST
            # and callable ABI. Frontend edits still invalidate early capture.
            native = {key: value for key, value in producer.items()
                      if key not in ("taichi_forge", "taichi_forge_runtime")}
            self.native_context = value_digest(dict(producer=native, **self.build_settings))
        return context

    def scalar_object_key(self, kernel):
        if not self.objects_enabled:
            return None
        unified = self.build_settings["artifact_format"] == "unified-bc-library"
        dependencies = _scalar_kernel_inputs(kernel, self.modules, capture_helpers=unified)
        if dependencies is None:
            return None
        if self.object_context is None:
            try:
                self._compiler_inputs()
            except _UntrackedInput:
                self.objects_enabled = False
                return None
        return value_digest((self.object_context, dependencies))

    def _restore_native(self, builder, symbol, native, tree_ids=None):
        if self.recover_root is not None:
            self.recover_root(native)
        restore = builder._restore_build_object
        return restore(symbol, native, tree_ids) if tree_ids else restore(symbol, native)

    def restore_object(self, key, module):
        objects = self.previous.get("objects")
        if not isinstance(objects, dict) or key not in objects:
            return None
        record = objects[key]
        try:
            native, entry, component = record["payload"]
            symbol = entry["symbol"]
            if record["digest"] != value_digest((key, record["payload"])):
                return None
            if entry["definitions"] != [entry["definition"]]:
                return None  # Recompute aliases against this build's declarations.
        except (KeyError, TypeError, ValueError):
            return None
        if not self._restore_native(module._aot_builder, symbol, native):
            return None
        # Aliases can extend the live manifest after this cache hit.
        from copy import deepcopy

        module._component_entries[symbol] = deepcopy(component)
        module._exported_kernels[symbol] = key
        module._content.extend(("kernel:" + symbol, "component_entry:" + symbol))
        self.objects[key] = record
        return deepcopy(entry)

    def capture_scope(self, kernel, schema, environment):
        # Always traverse the current configuration domain. Typed owner fields
        # have a recorded read set, while records, dimensions and choices can
        # affect discovery even before the numerical body is entered.
        from taichi_forge.aot._component import DenseField, _ModelTensorField, _capture_id
        from .capture_cache import _body, _callable

        fn = kernel.func
        if (not self.objects_enabled or environment._lexical_bindings
                or (fn.__module__ not in self.modules and not fn.__module__.startswith("taichi_forge."))):
            return None
        try:
            if not getattr(kernel, "_package_factory_entry", False) and _body(_callable(fn.__module__, fn.__qualname__)) is not fn:
                return None
            if self.object_context is None:
                self._compiler_inputs()
            fields, domain, options = {}, {}, {}
            paths = dict(environment._source_scope_paths)
            # An owner exposes named attributes. Whole-record operations on a
            # StructField can observe its member set, so retain its full schema.
            owner_kinds = {"owner", "owner_input"}
            owner_paths = {
                environment._paths[name] for name, item in schema.items()
                if name in environment._paths and item["kind"] in owner_kinds
                and all(view is None or view["kind"] in owner_kinds
                        for view in item.get("_device_declarations", {}).values())
            }
            for name, item in schema.items():
                binding = environment.declarations.get(name)
                path = environment._paths.get(name)
                if (item["kind"] == "dense_field" and path and _capture_id(path) == name
                        and isinstance(binding, DenseField) and not isinstance(binding, _ModelTensorField)
                        and all(path[:depth] in owner_paths for depth in range(1, len(path)))
                        and all(view is None or view.get("kind") == "dense_field"
                                for view in item.get("_device_declarations", {}).values())):
                    fields[name] = (item, paths.pop(name, None))
                elif (item["kind"] == "static" and path == (name,) and name not in paths
                      and item.get("input_presence_attribute", name) == name
                      and item.keys() <= (_PREPARED_OPTION_KEYS if item.get("prepare_static") else _DIRECT_OPTION_KEYS)):
                    # An ordinary owner option is observed through attribute()
                    # just like a field. Keep every choice in the exploration
                    # key, including whether prepare supplies it. A capture
                    # that stopped before the read can reuse the same proof.
                    fields[name] = (item, None)
                    options[name] = _capture_declaration(item)
                else:
                    domain[name] = _capture_declaration(item)
            key = _declaration_digest((self.object_context, fn.__module__, fn.__qualname__, kernel.opt_level,
                                       domain, environment._symbolic_dimensions, paths))
            configuration_key = _declaration_digest((key, options)) if options else key
            return _CaptureScope(key, fields, configuration_key)
        except (TypeError, ValueError, AttributeError, _UntrackedInput):
            return None

    def capture_facts(self, code, component, owner):
        from taichi_forge.lang.exception import TaichiCompilationError
        from .capture_cache import freeze

        try:
            return freeze(code, self.capture_syntax, component, owner,
                          portable=self.build_settings["artifact_format"] == "unified-bc-library")
        except (KeyError, AttributeError, OSError, ValueError, TypeError, TaichiCompilationError):
            return None

    def remember_capture(self, scope, code, module, symbol):
        facts = vars(code).pop("_cache_facts", None)
        observations = vars(code).pop("_helper_observations", ((), ()))
        if facts is None:
            return
        try:
            facts["field_inputs"] = scope.field_inputs(code)
        except (TypeError, ValueError):
            return  # An untracked declaration can still be compiled normally.
        native = module._aot_builder._build_object_key(symbol, code.kernel.compiled_kernels[code.key])
        if not native:
            return
        if self.vulkan_values is not None and "\n" not in native and code.functions:
            from taichi_forge.lang.exception import TaichiCompilationError
            from . import vulkan_relink

            try:
                vulkan_relink.observe(code, facts, self.capture_syntax)
            except (KeyError, AttributeError, OSError, TypeError, ValueError, SyntaxError, TaichiCompilationError):
                pass  # A regular object can still be reused without relinking.
        if self.relinker is not None:
            obj = json.loads(native)
            leaves = self.relinker.observe(code, *observations, facts, native=obj)
            native = json.dumps(obj, separators=(",", ":"))
            if leaves:
                facts["typed_leaves"] = leaves
            if leaves or facts.get("method_units"):
                self.relinker.retain(obj, self.previous, self.call_offsets)
        if code.fixed_dependencies:
            # The emitter numbers trees in sorted source-ID order. Only group
            # names are portable across Programs and witness generations.
            groups = {dep[0]: group for group, dep in code.fixed_dependencies.items()}
            trees = module._aot_builder._used_snode_tree_ids([symbol])
            if not all(tree in groups for tree in trees):
                return
            facts["native_tree_groups"] = [groups[tree] for tree in trees]
        record = self._capture_record(scope.key, symbol, native, module._component_entries[symbol], facts)
        self.captures.setdefault(scope.key, {})[symbol] = record
        code._package_capture_digest = record["digest"]

    def projection_keys(self, scope, code, resources, environment, definition, arguments, constraints, dimensions,
                        contract):
        """Tie an entry's Host binding to its proven native capture and current producer declarations."""
        digest = getattr(code, "_package_capture_digest", None)
        if scope is None or not digest or code.fixed_dependencies or getattr(code, "_package_rebound_dense_slots", False):
            return None, None
        if getattr(resources, "projection_environment", None) is not environment:
            from taichi_forge.aot._component import Dimension

            resources.projection_environment = environment
            declarations = environment.declarations
            try:
                resources.projection_digest = _declaration_digest((
                    scope.configuration_key, list(resources.schema),
                    scope.field_digest(resources.ports.keys() & scope.fields.keys()),
                    dict(environment._paths), dict(environment._source_scope_paths), sorted(environment._derived_attributes),
                    {name: (decl.kind, decl.expression) for name, decl in declarations.items()
                     if isinstance(decl, Dimension)},
                ))
            except (KeyError, TypeError, ValueError):
                resources.projection_digest = None
        if resources.projection_digest is None:
            return None, None
        # The scope already covers non-field declarations. Of the ordinary dense
        # fields, indirect admission can observe ports (above), constraint
        # predicates and captured members. Fixed SNode groups are excluded at
        # entry. Hashing unrelated dense fields repeats the whole owner's
        # declaration for each kernel without adding a binding dependency.
        names = (code.used.keys() | code.static.keys() | code.objects.keys() | set(code.dynamic)
                 | {name for name, _ in contract["captures"]} | constraints.keys()
                 | {spec["when"] for spec in constraints.values()})
        try:
            fields = scope.field_digest(names & scope.fields.keys())
            context = resources.projection_digest, fields, definition, arguments, constraints, dimensions
            prior = getattr(code, "_package_relinked_capture_digest", None)
            return (_declaration_digest((digest, *context)), _declaration_digest((prior, *context)) if prior else None)
        except (KeyError, TypeError, ValueError):
            return None, None

    def previous_projection(self, key, *, relocated_from=None, symbol=None, contract=None):
        previous = self.previous.get("entry_projections")
        if not isinstance(previous, dict):
            return None
        source = key if key in previous else relocated_from
        record = previous.get(source)
        if record is None:
            return None
        try:
            compressed = base64.b64decode(record["payload"], validate=True)
            if record["digest"] != _capture_digest(source, "projection", compressed):
                return None
            entry, selection, version = json.loads(zlib.decompress(compressed))
        except (KeyError, TypeError, ValueError, zlib.error):
            return None
        if source == key:
            self.entry_projections[key] = dict(record, symbol=entry["symbol"])
        else:
            # The typed call was relocated with its ABI and capture bindings
            # intact. Only the implementation references in the projection moved.
            entry["symbol"] = symbol
            entry["dependencies"].update(methods=contract["methods"], functions=contract["functions"])
            self.remember_projection(key, entry, selection, version)
        self.entry_projection_hits += 1
        return entry, selection, version

    def remember_projection(self, key, entry, selection, version):
        # The live manifest may acquire aliases later in this build. Snapshot
        # the single-definition result before another binding can mutate it.
        encoded = json.dumps((entry, selection, version), separators=(",", ":")).encode()
        compressed = zlib.compress(encoded, 1)
        self.entry_projections[key] = dict(symbol=entry["symbol"],
                                           payload=base64.b64encode(compressed).decode("ascii"),
                                           digest=_capture_digest(key, "projection", compressed))

    @staticmethod
    def _variant(facts):
        return (facts["templates"], facts["signature"], facts["maps"]["resource_templates"], facts["maps"]["static"])

    def _store_layout(self, schema):
        digest = self._layout_keys.get(schema)
        if digest is None:
            digest = hashlib.sha256(schema.encode("utf8")).hexdigest()
            self._layout_keys[schema] = digest
            self.layout_records[digest] = schema
        return digest

    def _load_layout(self, digest):
        schema = self.layout_records.get(digest)
        if schema is None:
            schema = self.previous["layouts"][digest]
            if not isinstance(schema, str) or hashlib.sha256(schema.encode("utf8")).hexdigest() != digest:
                raise ValueError("Invalid cached capture layout")
            self._layout_keys[schema] = digest
            self.layout_records[digest] = schema
        return schema

    def note_unreplayable_prefix(self, context):
        # This failed configuration has no replayable layout. A change to
        # either the entry or one of its callees must revisit the full domain.
        self.unreplayable_callables.add(".".join(context.entry_definition[:2]))
        for bindings in (context.functions, context.methods):
            self.unreplayable_callables.update(".".join(ref[:2]) for ref in bindings.values())

    def remember_missing(self, scope, context):
        from taichi_forge.lang.exception import TaichiCompilationError
        from .capture_cache import freeze_missing

        try:
            facts, contract = freeze_missing(context, self.capture_syntax,
                                            portable=self.build_settings["artifact_format"] == "unified-bc-library")
            facts["field_inputs"] = scope.field_inputs(context)
            if self.relinker is not None:
                leaves = self.relinker.observe(context, context.outlined_values, context.inline_functions, facts)
                if leaves:
                    facts["typed_leaves"] = leaves
            facts = _map_layout_facts(facts, self._store_layout)
            payload = json.dumps((context.missing_resource, facts, contract), separators=(",", ":")).encode("utf8")
            compressed = zlib.compress(payload, 1)
        except (KeyError, AttributeError, OSError, ValueError, TypeError, TaichiCompilationError):
            return
        digest = _capture_digest(scope.key, "missing", compressed)
        record = dict(object=base64.b64encode(compressed).decode("ascii"), variant=self._variant(facts))
        self.rejections.setdefault(scope.key, {})[digest] = record
        if self.call_projections is not None:
            from taichi_forge_build._value_functions import project_capture

            project_capture(self.call_projections, scope.key, digest, record,
                            (context.missing_resource, facts, contract))
        return digest

    def reject_if_missing(self, scope, component, owner, kernel, signature, resources, layouts, *, expected=None):
        from taichi_forge.lang.exception import TaichiCompilationError
        from taichi_forge.aot._component import _DefinitionMissingResource
        from .capture_cache import matches, matches_variant, thaw_missing
        from .branch_inputs import restore_inactive

        history = self.previous.get("rejections")
        records = history.get(scope.key) if isinstance(history, dict) else None
        if not isinstance(records, dict):
            return
        if expected is not None:
            if expected not in records:
                return
            candidates = ((expected, records[expected]),)
        else:
            candidates = scope.candidates("rejections", records, signature, resources, layouts)
        for digest, record in candidates:
            try:
                if not matches_variant(record["variant"], signature, resources, layouts):
                    continue
                compressed = base64.b64decode(record["object"], validate=True)
                if digest != _capture_digest(scope.key, "missing", compressed):
                    continue
                name, facts, contract = json.loads(zlib.decompress(compressed))
                # A new owner declaration may conflict with a hidden tensor
                # slot before control reaches the previously missing resource.
                if not component.declarations.keys().isdisjoint(contract.get("workspace_names", ())):
                    continue
                facts = _map_layout_facts(facts, self._load_layout)
                observed = thaw_missing(facts, kernel)
                helper_changes = self.relinker.rejected_changes(facts, observed) if self.relinker else None
                portable = self.build_settings["artifact_format"] == "unified-bc-library"
                prior_syntax = helper_changes
                if portable and not helper_changes and facts.get("inactive_thresholds"):
                    # Only decisions made before the first missing resource
                    # are available. Revalidate that same absence below.
                    prior_syntax = restore_inactive(observed, facts, self.capture_syntax)
                allocation_updates = {} if portable else None
                if facts["field_inputs"] != scope.field_inputs(observed) or not matches(
                    observed, facts, contract, self.capture_syntax, component, owner, signature, resources, layouts,
                    portable=portable, allocation_updates=allocation_updates,
                    prior_syntax=prior_syntax,
                ):
                    continue
                if not _DefinitionMissingResource.still_absent(component, name, observed):
                    continue
            except (KeyError, AttributeError, OSError, ValueError, TypeError, zlib.error, TaichiCompilationError):
                continue
            if prior_syntax or allocation_updates:
                if allocation_updates:
                    _rebind_allocation(observed, facts, allocation_updates)
                facts = _map_layout_facts(facts, self._store_layout)
                payload = json.dumps((name, facts, contract), separators=(",", ":")).encode()
                compressed = zlib.compress(payload, 1)
                digest = _capture_digest(scope.key, "missing", compressed)
                record = dict(object=base64.b64encode(compressed).decode("ascii"), variant=self._variant(facts))
                if helper_changes:
                    self.relinker.rejections += 1
                elif prior_syntax and digest not in self.rejections.get(scope.key, ()):
                    # Family replay can revisit a prefix during exploration.
                    # Count the verified observation only once.
                    self.inactive_rejection_hits += 1
            self.rejections.setdefault(scope.key, {})[digest] = record
            # A local holding the raised exception would keep its own traceback
            # and the producer owner alive while automatic GC is disabled.
            raise _DefinitionMissingResource(name, observed, materialized=False, proof=digest)

    def _capture_record(self, scope_key, symbol, native, entry, facts):
        # A shared native layout can be much larger than the capture itself.
        # Keep one verified recipe in the producer index across all entries.
        facts = _map_layout_facts(facts, self._store_layout)
        entry = _map_entry_layouts(entry, self._store_layout)
        payload = json.dumps((native, entry, facts), separators=(",", ":"))
        # Per-object compression leaves unrelated owners opaque during lookup
        # and preserves the original declaration traversal order on recovery.
        compressed = zlib.compress(payload.encode("utf8"), 1)
        record = dict(object=base64.b64encode(compressed).decode("ascii"),
                      digest=_capture_digest(scope_key, symbol, compressed),
                      variant=PackageBuildCache._variant(facts))
        if self.call_projections is not None:
            from taichi_forge_build._value_functions import project_capture

            project_capture(self.call_projections, scope_key, symbol, record, (native, entry, facts))
        return record

    def family_key(self, scope, fixed):
        from taichi_forge_runtime._static_values import static_key

        return value_digest((scope.configuration_key, {name: static_key(value) for name, value in (fixed or {}).items()}))

    def remember_single_entry(self, key, compilation, code):
        digest = getattr(code, "_package_capture_digest", None)
        if digest:
            self.remember_family(key, [({}, compilation.symbol(code), digest)])

    def previous_family(self, key):
        previous = self.previous.get("entry_families")
        record = previous.get(key) if isinstance(previous, dict) else None
        if not isinstance(record, dict):
            return None
        visits = record.get("visits")
        if isinstance(visits, list) and visits and record.get("digest") == value_digest((key, visits)):
            return visits
        return None

    def remember_family(self, key, visits):
        self.entry_families[key] = dict(visits=visits, digest=value_digest((key, visits)))

    def restore_capture(self, compilation, component, owner, kernel, signature, resources, layouts, *, cached_entry=None):
        from taichi_forge.lang.exception import TaichiCompilationError
        from .capture_cache import matches, matches_variant, thaw
        from .branch_inputs import restore_inactive
        from .compiler import definition_symbol

        scope = compilation.capture_scope
        history = self.previous.get("captures")
        records = history.get(scope.key) if isinstance(history, dict) else None
        if not isinstance(records, dict):
            return None
        module = compilation.module
        if cached_entry is None:
            candidates = scope.candidates("captures", records, signature, resources, layouts)
        else:
            symbol, digest = cached_entry
            record = records.get(symbol)
            if not isinstance(record, dict) or record.get("digest") != digest:
                return None
            candidates = ((symbol, record),)
        for symbol, record in candidates:
            if symbol in module._exported_kernels or record is scope.native_miss:
                continue
            try:
                # This small header only rejects candidates. On a hit (or with
                # an older record) the object supplies all authoritative facts.
                if len(records) > 1 and "variant" in record and not matches_variant(
                    record["variant"], signature, resources, layouts
                ):
                    continue
                compressed = base64.b64decode(record["object"], validate=True)
                if record["digest"] != _capture_digest(scope.key, symbol, compressed):
                    continue
                native, entry, facts = json.loads(zlib.decompress(compressed))
                if "vulkan_object" in facts:
                    continue  # An older receipt names a replacement without a lexical symbol.
                entry = _map_entry_layouts(entry, self._load_layout)
                facts = _map_layout_facts(facts, self._load_layout)
                key = kernel.func, "component_" + str(len(kernel._component_candidates)), kernel.autodiff_mode
                # Target-specific builds still use their ordinary rebound
                # argument frame. A family receipt only chooses the candidate.
                sealed = compilation.portable and cached_entry is not None
                code = thaw(facts, kernel, key, entry, sealed=sealed)
                if facts["field_inputs"] != scope.field_inputs(code):
                    continue
                allocation_updates = {} if compilation.portable else None
                fixed_bindings = {} if code.fixed_groups else None
                changes = (self.relinker.changes(facts, code, (component, owner, signature, layouts))
                           if self.relinker else None)
                if self.vulkan_values is not None and "vulkan_values" in facts:
                    from . import vulkan_relink

                    changes = vulkan_relink.changes(code, facts, self.capture_syntax)
                prior = None
                if compilation.portable and not changes and facts.get("inactive_thresholds"):
                    prior = restore_inactive(code, facts, self.capture_syntax)
                if not matches(code, facts, entry["contract"], self.capture_syntax, component, owner,
                               signature, resources, layouts,
                               portable=compilation.portable, allocation_updates=allocation_updates,
                               fixed_bindings=fixed_bindings, prior_syntax=changes[0] if changes else prior):
                    continue
                tree_ids = []
                if fixed_bindings is not None:
                    code.fixed_dependencies = fixed_bindings
                    tree_ids = [fixed_bindings[group][0] for group in facts["native_tree_groups"]]
                    if tree_ids != sorted(set(tree_ids)):
                        continue
                code.validate_bindings(component, owner, layouts=layouts)
                declarations = component.declarations
                if code.workspaces.keys() & declarations.keys():
                    continue
                if code.workspaces and not sealed:
                    from collections import ChainMap
                    from taichi_forge.aot._component import Array
                    from taichi_forge.types import primitive_types

                    # The ordinary capture creates these hidden arguments in
                    # its private declaration map. Storage remains per call.
                    workspace_args = {name: Array(getattr(primitive_types, spec["dtype"]), len(spec["shape"]))
                                      for name, spec in code.workspaces.items()}
                    declarations = ChainMap(workspace_args, declarations)
                if not sealed:
                    code._bind_arguments(declarations)
                if changes:
                    entry["contract"]["functions"] = sorted((name, ref) for (_, name), ref in code.functions.items())
                    entry["contract"]["methods"] = sorted(code.methods.items())
                if allocation_updates or changes or prior:
                    if prior:
                        # The numerical body is unchanged, but public symbols
                        # and the next receipt must describe the edited entry.
                        entry["contract"]["entry"] = code.entry_definition
                    if allocation_updates:
                        # Dense descriptors are part of the entry binding. Reuse
                        # its numerical unit under the updated contract's symbol.
                        _rebind_allocation(code, facts, allocation_updates)
                        entry["contract"]["groups"] = code.groups
                        entry["contract"]["members"] = code.member_paths
                    code._contract = entry["contract"]
                    code.semantic_key = entry["semantic_key"] = code.contract_key(entry["contract"])
                    old_symbol = symbol
                    symbol = entry["entry"] = definition_symbol(code)
                    if symbol in module._exported_kernels:
                        continue
                    if changes and self.relinker:
                        obj = json.loads(native)
                        if not self.relinker.relocate(obj, changes[1], self.previous, old_symbol, symbol, facts):
                            continue
                        native = json.dumps(obj, separators=(",", ":"))
                        if not allocation_updates:
                            code._package_relinked_capture_digest = record["digest"]
                    if "vulkan_objects" not in facts:
                        record = self._capture_record(scope.key, symbol, native, entry, facts)
                relinked = "vulkan_objects" in facts
                if relinked:
                    if self.vulkan_values is None or "vulkan_values" not in facts:
                        continue
                    if not vulkan_relink.restore(module._aot_builder, symbol, native, code, facts, self.vulkan_values):
                        continue
            except (KeyError, IndexError, AttributeError, EOFError, OSError, ValueError, TypeError,
                    zipfile.BadZipFile, zlib.error, TaichiCompilationError):
                continue
            if relinked:
                record = self._capture_record(scope.key, symbol, native, entry, facts)
            else:
                self.capture_object_attempts += 1
                if not self._restore_native(module._aot_builder, symbol, native, tree_ids):
                    # Family replay stops at its first miss. Discovery then
                    # revisits that same record. Skip only an unchanged native
                    # object in this scope, never a relocated or rebound one.
                    if (cached_entry is not None and not tree_ids and not compilation.portable
                            and record is records.get(symbol)):
                        scope.native_miss = record
                    continue
                self.capture_object_hits += 1
            if self.relinker and (facts.get("typed_leaves") or facts.get("method_units")):
                self.relinker.retain(json.loads(native), self.previous, self.call_offsets,
                                     restored_leaves=facts.get("typed_leaves", ()))
                if changes:
                    self.relinker.restores += 1
            identity = kernel, key
            compilation.retain_contract(entry["contract"])
            module._component_entries[symbol] = entry
            module._exported_kernels[symbol] = identity
            module._content.extend(("kernel:" + symbol, "component_entry:" + symbol))
            compilation.exported[identity] = symbol
            self.captures.setdefault(scope.key, {})[symbol] = record
            code._package_capture_digest = record["digest"]
            return code
        return None

    def export_storage_accessor(self, module, symbol, kernel, args, tree, operand):
        # Generated accessors use one declared tree and a Forge-owned kernel.
        # The selector distinguishes same-typed members in the same layout.
        key = _declaration_digest(("storage_accessor", self.object_context, symbol,
                                   kernel.__module__, kernel.__qualname__, operand))
        records = self.previous.get("objects")
        record = records.get(key) if isinstance(records, dict) else None
        builder = module._aot_builder
        if isinstance(record, dict):
            native = record.get("native")
            if (isinstance(native, str) and record.get("digest") == value_digest((key, native))
                    and self._restore_native(builder, symbol, native, [tree])):
                module._exported_kernels[symbol] = key
                module._content.append("kernel:" + symbol)
                self.objects[key] = record
                return
        module.add_kernel(kernel, name=symbol, template_args=args)
        if builder._used_snode_tree_ids([symbol]) == [tree]:
            native = builder._build_object_key(symbol, module._exported_kernels[symbol])
            if native:
                self.objects[key] = dict(native=native, digest=value_digest((key, native)))
        builder._seal_kernel_export(symbol)

    def record_object(self, key, native, entry, module):
        payload = (native, entry, module._component_entries[entry["symbol"]])
        self.objects[key] = dict(payload=payload, digest=value_digest((key, payload)))

    @cached_property
    def _syntax_policy(self):
        from taichi_forge.tools import _compiled_host
        from taichi_forge.aot import _package

        try:
            rules = (file_digest(_package.__file__), file_digest(_compiled_host.__file__))
        except OSError:
            return None
        return value_digest((sys.version, rules, sorted(_package.BACKEND_NAMES)))

    def module_syntax(self, module, source, analyze):
        # This index describes the parsed source only. Imported owner classes,
        # declaration factories and target decisions are resolved on each build.
        if self._syntax_policy is None:
            return analyze()
        key = (self._syntax_policy, hashlib.sha256(source.encode("utf8")).hexdigest())
        records = self.previous.get("module_syntax")
        record = records.get(module) if isinstance(records, dict) else None
        if isinstance(record, dict):
            facts = record.get("facts")
            if (isinstance(facts, list) and len(facts) == 2 and all(type(f) is bool for f in facts)
                    and record.get("digest") == value_digest((key, facts))):
                self.syntax_records[module] = record
                return facts
        facts = list(analyze())
        self.syntax_records[module] = dict(facts=facts, digest=value_digest((key, facts)))
        return facts

    def reuse(self, output, publish):
        if self.identity is None:
            return None
        try:
            record = self.previous
            if record["key"] != self.identity.key:
                self.reason = "inputs changed"
                return None
            previous = Path(record["output"])
            raw = (previous / "package.json").read_bytes()
            if hashlib.sha256(raw).hexdigest() != record["manifest_sha256"]:
                return None
            from taichi_forge_runtime.aot._package_manifest import decode_manifest, materialize_manifest

            from taichi_forge_runtime.aot._indexed_library import KIND, IndexedLibrary, _object

            document = _object(raw)
            if document.get("kind") == KIND:
                manifest = IndexedLibrary(previous, document).device_manifest()
            else:
                manifest = materialize_manifest(decode_manifest(document))
            if manifest["sources"] != {name: facts[2] for name, facts in self.inputs["sources"].items()}:
                return None
        except (OSError, ValueError, KeyError, TypeError):
            return None
        output.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".forge-package-", dir=output.parent))
        complete = False
        try:
            # Verify while copying once. No archive extraction, LLVM parsing,
            # re-finalization, hardlinks to mutable outputs, or second hash pass.
            for relative, expected in manifest["files"].items():
                target = (staging / relative).resolve()
                source = (previous / relative).resolve()
                if not target.is_relative_to(staging) or not source.is_relative_to(previous):
                    return None
                target.parent.mkdir(parents=True, exist_ok=True)
                digest = hashlib.sha256()
                try:
                    reader = source.open("rb")
                except OSError:
                    return None
                with reader, target.open("wb") as writer:
                    while True:
                        try:
                            block = reader.read(1024 * 1024)
                        except OSError:
                            return None
                        if not block:
                            break
                        digest.update(block)
                        writer.write(block)
                if digest.hexdigest() != expected:
                    self.reason = "artifact changed"
                    return None
            if any(hashlib.sha256(Path(facts[0]).read_text(encoding="utf8").encode("utf8")).hexdigest() != facts[2]
                   for facts in self.inputs["sources"].values()):
                return None
            (staging / "package.json").write_bytes(raw)
            complete = True
            publish(staging, output)
            self.reason = "hit"
            return manifest
        finally:
            if not complete:
                shutil.rmtree(staging)

    def record(self, output):
        if self.identity is None and not (self.objects or self.captures or self.method_inputs or self.syntax_records):
            return
        try:
            if self.identity is not None and _namespace_inputs(self.modules) != self.inputs["namespaces"]:
                return  # Construction changed an input; do not cache that run.
            self._record(output)
        except _UntrackedInput:
            return
        except OSError as error:
            warnings.warn(f"Package was published at {output}, but its optional build cache could not be updated: {error}",
                          RuntimeWarning, stacklevel=2)

    def _record(self, output):
        self.directory.mkdir(parents=True, exist_ok=True)
        # One pointer, published only after a complete package. No duplicate
        # artifact store or mutable frontend object survives the transaction.
        # A whole-output hit ran no declaration actions. Move the complete
        # index with its output, including the layouts referenced by captures
        # and negative branches needed by the next source edit.
        declarations = self.previous if self.reason == "hit" else self.declaration_record()
        record = dict(declarations, toolchain_files=self.toolchain_files,
                      output=str(output), manifest_sha256=file_digest(output / "package.json"))
        fd, temporary = tempfile.mkstemp(prefix=".latest-", suffix=".json", dir=self.directory)
        try:
            with os.fdopen(fd, "w", encoding="utf8") as stream:
                # Warm candidate lookup follows the producer's discovery order.
                json.dump(record, stream)
            os.replace(temporary, self.directory / "latest.json")
        finally:
            Path(temporary).unlink(missing_ok=True)

    def declaration_record(self):
        """Independent capture inputs. A unified projection has no standalone package."""
        return dict(version=1, key=self.identity.key if self.identity else None,
                    inputs=dict(self.identity.inputs) if self.identity else {}, toolchain_files=self.toolchain_files,
                    objects=self.objects, captures=self.captures, rejections=self.rejections, method_inputs=self.method_inputs,
                    module_syntax=self.syntax_records, layouts=self.layout_records, entry_projections=self.entry_projections,
                    entry_families=self.entry_families, call_offsets=self.call_offsets,
                    unreplayable_callables=sorted(self.unreplayable_callables))
