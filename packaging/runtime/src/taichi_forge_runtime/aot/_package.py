"""Consumer of the experimental definition-driven package projection.

No frontend import, source compilation, numeric AST or kernel interpreter.
Bindings use the ordinary Runtime Kernel API and its per-call resource leases.
"""

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import functools
import hashlib
import importlib
import importlib.util
import inspect
import itertools
import json
import math
import operator
import platform
from pathlib import Path
import sys
import threading
import weakref
from types import SimpleNamespace

from ._package_manifest import _EntryRecords, checked_admissions, decode_manifest, entry_headers, materialize_manifest
from ._runtime import NdArray, Scalar
from ._package_values import StructField, capture_value, path_value, dimension_value, check_admission
from .._dimensions import Extent, evaluate_extent, local_workspace_shape, check_model_static_ranges
from .._static_values import read_static_key, static_key

_construction = ContextVar("forge_definition_owner", default=None)
_storage_scope = ContextVar("forge_package_storage_scope", default=None)
_preparation_batches = ContextVar("forge_definition_preparation", default=())
_ids = itertools.count()
_DTYPES = ("f32", "f64", "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64")


def _discard_construction_calls(package, owner, cache):
    # Initialization may already have prepared a numerical call. Retire its
    # bindings before the failed construction releases their argument storage.
    for call in cache.values():
        call.close()
        for workspace in call.workspaces:
            workspace.close()
    cache.clear()
    if getattr(owner, "_forge_package_calls", None) is cache:
        del owner._forge_package_calls
    _unregister_call_cache(package, cache)


def _unregister_call_cache(package, cache):
    for index, registered in enumerate(package._call_caches):
        if registered is cache:
            del package._call_caches[index]
            break


@dataclass(frozen=True)
class _Backend:
    name: str

    def __str__(self):
        return "Arch." + self.name


_BACKENDS = {name: _Backend(name) for name in ("x64", "arm64", "cuda", "vulkan")}


@dataclass(frozen=True)
class _NdarrayAnnotation:
    """Logical Host annotation; allocation and call validation stay in Runtime."""

    dtype: object
    ndim: int
    needs_grad: object
    boundary: str


class _ResourceType(type):
    def __new__(metaclass, name, bases, namespace):
        if any(isinstance(base, _ResourceType) for base in bases):
            raise TypeError("Host resource subclasses require further projection support")
        return super().__new__(metaclass, name, bases, namespace)

    def __instancecheck__(cls, value):
        # Dense Field member views use the ndarray ABI, but remain Fields in
        # ordinary Host dispatch. ABI compatibility is not nominal subtyping.
        array = isinstance(value, NdArray)
        field = array and hasattr(value, "_group_owner")
        if cls.kind == "ndarray":
            return array and not field
        if cls.kind == "StructField":
            return isinstance(value, StructField)
        if cls.kind == "Field":
            return field or isinstance(value, StructField)
        return field and bool(value.element_shape) == (cls.kind == "MatrixField")

    def __subclasscheck__(cls, value):
        if value is cls:
            return True
        raise TypeError("Host resource projection supports instance checks, not implementation subclass inspection")

    def __call__(cls, *args, **kwargs):
        raise TypeError("Host resource type is not an allocation API; use the retained resource constructor")


_RESOURCE_TYPES = {
    name: _ResourceType(name, (), {"kind": name})
    for name in ("ndarray", "Field", "ScalarField", "MatrixField", "StructField")
}


@dataclass(frozen=True)
class _Layout:
    name: str


_LAYOUTS = {name: _Layout(name) for name in ("AOS", "SOA")}


class _HostAPI(SimpleNamespace):
    def __getattr__(self, name):
        # An unavailable frontend capability is not proof that the producer
        # lacked it. In particular, do not select an old JIT allocation fallback
        # through getattr(..., None) after removing the numerical frontend.
        raise RuntimeError(f"Host frontend capability ti.{name} has no Runtime projection")


class _PackageStorageScope:
    """Collect new package storage during construction and retire it explicitly."""

    def __init__(self, package):
        self.package = package
        self.arrays = {}
        self.owners = []

    def check_empty(self, snapshot):
        """Validate a fresh scope against the inventory that will track it."""
        if self.package is None or self.package is not snapshot._package:
            raise ValueError("Storage scope belongs to another package or is closed")
        if self.arrays or self.owners:
            raise ValueError("Register a storage scope before capturing allocations")

    @contextmanager
    def capture(self):
        if self.package is None:
            raise RuntimeError("Package storage scope is closed")
        self.package._check()
        token = _storage_scope.set(self)
        try:
            yield
        finally:
            _storage_scope.reset(token)

    def close(self):
        package = self.package
        if package is None:
            return
        runtime = package.runtime
        with package._call_lock, runtime._lock:
            if not package._closed:
                # Free kernel templates bind through per-owner views. Those
                # caches can otherwise keep entire render targets alive.
                bindings = [view for owner in self.owners
                            for view in vars(owner).get("_forge_package_function_contexts", {}).values()]
                caches = {id(vars(owner).get("_forge_package_calls")) for owner in (*self.owners, *bindings)}
                # A retained source can also have a call bound to a temporary
                # destination. Remove just that entry, leaving its peers live.
                memories = {value._memory for value in self.arrays.values()}
                calls = [(cache, key, call) for cache in package._call_caches for key, call in cache.items()
                         if id(cache) in caches or not memories.isdisjoint(call.call._owners)]
                # The caller has stopped submitting and retired its graphs.
                # Drain once under the submission lock, then retire ordinary
                # calls before their workspaces, member views and dense roots.
                if self.arrays or calls:
                    runtime.wait()
                for cache, key, call in calls:
                    call.close(idle=True)
                    for workspace in call.workspaces:
                        workspace._memory._retire_idle()
                    del cache[key]
                package._call_caches[:] = [cache for cache in package._call_caches if cache]
                for value in reversed(self.arrays.values()):
                    value._memory._retire_idle()
                package._arrays[:] = [a for a in package._arrays if id(a) not in self.arrays]
            self.owners.clear()
            self.arrays.clear()
            self.package = None


class _PackageDenseStorage:
    """Cold inventory of one loaded package's dense allocation roots."""

    def __init__(self, package, exclude_scopes=()):
        from ._dense_group import DenseSNodeGroup

        runtime = package.runtime
        with runtime._lock:
            package._check()
            runtime._check()
            self._package = package
            excluded = set()
            for scope in exclude_scopes:
                if not isinstance(scope, _PackageStorageScope):
                    raise TypeError("Expected a package storage scope")
                if scope.package is None:
                    continue  # close() has already retired all of its allocations.
                if scope.package is not package:
                    raise ValueError("Storage scope belongs to another package")
                excluded.update(scope.arrays)
            # Keep actual objects alive for unambiguous identity in subsequent
            # comparisons. A FieldTree can retire its root before package close.
            self._roots = tuple(
                value for value in package._arrays
                if isinstance(value, DenseSNodeGroup) and value._memory._handle is not None and id(value) not in excluded
            )
            self._groups = tuple(sorted(
                (id(group), len(group.layout["nodes"]), group.nbytes) for group in self._roots
            ))
            self._epoch = runtime._binding_epoch

    @property
    def runtime_identity(self):
        return id(self._package.runtime)

    @property
    def package_identity(self):
        return id(self._package)

    @property
    def groups(self):
        """Root object identity, native layout node count and root bytes."""
        return self._groups

    def check_active(self):
        """Validate the captured roots without traversing storage on each replay."""
        self._package._check()
        runtime = self._package.runtime
        runtime._check()
        if self._epoch != runtime._binding_epoch:
            # Retiring an unrelated array or another package is harmless.
            with runtime._lock:
                for group in self._roots:
                    group._memory._check()
                self._epoch = runtime._binding_epoch


@dataclass(frozen=True)
class _ProducerType:
    name: str

    def __call__(self, *args, **kwargs):
        raise RuntimeError(
            f"{self.name} is a producer-only API; build from numerical source before installing the package. "
            "Use retained Graph recordings with loaded entries for runtime scheduling."
        )

    def from_owner(self, *args, **kwargs):
        return self(*args, **kwargs)


class _ElementType:
    def __init__(self, package, spec):
        self.package, self.spec = package, spec
        if spec["kind"] == "struct":
            self._members = {
                name: member["dtype"] if member["kind"] == "scalar" else _ElementType(package, member)
                for name, member in spec["members"].items()
            }

    @property
    def members(self):
        if self.spec["kind"] != "struct":
            raise AttributeError("members")
        return self._members

    def __call__(self, *args, **kwargs):
        from ._package_values import HostTensor, typed_tensor

        if self.spec["kind"] == "struct":
            result = {}
            for index, (name, member) in enumerate(self.spec["members"].items()):
                value = args[index] if index < len(args) else kwargs.get(name, 0)
                if member["kind"] != "scalar" and not isinstance(value, (dict, list, tuple, HostTensor)):
                    value = _ElementType(self.package, member)(value)
                result[name] = value
            return result
        shape = self.spec["element_shape"]
        if kwargs:
            raise TypeError("Host tensor values require positional components")
        return typed_tensor(shape, self.spec["dtype"], args)


class _ModuleBinding:
    def __init__(self, package):
        from ._package_graph import Arg, ArgKind, GraphBuilder
        from ._package_algorithms import Algorithms
        from ._package_ray import RayAPI
        from ._package_graphics import GraphicsAPI
        from ._package_texture import Texture, SamplerConfig
        from ._c_api import AotError

        self.package = package
        self.target = _BACKENDS[package.runtime.arch]
        self.importlib = _Importlib(self)

        class PackageGraphBuilder(GraphBuilder):
            def __init__(self):
                super().__init__(package)

            @classmethod
            def for_owners(cls, *owners):
                from ._package_graph import graph_builder_for_owners

                if owners and any(getattr(owner, "_forge_package_owner", None) is None for owner in owners):
                    raise ValueError("Package Graph owners must belong to a loaded package")
                return graph_builder_for_owners(owners, cls)

        scheduling = {}
        frontend = None
        if getattr(package.runtime, "_frontend_program", None) is not None:
            # Only a borrowed Program can share the frontend's window and
            # submission pacer. Numerical calls still use published entries.
            import taichi_forge as frontend
            from taichi_forge.graph import CompletionSet, SubmissionPacer, SubmissionTicket

            scheduling.update(CompletionSet=CompletionSet, SubmissionPacer=SubmissionPacer,
                              SubmissionTicket=SubmissionTicket)
        self.host = _HostAPI(
            ui=frontend.ui if frontend is not None else None,
            __version__=frontend.__version__ if frontend is not None else "unknown",
            package_storage_scope=package.storage_scope,
            ndarray=self.ndarray,
            dense_storage_snapshot=package.dense_storage_snapshot,
            sync=package.runtime.wait,
            algorithms=Algorithms(package),
            hardware=_HostAPI(ray=RayAPI(package), graphics=GraphicsAPI(package),
                              sampling=SimpleNamespace(SamplerConfig=SamplerConfig)),
            Texture=functools.partial(Texture, package),
            Format=SimpleNamespace(**package._rw_texture_formats),
            TaichiRuntimeError=AotError,
            graph=SimpleNamespace(
                Arg=Arg,
                ArgKind=ArgKind,
                GraphBuilder=PackageGraphBuilder,
                structured_control_capabilities=self.control_capabilities,
                **scheduling,
            ),
            cpu=_BACKENDS["arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"],
            **_BACKENDS,
            **{dtype: dtype for dtype in _DTYPES},
        )

    def runtime_fault(self):
        self.package._check()
        return self.package.runtime.fault_snapshot()

    def written_resources(self, owner, record):
        from ._package_graph import GraphBuilder

        self.package._check()
        if (
            getattr(owner, "_forge_package_owner", None) is not self.package
            or getattr(record, "__self__", None) is not owner
        ):
            raise ValueError("Write inspection requires the package owner's bound recording method")
        builder = GraphBuilder(self.package)
        record(builder)
        return builder.compile().written_resources()

    @staticmethod
    def numpy_type(dtype):
        from ._package_values import _numpy_dtype
        import numpy as np

        return np.dtype(_numpy_dtype(dtype)).type

    def control_capabilities(self):
        from ._package_graph import (
            _VULKAN_COMPACT_CHUNK_LIMIT,
            _VULKAN_COMPACT_MAX_CHUNKS,
            _VULKAN_COMPACT_MAX_ITERATIONS,
            _VULKAN_COMPACT_PACKET_LIMIT,
            _VULKAN_MAX_ENCODED_DISPATCHES,
        )

        self.package._check()
        modes = self.package.runtime.execution_control_capabilities()
        native = "cuda_conditional_while" in modes
        masked = "vulkan_masked_while" in modes
        device = native or masked
        return dict(
            schema_version=1,
            backend=self.package.runtime.arch,
            scope="definition_package_flat_kernel_while",
            nested_structured_control=False,
            max_structured_depth=1,
            portable={"while": "cpu_exact_host_loop" if "cpu_exact_while" in modes else "unavailable"},
            device_control={
                "if": native,
                "exact_conditional_graph": native,
                "while": device,
                "exact_dynamic_termination": native,
                # A prepared sequence accepts multiple flat while regions.
                # Masked replay stops updating values, not command issue.
                "structured_submit": device,
                "runtime_path_qualified": device,
                "logical_termination_exact": device,
                "compound_structured_submit": device,
                "compound_terminal_observation": "submission_ticket" if device else "unavailable",
                "chunked_runtime_qualified": masked,
                "max_encoded_dispatches": _VULKAN_MAX_ENCODED_DISPATCHES if masked else 0,
                "compact_packet_limit": _VULKAN_COMPACT_PACKET_LIMIT if masked else 0,
                "compound_max_chunks_per_region": _VULKAN_COMPACT_MAX_CHUNKS if masked else 0,
                "compound_max_iterations_per_region": _VULKAN_COMPACT_MAX_ITERATIONS if masked else 0,
                "compound_chunk_size_limit": _VULKAN_COMPACT_CHUNK_LIMIT if masked else 0,
                "compound_first_chunk_strategies": ("compact",) if masked else (),
                "compound_tail_strategy": "compact" if masked else "none",
                "device_controlled_masking": masked,
                "parallel_indirect_dispatch": masked,
                "single_compact_packet_limit": (
                    256 if "vulkan_single_compact_256" in modes else 64 if masked else 0
                ),
                "chunk_iteration_limit": _VULKAN_COMPACT_CHUNK_LIMIT if masked else 0,
                "stops_command_issue_after_exit": native,
                "per_iteration_host_observation": not device,
            },
        )

    def _register_array(self, value):
        self.package._arrays.append(value)
        scope = _storage_scope.get()
        if scope is not None and scope.package is self.package:
            scope.arrays[id(value)] = value

    def ndarray(self, dtype, shape, *, zero_fill=False):
        self.package._check()
        if not isinstance(zero_fill, bool):
            raise TypeError("zero_fill must be a bool")
        element_shape = ()
        if isinstance(dtype, _ElementType):
            if dtype.package is not self.package:
                raise ValueError("Element type belongs to another loaded package")
            if dtype.spec["kind"] == "struct":
                dtype = self.package._module.ndarray_layout(dtype.spec["layout"])
            else:
                element_shape, dtype = dtype.spec["element_shape"], dtype.spec["dtype"]
        # Match Program ndarray usage for zero-copy Vulkan draw bindings.
        usage = ("storage", "uniform", "vertex", "index", "indirect") if self.package.runtime.arch == "vulkan" else ("storage",)
        value = self.package.runtime.ndarray(dtype, shape, element_shape=element_shape, usage=usage)
        self._register_array(value)
        construction = _construction.get()
        if construction is not None and construction[0] is self.package:
            construction[1].append(value)
        # Match scoped allocations: LLVM already clears fresh storage.
        # Vulkan scratch (including inactive output planes) needs no transfer.
        if zero_fill and self.package.runtime.arch == "vulkan":
            value.write(bytes(value.nbytes))
        return value

    def arch(self, name):
        return _BACKENDS[name]

    def scoped_array(self, owner, name, dtype, shape):
        from ._package_values import owner_type

        self.package._check()
        construction = _construction.get()
        if construction is None or construction[0] is not self.package or construction[2] is not owner:
            raise ValueError("Scoped array allocation requires its managed construction")
        member = self.package._manifest["owners"][owner_type(owner)][name]
        if member.get("kind") != "ndarray" or "array_extents" not in member:
            raise ValueError("Scoped array requires its declared allocation")
        if any(dimension_value(owner, flag) is not expected for flag, expected in member.get("conditions", {}).items()):
            raise ValueError("Scoped array allocation contradicts its declared presence")
        shape = shape if isinstance(shape, tuple) else (shape,)
        actual = tuple(
            self.extent(item.expression, owner) if isinstance(item, Extent) else operator.index(item) for item in shape
        )
        expected = tuple(self.extent(expression, owner) for expression in member["array_extents"])
        element = member["element"]
        if "dtype_policy" in member:
            policy = member["dtype_policy"]
            selected = path_value(owner, policy.get("condition_path", [policy["condition"]]))
            element = {**element, "dtype": policy["if_true" if selected else "if_false"]}
        if actual != expected or self.element_spec(dtype) != element:
            raise ValueError("Scoped array type or shape changed before allocation")
        return self.ndarray(dtype, actual, zero_fill=member["initialization"] == "zero")

    def tensor(self, values, dt=None):
        from ._package_values import HostTensor

        return HostTensor(values, dt)

    def producer_type(self, name):
        # Also serve Host code already published with producer_type("ti.ui.Window").
        if self.host.ui is not None and name in ("ti.ui.Window", "ti.ui.Gui", "ti.ui.Canvas"):
            return getattr(self.host.ui, name.rsplit(".", 1)[1])
        return _ProducerType(name)

    def resource_type(self, name):
        if name not in _RESOURCE_TYPES:
            raise ValueError(f"Unsupported Host resource type: {name}")
        return _RESOURCE_TYPES[name]

    def layout(self, name):
        return _LAYOUTS[name]

    def producer_allocation(self, operation, location):
        raise RuntimeError(
            f"ti.{operation} at {location} requires producer resource declaration lowering; "
            "this ordinary Host path has no exported allocation contract. "
            "This operation did not allocate device resources; private JIT is unavailable."
        )

    @property
    def program(self):
        self.package._check()
        return self.package.runtime

    def vector_type(self, n, dtype):
        return self.matrix_type(n, None, dtype)

    def struct_type(self, **members):
        self.package._check()
        return self.type(
            dict(kind="struct", members={name: self.element_spec(value) for name, value in members.items()})
        )

    def element_spec(self, value):
        if isinstance(value, _ElementType) and value.package is self.package:
            return value.spec
        if type(value) is str and value in _DTYPES:
            return dict(kind="scalar", dtype=value, element_shape=[])
        if type(value) is dict:
            return dict(kind="struct", members={name: self.element_spec(member) for name, member in value.items()})
        raise TypeError("Host element type must use this package's scalar/tensor/struct declarations")

    def matrix_type(self, n, m, dtype):
        dimensions = [operator.index(n)] + ([] if m is None else [operator.index(m)])
        if any(n <= 0 for n in dimensions) or dtype not in _DTYPES:
            raise ValueError("Host tensor type requires positive dimensions and a supported scalar dtype")
        return self.type(dict(kind="tensor", dtype=dtype, element_shape=dimensions))

    def check_target_branch(self, condition, expected, location):
        self.package._check()
        if bool(condition) != expected:
            raise ValueError(f"Host backend condition changed after export at {location}; layout selection rejected")

    def entry(self, symbol):
        return entry(self.package, symbol)

    def _native_storage(self, owner, group):
        from ._package_native_storage import NativeStorage

        state = getattr(owner, "_forge_package_native_storage", None)
        if state is None:
            state = owner._forge_package_native_storage = NativeStorage(self.package, owner)
            construction = _construction.get()
            if construction is not None:
                construction[3].callback(state.close)
        state.group(group)
        return state

    def native_storage_node(self, owner, group, attribute):
        from ._package_native_storage import StorageNode

        return StorageNode(self._native_storage(owner, group), group, attribute)

    def native_storage_field(self, owner, group, name):
        from ._package_native_storage import field

        return field(self._native_storage(owner, group), group, name)

    def ndarray_view(self, value):
        from ._runtime import NdArray

        value = self.package.runtime._adapt_package_array(value)
        if not isinstance(value, NdArray):
            raise TypeError("Package ndarray_view requires scalar or tensor dense storage")
        # Package Fields already expose their native affine array descriptor.
        # Reuse it; the ordinary call/Graph binding retains its existing lease.
        return value

    def closure_entry(self, identity, values, *, options=None):
        from ._package_closures import bind_closure

        return bind_closure(self.package, identity, values, options=options)

    def function_entry(self, identity):
        from ._package_closures import _FunctionEntry

        return _FunctionEntry(self.package, identity)

    def method_entry(self, identity):
        from ._package_closures import _MethodEntry

        return _MethodEntry(self.package, identity)

    def import_module(self, name):
        self.package._check()
        modules = self.package._manifest.get("application_modules")
        if modules is not None:
            if name not in modules:
                raise ImportError("Module is outside this definition package: " + name)
            return importlib.import_module(self.package._name + "." + name)
        root = self.package._manifest["module_root"]
        if name != root and not name.startswith(root + "."):
            raise ImportError("Module is outside this definition package: " + name)
        return importlib.import_module(self.package._name + name[len(root) :])

    def import_from(self, origin, name):
        module = self.import_module(origin)
        try:
            if not (self.package._public_hybrid_imports and name not in vars(module) and "__getattr__" in vars(module)):
                return getattr(module, name)
            # A projected Host method can import a lazy public export long
            # after its module was loaded. Use the same scope as public
            # attribute lookup, just for the duration of that lookup.
            from ..execution import _hybrid_public_import

            token = _hybrid_public_import.set(True)
            try:
                return getattr(module, name)
            finally:
                _hybrid_public_import.reset(token)
        except AttributeError:
            if not hasattr(module, "__path__"):
                raise ImportError(f"Cannot import {name} from {origin}") from None
        return self.import_module(origin + "." + name)

    def dynamic_import(self, name, package=None):
        self.package._check()
        resolved = importlib.util.resolve_name(name, package) if name.startswith(".") else name
        modules = self.package._manifest.get("application_modules")
        prefix = self.package._name + "."
        public = resolved[len(prefix):] if resolved.startswith(prefix) else resolved
        if (modules is not None and public not in modules
                and public.split(".")[0] in self.package._manifest["dependencies"]["local_roots"]):
            from ..execution import _hybrid_public_import

            if _hybrid_public_import.get():
                return importlib.import_module(public)
        if resolved == self.package._name or resolved.startswith(self.package._name + "."):
            return importlib.import_module(resolved)
        if modules is not None:
            if resolved in modules:
                return self.import_module(resolved)
            if resolved.split(".")[0] in self.package._manifest["dependencies"]["local_roots"]:
                raise ImportError("Dynamic local dependency was not exported: " + resolved)
        else:
            root = self.package._manifest["module_root"]
            if resolved == root or resolved.startswith(root + "."):
                return self.import_module(resolved)
        if resolved.split(".")[0] in ("taichi", "taichi_forge"):
            raise ImportError("Definition packages cannot dynamically import the numerical frontend")
        return importlib.import_module(resolved)

    def field(
        self,
        owner_key,
        name,
        dimensions,
        *,
        placement=None,
        dimension_aliases=(),
        declared_type=None,
        like_source=None,
        order=None,
    ):
        self.package._check()
        construction = _construction.get()
        if construction is None or construction[0] is not self.package:
            raise ValueError("Field allocation requires its managed constructor")
        _, allocated, owner, _ = construction
        owner_key = self.owner_contract(owner, owner_key)
        for alias, value, expression in dimension_aliases:
            actual = self.extent(value.expression, owner) if isinstance(value, Extent) else operator.index(value)
            if actual != self.extent(expression, owner):
                raise ValueError(f"Dimension alias {alias!r} changed before its Field allocation")
        member = self.package._manifest["owners"][owner_key][name]
        if "dtype_policy" in member:
            policy = member["dtype_policy"]
            enabled = path_value(owner, policy.get("condition_path", [policy["condition"]]))
            if type(enabled) is not bool:
                raise ValueError("Field dtype selection requires its declared boolean configuration")
            member = {**member, "element": {**member["element"], "dtype": policy["if_true" if enabled else "if_false"]}}
        if declared_type is not None:

            def structural(spec, model=False, order=None):
                if spec["kind"] == "struct":
                    return (
                        "struct",
                        tuple((key, structural(spec["members"][key], model)) for key in (order or spec["members"])),
                    )
                shape = tuple(dimensions[n] if model and isinstance(n, str) else n for n in spec["element_shape"])
                return spec["kind"], spec["dtype"], shape

            if structural(self.element_spec(declared_type)) != structural(
                member["element"], True, member.get("local_type_order")
            ):
                raise ValueError("Local element type changed before its Field allocation")
        group_key = member.get("field_group", owner_key)
        contract = self.package._manifest["field_groups"][group_key]
        declared_dimensions = set(contract["dimensions"])
        if (dimensions.keys() - declared_dimensions if contract.get("device_members")
                else dimensions.keys() != declared_dimensions):
            raise ValueError("Field group dimensions differ from its native schema")
        declared_members = contract["members"]
        from ._package_layout import layout_condition_paths, layout_selection, select_layout

        selection = layout_selection(contract, owner)
        if "order_policy" in member:
            policy = member["order_policy"]
            if order != policy["if_true" if selection[policy["condition"]] else "if_false"]:
                raise ValueError("Field order differs from its declared layout selection")
        selected = owner._forge_package_layouts.get(group_key)
        if selected is None:
            selected = (selection, select_layout(contract, selection))
            owner._forge_package_layouts[group_key] = selected
        elif selected[0] != selection:
            raise ValueError("Conditional layout configuration changed during construction")
        contract = selected[1]
        member_ids = member.get("member_ids", {name: name})
        if any(identity not in contract["members"] for identity in member_ids.values()):
            raise ValueError("Field allocation contradicts its declared static layout condition")
        dimensions = {key: value for key, value in dimensions.items() if key in contract["dimensions"]}
        if dimensions.keys() != set(contract["dimensions"]):
            raise ValueError("Field group dimensions differ from its native schema")
        shape = member["shape"]
        if "shape_policy" in member:
            policy = member["shape_policy"]
            shape = policy["if_true" if selection[policy["condition"]] else "if_false"]
        expected_shape = tuple(dimensions[n] if isinstance(n, str) else n for n in shape)
        if "like_source_path" in member:
            if path_value(owner, member["like_source_path"]) is not like_source:
                raise ValueError(
                    "field_like source differs from its declared allocation"
                )

            def check_source(source, element):
                if element["kind"] == "struct":
                    if not isinstance(source, StructField) or set(
                        source.field_dict
                    ) != set(element["members"]):
                        raise ValueError(
                            "field_like source members differ from their declared type"
                        )
                    for key, part in element["members"].items():
                        check_source(getattr(source, key), part)
                elif (
                    getattr(source, "_forge_package_field_source", None) is None
                    or tuple(source.shape) != expected_shape
                    or source.dtype != element["dtype"]
                    or tuple(source.element_shape)
                    != tuple(
                        dimensions[n] if isinstance(n, str) else n
                        for n in element["element_shape"]
                    )
                ):
                    raise ValueError(
                        "field_like source differs from its declared type or dimensions"
                    )
                else:
                    source._descriptor(self.package.runtime)

            check_source(like_source, member["element"])
        if placement is not None and tuple(placement) != expected_shape:
            raise ValueError(
                "Declared Dense placement changed before its Field allocation"
            )
        previous = owner._forge_package_field_groups.get(group_key)
        if previous is None:
            for _, bindings in owner._forge_package_field_groups.values():
                if any(bindings[key] != dimensions[key] for key in bindings.keys() & dimensions.keys()):
                    raise ValueError("Shared dimension changed between resource groups")
            group = self.package.runtime.dense_snode_group(contract["schema"], dimensions)
            self._register_array(group)
            allocated.append(group)
            owner._forge_package_field_groups[group_key] = (group, dict(dimensions))
            for key, value in dimensions.items():
                setattr(owner, key, value)
        else:
            group, original = previous
            if original != dimensions:
                raise ValueError("Field group dimensions changed during construction")
        values = {}
        for attribute, identity in member_ids.items():
            element = member["element"]["members"][attribute] if member.get("struct_field") else member["element"]
            selector = contract["members"][identity]
            element_shape = tuple(dimensions[n] if isinstance(n, str) else n for n in element["element_shape"])
            if selector[0] == "schema_nodes":
                value = group.schema_member(selector[1], element["dtype"], element_shape=element_shape)
                if element.get("model_tensor"):
                    scalar = group.schema_member(
                        selector[1], element["dtype"], element_shape=element_shape, scalar_axes=True
                    )
                    value._forge_package_model_scalar_view = scalar
                    self._register_array(scalar)
                    allocated.append(scalar)
            else:
                if element.get("model_tensor"):
                    raise ValueError("Model tensor Field requires its native recipe member")
                value = group.member(selector, element["dtype"], element_shape=element_shape)
            value._forge_package_field_source = (owner, (name, attribute) if member.get("struct_field") else (name,))
            if element_shape:
                value.n, value.m, value.ndim = (
                    element_shape[0],
                    element_shape[1] if len(element_shape) == 2 else 1,
                    len(element_shape),
                )
            self._register_array(value)
            allocated.append(value)
            values[attribute] = value
        condition_paths = {name: tuple(path) for name, path in layout_condition_paths(contract).items()}
        member_selection = {condition_paths.get(name, name): value for name, value in selection.items()}
        for attribute in declared_members:
            owner._forge_package_member_layouts[attribute] = member_selection
        if member.get("struct_field"):
            result = StructField(values)
            result._forge_package_field_source = (owner, (name,))
            return result
        return values[name]

    def owner_reference(self, owner_key, scope, name, value):
        self.package._check()
        construction = _construction.get()
        if (
            not isinstance(scope, _ResourceScope)
            or scope._parent is not None
            or getattr(scope._root, "_forge_package_owner", None) is not self.package
        ):
            raise ValueError("Owner input requires its managed owner scope")
        owner_key = self.owner_contract(scope._root, owner_key)
        declaration = self.package._manifest["owners"][owner_key].get(name, {})
        if declaration.get("kind") != "owner_input":
            raise ValueError("Owner input differs from its declared reference")
        if declaration.get("binding_phase") != "preparation" and (
                construction is None or construction[0] is not self.package
                or construction[2] is not scope._root):
            raise ValueError("Owner input requires its managed constructor scope")
        from ._package_values import check_owner_bindings, owner_type, path_value

        # Validate before publication so a rejected rebind cannot replace a
        # valid instance's reference. Pending calls retain their own leases.
        expected = declaration["owner_type"]
        guards = declaration.get("prepared_type_guards", {})
        actual = owner_type(value)
        if (getattr(value, "_forge_package_owner", None) is not self.package
                or actual != expected and actual not in guards
                or "reference_path" in declaration
                and value is not path_value(scope._root, declaration["reference_path"])):
            raise ValueError("Owner input differs from its declared source type or identity")

        setattr(scope._root, name, value)
        for kind, flag in guards.items():
            setattr(scope._root, flag, actual == kind)
        check_owner_bindings(
            scope._root,
            (
                dict(
                    path=[name],
                    owner_type=actual,
                    **({"reference_path": declaration["reference_path"]} if "reference_path" in declaration else {}),
                ),
            ),
        )

    def check_alias_mapping(self, actual, expected):
        from types import MappingProxyType

        self.package._check()
        if type(actual) is not MappingProxyType or tuple(actual.items()) != expected:
            raise ValueError("Alias mapping differs from its declared definition")

    def borrow(
        self,
        owner_key,
        scope,
        name,
        field,
        *,
        dimensions=None,
        source_scope=False,
        external=False,
        dtype=None,
        shape=None,
        optional=False,
    ):
        self.package._check()
        construction = _construction.get()
        if dtype is not None or shape is not None:
            from ._package_values import check_external_resource
            from .._dimensions import freeze_extent

            if (
                not isinstance(scope, _ResourceScope)
                or getattr(scope._root, "_forge_package_owner", None) is not self.package
                or external is not True
                or source_scope is not False
                or dimensions is not None
                or type(optional) is not bool
            ):
                raise ValueError("Typed external resource requires its managed package scope")
            owner_key = self.owner_contract(scope._root, owner_key)
            contract = self.package._manifest["owners"][owner_key].get(scope._identity(name), {})
            for flag, expected in contract.get("conditions", {}).items():
                guard = self.package._manifest["owners"][owner_key][flag]
                selected = path_value(scope._root, guard.get("path", (flag,)))
                if type(selected) is not bool or selected is not expected:
                    raise ValueError("External resource binding contradicts its declared presence")
            if contract.get("dtype_policy"):
                policy = contract["dtype_policy"]
                guard = self.package._manifest["owners"][owner_key][policy["condition"]]
                selected = path_value(scope._root, guard.get("path", (policy["condition"],)))
                if type(selected) is not bool:
                    raise ValueError("External dtype selection requires a boolean configuration")
                contract = {**contract, "element": {
                    **contract["element"], "dtype": policy["if_true" if selected else "if_false"]}}
            if contract.get("shape_policy"):
                policy = contract["shape_policy"]
                guard = self.package._manifest["owners"][owner_key][policy["condition"]]
                selected = path_value(scope._root, guard.get("path", (policy["condition"],)))
                if type(selected) is not bool:
                    raise ValueError("External shape selection requires a boolean configuration")
                contract = {**contract, "shape_expressions": policy["if_true" if selected else "if_false"]}
            if not (construction is not None and construction[0] is self.package and construction[2] is scope._root):
                if contract.get("binding_phase") != "preparation":
                    raise ValueError("External resource binding requires its declared preparation phase")
            actual_type = (
                dtype.spec if isinstance(dtype, _ElementType) else dict(kind="scalar", dtype=dtype, element_shape=[])
            )
            shape = shape if isinstance(shape, tuple) else (shape,)
            expressions = tuple(
                axis.expression if isinstance(axis, Extent) else ("const", operator.index(axis)) for axis in shape
            )
            if (
                not contract.get("external")
                or optional != contract.get("optional_input", False)
                or actual_type != contract.get("element")
                or expressions != tuple(freeze_extent(axis) for axis in contract.get("shape_expressions", ()))
            ):
                raise ValueError("External resource type or shape expression differs from its declaration")
            if field is not None or not optional:
                check_external_resource(scope._root, contract, field)
            if scope._parent is not None:
                if getattr(scope._owner, name) is not field:
                    raise ValueError("A borrowed record must retain its existing member")
            else:
                setattr(scope._owner, name, field)
            if optional:
                setattr(scope._root, contract["input_presence_attribute"], field is not None)
            return field
        if optional is not False:
            raise ValueError("Optional borrow requires an explicit external type and shape")
        if (
            not isinstance(scope, _ResourceScope)
            or getattr(scope._root, "_forge_package_owner", None) is not self.package
            or source_scope is not True
            or external is not False
        ):
            raise ValueError("Borrowed Field requires its managed source-scope construction")
        owner_key = self.owner_contract(scope._root, owner_key)
        contract = self.package._manifest["owners"][owner_key].get(scope._identity(name), {})
        declared_source = tuple(contract.get("source_path", ()))
        if contract.get("source_policy"):
            policy = contract["source_policy"]
            guard = self.package._manifest["owners"][owner_key][policy["condition"]]
            selected = path_value(scope._root, guard.get("path", (policy["condition"],)))
            if type(selected) is not bool:
                raise ValueError("Borrow source selection requires a boolean configuration")
            contract = {**contract, "source_path": policy["if_true" if selected else "if_false"]}
            if "presence" in policy:
                contract["source_presence"] = policy["presence"]["if_true" if selected else "if_false"]
        if (
            not (construction is not None and construction[0] is self.package and construction[2] is scope._root)
            and contract.get("binding_phase") != "preparation"
        ):
            raise ValueError("Borrowed Field requires its managed source-scope construction")
        if scope._parent is not None and getattr(scope._owner, name, None) is not field:
            raise ValueError("Borrowed record member differs from its declared allocation")
        if contract.get("optional_input") and field is None:
            setattr(scope._root, contract["source_path"][0], None)
            if scope._parent is None:
                setattr(scope._owner, name, None)
            if contract.get("input_presence_attribute"):
                setattr(scope._root, contract["input_presence_attribute"], False)
            return None
        source_binding = None
        if "input_parameter" in contract or "input_method" in contract:
            from ._package_values import owner_type

            source = getattr(field, "_forge_package_field_source", None)
            if source is None or tuple(contract["source_member"]) != source[1]:
                raise ValueError("Borrowed input differs from its declared allocation member")
            if (
                getattr(source[0], "_forge_package_owner", None) is not self.package
                or owner_type(source[0]) != contract["source_type"]
            ):
                raise ValueError("Declared child owner differs from its package definition")
            source_binding = (contract["source_path"][0], source[0])

        def binding_value(path):
            if source_binding is not None and path and path[0] == source_binding[0]:
                return path_value(source_binding[1], path[1:])
            return path_value(scope._root, path)

        if contract.get("kind") != "borrowed_field" or binding_value(contract["source_path"]) is not field:
            raise ValueError("Borrowed Field differs from its declared allocation")
        for predicate in contract.get("source_presence", ()):
            actual = binding_value(predicate["path"])
            if predicate.get("record"):
                actual = actual is not None
            if actual is not predicate["expected"]:
                raise ValueError("Borrowed input source allocation presence changed")
        from .._dimensions import freeze_extent, check_constraints

        dimensions = {} if dimensions is None else dimensions
        if not isinstance(dimensions, dict) or dimensions.keys() != contract["dimensions"].keys():
            raise ValueError("Borrowed dimensions differ from their source declaration")
        for key, value in dimensions.items():
            if not isinstance(value, Extent) or value.expression != freeze_extent(contract["dimensions"][key]):
                raise ValueError("Borrowed target relation differs from its declared expression")
        # The declaration stores the first alternative's dimension paths.
        # Resolve only its source extents against the selected allocation.
        # The target expressions still belong to the borrowing scope.
        def borrow_dimension(key):
            path = contract.get("dimension_paths", {}).get(key)
            if path is None:
                return dimension_value(scope._root, key)
            if (contract.get("source_policy") and tuple(contract["source_path"]) != declared_source
                    and len(path) > 1 and path[-1] in contract["dimensions"]
                    and tuple(path[:-1]) in (declared_source[:-1], declared_source[:-2])):
                allocation = getattr(field, "_forge_package_field_source", None)
                if allocation is None:
                    raise ValueError("Selected borrowed Field has no declared allocation")
                return dimension_value(allocation[0], path[-1])
            return binding_value(path)

        check_constraints(
            {key: value["spec"] for key, value in contract.get("constraints", {}).items()},
            borrow_dimension,
        )
        if source_binding is not None:
            setattr(scope._root, source_binding[0], source_binding[1])
        if contract.get("input_presence_attribute"):
            setattr(scope._root, contract["input_presence_attribute"], True)
        if scope._parent is None:
            setattr(scope._owner, name, field)
        return field

    def placement(self, owner, shape):
        shape = shape if isinstance(shape, tuple) else (shape,)
        dimensions = tuple(
            (
                evaluate_extent(n.expression, lambda key: dimension_value(owner, key))
                if isinstance(n, Extent)
                else operator.index(n)
            )
            for n in shape
        )
        if any(not 0 < n <= 2**31 - 1 for n in dimensions):
            raise ValueError("Declared Dense placement extents must be positive i32 values")
        return dimensions

    def group_builder(self, owner, owner_key, group):
        self.package._check()
        if getattr(owner, "_forge_package_owner", None) is not self.package:
            raise ValueError("Resource builder belongs to another loaded package")
        return _GroupBuilder(owner, self.owner_contract(owner, owner_key) + ":" + group)

    def owner_contract(self, owner, key):
        from ._package_values import owner_type

        for phase in ("preparation_owners", "construction_owners"):
            if key in self.package._manifest.get(phase, {}):
                selected = owner_type(owner)
                if selected not in self.package._manifest[phase][key]:
                    raise ValueError("Inherited resource method has no declared receiver contract")
                return selected
        if key in self.package._manifest.get("input_families", {}):
            selected = owner_type(owner)
            if not any(item["owner"] == selected for item in self.package._manifest["input_families"][key]):
                raise ValueError("Typed owner has no selected resource contract")
            return selected
        return key

    def has_contract(self, owner, key):
        from ._package_values import owner_type

        return owner_type(owner) == key

    def context_builder(self, owner, key):
        self.package._check()
        identity, separator, group = key.partition(":")
        key = self.owner_contract(owner, identity) + separator + group
        construction = _construction.get()
        if (
            getattr(owner, "_forge_package_owner", None) is not self.package
            or key not in self.package._manifest["field_groups"]
            or construction is None
            or construction[0] is not self.package
            or construction[2] is not owner
        ):
            raise ValueError("Context builder requires its declared owner and resource group")
        return _GroupBuilder(owner, key, allow_empty=True)

    def context_function(self, module, name):
        self.package._check()
        spec = self.package._manifest.get("host_contexts", {}).get(module)
        if spec is None or name not in spec["definitions"]:
            raise ValueError("Unknown retained Host context definition")
        module = (
            self.import_module(spec["module"])
            if spec.get("application_module")
            else importlib.import_module(self.package._name + "." + spec["module"])
        )
        return getattr(module, name)

    def resource_context(self, module, name, *args, **kwargs):
        owner = kwargs.pop("_forge_package_owner", None)
        if owner is not None:
            return self._preparation_context(owner, module, name, args, kwargs)
        return self.context_function(module, name)(*args, **kwargs)

    @contextmanager
    def _preparation_context(self, owner, module, name, args, kwargs):
        """Give an ordinary late Host context a fresh instance-owned group.

        Earlier prepared calls keep their existing resource leases. No code
        object or module-wide binding is changed, and the original generator
        continues to own its finalizers and bookkeeping.
        """
        self.package._check()
        key = kwargs.get("_forge_package_group", "")
        identity, separator, group = key.partition(":")
        key = self.owner_contract(owner, identity) + separator + group
        if (
            getattr(owner, "_forge_package_owner", None) is not self.package
            or key not in self.package._manifest["field_groups"]
        ):
            raise ValueError("Preparation requires its declared owner and resource group")
        if key in getattr(owner, "_forge_package_preparing", ()):
            raise ValueError("A resource group is already being prepared on this instance")
        for batch in reversed(_preparation_batches.get()):
            if batch["owner"] is owner and key in batch["keys"]:
                if not batch["started"]:
                    batch["started"] = True
                    batch["stack"].enter_context(self._preparation_storage(owner, batch["keys"], retire_missing=True))
                break
        active = getattr(owner, "_forge_package_preparing", None)
        if active is None:
            owner._forge_package_preparing = active = set()
        active.add(key)
        try:
            with self._preparation_storage(owner, (key,)):
                with self.context_function(module, name)(*args, **kwargs) as scope:
                    yield scope
        finally:
            active.remove(key)

    @contextmanager
    def preparation_children(self, owner, names):
        """Keep unpublished child allocations inside their Host preparation."""
        missing = object()
        saved = {name: getattr(owner, name, missing) for name in names}
        previous = _construction.get()
        allocated = []
        rollback = ExitStack()
        token = _construction.set((self.package, allocated, owner, rollback))
        try:
            yield
        except BaseException:
            rollback.close()
            for value in reversed(allocated):
                value.close()
                self.package._arrays.remove(value)
            for name, value in saved.items():
                if value is missing:
                    owner.__dict__.pop(name, None)
                else:
                    setattr(owner, name, value)
            raise
        else:
            if previous is not None and previous[0] is self.package:
                previous[1].extend(allocated)
                previous[3].callback(rollback.pop_all().close)
            else:
                rollback.pop_all()
        finally:
            _construction.reset(token)

    @contextmanager
    def preparation_groups(self, owner, keys):
        """Replace one method's declared groups together; old calls retain leases."""
        self.package._check()
        resolved = []
        for key in keys:
            identity, separator, group = key.partition(":")
            resolved.append(self.owner_contract(owner, identity) + separator + group)
        keys = tuple(resolved)
        if (
            getattr(owner, "_forge_package_owner", None) is not self.package
            or not keys
            or len(set(keys)) != len(keys)
            or any(key not in self.package._manifest["field_groups"] for key in keys)
        ):
            raise ValueError("Preparation requires its declared resource groups")
        active = getattr(owner, "_forge_package_preparation_methods", None)
        if active is None:
            owner._forge_package_preparation_methods = active = set()
        if any(set(keys) & set(previous) for previous in active):
            raise ValueError("A resource group is already being prepared on this instance")
        active.add(keys)
        try:
            # An ordinary Host cache/early-return before allocation must not
            # detach any existing state. Start the group transaction only when
            # the first original allocation context is actually entered.
            with ExitStack() as stack:
                batch = dict(owner=owner, keys=keys, stack=stack, started=False, records=set())
                token = _preparation_batches.set((*_preparation_batches.get(), batch))
                try:
                    yield
                    if not batch["started"] and batch["records"]:
                        # A successful explicit None binding can retire its
                        # whole optional group without entering an allocation
                        # context. An early return before binding does nothing.
                        schema = self.package._manifest["owners"][keys[0].partition(":")[0]]
                        inactive = []
                        for key in keys:
                            members = [item for item in schema.values() if item.get("field_group") == key]
                            if members and all(
                                item.get("dynamic_input_storage")
                                and item["input_record"] in batch["records"]
                                and path_value(owner, schema[item["input_record"]].get("path", (item["input_record"],)))
                                is None
                                for item in members
                            ):
                                inactive.append(key)
                        if inactive:
                            with self._preparation_storage(owner, inactive, retire_missing=True):
                                pass
                finally:
                    _preparation_batches.reset(token)
        finally:
            active.remove(keys)

    @contextmanager
    def _preparation_storage(self, owner, keys, *, retire_missing=False):
        members = {
            attribute
            for key in keys
            for attribute, item in self.package._manifest["owners"][key.partition(":")[0]].items()
            if item.get("field_group") == key
        }
        missing = object()
        values = {attribute: getattr(owner, attribute, missing) for attribute in members}
        previous = _construction.get()
        allocated = []
        rollback = ExitStack()
        token = _construction.set((self.package, allocated, owner, rollback))
        maps = (owner._forge_package_field_groups, owner._forge_package_layouts)
        saved = [{key: mapping.pop(key, missing) for key in keys} for mapping in maps]
        selections = {attribute: owner._forge_package_member_layouts.pop(attribute, missing) for attribute in members}
        try:
            yield
        except BaseException:
            rollback.close()
            for value in reversed(allocated):
                value.close()
                self.package._arrays.remove(value)
            for mapping, saved_values in zip(maps, saved):
                for key, value in saved_values.items():
                    mapping.pop(key, None)
                    if value is not missing:
                        mapping[key] = value
            for attribute, value in values.items():
                if value is missing:
                    owner.__dict__.pop(attribute, None)
                else:
                    setattr(owner, attribute, value)
                owner._forge_package_member_layouts.pop(attribute, None)
                if selections[attribute] is not missing:
                    owner._forge_package_member_layouts[attribute] = selections[attribute]
            raise
        else:
            if retire_missing:
                for attribute, value in values.items():
                    if (
                        attribute not in owner._forge_package_member_layouts
                        and getattr(owner, attribute, missing) is value
                    ):
                        owner.__dict__.pop(attribute, None)
            if previous is not None and previous[0] is self.package:
                previous[1].extend(allocated)
                previous[3].callback(rollback.pop_all().close)
            else:
                rollback.pop_all()
        finally:
            _construction.reset(token)

    def type(self, spec):
        if spec["kind"] == "ndarray_annotation":
            element = spec["element"]
            dtype = element["dtype"] if element["kind"] == "scalar" else self.type(element)
            return _NdarrayAnnotation(dtype, spec["ndim"], spec["needs_grad"], spec["boundary"])
        return _ElementType(self.package, spec)

    def extent(self, expression, owner):
        return evaluate_extent(expression, lambda key: dimension_value(owner, key))

    def resource_scope(self, owner):
        self.package._check()
        if getattr(owner, "_forge_package_owner", None) is not self.package:
            raise ValueError("Resource scope belongs to another loaded package")
        return _ResourceScope(owner)

    @staticmethod
    def host_reference(owner, name, value, *, optional=False, record=False):
        # Only producer-proven Host compositions use this projection. Keep
        # their explicit non-null contract without fixing a child's code family.
        if value is None and not optional:
            if record:
                raise ValueError("A required resource record cannot be None")
            raise TypeError("An owner reference requires a non-null owner unless optional=True")
        setattr(owner, name, value)

    def child_scope(self, parent, name, owner):
        from ._package_values import owner_type, selected_owner_declaration

        scope = self.resource_scope(owner)
        self.resource_scope(parent)
        if owner is parent or type(name) is not str or not name.isidentifier():
            raise ValueError("A child resource scope requires a distinct owner and a name")
        declaration = self.package._manifest["owners"][owner_type(parent)].get(name, {})
        declaration = selected_owner_declaration(parent, declaration)
        if declaration.get("kind") != "owner" or declaration.get("owner_type") != owner_type(owner):
            raise ValueError("Child registration differs from the parent's declared owner contract")
        previous = getattr(parent, name, None)
        if previous is not None and previous is not owner:
            raise ValueError("An existing child resource owner cannot be replaced")
        setattr(parent, name, owner)
        # The child owns a separate allocation namespace. A record scope would
        # instead root every dimension and allocation at the parent.
        return scope

    def declare_value(self, owner, name, spec, path=None):
        self.package._check()
        if getattr(owner, "_forge_package_owner", None) is not self.package:
            raise ValueError("Value declaration belongs to another loaded package")
        # Match ResourceScope.value's presence/type-role check. Packing and
        # per-call ABI validation remain in the native Kernel API.
        path_value(owner, path or (name,))
        if spec["kind"] not in ("scalar", "tensor"):
            raise ValueError("Runtime value requires a scalar/vector/matrix type")

    def declare_constant(self, owner, name):
        from ._package_values import check_constant

        self.package._check()
        if getattr(owner, "_forge_package_owner", None) is not self.package:
            raise ValueError("Constant declaration belongs to another loaded package")
        from ._package_values import owner_type

        key = owner_type(owner)
        declaration = self.package._manifest["owners"][key][name]
        if declaration["kind"] != "constant":
            raise ValueError("Missing definition constant contract")
        check_constant(owner, (name,), declaration["value"])

    def managed_class(self, cls):
        return managed_class(self.package, cls)

    def unbound_entry(self, definition):
        return _UnboundEntry(definition)


class _GroupBuilder:
    def __init__(self, owner, key, *, allow_empty=False):
        self.owner, self.key, self.finalized = owner, key, False
        self.allow_empty = allow_empty

    def finalize(self):
        if self.finalized:
            raise RuntimeError("FieldsBuilder already finalized")
        allocation = self.owner._forge_package_field_groups.get(self.key)
        if allocation is None and not self.allow_empty:
            raise ValueError("Declared group finalized without its resource allocation")
        self.finalized = True
        return _FieldTree(allocation[0] if allocation is not None else None)


@dataclass(frozen=True)
class _FieldTree:
    group: object

    def destroy(self):
        # The existing native family retirement revokes all member views.
        if self.group is not None:
            self.group.close()


class _ResourceScope:
    """Forward original Host attributes and reuse the shared dimension algebra."""

    def __init__(self, owner, *, parent=None, path=()):
        object.__setattr__(self, "_owner", owner)
        object.__setattr__(self, "_parent", parent)
        object.__setattr__(self, "_path", path)
        object.__setattr__(self, "_root", parent._root if parent is not None else owner)
        if parent is None and not hasattr(owner, "_forge_package_dimension_paths"):
            owner._forge_package_dimension_paths = {}

    def _identity(self, name):
        path = (*self._path, name)
        identity = name if len(path) == 1 else "__record_" + "_".join(f"{len(part)}_{part}" for part in path)
        self._root._forge_package_dimension_paths[identity] = path
        return identity

    def __getattr__(self, name):
        return getattr(self._owner, name)

    @property
    def _forge_package_contract(self):
        # The fallback contract lives on the wrapped class, not the scope type.
        from ._package_values import owner_type

        return owner_type(self._owner)

    def __setattr__(self, name, value):
        if self._parent is not None:
            raise TypeError("A resource record describes existing members and is read-only")
        setattr(self._owner, name, value)

    def static(self, name, *, choices, kernel_only=False):
        if type(name) is not str or not name.isidentifier() or type(kernel_only) is not bool:
            raise ValueError("Invalid static resource declaration")
        keys = tuple(static_key(value) for value in choices)
        if not keys or len(set(keys)) != len(keys) or static_key(getattr(self._owner, name)) not in keys:
            raise ValueError(f"Static configuration {name!r} is outside its declared domain")
        self._identity(name)

    def static_dtype(self, name, *, choices, kernel_only=False):
        # Host projection exposes primitive DSL types as canonical ABI names.
        # Keep those names usable by Field allocation; type specialization is
        # distinguished from string configuration at entry selection below.
        choices = tuple(choices)
        if any(type(value) is not str or value not in _DTYPES for value in choices):
            raise ValueError("static_dtype choices must be primitive DSL types")
        self.static(name, choices=choices, kernel_only=kernel_only)

    def dim(self, name, *, affects_plan=False):
        if type(affects_plan) is not bool:
            raise TypeError("Dimension affects_plan requires a bool")
        if not isinstance(name, str) or not name.isidentifier():
            raise ValueError("A dimension requires an explicit owner attribute name")
        value = operator.index(getattr(self._owner, name))
        if not 0 <= value <= 2**31 - 1:
            raise ValueError(f"Dimension {name!r} is outside the i32 count range")
        return Extent(("dim", self._identity(name)))

    def parent_dim(self, name):
        if self._parent is None:
            raise ValueError("parent_dim requires a declared record scope")
        return self._parent.dim(name)

    def owner_sequence(self, name, values):
        return self._owner_sequence(name, values, borrowed=False)

    def owner_sequence_reference(self, name, values):
        return self._owner_sequence(name, values, borrowed=True)

    def _owner_sequence(self, name, values, *, borrowed):
        from ._package_values import owner_type

        package = self._root._forge_package_owner
        package._check()
        construction = _construction.get()
        if (
            self._parent is not None
            or construction is None
            or construction[0] is not package
            or construction[2] is not self._root
            or not isinstance(values, (tuple, list))
            or getattr(self._root, name, None) is not values
        ):
            raise ValueError("Host owner sequence requires its declared managed construction")
        declaration = package._manifest["owners"][owner_type(self._root)].get(name, {})
        if (
            declaration.get("kind") != "host_owner_sequence"
            or declaration.get("borrowed_sequence", False) != borrowed
            or any(
                getattr(value, "_forge_package_owner", None) is not package
                or owner_type(value) not in declaration["owner_types"]
                for value in values
            )
        ):
            raise ValueError("Host owner sequence differs from its declared input types")
        return values

    def sequence_dim(self, name, sequence, member, *, reduction):
        from ._package_values import owner_type, check_sequence_dimensions

        package = self._root._forge_package_owner
        schema = package._manifest["owners"][owner_type(self._root)]
        relation = {"sequence": sequence, "member": member, "reduction": reduction}
        if self._parent is not None or schema.get(name, {}).get("sequence_dimension") != relation:
            raise ValueError("Sequence dimension differs from its declared source relation")
        items = getattr(self._root, sequence)
        bindings = self._root.__dict__.setdefault("_forge_package_sequence_dimensions", {})
        bindings[name] = (relation, tuple(items))
        check_sequence_dimensions(self._root)
        return self.dim(name)

    def owner_static(self, reference, member, *, choices):
        from .._static_values import owner_static_domain
        from ._package_values import path_value

        keys = owner_static_domain(reference, member, choices)
        if static_key(path_value(self._owner, (reference, *member.split(".")))) not in keys:
            raise ValueError(f"Static configuration {reference}.{member} is outside the consumer domain")

    def owner_dim(self, reference, name):
        if self._parent is not None or any(
            type(value) is not str or not value.isidentifier() for value in (reference, name)
        ):
            raise ValueError("owner_dim requires a declared owner reference and dimension")
        package = self._root._forge_package_owner
        from ._package_values import owner_type

        schema = package._manifest["owners"][owner_type(self._root)]
        path = (reference, name)
        identity = "__record_" + "_".join(f"{len(part)}_{part}" for part in path)
        if schema.get(identity, {}).get("owner_dimension") != list(path):
            raise ValueError("owner_dim differs from its declared source relation")
        from ._package_values import check_owner_bindings

        check_owner_bindings(self._root, (dict(path=[reference], owner_type=schema[reference]["owner_type"]),))
        value = operator.index(getattr(getattr(self._root, reference), name))
        if not 0 <= value <= 2**31 - 1:
            raise ValueError("Referenced dimension is outside the i32 count range")
        self._root._forge_package_dimension_paths[identity] = path
        return Extent(("dim", identity))

    def derived_dim(self, name, expression):
        if not isinstance(expression, Extent):
            raise TypeError("A derived dimension requires an Extent expression")
        result = self.dim(name)
        value = evaluate_extent(expression.expression, lambda key: operator.index(dimension_value(self._root, key)))
        if value != operator.index(getattr(self._owner, name)):
            raise ValueError(f"Derived dimension {name!r} does not match its normal attribute")
        return result

    def power_of_two_dim(self, name, minimum):
        if not isinstance(minimum, Extent):
            raise TypeError("A power-of-two dimension requires an Extent minimum")
        return self.derived_dim(name, Extent(("ceil_pow2", minimum.expression)))

    def owner_reference(self, name, value, *, optional=False):
        # Proven non-null references are projected through _ModuleBinding.
        # Explicit absence uses the same constructor/preparation ownership.
        from ._package_values import owner_type

        package = getattr(self._root, "_forge_package_owner", None)
        contract = package._manifest["owners"].get(owner_type(self._root), {}).get(name, {}) if package else {}
        if (self._parent is not None or type(name) is not str or optional is not True or value is not None
                or contract.get("kind") != "owner_input" or not contract.get("optional_presence")):
            raise ValueError("Absent owner reference requires a declared optional input")
        package._check()
        construction = _construction.get()
        if contract.get("binding_phase") != "preparation" and (
                construction is None or construction[0] is not package or construction[2] is not self._root):
            raise ValueError("Owner input requires its managed constructor scope")
        setattr(self._owner, name, None)

    def child(self, name, owner):
        from ._package_values import owner_type, selected_owner_declaration

        package = getattr(self._root, "_forge_package_owner", None)
        if package is None or type(name) is not str or not name.isidentifier() or self._parent is not None:
            raise ValueError("A child scope requires a named member of a managed owner")
        package._check()
        schema = package._manifest["owners"][owner_type(self._root)]
        contract = selected_owner_declaration(self._owner, schema.get(name, {}))
        if contract.get("kind") != "owner" or owner_type(owner) != contract["owner_type"]:
            raise ValueError("Child scope requires its declared owner type")
        if getattr(owner, "_forge_package_owner", None) is not package or owner is self._root:
            raise ValueError("Child scope requires a distinct owner from this package")
        if getattr(self._owner, name, owner) is not owner:
            raise ValueError("An existing child resource owner cannot be replaced")
        setattr(self._owner, name, owner)
        return _ResourceScope(owner, parent=self, path=(*self._path, name))

    def record(self, name, value, *, optional=False):
        if (
            type(name) is not str
            or not name.isidentifier()
            or type(optional) is not bool
            or (value is None and not optional)
        ):
            raise ValueError("Resource record requires a named existing value or an explicit optional absence")
        if self._parent is not None:
            if getattr(self._owner, name) is not value:
                raise ValueError("A record declaration must refer to its existing member")
        else:
            setattr(self._owner, name, value)
        from ._package_values import owner_type

        package = getattr(self._root, "_forge_package_owner", None)
        contract = (
            package._manifest["owners"].get(owner_type(self._root), {}).get(self._identity(name), {})
            if package is not None
            else {}
        )
        if contract.get("dynamic_input_record"):
            setattr(self._root, contract["input_presence_attribute"], value is not None)
            for batch in reversed(_preparation_batches.get()):
                if batch["owner"] is self._root:
                    batch["records"].add(self._identity(name))
                    break
        return _ResourceScope(value, parent=self, path=(*self._path, name))

    def require_le(self, name, left, right, *, when):
        from .._dimensions import check_constraints, freeze_extent

        if type(name) is not str or not name.isidentifier() or type(when) is not str or not when.isidentifier():
            raise ValueError("Dimension constraint requires a name and declared trigger")
        spec = dict(
            left=left.expression if isinstance(left, Extent) else freeze_extent(("const", left)),
            right=right.expression if isinstance(right, Extent) else freeze_extent(("const", right)),
            when=self._identity(when),
        )
        check_constraints({self._identity(name): spec}, lambda key: dimension_value(self._root, key))


class _Importlib:
    """Local importlib binding; never install a process-global import hook."""

    def __init__(self, binding):
        self.import_module = binding.dynamic_import

    def __getattr__(self, name):
        return getattr(importlib, name)


def bind_module(name):
    # Each loaded package has its own Python namespace and permanent code owner.
    # Lazy submodule imports cannot select another package's currently active context.
    root = sys.modules[name.partition(".")[0]]
    return _ModuleBinding(root._forge_package_owner)


def managed_class(package, cls):
    """Bind a projected Host instance once; never switch module pointers."""
    original = cls.__init__
    relative = cls.__module__[len(package._name) :]
    module = (
        relative.lstrip(".")
        if "application_modules" in package._manifest
        else package._manifest["module_root"] + relative
    )
    key = module + "." + cls.__name__
    family = package._manifest.get("input_families", {}).get(key)
    parameter_key = family[0]["owner"] if family else key
    parameters = {
        name: item["presence_parameter"]
        for name, item in package._manifest["owners"].get(parameter_key, {}).items()
        # Family contexts specialize input contracts; presence belongs to the
        # original Python constructor, including its absent-input branch.
        if item.get("presence_owner") == key
    }
    signature = inspect.signature(original) if parameters or family else None
    optional_inputs = {
        candidate["owner"]: {
            item["input_parameter"]
            for item in package._manifest["owners"][candidate["owner"]].values()
            if item.get("kind") == "owner_input"
            and item.get("optional_presence")
            and "input_parameter" in item
        }
        for candidate in family or ()
    }

    @functools.wraps(original)
    def initialize(self, *args, **kwargs):
        package._check()
        construction = _construction.get()
        cooperative = construction is not None and construction[0] is package and construction[2] is self
        selected_key = key
        if family:
            from ._package_values import owner_type

            bound = signature.bind(self, *args, **kwargs)
            bound.apply_defaults()
            matches = []
            for candidate in family:
                for parameter, expected in candidate["inputs"].items():
                    actual = bound.arguments[parameter]
                    if actual is None and parameter in optional_inputs[candidate["owner"]]:
                        continue
                    source = (
                        getattr(actual, "_forge_package_field_source", None)
                        if expected["kind"] == "borrowed_field"
                        else (actual, ())
                    )
                    if (
                        source is None
                        or getattr(source[0], "_forge_package_owner", None) is not package
                        or owner_type(source[0]) != expected["source_type"]
                        or tuple(expected["source_member"]) != source[1]
                    ):
                        break
                else:
                    matches.append(candidate)
            # An absent optional union input has no concrete source type. Each
            # matching context already contains its declared absent branch, so
            # select one without creating another context or compiling code.
            # All remaining (present) input bindings must still be identical.
            present_inputs = [
                {name: value for name, value in candidate["inputs"].items()
                 if bound.arguments[name] is not None}
                for candidate in matches
            ]
            ambiguous_present_inputs = len(matches) > 1 and (
                not any(bound.arguments[name] is None for name in matches[0]["inputs"])
                or any(candidate["inputs"].keys() != matches[0]["inputs"].keys() for candidate in matches[1:])
                or any(item != present_inputs[0] for item in present_inputs[1:])
            )
            if not matches or ambiguous_present_inputs:
                raise ValueError("Constructor inputs have no unique declared resource contract")
            selected_key = matches[0]["owner"]
            # A cooperative base checks its own arguments, but the outer
            # constructor owns the receiver's concrete resource contract.
            if not cooperative:
                self._forge_package_contract = selected_key
        if parameters:
            bound = signature.bind(self, *args, **kwargs)
            bound.apply_defaults()
            for attribute, parameter in parameters.items():
                value = bound.arguments[parameter]
                if package._manifest["owners"][selected_key][attribute].get("presence_nonnull"):
                    value = value is not None
                elif type(value) is not bool:
                    raise ValueError(f"Optional resource parameter {parameter!r} requires a boolean")
                setattr(self, attribute, value)
        if cooperative:
            # Cooperative base construction belongs to this same invocation.
            # Do not reset groups or lose allocations needed for failure rollback.
            return original(self, *args, **kwargs)
        self._forge_package_owner = package
        scope = _storage_scope.get()
        if scope is not None and scope.package is package:
            scope.owners.append(self)
        self._forge_package_field_groups = {}
        self._forge_package_layouts = {}
        self._forge_package_member_layouts = {}
        # Allocation expressions may use an owner_dim inline, before a local
        # scope handle has materialized its Extent. The declared paths are
        # already authoritative and remain per-instance, including inherited
        # groups. Do not evaluate the referenced values until they are used.
        self._forge_package_dimension_paths = {
            name: tuple(item["path"])
            for name, item in package._manifest["owners"].get(selected_key, {}).items()
            if item["kind"] == "dimension" and item.get("path")
        }
        # Optional ports start unbound. A normal constructor may leave their
        # source attributes at None without invoking a later preparation method.
        # Only ResourceScope binding publishes presence; assigning a non-null
        # object directly must still fail the ordinary admission check.
        for name, item in package._manifest["owners"].get(selected_key, {}).items():
            if item.get("input_presence"):
                setattr(self, name, False)
        allocated = []
        rollback = ExitStack()
        token = _construction.set((package, allocated, self, rollback))
        try:
            original(self, *args, **kwargs)
            # Pin the layout while the owner's construction values still
            # match its fields. Native allocation stays lazy until first use.
            storage = getattr(self, "_forge_package_native_storage", None)
            if storage is not None:
                storage.freeze_layouts()
            from ._package_values import check_owner_bindings, selected_owner_declaration

            check_owner_bindings(
                self,
                (
                    dict(path=item.get("path", [name]), owner_type=selected_owner_declaration(self, item)["owner_type"])
                    for name, item in package._manifest["owners"].get(selected_key, {}).items()
                    if item["kind"] in ("owner", "owner_input")
                    and item.get("binding_phase") != "preparation"
                    and all(getattr(self, flag) is expected for flag, expected in item.get("conditions", {}).items())
                ),
            )
            for name, item in package._manifest["owners"].get(selected_key, {}).items():
                if item["kind"] == "host_owner_sequence":
                    members = _ResourceScope(self)._owner_sequence(
                        name, getattr(self, name), borrowed=item.get("borrowed_sequence", False)
                    )
                    if members:
                        self.__dict__.setdefault("_forge_package_sequence_member_ids", set()).update(map(id, members))
        except BaseException:
            rollback.close()
            for value in reversed(allocated):
                value.close()
                package._arrays.remove(value)
            raise
        finally:
            _construction.reset(token)
        if construction is not None and construction[0] is package:
            # A successful child is part of the enclosing constructor transaction.
            # The parent must also release these resources if its construction fails.
            construction[1].extend(allocated)
            construction[3].callback(rollback.pop_all().close)
        else:
            rollback.pop_all()

    cls.__init__ = initialize
    cls._forge_package_type = key
    return cls


class _UnboundEntry:
    def __init__(self, definition):
        self.definition = definition

    def __get__(self, owner, cls=None):
        raise TypeError("Numerical mixin entry requires its exported concrete receiver: " + self.definition)

    def __call__(self, *args, **kwargs):
        raise TypeError("Numerical mixin entry requires its exported concrete receiver: " + self.definition)


def _entry_contract(manifest, symbol, *, header_only=False):
    bindings = manifest.get("entry_bindings", {})
    entries = entry_headers(manifest) if header_only else manifest["entries"]
    if symbol not in bindings:
        return entries.get(symbol)
    binding = (bindings.binding_header(symbol) if header_only and isinstance(bindings, _EntryRecords)
               else bindings[symbol])
    if (
        not isinstance(binding, dict)
        or set(binding) not in ({"code", "admission"}, {"code", "admission", "captures"})
        or type(binding["code"]) is not str
        or binding["code"] not in entries
        or binding["admission"] is not None
        and not isinstance(binding["admission"], dict)
    ):
        raise ValueError("Logical entry binding requires existing code and an admission contract")
    contract = {**entries[binding["code"]]}
    if "captures" in binding:
        if manifest["version"] < 84:
            raise ValueError("Logical capture bindings require definition package version 84")
        captures = binding["captures"]
        original = contract.get("captures", ())
        binding_keys = {"layout_owner_path", "layout_member", "prepare_static", "prepare_when"}
        if not isinstance(captures, list) or len(captures) != len(original):
            raise ValueError("Logical capture binding differs from its numerical parameter contract")
        for current, source in zip(captures, original):
            if (
                not isinstance(current, dict)
                or {key: value for key, value in current.items() if key not in binding_keys}
                != {key: value for key, value in source.items() if key not in binding_keys}
                or ("layout_owner_path" in current) != ("layout_member" in current)
                or "layout_member" in current and (
                    current.get("kind") not in ("dense_field", "model_tensor_field")
                    or not isinstance(current["layout_owner_path"], list)
                    or any(type(part) is not str or not part for part in current["layout_owner_path"])
                    or type(current["layout_member"]) is not str or not current["layout_member"]
                )
            ):
                raise ValueError("Logical capture binding differs from its numerical parameter contract")
            if current.get("prepare_static", ()) != source.get("prepare_static", ()):
                if (manifest["version"] < 104 or current.get("kind") != "value"
                        or current.get("dtype") != "i32" or current.get("element_shape")):
                    raise ValueError("Logical prepare choices require a scalar i32 binding and package version 104")
                for spec in (source, current):
                    if "prepare_static" in spec:
                        choices = spec["prepare_static"]
                        if not isinstance(choices, list) or not choices:
                            raise ValueError("Invalid logical prepare choices")
                        values = map(read_static_key, choices)
                        if not all(type(v) in (bool, int) and -(2**31) <= v < 2**31 for v in values):
                            raise ValueError("Invalid logical prepare choices")
        contract["captures"] = captures
    contract.pop("admission", None)
    if binding["admission"] is not None:
        contract["admission"] = binding["admission"]
    return contract


class entry:
    def __init__(self, package, symbol):
        self.symbol = symbol
        self._logical_symbol = symbol
        self.package = package
        self.family = package._manifest.get("entry_families", {}).get(symbol)
        header = self.family if self.family is not None else _entry_contract(package._manifest, symbol, header_only=True)
        if header is None:
            raise ValueError("Package entry references missing numerical code")
        if self.family is None:
            self.symbol = header["symbol"]
        self._variants = []
        self._domain = {}
        self._selected = {}
        self._conditions = {}
        self._selection_order = []
        self._selection_tree = None
        if self.family is not None and "owner_inputs" in self.family:
            for identity, target in self.family["owner_inputs"].items():
                contract = package._manifest.get("entry_families", {}).get(target) or _entry_contract(
                    package._manifest, target, header_only=True
                )
                if (
                    identity not in package._manifest["owners"]
                    or contract is None
                    or "owner_inputs" in contract
                    or contract["arguments"] != self.family["arguments"]
                ):
                    raise ValueError("Typed entry family references incompatible numerical code")
        if self.family is not None and "owner_inputs" not in self.family:
            self._domain = {
                name: {static_key(read_static_key(key)) for key in values}
                for name, values in self.family["domain"].items()
            }
            presence = self.family.get("record_presence", [])
            if (
                not isinstance(presence, list)
                or any(not isinstance(key, str) for key in presence)
                or len(presence) != len(set(presence))
                or not set(presence) <= self._domain.keys()
                or any(self._domain[key] != {static_key(False), static_key(True)} for key in presence)
            ):
                raise ValueError("Record presence differs from its declared package domain")
            for variant in self.family["variants"]:
                if _entry_contract(package._manifest, variant["symbol"], header_only=True) is None:
                    raise ValueError("Static entry family references missing numerical code")
                selection = {name: static_key(read_static_key(key)) for name, key in variant["selection"].items()}
                if not selection.keys() <= self._domain.keys():
                    raise ValueError("Static entry selection differs from its declared domain")
                self._variants.append((selection, variant["symbol"]))
            self._conditions = self.family.get("conditions", {})
            if not isinstance(self._conditions, dict) or not self._conditions.keys() <= self._domain.keys():
                raise ValueError("Static presence conditions differ from their package domain")
            visiting, complete = set(), set()

            def order(name):
                if name in visiting:
                    raise ValueError("Cyclic static presence conditions")
                if name in complete:
                    return
                visiting.add(name)
                condition = self._conditions.get(name, {})
                if not isinstance(condition, dict) or any(
                    key not in self._domain
                    or self._domain[key] != {static_key(False), static_key(True)}
                    or type(value) is not bool
                    for key, value in condition.items()
                ):
                    raise ValueError("Static presence requires declared boolean guards")
                for key in condition:
                    order(key)
                visiting.remove(name)
                complete.add(name)
                self._selection_order.append(name)

            for name in self._domain:
                order(name)
            if not self._conditions:
                # Recorded selections are paths, not a Cartesian product of
                # every axis. Build a decision tree once; inactive branches
                # must not read an absent owner member during ordinary calls.
                def decision(variants):
                    if all(not selection for selection, _ in variants):
                        return None, {symbol for _, symbol in variants}
                    common = set.intersection(*(set(selection) for selection, _ in variants))
                    name = next((key for key in self._selection_order if key in common), None)
                    if name is None:
                        return None  # Keep the general matcher for non-tree families.
                    branches = {}
                    for value in {selection[name] for selection, _ in variants}:
                        child = decision([
                            ({key: item for key, item in selection.items() if key != name}, symbol)
                            for selection, symbol in variants if selection[name] == value
                        ])
                        if child is None:
                            return None
                        branches[value] = child
                    return name, branches

                self._selection_tree = decision(self._variants) if self._variants else None
        self.signature = inspect.Signature(
            [
                inspect.Parameter(item["name"], inspect.Parameter.POSITIONAL_OR_KEYWORD)
                for item in header["arguments"]
            ]
        )
        self.__signature__ = self.signature
        self._argument_count = len(header["arguments"])

    @functools.cached_property
    def contract(self):
        if self.family is not None:
            return self.family
        from ._package_values import check_prepare_guards

        manifest = self.package._manifest
        contract = _entry_contract(manifest, self._logical_symbol)
        check_prepare_guards(contract.get("captures", ()), manifest["version"])
        return contract

    def __set_name__(self, owner, name):
        # Host recipes use the declared method name, even if the code is
        # shared or selected from a family. Never expose generated symbols.
        if "__name__" not in vars(self):
            self.__name__ = name

    def __get__(self, owner, cls=None):
        if owner is None:
            return self
        if owner._forge_package_owner is not self.package:
            raise ValueError("Numerical method belongs to a different loaded package")
        return _BoundEntry(self, owner)

    def __call__(self, *args, **kwargs):
        return self._call(self.package, None, *args, **kwargs)

    def _call(self, package, owner, *args, **kwargs):
        # Ordinary calls retain their immutable binding on the instance. The
        # Host lock serializes descriptor/workspace reuse without entering a
        # native borrowed submission scope: first-time JIT imports occur before
        # submission and must remain outside that scope.
        with package._call_lock:
            return self._call_locked(package, owner, args, kwargs)

    def _call_locked(self, package, owner, args, kwargs):
        package._check()
        # Exported signatures have only required positional-or-keyword
        # parameters. Positional calls already have the declared order.
        values = (args if not kwargs and len(args) == self._argument_count else
                  tuple(self.signature.bind(*args, **kwargs).arguments.values()))
        cache_owner = owner if owner is not None else self
        cache = getattr(cache_owner, "_forge_package_calls", None)
        if cache is None:
            cache = cache_owner._forge_package_calls = {}
            construction = _construction.get()
            if construction is not None and construction[0] is package:
                construction[3].callback(_discard_construction_calls, package, cache_owner, cache)
        previous = cache.get(self)
        if previous is not None and (previous.guard is None or previous.guard.matches(owner)):
            if not values:
                return previous.run(reuse=True)
            resolved, reuse = previous.resolve_values(values)
            if resolved is not None:
                if resolved is not previous:
                    cache[self] = resolved
                return resolved.run(reuse=reuse, resumed=reuse and resolved is not previous)
        selected = self._select(owner)
        contract = selected.contract
        from ._package_calls import CachedCall, OwnerGuard, reusable_scalar, reusable_value, specialization_constant_args
        from ._package_values import owner_type

        check_admission(owner, contract, arch=package.runtime.arch)
        selected._check_layout(owner)
        guard = OwnerGuard(self, selected, owner) if owner is not None else None
        arguments = [
            (
                Scalar(item["dtype"], value)
                if item["kind"] == "value"
                else value
            )
            for item, value in zip(contract["arguments"], values)
        ]
        captured = {
            item["name"]: capture_value(owner, item)
            for item in contract["captures"] if item["kind"] != "local_tensor_workspace"
        }
        check_model_static_ranges(contract.get("model_static_ranges", ()), captured.__getitem__, arch=package.runtime.arch)
        workspaces = []
        allocated_workspaces = []
        previous_workspaces = iter(previous.workspaces if previous is not None else ())
        retained = False
        try:
            for item in contract["captures"]:
                if item["kind"] == "local_tensor_workspace":
                    # Size the workspace from the exact scalar argument
                    # snapshot, never a second read of mutable Host attributes.
                    shape = local_workspace_shape(item["shape"], captured.__getitem__, arch=package.runtime.arch)
                    value = next(previous_workspaces, None)
                    if (
                        value is not None
                        and value.dtype == item["dtype"]
                        and math.prod(shape) * (int(value.dtype[1:]) // 8) <= value.nbytes
                    ):
                        # Scratch is private to this serialized invocation path.
                        # A smaller/empty range may reuse its existing capacity;
                        # the descriptor keeps the actual current logical shape.
                        value = NdArray(value._memory, value.dtype, value._code, tuple(shape), value.element_shape)
                    else:
                        usage = ("storage", "local_tensor") if package.runtime.arch == "cuda" else ("storage",)
                        value = package.runtime.ndarray(item["dtype"], shape, usage=usage)
                        allocated_workspaces.append(value)
                    workspaces.append(value)
                else:
                    value = captured[item["name"]]
                arguments.append(
                    Scalar(item["dtype"], value)
                    if item["kind"] in ("value", "dimension") and not item.get("element_shape")
                    else value
                )
            if contract.get("native_storage"):
                from ._package_native_storage import entry_storage

                kernel = entry_storage(owner, contract).kernel(selected.symbol)
            else:
                kernel = package._kernels.get(selected.symbol)
                if kernel is None:
                    kernel = package._kernels[selected.symbol] = package._module.kernel(selected.symbol)
            from ._package_buffers import HostBuffers

            buffers = HostBuffers(package.runtime, contract, arguments)
            with buffers as prepared:
                call = kernel.bind(*prepared)
                specialize = selected.symbol in package._specialization_entries
                constant_args = specialization_constant_args(
                    contract, package._manifest["owners"].get(owner_type(owner), {}), package._manifest["owners"]
                ) if specialize else ()
                # Host arrays must stage the current contents on every call. Mutable
                # tensor/scalar wrappers also require a fresh value snapshot.
                reusable = not buffers.pending and all(
                    item["kind"] != "value" or reusable_scalar(value)
                    for item, value in zip(contract["arguments"], values)
                ) and all(
                    item["kind"] != "value" or not item.get("element_shape")
                    or reusable_value(captured[item["name"]], item["element_shape"])
                    for item in contract["captures"]
                )
                if reusable:
                    ready = CachedCall(guard, values, call, workspaces,
                                       specialize=specialize, constant_args=constant_args,
                                       specialized_launch=specialize, arguments=prepared,
                                       argument_specs=contract["arguments"])
                    if previous is not None:
                        previous.close()
                    if not cache:
                        package._call_caches.append(cache)
                    cache[self] = ready
                    retained = True
                    # First use keeps the default specialization/preparation.
                    # Changed inputs launch the same specialized code directly;
                    # only a recurring frame on the same resources promotes
                    # to fixed replay. Resource changes discard both frames.
                    return ready.run(reuse=specialize and previous is None)
                else:
                    if previous is not None:
                        previous.close()
                        del cache[self]
                        if not cache:
                            _unregister_call_cache(package, cache)
                # An unowned unified entry with only temporary Host uploads
                # has no model constants or persistent layout to prepare.
                # Read extents from this invocation, as in the JIT launch.
                # Mixed resources and captured policy keep their normal path.
                if (specialize and owner is None and not constant_args
                        and package._manifest.get("artifact_format") == "unified-bc-library"
                        and buffers.stages_all_arrays()):
                    return call.run()
                if specialize:
                    return call._run_specialized(constant_args)
                return call.run()
        finally:
            # BoundCall retains memory even on a partially submitted failure.
            # Closing an in-flight allocation would add a host wait here.
            # Unsubmitted storage can be released immediately; submitted
            # storage retires through the Runtime's normal pending owners.
            for workspace in reversed(() if retained else allocated_workspaces):
                if workspace._memory not in package.runtime._pending:
                    workspace.close()

    def _check_layout(self, owner):
        if owner is None:
            return
        from ._package_values import capture_is_absent, check_sequence_dimensions, owner_type

        checked = set()
        for item in self.contract["captures"]:
            if capture_is_absent(owner, item):
                continue
            allocated_owner = path_value(owner, item.get("layout_owner_path", ()))
            if getattr(allocated_owner, "_forge_package_sequence_dimensions", None) and id(allocated_owner) not in checked:
                check_sequence_dimensions(allocated_owner)
                checked.add(id(allocated_owner))
            schema = self.package._manifest["owners"].get(owner_type(allocated_owner), {})
            for name, value in allocated_owner._forge_package_member_layouts.get(
                item.get("layout_member", item["name"]), {}
            ).items():
                declaration = schema.get(name, {})
                actual = path_value(allocated_owner, name if isinstance(name, tuple) else declaration.get("path", (name,)))
                if declaration.get("kind") == "record" and declaration.get("optional"):
                    actual = actual is not None
                if actual is not value:
                    raise ValueError("Conditional layout configuration changed; construct a new instance")

    def _select(self, owner):
        if self.family is None:
            return self
        if owner is None:
            raise ValueError("Static package entries require their bound instance")
        if "owner_inputs" in self.family:
            from ._package_values import owner_type

            symbol = self.family["owner_inputs"].get(owner_type(owner))
            if symbol is None:
                raise ValueError("Numerical method has no implementation for its input contract")
            if symbol not in self._selected:
                self._selected[symbol] = entry(self.package, symbol)
            return self._selected[symbol]._select(owner)
        if self._selection_tree is not None:
            node = self._selection_tree
            while node[0] is not None:
                name, branches = node
                value = self._selection_value(owner, name)
                node = branches.get(value, (None, ()))
            matches = node[1]
        else:
            values = {}
            for name in self._selection_order:
                if not all(
                    values.get(key) == static_key(expected) for key, expected in self._conditions.get(name, {}).items()
                ):
                    continue
                values[name] = self._selection_value(owner, name)
            matches = {
                symbol
                for selection, symbol in self._variants
                if all(values.get(name) == value for name, value in selection.items())
            }
        if len(matches) != 1:
            raise ValueError("Static configuration has missing or ambiguous package code")
        symbol = next(iter(matches))
        if symbol not in self._selected:
            self._selected[symbol] = entry(self.package, symbol)
        return self._selected[symbol]

    def _selection_value(self, owner, name):
        value = path_value(owner, self.family.get("paths", {}).get(name, (name,)))
        if type(value) is str and all(key[0] == "dtype" for key in self._domain[name]):
            value = ("dtype", value)
        else:
            value = static_key(value is not None if name in self.family.get("record_presence", ()) else value)
        if value not in self._domain[name]:
            raise ValueError("Static configuration is outside its declared package domain")
        return value


@dataclass(frozen=True)
class _BoundEntry:
    entry: entry
    owner: object

    def __post_init__(self):
        object.__setattr__(self, "__signature__", self.entry.signature)

    @property
    def __name__(self):
        return self.entry.__name__

    def __call__(self, *args, **kwargs):
        return self.entry._call(self.entry.package, self.owner, *args, **kwargs)


def _payload_digest(path):
    check = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            check.update(block)
    return check.hexdigest()


class _AdmissionValidation:
    """Read compatibility facts without retaining mutable rows for every call."""

    def __init__(self, records):
        self.records = records
        self.members = {}

    def _group(self, pieces, opening):
        # Each member emitted by _fragments is complete JSON when wrapped
        # in its group. Share it for this scan only, never with a live call.
        if opening not in ("{", "["):
            raise ValueError
        mapping = opening == "{"
        closing = "}" if mapping else "]"
        group = {} if mapping else []
        append = group.update if mapping else group.extend
        piece = next(pieces)
        if piece != closing:
            while True:
                key = (opening, piece)
                if key not in self.members:
                    value = json.loads(opening + piece + closing)
                    if not value:
                        raise ValueError
                    self.members[key] = value
                append(self.members[key])
                separator = next(pieces)
                if separator == closing:
                    break
                if separator != ",":
                    raise ValueError
                piece = next(pieces)
        return group

    def _object(self, index):
        # A complete section in one fragment has no shared group to scan.
        recipes = self.records._recipes
        if type(index) is int and 0 <= index < len(recipes) and len(recipes[index]) == 1:
            return self.records.section(index)
        pieces = iter(self.records.pieces(index))
        result = {}
        try:
            if next(pieces) == "{":
                while True:
                    name = next(pieces)
                    if not name.endswith(":"):
                        break
                    key = json.loads(name[:-1])
                    if not isinstance(key, str):
                        break
                    result[key] = self._group(pieces, next(pieces))
                    separator = next(pieces)
                    if separator == "}" and next(pieces, None) is None:
                        return result
                    if separator != ",":
                        break
        except (StopIteration, ValueError):
            pass
        # Noncanonical boundaries and malformed data use the exact same
        # whole-section decoder (and errors) as a selected call.
        return self.records.section(index)

    def admissions(self):
        records = self.records
        seen = set()
        for symbol, header in records.headers.items():
            row = records._cache.get(symbol, header)
            for field in records._sections:
                value = row.get(field)
                if type(value) is int:
                    # A dependency may refer to the same recipe as an
                    # admission without having checked its version gates.
                    key = (field, value)
                    if key in seen:
                        continue
                    seen.add(key)
                    value = records.section(value, list) if field == "captures" else self._object(value)
                elif value is not None and not isinstance(value, list if field == "captures" else dict):
                    raise ValueError("Invalid package entry contract reference")
                if field == "admission":
                    yield value or {}


class LoadedPackage:
    """Own code and allocations while preserving independent Host instances.

    The prototype's allocation lifetime is the package context. It does not
    claim general component composition, independent object retirement or Plan
    capture. Existing Host calls keep their original scheduling semantics.
    """

    @property
    def manifest(self):
        """Expose the complete mutable manifest when requested by an application."""
        if self._restore_provenance is not None:
            self._restore_provenance(self._manifest)
            self._restore_provenance = None
        return materialize_manifest(self._manifest)

    def __init__(self, runtime, directory, *, _projection=None):
        self.runtime, self.directory = runtime, Path(directory).resolve(strict=True)
        self._restore_provenance = None
        self._public_hybrid_imports = False
        if _projection is not None:
            unified = isinstance(_projection, dict) or not _projection.device
            if isinstance(_projection, dict):
                manifest = _projection
            else:
                manifest, self._restore_provenance = _projection.runtime_manifest(runtime.arch)
        else:
            from ._indexed_library import _object

            document = _object((self.directory / "package.json").read_bytes())
            if document.get("kind") == "forge_indexed_definition_library":
                from ._indexed_library import IndexedLibrary

                library = IndexedLibrary(self.directory, document)
                unified = not library.device
                manifest, self._restore_provenance = library.runtime_manifest(runtime.arch)
            elif document.get("kind") == "forge_unified_definition_library":
                unified = True
                from ._unified_library import select_manifest

                manifest = select_manifest(document, runtime.arch)
            else:
                unified = False
                manifest = decode_manifest(document)
            del document
        self._manifest = manifest
        if (
            manifest.get("version")
            not in (
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                8,
                9,
                10,
                11,
                12,
                13,
                14,
                15,
                16,
                17,
                18,
                19,
                20,
                21,
                22,
                23,
                24,
                25,
                26,
                27,
                28,
                29,
                30,
                31,
                32,
                33,
                34,
                35,
                36,
                37,
                38,
                39,
                40,
                41,
                42,
                43,
                44,
                45,
                46,
                47,
                48,
                49,
                50,
                51,
                52,
                53,
                54,
                55,
                56,
                57,
                58,
                59,
                60,
                61,
                62,
                63,
                64,
                65,
                66,
                67,
                68,
                69,
                70,
                71,
                72,
                73,
                74,
                75,
                76,
                77,
                78,
                79,
                80,
                81,
                82,
                83,
                84,
                85,
                86,
                87,
                88,
                89,
                90,
                91,
                92,
                93,
                94,
                95,
                96,
                97,
                98,
                100,
                101,
                102,
                103,
                104,
                105,
                106,
                107,
            )
            or manifest.get("kind") != "forge_definition_package_prototype"
        ):
            raise ValueError("Unsupported definition package")
        boundary = {"application_modules", "entry_module", "dependencies"}
        if (manifest["version"] == 2 or boundary & manifest.keys()) and not boundary <= manifest.keys():
            raise ValueError("Application source package is missing its import boundary")
        if manifest.get("frontend_target", manifest["target"]) != runtime.arch:
            raise ValueError("Package target differs from Runtime")
        bindings = manifest.get("entry_bindings", {})
        if not isinstance(bindings, (dict, _EntryRecords)) or bindings and manifest["version"] < 47:
            raise ValueError("Logical entry bindings require definition package format 47")
        if bindings.keys() & (manifest["entries"].keys() | manifest.get("entry_families", {}).keys()):
            raise ValueError("Logical entry binding collides with another package entry")
        for symbol in bindings:
            _entry_contract(manifest, symbol, header_only=True)
        version = manifest["version"]
        # A format check only needs facts about the rules, not a separate
        # live copy for every possible call. Preserve eager validation of
        # binding records even when this version admits all current features.
        for table in ("entries", "entry_bindings"):
            physical = table == "entries"
            if physical and version >= 106:
                continue
            rows = manifest.get(table, {})
            # Indexed sections use their own validation reader. Legacy
            # fragment tables share decoded group members only for this scan.
            admissions = (_AdmissionValidation(rows).admissions() if type(rows) is _EntryRecords
                          else checked_admissions(rows, check_only=version >= 106))
            for admission in admissions:
                admission = admission or {}
                if version < 95 and any("required_when" in resource
                                        for resource in admission.get("conditional_resources", {}).values()):
                    raise ValueError("Conditional member read admission requires definition package version 95")
                if physical and version < 94 and (
                    admission.get("constraint_conditions") or any(
                        set(binding) & {"nullable_record", "nullable_boolean", "nullable_booleans"}
                        for binding in admission.get("input_guard_values", {}).values())
                    or any(binding.get("presence_conditions") for group in admission.values()
                           if isinstance(group, dict) for binding in group.values() if isinstance(binding, dict))
                ):
                    raise ValueError("Nested query inputs require definition package version 94")
                if physical and version < 93 and any(
                    binding.get("optional") for binding in admission.get("owner_bindings", {}).values()
                ):
                    raise ValueError("Optional typed owner records require definition package version 93")
                if version < 106 and admission.get("static_assertions"):
                    raise ValueError("Prepared static assertions require definition package format 106")
                if version < 80 and admission.get("input_guard_values"):
                    raise ValueError("Prepared input guards require definition package format 80")
        if version < 93 and any(
            item["kind"] in ("owner", "owner_input") and item.get("dynamic_input_record")
            for schema in manifest.get("owners", {}).values() for item in schema.values()
        ):
            raise ValueError("Optional typed owner records require definition package version 93")
        if manifest["version"] < 88 and any(
            member.get("external") and member.get("shape_policy")
            for schema in manifest.get("owners", {}).values() for member in schema.values()
        ):
            raise ValueError("External shape selection requires definition package version 88")
        if manifest["version"] < 90 and any(
            item.get("external") and item.get("conditions")
            for schema in manifest.get("owners", {}).values() for item in schema.values()
        ):
            raise ValueError("Conditional external inputs require definition package version 90")
        if manifest["version"] < 105 and any(
            member.get("kind") == "dimension" and member.get("affects_plan")
            for owner in manifest["owners"].values() for member in owner.values()
        ):
            raise ValueError("Plan dimensions require definition package version 105")
        if manifest["version"] < 89 and any(
            member.get("external") and member.get("dtype_policy")
            for owner in manifest["owners"].values() for member in owner.values()
        ):
            raise ValueError("External dtype selection requires definition package version 89")
        from ._entry_blocks import RUNTIME_REQUIREMENT
        from ._entry_catalog import REQUIREMENT as SOURCE_CATALOG

        requirements = manifest.get("runtime_requirements", [])
        if not isinstance(requirements, list) or any(
            item not in ("fault_snapshot", "host_compact_unique_v1", RUNTIME_REQUIREMENT, SOURCE_CATALOG) for item in requirements
        ):
            raise ValueError("Unsupported package runtime requirement")
        if "fault_snapshot" in requirements:
            if manifest["version"] < 87:
                raise ValueError("Runtime fault snapshots require definition package version 87")
            runtime._require_fault_snapshot()
        headers = entry_headers(manifest)
        hardware_arguments = [argument for entry in headers.values()
                              for argument in entry["arguments"]
                              if argument.get("kind") in ("rw_texture", "acceleration_structure")]
        if hardware_arguments:
            if manifest["version"] < 98:
                raise ValueError("Vulkan resource inputs require definition package version 98")
            if runtime.arch != "vulkan" and not manifest.get("portable_llvm"):
                raise ValueError("Vulkan resource inputs require a Vulkan Runtime")
            for argument in hardware_arguments:
                if argument["kind"] == "acceleration_structure":
                    valid = set(argument) == {"name", "kind"}
                else:
                    valid = (set(argument) == {"name", "kind", "ndim", "fmt", "lod"}
                             and type(argument["ndim"]) is int and argument["ndim"] in (1, 2, 3)
                             and isinstance(argument["fmt"], str) and bool(argument["fmt"])
                             and type(argument["lod"]) is int and argument["lod"] >= 0)
                if not valid:
                    raise ValueError("Invalid Vulkan resource input contract")
        self._rw_texture_formats = {
            arg["fmt"]: arg["fmt"] for arg in hardware_arguments if arg["kind"] == "rw_texture"
        }
        texture_arguments = [argument for entry in headers.values()
                             for argument in entry["arguments"] if argument.get("kind") == "texture"]
        if texture_arguments:
            if manifest["version"] < 86:
                raise ValueError("Sampled texture inputs require definition package version 86")
            if (runtime.arch not in ("cuda", "vulkan") and not manifest.get("portable_llvm")) or any(
                    set(argument) != {"name", "kind", "ndim"}
                    or type(argument["ndim"]) is not int or argument["ndim"] not in (1, 2, 3)
                    for argument in texture_arguments):
                raise ValueError("Invalid sampled texture input contract")
        if manifest["version"] < 85 and any(
                member.get("kind") == "owner_input" and member.get("binding_phase") == "preparation"
                for owner in manifest["owners"].values() for member in owner.values()):
            raise ValueError("Prepared owner inputs require definition package version 85")
        for schema in manifest["owners"].values():
            for item in schema.values():
                relation = item.get("sequence_dimension")
                if relation is None:
                    continue
                if (manifest["version"] < 102 or item["kind"] != "dimension" or not isinstance(relation, dict)
                        or set(relation) != {"sequence", "member", "reduction"}
                        or any(type(relation[key]) is not str or not relation[key].isidentifier()
                               for key in ("sequence", "member"))
                        or relation["reduction"] not in ("sum", "uniform")
                        or schema.get(relation["sequence"], {}).get("kind") != "host_owner_sequence"):
                    raise ValueError("Invalid owner sequence dimension relation")
                sources = schema[relation["sequence"]].get("owner_types", ())
                if not sources or any(
                    manifest["owners"].get(kind, {}).get(relation["member"], {}).get("kind") != "dimension"
                    for kind in sources
                ):
                    raise ValueError("Invalid owner sequence dimension member")
        if manifest["version"] < 101 and any(
                "prepared_type_guards" in member for owner in manifest["owners"].values() for member in owner.values()):
            raise ValueError("Prepared owner type choices require definition package version 101")
        if manifest["version"] < 81 and any(
            "prepare_static" in capture
            for entry in headers.values() for capture in entry.get("captures", ())
        ):
            raise ValueError("Prepared static inputs require definition package version 81")
        if manifest["version"] < 78 and any(
            member.get("dynamic_storage_condition")
            for owner in manifest["owners"].values()
            for member in owner.values()
        ):
            raise ValueError("Boolean optional workspaces require definition package format 78")
        if manifest["version"] < 79 and any(
            member.get("input_conditions")
            for owner in manifest["owners"].values()
            for member in owner.values()
        ):
            raise ValueError("Nested optional workspaces require definition package format 79")
        if manifest["version"] < 71 and any(
            "array_extents" in member for owner in manifest["owners"].values() for member in owner.values()
        ):
            raise ValueError("Scoped arrays require definition package format 71")
        if manifest["version"] < 72 and any(
            contract.get("dtypes") for contract in manifest.get("field_groups", {}).values()
        ):
            raise ValueError("Field dtype selection requires definition package format 72")
        if manifest["version"] < 73 and any(
            member.get("source_policy") for owner in manifest["owners"].values() for member in owner.values()
        ):
            raise ValueError("Borrow source selection requires definition package format 73")
        if manifest["version"] < 82 and any(
            member.get("source_policy", {}).get("presence")
            for owner in manifest["owners"].values()
            for member in owner.values()
        ):
            raise ValueError("Borrow source presence selection requires definition package format 82")
        if manifest["version"] < 76 and any(
            "condition_path" in policy for contract in manifest.get("field_groups", {}).values()
            for kind in ("shapes", "dtypes") for policy in contract.get(kind, {}).values()
        ):
            raise ValueError("field_like layout selection requires definition package format 76")
        if manifest["version"] < 77 and any(
            member["kind"] == "ndarray" and member.get("dtype_policy")
            for owner in manifest["owners"].values() for member in owner.values()
        ):
            raise ValueError("Scoped array dtype selection requires definition package format 77")
        if manifest["version"] < 70 and any(
            contract.get("shapes") for contract in manifest.get("field_groups", {}).values()
        ):
            raise ValueError("Field shape selection requires definition package format 70")
        functions = manifest.get("function_entries", {})
        if not isinstance(functions, dict) or functions and manifest["version"] < 50:
            raise ValueError("Free Kernel input bindings require definition package format 50")
        from ._package_closures import _FunctionEntry

        for identity in functions:
            _FunctionEntry(self, identity)
        files = manifest["files"]
        if not {"code.tcm", "host/__init__.py"} <= files.keys():
            raise ValueError("Package is missing code or Host entry")
        if unified:
            from ._unified_library import verified_host

            sources = verified_host(self.directory, manifest, _payload_digest)
        else:
            for relative, digest in files.items():
                path = (self.directory / manifest.get("host_paths", {}).get(relative, relative)).resolve(strict=True)
                if self.directory not in path.parents or _payload_digest(path) != digest:
                    raise ValueError("Package payload changed: " + relative)
            actual = {p.relative_to(self.directory).as_posix() for p in (self.directory / "host").rglob("*.py")}
            expected = {p for p in files if p.startswith("host/") and p.endswith(".py")}
            if actual != expected:
                raise ValueError("Host source inventory differs from package manifest")
        from ._package_calls import specialization_entries

        self._specialization_entries = specialization_entries(
            self.directory / "code.tcm", runtime.arch, headers, unified=unified
        )
        # Capture overrides were checked above. Keep admission trees out
        # of the specialization scan, including when a row is already open.
        binding_headers = ((bindings.binding_header(s) for s in bindings)
                           if isinstance(bindings, _EntryRecords) else bindings.values())
        if any(
            name not in self._specialization_entries and any("prepare_static" in c for c in entry.get("captures", ()))
            for name, entry in itertools.chain(headers.items(), ((b["code"], b) for b in binding_headers))
        ):
            raise ValueError("Prepared static inputs require a specialization-capable numerical entry")
        self._module = runtime.load_module(self.directory / "code.tcm")
        self._arrays, self._kernels = [], {}
        self._native_views = weakref.WeakSet()
        self._call_lock = threading.RLock()
        self._call_caches = []
        self._graphs = weakref.WeakSet()
        self._empty_inputs = {}
        self._graph_ids = itertools.count()
        self._closed, self._entered = False, False
        self._name = "_forge_package_loaded_" + str(next(_ids))
        self._host_projection = None
        if unified:
            from ._unified_library import HostProjection

            self._host_projection = HostProjection(self._name, self.directory, manifest, sources=sources)
        self._host = None

    @property
    def host(self):
        """With explicit exports, load the default only when it is requested."""
        if "distribution" in self._manifest and self._entered:
            return self.module(self._manifest["distribution"]["default"])
        return self._host

    def _check(self):
        if self._closed:
            raise RuntimeError("Loaded package is closed")

    def _empty_input(self, contract):
        element = contract["element"]
        key = (element["dtype"], tuple(element.get("element_shape", ())), contract["ndim"])
        with self.runtime._lock:
            self._check()
            if key not in self._empty_inputs:
                array = self.runtime.ndarray(key[0], (0,) * key[2], element_shape=key[1])
                self._arrays.append(array)
                self._empty_inputs[key] = array
            return self._empty_inputs[key]

    def module(self, name):
        """Resolve a retained module inside this package's declared source boundary."""
        self._check()
        if not self._entered:
            raise RuntimeError("Enter the package context before resolving Host modules")
        contract = self._manifest.get("distribution")
        if contract is not None:
            try:
                name = contract["exports"][name]
            except KeyError:
                raise ModuleNotFoundError(f"No public module {name!r} in {contract['name']}") from None
        return _ModuleBinding(self).import_module(name)

    def storage_scope(self):
        """Collect new Host arrays and Fields for independent, explicit retirement.

        Use scope.capture() around construction. Close the scope only after
        retiring its graphs and stopping all consumers of its allocations.
        """
        self._check()
        return _PackageStorageScope(self)

    def dense_storage_snapshot(self, *, exclude_scopes=()):
        """Inspect current native Dense groups owned by this package.

        Each group reports its process-local object identity, native layout
        node count and root size in bytes. Member views, standalone ndarrays
        and execution scratch are excluded. An owner can omit independently
        retired scopes of this package. The default inventory includes them.
        No device operation is submitted.
        """
        return _PackageDenseStorage(self, exclude_scopes)

    def graph_builder(self):
        """Record retained Host methods against this package's loaded entries."""
        from ._package_graph import GraphBuilder

        self._check()
        return GraphBuilder(self)

    def __enter__(self):
        self._check()
        if self._entered:
            raise RuntimeError("Package context is already active")
        self._entered = True
        try:
            if self._host is None:
                if self._host_projection is not None:
                    sys.meta_path.insert(0, self._host_projection)
                    spec = self._host_projection.find_spec(self._name)
                else:
                    path = self.directory / "host/__init__.py"
                    spec = importlib.util.spec_from_file_location(
                        self._name, path, submodule_search_locations=[str(path.parent)]
                    )
                self._host = importlib.util.module_from_spec(spec)
                self._host._forge_package_owner = self
                sys.modules[self._name] = self._host
                spec.loader.exec_module(self._host)
                if "distribution" not in self._manifest and self._manifest.get("entry_module"):
                    self._host = importlib.import_module(self._name + "." + self._manifest["entry_module"])
            return self
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise

    def close(self):
        if self._closed:
            return
        if self._host_projection is not None and self._host_projection in sys.meta_path:
            sys.meta_path.remove(self._host_projection)
        self._host_projection = None
        for graph in tuple(self._graphs):
            graph._clear_cached()
        self._graphs.clear()
        self._module.close()
        for cache in self._call_caches:
            for call in cache.values():
                call.close()
                for workspace in call.workspaces:
                    workspace.close()
            cache.clear()
        self._call_caches.clear()
        for view in tuple(self._native_views):
            view.close()
        self._native_views.clear()
        for array in reversed(self._arrays):
            array.close()
        self._arrays.clear()
        self._empty_inputs.clear()
        self._closed = True
        for name in tuple(sys.modules):
            if name == self._name or name.startswith(self._name + "."):
                del sys.modules[name]

    def __exit__(self, *_):
        try:
            self.close()
        finally:
            self._entered = False


def load_package(runtime, directory):
    return LoadedPackage(runtime, directory)
