"""AOT resource owners and ordinary entry binding, independent of the DSL.

This consumer covers ordinary kernels/CGraphs and primitive, tensor or fixed-AoS ndarrays.
Fixed recordings support loaded kernels, declared native operations and private arrays.
Explicit JIT borrowers can import scalar/tensor ndarrays with storage leases;
Synchronized CUDA external linear buffers can be imported for selected-domain
recipes without the DSL. Structure arrays use layouts queried from loaded entries.
Host transfers are explicit; kernel calls use device
allocations directly. Close resources explicitly or use Runtime as a context
manager. ``bind()`` reuses Python argument descriptors across submissions.
"""

from __future__ import annotations

import ctypes as C
import json
from dataclasses import dataclass
import math
import operator
import os
from pathlib import Path
import platform
import struct
import threading

from .. import _native
from . import _c_api as abi
from ._c_api import AotError
from ._completion import SubmissionTicket
from ._struct import StructLayout
from ._value import ArgPackLayout, ArgumentLayout, ReturnLayout, _BoundValue


@dataclass(frozen=True)
class RuntimeFault:
    backend: str
    backend_code: int
    sequence: int
    operation: str
    message: str


@dataclass(frozen=True)
class FaultStatistics:
    state: str
    first_fatal_faults: int
    rejected_submissions: int
    first_fault: RuntimeFault | None


__all__ = [
    "AotError",
    "Runtime",
    "Module",
    "NdArray",
    "NativeResource",
    "Kernel",
    "Graph",
    "BoundCall",
    "Scalar",
]

_DTYPES = {
    "f16": (0, "e"),
    "f32": (1, "f"),
    "f64": (2, "d"),
    "i8": (3, "b"),
    "i16": (4, "h"),
    "i32": (5, "i"),
    "i64": (6, "q"),
    "u8": (8, "B"),
    "u16": (9, "H"),
    "u32": (10, "I"),
    "u64": (11, "Q"),
}

_NATIVE_OPERATION_MODES = (
    (1, "cpu"), (2, "cuda_capture"), (4, "vulkan_inline"), (8, "cuda_synchronous"), (16, "cuda_ordered")
)


def _dtype(name):
    try:
        code, format = _DTYPES[name]
    except (KeyError, TypeError):
        raise ValueError(f"Unsupported AOT scalar dtype: {name!r}") from None
    return code, format, struct.calcsize("=" + format)


def _shape(value):
    try:
        values = (operator.index(value),)
    except TypeError:
        values = tuple(operator.index(x) for x in value)
    if len(values) > len(abi.Shape().dims):
        raise ValueError("Shape exceeds the C API's dimension capacity")
    if any(x < 0 or x > 0xFFFFFFFF for x in values):
        raise ValueError("Shape dimensions must be uint32 values")
    return values


def _write_native_shape(target, shape):
    # Shapes are inline integers in a fresh, zeroed descriptor. Assigning
    # nested ctypes arrays also builds a Python ownership tree for each one.
    target.dim_count = len(shape)
    if shape:
        target.dims[:len(shape)] = shape


def _name(value):
    if not isinstance(value, str) or not value or "\0" in value:
        raise ValueError("Entry and argument names must be nonempty strings without NUL")
    return value.encode("utf-8")


@dataclass(frozen=True)
class Scalar:
    dtype: str
    value: int | float

    def _pack(self, byte_order):
        code, format, _ = _dtype(self.dtype)
        # The public C API encodes f16 scalar arguments as float32. Array
        # elements still use IEEE half storage; do not confuse the two ABIs.
        if self.dtype == "f16":
            format = "f"
        return code, struct.pack(byte_order + format, self.value)

    def resource(self, name):
        """Describe an immutable private scalar without allocating device storage."""
        _name(name)
        _, packed = self._pack(">")
        return dict(kind="scalar", name=name, dtype=self.dtype, bits=packed.hex())

    def _argument(self):
        code, packed = self._pack("=")
        scalar = abi.Scalar()
        scalar.type = code
        C.memmove(C.addressof(scalar.value), packed, len(packed))
        result = abi.Argument()
        result.type, result.value.scalar = 4, scalar
        return result


class Runtime:
    """Own an AOT runtime backed by the shared Forge native library.

    ``arch`` is cpu/x64/arm64, cuda, or vulkan. Runtime creation selects the
    backend explicitly; it never probes other backends or silently falls back.
    Native driver or bundled LLVM loading may still compile code on first use.
    """

    def __init__(self, arch="cpu", *, device_index=None, library_path=None, runtime_path=None, debug=False):
        if type(debug) is not bool:
            raise TypeError("debug must be a boolean")
        self._lock = threading.RLock()
        self._borrower = None
        self._debug = debug
        self._ndarray_importer = None
        self._dense_view_importer = None
        self._texture_importer = None
        self._acceleration_structure_importer = None
        self._handle = None
        # Keep native registrations independently of Python wrapper lifetimes.
        # Cyclic GC can finalize a runtime and its pending argument owners in
        # either order; every native child must still retire before the device.
        self._resources = set()
        self._observation_pins = {}
        # Fixed calls observe resource retirement and changes to borrowed
        # component state under the submission lock.
        self._binding_epoch = 0
        self._pending = set()
        self._domain_owners = {}
        self._provider_paths = {}
        if arch == "cpu":
            arch = "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"
        try:
            native_arch = {"x64": 4, "arm64": 5, "cuda": 3, "vulkan": 1}[arch]
        except (KeyError, TypeError):
            raise ValueError(f"Unsupported AOT consumer backend: {arch!r}") from None
        if device_index is None:
            index = 0xFFFFFFFF if arch == "vulkan" else 0
        else:
            index = operator.index(device_index)
            if not 0 <= index <= 0xFFFFFFFF:
                raise ValueError("device_index must fit uint32")
        self.arch = arch
        self._api = abi.Api(library_path)
        if arch != "vulkan" or runtime_path is not None:
            _native.configure_runtime_dir(runtime_path)
        self._handle = self._api.call(self._api.ti_create_runtime, native_arch, index)
        if not self._handle:
            raise RuntimeError("Native AOT runtime creation returned no handle")
        if debug:
            try:
                self._api.load_debug_mode()
                self._api.call(self._api.ti_set_runtime_debug_mode_ext, self._handle, True)
            except BaseException:
                self._api.call(self._api.ti_destroy_runtime, self._handle)
                self._handle = None
                raise

    @classmethod
    def _from_borrowed(cls, client, library_path, *, ndarray_importer=None, texture_importer=None,
                       dense_view_importer=None, acceleration_structure_importer=None):
        result = cls.__new__(cls)
        result._lock = result._borrower = client
        result._ndarray_importer = ndarray_importer
        result._dense_view_importer = dense_view_importer
        result._texture_importer = texture_importer
        result._acceleration_structure_importer = acceleration_structure_importer
        result._handle = None
        result._resources, result._pending = set(), set()
        result._binding_epoch = 0
        result._domain_owners = {}
        result._provider_paths = {}
        try:
            result._api = abi.Api(library_path)
            result.arch = str(client.arch).split(".")[-1]
            result._handle = client.handle
            result._check()
        except BaseException:
            client.close()
            raise
        return result

    def _check(self):
        if self._handle is None or (self._borrower is not None and self._borrower.closed):
            raise RuntimeError("AOT runtime is closed")

    def _require_fault_snapshot(self):
        if self._borrower is not None:
            if not hasattr(self._borrower, 'fault_snapshot'):
                raise NotImplementedError("The selected Forge borrower has no fault snapshot query")
        else:
            self._api.load_runtime_fault_snapshot()

    def fault_snapshot(self):
        """Read this runtime's first-fault state without polling or waiting on a device."""
        self._require_fault_snapshot()
        if self._borrower is not None:
            # Entering a borrower is submission admission, which rejects fatal
            # state. Read its retained host-only domain directly instead.
            if self._handle is None:
                raise RuntimeError("AOT runtime is closed")
            data = self._borrower.fault_snapshot()
        else:
            data = self._standalone_fault_snapshot()
        if data["first_fault"] is not None:
            data["first_fault"] = RuntimeFault(**data["first_fault"])
        return FaultStatistics(**data)

    def diagnostic_report(self, *, artifact=None, error=None, include_sensitive=False):
        """Return JSON-ready diagnostics without waiting or importing the DSL.

        An optional archive path is read only for its byte count and SHA-256.
        Operation and message text may contain user paths and are opt-in.
        """
        from .._diagnostics import file_facts, runtime_report

        fault = self.fault_snapshot()
        report = runtime_report(self.arch, fault, include_sensitive=include_sensitive, error=error)
        report["mode"] = "borrowed_aot" if self._borrower is not None else "aot"
        if isinstance(error, AotError):
            report["exception"]["code"] = error.code
        if artifact is not None:
            report["artifact"] = file_facts(artifact)
            if report["artifact"] is None:
                report["unavailable"].append("artifact")
                report["unavailable_reasons"]["artifact"] = "file_unreadable"
        if fault.state == "healthy":
            try:
                report["device_capabilities"] = {
                    str(key): value for key, value in self.device_capabilities().items()
                }
            except (AttributeError, RuntimeError, OSError) as exc:
                report["unavailable"].append("device_capabilities")
                report["unavailable_reasons"]["device_capabilities"] = type(exc).__name__
        else:
            report["unavailable"].append("device_capabilities")
            report["unavailable_reasons"]["device_capabilities"] = "runtime_faulted"
        return report

    def _standalone_fault_snapshot(self):
        with self._lock:
            self._check()
            query = self._api.ti_get_runtime_fault_snapshot_ext
            size = 512
            while True:
                buffer = C.create_string_buffer(size)
                required = C.c_uint64(size)
                self._api.call(query, self._handle, C.byref(required), buffer)
                if required.value <= size:
                    break
                size = required.value
            data = json.loads(buffer.value)
            if data.pop("schema_version") != 1:
                raise ValueError("Unsupported runtime fault snapshot schema")
            return data

    def device_capabilities(self):
        """Return a snapshot of this runtime's enabled device capability levels.

        Missing names have level zero. This cold query neither allocates device
        storage nor loads operation providers. Combine it with registered modes
        and provider probes before selecting a route; prepare still validates
        actual layouts and device limits. Unknown future IDs retain numeric keys.
        """
        with self._lock:
            self._check()
            count = abi.UInt()
            query = self._api.ti_get_runtime_capabilities
            self._api.call(query, self._handle, C.byref(count), None)
            entries = (abi.CapabilityLevelInfo * count.value)()
            self._api.call(query, self._handle, C.byref(count), entries)
            if count.value > len(entries):
                raise RuntimeError("Device capabilities changed during enumeration")
            return {
                abi.CAPABILITY_NAMES.get(entry.capability, entry.capability): entry.level
                for entry in entries[: count.value]
            }

    def execution_control_capabilities(self):
        """Cold native routes for flat kernel loops and ordinary scalar updates.

        ordinary_parameters_f32 and ordinary_parameters_f64 describe this
        device's ordinary queue. Older runtimes may not advertise these bits.

        Queries this loaded Runtime and device, without compiling, capturing or
        allocating arrays. Concrete graph eligibility remains a prepare check;
        this does not certify arbitrary nested or provider graphs.
        """
        with self._lock:
            self._check()
            self._api.load_execution_control()
            flags = self._api.call(self._api.ti_get_execution_control_capabilities_ext, self._handle)
            return frozenset(
                name for bit, name in (
                    (1, "cpu_exact_while"),
                    (2, "cuda_conditional_while"),
                    (4, "vulkan_masked_while"),
                    (8, "vulkan_single_compact_256"),
                    (16, "ordinary_parameters_f32"),
                    (32, "ordinary_parameters_f64"),
                ) if flags & bit
            )

    def execution_domain(self, *, capacity=2, instance_capacity=64, priority=0, gpu_timing=False, queue="compute"):
        """Create an independent CUDA stream or additional Vulkan queue.

        Capacity bounds in-flight storage; instance_capacity budgets resident
        preparations. Vulkan requires enabled timelines and an unused physical
        queue; its priority is fixed at device creation and must be zero here.
        Vulkan queue="graphics" selects a graphics+compute family for private
        offscreen recipes. The default retains the existing compute selection.
        Queue indices are local to info["queue_family_index"].
        """
        from ._domain import create_domain

        return create_domain(self, capacity, instance_capacity, priority, gpu_timing, queue)

    def native_operation_capabilities(self, kind, *, version=1):
        """Registered composition modes for this backend and operation version.

        This cold query does not load operation code or allocate scratch. Empty
        means unregistered. Concrete shapes, dtypes and device requirements are
        still checked at prepare time. It does not probe external providers.
        """
        return self._native_capabilities(kind, version, resource=False)

    def native_resource_capabilities(self, kind, *, version=1):
        """Registered resource-factory modes without loading dependencies.

        Resource kinds are distinct from operation kinds. A nonempty result
        identifies a compiled factory; it does not admit every device/format.
        """
        return self._native_capabilities(kind, version, resource=True)

    def _native_capabilities(self, kind, version, *, resource):
        kind = _name(kind)
        if type(version) is not int or not 1 <= version <= 0xFFFFFFFF:
            raise ValueError("Operation version must be a positive uint32")
        with self._lock:
            self._check()
            query = (
                self._api.ti_get_native_resource_capabilities_ext
                if resource
                else self._api.ti_get_native_operation_capabilities_ext
            )
            flags = self._api.call(query, self._handle, kind, version)
        return frozenset(name for bit, name in _NATIVE_OPERATION_MODES if flags & bit)

    def configure_provider(self, provider, *, adapter_path, library_path=None):
        """Set library locations for subsequent preparation on this owner.

        No code is loaded here. Existing prepared graphs retain their leases.
        ``adapter_path=None`` removes this owner's setting; ``library_path=None``
        uses the adapter's platform vendor search. Explicit paths are resolved
        now so later working-directory changes cannot redirect preparation.
        """
        provider = _name(provider)

        def path(value):
            if value is None:
                return None
            value = os.fspath(value)
            if not isinstance(value, str) or not value or "\0" in value:
                raise ValueError("Provider paths must be nonempty strings without NUL")
            return os.fsencode(Path(value).expanduser().resolve())

        adapter_path, library_path = path(adapter_path), path(library_path)
        if adapter_path is None and library_path is not None:
            raise ValueError("Removing a provider cannot specify a vendor library")
        with self._lock:
            self._check()
            self._api.call(
                self._api.ti_configure_native_provider_ext,
                self._handle,
                provider,
                adapter_path,
                library_path,
            )
            if adapter_path is None:
                self._provider_paths.pop(provider, None)
            else:
                self._provider_paths[provider] = (adapter_path, library_path)

    def configure_library(self, name, path):
        """Set a cold auxiliary-library location for this runtime owner.

        Only a registered factory that needs this name loads it. None removes
        the setting; existing prepared owners keep their leases. This does not
        change process search paths or embed deployment paths in an artifact.
        """
        name = _name(name)
        if path is not None:
            path = os.fspath(path)
            if not isinstance(path, str) or not path or "\0" in path:
                raise ValueError("Native library paths must be nonempty strings without NUL")
            path = os.fsencode(Path(path).expanduser().resolve())
        with self._lock:
            self._check()
            self._api.call(self._api.ti_configure_native_library_ext, self._handle, name, path)

    def probe_native_operation(self, kind, *, version=1):
        """Cold optional-dependency check; may load a library, never a plan.

        Missing providers report available=False. A successful probe does not
        qualify every device/layout; preparation validates the actual binding.
        Replay does not repeat this query. Library versions are provider-specific.
        """
        return self._probe_native(kind, version, resource=False)

    def probe_native_resource(self, kind, *, version=1):
        """Probe a resource factory's optional dependency without allocating it.

        May load configured libraries. Successful probes leave device, format,
        dimension and input-owner checks to cold resource creation.
        """
        return self._probe_native(kind, version, resource=True)

    def _probe_native(self, kind, version, *, resource):
        kind = _name(kind)
        if type(version) is not int or not 1 <= version <= 0xFFFFFFFF:
            raise ValueError("Operation version must be a positive uint32")
        with self._lock:
            self._check()
            result = abi.NativeOperationAvailability()
            query = self._api.ti_probe_native_resource_ext if resource else self._api.ti_probe_native_operation_ext
            self._api.call(query, self._handle, kind, version, C.byref(result))
        return {
            "available": bool(result.available),
            "capabilities": frozenset(name for bit, name in _NATIVE_OPERATION_MODES if result.capabilities & bit),
            "library_version": result.library_version or None,
        }

    def load_module(self, path):
        with self._lock:
            self._check()
            path = os.fspath(Path(path).resolve(strict=True))
            if "\0" in path:
                raise ValueError("AOT module path contains NUL")
            handle = self._api.call(self._api.ti_load_aot_module, self._handle, os.fsencode(path))
            module = Module(self, handle)
            module._source_path = Path(path)
            return module

    def ndarray(self, dtype, shape, *, element_shape=(), usage=("storage",)):
        """Allocate a packed array with explicit storage/uniform/vertex/index/indirect uses.

        Usage describes the native allocation, not access synchronization.
        Include ``storage`` when the same array is passed to an AOT kernel.
        ``dtype`` can be a scalar name or a StructLayout queried from a loaded
        entry. Structure arrays use the exported AoS stride and whole-record IO.
        """
        with self._lock:
            self._check()
            shape, element_shape = _shape(shape), _shape(element_shape)
            if isinstance(dtype, StructLayout):
                dtype._check(self)
                if element_shape:
                    raise ValueError("A structure array cannot have an element_shape")
                code, width = 13, dtype.element_stride
            else:
                code, _, width = _dtype(dtype)
            size = math.prod(shape) * math.prod(element_shape) * width
            if size > 0xFFFFFFFFFFFFFFFF:
                raise ValueError("Array byte size exceeds uint64")
            memory = _Memory(self, size, usage)
            return NdArray(memory, dtype, code, shape, element_shape)

    def dense_snode_group(self, schema, dimensions):
        """Instantiate an experimental dense schema with the native layout compiler.

        The complete root is allocated once. Qualified compact member views
        share it; closing the group drains/revokes all views. This cold API
        does not load the DSL or compile numerical definitions.
        """
        from ._dense_group import DenseSNodeGroup

        return DenseSNodeGroup.create(self, schema, dimensions)

    def host_blob(self, data):
        """Copy immutable host bytes for native provider preparation.

        This uses the same owner and retirement contract as NativeResource,
        with no device allocation or transfer. Mutating or releasing the source
        after return is safe. A blob cannot serve as an ndarray or kernel AS.
        """
        payload = data if type(data) is bytes else memoryview(data).tobytes()
        with self._lock:
            self._check()
            handle = self._api.call(self._api.ti_create_host_blob_ext, self._handle, len(payload), payload)
            try:
                return NativeResource(self, handle, ())
            except BaseException:
                self._api.call(self._api.ti_destroy_native_resource_ext, self._handle, handle)
                raise

    def native_resource(self, provider, operation, *, parameters=None, bindings=None, version=1):
        """Create one resource through the common native factory catalog.

        Bindings map factory ports to same-runtime arrays or NativeResources.
        Plans may share the result; closing it retires all dependent calls and
        resources. Factories identify completed construction-only inputs;
        all other inputs remain retained. This is a cold allocation boundary.
        """
        from ._native import native_references

        values = dict(bindings or {})
        description = dict(
            kind="native",
            provider=provider,
            operation=operation,
            version=version,
            parameters={} if parameters is None else parameters,
            bindings={name: name for name in values},
        )
        native_references(description)
        encoded = json.dumps(description, allow_nan=False, separators=(",", ":")).encode("utf-8")
        with self._lock:
            self._check()
            owners, arguments = [], []
            for name, value in values.items():
                retained = []
                arguments.append(abi.NamedArgument(_name(name), _argument(self, value, retained)))
                owners.append(retained)
            flags = (abi.UInt * len(arguments))()
            handle = self._api.call(
                self._api.ti_create_native_resource_ext,
                self._handle,
                len(encoded),
                encoded,
                len(arguments),
                (abi.NamedArgument * len(arguments))(*arguments),
                flags,
            )
            try:
                retained = tuple(dict.fromkeys(owner for keep, group in zip(flags, owners) if keep for owner in group))
                return NativeResource(self, handle, retained)
            except BaseException:
                self._api.call(self._api.ti_destroy_native_resource_ext, self._handle, handle)
                raise

    def wait(self):
        with self._lock:
            self._check()
            self._api.call(self._api.ti_wait, self._handle)
            self._pending.clear()

    def _adapt_package_array(self, value):
        from ._package_native import NativeObject
        if isinstance(value, NativeObject):
            value._check()
            if value.resource._runtime is not self:
                raise ValueError("Native object belongs to another runtime")
            return value.resource
        adapter = getattr(self, "_package_array_adapter", None)
        return value if adapter is None else adapter(value)

    def import_ndarray(self, array):
        """Retain a zero-copy JIT ndarray through an explicit borrowed owner.

        This cold operation shares storage, not a Python array wrapper. The
        imported view remains live if the source wrapper is collected. Closing
        this view drops its lease and retires its prepared users; Program reset
        retires all borrowed views before backend teardown. Import ``array.grad``
        separately when binding an exported explicit gradient.
        """
        with self._lock:
            self._check()
            if self._ndarray_importer is None:
                raise RuntimeError("JIT ndarray import requires ti.aot.borrow_runtime()")
            handle, size, dtype, shape, element_shape = self._ndarray_importer(self._borrower, array)
            memory = None
            try:
                code, _, width = _dtype(dtype)
                shape, element_shape = _shape(shape), _shape(element_shape)
                if size != math.prod(shape) * math.prod(element_shape) * width:
                    raise ValueError("Imported ndarray layout disagrees with its storage extent")
                memory = _Memory._from_import(self, handle, size)
                return NdArray(memory, dtype, code, shape, element_shape)
            except BaseException:
                if memory is None:
                    self._api.call(self._api.ti_free_memory, self._handle, handle)
                else:
                    memory.close()
                raise

    def import_dense_view(self, view):
        """Borrow a managed dense view without copying.

        CPU/CUDA also accept positive uniform-record views with contiguous
        scalar/vector/matrix elements; logical transfers retain record stride.

        Tree destruction drains dependent prepared users and revokes all
        aliases before freeing the root. The imported handle remains closeable.
        This cold call must run outside a borrowed runtime submission scope.
        Synchronized CUDA external storage requires a prepared execution domain;
        its semaphore pair is consumed once per complete initialization/replay.
        """
        self._check()
        if self._dense_view_importer is None:
            raise RuntimeError("Dense view import requires ti.aot.borrow_runtime()")
        # Native import acquires tree lifetime before the Program resource gate.
        # Entering self._lock here would invert that order against tree destroy.
        handle, size, dtype, shape, element_shape = self._dense_view_importer(self._borrower, view)
        with self._lock:
            self._check()
            memory = None
            try:
                code, _, width = _dtype(dtype)
                shape, element_shape = _shape(shape), _shape(element_shape)
                if size != math.prod(shape) * math.prod(element_shape) * width:
                    raise ValueError("Imported dense view layout disagrees with its extent")
                memory = _Memory._from_import(self, handle, size)
                return NdArray(memory, dtype, code, shape, element_shape)
            except BaseException:
                if memory is None:
                    self._api.call(self._api.ti_free_memory, self._handle, handle)
                else:
                    memory.close()
                raise

    def import_cuda_external_memory(
        self, *, memory_handle, ready_for_cuda, ready_for_external,
        allocation_size, device_uuid, dtype, shape, element_shape=(),
        byte_offset=0, dedicated=True, handle_type=None, ready_gate=None,
    ):
        """Import a synchronized external linear buffer for prepared recipes.

        All original OS handles remain caller-owned on success and failure.
        Keep the external allocation/device/semaphore objects alive until close.
        Each complete initialization/replay consumes one ready signal and emits
        one consumed signal. Ordinary launch/map/host-transfer paths reject it.
        Enqueue the producer signal before submitting CUDA work; it may remain
        pending on device. Enqueue the consumer wait after CUDA submit returns.
        Import each physical pair once and use plan views for aliases. The
        external producer remains responsible for draining its own queued work.

        An optional CudaExternalReadyGate retains native producer query state.
        An unready input makes prepared submit return None before any device
        work; accepted calls still perform the full semaphore protocol. Epochs
        start at 1 per imported pair. Initialization inputs must already be ready.
        """
        from ._external_ready import CudaExternalReadyGate, _ReadyGate

        if ready_gate is not None and not isinstance(ready_gate, CudaExternalReadyGate):
            raise TypeError("ready_gate must be CudaExternalReadyGate")

        def integer(value, name):
            if isinstance(value, bool):
                raise TypeError(f"{name} must be an integer")
            result = operator.index(value)
            if not 0 <= result <= 0xFFFFFFFFFFFFFFFF:
                raise ValueError(f"{name} must fit uint64")
            return result

        code, _, width = _dtype(dtype)
        shape, element_shape = _shape(shape), _shape(element_shape)
        if any(x == 0 for x in element_shape):
            raise ValueError("Tensor element extents must be positive")
        if any(x > 0x7FFFFFFF for x in shape + element_shape):
            raise ValueError("External view extents exceed native indexing")
        size = math.prod(shape) * math.prod(element_shape) * width
        allocation_size = integer(allocation_size, "allocation_size")
        byte_offset = integer(byte_offset, "byte_offset")
        if not 0 < size <= allocation_size or byte_offset > allocation_size - size:
            raise ValueError("External view must be a positive range within its allocation")
        if byte_offset % width:
            raise ValueError("External view offset must be scalar aligned")
        if not isinstance(device_uuid, (bytes, bytearray)) or len(device_uuid) != 16:
            raise ValueError("device_uuid must contain exactly 16 bytes")
        if type(dedicated) is not bool:
            raise TypeError("dedicated must be bool")
        if handle_type is None:
            handle_type = "opaque_win32" if os.name == "nt" else "opaque_fd"
        if handle_type not in ("opaque_win32", "opaque_fd"):
            raise ValueError("handle_type must be opaque_win32 or opaque_fd")
        handles = tuple(integer(value, name) for value, name in (
            (memory_handle, "memory_handle"), (ready_for_cuda, "ready_for_cuda"),
            (ready_for_external, "ready_for_external"),
        ))
        if len(set(handles)) != 3 or (handle_type == "opaque_win32" and not all(handles)):
            raise ValueError("External memory and semaphore handles must be valid and distinct")
        info = abi.CudaExternalMemoryImportInfo(
            1 if handle_type == "opaque_win32" else 2, dedicated, *handles,
            allocation_size, byte_offset, size, (C.c_uint8 * 16)(*device_uuid),
        )
        with self._lock:
            self._check()
            if self.arch != "cuda":
                raise ValueError("Synchronized external import requires a CUDA runtime")
            if ready_gate is None:
                self._api.load_cuda_external_memory()
                handle = self._api.call(self._api.ti_import_cuda_external_memory_ext, self._handle, C.byref(info))
            else:
                self._api.load_cuda_external_ready_gate()
                handle = self._api.call(
                    self._api.ti_import_cuda_external_memory_with_ready_gate_ext,
                    self._handle, C.byref(info), C.cast(ready_gate._address, C.POINTER(_ReadyGate)),
                )
            memory = None
            try:
                memory = _Memory._from_import(self, handle, size)
                return NdArray(memory, dtype, code, shape, element_shape)
            except BaseException:
                if memory is None:
                    self._api.call(self._api.ti_free_memory, self._handle, handle)
                else:
                    memory.close()
                raise

    def import_vulkan_external_buffer(
        self, descriptor, *, ready_gate, dtype, shape, element_shape=(), byte_offset=0,
    ):
        """Import a managed Win32 buffer for an independent Vulkan recipe.

        Descriptor and native gate are frozen at cold import. Each accepted
        complete replay consumes one ready signal and publishes one consumed
        signal on the selected queue. Ordinary launch/map/host-transfer and
        external initialization are rejected. Close retires dependent Forge
        work; the producer remains responsible for its own queued work.
        """
        from ._external_vulkan import import_buffer

        return import_buffer(self, descriptor, ready_gate=ready_gate, dtype=dtype,
                             shape=shape, element_shape=element_shape, byte_offset=byte_offset)

    def import_texture(self, texture):
        """Borrow existing JIT texture storage and sampler without copying pixels.

        The source must follow the JIT initialization contract before sampling.
        Source wrapper collection is safe; Program reset retires all borrowers.
        Closing this handle leaves the source and independent borrowers usable.
        """
        with self._lock:
            self._check()
            if self._texture_importer is None:
                raise RuntimeError("JIT Texture import requires ti.aot.borrow_runtime()")
            handle = self._texture_importer(self._borrower, texture)
            try:
                return NativeResource(self, handle, ())
            except BaseException:
                self._api.call(self._api.ti_destroy_native_resource_ext, self._handle, handle)
                raise

    def import_acceleration_structure(self, resource):
        """Borrow an original Vulkan TriangleScene, TriangleBLAS, AabbBLAS or InstanceTLAS.

        This cold operation preserves storage, topology and access identity.
        It does not rebuild or initialize the AS. Prepare acquires the required
        access loan; importing alone does not authorize concurrent mutation.
        Source close leaves retained imports alive. Closing an import still used
        by an instance closes that domain through native-resource retirement.
        Close instances first to preserve their domains. Private input handles
        retire with the import; Program reset retires all borrowers.
        """
        with self._lock:
            self._check()
            if self._acceleration_structure_importer is None:
                raise RuntimeError("JIT AS import requires ti.aot.borrow_runtime()")
            handle = self._acceleration_structure_importer(self._borrower, resource)
            try:
                return NativeResource(self, handle, ())
            except BaseException:
                self._api.call(self._api.ti_destroy_native_resource_ext, self._handle, handle)
                raise

    def close(self):
        with self._lock:
            if self._handle is None:
                return
            if self._borrower is not None:
                try:
                    self._borrower.close()
                finally:
                    self._handle = None
                    self._resources.clear()
                    self._pending.clear()
                    self._domain_owners.clear()
                return
            self.wait()
            # Retire code and module-local storage before external arguments.
            priority = {"prepared": 0, "module": 1, "native_resource": 2, "memory": 3}
            for kind, handle in sorted(self._resources, key=lambda item: priority[item[0]]):
                self._destroy_resource(kind, handle)
            self._api.call(self._api.ti_destroy_runtime, self._handle)
            self._handle = None
            self._domain_owners.clear()

    def _invalidate_runtime(self):
        self.close()

    def _destroy_resource(self, kind, handle):
        if (kind, handle) not in self._resources:
            return
        if kind == "module":
            self._api.call(self._api.ti_destroy_aot_module, handle)
        elif kind == "prepared":
            self._api.call(self._api.ti_destroy_prepared_ext, self._handle, handle)
        elif kind == "native_resource":
            self._api.call(self._api.ti_destroy_native_resource_ext, self._handle, handle)
        else:
            self._api.call(self._api.ti_free_memory, self._handle, handle)
        self._resources.remove((kind, handle))
        if kind != "prepared":
            self._binding_epoch += 1
        if kind == "memory" and self._borrower is None:
            pin = self._observation_pins.pop(handle, None)
            if pin is not None:
                driver, pointer = pin
                driver.unpin(pointer)

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class _Resource:
    def __init__(self, runtime, handle):
        if not handle:
            raise RuntimeError("Native AOT resource creation returned no handle")
        self._runtime, self._handle = runtime, handle
        runtime._resources.add((self._kind, handle))

    def _check(self):
        self._runtime._check()
        if self._handle is None or (self._kind, self._handle) not in self._runtime._resources:
            raise RuntimeError("AOT resource is closed")

    def close(self):
        runtime = self._runtime
        with runtime._lock:
            if runtime._borrower is not None and runtime._borrower.closed:
                runtime.close()
            if self._handle is None or (self._kind, self._handle) not in runtime._resources:
                self._handle = None
                return
            runtime.wait()
            self._retire_idle()

    def _retire_idle(self):
        """Release an ordinary resource after a wait under its runtime lock."""
        self._runtime._destroy_resource(self._kind, self._handle)
        self._handle = None

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class NativeResource(_Resource):
    """One runtime-owned native object, usable by multiple execution plans."""

    _kind = "native_resource"

    def __init__(self, runtime, handle, owners):
        self._owners = owners
        super().__init__(runtime, handle)

    def close(self):
        super().close()
        self._owners = ()


def _array_usage(usage):
    flags = {"storage": 1, "uniform": 2, "vertex": 4, "index": 8, "indirect": 16, "local_tensor": 32}
    if not isinstance(usage, (tuple, list)) or not usage or any(
        not isinstance(item, str) or item not in flags for item in usage
    ):
        raise ValueError("Array usage must be a nonempty sequence of valid usage names")
    bits = 0
    for item in usage:
        bits |= flags[item]
    if bits & flags["local_tensor"] and bits != (flags["storage"] | flags["local_tensor"]):
        raise ValueError("Local tensor scratch requires private storage")
    return bits


class _Memory(_Resource):
    _kind = "memory"

    def __init__(self, runtime, size, usage=("storage",), *, host_read=False):
        self.size = size
        self.owns_allocation = True
        usage_bits = _array_usage(usage)
        # Empty logical arrays still need a valid native binding token. Reserve
        # one physical byte; no transfer or array access uses that byte.
        host_read = host_read or runtime.arch in ("x64", "arm64")
        info = abi.MemoryAllocateInfo(max(size, 1), False, host_read, False, usage_bits)
        handle = runtime._api.call(runtime._api.ti_allocate_memory, runtime._handle, C.byref(info))
        super().__init__(runtime, handle)

    @classmethod
    def _from_import(cls, runtime, handle, size):
        result = cls.__new__(cls)
        result.size = size
        result.owns_allocation = False
        _Resource.__init__(result, runtime, handle)
        return result


class NdArray:
    """Contiguous device allocation with explicit byte-buffer host transfers."""

    def __init__(self, memory, dtype, code, shape, element_shape):
        self._memory = memory
        self._dtype, self._shape, self._element_shape = dtype, shape, element_shape
        self._code = code
        self._binding_argument = None

    @property
    def dtype(self):
        return self._dtype

    @property
    def shape(self):
        return self._shape

    @property
    def element_shape(self):
        return self._element_shape

    @property
    def nbytes(self):
        return self._memory.size

    def storage_signature(self):
        """Opaque binding key for this live array, independent of its contents.

        Retain the array while comparing keys. This host metadata query neither
        reads device data nor waits for queued work.
        """
        memory = self._memory
        memory._check()
        return (id(self), id(memory), id(memory._runtime),
                self.dtype, self.shape, self.element_shape, self.nbytes)

    def _check_binding(self, runtime):
        if self._memory._runtime is not runtime:
            raise ValueError("An ndarray belongs to a different AOT runtime")
        self._memory._check()
        if isinstance(self.dtype, StructLayout):
            self.dtype._check(runtime)

    def _descriptor(self, runtime):
        self._check_binding(runtime)
        result = abi.NdArray()
        result.memory = self._memory._handle
        _write_native_shape(result.shape, self.shape)
        _write_native_shape(result.elem_shape, self.element_shape)
        result.elem_type = self._code
        return result

    @staticmethod
    def _try_transfer_batch(runtime, arrays, buffers, *, to_device):
        """Synchronous component IO under the runtime lock. False means no IO."""
        count = len(arrays)
        if count < 2 or count != len(buffers) or runtime.arch != "cuda" or runtime._borrower is not None:
            return False
        function = runtime._api.ndarray_batch_transfer(to_device)
        if function is None:
            return False
        descriptors = (abi.NdArray * count)()
        pointers = (C.c_void_p * count)()
        sizes = (C.c_uint64 * count)()
        # Keep buffer exports pinned through the native wait and transfer.
        views = []
        for i, (array, buffer) in enumerate(zip(arrays, buffers)):
            if (type(array) is not NdArray or not isinstance(array.dtype, str)
                    or not array.nbytes or array._memory._handle is None):
                return False
            if to_device and type(buffer) is bytes:
                if len(buffer) != array.nbytes:
                    return False
                pointers[i] = C.cast(buffer, C.c_void_p)
            else:
                try:
                    view = memoryview(buffer)
                except (ValueError, TypeError, BufferError):
                    return False
                if view.readonly or not view.c_contiguous or view.nbytes != array.nbytes:
                    return False
                views.append(view)
                pointers[i] = C.addressof(C.c_char.from_buffer(view))
            descriptors[i] = array._descriptor(runtime)
            sizes[i] = array.nbytes
        if not runtime._api.call(function, runtime._handle, count, descriptors, pointers, sizes):
            return False
        runtime._pending.clear()
        return True

    def _transfer(self, buffer, *, to_device):
        view = memoryview(buffer)
        if not view.c_contiguous or view.nbytes != self.nbytes:
            raise ValueError("Host transfer requires a contiguous buffer of exactly nbytes")
        if not to_device and view.readonly:
            raise ValueError("Read destination must be writable")
        runtime = self._memory._runtime
        with runtime._lock:
            self._memory._check()
            device_slice = abi.MemorySlice(self._memory._handle, 0, self.nbytes)
            if view.readonly:
                # ctypes cannot borrow a readonly memoryview. Plain bytes can
                # be passed without copying; other readonly exporters need a
                # temporary host copy whose lifetime spans this synchronous IO.
                source = buffer if isinstance(buffer, bytes) else view.tobytes()
                pointer = C.c_char_p(source)
            else:
                pointer = (C.c_char * self.nbytes).from_buffer(view)
            if not isinstance(self.dtype, StructLayout) and runtime._api.load_ndarray_transfers():
                descriptor = self._descriptor(runtime)
                if to_device:
                    runtime._api.call(
                        runtime._api.ti_copy_ndarray_from_host_ext,
                        runtime._handle, C.byref(descriptor), pointer, self.nbytes,
                    )
                else:
                    runtime._api.call(
                        runtime._api.ti_copy_ndarray_to_host_ext,
                        runtime._handle, pointer, C.byref(descriptor), self.nbytes,
                    )
            elif to_device:
                runtime._api.call(
                    runtime._api.ti_copy_memory_from_host_ext,
                    runtime._handle,
                    C.byref(device_slice),
                    pointer,
                )
            else:
                runtime._api.call(
                    runtime._api.ti_copy_memory_to_host_ext,
                    runtime._handle,
                    pointer,
                    C.byref(device_slice),
                )
            # Native transfers wait for prior submissions before accessing
            # device memory. A failure keeps pending owners until explicit wait.
            if self.nbytes:
                runtime._pending.clear()

    def write(self, buffer):
        self._transfer(buffer, to_device=True)

    def read_into(self, buffer):
        self._transfer(buffer, to_device=False)

    def _with_cpu_read_buffer(self, consume):
        """Consume bytes synchronously under the submission guard, without launching other work."""
        memory = self._memory
        runtime = memory._runtime
        if runtime.arch not in ("x64", "arm64") or not memory.owns_allocation or not self.nbytes:
            return False
        with runtime._lock:
            memory._check()
            api = runtime._api
            runtime.wait()
            pointer = api.call(api.ti_map_memory, runtime._handle, memory._handle)
            try:
                data = (C.c_ubyte * self.nbytes).from_address(pointer)
                consume(memoryview(data).toreadonly())
            finally:
                api.call(api.ti_unmap_memory, runtime._handle, memory._handle)
        return True

    def read(self):
        result = bytearray(self.nbytes)
        self.read_into(result)
        return bytes(result)

    def from_numpy(self, array):
        """Upload scalar/tensor values through the existing native array transfer."""
        import numpy as np

        if isinstance(self.dtype, StructLayout):
            raise TypeError("Struct arrays require their explicit layout transfer interface")
        _, format, _ = _dtype(self.dtype)
        source = np.asarray(array)
        if source.shape != self.shape + self.element_shape:
            raise ValueError("NumPy source shape differs from the native array")
        self.write(np.ascontiguousarray(source, dtype=np.dtype(format)))

    def fill(self, value):
        """Initialize values with a Host upload through the native descriptor."""
        import numpy as np

        if isinstance(self.dtype, StructLayout):
            raise TypeError("Struct arrays require their explicit layout transfer interface")
        _, format, _ = _dtype(self.dtype)
        self.from_numpy(np.full(self.shape + self.element_shape, value, dtype=np.dtype(format)))

    def to_numpy(self):
        """Return an independent writable Host copy; no frontend or copy kernel."""
        import numpy as np

        if isinstance(self.dtype, StructLayout):
            raise TypeError("Struct arrays require their explicit layout transfer interface")
        _, format, _ = _dtype(self.dtype)
        return np.frombuffer(self.read(), dtype=np.dtype(format)).reshape(self.shape + self.element_shape).copy()

    def _scalar_field_format(self, key):
        if key is not None or self.shape or self.element_shape or not hasattr(self, "_group_owner"):
            raise TypeError("Host indexing currently requires a scalar zero-dimensional Field and the None index")
        return "=" + _dtype(self.dtype)[1]

    def __getitem__(self, key):
        if self.shape:
            if self.element_shape:
                raise TypeError("Indexed tensor reads require explicit to_numpy; a copy cannot provide component writeback")
            return struct.unpack("=" + _dtype(self.dtype)[1], self._transfer_element(key))[0]
        # The native descriptor resolves the member's SNode placement. A scalar
        # transfer is exactly one element, never a readback of the owning group.
        format = self._scalar_field_format(key)
        return struct.unpack(format, self.read())[0]

    def __setitem__(self, key, value):
        if self.shape:
            self._transfer_element(key, value, upload=True)
            return
        if key is None and not self.shape and self.element_shape and hasattr(self, "_group_owner"):
            # A zero-dimensional tensor Field contains exactly one tensor. The
            # descriptor-aware transfer preserves interleaved SNode placement;
            # it does not upload the rest of the owning field group.
            self.from_numpy(value)
            return
        format = self._scalar_field_format(key)
        self.write(struct.pack(format, value))

    def _transfer_element(self, key, value=None, *, upload=False):
        import numpy as np
        import operator

        if isinstance(self.dtype, StructLayout):
            raise TypeError("Struct arrays require their explicit layout transfer interface")
        keys = key if isinstance(key, tuple) else (key,)
        if len(keys) != len(self.shape):
            raise IndexError("Host element index rank differs from the array")
        indices = tuple(operator.index(item) for item in keys)
        if any(i < 0 or i >= n for i, n in zip(indices, self.shape)):
            raise IndexError("Host element index is out of bounds")
        _, format, width = _dtype(self.dtype)
        size = width * math.prod(self.element_shape)
        if upload:
            data = np.asarray(value, dtype=np.dtype(format))
            if data.shape != self.element_shape:
                raise ValueError("Host element shape differs from the native element")
            buffer = data.tobytes()
            pointer = C.c_char_p(buffer)
        else:
            buffer = C.create_string_buffer(size)
            pointer = buffer
        runtime = self._memory._runtime
        with runtime._lock:
            descriptor = self._descriptor(runtime)
            runtime._api.load_ndarray_element_transfers()
            index = abi.Shape(len(indices), (abi.UInt * 16)(*indices))
            if upload:
                runtime._api.call(runtime._api.ti_copy_ndarray_element_from_host_ext,
                    runtime._handle, C.byref(descriptor), C.byref(index), pointer, size)
            else:
                runtime._api.call(runtime._api.ti_copy_ndarray_element_to_host_ext,
                    runtime._handle, pointer, C.byref(descriptor), C.byref(index), size)
            runtime._pending.clear()
        return None if upload else buffer.raw

    def close(self):
        self._memory.close()


class Module(_Resource):
    """Own loaded code and module-local resources; entries retain this owner."""

    _kind = "module"

    def _bind_native_storage(self, dimensions):
        runtime = self._runtime
        with runtime._lock:
            self._check()
            runtime._api.load_unified_storage_binding()
            bindings = json.dumps(dimensions, separators=(",", ":")).encode()
            handle = runtime._api.call(runtime._api.ti_bind_unified_snode_module_ext,
                                       runtime._handle, self._handle, len(bindings), bindings)
            instance = Module(runtime, handle)
            instance._source_path = self._source_path
            return instance

    def snode_instance(self, *, plan=None):
        """Allocate fixed-tree state for this module or a plan's compiled closure."""
        from ._snode_instance import SNodeInstance

        return SNodeInstance.create(self, plan=plan)

    def component(self, name):
        """Load a compiler-produced component root and its resource contract."""
        from ._component import Component

        return Component(self, name)

    def _fixed_snode_plan_layouts(self, plan):
        runtime = self._runtime
        with runtime._lock:
            self._check()
            runtime._api.load_snode_component_layouts()
            query = runtime._api.ti_get_aot_snode_plan_layouts_ext
            size = C.c_uint64()
            args = (runtime._handle, self._handle, len(plan._json), plan._json)
            runtime._api.call(query, *args, C.byref(size), None)
            data = C.create_string_buffer(size.value)
            runtime._api.call(query, *args, C.byref(size), data)
            return {item["tree"]: item["layout"] for item in json.loads(data.value)}

    def component_variants(self, name):
        """Select declared configurations from one already loaded code Module."""
        from ._component_variants import ComponentVariants

        return ComponentVariants(self, name)

    def component_entry_contract(self, name):
        """Read an experimental compiler-produced entry capture projection.

        This is an entry contract, not a complete component-root/instance API.
        Native entry argument validation remains authoritative at preparation.
        """
        from urllib.parse import quote
        from ._component_info import _document_reader
        from ._component_storage import decode_entry_document, _unique_record_fields

        with self._runtime._lock:
            self._check()
            _name(name)
            relative = "component_entries/" + quote(name, safe="-_.") + ".json"
            with _document_reader(self._source_path, module=self) as read:
                document = json.loads(read(relative), object_pairs_hook=_unique_record_fields)
                if not hasattr(self, "_entry_row_cache"):
                    self._entry_row_cache = {}
                value = decode_entry_document(document, read, row_cache=self._entry_row_cache, symbol=name)
            if value.get("version") != 1 or value.get("entry") != name:
                raise ValueError("Unknown or mismatched component entry contract")
            return value

    def ndarray_layout(self, name):
        """Query a named fixed-AoS layout without loading executable entries."""
        runtime = self._runtime
        key = _name(name)
        with runtime._lock:
            self._check()
            layouts = getattr(self, "_ndarray_layouts", None)
            if layouts is None:
                layouts = self._ndarray_layouts = {}
            if key not in layouts:
                handle = runtime._api.call(
                    runtime._api.ti_get_aot_module_ndarray_layout_ext,
                    runtime._handle, self._handle, key,
                )
                layouts[key] = StructLayout._query(self, handle)
            return layouts[key]

    def execution_plan(self, name):
        """Read a named persistent plan from a directory or .tcm module."""
        from urllib.parse import quote
        from ._plan import ExecutionPlan, _unique_fields
        from ._component_info import _document_reader
        from ._component_storage import decode_plan_document, _json_bytes

        with self._runtime._lock:
            self._check()
            _name(name)
            relative = "executions/" + quote(name, safe="-_.") + ".json"
            with _document_reader(self._source_path, module=self) as read:
                payload = read(relative)
                document = json.loads(payload, object_pairs_hook=_unique_fields)
                if isinstance(document, dict) and "storage_format" in document:
                    payload = _json_bytes(decode_plan_document(document, read))
                return ExecutionPlan.from_json(payload)

    def prepare_execution(self, plan, arguments, *, gradients=None, execution_domain=None, mutable_parameters=(),
                          snode_instance=None):
        """Prepare a named or explicit ExecutionPlan for repeated native replay."""
        from ._plan import ExecutionPlan

        if isinstance(plan, str):
            plan = self.execution_plan(plan)
        if not isinstance(plan, ExecutionPlan):
            raise TypeError("Expected an ExecutionPlan or an exported plan name")
        return plan.prepare(self, arguments, gradients=gradients, execution_domain=execution_domain,
                            mutable_parameters=mutable_parameters, snode_instance=snode_instance)

    def prepare_observed_graph(self, name, arguments, *, capacity):
        """Prepare the plan pair from add_observed_graph with bounded result leases."""
        from ._observations import ObservedGraph

        return ObservedGraph(self, name, arguments, capacity)

    def prepare_workspace_pool(self, plan, capacity, *, arguments=None, arrays=None, gradients=None,
                               execution_domain=None):
        """Share code while preparing independent resources and result leases.

        ``arguments`` are shared external bindings. ``arrays`` maps each private
        binding name to Runtime.ndarray keyword arguments; ``gradients`` maps
        primal binding names to gradient binding names. Private resources in the
        plan are also rebuilt for each slot. Optionally use one caller-owned
        execution_domain for all slots and call pool.initialize() before use.
        Shared external providers retain their existing contracts.
        """
        from ._workspace import WorkspacePool

        return WorkspacePool(self, plan, capacity, arguments=arguments, arrays=arrays, gradients=gradients,
                             execution_domain=execution_domain)

    def kernel(self, name):
        with self._runtime._lock:
            self._check()
            handle = self._runtime._api.call(self._runtime._api.ti_get_aot_module_kernel, self._handle, _name(name))
            return Kernel(self, handle, name=name)

    def graph(self, name):
        with self._runtime._lock:
            self._check()
            handle = self._runtime._api.call(
                self._runtime._api.ti_get_aot_module_compute_graph,
                self._handle,
                _name(name),
            )
            return Graph(self, handle)


def _argument(runtime, value, owners):
    if isinstance(value, _BoundValue):
        owners.append(value)
        return value._argument()
    if isinstance(value, NativeResource):
        value._check()
        if value._runtime is not runtime:
            raise ValueError("Native resource belongs to another runtime")
        result = abi.Argument()
        result.type, result.value.native_resource = 6, value._handle
        owners.append(value)
        return result
    if isinstance(value, NdArray):
        # Retain one descriptor per view. A sibling on the same allocation
        # can have another extent or element type. All callers copy by value.
        plain = (type(value) is NdArray and type(value.dtype) is str
                 and type(value.shape) is tuple and type(value.element_shape) is tuple)
        if plain:
            key = (value._memory._handle, value._code, value.shape, value.element_shape)
            cached = value._binding_argument
        if plain and cached is not None and cached[0] == key:
            value._check_binding(runtime)
            result = cached[1]
        else:
            result = abi.Argument()
            result.type, result.value.ndarray = 2, value._descriptor(runtime)
            if plain:
                value._binding_argument = (key, result)
        owners.append(value._memory)
        if isinstance(value.dtype, StructLayout):
            owners.append(value.dtype._module)
        return result
    if isinstance(value, Scalar):
        return value._argument()
    if isinstance(value, int):
        return Scalar("i32", value)._argument()
    if isinstance(value, float):
        return Scalar("f32", value)._argument()
    raise TypeError("AOT arguments must be ndarrays, NativeResource, Scalar, int or float")


def _layout_binding(key, value, *, named=False):
    if isinstance(value, NdArray) and isinstance(value.dtype, StructLayout):
        kind = abi.NamedBinding if named else abi.Binding
        return kind(_name(key) if named else key, value.dtype.version, value.dtype._handle, None)
    return None


def _gradient_binding(runtime, key, primal, gradient, owners, *, named=False):
    if not isinstance(primal, NdArray) or not isinstance(gradient, NdArray):
        raise TypeError("A gradient and its primal must be NdArrays")
    if isinstance(primal.dtype, StructLayout) or isinstance(gradient.dtype, StructLayout):
        raise ValueError("Structure ndarray gradients are not supported")
    kind = abi.NamedBinding if named else abi.Binding
    descriptor = gradient._descriptor(runtime)
    owners.append(gradient._memory)
    return kind(_name(key) if named else key, 0, None, C.pointer(descriptor))


class BoundCall:
    """Fixed Python argument descriptors submitted through the public C API.

    This is not a captured GPU Graph. Bind again to change arguments; calls
    retain modules and allocations until the runtime finishes submitted work.
    """

    def __init__(self, entry, arguments, bindings, owners, value_buffers=(), *, _validated_epoch=None):
        self._entry, self._arguments, self._bindings = entry, arguments, bindings
        self._owners = tuple(dict.fromkeys((entry._module, *owners)))
        # Kernel.bind and Graph.bind validate under the submission lock. Keep
        # the epoch from *before* encoding: a Python argument can retire an
        # earlier resource while its descriptor is being assembled.
        self._binding_epoch = _validated_epoch
        # Native prepare copies these bytes into its context. Ordinary bound
        # launches keep the immutable payload alive independently of user values.
        self._value_buffers = tuple(value_buffers)
        layout = entry._return_layout
        self._result = C.create_string_buffer(layout.size) if layout is not None and layout.size else None

    def run(self):
        return self._run()

    def _run_specialized(self, constant_args):
        """Submit this value snapshot with cached specialized code, without a Graph."""
        return self._run(constant_args=constant_args)

    def _check_binding(self, runtime):
        runtime._check()
        if self._binding_epoch != runtime._binding_epoch:
            for owner in self._owners:
                if not isinstance(owner, _BoundValue):
                    owner._check()
            if self._binding_epoch is not None:
                self._binding_epoch = runtime._binding_epoch

    def _with_value_arguments(self, template, updates):
        # Start from the original immutable frame each time. Its backing
        # storage pins unchanged compound values without retaining older updates.
        arguments = type(template._arguments).from_buffer_copy(template._arguments)
        buffers = [template]
        for index, value in updates:
            arguments[index] = value._argument()
            if isinstance(value, _BoundValue):
                buffers.append(value)
        return BoundCall(self._entry, arguments, self._bindings, self._owners, buffers,
                         _validated_epoch=self._binding_epoch)

    def _run(self, *, constant_args=None):
        module = self._entry._module
        runtime = module._runtime
        with runtime._lock:
            self._check_binding(runtime)
            # Even a failing launch may have submitted earlier native work.
            runtime._pending.update(self._owners)
            if constant_args is not None:
                if isinstance(self._entry, Graph):
                    raise ValueError("Specialized launch accepts individual bound kernels")
                if any(type(index) is not int or index < 0 or index >= len(self._arguments) for index in constant_args):
                    raise ValueError("constant_args must contain valid integer argument indices")
                runtime._api.load_specialized_launch()
                indices = (C.c_uint32 * len(constant_args))(*constant_args)
                layout = self._entry._return_layout
                runtime._api.call(
                    runtime._api.ti_launch_kernel_specialized_ext,
                    runtime._handle, self._entry._handle,
                    len(self._arguments), self._arguments,
                    len(self._bindings), self._bindings, len(indices), indices,
                    layout.size if layout is not None else 0, self._result,
                )
                if self._result is not None:
                    runtime._pending.clear()
                return layout.decode(self._result if self._result is not None else b"") if layout is not None else None
            if self._result is not None:
                runtime._api.call(
                    runtime._api.ti_launch_kernel_with_result_ext,
                    runtime._handle, self._entry._handle,
                    len(self._arguments), self._arguments,
                    len(self._bindings), self._bindings,
                    self._entry._return_layout.size, self._result,
                )
                # A successful nonempty host result completes prior ordinary
                # work, just like wait(); keep owners on every failure path.
                runtime._pending.clear()
                return self._entry._return_layout.decode(self._result)
            function = (
                runtime._api.ti_launch_compute_graph_with_bindings_ext
                if isinstance(self._entry, Graph)
                else runtime._api.ti_launch_kernel_with_bindings_ext
            )
            runtime._api.call(
                function,
                runtime._handle,
                self._entry._handle,
                len(self._arguments),
                self._arguments,
                len(self._bindings),
                self._bindings,
            )
            if self._entry._return_layout is not None:
                return self._entry._return_layout.decode(b"")

    __call__ = run

    def prepare(self, *, specialize=False, constant_args=()):
        """Build native fixed execution without running the bound kernels.

        CPU/CUDA bitcode and Vulkan 1.3 specialization fold immutable ndarray layouts
        and optional integer scalar argument indices during backend compilation.
        Contents and storage addresses remain instance-bound. Ordinary preparation
        does not recompile code. Prepared bindings belong to the loaded module.
        With offline caching enabled, Vulkan consumers of unified bitcode can reuse
        compiled shaders across processes before applying instance layout words.
        """
        runtime = self._entry._module._runtime
        with runtime._lock:
            self._check_binding(runtime)
            graph = isinstance(self._entry, Graph)
            function = runtime._api.ti_prepare_compute_graph_ext if graph else runtime._api.ti_prepare_kernel_ext
            extra = ()
            if constant_args and not specialize:
                raise ValueError("constant_args requires specialize=True")
            if specialize:
                if graph:
                    raise ValueError("Specialization currently accepts individual bound kernels")
                if any(type(index) is not int or index < 0 or index >= len(self._arguments) for index in constant_args):
                    raise ValueError("constant_args must contain valid integer argument indices")
                runtime._api.load_prepared_specialization()
                function = runtime._api.ti_prepare_kernel_specialized_ext
                indices = (C.c_uint32 * len(constant_args))(*constant_args)
                extra = (len(indices), indices)
            handle = runtime._api.call(
                function,
                runtime._handle,
                self._entry._handle,
                len(self._arguments),
                self._arguments,
                len(self._bindings),
                self._bindings,
                *extra,
            )
            return PreparedCall(runtime, handle, self._owners, return_layout=self._entry._return_layout)


class _BindingFamily:
    def __init__(self, module, plan, initial_owners, persistent_owners):
        self.module, self.plan = module, plan
        self.initial_owners = initial_owners
        self.persistent_owners = persistent_owners
        self.initialized = False


class PreparedCall(_Resource):
    """Immutable native batch; replay resolves no names or Python arguments.

    Change array contents in place, or prepare a new object for new bindings.
    Explicitly closing a module/array invalidates its dependent executions.
    """

    _kind = "prepared"

    def __init__(self, runtime, handle, owners, *, replay_owners=None, family=None, execution_domain=None,
                 return_layout=None, submission_parameters=None):
        self._owners = owners
        self._replay_owners = replay_owners
        self._family = family
        self._execution_domain = execution_domain
        self._closing = False
        self._close_lock = threading.RLock()
        self._domain_owner_key = None
        self._binding_owners = ()
        self._binding_epoch = runtime._binding_epoch
        # Imports created exclusively by a JIT adapter for this instance.
        # User-owned AOT modules/arrays must never be included here.
        self._instance_imports = ()
        self._return_layout = return_layout
        from ._parameters import SubmissionParameters
        self._submission_parameters = submission_parameters or SubmissionParameters()
        super().__init__(runtime, handle)
        if execution_domain is not None:
            execution_domain._clients.add(runtime)
            self._domain_owner_key = execution_domain._native_handle()
            runtime._domain_owners.setdefault(self._domain_owner_key, {})[handle] = owners

    def _check(self):
        super()._check()
        if self._closing:
            raise RuntimeError("Prepared execution is retiring")
        if self._binding_owners and self._binding_epoch != self._runtime._binding_epoch:
            for owner in self._binding_owners:
                owner._check()
            self._binding_epoch = self._runtime._binding_epoch

    def _retain_binding_owner(self, owner):
        """Pin an instance and revoke new submissions when it starts closing.

        Domain ownership outlives release of this Python handle. Register the
        complete owner tuple before exposing the prepared call to its caller.
        """
        with self._runtime._lock:
            self._check()
            owner._check()
            self._binding_owners = (*self._binding_owners, owner)
            self._owners = (*self._owners, owner)
            if self._replay_owners is not None:
                self._replay_owners = (*self._replay_owners, owner)
            if self._domain_owner_key is not None:
                self._runtime._domain_owners[self._domain_owner_key][self._handle] = self._owners

    def prepare_binding(self, arguments, *, gradients=None):
        """Prepare a sibling sharing the selected CUDA plan's state and executable.

        Each binding is immutable. Initialization runs once for the family;
        closing a sibling leaves the other bindings usable. Native resource
        inputs are fixed; use a new prepare_execution() for an independent family.
        """
        with self._runtime._lock:
            self._check()
            if self._family is None:
                raise ValueError("Preparing a binding requires a selected CUDA binding family")
            return self._family.plan._prepare(self._family.module, arguments, gradients=gradients, source=self)

    def initialize(self):
        """Run initialization once and wait; release initialization-only owners."""
        runtime = self._runtime
        with runtime._lock:
            self._check()
            if self._execution_domain is None:
                runtime._pending.add(self)
            runtime._api.call(runtime._api.ti_initialize_prepared_ext, runtime._handle, self._handle)
            if self._execution_domain is not None:
                return
            if self._family is not None:
                self._family.initialized = True
                self._family.initial_owners = ()
            if self._replay_owners is not None:
                self._owners, self._replay_owners = self._replay_owners, None

    def close(self):
        retirement_error = None
        if self._execution_domain is None:
            super().close()
        else:
            runtime = self._runtime
            with self._close_lock:
                with runtime._lock:
                    if runtime._borrower is not None and runtime._borrower.closed:
                        runtime.close()
                    handle = self._handle
                    live = handle is not None and (self._kind, handle) in runtime._resources
                    retirement = None
                    if live:
                        retirement = runtime._api.call(
                            self._execution_domain._functions["instance"], runtime._handle, handle
                        )
                        self._closing = True
                if retirement is not None:
                    # The native token pins only domain/instance state. Waiting
                    # must not hold Runtime or borrowed Program submission locks.
                    try:
                        runtime._api.call(self._execution_domain._functions["retire_instance"], retirement)
                    except Exception as error:
                        # A completed device result may carry a logical error.
                        # The native finish below is the proof that retirement
                        # nevertheless succeeded; backend/cleanup failures do
                        # not pass it and must retain all resource owners.
                        retirement_error = error
                    finally:
                        runtime._api.call(self._execution_domain._functions["release_instance"], retirement)
                with runtime._lock:
                    if runtime._borrower is not None and runtime._borrower.closed:
                        runtime.close()
                    if live and (self._kind, handle) in runtime._resources:
                        try:
                            runtime._api.call(
                                runtime._api.ti_finish_prepared_instance_retirement_ext, runtime._handle, handle
                            )
                        except Exception:
                            if retirement_error is not None:
                                raise retirement_error from None
                            raise
                        runtime._resources.remove((self._kind, handle))
                    # Native retirement and edge removal already prove these
                    # private import handles idle. Ordinary _Resource.close()
                    # would unnecessarily drain every domain again.
                    for resource in self._instance_imports:
                        runtime._destroy_resource(resource._kind, resource._handle)
                        resource._handle = None
                    self._instance_imports = ()
                    owners = runtime._domain_owners.get(self._domain_owner_key)
                    if owners is not None:
                        owners.pop(handle, None)
                        if not owners:
                            runtime._domain_owners.pop(self._domain_owner_key, None)
                    self._handle = None
        self._owners = ()
        self._replay_owners = None
        self._family = None
        self._binding_owners = ()

        if retirement_error is not None:
            raise retirement_error

    def release(self):
        """Drop an independent host handle; retain its budget until domain close.

        This path performs no device wait and is used by garbage collection.
        Use close() at a cold boundary to retire and reclaim one instance.
        """
        if self._execution_domain is None:
            raise ValueError("Host-only release requires an execution-domain instance")
        runtime = self._runtime
        with self._close_lock, runtime._lock:
            if runtime._borrower is not None and runtime._borrower.closed:
                runtime.close()
            if self._handle is not None and (self._kind, self._handle) in runtime._resources:
                runtime._destroy_resource(self._kind, self._handle)
            self._handle = None
            self._instance_imports = ()
        self._owners = ()
        self._replay_owners = None
        self._family = None
        self._binding_owners = ()

    def __del__(self):
        try:
            if self._execution_domain is None:
                self.close()
            else:
                self.release()
        except Exception:
            pass

    def run(self):
        if self._execution_domain is not None:
            completion = self.submit()
            if completion is None:
                raise RuntimeError("Execution domain is full")
            completion.close()
            return
        runtime = self._runtime
        with runtime._lock:
            self._check()
            if self._replay_owners is not None or (self._family is not None and not self._family.initialized):
                self.initialize()
            runtime._pending.add(self)
            runtime._api.call(runtime._api.ti_launch_prepared_ext, runtime._handle, self._handle)

    def submit(self, *, wait_for=(), ready_only=False, values=None, sample_gpu=False):
        """Try one replay, returning a ticket or None if full or input unready.

        Initialize explicitly in the cold phase. Dependencies enqueue device
        waits on their exact prefixes; this method never waits on the host.
        With ready_only=True, a pending dependency also returns None before
        device submission. External native ready gates are always checked.
        """
        from ._domain import Completion

        if type(ready_only) is not bool:
            raise TypeError("ready_only must be bool")
        if type(sample_gpu) is not bool:
            raise TypeError("sample_gpu must be bool")
        parameters = self._submission_parameters.snapshot(values)
        predecessors = tuple(wait_for)
        if self._execution_domain is None:
            if predecessors or ready_only or sample_gpu:
                raise ValueError("wait_for/ready_only/sample_gpu requires an execution-domain binding")
            return self._submit_ordinary(parameters)
        runtime = self._runtime
        if any(not isinstance(ticket, Completion) for ticket in predecessors):
            raise TypeError("wait_for must contain Completion tickets")
        if any(ticket._api.library._handle != runtime._api.library._handle for ticket in predecessors):
            raise ValueError("Completion belongs to another native runtime library")
        dependencies = (abi.Handle * len(predecessors))(*[ticket._native_handle() for ticket in predecessors])
        with runtime._lock:
            self._check()
            handle = abi.Handle()
            function = runtime._api.ti_try_submit_prepared_ext
            suffix = ()
            if sample_gpu:
                runtime._api.load_completion_timing()
                function = runtime._api.ti_try_submit_prepared_sampled_ext
                suffix = (ready_only, True, len(parameters), self._submission_parameters.bind(parameters))
            elif self._submission_parameters.names:
                function = runtime._api.ti_try_submit_prepared_parameters_ext
                suffix = (ready_only, len(parameters), self._submission_parameters.bind(parameters))
            elif ready_only:
                runtime._api.load_ready_submit()
                function = runtime._api.ti_try_submit_prepared_ready_ext
            accepted = runtime._api.call(
                function,
                runtime._handle, self._handle, len(dependencies), dependencies, C.byref(handle),
                *suffix,
            )
        if not accepted:
            return None
        try:
            return Completion(runtime._api, handle.value)
        except BaseException:
            if handle.value:
                runtime._api.call(runtime._api.ti_release_completion_ext, handle.value)
            raise

    __call__ = run

    def result(self):
        """Wait and decode this direct kernel binding's latest submitted result.

        Repeated submissions overwrite one frame. Completion tickets do not
        snapshot results. Separate preparations own independent frames; the
        decoded Python value is independent of both frame and module lifetime.
        """
        runtime = self._runtime
        with runtime._lock:
            self._check()
            layout = self._return_layout
            if layout is None:
                raise ValueError("This prepared call has no kernel return value")
            data = C.create_string_buffer(layout.size)
            runtime._api.call(runtime._api.ti_read_prepared_kernel_result_ext,
                              runtime._handle, self._handle, layout.size, data)
            runtime._pending.clear()
            return layout.decode(data)

    def _run_ordinary_parameters(self, values):
        runtime = self._runtime
        with runtime._lock:
            self._check()
            parameters = self._submission_parameters.snapshot(values)
            runtime._pending.add(self)
            runtime._api.call(runtime._api.ordinary_parameter_launch(runtime.arch), runtime._handle, self._handle,
                              len(parameters), self._submission_parameters.bind(parameters))

    def _wait_parameter_frame(self):
        # The native owner retains the completion even if its public ticket
        # was closed. Never hold the Python submission lock while waiting.
        self._check()
        self._runtime._api.call(self._runtime._api.ti_wait_prepared_parameter_frame_ext,
                               self._runtime._handle, self._handle)

    def _submit_ordinary(self, parameters=()):
        """Run and return a completion ticket; output storage remains caller-owned."""
        runtime = self._runtime
        with runtime._lock:
            self._check()
            if self._replay_owners is not None or (self._family is not None and not self._family.initialized):
                self.initialize()
            runtime._pending.add(self)
            if self._submission_parameters.names:
                result = abi.Handle()
                accepted = runtime._api.call(
                    runtime._api.ti_try_submit_prepared_ordinary_parameters_ext,
                    runtime._handle, self._handle, len(parameters),
                    self._submission_parameters.bind(parameters), C.byref(result))
                if not accepted:
                    return None
                handle = result.value
            else:
                handle = runtime._api.call(runtime._api.ti_submit_prepared_ext, runtime._handle, self._handle)
            try:
                return SubmissionTicket(runtime._api, handle, (self,))
            except BaseException:
                runtime._api.call(runtime._api.ti_destroy_submission_ext, handle)
                raise

    @property
    def binding_family_info(self):
        """Cold shared-allocation diagnostics, or None for ordinary executions."""
        with self._runtime._lock:
            self._check()
            native = abi.BindingFamilyInfo()
            self._runtime._api.call(
                self._runtime._api.ti_get_prepared_binding_family_info_ext,
                self._runtime._handle,
                self._handle,
                C.byref(native),
            )
            return {name: getattr(native, name) for name, _ in native._fields_} if native.identity else None

    @property
    def info(self):
        runtime = self._runtime
        with runtime._lock:
            self._check()
            native = abi.PreparedInfo()
            runtime._api.call(
                runtime._api.ti_get_prepared_execution_info_ext, runtime._handle, self._handle, C.byref(native)
            )
            memory = abi.PreparedMemoryInfo()
            runtime._api.call(
                runtime._api.ti_get_prepared_execution_memory_info_ext, runtime._handle, self._handle, C.byref(memory)
            )
            return dict(
                dispatch_count=native.dispatch_count,
                execution_kind=("cpu_batch", "cuda_graph", "vulkan_commands", "cuda_mixed", "cuda_ordered", "host_control")[
                    native.execution_kind
                ],
                argument_bytes=native.argument_bytes,
                workspace_bytes=memory.workspace_bytes,
                resource_bytes=memory.resource_bytes,
                native_resource_bytes=memory.native_resource_bytes,
                launches=native.launches,
            )


class Kernel:
    def __init__(self, module, handle, *, name=None):
        self._module, self._handle = module, handle
        self._name = name
        self._layouts = {}
        layout = None if isinstance(self, Graph) else ReturnLayout(module, handle)
        self._return_layout = layout if layout is not None and layout.has_values else None
        self._argument_layout = None if isinstance(self, Graph) else ArgumentLayout(module, handle)
        self._argpack_layouts = None

    def _get_argpack_layout(self, argument):
        index = operator.index(argument)
        if self._argument_layout is None or index not in self._argument_layout.pack_indices:
            raise ValueError("Argument is not an exported ArgPack")
        with self._module._runtime._lock:
            self._module._check()
            if self._argpack_layouts is None:
                self._argpack_layouts = {}
            if index not in self._argpack_layouts:
                self._argpack_layouts[index] = ArgPackLayout(self._module, self._handle, index)
            return self._argpack_layouts[index]

    def argpack(self, argument, values, *, gradients=None):
        """Create an immutable pack from nested dictionaries and member resources.

        ``argument`` is the logical kernel argument index. Gradient keys are
        tuples of member names, for example ``{("child", "values"): dx}``.
        Reuse this NativeResource across compatible calls; create a new pack to
        change values or resource bindings. Array contents may change in place.
        """
        index = operator.index(argument)
        if self._argument_layout is None or index not in self._argument_layout.pack_indices:
            raise ValueError("Argument is not an exported ArgPack")
        runtime = self._module._runtime
        with runtime._lock:
            self._module._check()
            leaves, buffers = self._get_argpack_layout(index).encode(values)
            gradient_members = {}
            for path, gradient in (gradients or {}).items():
                key = (path,) if isinstance(path, str) else tuple(path)
                if not key or not all(isinstance(name, str) for name in key) or key in gradient_members:
                    raise ValueError("ArgPack gradients require unique member-name paths")
                gradient_members[key] = gradient
            owners, native = [], []
            for path, names, is_value, value in leaves:
                indices = (abi.UInt * len(path))(*path)
                buffers.append(indices)
                member = abi.ArgPackMember()
                member.path_count, member.path = len(path), indices
                member.argument = value if is_value else _argument(runtime, value, owners)
                binding = None if is_value else _layout_binding(0, value)
                if binding is not None:
                    member.layout_version, member.layout = binding.layout_version, binding.layout
                if names in gradient_members:
                    gradient = gradient_members.pop(names)
                    binding = _gradient_binding(runtime, 0, value, gradient, owners)
                    member.gradient = binding.gradient
                    buffers.append(binding)
                native.append(member)
            if gradient_members:
                raise ValueError("Unknown ArgPack gradient member")
            members = (abi.ArgPackMember * len(native))(*native)
            handle = runtime._api.call(runtime._api.ti_create_kernel_argpack_ext,
                                       runtime._handle, self._handle, index, len(native), members)
            try:
                return NativeResource(runtime, handle, tuple(dict.fromkeys(owners)))
            except BaseException:
                runtime._api.call(runtime._api.ti_destroy_native_resource_ext, runtime._handle, handle)
                raise

    def ndarray_layout(self, argument):
        """Query and cache an exported structure argument's immutable AoS ABI.

        Pass a kernel argument index, or a Graph argument name. Use the result
        as Runtime.ndarray's dtype and pack records using its member offsets.
        """
        runtime = self._module._runtime
        named = isinstance(self, Graph)
        key = _name(argument) if named else operator.index(argument)
        if not named and not 0 <= key <= 0xFFFFFFFF:
            raise ValueError("Argument index must fit uint32")
        with runtime._lock:
            self._module._check()
            if key not in self._layouts:
                query = (
                    runtime._api.ti_get_compute_graph_ndarray_layout_ext if named
                    else runtime._api.ti_get_kernel_ndarray_layout_ext
                )
                handle = runtime._api.call(query, runtime._handle, self._handle, key)
                self._layouts[key] = StructLayout._query(self._module, handle)
            return self._layouts[key]

    def bind(self, *arguments, gradients=None):
        return self._bind(arguments, gradients)

    def _bind(self, arguments, gradients=None, *, snapshots=None):
        """Bind resources afresh, optionally keeping this call's encoded values."""
        runtime = self._module._runtime
        with runtime._lock:
            epoch = runtime._binding_epoch
            self._module._check()
            if len(arguments) != self._argument_layout.count:
                label = f"Kernel {self._name!r}" if self._name is not None else "Kernel"
                raise ValueError(
                    f"{label}: Argument count does not match the exported kernel ABI. "
                    f"Expected {self._argument_layout.count}, got {len(arguments)}"
                )
            owners = []
            buffers = []
            native = (abi.Argument * len(arguments))()
            for index, value in enumerate(arguments):
                if index not in self._argument_layout.encoders:
                    native[index] = _argument(runtime, value, owners)
                elif snapshots is not None and index in snapshots:
                    snapshot = snapshots[index]
                    buffers.append(snapshot)
                    native[index] = snapshot._argument()
                else:
                    native[index] = self._argument_layout.encode(index, value, buffers)
            bindings = [
                binding for index, value in enumerate(arguments)
                if (binding := _layout_binding(index, value)) is not None
            ]
            for index, gradient in (gradients or {}).items():
                index = operator.index(index)
                if not 0 <= index < len(arguments) or not isinstance(arguments[index], NdArray):
                    raise ValueError("Gradient indices must refer to ndarray arguments")
                bindings.append(_gradient_binding(runtime, index, arguments[index], gradient, owners))
            return BoundCall(self, native, (abi.Binding * len(bindings))(*bindings), owners, buffers,
                             _validated_epoch=epoch)

    def run(self, *arguments, gradients=None):
        """Run and return Python scalars, tuples or named dictionaries.

        Nonempty host results wait for completion. Void calls remain asynchronous.
        """
        return self.bind(*arguments, gradients=gradients).run()

    def prepare(self, *arguments, gradients=None):
        return self.bind(*arguments, gradients=gradients).prepare()

    __call__ = run


class Graph(Kernel):
    def _value_layout(self, name):
        # Called under the submission lock. Other keys in _layouts describe
        # ndarray elements, never host values.
        key = ("value", name)
        if key not in self._layouts:
            runtime = self._module._runtime
            runtime._api.load_graph_value_query()
            index = abi.UInt()
            handle = runtime._api.call(
                runtime._api.ti_get_compute_graph_value_kernel_ext,
                runtime._handle, self._handle, name, C.byref(index),
            )
            layout = ArgumentLayout(self._module, handle)
            if index.value not in layout.encoders:
                raise ValueError("Graph argument has no compiled value layout")
            self._layouts[key] = layout, index.value
        return self._layouts[key]

    def value(self, name, value):
        """Encode an immutable named value using the loaded dispatch ABI.

        Graph.bind also accepts matrix and vector tuples or lists directly.
        Repeated bindings reuse the layout and snapshot each value separately.
        """
        runtime = self._module._runtime
        with runtime._lock:
            self._module._check()
            return _BoundValue(*self._value_layout(_name(name)), value)

    def argpack(self, argument, values, *, gradients=None):
        """Create a named Graph pack using its compiled kernel contract.

        Values and member gradients follow Kernel.argpack(). All uses are
        validated by bind/prepare, including dispatches at other root positions.
        """
        runtime = self._module._runtime
        with runtime._lock:
            self._module._check()
            index = abi.UInt()
            handle = runtime._api.call(runtime._api.ti_get_compute_graph_argpack_kernel_ext,
                                       runtime._handle, self._handle, _name(argument), C.byref(index))
            return Kernel(self._module, handle).argpack(index.value, values, gradients=gradients)

    def bind(self, arguments, *, gradients=None):
        """Bind named arguments, including imported images and native image collections."""
        runtime = self._module._runtime
        with runtime._lock:
            epoch = runtime._binding_epoch
            self._module._check()
            owners, buffers = [], []
            native = (abi.NamedArgument * len(arguments))()
            for i, (name, value) in enumerate(arguments.items()):
                key = _name(name)
                if isinstance(value, (tuple, list)):
                    layout, index = self._value_layout(key)
                    encoded = layout.encode(index, value, buffers)
                elif isinstance(value, _BoundValue):
                    buffers.append(value)
                    encoded = value._argument()
                else:
                    encoded = _argument(runtime, value, owners)
                native[i] = abi.NamedArgument(key, encoded)
            bindings = [
                binding for name, value in arguments.items()
                if (binding := _layout_binding(name, value, named=True)) is not None
            ]
            for name, gradient in (gradients or {}).items():
                if name not in arguments or not isinstance(arguments[name], NdArray):
                    raise ValueError("Gradient names must refer to ndarray arguments")
                bindings.append(_gradient_binding(runtime, name, arguments[name], gradient, owners, named=True))
            return BoundCall(self, native, (abi.NamedBinding * len(bindings))(*bindings), owners, buffers,
                             _validated_epoch=epoch)

    def run(self, arguments, *, gradients=None):
        self.bind(arguments, gradients=gradients).run()

    __call__ = run
