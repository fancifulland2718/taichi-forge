"""Native Program capabilities and program-scoped method resolution."""

from taichi_forge.algorithms._planning._primitive_capabilities import (
    ResolvedPrimitiveCapability,
    ResolvedPrimitiveMethod,
    primitive_capability,
)
from taichi_forge.lang.impl import current_cfg, get_runtime
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.lang.misc import arm64, cuda, vulkan, x64
from taichi_forge.algorithms._planning import _diagnostics
from ._diagnostics import _primitive_backend_name, _record_primitive_diagnostic

_NATIVE_PRIMITIVE_PROG_METHOD_PREFIXES = (
    "cpu_",
    "cuda_",
    "cuda_cub_",
    "cuda_device_",
    "vulkan_",
)

_NATIVE_PRIMITIVE_PROG_METHOD_TOKENS = (
    "add_merge",
    "bucket",
    "check_count",
    "compact",
    "copy",
    "fill",
    "gather",
    "grouped_reduce",
    "histogram",
    "indexed_copy",
    "radix_sort",
    "metric_reduce",
    "reduce",
    "scan",
    "scatter",
    "sort",
    "transform",
    "workspace",
    "zero_dense",
)

_NATIVE_PRIMITIVE_AVAILABLE_BY_ARCH = {
    cuda: (
        "cuda_device_histogram_available",
        "cuda_device_compact_available",
        "cuda_device_reduce_available",
        "cuda_device_radix_sort_available",
        "cuda_device_scan_available",
        "cuda_cub_histogram_available",
        "cuda_cub_radix_sort_available",
        "cuda_cub_check_count_available",
        "cuda_cub_metric_reduce_available",
        "cuda_cub_reduce_available",
        "cuda_cub_scan_available",
        "cuda_cub_select_available",
        "cuda_device_add_merge_available",
        "cuda_device_bucket_builder_available",
        "cuda_device_check_count_available",
        "cuda_device_grouped_reduce_available",
        "cuda_device_indexed_copy_available",
        "cuda_device_metric_reduce_available",
        "cuda_device_scatter_add_available",
        "cuda_device_transform_available",
        "cuda_toolkit_transform_available",
    ),
    vulkan: (
        "vulkan_add_merge_available",
        "vulkan_bucket_builder_available",
        "vulkan_check_count_available",
        "vulkan_compact_available",
        "vulkan_grouped_reduce_available",
        "vulkan_histogram_available",
        "vulkan_indexed_copy_available",
        "vulkan_metric_reduce_available",
        "vulkan_radix_sort_available",
        "vulkan_reduce_available",
        "vulkan_scan_available",
        "vulkan_scatter_add_available",
        "vulkan_transform_available",
    ),
    x64: (
        "cpu_add_merge_available",
        "cpu_bucket_builder_available",
        "cpu_check_count_available",
        "cpu_compact_available",
        "cpu_grouped_reduce_available",
        "cpu_histogram_available",
        "cpu_indexed_copy_available",
        "cpu_metric_reduce_available",
        "cpu_reduce_available",
        "cpu_scan_available",
        "cpu_scatter_add_available",
        "cpu_stable_sort_available",
        "cpu_transform_available",
    ),
    arm64: (
        "cpu_add_merge_available",
        "cpu_bucket_builder_available",
        "cpu_check_count_available",
        "cpu_compact_available",
        "cpu_grouped_reduce_available",
        "cpu_histogram_available",
        "cpu_indexed_copy_available",
        "cpu_reduce_available",
        "cpu_scan_available",
        "cpu_scatter_add_available",
        "cpu_stable_sort_available",
        "cpu_transform_available",
    ),
}

_NATIVE_PRIMITIVE_VALUE_AVAILABLE_BY_ARCH = {
    cuda: (
        ("cuda_device_indexed_copy_payload_available", (4,)),
        ("cuda_device_indexed_copy_payload_available", (8,)),
    ),
    vulkan: tuple(
        (name, args)
        for name in (
            "vulkan_add_merge_value_type_available",
            "vulkan_bucket_builder_value_type_available",
            "vulkan_check_count_value_type_available",
            "vulkan_grouped_reduce_atomic_value_type_available",
            "vulkan_grouped_reduce_value_type_available",
            "vulkan_metric_reduce_value_type_available",
            "vulkan_reduce_value_type_available",
            "vulkan_scan_value_type_available",
            "vulkan_scatter_add_value_type_available",
            "vulkan_transform_value_type_available",
        )
        for args in ((0,), (1,), (2,), (3,), (4,), (5,))
    )
    + tuple(
        ("vulkan_histogram_value_type_available", args)
        for args in ((0, 0), (2, 0), (0, 4), (2, 4))
    ),
}


def _aggregation_backend_for_method(
    method,
    *,
    cuda_native=(),
    cuda_two_level=(),
    vulkan_native=(),
    vulkan_two_level=(),
    cpu_native=(),
    cpu_two_level=(),
    generic_two_level=("two_level",),
    allow_auto=True,
):
    """Map an aggregation strategy method to the current backend family.

    This is a Python routing helper only. It does not lower IR or allocate
    device work, so it keeps the DSL strategy layer separate from backend
    implementation cost.
    """

    arch = current_cfg().arch
    if arch == cuda:
        if (allow_auto and method == "auto") or method in cuda_native:
            return "cuda_native"
        if method in generic_two_level or method in cuda_two_level:
            return "cuda_two_level"
    if arch == vulkan:
        if (allow_auto and method == "auto") or method in vulkan_native:
            return "vulkan_native"
        if method in generic_two_level or method in vulkan_two_level:
            return "vulkan_two_level"
    if arch in [x64, arm64]:
        if (allow_auto and method == "auto") or method in cpu_native:
            return "cpu_native"
        if method in generic_two_level or method in cpu_two_level:
            return "cpu_two_level"
    return None

_PROG_METHOD_MISSING = object()


def _is_native_primitive_prog_method_name(name):
    return name.startswith(_NATIVE_PRIMITIVE_PROG_METHOD_PREFIXES) and any(
        token in name for token in _NATIVE_PRIMITIVE_PROG_METHOD_TOKENS
    )


class _ProgramCapabilityCache:
    """Python-side pybind capability cache for one live Program.

    The cache only memoizes Python attribute lookup and side-effect-free
    availability predicates. It does not compile Taichi kernels, create backend
    resources, or keep a strong reference to the Program object.
    """

    __slots__ = (
        "_has",
        "_method_descriptor",
        "_available",
        "_value_available",
        "_descriptors_preloaded",
    )

    def __init__(self):
        self._has = {}
        self._method_descriptor = {}
        self._available = {}
        self._value_available = {}
        self._descriptors_preloaded = False

    def preload_method_descriptors(self, prog):
        if self._descriptors_preloaded:
            return
        prog_type = type(prog)
        for name in dir(prog_type):
            if not _is_native_primitive_prog_method_name(name):
                continue
            descriptor = getattr(prog_type, name, None)
            if descriptor is None:
                continue
            self._has[name] = True
            self._method_descriptor[name] = descriptor
        self._descriptors_preloaded = True

    def has(self, prog, name):
        if _diagnostics._primitive_diagnostics_enabled:
            _record_primitive_diagnostic("program_capability.has.calls")
        cached = self._has.get(name)
        if cached is None:
            if _diagnostics._primitive_diagnostics_enabled:
                _record_primitive_diagnostic("program_capability.has.probes")
            cached = hasattr(prog, name)
            self._has[name] = cached
        return cached

    def method_descriptor(self, prog, name):
        if not self.has(prog, name):
            return None
        cached = self._method_descriptor.get(name, _PROG_METHOD_MISSING)
        if cached is _PROG_METHOD_MISSING:
            if _diagnostics._primitive_diagnostics_enabled:
                _record_primitive_diagnostic("program_capability.descriptor.probes")
            cached = getattr(type(prog), name, None)
            self._method_descriptor[name] = cached
        return cached

    def method(self, prog, name):
        if not self.has(prog, name):
            return None
        return getattr(prog, name)

    def invoke_method_result(self, prog, name, *args):
        if _diagnostics._primitive_diagnostics_enabled:
            _record_primitive_diagnostic("program_method.invoke.calls")
            _record_primitive_diagnostic(f"program_method.invoke.{name}")
        descriptor = self.method_descriptor(prog, name)
        if descriptor is not None:
            return descriptor(prog, *args)
        method = self.method(prog, name)
        if method is None:
            if _diagnostics._primitive_diagnostics_enabled:
                _record_primitive_diagnostic("program_method.invoke.missing")
            return _PROG_METHOD_MISSING
        return method(*args)

    def invoke_method(self, prog, name, *args):
        result = self.invoke_method_result(prog, name, *args)
        if result is _PROG_METHOD_MISSING:
            return False, None
        return True, result

    def available(self, prog, name):
        if _diagnostics._primitive_diagnostics_enabled:
            _record_primitive_diagnostic("program_capability.available.calls")
        if not self.has(prog, name):
            return False
        cached = self._available.get(name)
        if cached is None:
            if _diagnostics._primitive_diagnostics_enabled:
                _record_primitive_diagnostic("program_capability.available.probes")
            cached = bool(getattr(prog, name)())
            self._available[name] = cached
        return cached

    def value_available(self, prog, name, *args, default_if_missing=True):
        if _diagnostics._primitive_diagnostics_enabled:
            _record_primitive_diagnostic("program_capability.value_available.calls")
        if not self.has(prog, name):
            return default_if_missing
        key = (name, tuple(args))
        cached = self._value_available.get(key)
        if cached is None:
            if _diagnostics._primitive_diagnostics_enabled:
                _record_primitive_diagnostic("program_capability.value_available.probes")
            cached = bool(getattr(prog, name)(*args))
            self._value_available[key] = cached
        return cached

_program_capability_caches = {}

_active_program_capability_key = None

_active_program_capability_cache = None


def _current_program():
    return get_runtime().prog


def _clear_program_capability_caches():
    global _active_program_capability_key, _active_program_capability_cache
    _program_capability_caches.clear()
    _active_program_capability_key = None
    _active_program_capability_cache = None


def _program_capabilities(prog=None):
    global _active_program_capability_key, _active_program_capability_cache

    runtime = get_runtime()
    if prog is None:
        prog = runtime.prog
    key = (id(runtime), id(prog), current_cfg().arch)
    if key == _active_program_capability_key:
        return _active_program_capability_cache
    cache = _program_capability_caches.get(key)
    if cache is None:
        if len(_program_capability_caches) > 16:
            _clear_program_capability_caches()
        cache = _ProgramCapabilityCache()
        _program_capability_caches[key] = cache
    _active_program_capability_key = key
    _active_program_capability_cache = cache
    return cache


def _prog_has(prog, name):
    return _program_capabilities(prog).has(prog, name)


def _prog_method_descriptor(prog, name):
    return _program_capabilities(prog).method_descriptor(prog, name)


def _prog_method(prog, name):
    method = _program_capabilities(prog).method(prog, name)
    if (
        method is None
        or not _diagnostics._primitive_diagnostics_enabled
        or not _is_native_primitive_prog_method_name(name)
    ):
        return method

    def invoke_with_diagnostics(*args, **kwargs):
        _record_primitive_diagnostic("program_method.invoke.calls")
        _record_primitive_diagnostic(f"program_method.invoke.{name}")
        return method(*args, **kwargs)

    return invoke_with_diagnostics


def _invoke_prog_method_result(prog, name, *args):
    return _program_capabilities(prog).invoke_method_result(prog, name, *args)


def _invoke_prog_method(prog, name, *args):
    return _program_capabilities(prog).invoke_method(prog, name, *args)


def _prog_available(prog, name):
    return _program_capabilities(prog).available(prog, name)


def _prog_value_available(prog, name, *args, default_if_missing=True):
    return _program_capabilities(prog).value_available(
        prog, name, *args, default_if_missing=default_if_missing
    )


def _call_optional_prog_method(prog, name, *args):
    result = _invoke_prog_method_result(prog, name, *args)
    if result is _PROG_METHOD_MISSING:
        return None
    return result


def initialize_native_primitive_dispatch(prog=None):
    """Pre-resolve native primitive pybind capabilities for the active Program.

    This is called from ``ti.init()`` when the algorithms module is loaded. It
    moves pybind descriptor lookup and side-effect-free availability probes to
    program initialization, so hot public primitive calls mostly reuse cached
    dispatch metadata instead of repeatedly probing the Program object.
    """

    if prog is None:
        prog = _current_program()
    if prog is None:
        return
    cache = _program_capabilities(prog)
    cache.preload_method_descriptors(prog)
    arch = current_cfg().arch
    for name in _NATIVE_PRIMITIVE_AVAILABLE_BY_ARCH.get(arch, ()):
        cache.available(prog, name)
    for name, args in _NATIVE_PRIMITIVE_VALUE_AVAILABLE_BY_ARCH.get(arch, ()):
        cache.value_available(prog, name, *args, default_if_missing=False)


def resolve_primitive_capability(name):
    """Resolve Program-level providers for one static primitive contract.

    The result intentionally stops before request validation. A true
    program_available value means that the active Program exposes the provider,
    not that every dtype, rank, layout, or storage combination is accepted.
    Public primitive calls remain the source of truth for a concrete request.
    """

    capability = primitive_capability(name)
    prog = _current_program()
    if prog is None:
        raise TaichiRuntimeError(
            "resolve_primitive_capability() requires ti.init(); use "
            "primitive_capability() for the backend-independent contract"
        )
    backend = _primitive_backend_name(current_cfg().arch)
    resolved = []
    auto_index = None
    for method in capability.methods:
        if backend not in method.backends:
            continue
        if method.name == "auto":
            auto_index = len(resolved)
            program_available = False
        elif method.provider_probes:
            program_available = all(
                _prog_available(prog, probe) for probe in method.provider_probes
            )
        else:
            program_available = True
        resolved.append(
            ResolvedPrimitiveMethod(
                method=method.name,
                backend=backend,
                program_available=program_available,
                provider_probes=method.provider_probes,
                implementation=method.implementation,
                input_dependent=method.input_dependent,
                dependency_class=method.dependency_class,
            )
        )
    if auto_index is not None:
        auto_available = any(
            method.program_available
            for index, method in enumerate(resolved)
            if index != auto_index
        )
        auto_method = resolved[auto_index]
        resolved[auto_index] = ResolvedPrimitiveMethod(
            method=auto_method.method,
            backend=auto_method.backend,
            program_available=auto_available,
            provider_probes=auto_method.provider_probes,
            implementation=auto_method.implementation,
            input_dependent=auto_method.input_dependent,
            dependency_class=auto_method.dependency_class,
        )
    return ResolvedPrimitiveCapability(
        schema_version=capability.schema_version,
        backend=backend,
        contract=capability,
        methods=tuple(resolved),
    )


def _native_copy_method_for_current_arch(method):
    arch = current_cfg().arch
    if arch == cuda:
        return "cuda_device"
    if arch == vulkan:
        return "vulkan_native"
    if arch in (x64, arm64):
        return "cpu_native"
    if method == "auto":
        return "auto"
    raise RuntimeError(
        "StructNdarray tensor member staging requires a CPU, CUDA, or Vulkan "
        "native ndarray backend."
    )


def _native_add_merge_method_for_current_arch():
    arch = current_cfg().arch
    if arch == cuda:
        return "cuda_two_level"
    if arch == vulkan:
        return "vulkan_two_level"
    if arch in (x64, arm64):
        return "cpu_two_level"
    return "two_level"
