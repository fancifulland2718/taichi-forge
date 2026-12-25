"""Optional OptiX runtime behind bundled Forge C-ABI adapters."""

import ctypes
from dataclasses import dataclass
from functools import partial
import importlib.util
import math
import os
from pathlib import Path
from types import MappingProxyType
import weakref

from taichi_forge._hardware_telemetry import (
    hardware_failure_phase,
    instrument_hardware_recording,
)
from taichi_forge.graph._ir import GraphAccess, ResourceEffect
from taichi_forge.graph._native_definition import NativeDefinition
from taichi_forge.hardware._optix_query_definition import OptixQueryDefinition
from taichi_forge.graph._native import BackendCommandRecording
from taichi_forge.hardware._memory import HardwareMemoryComponent, make_memory_report
from taichi_forge.hardware._ray_identity import RayResourceIdentity, identify_ray_recording
from taichi_forge.hardware._ray_memory import (
    aggregate_ray_memory, ray_resource_resident,
)
from taichi_forge.hardware._optix_micromap import (
    OptixOpacityMicromap,
    _MicromapDesc,
    _MicromapMemory,
)
from taichi_forge.hardware._native_adapter import (
    native_recording_node,
    runtime_generation_matches,
    static_resource_effect,
    validate_exact_bindings,
    validate_runtime_generation,
)
from taichi_forge.hardware._runtime import active_backend
from taichi_forge.lang import impl
from taichi_forge.lang._ndarray import Ndarray
from taichi_forge.lang._storage_view import describe_storage
from taichi_forge.lang._texture import Texture
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.types.primitive_types import f32, i32, u32


PROVIDER_ABI_VERSION = 1
PROVIDER_ABI_NAME = "taichi-forge-optix-provider-c-abi1"
PROVIDER_QUERY_SYMBOL = "taichi_forge_optix_provider_query"
SUPPORTED_OPTIX_ABIS = (105, 118)

_SUCCESS = 0
_UNSUPPORTED_DRIVER_ABI = 10
_REQUIRED_FEATURES = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4)
_TYPED_HITS = 1 << 6
_WORD_ALIGNED_QUERY_STORAGE = 1 << 7
_SHARED_TRIANGLE_GAS = 1 << 8
_MULTI_INSTANCE_IAS = 1 << 9
_DEVICE_INSTANCE_TRANSFORM_UPDATE = 1 << 10
_ALPHA_MASK = 1 << 11
_INSTANCE_OPACITY = 1 << 12
_OPACITY_MICROMAP_IMPORT = 1 << 13
_INSTANCE_SBT_OFFSET = 1 << 15
_COMPACT_OCCLUSION = 1 << 16
_FACE_FILTER_TYPED = 1 << 17
_FACE_FILTER_OCCLUSION = 1 << 18
_FACE_FILTER_PER_PRIMITIVE = 1 << 19
_FACE_FILTER_ALPHA = 1 << 20
_ALPHA_MASK_LOD = 1 << 22
_MASK_LOD_TABLE = 1 << 31
_INSTANCE_FEATURES = (
    _SHARED_TRIANGLE_GAS | _MULTI_INSTANCE_IAS | _DEVICE_INSTANCE_TRANSFORM_UPDATE
)
_OPTIONAL_FEATURE_REQUIREMENTS = {
    "typed_hits": _TYPED_HITS,
    "instances": _INSTANCE_FEATURES,
    "alpha_mask": _ALPHA_MASK,
    "alpha_mask_lod": _ALPHA_MASK | _ALPHA_MASK_LOD,
    "opacity_micromap": _OPACITY_MICROMAP_IMPORT,
    "program": 1 << 14,
    "instance_sbt_offset": _INSTANCE_SBT_OFFSET,
    "occlusion": _COMPACT_OCCLUSION,
    "face_filter_typed": _FACE_FILTER_TYPED | _TYPED_HITS,
    "face_filter_occlusion": _FACE_FILTER_OCCLUSION | _COMPACT_OCCLUSION,
    "face_filter_per_primitive": _FACE_FILTER_PER_PRIMITIVE,
    "face_filter_alpha": _FACE_FILTER_ALPHA | _ALPHA_MASK,
}
_loaded_providers = weakref.WeakSet()


def _provider_filename(optix_abi):
    stem = f"taichi_forge_optix_provider_abi1_optix{optix_abi}"
    if os.name == "nt":
        return f"{stem}.dll"
    return f"lib{stem}.so"


def _runtime_package_roots():
    roots = []
    spec = importlib.util.find_spec("taichi_forge_runtime")
    if spec is not None and spec.submodule_search_locations is not None:
        roots.extend(Path(path) for path in spec.submodule_search_locations)
    roots.append(Path(__file__).resolve().parents[1])
    return roots


def _bundled_provider_candidates():
    try:
        from taichi_forge_runtime._optix_adapters import bundled_optix_adapters
    except ModuleNotFoundError as exc:
        if exc.name not in ("taichi_forge_runtime", "taichi_forge_runtime._optix_adapters"):
            raise
    else:
        return tuple(str(path) for path in bundled_optix_adapters())
    # A monolithic source build can run without a separate Runtime distribution.
    candidates = []
    seen = set()
    roots = _runtime_package_roots()
    for optix_abi in reversed(SUPPORTED_OPTIX_ABIS):
        for root in roots:
            directory = root / "_lib" / "hardware_providers"
            candidate = directory / _provider_filename(optix_abi)
            key = os.path.normcase(str(candidate))
            if key not in seen and candidate.is_file():
                candidates.append(str(candidate))
                seen.add(key)
    return tuple(candidates)


class _ProviderInfo(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("provider_abi_version", ctypes.c_uint32),
        ("optix_abi_version", ctypes.c_uint32),
        ("optix_version", ctypes.c_uint32),
        ("features", ctypes.c_uint64),
        ("provider_name", ctypes.c_char_p),
        ("build_identity", ctypes.c_char_p),
    ]


class _ContextDesc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("device_ordinal", ctypes.c_uint32),
        ("cuda_context", ctypes.c_uint64),
        ("validation_mode", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("runtime_library_path", ctypes.c_char_p),
    ]


class _TriangleSceneDesc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("vertex_count", ctypes.c_uint32),
        ("triangle_count", ctypes.c_uint32),
        ("allow_update", ctypes.c_uint32),
        ("vertices", ctypes.c_uint64),
        ("indices", ctypes.c_uint64),
        ("cuda_stream", ctypes.c_uint64),
    ]


class _TraceDesc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("ray_count", ctypes.c_uint32),
        ("rays", ctypes.c_uint64),
        ("hits", ctypes.c_uint64),
        ("cuda_stream", ctypes.c_uint64),
    ]


class _SceneMemory(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("gas_bytes", ctypes.c_uint64),
        ("ias_bytes", ctypes.c_uint64),
        ("build_update_scratch_bytes", ctypes.c_uint64),
        ("instance_bytes", ctypes.c_uint64),
        ("launch_params_bytes", ctypes.c_uint64),
        ("shared_pipeline_sbt_bytes", ctypes.c_uint64),
    ]


class _TypedTraceDesc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("ray_count", ctypes.c_uint32),
        ("rays", ctypes.c_uint64),
        ("hits", ctypes.c_uint64),
        ("hit_indices", ctypes.c_uint64),
        ("cuda_stream", ctypes.c_uint64),
    ]


class _AlphaTraceDesc(ctypes.Structure):
    _fields_ = _TypedTraceDesc._fields_ + [
        ("masks", ctypes.c_uint64),
        ("launch_params", ctypes.c_uint64),
        ("mask_count", ctypes.c_uint32),
        ("any_hit", ctypes.c_uint32),
    ]


class _FaceTraceDesc(ctypes.Structure):
    _fields_ = _AlphaTraceDesc._fields_ + [
        ("faces", ctypes.c_uint64),
        ("face_count", ctypes.c_uint32),
        ("occlusion", ctypes.c_uint32),
    ]


class _FaceRule(ctypes.Structure):
    _fields_ = [("primitives", ctypes.c_uint64), ("mode", ctypes.c_uint32), ("reserved", ctypes.c_uint32)]


class _AlphaMask(ctypes.Structure):
    _fields_ = [
        ("uvs", ctypes.c_uint64),
        ("indices", ctypes.c_uint64),
        ("texture", ctypes.c_uint64),
        ("cutoff", ctypes.c_float),
        ("channel", ctypes.c_uint32),
    ]


class _InstanceDesc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("gas", ctypes.c_void_p),
        ("transform", ctypes.c_float * 12),
        ("custom_index", ctypes.c_uint32),
        ("visibility_mask", ctypes.c_uint32),
    ]


class _InstanceSceneDesc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("instance_count", ctypes.c_uint32),
        ("allow_update", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("instances", ctypes.POINTER(_InstanceDesc)),
        ("cuda_stream", ctypes.c_uint64),
    ]


class _InstanceUpdateDesc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("instance_count", ctypes.c_uint32),
        ("transforms", ctypes.c_uint64),
        ("cuda_stream", ctypes.c_uint64),
    ]


_ProbeRuntime = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_char_p)
_CreateContext = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.POINTER(_ContextDesc), ctypes.POINTER(ctypes.c_void_p)
)
_DestroyContext = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)
_CreateScene = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.POINTER(_TriangleSceneDesc),
    ctypes.POINTER(ctypes.c_void_p),
)
_UpdateScene = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(_TriangleSceneDesc)
)
_Trace = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(_TraceDesc))
_GetSceneMemory = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(_SceneMemory)
)
_DestroyScene = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)
_PrepareTyped = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)
_TraceTyped = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(_TypedTraceDesc)
)
_CreateTriangleGas = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.POINTER(_TriangleSceneDesc),
    ctypes.POINTER(ctypes.c_void_p),
)
_UpdateTriangleGas = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(_TriangleSceneDesc)
)
_GetTriangleGasMemory = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(_SceneMemory)
)
_DestroyTriangleGas = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)
_CreateInstanceScene = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.POINTER(_InstanceSceneDesc),
    ctypes.POINTER(ctypes.c_void_p),
)
_UpdateInstanceScene = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(_InstanceUpdateDesc)
)
_TraceInstanceScene = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(_TraceDesc)
)
_TraceInstanceSceneTyped = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(_TypedTraceDesc)
)
_GetInstanceSceneMemory = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(_SceneMemory)
)
_DestroyInstanceScene = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)
_GetLastError = ctypes.CFUNCTYPE(
    ctypes.c_size_t, ctypes.POINTER(ctypes.c_char), ctypes.c_size_t
)
_TraceAlpha = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(_AlphaTraceDesc)
)
_CreateMicromapGas = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.POINTER(_TriangleSceneDesc),
    ctypes.POINTER(_MicromapDesc),
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.POINTER(_MicromapMemory),
)


class _ProviderApi(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("provider_abi_version", ctypes.c_uint32),
        ("info", _ProviderInfo),
        ("probe_runtime", _ProbeRuntime),
        ("create_context", _CreateContext),
        ("destroy_context", _DestroyContext),
        ("create_triangle_scene", _CreateScene),
        ("update_triangle_scene", _UpdateScene),
        ("trace", _Trace),
        ("get_scene_memory", _GetSceneMemory),
        ("destroy_triangle_scene", _DestroyScene),
        ("get_last_error", _GetLastError),
        ("prepare_typed", _PrepareTyped),
        ("trace_typed", _TraceTyped),
        ("create_triangle_gas", _CreateTriangleGas),
        ("update_triangle_gas", _UpdateTriangleGas),
        ("get_triangle_gas_memory", _GetTriangleGasMemory),
        ("destroy_triangle_gas", _DestroyTriangleGas),
        ("create_instance_scene", _CreateInstanceScene),
        ("update_instance_scene", _UpdateInstanceScene),
        ("trace_instance_scene", _TraceInstanceScene),
        ("trace_instance_scene_typed", _TraceInstanceSceneTyped),
        ("get_instance_scene_memory", _GetInstanceSceneMemory),
        ("destroy_instance_scene", _DestroyInstanceScene),
        ("prepare_alpha", _PrepareTyped),
        ("trace_alpha", _TraceAlpha),
        ("trace_instance_alpha", _TraceAlpha),
        ("create_triangle_gas_micromap", _CreateMicromapGas),
        ("trace_instance_micromap", _TraceAlpha),
        ("get_program_api", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p)),
        (
            "create_instance_scene_sbt",
            ctypes.CFUNCTYPE(
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.POINTER(_InstanceSceneDesc),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_void_p),
            ),
        ),
        (
            "prepare_instance_sbt",
            ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64)),
        ),
        ("trace_occlusion", _TraceAlpha),
        ("trace_instance_occlusion", _TraceAlpha),
        ("trace_instance_micromap_occlusion", _TraceAlpha),
        ("prepare_faces", _PrepareTyped),
        ("trace_faces", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(_FaceTraceDesc))),
        ("trace_instance_faces", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(_FaceTraceDesc))),
    ]


@dataclass(frozen=True)
class _LoadedApi:
    library: object
    path: str
    api: _ProviderApi


def _decode(value):
    return "" if not value else value.decode("utf-8", errors="replace")


def _provider_error(api):
    required = int(api.get_last_error(None, 0))
    if required <= 1:
        return "optional OptiX provider call failed"
    buffer = ctypes.create_string_buffer(required)
    api.get_last_error(buffer, required)
    return buffer.value.decode("utf-8", errors="replace")


def _check_api(api):
    if api.struct_size < _ProviderApi.prepare_typed.offset:
        raise RuntimeError("OptiX provider returned a truncated Forge API table")
    if api.provider_abi_version != PROVIDER_ABI_VERSION:
        raise RuntimeError("OptiX provider returned a mismatched Forge ABI")
    if api.info.struct_size < ctypes.sizeof(_ProviderInfo):
        raise RuntimeError("OptiX provider returned truncated identity facts")
    if api.info.provider_abi_version != PROVIDER_ABI_VERSION:
        raise RuntimeError("OptiX provider identity uses a mismatched Forge ABI")
    if api.info.optix_abi_version not in SUPPORTED_OPTIX_ABIS:
        raise RuntimeError(
            "OptiX provider SDK ABI is outside Forge's bundled adapter range"
        )
    if int(api.info.features) & _REQUIRED_FEATURES != _REQUIRED_FEATURES:
        raise RuntimeError("OptiX provider does not implement the complete ray ABI")
    for name in (
        "probe_runtime",
        "create_context",
        "destroy_context",
        "create_triangle_scene",
        "update_triangle_scene",
        "trace",
        "get_scene_memory",
        "destroy_triangle_scene",
        "get_last_error",
    ):
        if not bool(getattr(api, name)):
            raise RuntimeError(f"OptiX provider is missing ABI entry {name}")
    if int(api.info.features) & (_FACE_FILTER_TYPED | _FACE_FILTER_OCCLUSION):
        if not all(_api_has(api, name) for name in ("prepare_faces", "trace_faces", "trace_instance_faces")):
            raise RuntimeError("OptiX face-filter feature table is truncated or incomplete")


def _supported_features(api):
    bits = int(api.info.features)
    return tuple(name for name, mask in _OPTIONAL_FEATURE_REQUIREMENTS.items() if bits & mask == mask)


def _api_has(api, name):
    return int(api.struct_size) >= getattr(_ProviderApi, name).offset + ctypes.sizeof(
        ctypes.c_void_p
    ) and bool(getattr(api, name))


def _require_instance_api(api):
    if int(api.info.features) & _INSTANCE_FEATURES != _INSTANCE_FEATURES:
        raise TaichiRuntimeError(
            "OptiX adapter does not support shared GAS instance scenes; "
            "use a newer Forge adapter"
        )
    for name in (
        "create_triangle_gas",
        "update_triangle_gas",
        "get_triangle_gas_memory",
        "destroy_triangle_gas",
        "create_instance_scene",
        "update_instance_scene",
        "trace_instance_scene",
        "trace_instance_scene_typed",
        "get_instance_scene_memory",
        "destroy_instance_scene",
    ):
        if not _api_has(api, name):
            raise TaichiRuntimeError(
                "OptiX adapter instance feature table is truncated or incomplete"
            )


def _load_library(path):
    return ctypes.CDLL(path)


def _query_provider(path):
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError("OptiX provider path must be a string or path-like value")
    resolved = str(Path(path).expanduser().resolve())
    library = _load_library(resolved)
    try:
        query = getattr(library, PROVIDER_QUERY_SYMBOL)
    except AttributeError as exc:
        raise RuntimeError("OptiX provider query symbol is missing") from exc
    query.argtypes = [
        ctypes.c_uint32,
        ctypes.c_size_t,
        ctypes.POINTER(_ProviderApi),
    ]
    query.restype = ctypes.c_int
    api = _ProviderApi()
    result = int(
        query(PROVIDER_ABI_VERSION, ctypes.sizeof(_ProviderApi), ctypes.byref(api))
    )
    if result != _SUCCESS:
        message = (
            _provider_error(api)
            if bool(api.get_last_error)
            else f"provider query failed with result {result}"
        )
        raise RuntimeError(message)
    _check_api(api)
    return _LoadedApi(library, resolved, api)


def _resolved_path(path):
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError("OptiX library path must be a string or path-like value")
    return str(Path(path).expanduser().resolve())


def _provider_and_runtime_candidates(library_path=None):
    runtime_path = os.environ.get("TAICHI_FORGE_OPTIX_LIBRARY") or None
    if library_path is not None:
        runtime_path = _resolved_path(library_path)
    if runtime_path:
        runtime_path = _resolved_path(runtime_path)
    return _bundled_provider_candidates(), runtime_path, "forge_runtime_wheel"


def _provider_candidates_for_load(library_path=None, provider_path=None):
    candidates, runtime_path, provider_source = _provider_and_runtime_candidates(
        library_path
    )
    if provider_path is not None:
        candidates = (_resolved_path(provider_path),)
        provider_source = "explicit_adapter_path"
    return candidates, runtime_path, provider_source


def _runtime_library_argument(runtime_path):
    return None if runtime_path is None else os.fsencode(runtime_path)


def _format_optix_version(value):
    value = int(value)
    return f"{value // 10000}.{(value // 100) % 100}.{value % 100}"


def probe_provider(path=None):
    """Probe bundled adapters and the vendor runtime without retaining them."""

    native_facts = {
        "probe_policy": "transient_adapter_and_vendor_runtime_query",
        "provider_enablement_changed": False,
        "provider_selection_changed": False,
        "execution_qualified": False,
        "supported_optix_abi_versions": SUPPORTED_OPTIX_ABIS,
    }
    result = {
        "provider_id": "optix",
        "external_component_probed": False,
        "discovery": "missing",
        "unavailable_reason": "bundled_provider_adapter_not_installed",
        "provider_abi": PROVIDER_ABI_NAME,
        "provider_version": None,
        "last_error": None,
        "failure_scope": None,
        "native_facts": native_facts,
    }
    try:
        candidates, runtime_path, provider_source = _provider_and_runtime_candidates(
            path
        )
    except (OSError, TypeError, ValueError) as exc:
        result.update(
            discovery="incompatible",
            unavailable_reason="library_path_resolution_failed",
            last_error=str(exc) or type(exc).__name__,
            failure_scope="provider",
        )
        return result
    native_facts.update(
        provider_source=provider_source,
        vendor_library_candidate=runtime_path or "system_default",
        provider_candidates=tuple(candidates),
    )
    if not candidates:
        return result
    result["external_component_probed"] = True
    failures = []
    for candidate in candidates:
        try:
            loaded = _query_provider(candidate)
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
            failures.append(f"{candidate}: {str(exc) or type(exc).__name__}")
            continue
        status = int(loaded.api.probe_runtime(_runtime_library_argument(runtime_path)))
        if status != _SUCCESS:
            failures.append(f"{candidate}: {_provider_error(loaded.api)}")
            if status == _UNSUPPORTED_DRIVER_ABI:
                continue
            break
        info = loaded.api.info
        result.update(
            discovery="present",
            unavailable_reason="execution_not_qualified",
            provider_version=_format_optix_version(info.optix_version),
        )
        native_facts.update(
            library_candidate=loaded.path,
            library_loaded_transiently=True,
            runtime_probe_only=True,
            context_created=False,
            vendor_runtime_abi_compatible=True,
            optix_abi_version=int(info.optix_abi_version),
            optix_version=int(info.optix_version),
            provider_name=_decode(info.provider_name),
            build_identity=_decode(info.build_identity),
            feature_bits=int(info.features),
            supported_features=_supported_features(loaded.api),
            program_feature_advertised=bool(int(info.features) & (1 << 14)),
        )
        if failures:
            native_facts["rejected_newer_candidates"] = tuple(failures)
        return result
    result.update(
        discovery="incompatible",
        unavailable_reason="no_compatible_optix_provider",
        last_error="; ".join(failures),
        failure_scope="provider",
    )
    native_facts["library_loaded_transiently"] = False
    return result


def passive_status():
    loaded = tuple(provider for provider in _loaded_providers if not provider.closed)
    native_facts = {
        "status_policy": "passive_loaded_optix_plugins",
        "external_component_probed": False,
        "provider_enablement_changed": False,
        "provider_selection_changed": False,
        "loaded_provider_count": len(loaded),
        "program_feature_advertised": any(int(provider.identity["feature_bits"]) & (1 << 14) for provider in loaded),
    }
    if not loaded:
        return {
            "provider_id": "optix",
            "library_loaded": False,
            "provider_abi": PROVIDER_ABI_NAME,
            "provider_version": None,
            "native_facts": native_facts,
        }
    provider = loaded[0]
    native_facts.update(provider.identity)
    return {
        "provider_id": "optix",
        "library_loaded": True,
        "provider_abi": PROVIDER_ABI_NAME,
        "provider_version": provider.identity["provider_version"],
        "native_facts": native_facts,
    }


def _ray_storage(value, width, dtypes, name, *, access="readwrite"):
    description = describe_storage(value, access=access)
    descriptor = description.descriptor
    if descriptor is None or not description.supported:
        raise TaichiRuntimeError(f"OptiX ray {name} requires canonical dense storage")
    shape = tuple(descriptor.index_shape)
    element_shape = tuple(descriptor.element_shape)
    if descriptor.scalar_type not in dtypes:
        raise TaichiRuntimeError(f"OptiX ray {name} must use dtype {dtypes}")
    if width == 1 and element_shape == () and len(shape) == 1:
        count = shape[0]
    elif element_shape == () and len(shape) == 2 and shape[1] == width:
        count = shape[0]
    elif element_shape == (width,) and len(shape) == 1:
        count = shape[0]
    else:
        raise TaichiRuntimeError(
            f"OptiX ray {name} must have "
            + ("scalar shape (N,) or " if width == 1 else "")
            + f"scalar shape (N, {width}) or "
            f"AOS vector-{width} shape (N,)"
        )
    if count <= 0:
        raise TaichiRuntimeError(f"OptiX ray {name} must not be empty")
    return description, count


_IDENTITY_TRANSFORM_3X4 = (
    1.0,
    0.0,
    0.0,
    0.0,
    0.0,
    1.0,
    0.0,
    0.0,
    0.0,
    0.0,
    1.0,
    0.0,
)


def _normalize_instance_transform(transform):
    try:
        values = tuple(transform)
    except TypeError as exc:
        raise TypeError("OptiX instance transform must be iterable") from exc
    if len(values) == 3 and all(hasattr(row, "__iter__") for row in values):
        values = tuple(value for row in values for value in row)
    if len(values) != 12:
        raise ValueError("OptiX instance transform must be a row-major 3x4 matrix")
    try:
        values = tuple(float(value) for value in values)
    except (TypeError, ValueError) as exc:
        raise TypeError("OptiX instance transform must be numeric") from exc
    if not all(math.isfinite(value) for value in values):
        raise ValueError("OptiX instance transform must be finite")
    values = tuple(float(ctypes.c_float(value).value) for value in values)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("OptiX instance transform must be finite in f32")
    a, b, c, _, d, e, f, _, g, h, i, _ = values
    determinant = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if not math.isfinite(determinant) or determinant == 0.0:
        raise ValueError("OptiX instance transform upper 3x3 must be invertible")
    return values


def _invoke_checked(api, function, *args):
    if int(function(*args)) != _SUCCESS:
        raise TaichiRuntimeError(_provider_error(api))


def _invoke_cold(program, function, *args):
    # Context creation/destruction must use the same owned CUDA context as
    # prepared calls, even when this thread currently has none or a foreign one.
    # These cold calls enqueue no replay work and need no submission commit.
    scope = program._begin_external_cuda_submission()
    try:
        return function(*args)
    finally:
        del scope


@dataclass(frozen=True)
class _PreparedOptixCall:
    owner: object
    storage: object
    call: object
    owners: tuple

    def __call__(self):
        self.owner._validate_lifetime()
        with hardware_failure_phase("provider_execution_failure"):
            self.owner._runtime_prog._invoke_external_cuda_prepared(
                self.storage, self.call
            )


def _prepare_storage(owner, values, descriptions, writable, textures=()):
    packet = owner._runtime_prog._prepare_external_cuda_storage(
        tuple(item.descriptor for item in descriptions),
        writable,
        tuple(texture.tex for texture in textures),
    )
    owners = (
        *values,
        *descriptions,
        *(value.arr for value in values if isinstance(value, Ndarray)),
        *textures,
    )
    return packet, owners


class OptixProvider:
    """Owner of one bundled OptiX adapter and CUDA context view.

    ``required_features`` filters candidate adapters before context creation.
    Names include program, typed_hits, instances, alpha_mask, alpha_mask_lod, opacity_micromap,
    instance_sbt_offset, occlusion, face_filter_typed, face_filter_occlusion,
    face_filter_per_primitive and face_filter_alpha. Use ("program",) for programmable PTX; default empty
    preserves legacy batch selection. Features never bypass runtime ABI checks.
    An explicit provider_path is not silently replaced by another adapter.
    """

    def __init__(self, library_path=None, *, validation=False, provider_path=None, required_features=()):
        program = impl.get_runtime().prog
        if program is None or active_backend() != "cuda":
            raise TaichiRuntimeError(
                "OptixProvider requires an initialized Taichi CUDA runtime"
            )
        if not isinstance(validation, bool):
            raise TypeError("validation must be a bool")
        if isinstance(required_features, str):
            raise TypeError("required_features must be a sequence of feature names")
        required_features = tuple(required_features)
        if any(not isinstance(name, str) or name not in _OPTIONAL_FEATURE_REQUIREMENTS for name in required_features):
            raise ValueError("unknown OptiX required feature")
        required_features = tuple(sorted(set(required_features)))
        required_mask = 0
        for name in required_features:
            required_mask |= _OPTIONAL_FEATURE_REQUIREMENTS[name]
        with hardware_failure_phase("provider_load_failure"):
            candidates, runtime_path, provider_source = (
                _provider_candidates_for_load(library_path, provider_path)
            )
            if not candidates:
                raise TaichiRuntimeError(
                    "Forge runtime wheel does not contain an OptiX provider adapter"
                )
        self._definition = NativeDefinition("optix", "context", dict(validation=validation))
        failures = []
        attempted = []
        for candidate in candidates:
            with hardware_failure_phase("provider_load_failure"):
                try:
                    loaded = _query_provider(candidate)
                except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
                    failures.append(f"{candidate}: {exc}")
                    continue
                if int(loaded.api.info.features) & required_mask != required_mask:
                    failures.append(f"{candidate}: missing required features {required_features}")
                    continue
            with hardware_failure_phase("provider_plan_failure"):
                attempted.append(loaded.path)
                context = ctypes.c_void_p()
                desc = _ContextDesc(
                    ctypes.sizeof(_ContextDesc), 0, 0, int(validation), 0,
                    _runtime_library_argument(runtime_path),
                )
                result = int(_invoke_cold(
                    program, loaded.api.create_context, ctypes.byref(desc), ctypes.byref(context)
                ))
                if result == _SUCCESS and context.value:
                    break
                message = _provider_error(loaded.api)
                if result != _UNSUPPORTED_DRIVER_ABI:
                    raise TaichiRuntimeError(f"{candidate}: {message}")
                failures.append(f"{candidate}: {message}")
        else:
            phase = "provider_plan_failure" if attempted else "provider_load_failure"
            with hardware_failure_phase(phase):
                raise TaichiRuntimeError("no compatible OptiX provider adapter: " + "; ".join(failures))
        self._loaded = loaded
        self._context = context
        self._runtime_prog = program
        self._runtime_generation = int(impl.runtime_generation())
        self.required_features = required_features
        self._scenes = weakref.WeakSet()
        self._gases = weakref.WeakSet()
        self._programs = weakref.WeakSet()
        self._typed_prepared = False
        self._alpha_prepared = False
        self._faces_prepared = False
        self.features = frozenset(_supported_features(loaded.api))
        self._shared_pipeline_sbt_bytes = 0
        info = loaded.api.info
        self.identity = MappingProxyType(
            {
                "library_candidate": loaded.path,
                "vendor_library_candidate": runtime_path or "system_default",
                "provider_source": provider_source,
                "provider_candidates_attempted": tuple(attempted),
                "provider_abi": PROVIDER_ABI_NAME,
                "provider_version": _format_optix_version(info.optix_version),
                "optix_abi_version": int(info.optix_abi_version),
                "optix_version": int(info.optix_version),
                "provider_name": _decode(info.provider_name),
                "build_identity": _decode(info.build_identity),
                "feature_bits": int(info.features),
                "supported_features": tuple(sorted(self.features)),
            }
        )
        _loaded_providers.add(self)
        impl.get_runtime().register_runtime_object(self)

    @property
    def _validation(self):
        return self._definition.parameters["validation"]

    @property
    def closed(self):
        return self._context is None

    def _graph_provider_memory_report(self):
        resident = not self.closed and runtime_generation_matches(self)
        return make_memory_report(
            "optix_context", "cuda",
            (
                HardwareMemoryComponent(
                    "shared_pipeline_sbt", self._shared_pipeline_sbt_bytes,
                    True, "runtime", "provider", resident=resident,
                ),
                HardwareMemoryComponent(
                    "optix_driver_context_state", None, False, "runtime", "driver",
                    resident=resident,
                ),
            ),
            lifecycle_state="closed" if self.closed else "ready" if resident else "runtime_invalid",
            ownership_scope="provider_context_shared_across_scenes_and_gases",
        )

    def triangle_scene(self, vertices, indices, *, allow_update=True):
        self._validate_lifetime()
        return OptixTriangleScene(self, vertices, indices, allow_update=allow_update)

    def program(self, modules, **options):
        """Create a managed programmable pipeline from explicit PTX artifacts."""
        from taichi_forge.hardware._optix_program import OptixProgram

        return OptixProgram(self, modules, **options)

    def triangle_gas(
        self, vertices, indices, *, allow_update=True, opacity_micromap=None
    ):
        """Create one independently retained triangle GAS for IAS reuse."""

        self._validate_lifetime()
        _require_instance_api(self._loaded.api)
        return OptixTriangleGAS(
            self,
            vertices,
            indices,
            allow_update=allow_update,
            opacity_micromap=opacity_micromap,
        )

    def instance_scene(self, instances, *, allow_update=True):
        """Create a fixed-topology IAS, retaining every referenced GAS."""

        self._validate_lifetime()
        _require_instance_api(self._loaded.api)
        return OptixInstanceScene(self, instances, allow_update=allow_update)

    def _prepare_typed(self, scene):
        self._validate_lifetime()
        if self._typed_prepared:
            return
        api = self._loaded.api
        if (
            not _api_has(api, "prepare_typed")
            or not _api_has(api, "trace_typed")
            or not int(api.info.features) & _TYPED_HITS
        ):
            raise TaichiRuntimeError(
                "OptiX adapter does not support typed hits; use a newer Forge adapter"
            )
        with hardware_failure_phase("provider_plan_failure"):
            # The existing submission gate also orders explicit scene/context
            # close against this cold adapter preparation; no work is replayed.
            scope = self._runtime_prog._begin_external_cuda_submission()
            try:
                scene._validate_lifetime()
                _invoke_checked(api, api.prepare_typed, self._context)
                memory = _SceneMemory()
                memory.struct_size = ctypes.sizeof(memory)
                _invoke_checked(
                    api,
                    scene._memory_function,
                    scene._scene,
                    ctypes.byref(memory),
                )
                self._shared_pipeline_sbt_bytes = int(memory.shared_pipeline_sbt_bytes)
            finally:
                del scope
        self._typed_prepared = True

    def _validate_lifetime(self):
        if self._context is None:
            raise TaichiRuntimeError("OptixProvider has been closed")
        validate_runtime_generation(
            self, "OptixProvider belongs to a previous Taichi runtime generation"
        )

    def _prepare_alpha(self, scene):
        self._validate_lifetime()
        if self._alpha_prepared:
            return
        api = self._loaded.api
        if not int(api.info.features) & _ALPHA_MASK or not all(
            _api_has(api, name)
            for name in ("prepare_alpha", "trace_alpha", "trace_instance_alpha")
        ):
            raise TaichiRuntimeError(
                "OptiX adapter does not support alpha masks; use a newer Forge adapter"
            )
        with hardware_failure_phase("provider_plan_failure"):
            scope = self._runtime_prog._begin_external_cuda_submission()
            try:
                scene._validate_lifetime()
                _invoke_checked(api, api.prepare_alpha, self._context)
                memory = _SceneMemory()
                memory.struct_size = ctypes.sizeof(memory)
                _invoke_checked(
                    api, scene._memory_function, scene._scene, ctypes.byref(memory)
                )
                self._shared_pipeline_sbt_bytes = int(memory.shared_pipeline_sbt_bytes)
            finally:
                del scope
        self._alpha_prepared = True

    def _prepare_faces(self, scene):
        self._validate_lifetime()
        if self._faces_prepared:
            return
        api = self._loaded.api
        if not int(api.info.features) & (_FACE_FILTER_TYPED | _FACE_FILTER_OCCLUSION) or not all(
            _api_has(api, name) for name in ("prepare_faces", "trace_faces", "trace_instance_faces")
        ):
            raise TaichiRuntimeError("OptiX adapter does not support face filtering; use a newer Forge adapter")
        with hardware_failure_phase("provider_plan_failure"):
            scope = self._runtime_prog._begin_external_cuda_submission()
            try:
                scene._validate_lifetime()
                _invoke_checked(api, api.prepare_faces, self._context)
                memory = _SceneMemory()
                memory.struct_size = ctypes.sizeof(memory)
                _invoke_checked(api, scene._memory_function, scene._scene, ctypes.byref(memory))
                self._shared_pipeline_sbt_bytes = int(memory.shared_pipeline_sbt_bytes)
            finally:
                del scope
        self._faces_prepared = True

    def close(self):
        if self._context is None:
            return None
        live = tuple(scene for scene in self._scenes if not scene.closed)
        live_gases = tuple(gas for gas in self._gases if not gas.closed)
        if any(not program.closed for program in self._programs):
            raise TaichiRuntimeError("close OptiX programs before their provider")
        if live or live_gases:
            raise TaichiRuntimeError(
                "OptixProvider cannot close while triangle scenes are live or "
                "shared acceleration structures are live"
            )
        context = self._context
        if runtime_generation_matches(self):
            self._runtime_prog.synchronize()
            result = int(_invoke_cold(
                self._runtime_prog, self._loaded.api.destroy_context, context
            ))
            if result != _SUCCESS:
                raise TaichiRuntimeError(_provider_error(self._loaded.api))
        self._context = None
        return None

    destroy = close

    def _invalidate_runtime(self):
        # Runtime invalidation runs before native Program finalization. Retire
        # launch -> pipeline -> IAS/scene -> GAS -> context, never after CUDA
        # resources have already been torn down. Explicit close keeps its
        # existing fail-closed child ownership contract.
        for program in tuple(self._programs):
            program.close()
        for scene in tuple(self._scenes):
            scene.close()
        for gas in tuple(self._gases):
            gas.close()
        self.close()

    def __enter__(self):
        self._validate_lifetime()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False


@dataclass(frozen=True)
class OptixFaceRuleTable:
    """Read-only i32/u32 binding in GAS primitive order: 0 two-sided, 1 front-only.

    Instances may bind different tables even when sharing the same GAS.
    Passing one table directly as face_rules (rather than inside a tuple)
    concatenates every instance's primitives in instance ordinal order. The
    scene determines the partitions; repeated GAS instances each have a slice.
    Contents must remain fixed while a prepared query/Graph binding is in use.
    Rebind new storage at a cold boundary to change rules. There is no device
    readback or per-launch content validation.
    """

    binding: str

    def __post_init__(self):
        if not isinstance(self.binding, str) or not self.binding:
            raise ValueError("OptiX face table binding must be a nonempty name")


@dataclass(frozen=True)
class OptixAlphaMask:
    """One instance's alpha rule using named UV and Texture Graph bindings.

    UVs are packed f32 pairs per GAS vertex. Use a managed CUDA 2D r8, rgba8,
    r32f or rgba32f texture. Single-channel formats require channel=0.
    A candidate passes when the sampled channel (UNORM bytes divided by 255)
    is >= cutoff. The caller supplies a fixed lod in [0, mip_levels - 1].
    Initialize the mip chain before use. Sampler clamps and filtering apply,
    including fractional LOD. Traversal does not estimate derivatives.
    Opacity micromaps only support the original single-level float masks.
    UV axes match Texture.sample_lod, including non-square uploads. UV values
    must be finite; GAS triangle indices must remain unchanged. Update UV or
    texel values in place using normal device ordering; replace resources by
    rebinding. None entries in the query's mask tuple accept unconditionally,
    but still participate in the filtered traversal (not the opaque fast path).
    """

    uvs: str
    texture: str
    cutoff: float = 0.5
    channel: int = 3
    lod: float = 0.0

    def __post_init__(self):
        if any(
            not isinstance(name, str) or not name for name in (self.uvs, self.texture)
        ):
            raise ValueError("OptiX alpha bindings must be nonempty names")
        if self.uvs == self.texture:
            raise ValueError("OptiX UV and texture bindings must differ")
        if isinstance(self.cutoff, bool) or not isinstance(self.cutoff, (float, int)):
            raise TypeError("OptiX alpha cutoff must be a real number")
        if not math.isfinite(self.cutoff) or not 0 <= self.cutoff <= 1:
            raise ValueError("OptiX alpha cutoff must be finite and in [0, 1]")
        if isinstance(self.channel, bool) or not isinstance(self.channel, int):
            raise TypeError("OptiX alpha channel must be an integer")
        if not 0 <= self.channel <= 3:
            raise ValueError("OptiX alpha channel must be in [0, 3]")
        object.__setattr__(self, "cutoff", float(ctypes.c_float(self.cutoff).value))
        if isinstance(self.lod, bool) or not isinstance(self.lod, (float, int)):
            raise TypeError("OptiX alpha LOD must be a real number")
        try:
            lod = ctypes.c_float(self.lod).value
        except OverflowError as exc:
            raise ValueError("OptiX alpha LOD must fit f32") from exc
        if not math.isfinite(lod) or self.lod < 0:
            raise ValueError("OptiX alpha LOD must be finite and nonnegative")
        object.__setattr__(self, "lod", lod)

    def _validate_texture(self, texture, recording):
        from taichi_forge._lib import core

        fmt, shape, levels, _ = texture._creation_metadata
        scalar = fmt in (core.Format.r8, core.Format.r32f)
        if len(shape) != 2 or not (scalar or fmt in (core.Format.rgba8, core.Format.rgba32f)):
            raise TaichiRuntimeError("OptiX alpha requires a 2D r8/rgba8/r32f/rgba32f texture")
        if scalar and self.channel != 0:
            raise ValueError("OptiX single-channel alpha textures require channel=0")
        if self.lod > levels - 1:
            raise ValueError("OptiX alpha LOD is outside the texture mip chain")
        if recording._micromap and (levels > 1 or fmt in (core.Format.r8, core.Format.rgba8)):
            raise ValueError("OptiX normalized or mipmapped masks cannot use opacity micromaps")
        if levels > 1 and not int(recording.scene.provider._loaded.api.info.features) & _ALPHA_MASK_LOD:
            raise TaichiRuntimeError("OptiX adapter does not support alpha mask LOD")


@instrument_hardware_recording("ray.query.batch.optix")
class OptixRayQueryRecording(BackendCommandRecording):
    """One runtime-ordered OptiX launch against a fixed scene generation.

    An optional scene_binding exposes that owner as a normal Graph resource
    port. Component capture can bind a consumer scene through the same port.
    """

    def _export_aot(self, context):
        from ._aot_optix import export_query

        return export_query(self, context)

    def _capture_component(self, capture):
        from ._component_ray import capture_optix_query
        return capture_optix_query(self, capture)

    def __init__(
        self,
        scene,
        ray_count,
        *,
        rays="rays",
        hits="hits",
        hit_indices=None,
        alpha_masks=None,
        face_rules=None,
        any_hit=False,
        graph_fixed_query=True,
        scene_binding=None,
        _occlusion=False,
    ):
        if not isinstance(graph_fixed_query, bool):
            raise TypeError("OptiX graph_fixed_query must be a bool")
        self.graph_fixed_query = graph_fixed_query
        if not isinstance(scene, (OptixTriangleScene, OptixInstanceScene)):
            raise TypeError("OptiX ray query recording requires an OptiX scene")
        if _occlusion:
            api = scene.provider._loaded.api
            if not int(api.info.features) & _COMPACT_OCCLUSION or not all(
                _api_has(api, name)
                for name in ("trace_occlusion", "trace_instance_occlusion", "trace_instance_micromap_occlusion")
            ):
                raise TaichiRuntimeError("OptiX adapter does not support compact occlusion; use a newer Forge adapter")
            if hit_indices is not None or not any_hit:
                raise ValueError("Compact occlusion requires one output and first-hit traversal")
        if (
            isinstance(ray_count, bool)
            or not isinstance(ray_count, int)
            or not 1 <= ray_count <= 0xFFFFFFFF
        ):
            raise ValueError("OptiX ray count must be in [1, UINT32_MAX]")
        names = (rays, hits) if hit_indices is None else (rays, hits, hit_indices)
        if any(not isinstance(name, str) or not name for name in names):
            raise ValueError("OptiX ray bindings must be nonempty strings")
        if len(set(names)) != len(names):
            raise ValueError("OptiX ray bindings must be unique")
        if not isinstance(any_hit, bool):
            raise TypeError("OptiX any_hit must be a bool")
        micromap = isinstance(scene, OptixInstanceScene) and scene._has_micromaps
        if any_hit and not _occlusion and alpha_masks is None:
            # Legacy adapters encode first-accepted traversal in the extended
            # query ABI and require one (possibly empty) mask per instance.
            count = scene.instance_count if isinstance(scene, OptixInstanceScene) else 1
            alpha_masks = (None,) * count
        face_names = []
        flat_face_table = face_rules if isinstance(face_rules, OptixFaceRuleTable) else None
        if flat_face_table is not None:
            count = scene.instance_count if isinstance(scene, OptixInstanceScene) else 1
            face_rules = (flat_face_table,) * count
        if face_rules is not None:
            if isinstance(face_rules, str):
                raise TypeError("OptiX face_rules must be a sequence in instance order")
            face_rules = tuple(face_rules)
            count = scene.instance_count if isinstance(scene, OptixInstanceScene) else 1
            if len(face_rules) != count:
                raise ValueError("OptiX face rules must match the instance count")
            for rule in face_rules:
                if isinstance(rule, OptixFaceRuleTable):
                    face_names.append(rule.binding)
                elif not isinstance(rule, str) or rule not in ("two_sided", "front_only"):
                    raise ValueError("OptiX face rules require two_sided, front_only or OptixFaceRuleTable")
            if all(rule == "two_sided" for rule in face_rules):
                face_rules = None
            else:
                if hit_indices is None and not _occlusion:
                    raise ValueError("OptiX face rules require typed hits or compact occlusion")
                if micromap:
                    raise ValueError("OptiX face filtering with opacity micromaps is unsupported")
                needed = _FACE_FILTER_OCCLUSION if _occlusion else _FACE_FILTER_TYPED
                if face_names:
                    needed |= _FACE_FILTER_PER_PRIMITIVE
                api = scene.provider._loaded.api
                if int(api.info.features) & needed != needed or not all(
                    _api_has(api, name) for name in ("prepare_faces", "trace_faces", "trace_instance_faces")
                ):
                    raise TaichiRuntimeError("OptiX adapter does not support the requested face filtering")
        if micromap:
            if hit_indices is None and not _occlusion:
                raise ValueError("OptiX OMM scenes require typed queries")
            if alpha_masks is None:
                # OMM classification is intrinsic to this imported GAS. None
                # accepts unknown states; callers can instead supply alpha masks.
                alpha_masks = (None,) * scene.instance_count
        if alpha_masks is not None:
            if hit_indices is None and not _occlusion:
                raise ValueError("OptiX alpha masks require typed hits")
            alpha_masks = tuple(alpha_masks)
            count = scene.instance_count if isinstance(scene, OptixInstanceScene) else 1
            if len(alpha_masks) != count:
                raise ValueError("OptiX alpha masks must match the instance count")
            mask_names = []
            for index, mask in enumerate(alpha_masks):
                if mask is not None:
                    if not isinstance(mask, OptixAlphaMask):
                        raise TypeError(
                            "OptiX alpha entries must be OptixAlphaMask or None"
                        )
                    if (
                        isinstance(scene, OptixInstanceScene)
                        and scene._instances[index].opaque
                    ):
                        raise ValueError(
                            "OptiX opaque instances cannot use an alpha mask"
                        )
                    mask_names.extend((mask.uvs, mask.texture))
            if set(names).intersection(mask_names):
                raise ValueError("OptiX alpha bindings must not reuse ray/hit names")
            names += tuple(dict.fromkeys(mask_names))
            if not mask_names and not any_hit and not micromap:
                # Exactly the same closest-hit semantics as the opaque route;
                # no mask pipeline/table/workspace is needed for this request.
                alpha_masks = None
        if face_rules is not None and alpha_masks is not None and any(mask is not None for mask in alpha_masks):
            if flat_face_table is not None:
                raise ValueError("OptiX concatenated face tables do not yet support alpha masks")
            if not int(scene.provider._loaded.api.info.features) & _FACE_FILTER_ALPHA:
                raise TaichiRuntimeError("OptiX adapter does not support face filtering combined with alpha masks")
        if set(names).intersection(face_names):
            raise ValueError("OptiX face table bindings must not reuse ray, hit or alpha names")
        names += tuple(dict.fromkeys(face_names))
        if scene_binding is not None:
            if not isinstance(scene_binding, str) or not scene_binding or "\0" in scene_binding or scene_binding in names:
                raise ValueError("OptiX scene binding must be a distinct nonempty name")
            names += (scene_binding,)
        object.__setattr__(self, "scene_binding", scene_binding)
        super().__init__(
            backend="cuda",
            binding_names=names,
            command_count=1,
            queue="compute",
            stream_binding="runtime_ordered",
            barrier_policy="internal",
            workspace_ownership="provider_generation",
            replay_mode="rerecord",
            no_host_readback=True,
        )
        object.__setattr__(
            self,
            "_query_definition",
            OptixQueryDefinition(
                ray_count,
                any_hit,
                _occlusion,
                scene.instance_count if isinstance(scene, OptixInstanceScene) else 1,
                face_rules,
                alpha_masks,
                flat_face_table=flat_face_table,
                graph_fixed_query=graph_fixed_query,
            ),
        )
        object.__setattr__(self, "scene", scene)
        object.__setattr__(self, "rays", rays)
        object.__setattr__(self, "hits", hits)
        object.__setattr__(self, "hit_indices", hit_indices)
        object.__setattr__(
            self,
            "_face_identity",
            (
                ("instance_primitive_table", flat_face_table.binding)
                if flat_face_table is not None
                else None
                if face_rules is None
                else tuple(
                    ("primitive_table", rule.binding) if isinstance(rule, OptixFaceRuleTable) else rule
                    for rule in face_rules
                )
            ),
        )
        object.__setattr__(self, "_micromap", micromap)
        object.__setattr__(
            self, "_hit_layout", "u32_occlusion" if _occlusion else "legacy_float4" if hit_indices is None else "typed"
        )
        identify_ray_recording(
            self,
            "trace_occlusion" if _occlusion else "trace_any" if any_hit else "trace_closest",
            scene._effect_name,
            ray_count=ray_count,
            hit_layout=self._hit_layout,
            face_rules=self._face_identity,
            alpha_masks=(
                tuple(
                    None if mask is None else (mask.uvs, mask.texture, mask.cutoff, mask.channel, mask.lod)
                    for mask in alpha_masks
                )
                if alpha_masks is not None and any(mask is not None for mask in alpha_masks)
                else None
            ),
        )
        # OMM's distinct pipeline was prepared by the importing GAS adapter.
        if face_rules is not None:
            scene.provider._prepare_faces(scene)
        elif not micromap:
            if alpha_masks is not None or _occlusion:
                scene.provider._prepare_alpha(scene)
            elif hit_indices is not None:
                scene.provider._prepare_typed(scene)
        if isinstance(scene, OptixInstanceScene):
            scene._prepare_fixed_sbt(
                4
                if face_rules is not None
                else (
                    3
                    if micromap
                    else 2 if alpha_masks is not None or _occlusion else 1 if hit_indices is not None else 0
                )
            )

    @property
    def ray_count(self):
        return self._query_definition.ray_count

    @property
    def alpha_masks(self):
        return self._query_definition.alpha_masks

    @property
    def face_rules(self):
        return self._query_definition.face_rules

    @property
    def flat_face_table(self):
        return self._query_definition.flat_face_table

    @property
    def any_hit(self):
        return self._query_definition.any_hit

    @property
    def _occlusion(self):
        return self._query_definition.occlusion

    @property
    def resource_effects(self):
        effects = (
            ResourceEffect(self.rays, GraphAccess.READ),
            ResourceEffect(self.hits, GraphAccess.WRITE),
            (static_resource_effect(self.scene._effect_name, GraphAccess.READ) if self.scene_binding is None
             else ResourceEffect(self.scene_binding, GraphAccess.READ)),
        )
        if self.hit_indices is not None:
            effects += (ResourceEffect(self.hit_indices, GraphAccess.WRITE),)
        if self.alpha_masks is not None:
            mask_names = dict.fromkeys(
                name
                for mask in self.alpha_masks
                if mask is not None
                for name in (mask.uvs, mask.texture)
            )
            effects += tuple(
                ResourceEffect(name, GraphAccess.READ) for name in mask_names
            )
        effects += tuple(
            ResourceEffect(name, GraphAccess.READ)
            for name in dict.fromkeys(
                rule.binding for rule in self.face_rules or () if isinstance(rule, OptixFaceRuleTable)
            )
        )
        return effects

    def execute(self, bindings):
        return self.prepare_graph_execute(bindings, _fixed_query=False)()

    def _binding_descriptions(self, bindings):
        if self.scene_binding is not None and bindings.get(self.scene_binding) is not self.scene:
            raise TaichiRuntimeError("OptiX scene binding must reference this recording owner")
        specs = [
            (self.rays, (f32,), 8),
            (self.hits, (i32, u32) if self._occlusion else (f32,), 1 if self._occlusion else 4),
        ]
        if self.hit_indices is not None:
            specs.append((self.hit_indices, (i32, u32), 4))
        descriptions = []
        for name, dtypes, width in specs:
            description, count = _ray_storage(bindings[name], width, dtypes, name)
            if count != self.ray_count:
                raise TaichiRuntimeError(
                    f"OptiX {name} binding has the wrong ray count"
                )
            descriptions.append(description)
        return descriptions

    def validate_graph_bindings(self, bindings):
        self._binding_descriptions(bindings)
        if self.alpha_masks is not None:
            self._mask_bindings(bindings)
        if self.face_rules is not None:
            self._face_bindings(bindings)

    def _face_bindings(self, bindings):
        values, descriptions = [], []
        if self.flat_face_table is not None:
            key = self.flat_face_table.binding
            value = bindings[key]
            description, count = _ray_storage(value, 1, (i32, u32), key, access="read")
            if count != sum(self._face_primitive_counts()):
                raise TaichiRuntimeError("OptiX face table count must match all instance primitives")
            return [value], [description]
        for index, rule in enumerate(self.face_rules or ()):
            if not isinstance(rule, OptixFaceRuleTable):
                continue
            gas = self.scene._instances[index].gas if isinstance(self.scene, OptixInstanceScene) else self.scene
            value = bindings[rule.binding]
            description, count = _ray_storage(value, 1, (i32, u32), rule.binding, access="read")
            if count != gas.triangle_count:
                raise TaichiRuntimeError("OptiX face table count must match GAS primitives")
            values.append(value)
            descriptions.append(description)
        return values, descriptions

    def _face_primitive_counts(self):
        return (
            tuple(instance.gas.triangle_count for instance in self.scene._instances)
            if isinstance(self.scene, OptixInstanceScene)
            else (self.scene.triangle_count,)
        )

    def _face_records(self, pointers):
        specs = self.face_rules or ()
        records = (_FaceRule * len(specs))()
        if self.flat_face_table is not None:
            pointer = pointers[0]
            for i, count in enumerate(self._face_primitive_counts()):
                records[i] = _FaceRule(pointer, 2, 0)
                pointer += count * 4
        else:
            active = 0
            for i, rule in enumerate(specs):
                if isinstance(rule, OptixFaceRuleTable):
                    records[i] = _FaceRule(pointers[active], 2, 0)
                    active += 1
                else:
                    records[i] = _FaceRule(0, int(rule == "front_only"), 0)
        return records

    def _lod_words(self):
        # Optional f32 per instance following the legacy table. Pad to a u64
        # boundary for the face records that may follow in the same workspace.
        masks = self.alpha_masks or ()
        return (len(masks) + 1) // 2 if any(m and m.lod for m in masks) else 0

    def _mask_bindings(self, bindings):
        values, descriptions, textures = [], [], []
        for index, mask in enumerate(self.alpha_masks or ()):
            if mask is None:
                continue
            gas = (
                self.scene._instances[index].gas
                if isinstance(self.scene, OptixInstanceScene)
                else self.scene
            )
            uvs = bindings[mask.uvs]
            description, count = _ray_storage(uvs, 2, (f32,), mask.uvs, access="read")
            if count != gas.vertex_count:
                raise TaichiRuntimeError("OptiX alpha UV count must match GAS vertices")
            texture = bindings[mask.texture]
            if (
                not isinstance(texture, Texture)
                or texture.tex is None
                or texture._runtime_prog is not self.scene._runtime_prog
            ):
                raise TaichiRuntimeError(
                    "OptiX alpha texture must belong to this CUDA runtime"
                )
            mask._validate_texture(texture, self)
            if texture.mip_levels > 1 and not texture.tex._has_complete_cuda_uploads():
                raise TaichiRuntimeError("OptiX alpha requires initialization of every mip level")
            values.extend((uvs, gas._indices))
            descriptions.extend((description, gas._indices_description))
            textures.append(texture)
        return values, descriptions, textures

    def prepare_graph_execute(self, bindings, *, _fixed_query=True):
        validate_exact_bindings(self, bindings, "OptiX ray query")
        self.validate_graph_lifetime()
        descriptions = self._binding_descriptions(bindings)
        from ._optix_fixed_query import prepare_fixed_query

        fixed = prepare_fixed_query(self, bindings, descriptions) if _fixed_query and self.graph_fixed_query else None
        if fixed is not None:
            return fixed
        if self.alpha_masks is not None or self._occlusion or self.face_rules is not None:
            return self._prepare_alpha_execute(bindings, descriptions)
        values = tuple(bindings[name] for name in self.binding_names if name != self.scene_binding)
        storage, owners = _prepare_storage(
            self.scene, values, descriptions, (False, *([True] * (len(values) - 1)))
        )
        api = self.scene.provider._loaded.api
        if not int(api.info.features) & _WORD_ALIGNED_QUERY_STORAGE:
            if any(pointer % 16 for pointer in storage.pointers):
                raise TaichiRuntimeError(
                    "This OptiX adapter requires 16-byte aligned ray/hit storage; "
                    "use a newer Forge adapter for word-aligned dense views"
                )
        descriptor_type = _TraceDesc if self.hit_indices is None else _TypedTraceDesc
        function = self.scene._trace_function(self.hit_indices is not None)
        desc = descriptor_type(
            ctypes.sizeof(descriptor_type), self.ray_count, *storage.pointers, 0
        )
        return _PreparedOptixCall(
            self.scene,
            storage,
            partial(
                _invoke_checked, api, function, self.scene._scene, ctypes.byref(desc)
            ),
            owners,
        )

    def validate_graph_lifetime(self):
        self.scene._validate_lifetime()

    def _prepare_alpha_execute(self, bindings, descriptions):
        import numpy as np
        from taichi_forge.lang._ndarray import ScalarNdarray
        from taichi_forge.types.primitive_types import u64

        mask_values, mask_descriptions, textures = self._mask_bindings(bindings)
        face_values, face_descriptions = self._face_bindings(bindings)
        # Retained launch workspace and descriptor tables are packed once at
        # binding preparation. Replay uses the same storage and pointers.
        masks_spec = self.alpha_masks or ()
        faces_spec = self.face_rules or ()
        launch_words = 8 if faces_spec else 6
        lod_words = self._lod_words()
        workspace_words = launch_words + 4 * len(masks_spec) + lod_words + 2 * len(faces_spec)
        workspace = ScalarNdarray(u64, (workspace_words,))
        workspace_description = describe_storage(workspace)
        values = (
            bindings[self.rays],
            bindings[self.hits],
            *((bindings[self.hit_indices],) if self.hit_indices is not None else ()),
            *mask_values,
            *face_values,
            workspace,
        )
        descriptions = (*descriptions, *mask_descriptions, *face_descriptions, workspace_description)
        storage, owners = _prepare_storage(
            self.scene,
            values,
            descriptions,
            (
                False,
                True,
                *((True,) if self.hit_indices is not None else ()),
                *([False] * (len(mask_values) + len(face_values))),
                True,
            ),
            textures,
        )
        query_pointer_count = 2 if self._occlusion else 3
        masks = (_AlphaMask * len(masks_spec))()
        active = 0
        for index, mask in enumerate(masks_spec):
            if mask is not None:
                masks[index] = _AlphaMask(
                    storage.pointers[query_pointer_count + 2 * active],
                    storage.pointers[query_pointer_count + 1 + 2 * active],
                    storage.texture_objects[active],
                    mask.cutoff,
                    mask.channel,
                )
                active += 1
        host = np.zeros(workspace_words, dtype=np.uint64)
        masks_end = launch_words + 4 * len(masks_spec)
        host[launch_words:masks_end] = np.frombuffer(bytes(masks), dtype=np.uint64)
        if lod_words:
            host[masks_end:].view(np.float32)[:len(masks_spec)] = [m.lod if m else 0 for m in masks_spec]
            masks_end += lod_words
        faces = self._face_records(storage.pointers[query_pointer_count + len(mask_values):])
        host[masks_end:] = np.frombuffer(bytes(faces), dtype=np.uint64)
        workspace.from_numpy(host)
        api = self.scene.provider._loaded.api
        function = (
            api.trace_instance_micromap
            if self._micromap
            else (
                api.trace_instance_alpha
                if isinstance(self.scene, OptixInstanceScene)
                else api.trace_alpha
            )
        )
        if self._occlusion:
            function = (
                api.trace_instance_micromap_occlusion
                if self._micromap
                else (
                    api.trace_instance_occlusion if isinstance(self.scene, OptixInstanceScene) else api.trace_occlusion
                )
            )
        descriptor_type = _FaceTraceDesc if faces_spec else _AlphaTraceDesc
        if faces_spec:
            function = api.trace_instance_faces if isinstance(self.scene, OptixInstanceScene) else api.trace_faces
        desc = descriptor_type(
            ctypes.sizeof(descriptor_type),
            self.ray_count,
            storage.pointers[0],
            storage.pointers[1],
            0 if self._occlusion else storage.pointers[2],
            0,
            storage.pointers[-1] + 8 * launch_words if masks_spec else 0,
            storage.pointers[-1],
            len(masks_spec) | (_MASK_LOD_TABLE if lod_words else 0),
            int(self.any_hit),
            *((storage.pointers[-1] + 8 * masks_end, len(faces_spec), int(self._occlusion)) if faces_spec else ()),
        )
        return _PreparedOptixCall(
            self.scene,
            storage,
            partial(_invoke_checked, api, function, self.scene._scene, ctypes.byref(desc)),
            owners,
        )

    def memory_report(self):
        report = self.scene.memory_report()
        if self.alpha_masks is None and not self._occlusion and self.face_rules is None:
            return report
        return make_memory_report(
            report.provider,
            report.backend,
            (
                *report.components,
                HardwareMemoryComponent(
                    (
                        "face_workspace_per_prepared_binding"
                        if self.face_rules is not None
                        else (
                            "occlusion_workspace_per_prepared_binding"
                            if self._occlusion
                            else "alpha_workspace_per_prepared_binding"
                        )
                    ),
                    (64 if self.face_rules is not None else 48)
                    + 32 * len(self.alpha_masks or ())
                    + 8 * self._lod_words()
                    + 16 * len(self.face_rules or ()),
                    True,
                    "provider_generation",
                    "runtime",
                    resident=False,
                ),
            ),
            lifecycle_state=report.lifecycle_state,
            ownership_scope=report.ownership_scope,
        )

    def _as_graph_native_node(self):
        return native_recording_node(
            self,
            runtime_bindings=lambda item: tuple(
                (
                    name,
                    (
                        "acceleration_structure" if name == item.scene_binding else "texture"
                        if item.alpha_masks is not None
                        and any(mask is not None and mask.texture == name for mask in item.alpha_masks)
                        else "ndarray"
                    ),
                )
                for name in item.binding_names
            ),
            lifetime_leases=lambda item: (item.scene, item.scene.provider),
            debug_info=lambda item: {
                "kind": item.scene._query_kind,
                "ray_count": item.ray_count,
                "provider_abi": PROVIDER_ABI_NAME,
                "hit_layout": item._hit_layout,
                "alpha_masks": (
                    None
                    if item.alpha_masks is None
                    else tuple(
                        (None if mask is None else (mask.uvs, mask.texture, mask.cutoff, mask.channel, mask.lod))
                        for mask in item.alpha_masks
                    )
                ),
                "any_accepted_hit": item.any_hit,
                "face_rules": item._face_identity,
                "opaque_instances": (
                    tuple(instance.opaque for instance in item.scene._instances)
                    if isinstance(item.scene, OptixInstanceScene)
                    else ()
                ),
                "opacity_micromaps": (
                    tuple(instance.gas._micromap_id for instance in item.scene._instances)
                    if isinstance(item.scene, OptixInstanceScene)
                    else ()
                ),
            },
            publish_time_binding_validation_stable=True,
        )


@instrument_hardware_recording("ray.as_refit.optix")
class OptixRayRefitRecording(BackendCommandRecording):
    """One fixed-topology OptiX GAS update."""

    def _export_aot(self, context):
        from ._aot_optix import export_refit

        return export_refit(self, context)

    def __init__(self, scene, *, vertices="vertices"):
        if not isinstance(scene, OptixTriangleScene):
            raise TypeError("OptiX refit recording requires an OptixTriangleScene")
        if not isinstance(vertices, str) or not vertices:
            raise ValueError("OptiX refit binding must be a nonempty string")
        super().__init__(
            backend="cuda",
            binding_names=(vertices,),
            command_count=1,
            queue="compute",
            stream_binding="runtime_ordered",
            barrier_policy="internal",
            workspace_ownership="provider_generation",
            replay_mode="rerecord",
            no_host_readback=True,
        )
        object.__setattr__(self, "scene", scene)
        object.__setattr__(self, "vertices", vertices)
        identify_ray_recording(self, "scene_refit", scene._effect_name)

    @property
    def resource_effects(self):
        return (
            ResourceEffect(self.vertices, GraphAccess.READ),
            static_resource_effect(self.scene._effect_name, GraphAccess.WRITE),
        )

    def execute(self, bindings):
        return self.prepare_graph_execute(bindings)()

    def _binding_descriptions(self, bindings):
        description, count = _ray_storage(
            bindings[self.vertices], 3, (f32,), self.vertices
        )
        if count != self.scene.vertex_count:
            raise TaichiRuntimeError("OptiX refit must preserve the vertex count")
        return description, self.scene._indices_description

    def validate_graph_bindings(self, bindings):
        self._binding_descriptions(bindings)

    def prepare_graph_execute(self, bindings):
        validate_exact_bindings(self, bindings, "OptiX ray refit")
        self.validate_graph_lifetime()
        descriptions = self._binding_descriptions(bindings)
        values = (bindings[self.vertices], self.scene._indices)
        storage, owners = _prepare_storage(
            self.scene, values, descriptions, (False, False)
        )
        desc = _TriangleSceneDesc(
            ctypes.sizeof(_TriangleSceneDesc),
            self.scene.vertex_count,
            self.scene.triangle_count,
            1,
            *storage.pointers,
            0,
        )
        api = self.scene.provider._loaded.api
        return _PreparedOptixCall(
            self.scene,
            storage,
            partial(
                _invoke_checked,
                api,
                api.update_triangle_scene,
                self.scene._scene,
                ctypes.byref(desc),
            ),
            owners,
        )

    def validate_graph_lifetime(self):
        self.scene._validate_lifetime()

    def memory_report(self):
        return self.scene.memory_report()

    def _as_graph_native_node(self):
        return native_recording_node(
            self,
            lifetime_leases=lambda item: (item.scene, item.scene.provider),
            debug_info=lambda item: {
                "kind": "optix_triangle_gas_update",
                "vertex_count": item.scene.vertex_count,
            },
            publish_time_binding_validation_stable=True,
        )


@instrument_hardware_recording("ray.as_refit.optix")
class OptixGASRefitRecording(BackendCommandRecording):
    """One fixed-topology update of an independently shared triangle GAS."""

    def _export_aot(self, context):
        from ._aot_optix import export_gas_refit

        return export_gas_refit(self, context)

    def __init__(self, gas, *, vertices="vertices"):
        if not isinstance(gas, OptixTriangleGAS):
            raise TypeError("OptiX GAS refit recording requires an OptixTriangleGAS")
        if not isinstance(vertices, str) or not vertices:
            raise ValueError("OptiX GAS refit binding must be a nonempty string")
        super().__init__(
            backend="cuda",
            binding_names=(vertices,),
            command_count=1,
            queue="compute",
            stream_binding="runtime_ordered",
            barrier_policy="internal",
            workspace_ownership="provider_generation",
            replay_mode="rerecord",
            no_host_readback=True,
        )
        object.__setattr__(self, "gas", gas)
        object.__setattr__(self, "vertices", vertices)
        identify_ray_recording(self, "gas_refit", gas._effect_name)

    @property
    def resource_effects(self):
        return (
            ResourceEffect(self.vertices, GraphAccess.READ),
            static_resource_effect(self.gas._effect_name, GraphAccess.WRITE),
        )

    def _binding_descriptions(self, bindings):
        description, count = _ray_storage(
            bindings[self.vertices], 3, (f32,), self.vertices
        )
        if count != self.gas.vertex_count:
            raise TaichiRuntimeError("OptiX GAS refit must preserve the vertex count")
        return description, self.gas._indices_description

    def validate_graph_bindings(self, bindings):
        self._binding_descriptions(bindings)

    def prepare_graph_execute(self, bindings):
        validate_exact_bindings(self, bindings, "OptiX shared GAS refit")
        self.validate_graph_lifetime()
        descriptions = self._binding_descriptions(bindings)
        values = (bindings[self.vertices], self.gas._indices)
        storage, owners = _prepare_storage(
            self.gas, values, descriptions, (False, False)
        )
        desc = _TriangleSceneDesc(
            ctypes.sizeof(_TriangleSceneDesc),
            self.gas.vertex_count,
            self.gas.triangle_count,
            1,
            *storage.pointers,
            0,
        )
        api = self.gas.provider._loaded.api
        return _PreparedOptixCall(
            self.gas,
            storage,
            partial(
                _invoke_checked,
                api,
                api.update_triangle_gas,
                self.gas._gas,
                ctypes.byref(desc),
            ),
            owners,
        )

    def execute(self, bindings):
        return self.prepare_graph_execute(bindings)()

    def validate_graph_lifetime(self):
        self.gas._validate_lifetime()

    def memory_report(self):
        return self.gas.memory_report()

    def _as_graph_native_node(self):
        return native_recording_node(
            self,
            lifetime_leases=lambda item: (item.gas, item.gas.provider),
            debug_info=lambda item: {
                "kind": "optix_shared_triangle_gas_update",
                "vertex_count": item.gas.vertex_count,
                "topology_fixed": True,
            },
            publish_time_binding_validation_stable=True,
        )


def _instance_transform_storage(value, instance_count, name):
    description = describe_storage(value)
    if not description.supported or description.descriptor is None:
        raise TaichiRuntimeError(
            "OptiX instance transforms require describable dense storage: "
            f"{description.failure_reason}"
        )
    descriptor = description.descriptor
    if descriptor.scalar_type != f32:
        raise TaichiRuntimeError("OptiX instance transforms require dtype f32")
    shape = tuple(descriptor.index_shape)
    element = tuple(descriptor.element_shape)
    if not (
        (element == () and shape in ((instance_count, 3, 4), (instance_count, 12)))
        or (element == (3, 4) and shape == (instance_count,))
    ):
        raise TaichiRuntimeError(
            "OptiX instance transforms require scalar shape (N, 3, 4) or "
            "(N, 12), or AOS matrix-3x4 shape (N,), with N equal to the "
            "fixed instance count"
        )
    return description


@instrument_hardware_recording("ray.as_refit.optix")
class OptixInstanceRefitRecording(BackendCommandRecording):
    """Refit one fixed-topology IAS, optionally from device transforms."""

    def _export_aot(self, context):
        from ._aot_optix import export_instance_refit

        return export_instance_refit(self, context)

    def _capture_component(self, capture):
        from ._component_ray import capture_optix_refit
        return capture_optix_refit(self, capture)

    def __init__(self, scene, *, transforms=None, scene_binding=None):
        if not isinstance(scene, OptixInstanceScene):
            raise TypeError(
                "OptiX instance refit recording requires an OptixInstanceScene"
            )
        if transforms is not None and (
            not isinstance(transforms, str) or not transforms
        ):
            raise ValueError(
                "OptiX instance transform binding must be a nonempty string"
            )
        names = () if transforms is None else (transforms,)
        if scene_binding is not None:
            if not isinstance(scene_binding, str) or not scene_binding or "\0" in scene_binding or scene_binding in names:
                raise ValueError("OptiX scene binding must be a distinct nonempty name")
            names += (scene_binding,)
        object.__setattr__(self, "scene_binding", scene_binding)
        super().__init__(
            backend="cuda",
            binding_names=names,
            command_count=1 if transforms is None else 2,
            queue="compute",
            stream_binding="runtime_ordered",
            barrier_policy="internal",
            workspace_ownership="provider_generation",
            replay_mode="rerecord",
            no_host_readback=True,
        )
        object.__setattr__(self, "scene", scene)
        object.__setattr__(self, "transforms", transforms)
        identify_ray_recording(
            self, "ias_refit" if transforms is None else "ias_device_refit", scene._effect_name
        )
        gas_effects = tuple(
            static_resource_effect(gas._effect_name, GraphAccess.READ)
            for gas in dict.fromkeys(scene._topology)
        )
        effects = gas_effects + (
            (static_resource_effect(scene._effect_name, GraphAccess.WRITE) if scene_binding is None
             else ResourceEffect(scene_binding, GraphAccess.WRITE)),
        )
        if transforms is not None:
            effects = (ResourceEffect(transforms, GraphAccess.READ),) + effects
        object.__setattr__(self, "_effects", effects)

    @property
    def resource_effects(self):
        return self._effects

    def _binding_description(self, bindings):
        if self.scene_binding is not None and bindings.get(self.scene_binding) is not self.scene:
            raise TaichiRuntimeError("OptiX scene binding must reference this recording owner")
        if self.transforms is None:
            return None
        return _instance_transform_storage(
            bindings[self.transforms], self.scene.instance_count, self.transforms
        )

    def validate_graph_bindings(self, bindings):
        self._binding_description(bindings)

    def prepare_graph_execute(self, bindings):
        validate_exact_bindings(self, bindings, "OptiX instance refit")
        self.validate_graph_lifetime()
        description = self._binding_description(bindings)
        if description is None:
            storage = self.scene._runtime_prog._prepare_external_cuda_storage((), ())
            owners = ()
            pointer = 0
        else:
            value = bindings[self.transforms]
            storage, owners = _prepare_storage(
                self.scene, (value,), (description,), (False,)
            )
            pointer = storage.pointers[0]
        desc = _InstanceUpdateDesc(
            ctypes.sizeof(_InstanceUpdateDesc),
            self.scene.instance_count,
            pointer,
            0,
        )
        api = self.scene.provider._loaded.api
        return _PreparedOptixCall(
            self.scene,
            storage,
            partial(
                _invoke_checked,
                api,
                api.update_instance_scene,
                self.scene._scene,
                ctypes.byref(desc),
            ),
            owners,
        )

    def execute(self, bindings):
        return self.prepare_graph_execute(bindings)()

    def validate_graph_lifetime(self):
        self.scene._validate_lifetime()

    def memory_report(self):
        return self.scene.memory_report()

    def _as_graph_native_node(self):
        return native_recording_node(
            self,
            runtime_bindings=lambda item: tuple((name, "acceleration_structure" if name == item.scene_binding else "ndarray") for name in item.binding_names),
            lifetime_leases=lambda item: (item.scene, item.scene.provider),
            debug_info=lambda item: {
                "kind": (
                    "optix_instance_ias_device_transforms"
                    if item.transforms is not None
                    else "optix_instance_ias_bounds_update"
                ),
                "instance_count": item.scene.instance_count,
                "topology_fixed": True,
                "transform_layout": "row_major_f32_3x4",
                "instance_packing": (
                    "device" if item.transforms is not None else "retained"
                ),
            },
            publish_time_binding_validation_stable=True,
        )


class OptixTriangleGAS:
    """Independent fixed-topology triangle GAS retained by instance scenes."""

    def __init__(
        self, provider, vertices, indices, *, allow_update=True, opacity_micromap=None
    ):
        if not isinstance(provider, OptixProvider):
            raise TypeError("provider must be an OptixProvider")
        if not isinstance(allow_update, bool):
            raise TypeError("allow_update must be a bool")
        provider._validate_lifetime()
        _require_instance_api(provider._loaded.api)
        vertex_description, vertex_count = _ray_storage(vertices, 3, (f32,), "vertices")
        index_description, triangle_count = _ray_storage(indices, 3, (i32,), "indices")
        api = provider._loaded.api
        if opacity_micromap is not None:
            if not isinstance(opacity_micromap, OptixOpacityMicromap):
                raise TypeError("opacity_micromap must be an OptixOpacityMicromap")
            if opacity_micromap.triangle_count != triangle_count:
                raise ValueError(
                    "OMM triangle mapping must match the GAS triangle count"
                )
            if not int(api.info.features) & _OPACITY_MICROMAP_IMPORT or not all(
                _api_has(api, name)
                for name in ("create_triangle_gas_micromap", "trace_instance_micromap")
            ):
                raise TaichiRuntimeError(
                    "OptiX adapter does not support baked OMM import"
                )
        self._definition = NativeDefinition(
            "optix",
            "triangle_gas",
            dict(
                vertex_count=vertex_count,
                triangle_count=triangle_count,
                allow_update=allow_update,
                **(dict(expected_micromap=opacity_micromap.fingerprint) if opacity_micromap else {}),
            ),
            version=2 if opacity_micromap else 1,
        )
        storage, owners = _prepare_storage(
            provider,
            (vertices, indices),
            (vertex_description, index_description),
            (False, False),
        )
        gas = ctypes.c_void_p()
        desc = _TriangleSceneDesc(
            ctypes.sizeof(_TriangleSceneDesc),
            self.vertex_count,
            self.triangle_count,
            int(self.allow_update),
            *storage.pointers,
            0,
        )
        micromap_memory = _MicromapMemory()
        micromap_memory.struct_size = ctypes.sizeof(micromap_memory)
        if opacity_micromap is None:
            create = partial(
                _invoke_checked,
                api,
                api.create_triangle_gas,
                provider._context,
                ctypes.byref(desc),
                ctypes.byref(gas),
            )
        else:
            imported, import_owners = opacity_micromap._native()
            create = partial(
                _invoke_checked,
                api,
                api.create_triangle_gas_micromap,
                provider._context,
                ctypes.byref(desc),
                ctypes.byref(imported),
                ctypes.byref(gas),
                ctypes.byref(micromap_memory),
            )
        with hardware_failure_phase("provider_plan_failure"):
            provider._runtime_prog._invoke_external_cuda_prepared(
                storage,
                create,
            )
            if not gas.value:
                raise TaichiRuntimeError("OptiX provider returned an empty GAS")
        self.provider = provider
        self._gas = gas
        self._runtime_prog = provider._runtime_prog
        self._runtime_generation = provider._runtime_generation
        self._micromap_id = self._definition.parameters.get("expected_micromap")
        self._micromap_memory = micromap_memory
        self._ray_retainers = weakref.WeakSet()
        self._indices = indices
        self._indices_description = index_description
        self._index_owner = indices.arr if isinstance(indices, Ndarray) else indices
        self._effect_name = RayResourceIdentity(
            "optix_triangle_gas", vertex_count=vertex_count, triangle_count=triangle_count,
            allow_update=allow_update, micromap_asset=self._micromap_id,
            adapter=_decode(api.info.build_identity),
        )
        memory = _SceneMemory()
        memory.struct_size = ctypes.sizeof(memory)
        result = int(api.get_triangle_gas_memory(gas, ctypes.byref(memory)))
        if result != _SUCCESS:
            api.destroy_triangle_gas(gas)
            self._gas = None
            raise TaichiRuntimeError(_provider_error(api))
        self._memory = memory
        provider._shared_pipeline_sbt_bytes = int(memory.shared_pipeline_sbt_bytes)
        provider._gases.add(self)

    @property
    def vertex_count(self):
        return self._definition.parameters["vertex_count"]

    @property
    def triangle_count(self):
        return self._definition.parameters["triangle_count"]

    @property
    def allow_update(self):
        return self._definition.parameters["allow_update"]

    @property
    def closed(self):
        return self._gas is None

    def record_refit(self, *, vertices="vertices"):
        self._validate_lifetime()
        if not self.allow_update:
            raise TaichiRuntimeError("OptiX shared GAS was not created for updates")
        return OptixGASRefitRecording(self, vertices=vertices)

    def refit(self, vertices):
        self.record_refit().execute({"vertices": vertices})
        return self

    def _validate_lifetime(self):
        if self._gas is None:
            raise TaichiRuntimeError("OptixTriangleGAS has been closed")
        self.provider._validate_lifetime()
        validate_runtime_generation(
            self,
            "OptixTriangleGAS belongs to a previous Taichi runtime generation",
        )

    def memory_report(self):
        """Include retained GAS storage even after its original handle closes."""
        return aggregate_ray_memory(self)

    def _local_memory_report(self):
        resident = ray_resource_resident(self)
        memory = self._memory
        components = (
            HardwareMemoryComponent(
                "gas_storage",
                int(memory.gas_bytes),
                True,
                "provider_generation",
                "provider",
                resident=resident,
            ),
            HardwareMemoryComponent(
                "gas_build_update_scratch",
                int(memory.build_update_scratch_bytes),
                True,
                "provider_generation",
                "provider",
                resident=resident,
            ),
        )
        return make_memory_report(
            "optix_shared_triangle_gas",
            "cuda",
            components
            + (
                ()
                if self._micromap_id is None
                else (
                    HardwareMemoryComponent(
                        "opacity_micromap_array_and_indices",
                        int(
                            self._micromap_memory.array_bytes
                            + self._micromap_memory.index_bytes
                        ),
                        True,
                        "provider_generation",
                        "provider",
                        resident=resident,
                    ),
                    HardwareMemoryComponent(
                        "opacity_micromap_import_temporary",
                        int(self._micromap_memory.build_temporary_bytes),
                        True,
                        "invocation",
                        "provider",
                        resident=False,
                        reusable=False,
                    ),
                )
            ),
            lifecycle_state="closed" if self.closed else "ready" if resident else "runtime_invalid",
            ownership_scope="gas_generation_including_retained_references",
        )

    def _graph_provider_memory_report(self):
        return self._local_memory_report()

    def _graph_provider_memory_dependencies(self):
        return (self.provider,) if ray_resource_resident(self) else ()

    def close(self):
        if self._gas is None:
            return None
        gas = self._gas
        if runtime_generation_matches(self):
            self._runtime_prog.synchronize()
            result = int(_invoke_cold(
                self._runtime_prog, self.provider._loaded.api.destroy_triangle_gas, gas
            ))
            if result != _SUCCESS:
                raise TaichiRuntimeError(_provider_error(self.provider._loaded.api))
        self._gas = None
        return None

    destroy = close

    def __enter__(self):
        self._validate_lifetime()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False


@dataclass(frozen=True)
class OptixRayInstance:
    """One cold fixed-topology OptiX IAS instance descriptor.

    ``opaque=True`` promises that no query will alpha-filter this instance,
    allowing hardware traversal to bypass any-hit. The default keeps query-
    owned masks available. Opaque queries bypass any-hit in either case.
    """

    gas: OptixTriangleGAS
    transform: tuple = _IDENTITY_TRANSFORM_3X4
    mask: int = 0xFF
    custom_index: int = 0
    opaque: bool = False
    sbt_record_offset: int = 0

    def __post_init__(self):
        if (isinstance(self.sbt_record_offset, bool) or not isinstance(self.sbt_record_offset, int)
                or not 0 <= self.sbt_record_offset <= 0xFFFFFFFF):
            raise ValueError("OptiX instance sbt_record_offset must be a uint32")
        if not isinstance(self.opaque, bool):
            raise TypeError("OptiX instance opaque must be a bool")
        if not isinstance(self.gas, OptixTriangleGAS):
            raise TypeError("OptiX ray instance gas must be an OptixTriangleGAS")
        if isinstance(self.mask, bool) or not isinstance(self.mask, int):
            raise TypeError("OptiX ray instance mask must be an integer")
        if not 0 <= self.mask <= 0xFF:
            raise ValueError("OptiX ray instance mask must be in [0, 255]")
        if isinstance(self.custom_index, bool) or not isinstance(
            self.custom_index, int
        ):
            raise TypeError("OptiX ray instance custom_index must be an integer")
        if not 0 <= self.custom_index <= 0xFFFFFF:
            raise ValueError("OptiX ray instance custom_index must be in [0, 16777215]")
        object.__setattr__(
            self, "transform", _normalize_instance_transform(self.transform)
        )


class OptixInstanceScene:
    """Fixed-topology multi-instance IAS over independently shared GASes."""

    def __init__(self, provider, instances, *, allow_update=True):
        if not isinstance(provider, OptixProvider):
            raise TypeError("provider must be an OptixProvider")
        if not isinstance(allow_update, bool):
            raise TypeError("allow_update must be a bool")
        provider._validate_lifetime()
        _require_instance_api(provider._loaded.api)
        try:
            normalized = tuple(instances)
        except TypeError as exc:
            raise TypeError("OptiX instance scene entries must be iterable") from exc
        if not normalized:
            raise ValueError("OptiX instance scene requires at least one instance")
        if len(normalized) > 0xFFFFFFFF:
            raise ValueError("OptiX instance count must fit in uint32")
        for instance in normalized:
            if not isinstance(instance, OptixRayInstance):
                raise TypeError(
                    "OptiX instance scene entries must be OptixRayInstance objects"
                )
            instance.gas._validate_lifetime()
            if instance.gas.provider is not provider:
                raise TaichiRuntimeError(
                    "OptiX instance scene and all GAS resources must share one provider"
                )
            if (
                instance.opaque
                and not int(provider._loaded.api.info.features) & _INSTANCE_OPACITY
            ):
                raise TaichiRuntimeError(
                    "OptiX adapter does not support instance opacity"
                )
            if instance.opaque and instance.gas._micromap_id is not None:
                raise ValueError("OMM instances cannot declare always-opaque geometry")
        sbt_offsets = tuple(instance.sbt_record_offset for instance in normalized)
        uses_sbt_offsets = any(sbt_offsets)
        api = provider._loaded.api
        if uses_sbt_offsets and (not int(api.info.features) & _INSTANCE_SBT_OFFSET or not all(
            _api_has(api, name) for name in ("create_instance_scene_sbt", "prepare_instance_sbt")
        )):
            raise TaichiRuntimeError("OptiX adapter lacks instance SBT offsets; use a newer Forge adapter")
        self._definition = NativeDefinition(
            "optix",
            "instance_scene",
            dict(
                instance_count=len(normalized),
                allow_update=allow_update,
                custom_indices=[v.custom_index for v in normalized],
                visibility_masks=[v.mask for v in normalized],
                opaque=[v.opaque for v in normalized],
                **(dict(sbt_offsets=sbt_offsets) if uses_sbt_offsets else {}),
            ),
            version=2 if uses_sbt_offsets else 1,
        )
        parameters = self._definition.parameters
        self._sbt_offsets = parameters.get("sbt_offsets", (0,) * len(normalized))
        native = (_InstanceDesc * parameters["instance_count"])()
        for index, instance in enumerate(normalized):
            native[index].struct_size = ctypes.sizeof(_InstanceDesc)
            native[index].reserved = int(parameters["opaque"][index])
            native[index].gas = instance.gas._gas
            native[index].transform[:] = instance.transform
            native[index].custom_index = parameters["custom_indices"][index]
            native[index].visibility_mask = parameters["visibility_masks"][index]
        scene = ctypes.c_void_p()
        desc = _InstanceSceneDesc(
            ctypes.sizeof(_InstanceSceneDesc),
            parameters["instance_count"],
            int(self.allow_update),
            0,
            native,
            0,
        )
        api = provider._loaded.api
        create_args = (provider._context, ctypes.byref(desc), ctypes.byref(scene))
        create = api.create_instance_scene
        if uses_sbt_offsets:
            offsets = (ctypes.c_uint32 * len(sbt_offsets))(*sbt_offsets)
            create = api.create_instance_scene_sbt
            create_args = (provider._context, ctypes.byref(desc), offsets, ctypes.byref(scene))
        storage = provider._runtime_prog._prepare_external_cuda_storage((), ())
        with hardware_failure_phase("provider_plan_failure"):
            provider._runtime_prog._invoke_external_cuda_prepared(
                storage,
                partial(
                    _invoke_checked,
                    api,
                    create,
                    *create_args,
                ),
            )
            if not scene.value:
                raise TaichiRuntimeError(
                    "OptiX provider returned an empty instance scene"
                )
        self.provider = provider
        self._scene = scene
        self._runtime_prog = provider._runtime_prog
        self._runtime_generation = provider._runtime_generation
        self._instances = normalized
        self._fixed_sbt_variants = set()
        self._fixed_sbt_bytes = 0
        self._topology = tuple(instance.gas for instance in normalized)
        self._has_micromaps = any(gas._micromap_id is not None for gas in self._topology)
        self._effect_name = RayResourceIdentity(
            "optix_instance_scene", children=tuple(gas._effect_name for gas in self._topology),
            opaque_instances=tuple(instance.opaque for instance in normalized),
            allow_update=allow_update, adapter=_decode(api.info.build_identity),
            **({"sbt_record_offsets": sbt_offsets} if uses_sbt_offsets else {}),
        )
        self._memory_function = api.get_instance_scene_memory
        self._query_kind = "optix_instance_ray_query"
        memory = _SceneMemory()
        memory.struct_size = ctypes.sizeof(memory)
        result = int(api.get_instance_scene_memory(scene, ctypes.byref(memory)))
        if result != _SUCCESS:
            api.destroy_instance_scene(scene)
            self._scene = None
            raise TaichiRuntimeError(_provider_error(api))
        self._memory = memory
        provider._shared_pipeline_sbt_bytes = int(memory.shared_pipeline_sbt_bytes)
        provider._scenes.add(self)
        for gas in dict.fromkeys(self._topology):
            gas._ray_retainers.add(self)

    @property
    def allow_update(self):
        return self._definition.parameters["allow_update"]

    @property
    def closed(self):
        return self._scene is None

    @property
    def instance_count(self):
        return self._definition.parameters["instance_count"]

    def _trace_function(self, typed):
        api = self.provider._loaded.api
        return api.trace_instance_scene_typed if typed else api.trace_instance_scene

    def _prepare_fixed_sbt(self, variant):
        if not any(self._sbt_offsets) or variant in self._fixed_sbt_variants:
            return
        total = ctypes.c_uint64()
        api = self.provider._loaded.api
        scope = self._runtime_prog._begin_external_cuda_submission()
        try:
            self._validate_lifetime()
            _invoke_checked(api, api.prepare_instance_sbt, self._scene, variant, ctypes.byref(total))
        finally:
            del scope
        self._fixed_sbt_bytes = int(total.value)
        self._fixed_sbt_variants.add(variant)

    def record(self, ray_count, *, rays="rays", hits="hits"):
        self._validate_lifetime()
        return OptixRayQueryRecording(self, ray_count, rays=rays, hits=hits)

    def trace(self, rays, hits):
        ray_count = _ray_storage(rays, 8, (f32,), "rays")[1]
        self.record(ray_count).execute({"rays": rays, "hits": hits})
        return hits

    def record_typed(
        self,
        ray_count,
        *,
        rays="rays",
        hits="hits",
        hit_indices="hit_indices",
        alpha_masks=None,
        face_rules=None,
        any_hit=False,
        graph_fixed_query=True,
        scene=None,
    ):
        """Record typed hits, optionally filtering each instance's alpha mask.

        alpha_masks is a fixed tuple of OptixAlphaMask or None per instance.
        face_rules is a tuple of two_sided/front_only or OptixFaceRuleTable,
        in instance ordinal order. Candidates must pass both face and alpha rules.
        A single OptixFaceRuleTable instead concatenates instance primitive
        slices in one binding; this form currently excludes alpha masks.
        any_hit returns the first accepted intersection, not necessarily nearest.
        scene optionally names a Graph port that must bind this same owner;
        a component consumer binds its own qualified scene at that port.
        """

        self._validate_lifetime()
        return OptixRayQueryRecording(
            self,
            ray_count,
            rays=rays,
            hits=hits,
            hit_indices=hit_indices,
            alpha_masks=alpha_masks,
            face_rules=face_rules,
            any_hit=any_hit,
            graph_fixed_query=graph_fixed_query,
            scene_binding=scene,
        )

    def record_occlusion(self, ray_count, *, rays="rays", occluded="occluded", alpha_masks=None, face_rules=None,
                         graph_fixed_query=True, scene=None):
        """Write one i32/u32 flag per ray: 1 for an accepted hit, 0 for a miss.

        Fixed bindings accept contiguous scalar (N,) or (N,1) storage. Optional
        alpha masks use the same per-instance policy as record_typed; imported
        opacity micromaps keep their classification and unknown-state policy.
        face_rules uses the same candidate acceptance as record_typed.
        No hit position, distance, barycentrics or indices are produced.
        """
        self._validate_lifetime()
        return OptixRayQueryRecording(
            self,
            ray_count,
            rays=rays,
            hits=occluded,
            alpha_masks=alpha_masks,
            face_rules=face_rules,
            any_hit=True,
            _occlusion=True,
            graph_fixed_query=graph_fixed_query,
            scene_binding=scene,
        )

    def trace_typed(self, rays, hits, hit_indices):
        ray_count = _ray_storage(rays, 8, (f32,), "rays")[1]
        self.record_typed(ray_count).execute(
            {"rays": rays, "hits": hits, "hit_indices": hit_indices}
        )
        return hits, hit_indices

    def record_refit(self):
        """Record a bounds-only IAS update after one or more GAS updates."""

        self._validate_lifetime()
        if not self.allow_update:
            raise TaichiRuntimeError("OptiX instance scene was not created for updates")
        return OptixInstanceRefitRecording(self)

    def refit(self):
        self.record_refit().execute({})
        return self

    def record_refit_transforms(self, *, transforms="transforms", scene=None):
        """Record device packing followed by a fixed-topology IAS update.

        The binding accepts compact f32 scalar ``(N, 3, 4)`` / ``(N, 12)``
        storage or AOS matrix-3x4 ``(N,)`` storage. Producers must supply
        finite matrices with an invertible upper 3x3; Forge does not read back
        or scan per-frame values. GAS references, instance order, visibility
        masks and custom indices remain fixed in retained native descriptors.
        scene optionally names this owner's explicit Graph resource port.
        """

        self._validate_lifetime()
        if not self.allow_update:
            raise TaichiRuntimeError("OptiX instance scene was not created for updates")
        return OptixInstanceRefitRecording(self, transforms=transforms, scene_binding=scene)

    def refit_transforms(self, transforms):
        self.record_refit_transforms().execute({"transforms": transforms})
        return self

    def _validate_lifetime(self):
        if self._scene is None:
            raise TaichiRuntimeError("OptixInstanceScene has been closed")
        self.provider._validate_lifetime()
        validate_runtime_generation(
            self,
            "OptixInstanceScene belongs to a previous Taichi runtime generation",
        )

    def memory_report(self):
        """Include unique GAS/context dependencies, not only IAS allocations."""
        return aggregate_ray_memory(self)

    def _local_memory_report(self):
        resident = self._scene is not None and runtime_generation_matches(self)
        memory = self._memory
        components = (
            HardwareMemoryComponent(
                "multi_instance_ias_storage",
                int(memory.ias_bytes),
                True,
                "provider_generation",
                "provider",
                resident=resident,
            ),
            HardwareMemoryComponent(
                "ias_build_update_scratch",
                int(memory.build_update_scratch_bytes),
                True,
                "provider_generation",
                "provider",
                resident=resident,
            ),
            HardwareMemoryComponent(
                "retained_instance_and_launch_params",
                int(memory.instance_bytes + memory.launch_params_bytes),
                True,
                "provider_generation",
                "provider",
                resident=resident,
            ),
            HardwareMemoryComponent(
                "fixed_query_instance_sbt", self._fixed_sbt_bytes, True,
                "provider_generation", "provider", resident=resident,
            ),
        )
        return make_memory_report(
            "optix_instance_ray",
            "cuda",
            components,
            lifecycle_state="ready" if resident else "closed",
            ownership_scope="provider_context_and_instance_scene_generation",
        )

    def _graph_provider_memory_report(self):
        return self._local_memory_report()

    def _graph_provider_memory_dependencies(self):
        if not ray_resource_resident(self):
            return ()
        return (*dict.fromkeys(self._topology), self.provider, *tuple(getattr(self, "_fixed_queries", ())))

    def close(self):
        if self._scene is None:
            return None
        from ._optix_fixed_query import close_fixed_queries

        close_fixed_queries(self)
        scene = self._scene
        if runtime_generation_matches(self):
            self._runtime_prog.synchronize()
            result = int(_invoke_cold(
                self._runtime_prog, self.provider._loaded.api.destroy_instance_scene, scene
            ))
            if result != _SUCCESS:
                raise TaichiRuntimeError(_provider_error(self.provider._loaded.api))
        self._scene = None
        return None

    destroy = close

    def __enter__(self):
        self._validate_lifetime()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False


class OptixTriangleScene:
    """Fixed-topology triangle GAS plus identity IAS owned by a provider."""

    def __init__(self, provider, vertices, indices, *, allow_update=True):
        if not isinstance(provider, OptixProvider):
            raise TypeError("provider must be an OptixProvider")
        if not isinstance(allow_update, bool):
            raise TypeError("allow_update must be a bool")
        provider._validate_lifetime()
        vertex_description, vertex_count = _ray_storage(vertices, 3, (f32,), "vertices")
        index_description, triangle_count = _ray_storage(indices, 3, (i32,), "indices")
        self._definition = NativeDefinition(
            "optix",
            "triangle_scene",
            dict(vertex_count=vertex_count, triangle_count=triangle_count, allow_update=allow_update),
        )
        storage, owners = _prepare_storage(
            provider,
            (vertices, indices),
            (vertex_description, index_description),
            (False, False),
        )
        scene = ctypes.c_void_p()
        desc = _TriangleSceneDesc(
            ctypes.sizeof(_TriangleSceneDesc),
            self.vertex_count,
            self.triangle_count,
            int(self.allow_update),
            *storage.pointers,
            0,
        )
        api = provider._loaded.api
        with hardware_failure_phase("provider_plan_failure"):
            provider._runtime_prog._invoke_external_cuda_prepared(
                storage,
                partial(
                    _invoke_checked,
                    api,
                    api.create_triangle_scene,
                    provider._context,
                    ctypes.byref(desc),
                    ctypes.byref(scene),
                ),
            )
            if not scene.value:
                raise TaichiRuntimeError("OptiX provider returned an empty scene")
        self.provider = provider
        self._scene = scene
        self._runtime_prog = provider._runtime_prog
        self._runtime_generation = provider._runtime_generation
        self._indices = indices
        self._indices_description = index_description
        self._index_owner = indices.arr if isinstance(indices, Ndarray) else indices
        self._memory_function = api.get_scene_memory
        self._query_kind = "optix_triangle_ray_query"
        self._effect_name = RayResourceIdentity(
            "optix_triangle_scene", vertex_count=vertex_count, triangle_count=triangle_count,
            allow_update=allow_update, adapter=_decode(provider._loaded.api.info.build_identity),
        )
        memory = _SceneMemory()
        memory.struct_size = ctypes.sizeof(_SceneMemory)
        result = int(provider._loaded.api.get_scene_memory(scene, ctypes.byref(memory)))
        if result != _SUCCESS:
            provider._loaded.api.destroy_triangle_scene(scene)
            self._scene = None
            raise TaichiRuntimeError(_provider_error(provider._loaded.api))
        self._memory = memory
        provider._shared_pipeline_sbt_bytes = int(memory.shared_pipeline_sbt_bytes)
        provider._scenes.add(self)

    def _trace_function(self, typed):
        api = self.provider._loaded.api
        return api.trace_typed if typed else api.trace

    @property
    def vertex_count(self):
        return self._definition.parameters["vertex_count"]

    @property
    def triangle_count(self):
        return self._definition.parameters["triangle_count"]

    @property
    def allow_update(self):
        return self._definition.parameters["allow_update"]

    @property
    def closed(self):
        return self._scene is None

    def record(self, ray_count, *, rays="rays", hits="hits"):
        self._validate_lifetime()
        return OptixRayQueryRecording(self, ray_count, rays=rays, hits=hits)

    def trace(self, rays, hits):
        ray_count = _ray_storage(rays, 8, (f32,), "rays")[1]
        self.record(ray_count).execute({"rays": rays, "hits": hits})
        return hits

    def record_typed(
        self,
        ray_count,
        *,
        rays="rays",
        hits="hits",
        hit_indices="hit_indices",
        alpha_masks=None,
        face_rules=None,
        any_hit=False,
        graph_fixed_query=True,
        scene=None,
    ):
        """Record f32 (t,u,v,0) and i32/u32 (primitive,instance,custom,hit).

        Misses write (-1,0,0,0) and (-1,-1,-1,0), with UINT32_MAX for u32.
        This single-instance scene has instance ordinal and custom ID zero.
        face_rules has one two_sided/front_only or OptixFaceRuleTable entry;
        it filters geometric facing before candidate acceptance, AND alpha.
        t is the ray parameter (distance only for unit directions); triangle
        weights are (1-u-v,u,v). Scalar (N,4) and AOS vector-4 layouts are accepted.
        """
        self._validate_lifetime()
        return OptixRayQueryRecording(
            self,
            ray_count,
            rays=rays,
            hits=hits,
            hit_indices=hit_indices,
            alpha_masks=alpha_masks,
            face_rules=face_rules,
            any_hit=any_hit,
            graph_fixed_query=graph_fixed_query,
            scene_binding=scene,
        )

    def record_occlusion(self, ray_count, *, rays="rays", occluded="occluded", alpha_masks=None, face_rules=None,
                         graph_fixed_query=True, scene=None):
        """Write one i32/u32 flag per ray without producing full hit records.

        Output is contiguous scalar (N,) or (N,1) storage: 1 for the first
        accepted intersection, 0 for a miss. alpha_masks, when provided, has
        one entry and follows record_typed's filtering policy. face_rules uses
        that same candidate policy, before accepting an occluder.
        """
        self._validate_lifetime()
        return OptixRayQueryRecording(
            self,
            ray_count,
            rays=rays,
            hits=occluded,
            alpha_masks=alpha_masks,
            face_rules=face_rules,
            any_hit=True,
            _occlusion=True,
            graph_fixed_query=graph_fixed_query,
            scene_binding=scene,
        )

    def trace_typed(self, rays, hits, hit_indices):
        self.record_typed(_ray_storage(rays, 8, (f32,), "rays")[1]).execute(
            {"rays": rays, "hits": hits, "hit_indices": hit_indices}
        )
        return hits, hit_indices

    def record_refit(self, *, vertices="vertices"):
        self._validate_lifetime()
        if not self.allow_update:
            raise TaichiRuntimeError("OptiX scene was not created for updates")
        return OptixRayRefitRecording(self, vertices=vertices)

    def refit(self, vertices):
        self.record_refit().execute({"vertices": vertices})
        return self

    def _validate_lifetime(self):
        if self._scene is None:
            raise TaichiRuntimeError("OptixTriangleScene has been closed")
        self.provider._validate_lifetime()
        validate_runtime_generation(
            self,
            "OptixTriangleScene belongs to a previous Taichi runtime generation",
        )

    def memory_report(self):
        return aggregate_ray_memory(self)

    def _local_memory_report(self):
        resident = self._scene is not None and runtime_generation_matches(self)
        memory = self._memory
        components = (
            HardwareMemoryComponent(
                "gas_storage",
                int(memory.gas_bytes),
                True,
                "provider_generation",
                "provider",
                resident=resident,
            ),
            HardwareMemoryComponent(
                "identity_ias_storage",
                int(memory.ias_bytes),
                True,
                "provider_generation",
                "provider",
                resident=resident,
            ),
            HardwareMemoryComponent(
                "build_update_scratch",
                int(memory.build_update_scratch_bytes),
                True,
                "provider_generation",
                "provider",
                resident=resident,
            ),
            HardwareMemoryComponent(
                "instance_and_launch_params",
                int(memory.instance_bytes + memory.launch_params_bytes),
                True,
                "provider_generation",
                "provider",
                resident=resident,
            ),
        )
        return make_memory_report(
            "optix_triangle_ray",
            "cuda",
            components,
            lifecycle_state="ready" if resident else "closed",
            ownership_scope="provider_context_and_scene_generation",
        )

    def _graph_provider_memory_report(self):
        return self._local_memory_report()

    def _graph_provider_memory_dependencies(self):
        return (self.provider, *tuple(getattr(self, "_fixed_queries", ()))) if ray_resource_resident(self) else ()

    def close(self):
        if self._scene is None:
            return None
        from ._optix_fixed_query import close_fixed_queries

        close_fixed_queries(self)
        scene = self._scene
        if runtime_generation_matches(self):
            self._runtime_prog.synchronize()
            result = int(_invoke_cold(
                self._runtime_prog, self.provider._loaded.api.destroy_triangle_scene, scene
            ))
            if result != _SUCCESS:
                raise TaichiRuntimeError(_provider_error(self.provider._loaded.api))
        self._scene = None
        return None

    destroy = close

    def __enter__(self):
        self._validate_lifetime()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False


def load_provider(library_path=None, *, validation=False, provider_path=None, required_features=()):
    """Load OptiX with an optional explicit Forge adapter path.

    ``library_path`` remains the user-provided vendor runtime. ``provider_path``
    is for an explicit local Forge C-ABI adapter and is never treated as a
    vendor runtime candidate or installed into the runtime wheel.
    ``required_features`` has the same cold selection contract as OptixProvider.
    """

    return OptixProvider(
        library_path, validation=validation, provider_path=provider_path, required_features=required_features
    )


def is_loaded():
    return bool(passive_status()["library_loaded"])


__all__ = [
    "OptixFaceRuleTable",
    "OptixOpacityMicromap",
    "OptixGASRefitRecording",
    "OptixInstanceRefitRecording",
    "OptixInstanceScene",
    "OptixProvider",
    "OptixRayInstance",
    "OptixRayQueryRecording",
    "OptixRayRefitRecording",
    "OptixTriangleGAS",
    "OptixTriangleScene",
    "PROVIDER_ABI_NAME",
    "PROVIDER_ABI_VERSION",
    "SUPPORTED_OPTIX_ABIS",
    "is_loaded",
    "load_provider",
    "passive_status",
    "probe_provider",
]
