"""Runtime diagnostics, legacy fallback policy and provider accounting."""

import os
import threading
import warnings
from taichi_forge.lang.misc import arm64, cuda, vulkan, x64

_CUDA_CUB_SORT_METHODS = {"cuda_cub_native", "cuda_cub_split32", "cuda_cub_u32"}

_CUDA_TOOLKIT_REFERENCE_METHODS = _CUDA_CUB_SORT_METHODS | {"cuda_cub"}

_LEGACY_HELPER_AUTO_FALLBACK_ENV = "TAICHI_FORGE_LEGACY_HELPER_AUTO_FALLBACK"

_legacy_helper_auto_fallback_enabled = None

_legacy_helper_fallback_counting_enabled = False

_legacy_helper_fallback_counts = {}

_primitive_diagnostics_enabled = bool(
    int(os.environ.get("TAICHI_FORGE_PRIMITIVE_DIAGNOSTICS", "0"))
)

_primitive_diagnostic_counts = {}

_primitive_provider_fallback_counts = {}

_primitive_diagnostics_lock = threading.RLock()


def _warn_cuda_toolkit_reference_method(method):
    if method not in _CUDA_TOOLKIT_REFERENCE_METHODS:
        return
    warnings.warn(
        f"method={method!r} is a deprecated CUDA Toolkit reference path. "
        "Application code should use method='auto' or method='cuda_device'; "
        "reference methods are absent from standard runtime wheels and may be "
        "removed in a future release.",
        DeprecationWarning,
        stacklevel=3,
    )


def _env_legacy_helper_auto_fallback_enabled():
    value = os.environ.get(_LEGACY_HELPER_AUTO_FALLBACK_ENV)
    if value is None:
        return True
    normalized = value.strip().lower()
    if normalized in ("0", "false", "off", "no", "native", "native_only", "strict"):
        return False
    if normalized in ("1", "true", "on", "yes", "legacy", "fallback"):
        return True
    return True


def legacy_helper_auto_fallback_enabled():
    global _legacy_helper_auto_fallback_enabled
    if _legacy_helper_auto_fallback_enabled is not None:
        return _legacy_helper_auto_fallback_enabled
    _legacy_helper_auto_fallback_enabled = _env_legacy_helper_auto_fallback_enabled()
    return _legacy_helper_auto_fallback_enabled


def set_legacy_helper_auto_fallback_enabled(enabled):
    global _legacy_helper_auto_fallback_enabled
    _legacy_helper_auto_fallback_enabled = bool(enabled)


def reset_legacy_helper_auto_fallback_policy():
    global _legacy_helper_auto_fallback_enabled
    _legacy_helper_auto_fallback_enabled = None


def clear_legacy_helper_fallback_counts():
    with _primitive_diagnostics_lock:
        _legacy_helper_fallback_counts.clear()


def legacy_helper_fallback_counting_enabled():
    return _legacy_helper_fallback_counting_enabled


def set_legacy_helper_fallback_counting_enabled(enabled, clear=False):
    global _legacy_helper_fallback_counting_enabled
    _legacy_helper_fallback_counting_enabled = bool(enabled)
    if clear:
        clear_legacy_helper_fallback_counts()


def get_legacy_helper_fallback_counts(reset=False):
    with _primitive_diagnostics_lock:
        counts = dict(_legacy_helper_fallback_counts)
        if reset:
            _legacy_helper_fallback_counts.clear()
    return counts


def _record_legacy_helper_fallback(op_name, method, explicit_method):
    if method == "auto" and not legacy_helper_auto_fallback_enabled():
        if _primitive_diagnostics_enabled:
            _record_primitive_diagnostic(
                "provider.rejection.legacy_helper_auto_disabled"
            )
        raise RuntimeError(
            f"{op_name.removeprefix('experimental_')} method='auto' reached legacy Taichi-kernel fallback, "
            "but auto fallback is disabled. Use an available native method, "
            f"pass method='{explicit_method}' explicitly, or re-enable "
            f"{_LEGACY_HELPER_AUTO_FALLBACK_ENV}."
        )
    key = (op_name, method)
    with _primitive_diagnostics_lock:
        if _primitive_diagnostics_enabled:
            fallback_key = (op_name, method, explicit_method)
            _primitive_provider_fallback_counts[fallback_key] = (
                _primitive_provider_fallback_counts.get(fallback_key, 0) + 1
            )
        if _legacy_helper_fallback_counting_enabled:
            _legacy_helper_fallback_counts[key] = (
                _legacy_helper_fallback_counts.get(key, 0) + 1
            )


def _should_record_legacy_helper_fallback(method):
    return method == "auto" or _legacy_helper_fallback_counting_enabled


def clear_primitive_diagnostics():
    with _primitive_diagnostics_lock:
        _primitive_diagnostic_counts.clear()
        _primitive_provider_fallback_counts.clear()


def set_primitive_diagnostics_enabled(enabled, clear=False):
    global _primitive_diagnostics_enabled
    with _primitive_diagnostics_lock:
        _primitive_diagnostics_enabled = bool(enabled)
        if clear:
            _primitive_diagnostic_counts.clear()
            _primitive_provider_fallback_counts.clear()


def get_primitive_diagnostics(reset=False):
    with _primitive_diagnostics_lock:
        counts = dict(_primitive_diagnostic_counts)
        if reset:
            _primitive_diagnostic_counts.clear()
            _primitive_provider_fallback_counts.clear()
    return counts


def _record_primitive_diagnostic(name, amount=1):
    with _primitive_diagnostics_lock:
        _primitive_diagnostic_counts[name] = (
            _primitive_diagnostic_counts.get(name, 0) + amount
        )


def _primitive_provider_dependency_class(name):
    if name.startswith(("cuda_cub_", "cuda_toolkit_")):
        return "toolkit_reference"
    if name.startswith("cuda_device_"):
        return "driver_only"
    return "none"


def _primitive_backend_name(arch):
    if arch == cuda:
        return "cuda"
    if arch == vulkan:
        return "vulkan"
    if arch in (x64, arm64):
        return "cpu"
    return str(arch)
