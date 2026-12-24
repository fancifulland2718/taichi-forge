"""Program-bound workspace ownership, cache lookup and retirement."""

import os
import threading
from collections import OrderedDict
from taichi_forge.lang.impl import current_cfg, get_runtime
from taichi_forge.lang.misc import cuda, vulkan
from ._diagnostics import _primitive_backend_name
from ._providers import _clear_program_capability_caches, _is_native_primitive_prog_method_name
from ._views import _primitive_plan_object_keys


def _read_nonnegative_int_env(name, default):
    try:
        value = int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default
    return max(0, value)

_DEFAULT_WORKSPACE_CACHE_LIMIT = _read_nonnegative_int_env(
    "TAICHI_FORGE_DEFAULT_WORKSPACE_CACHE_LIMIT", 64
)

_DEFAULT_WORKSPACE_CONTEXT_LIMIT = _read_nonnegative_int_env(
    "TAICHI_FORGE_DEFAULT_WORKSPACE_CONTEXT_LIMIT", 16
)

_default_workspace_caches = OrderedDict()

_default_workspace_cache_lock = threading.RLock()


def _clear_workspace_safely(workspace):
    try:
        workspace.clear()
    except Exception:  # pylint: disable=broad-exception-caught
        pass


def clear_default_workspaces():
    """Release implicit workspaces cached for workspace=None public calls.

    The caller must first quiesce primitive submissions. Cache metadata is
    detached atomically, but clearing an explicitly in-use workspace is not a
    supported concurrent operation.
    """

    with _default_workspace_cache_lock:
        caches = list(_default_workspace_caches.values())
        _default_workspace_caches.clear()
    for cache in caches:
        for workspace in list(cache.values()):
            _clear_workspace_safely(workspace)
        cache.clear()
    _clear_program_capability_caches()


def _default_workspace_context_key():
    runtime = get_runtime()
    return (
        id(runtime),
        id(runtime.prog),
        current_cfg().arch,
        threading.get_ident(),
    )


def _default_workspace_cache_enabled_for_kind(kind):
    arch = current_cfg().arch
    if arch == cuda:
        return kind in (
            "scatter_add",
            "bucket_builder",
            "grouped_reduce",
            "segmented",
        )
    if arch == vulkan:
        return kind in (
            "indexed_copy",
            "bucket_builder",
            "grouped_reduce",
            "segmented",
        )
    return True


def _default_workspace_cache_for_current_program(kind):
    if (
        _DEFAULT_WORKSPACE_CACHE_LIMIT <= 0
        or _DEFAULT_WORKSPACE_CONTEXT_LIMIT <= 0
    ):
        return None
    if not _default_workspace_cache_enabled_for_kind(kind):
        return None
    context_key = _default_workspace_context_key()
    with _default_workspace_cache_lock:
        cache = _default_workspace_caches.get(context_key)
        if cache is not None:
            _default_workspace_caches.move_to_end(context_key)
            return cache
        if len(_default_workspace_caches) >= _DEFAULT_WORKSPACE_CONTEXT_LIMIT:
            # Do not evict or clear a foreign thread's cache. New threads use
            # an uncached workspace until the next quiescent clear/reset.
            return None
        cache = OrderedDict()
        _default_workspace_caches[context_key] = cache
        return cache


def _default_workspace_key(kind, objects, semantic_key):
    return (
        kind,
        _primitive_plan_object_keys(objects),
        tuple(semantic_key),
    )


def _get_default_workspace(kind, objects, semantic_key, factory):
    cache = _default_workspace_cache_for_current_program(kind)
    if cache is None:
        workspace = factory()
        workspace._default_workspace_cache_active = False
        return workspace
    cache_key = _default_workspace_key(kind, objects, semantic_key)
    with _default_workspace_cache_lock:
        workspace = cache.get(cache_key)
        if workspace is not None:
            cache.move_to_end(cache_key)
            workspace._default_workspace_cache_active = True
            return workspace

    workspace = factory()
    with _default_workspace_cache_lock:
        # A quiescent reset/explicit clear may have detached this context while
        # the workspace factory allocated its buffers.
        if not any(
            candidate is cache for candidate in _default_workspace_caches.values()
        ):
            workspace._default_workspace_cache_active = False
            return workspace
        existing = cache.get(cache_key)
        if existing is not None:
            cache.move_to_end(cache_key)
            existing._default_workspace_cache_active = True
            _clear_workspace_safely(workspace)
            return existing
        while len(cache) >= _DEFAULT_WORKSPACE_CACHE_LIMIT:
            # Do not call clear() here: the evicted workspace may still be
            # referenced by an asynchronous submission that just returned.
            cache.popitem(last=False)
        workspace._default_workspace_cache_active = True
        cache[cache_key] = workspace
        return workspace


def _workspace_uses_default_cache(workspace):
    return bool(getattr(workspace, "_default_workspace_cache_active", False))


def get_primitive_workspace_statistics():
    """Snapshot Program-retained and Python logical primitive workspace bytes.

    The two byte domains are intentionally separate and must not be added:
    multiple Python workspaces may share the same Program-owned provider arena.
    CUDA Toolkit-reference and driver-only providers also share one arena per
    primitive family, so reference provider names are reported as aliases of
    the canonical driver provider instead of being counted twice.
    This metadata query does not synchronize submitted backend work.
    """

    runtime = get_runtime()
    prog = runtime.prog
    backend = _primitive_backend_name(current_cfg().arch)
    provider_prefixes = {
        "cpu": ("cpu_",),
        "cuda": ("cuda_",),
        "vulkan": ("vulkan_",),
    }.get(backend, ())
    provider_aliases = {}
    if backend == "cuda":
        provider_aliases = {
            "cuda_cub_check_count": "cuda_device_check_count",
            "cuda_cub_histogram": "cuda_device_histogram",
            "cuda_cub_metric_reduce": "cuda_device_metric_reduce",
            "cuda_cub_radix_sort": "cuda_device_radix_sort",
            "cuda_cub_reduce": "cuda_device_reduce",
            "cuda_cub_scan": "cuda_device_scan",
            "cuda_cub_select": "cuda_device_compact",
        }
    provider_bytes = {}
    provider_errors = {}
    if prog is not None:
        workspace_methods = {
            name
            for name in dir(type(prog))
            if name.endswith("_workspace_bytes")
            and _is_native_primitive_prog_method_name(name)
            and name.startswith(provider_prefixes)
        }
        for name in sorted(workspace_methods):
            provider = name[: -len("_workspace_bytes")]
            canonical_provider = provider_aliases.get(provider, provider)
            canonical_method = f"{canonical_provider}_workspace_bytes"
            if provider != canonical_provider and canonical_method in workspace_methods:
                continue
            try:
                provider_bytes[canonical_provider] = int(getattr(prog, name)())
            except Exception as exc:  # pylint: disable=broad-exception-caught
                provider_errors[name] = type(exc).__name__

    logical_current = 0
    logical_peak = 0
    entry_count = 0
    with _default_workspace_cache_lock:
        context_count = len(_default_workspace_caches)
        for cache in _default_workspace_caches.values():
            entry_count += len(cache)
            for workspace in cache.values():
                logical_current += int(
                    getattr(workspace, "workspace_bytes_current", 0)
                )
                logical_peak += int(getattr(workspace, "workspace_bytes_peak", 0))

    return {
        "schema_version": 1,
        "initialized": prog is not None,
        "backend": backend,
        "program_provider_bytes": dict(sorted(provider_bytes.items())),
        "program_provider_bytes_total": sum(provider_bytes.values()),
        "program_provider_aliases": dict(sorted(provider_aliases.items())),
        "program_provider_errors": dict(sorted(provider_errors.items())),
        "default_cache": {
            "context_count": context_count,
            "entry_count": entry_count,
            "logical_workspace_bytes_current": logical_current,
            "logical_workspace_bytes_peak": logical_peak,
            "entry_limit_per_context": _DEFAULT_WORKSPACE_CACHE_LIMIT,
            "context_limit": _DEFAULT_WORKSPACE_CONTEXT_LIMIT,
            "ownership": "per_python_thread",
        },
    }


def _default_workspace_replay_enabled(workspace, kind):
    if not _workspace_uses_default_cache(workspace):
        return False
    arch = current_cfg().arch
    if kind == "reduce" and arch == vulkan:
        return False
    if kind == "transform" and arch in (cuda, vulkan):
        return False
    return True
