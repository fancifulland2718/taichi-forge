"""Reusable native execution plans, matching and graph recording."""

from taichi_forge.graph._native import NativeGraphExecutable, NativeGraphNode
from taichi_forge.algorithms._planning import _diagnostics
from ._diagnostics import _record_primitive_diagnostic
from ._providers import _PROG_METHOD_MISSING, _current_program, _invoke_prog_method_result, _prog_method_descriptor
from ._views import _primitive_plan_object_key, _primitive_plan_object_keys


class _NativePrimitivePlan:
    """Cached native call for a proven primitive view.

    This is intentionally a Python-side plan only. It does not generate Taichi
    IR, does not enter offline cache keys, and does not change the C++ ABI.
    """

    __slots__ = (
        "backend",
        "method_name",
        "objects",
        "object_keys",
        "semantic_key",
        "call_args",
        "prog_id",
        "method_descriptor",
        "definition",
        "value_type",
        "n",
    )

    def __init__(
        self,
        backend,
        method_name,
        objects,
        semantic_key,
        call_args,
        prog,
        value_type,
        n,
        definition=None,
    ):
        self.definition = definition
        self.backend = backend
        self.method_name = method_name
        self.objects = tuple(objects)
        self.semantic_key = tuple(semantic_key)
        self.call_args = tuple(call_args)
        self.prog_id = id(prog)
        self.method_descriptor = _prog_method_descriptor(prog, method_name)
        self.value_type = value_type
        self.n = int(n)
        self.object_keys = tuple(
            _primitive_plan_object_key(obj) for obj in self.objects
        )

    def matches_request(self, backend, objects, semantic_key):
        if self.backend != backend or self.semantic_key != tuple(semantic_key):
            return False
        objects = tuple(objects)
        if len(self.objects) != len(objects):
            return False
        if all(cached is current for cached, current in zip(self.objects, objects)):
            return True
        object_keys = tuple(_primitive_plan_object_key(obj) for obj in objects)
        return self._object_keys() == object_keys

    def matches_hot_request(self, backend, objects):
        """Fast exact-object match for steady-state replay.

        The full cache-key path below supports wrapper reconstruction and is
        still used on misses. This path intentionally mirrors a warmed JIT
        kernel launch: same objects, same prepared native plan, then launch.
        """

        if self.backend != backend:
            return False
        return _same_exact_objects(self.objects, objects)

    def cache_key(self):
        return (self.backend, self._object_keys(), self.semantic_key)

    def execution_key(self):
        return self.cache_key()

    def _object_keys(self):
        return self.object_keys

    def matches_program(self, prog):
        return id(prog) == self.prog_id

    def invoke(self, prog):
        if _diagnostics._primitive_diagnostics_enabled:
            _record_primitive_diagnostic("native_plan.invoke.calls")
            _record_primitive_diagnostic(f"native_plan.invoke.{self.method_name}")
        if self.method_descriptor is not None:
            temp_bytes = self.method_descriptor(prog, *self.call_args)
        else:
            temp_bytes = _invoke_prog_method_result(
                prog, self.method_name, *self.call_args
            )
            if temp_bytes is _PROG_METHOD_MISSING:
                if _diagnostics._primitive_diagnostics_enabled:
                    _record_primitive_diagnostic("native_plan.invoke.missing")
                return None
        return 0 if temp_bytes is None else temp_bytes


class _NativePrimitivePlanGraphExecutable(NativeGraphExecutable):
    def __init__(self, plan, kind):
        self.plan = plan
        self.kind = kind

    def prewarm(self):
        self.run()
        return self

    def _export_aot(self, context):
        from taichi_forge.algorithms._exports._diagnostic_export import export_result_plan

        export_result_plan(self, context)

    def run(self):
        prog = _current_program()
        if not self.plan.matches_program(prog) or self.plan.invoke(prog) is None:
            raise RuntimeError(
                f"{self.kind} native graph node is not valid for the current runtime."
            )

    @property
    def debug_info(self):
        return {
            "kind": self.kind,
            "backend": self.plan.backend,
            "method": self.plan.method_name,
            "value_type": self.plan.value_type,
            "n": self.plan.n,
        }


class _NativePrimitivePlanGraphNode(NativeGraphNode):
    def __init__(self, plan, kind):
        self.plan = plan
        self.kind = kind

    def compile(self):
        return _NativePrimitivePlanGraphExecutable(self.plan, self.kind)


def _primitive_stage_signature(plans):
    return tuple(
        (plan.backend, plan.method_name, plan.semantic_key, plan.value_type, plan.n)
        for plan in plans
    )


def _has_sequence_len(items):
    try:
        len(items)
    except TypeError:
        return False
    return True


def _same_exact_objects(cached_objects, current_objects):
    try:
        if len(cached_objects) != len(current_objects):
            return False
    except TypeError:
        current_objects = tuple(current_objects)
        if len(cached_objects) != len(current_objects):
            return False
    return all(
        cached is current for cached, current in zip(cached_objects, current_objects)
    )


def _same_tuple_items(cached_items, current_items):
    if cached_items is current_items:
        return True
    if isinstance(current_items, tuple):
        return cached_items == current_items
    try:
        if len(cached_items) != len(current_items):
            return False
    except TypeError:
        return cached_items == tuple(current_items)
    return all(cached == current for cached, current in zip(cached_items, current_items))


class _PrimitiveExecutionPlan:
    """Cached replay plan for a stable sequence of native primitive stages."""

    __slots__ = (
        "backend",
        "objects",
        "object_keys",
        "semantic_key",
        "plans",
        "stage_calls",
        "prog_id",
        "stage_signature",
    )

    def __init__(self, backend, objects, semantic_key, plans, prog):
        self.backend = backend
        self.objects = tuple(objects)
        self.object_keys = tuple(
            _primitive_plan_object_key(obj) for obj in self.objects
        )
        self.semantic_key = tuple(semantic_key)
        self.plans = tuple(plans)
        self.stage_calls = tuple(
            (plan.method_descriptor, plan.method_name, plan.call_args)
            for plan in self.plans
        )
        self.prog_id = id(prog)
        self.stage_signature = _primitive_stage_signature(self.plans)

    def matches_request(self, backend, objects, semantic_key):
        if self.backend != backend or self.semantic_key != tuple(semantic_key):
            return False
        objects = tuple(objects)
        if len(self.objects) != len(objects):
            return False
        if all(cached is current for cached, current in zip(self.objects, objects)):
            return True
        object_keys = tuple(_primitive_plan_object_key(obj) for obj in objects)
        return self._object_keys() == object_keys

    def matches_hot_request(self, backend, objects):
        if self.backend != backend:
            return False
        return _same_exact_objects(self.objects, objects)

    def cache_key(self):
        return (self.backend, self._object_keys(), self.semantic_key)

    def execution_key(self):
        return (self.cache_key(), self.stage_signature)

    def _object_keys(self):
        return self.object_keys

    def matches_program(self, prog):
        return id(prog) == self.prog_id

    def invoke(self, prog):
        temp_bytes_peak = 0
        if _diagnostics._primitive_diagnostics_enabled:
            _record_primitive_diagnostic("native_plan_group.invoke.calls")
            _record_primitive_diagnostic(
                "native_plan_group.invoke.stages", len(self.stage_calls)
            )
        for descriptor, method_name, call_args in self.stage_calls:
            if _diagnostics._primitive_diagnostics_enabled:
                _record_primitive_diagnostic(f"native_plan.invoke.{method_name}")
            if descriptor is not None:
                temp_bytes = descriptor(prog, *call_args)
            else:
                temp_bytes = _invoke_prog_method_result(prog, method_name, *call_args)
                if temp_bytes is _PROG_METHOD_MISSING:
                    if _diagnostics._primitive_diagnostics_enabled:
                        _record_primitive_diagnostic("native_plan.invoke.missing")
                    return None
            temp_bytes = 0 if temp_bytes is None else temp_bytes
            temp_bytes_peak = max(temp_bytes_peak, temp_bytes)
        return temp_bytes_peak


class _NativePrimitivePlanGroup(_PrimitiveExecutionPlan):
    """Backward-compatible name for component execution plans."""


def _native_plan_cache_key_from_object_keys(backend, object_keys, semantic_key):
    return (backend, tuple(object_keys), tuple(semantic_key))


def _native_plan_cache_key(backend, objects, semantic_key):
    return _native_plan_cache_key_from_object_keys(
        backend, _primitive_plan_object_keys(objects), semantic_key
    )


def _native_plan_matches_request_cached(
    plan, backend, objects, semantic_key, object_keys=None
):
    if (
        plan is None
        or plan.backend != backend
        or plan.semantic_key != tuple(semantic_key)
    ):
        return False, object_keys
    objects = tuple(objects)
    if len(plan.objects) != len(objects):
        return False, object_keys
    same_objects = True
    for cached, current in zip(plan.objects, objects):
        if cached is not current:
            same_objects = False
            break
    if same_objects:
        return True, object_keys
    if object_keys is None:
        object_keys = _primitive_plan_object_keys(objects)
    return plan._object_keys() == object_keys, object_keys


def _native_plan_request_matches(plan, backend, objects, semantic_key):
    matched, _ = _native_plan_matches_request_cached(
        plan, backend, objects, semantic_key
    )
    return matched


def _component_group_semantic_key(*items):
    return ("component_group", *items)


def _try_hot_native_plan(plan, backend, objects, on_success, semantic_key=None):
    if backend is None or plan is None:
        return False
    if semantic_key is not None and not _same_tuple_items(plan.semantic_key, semantic_key):
        return False
    if not plan.matches_hot_request(backend, objects):
        return False
    prog = _current_program()
    if not plan.matches_program(prog):
        return False
    temp_bytes = plan.invoke(prog)
    if temp_bytes is None:
        return False
    on_success(plan, temp_bytes)
    return True


def _try_hot_native_plan_group(group, backend, objects, on_success, semantic_key=None):
    if backend is None or group is None:
        return False
    if semantic_key is not None and not _same_tuple_items(group.semantic_key, semantic_key):
        return False
    if not group.matches_hot_request(backend, objects):
        return False
    prog = _current_program()
    if not group.matches_program(prog):
        return False
    temp_bytes = group.invoke(prog)
    if temp_bytes is None:
        return False
    on_success(group, temp_bytes)
    return True


def _native_plan_cache_lookup_by_object_keys(
    plan_cache, backend, object_keys, semantic_key
):
    if plan_cache is None:
        return None
    key = _native_plan_cache_key_from_object_keys(backend, object_keys, semantic_key)
    return plan_cache.get(key)


def _native_plan_cache_lookup(plan_cache, backend, objects, semantic_key):
    if plan_cache is None:
        return None
    return _native_plan_cache_lookup_by_object_keys(
        plan_cache, backend, _primitive_plan_object_keys(objects), semantic_key
    )


def _native_plan_cache_store(plan_cache, plan):
    if plan_cache is None:
        return
    plan_cache[plan.cache_key()] = plan


def _try_native_plan_from_cache(
    current_plan,
    plan_cache,
    backend,
    objects,
    on_success,
    semantic_key,
):
    if _diagnostics._primitive_diagnostics_enabled:
        _record_primitive_diagnostic("native_plan.lookup.calls")
    if backend is None:
        if _diagnostics._primitive_diagnostics_enabled:
            _record_primitive_diagnostic("native_plan.lookup.miss.no_backend")
        return False
    hot_lookup_ready = _has_sequence_len(objects) and _has_sequence_len(semantic_key)
    if hot_lookup_ready and _try_hot_native_plan(
        current_plan, backend, objects, on_success, semantic_key=semantic_key
    ):
        if _diagnostics._primitive_diagnostics_enabled:
            _record_primitive_diagnostic("native_plan.lookup.hot_hit")
        return True
    objects = tuple(objects)
    semantic_key = tuple(semantic_key)
    if not hot_lookup_ready and _try_hot_native_plan(
        current_plan, backend, objects, on_success, semantic_key=semantic_key
    ):
        if _diagnostics._primitive_diagnostics_enabled:
            _record_primitive_diagnostic("native_plan.lookup.hot_hit")
        return True
    plan = current_plan
    matched, object_keys = _native_plan_matches_request_cached(
        plan, backend, objects, semantic_key
    )
    cache_lookup_used = False
    if not matched:
        if plan_cache is None:
            if _diagnostics._primitive_diagnostics_enabled:
                _record_primitive_diagnostic("native_plan.lookup.miss.no_cache")
            return False
        if object_keys is None:
            object_keys = _primitive_plan_object_keys(objects)
        cache_lookup_used = True
        plan = _native_plan_cache_lookup_by_object_keys(
            plan_cache, backend, object_keys, semantic_key
        )
        matched, object_keys = _native_plan_matches_request_cached(
            plan, backend, objects, semantic_key, object_keys
        )
    if not matched:
        if _diagnostics._primitive_diagnostics_enabled:
            _record_primitive_diagnostic("native_plan.lookup.miss")
        return False
    prog = _current_program()
    if not plan.matches_program(prog):
        if _diagnostics._primitive_diagnostics_enabled:
            _record_primitive_diagnostic("native_plan.lookup.miss.program")
        return False
    temp_bytes = plan.invoke(prog)
    if temp_bytes is None:
        if _diagnostics._primitive_diagnostics_enabled:
            _record_primitive_diagnostic("native_plan.lookup.miss.invoke")
        return False
    on_success(plan, temp_bytes)
    if _diagnostics._primitive_diagnostics_enabled:
        _record_primitive_diagnostic(
            "native_plan.lookup.cache_hit"
            if cache_lookup_used
            else "native_plan.lookup.active_hit"
        )
    return True


def _record_native_primitive_plan(
    plan_cache,
    backend,
    method_name,
    objects,
    semantic_key,
    call_args,
    prog,
    value_type,
    n,
    definition=None,
):
    plan = _NativePrimitivePlan(
        backend=backend,
        method_name=method_name,
        objects=objects,
        semantic_key=semantic_key,
        call_args=call_args,
        prog=prog,
        value_type=value_type,
        n=n,
        definition=definition,
    )
    _native_plan_cache_store(plan_cache, plan)
    if _diagnostics._primitive_diagnostics_enabled:
        _record_primitive_diagnostic("native_plan.record.calls")
        _record_primitive_diagnostic(f"native_plan.record.{method_name}")
    return plan


def _record_native_plan_group(
    plan_groups,
    backend,
    objects,
    semantic_key,
    plans,
    prog=None,
):
    if backend is None or not plans:
        return None
    if prog is None:
        prog = _current_program()
    group = _NativePrimitivePlanGroup(backend, objects, semantic_key, plans, prog)
    if plan_groups is not None:
        plan_groups[group.cache_key()] = group
    if _diagnostics._primitive_diagnostics_enabled:
        _record_primitive_diagnostic("native_plan_group.record.calls")
        _record_primitive_diagnostic("native_plan_group.record.stages", len(plans))
    return group


def _try_native_plan_group_from_cache(
    current_group,
    plan_groups,
    backend,
    objects,
    semantic_key,
    on_success,
):
    if _diagnostics._primitive_diagnostics_enabled:
        _record_primitive_diagnostic("native_plan_group.lookup.calls")
    if backend is None:
        if _diagnostics._primitive_diagnostics_enabled:
            _record_primitive_diagnostic("native_plan_group.lookup.miss.no_backend")
        return False
    hot_lookup_ready = _has_sequence_len(objects) and _has_sequence_len(semantic_key)
    if hot_lookup_ready and _try_hot_native_plan_group(
        current_group,
        backend,
        objects,
        on_success,
        semantic_key=semantic_key,
    ):
        if _diagnostics._primitive_diagnostics_enabled:
            _record_primitive_diagnostic("native_plan_group.lookup.hot_hit")
        return True
    objects = tuple(objects)
    semantic_key = tuple(semantic_key)
    if not hot_lookup_ready and _try_hot_native_plan_group(
        current_group,
        backend,
        objects,
        on_success,
        semantic_key=semantic_key,
    ):
        if _diagnostics._primitive_diagnostics_enabled:
            _record_primitive_diagnostic("native_plan_group.lookup.hot_hit")
        return True
    group = current_group
    matched, object_keys = _native_plan_matches_request_cached(
        group, backend, objects, semantic_key
    )
    cache_lookup_used = False
    if not matched:
        if plan_groups is None:
            if _diagnostics._primitive_diagnostics_enabled:
                _record_primitive_diagnostic("native_plan_group.lookup.miss.no_cache")
            return False
        if object_keys is None:
            object_keys = _primitive_plan_object_keys(objects)
        cache_lookup_used = True
        group = _native_plan_cache_lookup_by_object_keys(
            plan_groups, backend, object_keys, semantic_key
        )
        matched, object_keys = _native_plan_matches_request_cached(
            group, backend, objects, semantic_key, object_keys
        )
    if not matched:
        if _diagnostics._primitive_diagnostics_enabled:
            _record_primitive_diagnostic("native_plan_group.lookup.miss")
        return False
    prog = _current_program()
    if not group.matches_program(prog):
        if _diagnostics._primitive_diagnostics_enabled:
            _record_primitive_diagnostic("native_plan_group.lookup.miss.program")
        return False
    temp_bytes = group.invoke(prog)
    if temp_bytes is None:
        if _diagnostics._primitive_diagnostics_enabled:
            _record_primitive_diagnostic("native_plan_group.lookup.miss.invoke")
        return False
    on_success(group, temp_bytes)
    if _diagnostics._primitive_diagnostics_enabled:
        _record_primitive_diagnostic(
            "native_plan_group.lookup.cache_hit"
            if cache_lookup_used
            else "native_plan_group.lookup.active_hit"
        )
    return True


def _record_native_component_plan_group(
    plan_groups, backend, objects, semantic_items, plans
):
    return _record_native_plan_group(
        plan_groups,
        backend,
        objects,
        _component_group_semantic_key(*semantic_items),
        plans,
    )


def _try_native_component_plan_group(
    plan_groups,
    backend,
    objects,
    semantic_items,
    on_success,
    current_group=None,
):
    semantic_key = _component_group_semantic_key(*semantic_items)
    return _try_native_plan_group_from_cache(
        current_group,
        plan_groups,
        backend,
        objects,
        semantic_key,
        on_success,
    )
