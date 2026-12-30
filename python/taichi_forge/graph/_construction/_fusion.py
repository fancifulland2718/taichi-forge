"""Qualified fusion variant selection and runtime binding identity."""

import os
import numpy as np
from collections import Counter
from collections.abc import Mapping
from types import MappingProxyType
from taichi_forge._lib import core as _ti_core
from taichi_forge.lang import impl
from taichi_forge.lang._ndarray import Ndarray
from taichi_forge.lang._storage_view import DenseNdarrayView
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.graph._optimization import _GraphFusionQualificationCache

_INTERNAL_FUSION_QUALIFICATION_ENV = "TAICHI_FORGE_INTERNAL_GRAPH_FUSION_QUALIFICATION"

_INTERNAL_FUSION_EXPECTED_REPLAYS_ENV = (
    "TAICHI_FORGE_INTERNAL_GRAPH_FUSION_EXPECTED_REPLAYS"
)


def _graph_fusion_runtime_scope(backend):
    scope = {"core_commit": str(_ti_core.get_commit_hash()).lower()}
    if backend != "cuda":
        return scope
    try:
        from taichi_forge.interop import current_cuda_device_uuid

        scope.update(
            {
                "cuda_compute_capability": int(impl.get_cuda_compute_capability()),
                "cuda_device_uuid": current_cuda_device_uuid().hex(),
                "cuda_driver_api_version": int(_ti_core.cuda_driver_api_version()),
            }
        )
    except (AttributeError, RuntimeError, ValueError):
        return None
    return scope


def _graph_fusion_binding_descriptor(value):
    if isinstance(value, Ndarray):
        if value.arr is None or value.shape is None or value.dtype is None:
            return None
        try:
            shape = tuple(int(extent) for extent in value.shape)
            element_shape = tuple(int(extent) for extent in value.element_shape)
        except (AttributeError, TypeError, ValueError):
            return None
        return {
            "kind": "ndarray",
            "dtype": str(value.dtype),
            "rank": len(shape),
            "shape": shape,
            "element_shape": element_shape,
        }
    if isinstance(value, DenseNdarrayView):
        try:
            shape = tuple(int(extent) for extent in value.shape)
            element_shape = tuple(
                int(extent) for extent in value.descriptor.element_shape
            )
            dtype = str(value.descriptor.scalar_type)
        except (AttributeError, TypeError, ValueError):
            return None
        return {
            "kind": "ndarray",
            "dtype": dtype,
            "rank": len(shape),
            "shape": shape,
            "element_shape": element_shape,
        }
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.bool_)
    ):
        scalar = value.item() if hasattr(value, "item") else value
        return {"kind": "scalar", "value": scalar}
    return None


def _graph_fusion_binding_descriptors(args):
    if not isinstance(args, Mapping):
        return {}
    result = {}
    for name, value in args.items():
        descriptor = _graph_fusion_binding_descriptor(value)
        if descriptor is not None:
            result[str(name)] = descriptor
    return result


def _graph_fusion_group_size(spec):
    if not spec.fusion_recipe_ids:
        return 1
    sizes = []
    for recipe_id in spec.fusion_recipe_ids:
        fields = recipe_id.split(":")
        if (
            len(fields) != 3
            or fields[0] != "fusion"
            or not fields[1].startswith("map")
            or len(fields[2]) != 24
            or any(character not in "0123456789abcdef" for character in fields[2])
        ):
            raise TaichiRuntimeError(
                f"Unsupported qualified fusion recipe {recipe_id!r}"
            )
        try:
            size = int(fields[1][3:])
        except ValueError as exc:
            raise TaichiRuntimeError(
                f"Unsupported qualified fusion recipe {recipe_id!r}"
            ) from exc
        if size < 2 or size > 4:
            raise TaichiRuntimeError(
                f"Unsupported qualified fusion recipe {recipe_id!r}"
            )
        sizes.append(size)
    return max(sizes)


def _graph_fusion_source_groups(spec, fusion_plan):
    recipes = {recipe.recipe_id: recipe for recipe in fusion_plan.candidate_recipes}
    groups = []
    claimed = set()
    for recipe_id in spec.fusion_recipe_ids:
        recipe = recipes.get(recipe_id)
        if recipe is None:
            raise TaichiRuntimeError(
                f"Qualified fusion recipe {recipe_id!r} is not in the semantic plan"
            )
        group = []
        for source_id in recipe.source_dispatch_ids:
            marker = source_id.rsplit("/dispatch:", 1)
            if len(marker) != 2 or not marker[1].isdigit():
                raise TaichiRuntimeError(
                    "Qualified fusion recipe has no exact logical dispatch ID"
                )
            logical_id = int(marker[1])
            if logical_id in claimed:
                raise TaichiRuntimeError(
                    "Qualified fusion recipes overlap one logical dispatch"
                )
            claimed.add(logical_id)
            group.append(logical_id)
        groups.append(tuple(group))
    return tuple(groups)


class _QualifiedFusionRuntimeSelector:
    def __init__(self, cache, expected_replays, space, runtime_scope):
        self._cache = cache
        self._expected_replays = expected_replays
        self._space = space
        source_commit = str(_ti_core.get_commit_hash()).lower()
        self._specs = {
            spec.spec_id: spec
            for spec in (self._space.baseline, *self._space.candidates)
        }
        self._variants = {}
        self._failures = {}
        self._entries = tuple(
            entry for entry in cache.entries
            if entry.matches_static_scope(
                semantic_plan_id=space.semantic_plan_id,
                backend=space.baseline.backend,
                source_commit=source_commit,
                runtime_scope=runtime_scope,
                expected_replays=expected_replays,
            )
        )
        self._attempts = 0
        self._qualified_selections = 0
        self._baseline_fallbacks = 0
        self._materializations = 0
        self._last_reason = "not_invoked"
        self._last_entry_id = None

    @classmethod
    def from_environment(cls, spec):
        path = os.environ.get(_INTERNAL_FUSION_QUALIFICATION_ENV, "").strip()
        if not path:
            return None
        space = spec.executable_optimization_space
        # Runtime auto-selection currently has CUDA performance evidence only.
        # CPU/Vulkan may still materialize recipes explicitly for correctness
        # qualification, but must not consume CUDA admission records.
        if space.baseline.backend != "cuda":
            return None
        raw_replays = os.environ.get(_INTERNAL_FUSION_EXPECTED_REPLAYS_ENV, "").strip()
        try:
            expected_replays = int(raw_replays)
        except ValueError as exc:
            raise TaichiRuntimeError(
                f"{_INTERNAL_FUSION_EXPECTED_REPLAYS_ENV} must be a positive integer"
            ) from exc
        if expected_replays < 1:
            raise TaichiRuntimeError(
                f"{_INTERNAL_FUSION_EXPECTED_REPLAYS_ENV} must be a positive integer"
            )
        try:
            cache = _GraphFusionQualificationCache.load(path)
        except ValueError as exc:
            raise TaichiRuntimeError(str(exc)) from exc
        runtime_scope = _graph_fusion_runtime_scope(space.baseline.backend)
        if runtime_scope is None:
            return None
        return cls(cache, expected_replays, space, runtime_scope)

    def prepare(self, graph):
        # The cache is immutable. Only the bindings can vary between calls.
        # Identical scopes can only ever be ambiguous. Keep them in the
        # matcher so a conflicting qualification still falls back to baseline.
        scopes = Counter(frozenset(entry.binding_scopes) for entry in self._entries)
        for entry in self._entries:
            if scopes[frozenset(entry.binding_scopes)] > 1:
                continue
            if entry.identity in self._variants or entry.identity in self._failures:
                continue
            spec = self._specs.get(entry.selected_spec_id)
            if (
                spec is None
                or spec is self._space.baseline
                or spec.execution_identity != entry.execution_identity
                or self._space.baseline.execution_identity != entry.baseline_execution_identity
                or self._space.selected_spec_id != self._space.baseline.spec_id
            ):
                self._failures[entry.identity] = "executable_scope_mismatch"
                continue
            try:
                instance = graph._materialize_qualified_fusion_instance(spec)
            except (RuntimeError, ValueError) as exc:
                self._failures[entry.identity] = f"materialization_failed:{type(exc).__name__}"
                continue
            self._variants[entry.identity] = instance
            self._materializations += 1

    def select(self, graph, args):
        self._attempts += 1
        bindings = _graph_fusion_binding_descriptors(args)
        matches = tuple(entry for entry in self._entries if entry.matches_bindings(bindings))
        if len(matches) != 1:
            self._baseline_fallbacks += 1
            self._last_reason = "ambiguous_qualification" if matches else "no_exact_qualification"
            self._last_entry_id = None
            return graph._instance
        self._last_entry_id = matches[0].identity
        instance = self._variants.get(self._last_entry_id)
        if instance is None:
            self._baseline_fallbacks += 1
            self._last_reason = self._failures[self._last_entry_id]
            return graph._instance
        self._qualified_selections += 1
        self._last_reason = "qualified"
        return instance

    def invalidate_runtime(self, preserve_executables=False):
        for instance in self._variants.values():
            instance.invalidate_runtime(preserve_executables=preserve_executables)
        if not preserve_executables:
            self._variants.clear()

    @property
    def stats(self):
        return MappingProxyType(
            {
                "configured": True,
                "cache_path": self._cache.source_path,
                "expected_replays": self._expected_replays,
                "attempts": self._attempts,
                "qualified_selections": self._qualified_selections,
                "baseline_fallbacks": self._baseline_fallbacks,
                "materializations": self._materializations,
                "retained_variants": len(self._variants),
                "last_reason": self._last_reason,
                "last_entry_id": self._last_entry_id,
            }
        )
