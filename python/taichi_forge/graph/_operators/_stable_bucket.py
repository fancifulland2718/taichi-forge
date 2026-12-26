"""Retain fixed bucket ports and their disjointness contract across JIT and AOT."""

from dataclasses import dataclass
from itertools import combinations

import taichi_forge as ti
from taichi_forge.algorithms._operations._stable_bucket import bucket_kernel, prepare_buckets
from taichi_forge.graph._ir import GraphAccess, ResourceEffect
from taichi_forge.graph._native import BackendCommandPlan, NativeGraphExecutable, NativeGraphNode
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent


@dataclass(frozen=True)
class StableBucketNode(NativeGraphNode, FrozenNativeRecipeSource):
    keys: ScalarNdarray
    offsets: ScalarNdarray
    indices: ScalarNdarray
    output_extent: DeviceExtent
    extent: DeviceExtent | None

    def materialize(self):
        return self.compile()

    def compile(self):
        arrays = prepare_buckets(self.keys, self.offsets, self.indices, self.output_extent, self.extent)
        return _StableBucketExecutable(self, arrays)


class _StableBucketExecutable(NativeGraphExecutable):
    exclusive_graph_submission = True

    def __init__(self, source, arrays):
        from taichi_forge.graph._graph import Arg, ArgKind, GraphBuilder

        self._source = source
        self._arrays = arrays
        self._backend = "cpu" if ti.cfg.arch in (ti.x64, ti.arm64) else ti.cfg.arch.name
        self._capacity = int(source.keys.shape[0])
        self._groups = int(source.offsets.shape[0]) - 1
        kernel = bucket_kernel(self._capacity, self._groups, source.extent is not None)
        builder = GraphBuilder(_capture_recipe_sources=False, _explicit_map_source_groups=())
        builder.dispatch(kernel, *(Arg(ArgKind.NDARRAY, name, ti.i32, ndim=1) for name in arrays))
        self._graph = builder.compile()
        self._bindings = self._graph.bind(arrays)

    def run(self):
        self._graph.run(self._bindings)

    def _freeze_graph_recipe_source(self):
        return self._source

    @property
    def graph_physical_plan_id(self):
        mode = "full" if self._source.extent is None else "prefix"
        return f"stable-bucket-indices:v1:{self._backend}:{self._capacity}:{self._groups}:{mode}"

    @property
    def resource_effects(self):
        return tuple(
            ResourceEffect(
                "fixed_bucket_" + name, GraphAccess.READ if name in ("keys", "input_state") else GraphAccess.WRITE
            )
            for name in self._arrays
        )

    @property
    def debug_info(self):
        return dict(
            kind="stable_bucket_indices",
            capacity=self._capacity,
            groups=self._groups,
            bounded=self._source.extent is not None,
        )

    @property
    def backend_command_plan(self):
        return BackendCommandPlan(
            backend=self._backend,
            command_count=1,
            command_count_exact=True,
            provider_replay=False,
            fragmentation_reason="retained_stable_bucket_graph",
        )

    def _export_aot(self, context):
        names = [context.retained_arrays.require(array) for array in self._arrays.values()]
        for left, right in combinations(names, 2):
            context.binding_constraints.append(dict(kind="disjoint", left=left, right=right))
        context.bound_graph(self._graph, self._bindings)
