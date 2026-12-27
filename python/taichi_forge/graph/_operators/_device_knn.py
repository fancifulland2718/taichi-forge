"""Retained grouped k nearest search with a caller-owned directory."""

from dataclasses import dataclass

from taichi_forge.geometry._index.device_knn import prepare_knn_rows
from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedDispatchExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent


@dataclass(frozen=True)
class DeviceKnnNode(NativeGraphNode, FrozenNativeRecipeSource):
    positions: ScalarNdarray
    groups: ScalarNdarray
    sources: ScalarNdarray
    offsets: ScalarNdarray
    neighbors: ScalarNdarray
    squared_distances: ScalarNdarray
    status: ScalarNdarray
    workspace: ScalarNdarray
    extent: DeviceExtent
    k: int
    source_extent: DeviceExtent | None
    query: tuple[ScalarNdarray, ScalarNdarray, ScalarNdarray] | None
    query_extent: DeviceExtent | None
    upstream_status: ScalarNdarray | None

    def materialize(self):
        return self.compile()

    def compile(self):
        dispatches, arrays, options = prepare_knn_rows(**vars(self))
        return _Knn(self, arrays, dispatches, options)


class _Knn(RetainedDispatchExecutable):
    def __init__(self, source, arrays, dispatches, options):
        super().__init__(
            source, arrays, dispatches,
            read_only=(
                "positions", "groups", "sources", "query_positions", "query_groups", "query_sources",
                "source_state", "query_state", "upstream_status",
            ),
            resource_prefix="fixed_device_knn_", reason="retained_device_knn",
        )
        self._options = options

    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        o = self._options
        return (
            f"device-knn:v1:{self._backend}:f32:f64:i32:{o.n}:{o.dim}:{o.rows}:{o.capacity}:{o.k}:"
            f"{o.cross}:{o.source_prefix}:{o.query_prefix}:{o.chained}"
        )

    @property
    def debug_info(self):
        return {**vars(self._options), "kind": "device_knn"}
