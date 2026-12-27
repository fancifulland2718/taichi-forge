"""Retained integer grid lookup with independent key tables."""

from dataclasses import dataclass

from taichi_forge.geometry._index.device_grid_lookup import prepare_grid_lookup
from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedDispatchExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent


@dataclass(frozen=True)
class DeviceGridLookupNode(NativeGraphNode, FrozenNativeRecipeSource):
    sources: ScalarNdarray
    queries: ScalarNdarray
    shifts: ScalarNdarray
    offsets: ScalarNdarray
    columns: ScalarNdarray
    slots: ScalarNdarray
    status: ScalarNdarray
    workspace: ScalarNdarray
    source_extent: DeviceExtent
    query_extent: DeviceExtent
    extent: DeviceExtent
    upstream_status: ScalarNdarray | None

    def materialize(self):
        return self.compile()

    def compile(self):
        dispatches, arrays, options = prepare_grid_lookup(**vars(self))
        return _GridLookup(self, arrays, dispatches, options)


class _GridLookup(RetainedDispatchExecutable):
    def __init__(self, source, arrays, dispatches, options):
        super().__init__(
            source, arrays, dispatches,
            read_only=("sources", "queries", "shifts", "source_state", "query_state", "upstream_status"),
            resource_prefix="fixed_device_grid_lookup_", reason="retained_device_grid_lookup",
        )
        self._options = options

    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        o = self._options
        return (
            f"device-grid-lookup:v1:{self._backend}:i32:{o.n}:{o.rows}:{o.dim}:"
            f"{o.shifts}:{o.capacity}:{o.chained}"
        )

    @property
    def debug_info(self):
        return {**vars(self._options), "kind": "device_grid_lookup"}
