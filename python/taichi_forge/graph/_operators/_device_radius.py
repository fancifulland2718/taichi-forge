"""Retained grouped radius search with a caller-owned directory."""

from dataclasses import dataclass

from taichi_forge.geometry._index.device_radius import prepare_radius
from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedDispatchExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent


@dataclass(frozen=True)
class DeviceRadiusNode(NativeGraphNode, FrozenNativeRecipeSource):
    positions: ScalarNdarray
    groups: ScalarNdarray
    sources: ScalarNdarray
    offsets: ScalarNdarray
    neighbors: ScalarNdarray
    status: ScalarNdarray
    workspace: ScalarNdarray
    extent: DeviceExtent
    radius: float
    radii: ScalarNdarray | None
    closed: bool
    unordered: bool
    source_extent: DeviceExtent | None
    query: tuple[ScalarNdarray, ScalarNdarray, ScalarNdarray] | None
    query_extent: DeviceExtent | None
    query_radii: ScalarNdarray | None
    upstream_status: ScalarNdarray | None
    squared_distances: ScalarNdarray | None = None

    def materialize(self):
        return self.compile()

    def compile(self):
        dispatches, arrays, options = prepare_radius(**vars(self))
        return _Radius(self, arrays, dispatches, options)


class _Radius(RetainedDispatchExecutable):
    def __init__(self, source, arrays, dispatches, options):
        super().__init__(
            source, arrays, dispatches,
            read_only=(
                "positions", "groups", "sources", "radii", "query_positions", "query_groups", "query_sources",
                "query_radii", "source_state", "query_state", "upstream_status",
            ),
            resource_prefix="fixed_device_radius_", reason="retained_device_radius",
        )
        self._options = options

    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        o = self._options
        suffix = ""
        if self._source.squared_distances is not None:
            suffix = ":d2:staged" if o.row_slots else ":d2"
        return (
            f"device-radius:v2:{self._backend}:f32:i32:{o.n}:{o.dim}:{o.capacity}:{o.radius.hex()}:"
            f"{o.spheres}:{o.closed}:{o.unordered}:{o.rows}:{o.cross}:{o.source_prefix}:{o.query_prefix}:{o.chained}{suffix}"
        )

    @property
    def debug_info(self):
        return {
            **vars(self._options),
            "kind": "device_radius",
            "squared_distances": self._source.squared_distances is not None,
            "staged_row_slots": self._options.row_slots if self._source.squared_distances is not None else 0,
        }
