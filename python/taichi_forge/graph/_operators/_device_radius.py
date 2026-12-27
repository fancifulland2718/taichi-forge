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

    def materialize(self):
        return self.compile()

    def compile(self):
        dispatches, arrays, options = prepare_radius(**vars(self))
        return _Radius(self, arrays, dispatches, options)


class _Radius(RetainedDispatchExecutable):
    def __init__(self, source, arrays, dispatches, options):
        super().__init__(
            source, arrays, dispatches,
            read_only=("positions", "groups", "sources", "radii"),
            resource_prefix="fixed_device_radius_", reason="retained_device_radius",
        )
        self._options = options

    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        o = self._options
        return (
            f"device-radius:v1:{self._backend}:f32:i32:{o.n}:{o.dim}:{o.capacity}:{o.radius.hex()}:"
            f"{o.spheres}:{o.closed}:{o.unordered}"
        )

    @property
    def debug_info(self):
        return {**vars(self._options), "kind": "device_radius"}
