"""Retained sparse grid interpolation on a moving point prefix."""

from dataclasses import dataclass

from taichi_forge.geometry._index.device_grid_interpolation import prepare_grid_interpolation
from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedDispatchExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent


@dataclass(frozen=True)
class DeviceGridInterpolationNode(NativeGraphNode, FrozenNativeRecipeSource):
    cells: ScalarNdarray
    fractions: ScalarNdarray
    nodes: ScalarNdarray
    offsets: ScalarNdarray
    columns: ScalarNdarray
    weights: ScalarNdarray
    status: ScalarNdarray
    workspace: ScalarNdarray
    point_extent: DeviceExtent
    node_extent: DeviceExtent
    extent: DeviceExtent
    basis: str
    upstream_status: ScalarNdarray | None
    gradient_spacing: ScalarNdarray | None = None

    def materialize(self):
        return self.compile()

    def compile(self):
        dispatches, arrays, options = prepare_grid_interpolation(**vars(self))
        return _GridInterpolation(self, arrays, dispatches, options)


class _GridInterpolation(RetainedDispatchExecutable):
    def __init__(self, source, arrays, dispatches, options):
        super().__init__(
            source, arrays, dispatches,
            read_only=("cells", "fractions", "point_state", "upstream_status", "gradient_spacing"),
            resource_prefix="fixed_device_grid_interpolation_", reason="retained_device_grid_interpolation",
        )
        self._options = options

    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        o = self._options
        mode = "device-grid-gradient" if o.gradients else "device-grid-interpolation"
        return (
            f"{mode}:v1:{self._backend}:i32:f32:{o.n}:{o.nodes}:{o.dim}:"
            f"{o.basis}:{o.capacity}:{o.chained}"
        )

    @property
    def debug_info(self):
        return {**vars(self._options), "kind": "device_grid_interpolation"}
