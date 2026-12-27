"""Retain the current CSR edge prefix and both published extents."""

from dataclasses import dataclass

from taichi_forge.algorithms._operations._device_csr_components import prepare_components
from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedDispatchExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent


@dataclass(frozen=True)
class DeviceCSRComponentsNode(NativeGraphNode, FrozenNativeRecipeSource):
    row_offsets: ScalarNdarray
    column_indices: ScalarNdarray
    labels: ScalarNdarray
    component_ids: ScalarNdarray
    representatives: ScalarNdarray
    status: ScalarNdarray
    extent: DeviceExtent
    component_extent: DeviceExtent
    vertex_extent: DeviceExtent
    upstream_status: ScalarNdarray | None

    def materialize(self):
        return self.compile()

    def compile(self):
        kernel, ports, arrays = prepare_components(
            self.row_offsets, self.column_indices, self.labels, self.component_ids, self.representatives,
            self.status, self.extent, self.component_extent, self.vertex_extent, self.upstream_status,
        )
        return _Components(
            self, arrays, ((kernel, ports),),
            read_only=("row_offsets", "column_indices", "edge_state", "upstream_status"),
            resource_prefix="fixed_device_csr_components_", reason="retained_device_csr_components",
        )


class _Components(RetainedDispatchExecutable):
    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        s = self._source
        return (
            f"device-csr-components:v1:{self._backend}:i32:{s.vertex_extent.capacity}:{s.extent.capacity}:"
            f"{s.component_extent.capacity}:{s.upstream_status is not None}"
        )

    @property
    def debug_info(self):
        s = self._source
        return dict(
            kind="device_csr_components", vertices=s.vertex_extent.capacity, edge_capacity=s.extent.capacity,
            component_capacity=s.component_extent.capacity, chained=s.upstream_status is not None,
        )
