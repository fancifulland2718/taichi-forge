"""Retain one device validation and ordered column sums in the graph."""

from dataclasses import dataclass

from taichi_forge.algorithms._operations._device_scatter_sum import prepare_scatter_sum
from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedDispatchExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import Ndarray, ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent


@dataclass(frozen=True)
class DeviceScatterSumNode(NativeGraphNode, FrozenNativeRecipeSource):
    sources: tuple[Ndarray, ...]
    indices: ScalarNdarray
    outputs: tuple[Ndarray, ...]
    output_extent: DeviceExtent
    status: ScalarNdarray
    contribution_extent: DeviceExtent
    target_extent: DeviceExtent

    def materialize(self):
        return self.compile()

    def compile(self):
        dispatches, arrays = prepare_scatter_sum(
            self.sources, self.indices, self.outputs, self.output_extent, self.status,
            self.contribution_extent, self.target_extent,
        )
        return _ScatterSumExecutable(
            self, arrays, dispatches,
            read_only=("indices", "contribution_state", "target_state", *(f"src{i}" for i in range(len(self.sources)))),
            resource_prefix="fixed_device_scatter_sum_",
            reason="retained_device_scatter_sum",
        )


class _ScatterSumExecutable(RetainedDispatchExecutable):
    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        s = self._source
        types = ",".join(str(column.element_type) for column in s.sources)
        return f"device-scatter-sum:v1:{self._backend}:{s.contribution_extent.capacity}:{s.target_extent.capacity}:{types}"

    @property
    def debug_info(self):
        s = self._source
        return dict(
            kind="device_scatter_sum",
            contribution_capacity=s.contribution_extent.capacity,
            target_capacity=s.target_extent.capacity,
            dtypes=tuple(str(column.element_type) for column in s.sources),
        )
