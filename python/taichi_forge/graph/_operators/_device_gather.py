"""Graph capture of one device index check and its typed column copies."""

from dataclasses import dataclass

from taichi_forge.algorithms._operations._device_gather import prepare_gather
from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedDispatchExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import Ndarray, ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent


@dataclass(frozen=True)
class DeviceGatherNode(NativeGraphNode, FrozenNativeRecipeSource):
    sources: tuple[Ndarray, ...]
    indices: ScalarNdarray
    outputs: tuple[Ndarray, ...]
    output_extent: DeviceExtent
    status: ScalarNdarray
    source_extent: DeviceExtent
    index_extent: DeviceExtent

    def materialize(self):
        return self.compile()

    def compile(self):
        dispatches, arrays = prepare_gather(
            self.sources, self.indices, self.outputs, self.output_extent, self.status, self.source_extent, self.index_extent
        )
        return _GatherExecutable(
            self, arrays, dispatches,
            read_only=("indices", "source_state", "index_state", *(f"src{i}" for i in range(len(self.sources)))),
            resource_prefix="fixed_device_gather_",
            reason="retained_device_gather",
        )


class _GatherExecutable(RetainedDispatchExecutable):
    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        s = self._source
        types = ",".join(str(column.element_type) for column in s.sources)
        return f"device-gather:v1:{self._backend}:{s.source_extent.capacity}:{s.index_extent.capacity}:{types}"

    @property
    def debug_info(self):
        s = self._source
        return dict(
            kind="device_gather",
            source_capacity=s.source_extent.capacity,
            index_capacity=s.index_extent.capacity,
            dtypes=tuple(str(column.element_type) for column in s.sources),
        )
