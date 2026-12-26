"""Graph selection using current device segments and a retained index buffer."""

from dataclasses import dataclass

from taichi_forge.algorithms._operations._device_segmented_topk import prepare_topk
from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedKernelExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent


@dataclass(frozen=True)
class DeviceSegmentedTopKNode(NativeGraphNode, FrozenNativeRecipeSource):
    scores: ScalarNdarray
    offsets: ScalarNdarray
    indices: ScalarNdarray
    output_offsets: ScalarNdarray
    output_extent: DeviceExtent
    status: ScalarNdarray
    extent: DeviceExtent
    k: int
    largest: bool

    def materialize(self):
        return self.compile()

    def compile(self):
        kernel, arrays = prepare_topk(
            self.scores,
            self.offsets,
            self.indices,
            self.output_offsets,
            self.output_extent,
            self.status,
            self.extent,
            self.k,
            self.largest,
        )
        return _TopKExecutable(
            self,
            arrays,
            kernel,
            read_only=("scores", "offsets", "input_state"),
            resource_prefix="fixed_segmented_topk_",
            reason="retained_device_segmented_topk",
        )


class _TopKExecutable(RetainedKernelExecutable):
    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        s = self._source
        mode = "largest" if s.largest else "smallest"
        return (
            f"device-segmented-topk:v1:{self._backend}:{s.scores.dtype}:"
            f"{s.extent.capacity}:{s.output_extent.capacity}:{s.offsets.shape[0]-1}:{s.k}:{mode}"
        )

    @property
    def debug_info(self):
        s = self._source
        return dict(
            kind="device_segmented_topk",
            dtype=str(s.scores.dtype),
            input_capacity=s.extent.capacity,
            output_capacity=s.output_extent.capacity,
            groups=s.offsets.shape[0] - 1,
            k=s.k,
            largest=s.largest,
        )
