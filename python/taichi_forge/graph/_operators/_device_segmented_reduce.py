"""Retain and export the same device reduction used by ordinary calls."""

from dataclasses import dataclass

from taichi_forge.algorithms._operations._device_segmented_reduce import prepare_reduce
from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedKernelExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent


@dataclass(frozen=True)
class DeviceSegmentedReduceNode(NativeGraphNode, FrozenNativeRecipeSource):
    values: ScalarNdarray
    offsets: ScalarNdarray
    output: ScalarNdarray
    status: ScalarNdarray
    extent: DeviceExtent
    op: str
    indices: ScalarNdarray | None

    def materialize(self):
        return self.compile()

    def compile(self):
        kernel, arrays = prepare_reduce(
            self.values, self.offsets, self.output, self.status, self.extent, self.op, self.indices
        )
        return _ReduceExecutable(
            self,
            arrays,
            kernel,
            read_only=("values", "offsets", "state"),
            resource_prefix="fixed_device_reduce_",
            reason="retained_device_segmented_reduce",
        )


class _ReduceExecutable(RetainedKernelExecutable):
    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        s = self._source
        return (
            f"device-segmented-reduce:v1:{self._backend}:{s.values.dtype}:"
            f"{s.extent.capacity}:{s.output.shape[0]}:{s.op}:{s.indices is not None}"
        )

    @property
    def debug_info(self):
        s = self._source
        return dict(
            kind="device_segmented_reduce",
            capacity=s.extent.capacity,
            groups=int(s.output.shape[0]),
            dtype=str(s.values.dtype),
            op=s.op,
            indexed=s.indices is not None,
        )
