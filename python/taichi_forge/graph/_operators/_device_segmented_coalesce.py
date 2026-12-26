"""Retain sparse records, their reductions and a map back to the sources."""

from dataclasses import dataclass

from taichi_forge.algorithms._operations._device_segmented_coalesce import prepare_coalesce
from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedKernelExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent


@dataclass(frozen=True)
class DeviceSegmentedCoalesceNode(NativeGraphNode, FrozenNativeRecipeSource):
    ids: ScalarNdarray
    offsets: ScalarNdarray
    values: ScalarNdarray
    unique_ids: ScalarNdarray
    output_offsets: ScalarNdarray
    counts: ScalarNdarray
    sums: ScalarNdarray
    inverse: ScalarNdarray
    status: ScalarNdarray
    extent: DeviceExtent
    output_extent: DeviceExtent

    def materialize(self):
        return self.compile()

    def compile(self):
        kernel, arrays = prepare_coalesce(
            self.ids,
            self.offsets,
            self.values,
            self.unique_ids,
            self.output_offsets,
            self.counts,
            self.sums,
            self.inverse,
            self.status,
            self.extent,
            self.output_extent,
        )
        return _CoalesceExecutable(
            self,
            arrays,
            kernel,
            read_only=("ids", "offsets", "values", "input_state"),
            resource_prefix="fixed_segmented_coalesce_",
            reason="retained_device_segmented_coalesce",
        )


class _CoalesceExecutable(RetainedKernelExecutable):
    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        s = self._source
        ids = "" if str(s.ids.dtype) == "i32" else f"{s.ids.dtype}:"
        return (
            f"device-segmented-coalesce:v1:{self._backend}:{ids}{s.values.dtype}:"
            f"{s.extent.capacity}:{s.output_extent.capacity}:{s.offsets.shape[0]-1}"
        )

    @property
    def debug_info(self):
        s = self._source
        return dict(
            kind="device_segmented_coalesce",
            dtype=str(s.values.dtype),
            id_dtype=str(s.ids.dtype),
            input_capacity=s.extent.capacity,
            output_capacity=s.output_extent.capacity,
            groups=s.offsets.shape[0] - 1,
        )
