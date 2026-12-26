"""Retain two independently bounded lists and their bidirectional matching maps."""

from dataclasses import dataclass

from taichi_forge.algorithms._operations._device_segmented_match import prepare_match
from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedKernelExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent


@dataclass(frozen=True)
class DeviceSegmentedMatchNode(NativeGraphNode, FrozenNativeRecipeSource):
    previous_ids: ScalarNdarray
    previous_offsets: ScalarNdarray
    current_ids: ScalarNdarray
    current_offsets: ScalarNdarray
    current_to_previous: ScalarNdarray
    previous_to_current: ScalarNdarray
    status: ScalarNdarray
    previous_extent: DeviceExtent
    current_extent: DeviceExtent

    def materialize(self):
        return self.compile()

    def compile(self):
        kernel, arrays = prepare_match(
            self.previous_ids,
            self.previous_offsets,
            self.current_ids,
            self.current_offsets,
            self.current_to_previous,
            self.previous_to_current,
            self.status,
            self.previous_extent,
            self.current_extent,
        )
        return _MatchExecutable(
            self,
            arrays,
            kernel,
            read_only=(
                "previous_ids",
                "previous_offsets",
                "current_ids",
                "current_offsets",
                "previous_state",
                "current_state",
            ),
            resource_prefix="fixed_segmented_match_",
            reason="retained_device_segmented_match",
        )


class _MatchExecutable(RetainedKernelExecutable):
    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        s = self._source
        return (
            f"device-segmented-match:v1:{self._backend}:{s.previous_ids.dtype}:"
            f"{s.previous_extent.capacity}:{s.current_extent.capacity}:{s.previous_offsets.shape[0]-1}"
        )

    @property
    def debug_info(self):
        s = self._source
        return dict(
            kind="device_segmented_match",
            dtype=str(s.previous_ids.dtype),
            previous_capacity=s.previous_extent.capacity,
            current_capacity=s.current_extent.capacity,
            groups=s.previous_offsets.shape[0] - 1,
        )
