"""Retain count expansion with fixed capacities and mutable device data."""

from dataclasses import dataclass

from taichi_forge.algorithms._operations._expand_counts import prepare_expansion
from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedKernelExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent


@dataclass(frozen=True)
class ExpandCountsNode(NativeGraphNode, FrozenNativeRecipeSource):
    counts: ScalarNdarray
    offsets: ScalarNdarray
    output_extent: DeviceExtent
    status: ScalarNdarray
    extent: DeviceExtent
    sources: ScalarNdarray | None
    ordinals: ScalarNdarray | None

    def materialize(self):
        return self.compile()

    def compile(self):
        kernel, arrays = prepare_expansion(
            self.counts, self.offsets, self.output_extent, self.status, self.extent, self.sources, self.ordinals
        )
        return _ExpandCountsExecutable(
            self,
            arrays,
            kernel,
            read_only=("counts", "input_state"),
            resource_prefix="fixed_expand_counts_",
            reason="retained_expand_counts",
        )


class _ExpandCountsExecutable(RetainedKernelExecutable):
    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        s = self._source
        mode = "mapped" if s.sources is not None else "ranges"
        return f"expand-counts:v1:{self._backend}:i32:{s.extent.capacity}:{s.output_extent.capacity}:{mode}"

    @property
    def debug_info(self):
        s = self._source
        return dict(
            kind="expand_counts",
            input_capacity=s.extent.capacity,
            output_capacity=s.output_extent.capacity,
            mapped=s.sources is not None,
            dtype="i32",
        )
