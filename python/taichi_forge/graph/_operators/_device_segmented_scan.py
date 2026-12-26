"""Graph-owned device segmented scan with mutable offsets and status."""

from dataclasses import dataclass

from taichi_forge.algorithms._operations._device_segmented_scan import prepare_scan
from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedKernelExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent


@dataclass(frozen=True)
class DeviceSegmentedScanNode(NativeGraphNode, FrozenNativeRecipeSource):
    values: ScalarNdarray
    offsets: ScalarNdarray
    output: ScalarNdarray
    totals: ScalarNdarray
    status: ScalarNdarray
    extent: DeviceExtent
    inclusive: bool
    segment_capacity: int | None

    def materialize(self):
        return self.compile()

    def compile(self):
        kernel, arrays = prepare_scan(
            self.values,
            self.offsets,
            self.output,
            self.totals,
            self.status,
            self.extent,
            self.inclusive,
            self.segment_capacity,
        )
        return _ScanExecutable(
            self,
            arrays,
            kernel,
            read_only=("values", "offsets", "state"),
            resource_prefix="fixed_device_scan_",
            reason="retained_device_segmented_scan",
        )


class _ScanExecutable(RetainedKernelExecutable):
    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        s = self._source
        mode = "inclusive" if s.inclusive else "exclusive"
        return (
            f"device-segmented-scan:v1:{self._backend}:{s.values.dtype}:"
            f"{s.extent.capacity}:{s.totals.shape[0]}:{mode}:{s.segment_capacity}"
        )

    @property
    def debug_info(self):
        s = self._source
        return dict(
            kind="device_segmented_scan",
            capacity=s.extent.capacity,
            groups=int(s.totals.shape[0]),
            dtype=str(s.values.dtype),
            inclusive=s.inclusive,
            segment_capacity=s.segment_capacity,
        )
