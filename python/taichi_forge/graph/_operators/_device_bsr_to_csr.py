"""Retain block-to-scalar expansion and its two independent extents."""

from dataclasses import dataclass

from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedDispatchExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.matrix import MatrixNdarray
from taichi_forge.linalg._device_bsr_to_csr import prepare_expansion


@dataclass(frozen=True)
class DeviceBSRToCSRNode(NativeGraphNode, FrozenNativeRecipeSource):
    row_offsets: ScalarNdarray
    column_indices: ScalarNdarray
    values: MatrixNdarray
    csr_offsets: ScalarNdarray
    csr_columns: ScalarNdarray
    csr_values: ScalarNdarray
    status: ScalarNdarray
    extent: DeviceExtent
    output_extent: DeviceExtent
    ncols: int
    upstream_status: ScalarNdarray | None

    def materialize(self):
        return self.compile()

    def compile(self):
        kernel, ports, arrays = prepare_expansion(
            self.row_offsets, self.column_indices, self.values, self.csr_offsets, self.csr_columns,
            self.csr_values, self.status, self.extent, self.output_extent, self.ncols, self.upstream_status,
        )
        return _Expansion(
            self, arrays, ((kernel, ports),),
            read_only=("row_offsets", "column_indices", "values", "state", "upstream_status"),
            resource_prefix="fixed_device_bsr_to_csr_",
            reason="retained_device_bsr_to_csr",
        )


class _Expansion(RetainedDispatchExecutable):
    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        s = self._source
        return (
            f"device-bsr-to-csr:v1:{self._backend}:{s.values.element_type}:i32:"
            f"{s.row_offsets.shape[0]-1}:{s.ncols}:{s.extent.capacity}:{s.output_extent.capacity}:"
            f"{s.upstream_status is not None}"
        )

    @property
    def debug_info(self):
        s = self._source
        return dict(
            kind="device_bsr_to_csr", dtype=str(s.values.dtype), block_shape=(s.values.n, s.values.m),
            rows=s.row_offsets.shape[0]-1, cols=s.ncols, inputs=s.extent.capacity,
            outputs=s.output_extent.capacity, chained=s.upstream_status is not None,
        )
