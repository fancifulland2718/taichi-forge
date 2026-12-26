"""Retain a mutable CSR prefix and optional input status for one product."""

from dataclasses import dataclass
from typing import Optional

from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedKernelExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.linalg._device_csr_matvec import prepare_csr_matvec


@dataclass(frozen=True)
class DeviceCSRMatvecNode(NativeGraphNode, FrozenNativeRecipeSource):
    row_offsets: ScalarNdarray
    column_indices: ScalarNdarray
    values: ScalarNdarray
    x: ScalarNdarray
    out: ScalarNdarray
    status: ScalarNdarray
    extent: DeviceExtent
    upstream_status: Optional[ScalarNdarray]
    transpose: bool

    def materialize(self):
        return self.compile()

    def compile(self):
        kernel, arrays = prepare_csr_matvec(
            self.row_offsets,
            self.column_indices,
            self.values,
            self.x,
            self.out,
            self.status,
            self.extent,
            self.upstream_status,
            transpose=self.transpose,
        )
        return _CSRProduct(
            self,
            arrays,
            kernel,
            read_only=("row_offsets", "column_indices", "values", "x", "state", "upstream_status"),
            resource_prefix="fixed_device_csr_",
            reason="retained_device_csr_matvec",
        )


class _CSRProduct(RetainedKernelExecutable):
    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        s = self._source
        return (
            f"device-csr-matvec:v1:{self._backend}:{s.values.dtype}:i32:{s.extent.capacity}:"
            f"{s.x.shape[0]}:{s.out.shape[0]}:{int(s.transpose)}:{int(s.upstream_status is not None)}"
        )

    @property
    def debug_info(self):
        s = self._source
        return dict(
            kind="device_csr_transpose_matvec" if s.transpose else "device_csr_matvec",
            dtype=str(s.values.dtype),
            capacity=s.extent.capacity,
            rows=s.row_offsets.shape[0] - 1,
            cols=s.out.shape[0] if s.transpose else s.x.shape[0],
            chained=s.upstream_status is not None,
        )
