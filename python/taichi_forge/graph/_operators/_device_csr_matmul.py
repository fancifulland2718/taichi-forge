"""Retain the CSR structure, mutable status and dense operands on device."""

from dataclasses import dataclass

from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedDispatchExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.linalg._device_csr_matmul import prepare_csr_matmul


@dataclass(frozen=True)
class DeviceCSRMatmulNode(NativeGraphNode, FrozenNativeRecipeSource):
    row_offsets: ScalarNdarray
    column_indices: ScalarNdarray
    values: ScalarNdarray
    x: ScalarNdarray
    out: ScalarNdarray
    status: ScalarNdarray
    source: DeviceExtent | ScalarNdarray
    upstream_status: ScalarNdarray | None
    transpose: bool
    batched: bool
    orders: ScalarNdarray | None = None
    shapes: ScalarNdarray | None = None
    column_status: bool = False

    def materialize(self):
        return self.compile()

    def compile(self):
        kernel, ports, arrays, options = prepare_csr_matmul(
            self.row_offsets, self.column_indices, self.values, self.x, self.out, self.status, self.source,
            self.upstream_status, batched=self.batched, transpose=self.transpose, orders=self.orders, shapes=self.shapes,
            column_status=self.column_status,
        )
        return _CSRMatmul(self, arrays, ((kernel, ports),), options)


class _CSRMatmul(RetainedDispatchExecutable):
    def __init__(self, source, arrays, dispatches, options):
        super().__init__(
            source, arrays, dispatches,
            read_only=("row_offsets", "column_indices", "values", "x", "states", "orders", "shapes", "upstream_status"),
            resource_prefix="fixed_device_csr_matmul_",
            reason="retained_device_csr_matmul",
        )
        self._options = options

    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        o = self._options
        return (
            f"device-csr-matmul:v1:{self._backend}:{o.dtype}:i32:{o.rows}:{o.cols}:{o.width}:{o.capacity}:"
            f"{o.slots}:{o.batched}:{o.rectangular}:{o.transpose}:{o.chained}"
            + (":columns" if o.column_status else "")
        )

    @property
    def debug_info(self):
        o = self._options
        kind = "device_csr_batch_matmul" if o.batched else "device_csr_matmul"
        return {**vars(o), "kind": kind, "dtype": str(o.dtype)}
