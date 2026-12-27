"""Retain one COO assembly dispatch for either CSR layout."""

from dataclasses import dataclass

from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedDispatchExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.linalg._device_coo_to_csr import prepare_coo


@dataclass(frozen=True)
class DeviceCOOToCSRNode(NativeGraphNode, FrozenNativeRecipeSource):
    row_indices: ScalarNdarray
    column_indices: ScalarNdarray
    values: ScalarNdarray
    row_offsets: ScalarNdarray
    csr_columns: ScalarNdarray
    csr_values: ScalarNdarray
    status: ScalarNdarray
    source: DeviceExtent | ScalarNdarray
    target: DeviceExtent | ScalarNdarray
    orders: ScalarNdarray | None
    ncols: int | None
    upstream_status: ScalarNdarray | None
    batched: bool
    shapes: ScalarNdarray | None = None

    def materialize(self):
        return self.compile()

    def compile(self):
        kernel, ports, arrays, options = prepare_coo(
            self.row_indices, self.column_indices, self.values, self.row_offsets, self.csr_columns,
            self.csr_values, self.status, self.source, self.target, self.orders, self.ncols,
            self.upstream_status, batched=self.batched, shapes=self.shapes,
        )
        return _Assembly(self, arrays, ((kernel, ports),), options)


class _Assembly(RetainedDispatchExecutable):
    def __init__(self, source, arrays, dispatches, options):
        super().__init__(
            source, arrays, dispatches,
            read_only=("row_indices", "column_indices", "values", "states", "orders", "shapes", "upstream_status"),
            resource_prefix="fixed_device_coo_to_csr_",
            reason="retained_device_coo_to_csr",
        )
        self._options = options

    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        o = self._options
        layout = "rect:" if o.rectangular else ""
        return (
            f"device-coo-to-csr:v1:{layout}{self._backend}:{o.dtype}:i32:{o.batched}:{o.slots}:"
            f"{o.rows}:{o.cols}:{o.inputs}:{o.outputs}:{o.chained}"
        )

    @property
    def debug_info(self):
        return {**vars(self._options), "kind": "device_coo_to_csr", "dtype": str(self._options.dtype)}
