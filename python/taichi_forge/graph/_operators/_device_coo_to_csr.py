"""Retain one COO assembly dispatch for either CSR layout."""

from dataclasses import dataclass

from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedDispatchExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.matrix import MatrixNdarray
from taichi_forge.linalg._device_coo_to_csr import prepare_coo


@dataclass(frozen=True)
class DeviceCOOToCSRNode(NativeGraphNode, FrozenNativeRecipeSource):
    row_indices: ScalarNdarray
    column_indices: ScalarNdarray
    values: ScalarNdarray | MatrixNdarray
    row_offsets: ScalarNdarray
    csr_columns: ScalarNdarray
    csr_values: ScalarNdarray | MatrixNdarray
    status: ScalarNdarray
    source: DeviceExtent | ScalarNdarray
    target: DeviceExtent | ScalarNdarray
    orders: ScalarNdarray | None
    ncols: int | None
    upstream_status: ScalarNdarray | None
    batched: bool
    shapes: ScalarNdarray | None = None
    blocked: bool = False

    def materialize(self):
        return self.compile()

    def compile(self):
        kernel, ports, arrays, options = prepare_coo(
            self.row_indices, self.column_indices, self.values, self.row_offsets, self.csr_columns,
            self.csr_values, self.status, self.source, self.target, self.orders, self.ncols,
            self.upstream_status, batched=self.batched, shapes=self.shapes, blocked=self.blocked,
        )
        return _Assembly(self, arrays, ((kernel, ports),), options)


class _Assembly(RetainedDispatchExecutable):
    def __init__(self, source, arrays, dispatches, options):
        self._kind = "device_coo_to_bsr" if options.block_shape else "device_coo_to_csr"
        super().__init__(
            source, arrays, dispatches,
            read_only=("row_indices", "column_indices", "values", "states", "orders", "shapes", "upstream_status"),
            resource_prefix=f"fixed_{self._kind}_",
            reason=f"retained_{self._kind}",
        )
        self._options = options

    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        o = self._options
        layout = "rect:" if o.rectangular else ""
        kind = self._kind.replace("_", "-")
        if o.block_shape:
            layout = f"{o.block_shape[0]}x{o.block_shape[1]}:"
        return (
            f"{kind}:v1:{layout}{self._backend}:{o.dtype}:i32:{o.batched}:{o.slots}:"
            f"{o.rows}:{o.cols}:{o.inputs}:{o.outputs}:{o.chained}"
        )

    @property
    def debug_info(self):
        info = {**vars(self._options), "kind": self._kind, "dtype": str(self._options.dtype)}
        if not self._options.block_shape:
            info.pop("block_shape")
        return info
