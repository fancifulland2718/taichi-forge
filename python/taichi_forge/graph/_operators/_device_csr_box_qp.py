"""Retain a single-system or variable-order CSR box QP as one device dispatch."""

from dataclasses import dataclass

from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedDispatchExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.linalg._device_csr_box_qp import prepare_box_qp


@dataclass(frozen=True)
class DeviceCSRBoxQPNode(NativeGraphNode, FrozenNativeRecipeSource):
    row_offsets: ScalarNdarray
    column_indices: ScalarNdarray
    values: ScalarNdarray
    b: ScalarNdarray
    lower: ScalarNdarray
    upper: ScalarNdarray
    x: ScalarNdarray
    gradient: ScalarNdarray
    limit: ScalarNdarray
    status: ScalarNdarray
    iterations: ScalarNdarray
    error: ScalarNdarray
    extent: DeviceExtent | None
    orders: ScalarNdarray | None
    states: ScalarNdarray | None
    atol: float
    initial: ScalarNdarray | None
    upstream_status: ScalarNdarray | None

    def materialize(self):
        return self.compile()

    def compile(self):
        kernel, ports, arrays, options = prepare_box_qp(
            self.row_offsets, self.column_indices, self.values, self.b, self.lower, self.upper,
            self.x, self.gradient, self.limit, self.status, self.iterations, self.error,
            extent=self.extent, orders=self.orders, states=self.states, atol=self.atol,
            initial=self.initial, upstream_status=self.upstream_status,
        )
        return _BoxQP(self, arrays, ((kernel, ports),), options)


class _BoxQP(RetainedDispatchExecutable):
    def __init__(self, source, arrays, dispatches, options):
        super().__init__(
            source, arrays, dispatches,
            read_only=("row_offsets", "column_indices", "values", "b", "lower", "upper", "limit",
                       "states", "orders", "initial", "upstream_status"),
            resource_prefix="fixed_device_csr_box_qp_",
            reason="retained_device_csr_box_qp",
        )
        self._options = options

    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        o = self._options
        return (
            f"device-csr-box-qp:v1:{self._backend}:{o.dtype}:i32:{o.slots}:{o.order}:{o.capacity}:"
            f"{o.single}:{o.atol.hex()}:{o.warm}:{o.chained}"
        )

    @property
    def debug_info(self):
        return {**vars(self._options), "kind": "device_csr_box_qp", "dtype": str(self._options.dtype)}
