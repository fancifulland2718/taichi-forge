"""Retain independent columns of a shared CSR solve as one device dispatch."""

from dataclasses import dataclass

from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedDispatchExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.linalg._device_csr_multi_solve import prepare_multi_solve


@dataclass(frozen=True)
class DeviceCSRMultiSolveNode(NativeGraphNode, FrozenNativeRecipeSource):
    row_offsets: ScalarNdarray
    column_indices: ScalarNdarray
    values: ScalarNdarray
    b: ScalarNdarray
    x: ScalarNdarray
    residual: ScalarNdarray
    workspace: ScalarNdarray
    limit: ScalarNdarray
    status: ScalarNdarray
    iterations: ScalarNdarray
    extent: DeviceExtent | None
    orders: ScalarNdarray | None
    states: ScalarNdarray | None
    method: str
    restart: int | None
    transpose: bool
    atol: float
    rtol: float
    initial: ScalarNdarray | None
    upstream_status: ScalarNdarray | None

    def materialize(self):
        return self.compile()

    def compile(self):
        kernel, ports, arrays, options = prepare_multi_solve(
            self.row_offsets, self.column_indices, self.values, self.b, self.x, self.residual,
            self.workspace, self.limit, self.status, self.iterations,
            method=self.method, restart=self.restart, transpose=self.transpose, rtol=self.rtol,
            extent=self.extent, orders=self.orders, states=self.states, atol=self.atol,
            initial=self.initial, upstream_status=self.upstream_status,
        )
        return _MultiSolve(self, arrays, ((kernel, ports),), options)


class _MultiSolve(RetainedDispatchExecutable):
    def __init__(self, source, arrays, dispatches, options):
        super().__init__(
            source, arrays, dispatches,
            read_only=("row_offsets", "column_indices", "values", "b", "limit",
                       "states", "orders", "initial", "upstream_status"),
            resource_prefix="fixed_device_csr_multi_solve_",
            reason="retained_device_csr_multi_solve",
        )
        self._options = options

    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        o = self._options
        return (
            f"device-csr-multi-solve:v1:{self._backend}:{o.dtype}:i32:{o.slots}:{o.order}:{o.capacity}:"
            f"{o.rhs_columns}:{o.method}:{o.restart}:{o.transpose}:{o.atol.hex()}:{o.rtol.hex()}:{o.warm}:{o.chained}"
        )

    @property
    def debug_info(self):
        return {**vars(self._options), "kind": "device_csr_multi_solve", "dtype": str(self._options.dtype)}
