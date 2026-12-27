"""Retain the square CSR buffers and specialize only structural solve options."""

from dataclasses import dataclass

from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedDispatchExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.linalg._device_csr_solve import prepare_solve


@dataclass(frozen=True)
class DeviceCSRSolveNode(NativeGraphNode, FrozenNativeRecipeSource):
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
    extent: DeviceExtent
    method: str
    preconditioner: str | None
    initial: ScalarNdarray | None
    upstream_status: ScalarNdarray | None
    atol: float
    rtol: float
    restart: int | None = None
    transpose: bool = False
    inverse_diagonal: ScalarNdarray | None = None
    block_cholesky: tuple | None = None

    def materialize(self):
        return self.compile()

    def compile(self):
        kernel, ports, arrays, options = prepare_solve(
            self.row_offsets, self.column_indices, self.values, self.b, self.x, self.residual, self.workspace,
            self.limit, self.status, self.iterations, extent=self.extent, method=self.method,
            preconditioner=self.preconditioner, initial=self.initial, upstream_status=self.upstream_status,
            atol=self.atol, rtol=self.rtol, restart=self.restart, transpose=self.transpose,
            inverse_diagonal=self.inverse_diagonal, block_cholesky=self.block_cholesky,
        )
        return _Solve(self, arrays, ((kernel, ports),), options)


class _Solve(RetainedDispatchExecutable):
    def __init__(self, source, arrays, dispatches, options):
        super().__init__(
            source, arrays, dispatches,
            read_only=("row_offsets", "column_indices", "values", "b", "limit", "state", "initial", "upstream_status", "inverse_diagonal", "block_factor", "block_status"),
            resource_prefix="fixed_device_csr_solve_",
            reason="retained_device_csr_solve",
        )
        self._options = options

    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        o = self._options
        key = (
            f"device-csr-solve:v1:{self._backend}:{o.dtype}:i32:{o.order}:{o.capacity}:"
            f"{o.method}:{o.preconditioner}:{o.atol.hex()}:{o.rtol.hex()}:{o.warm}:{o.chained}"
        )
        if o.block_width:
            key += f":cholesky:{o.block_width}"
        return key + f":{o.restart}:{o.transpose}" if o.restart else key

    @property
    def debug_info(self):
        return {**vars(self._options), "kind": "device_csr_solve", "dtype": str(self._options.dtype)}
