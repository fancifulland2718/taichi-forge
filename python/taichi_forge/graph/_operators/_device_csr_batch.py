"""Retain an entire batch as one dispatch per operation."""

from dataclasses import dataclass

from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedDispatchExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.linalg._device_csr_batch import prepare_batch_matvec, prepare_batch_solve
from taichi_forge.linalg._device_csr_solve import SolveOptions


@dataclass(frozen=True)
class DeviceCSRBatchSolveNode(NativeGraphNode, FrozenNativeRecipeSource):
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
    orders: ScalarNdarray
    states: ScalarNdarray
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
        kernel, ports, arrays, options = prepare_batch_solve(
            self.row_offsets, self.column_indices, self.values, self.b, self.x, self.residual, self.workspace,
            self.limit, self.status, self.iterations, orders=self.orders, states=self.states,
            method=self.method,
            preconditioner=self.preconditioner, initial=self.initial, upstream_status=self.upstream_status,
            atol=self.atol, rtol=self.rtol, restart=self.restart, transpose=self.transpose,
            inverse_diagonal=self.inverse_diagonal, block_cholesky=self.block_cholesky,
        )
        return _Batch(self, arrays, ((kernel, ports),), options)


@dataclass(frozen=True)
class DeviceCSRBatchMatvecNode(NativeGraphNode, FrozenNativeRecipeSource):
    row_offsets: ScalarNdarray
    column_indices: ScalarNdarray
    values: ScalarNdarray
    x: ScalarNdarray
    out: ScalarNdarray
    status: ScalarNdarray
    orders: ScalarNdarray | None
    states: ScalarNdarray
    upstream_status: ScalarNdarray | None
    shapes: ScalarNdarray | None = None
    transpose: bool = False

    def materialize(self):
        return self.compile()

    def compile(self):
        kernel, ports, arrays, options = prepare_batch_matvec(
            self.row_offsets, self.column_indices, self.values, self.x, self.out, self.status,
            orders=self.orders, states=self.states, upstream_status=self.upstream_status,
            shapes=self.shapes, transpose=self.transpose,
        )
        return _Batch(self, arrays, ((kernel, ports),), options)


class _Batch(RetainedDispatchExecutable):
    def __init__(self, source, arrays, dispatches, options):
        solving = isinstance(options, SolveOptions)
        self._kind = "device_csr_batch_solve" if solving else "device_csr_batch_matvec"
        inputs = ("row_offsets", "column_indices", "values", "states", "orders", "shapes", "upstream_status")
        super().__init__(
            source, arrays, dispatches,
            read_only=inputs + (("b", "limit", "initial", "inverse_diagonal", "block_factor", "block_status") if solving else ("x",)),
            resource_prefix=f"fixed_{self._kind}_",
            reason=f"retained_{self._kind}",
        )
        self._options = options

    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        o = self._options
        key = f"{self._kind}:v1:{self._backend}:{o.dtype}:i32:{o.slots}:{o.order}:{o.capacity}:{o.chained}"
        if isinstance(o, SolveOptions):
            key += f":{o.method}:{o.preconditioner}:{o.atol.hex()}:{o.rtol.hex()}:{o.warm}"
            if o.block_width:
                key += f":cholesky:{o.block_width}"
            if o.restart:
                key += f":{o.restart}:{o.transpose}"
        elif o.rectangular or o.transpose:
            key += f":{o.cols}:{o.rectangular}:{o.transpose}"
        return key

    @property
    def debug_info(self):
        return {**vars(self._options), "kind": self._kind, "dtype": str(self._options.dtype)}
