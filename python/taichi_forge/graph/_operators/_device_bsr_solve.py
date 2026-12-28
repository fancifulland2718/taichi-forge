"""Retain the square BSR buffers and specialize only structural solve options."""

from dataclasses import dataclass

from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedDispatchExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.matrix import MatrixNdarray, VectorNdarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.linalg._device_bsr_solve import prepare_bsr_solve


@dataclass(frozen=True)
class DeviceBSRSolveNode(NativeGraphNode, FrozenNativeRecipeSource):
    row_offsets: ScalarNdarray
    column_indices: ScalarNdarray
    values: MatrixNdarray
    b: VectorNdarray
    x: VectorNdarray
    residual: VectorNdarray
    workspace: ScalarNdarray
    limit: ScalarNdarray
    status: ScalarNdarray
    iterations: ScalarNdarray
    extent: DeviceExtent
    preconditioner: str | None
    initial: VectorNdarray | None
    upstream_status: ScalarNdarray | None
    atol: float
    rtol: float

    def materialize(self):
        return self.compile()

    def compile(self):
        kernel, ports, arrays, options = prepare_bsr_solve(**vars(self))
        return _Solve(self, arrays, ((kernel, ports),), options)


class _Solve(RetainedDispatchExecutable):
    def __init__(self, source, arrays, dispatches, options):
        super().__init__(
            source, arrays, dispatches,
            read_only=("row_offsets", "column_indices", "values", "b", "limit", "state", "initial", "upstream_status"),
            resource_prefix="fixed_device_bsr_solve_",
            reason="retained_device_bsr_solve",
        )
        self._options = options

    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        o = self._options
        return (
            f"device-bsr-solve:v1:{self._backend}:{o.dtype}:i32:{o.width}:{o.rows}:{o.capacity}:"
            f"{o.preconditioner}:{o.atol.hex()}:{o.rtol.hex()}:{o.warm}:{o.chained}"
        )

    @property
    def debug_info(self):
        return {**vars(self._options), "kind": "device_bsr_solve", "dtype": str(self._options.dtype)}
