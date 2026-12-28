"""One retained dispatch per shared-pattern batch operation."""

from dataclasses import dataclass

from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedDispatchExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.matrix import MatrixNdarray, VectorNdarray
from taichi_forge.linalg._device_bsr_batch import (
    prepare_batch_dirichlet,
    prepare_batch_matvec,
    prepare_batch_solve,
    prepare_batch_update,
)
from taichi_forge.linalg._device_csr_solve import _tolerance


class _BatchNode(NativeGraphNode, FrozenNativeRecipeSource):
    def materialize(self):
        return self.compile()


@dataclass(frozen=True)
class BatchUpdateNode(_BatchNode):
    values: MatrixNdarray
    row_offsets: ScalarNdarray
    columns: ScalarNdarray
    targets: ScalarNdarray
    pattern_status: ScalarNdarray
    output_values: MatrixNdarray
    status: ScalarNdarray
    extent: DeviceExtent
    pattern_extent: DeviceExtent
    ncols: int
    active: ScalarNdarray
    upstream_status: ScalarNdarray | None

    def compile(self):
        return _BatchDispatch(self, "update", prepare_batch_update(**vars(self)), ("output_values", "status"))


@dataclass(frozen=True)
class BatchSolveNode(_BatchNode):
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
    active: ScalarNdarray
    preconditioner: str | None
    initial: VectorNdarray | None
    upstream_status: ScalarNdarray | None
    atol: float
    rtol: float

    def compile(self):
        writes = ("x", "residual", "workspace", "status", "iterations")
        return _BatchDispatch(self, "solve", prepare_batch_solve(**vars(self)), writes)


@dataclass(frozen=True)
class BatchDirichletNode(BatchSolveNode):
    fixed: VectorNdarray
    prescribed: VectorNdarray
    reaction: VectorNdarray

    def compile(self):
        writes = ("x", "residual", "workspace", "status", "iterations", "reaction")
        return _BatchDispatch(self, "dirichlet", prepare_batch_dirichlet(**vars(self)), writes)


@dataclass(frozen=True)
class BatchMatvecNode(_BatchNode):
    row_offsets: ScalarNdarray
    column_indices: ScalarNdarray
    values: MatrixNdarray
    x: VectorNdarray
    out: VectorNdarray
    status: ScalarNdarray
    extent: DeviceExtent
    active: ScalarNdarray
    upstream_status: ScalarNdarray | None

    def compile(self):
        return _BatchDispatch(self, "matvec", prepare_batch_matvec(**vars(self)), ("out", "status"))


class _BatchDispatch(RetainedDispatchExecutable):
    def __init__(self, source, operation, prepared, writes):
        self._kind = "device_bsr_batch_" + operation
        kernel, ports, arrays = prepared
        super().__init__(
            source, arrays, ((kernel, ports),),
            read_only=tuple(name for name in arrays if name not in writes),
            resource_prefix="fixed_" + self._kind + "_", reason="retained_" + self._kind,
        )

    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def debug_info(self):
        s = self._source
        dtype = s.values.dtype
        info = dict(
            kind=self._kind, slots=s.active.shape[0], rows=s.row_offsets.shape[0]-1,
            width=s.values.n, dtype=str(dtype), capacity=s.extent.capacity, chained=s.upstream_status is not None,
        )
        if isinstance(s, BatchUpdateNode):
            info["block_capacity"] = s.pattern_extent.capacity
        if isinstance(s, BatchSolveNode):
            info.update(preconditioner=s.preconditioner, warm=s.initial is not None,
                        atol=_tolerance(s.atol, "atol", dtype), rtol=_tolerance(s.rtol, "rtol", dtype))
        return info

    @property
    def graph_physical_plan_id(self):
        fields = ":".join(str(v) for v in self.debug_info.values())
        return f"device-bsr-batch:v1:{self._backend}:i32:{fields}"
