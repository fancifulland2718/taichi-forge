"""Retain LU factorization and substitution as separate graph operations."""

from dataclasses import dataclass

from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedKernelExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.linalg._device_lu import prepare_lu_factor, prepare_lu_solve


@dataclass(frozen=True)
class DeviceLUFactorNode(NativeGraphNode, FrozenNativeRecipeSource):
    a: ScalarNdarray
    factor: ScalarNdarray
    perm: ScalarNdarray
    factor_status: ScalarNdarray

    def materialize(self):
        return self.compile()

    def compile(self):
        kernel, arrays = prepare_lu_factor(self.a, self.factor, self.perm, self.factor_status)
        return _LU(self, arrays, kernel, "factor", ("a",))


@dataclass(frozen=True)
class DeviceLUSolveNode(NativeGraphNode, FrozenNativeRecipeSource):
    factor: ScalarNdarray
    perm: ScalarNdarray
    factor_status: ScalarNdarray
    rhs: ScalarNdarray
    out: ScalarNdarray
    status: ScalarNdarray
    transpose: bool

    def materialize(self):
        return self.compile()

    def compile(self):
        kernel, arrays = prepare_lu_solve(
            self.factor, self.perm, self.factor_status, self.rhs, self.out, self.status, self.transpose,
        )
        stage = "solve_transpose" if self.transpose else "solve"
        return _LU(self, arrays, kernel, stage, ("factor", "perm", "factor_status", "rhs"))


class _LU(RetainedKernelExecutable):
    def __init__(self, source, arrays, kernel, stage, reads):
        self._stage = stage
        super().__init__(
            source, arrays, kernel, read_only=reads, resource_prefix="fixed_device_lu_",
            reason=f"retained_device_lu_{stage}",
        )

    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        shapes = tuple(buf.shape for buf in self._arrays.values())
        return f"device-lu:v1:{self._stage}:partial:{self._backend}:{self._source.factor.dtype}:{shapes}"

    @property
    def debug_info(self):
        return dict(
            kind=f"device_lu_{self._stage}", dtype=str(self._source.factor.dtype),
            pivoting="partial", shapes={key: buf.shape for key, buf in self._arrays.items()},
        )
