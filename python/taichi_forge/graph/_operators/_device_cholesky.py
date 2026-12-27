"""Retain Cholesky factorization and substitution as separate graph operations."""

from dataclasses import dataclass

from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedKernelExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.linalg._device_cholesky import prepare_cholesky_factor, prepare_cholesky_solve


@dataclass(frozen=True)
class DeviceCholeskyFactorNode(NativeGraphNode, FrozenNativeRecipeSource):
    a: ScalarNdarray
    factor: ScalarNdarray
    factor_status: ScalarNdarray

    def materialize(self):
        return self.compile()

    def compile(self):
        kernel, arrays = prepare_cholesky_factor(self.a, self.factor, self.factor_status)
        return _Cholesky(self, arrays, kernel, "factor", ("a",))


@dataclass(frozen=True)
class DeviceCholeskySolveNode(NativeGraphNode, FrozenNativeRecipeSource):
    factor: ScalarNdarray
    factor_status: ScalarNdarray
    rhs: ScalarNdarray
    out: ScalarNdarray
    status: ScalarNdarray

    def materialize(self):
        return self.compile()

    def compile(self):
        kernel, arrays = prepare_cholesky_solve(self.factor, self.factor_status, self.rhs, self.out, self.status)
        return _Cholesky(self, arrays, kernel, "solve", ("factor", "factor_status", "rhs"))


class _Cholesky(RetainedKernelExecutable):
    def __init__(self, source, arrays, kernel, stage, reads):
        self._stage = stage
        super().__init__(
            source, arrays, kernel, read_only=reads, resource_prefix="fixed_device_cholesky_",
            reason=f"retained_device_cholesky_{stage}",
        )

    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        shapes = tuple(buf.shape for buf in self._arrays.values())
        return f"device-cholesky:v1:{self._stage}:lower:{self._backend}:{self._source.factor.dtype}:{shapes}"

    @property
    def debug_info(self):
        return dict(
            kind=f"device_cholesky_{self._stage}", dtype=str(self._source.factor.dtype),
            triangle="lower", shapes={key: buf.shape for key, buf in self._arrays.items()},
        )
