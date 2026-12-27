"""Separate graph operations for thin Jacobi SVD and minimum-norm solves."""

from dataclasses import dataclass

from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedKernelExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.linalg._device_svd import prepare_svd_factor, prepare_svd_solve


@dataclass(frozen=True)
class DeviceSVDFactorNode(NativeGraphNode, FrozenNativeRecipeSource):
    a: ScalarNdarray
    u: ScalarNdarray
    s: ScalarNdarray
    v: ScalarNdarray
    factor_status: ScalarNdarray
    max_sweeps: int

    def materialize(self):
        return self.compile()

    def compile(self):
        kernel, arrays = prepare_svd_factor(self.a, self.u, self.s, self.v, self.factor_status, self.max_sweeps)
        return _SVD(self, arrays, kernel, "factor", ("a",), self.max_sweeps)


@dataclass(frozen=True)
class DeviceSVDSolveNode(NativeGraphNode, FrozenNativeRecipeSource):
    u: ScalarNdarray
    s: ScalarNdarray
    v: ScalarNdarray
    factor_status: ScalarNdarray
    rhs: ScalarNdarray
    out: ScalarNdarray
    rank: ScalarNdarray
    status: ScalarNdarray
    rcond: object

    def materialize(self):
        return self.compile()

    def compile(self):
        kernel, arrays, cutoff = prepare_svd_solve(
            self.u, self.s, self.v, self.factor_status, self.rhs, self.out, self.rank, self.status, self.rcond,
        )
        return _SVD(self, arrays, kernel, "solve", ("u", "s", "v", "factor_status", "rhs"), cutoff)


class _SVD(RetainedKernelExecutable):
    def __init__(self, source, arrays, kernel, stage, reads, parameter):
        self._stage = stage
        self._parameter = parameter
        super().__init__(
            source, arrays, kernel, read_only=reads, resource_prefix="fixed_device_svd_",
            reason=f"retained_device_svd_{stage}",
        )

    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        shapes = tuple(buf.shape for buf in self._arrays.values())
        return f"device-svd:v1:{self._stage}:jacobi:{self._backend}:{self._source.u.dtype}:{shapes}:{self._parameter}"

    @property
    def debug_info(self):
        return dict(
            kind=f"device_svd_{self._stage}", dtype=str(self._source.u.dtype),
            method="one_sided_jacobi", shapes={key: buf.shape for key, buf in self._arrays.items()},
            **({"max_sweeps": self._parameter} if self._stage == "factor" else {"rcond_bits": self._parameter}),
        )
