"""Retain QR factorization, orthogonal transforms and least squares as separate graph operations."""

from dataclasses import dataclass

from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedKernelExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.linalg._device_qr import prepare_qr_apply, prepare_qr_factor, prepare_qr_solve


@dataclass(frozen=True)
class DeviceQRFactorNode(NativeGraphNode, FrozenNativeRecipeSource):
    a: ScalarNdarray
    factor: ScalarNdarray
    tau: ScalarNdarray
    factor_status: ScalarNdarray

    def materialize(self):
        return self.compile()

    def compile(self):
        kernel, arrays = prepare_qr_factor(self.a, self.factor, self.tau, self.factor_status)
        return _QR(self, arrays, kernel, "factor", ("a",))


@dataclass(frozen=True)
class DeviceQRApplyNode(NativeGraphNode, FrozenNativeRecipeSource):
    factor: ScalarNdarray
    tau: ScalarNdarray
    factor_status: ScalarNdarray
    rhs: ScalarNdarray
    out: ScalarNdarray
    status: ScalarNdarray
    transpose: bool

    def materialize(self):
        return self.compile()

    def compile(self):
        kernel, arrays = prepare_qr_apply(
            self.factor, self.tau, self.factor_status, self.rhs, self.out, self.status, self.transpose,
        )
        stage = "apply_transpose" if self.transpose else "apply"
        return _QR(self, arrays, kernel, stage, ("factor", "tau", "factor_status", "rhs"))


@dataclass(frozen=True)
class DeviceQRSolveNode(NativeGraphNode, FrozenNativeRecipeSource):
    factor: ScalarNdarray
    tau: ScalarNdarray
    factor_status: ScalarNdarray
    rhs: ScalarNdarray
    out: ScalarNdarray
    workspace: ScalarNdarray
    status: ScalarNdarray

    def materialize(self):
        return self.compile()

    def compile(self):
        kernel, arrays = prepare_qr_solve(
            self.factor, self.tau, self.factor_status, self.rhs, self.out, self.workspace, self.status,
        )
        return _QR(self, arrays, kernel, "solve", ("factor", "tau", "factor_status", "rhs"))


class _QR(RetainedKernelExecutable):
    def __init__(self, source, arrays, kernel, stage, reads):
        self._stage = stage
        super().__init__(
            source, arrays, kernel, read_only=reads, resource_prefix="fixed_device_qr_",
            reason=f"retained_device_qr_{stage}",
        )

    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        shapes = tuple(buf.shape for buf in self._arrays.values())
        return f"device-qr:v1:{self._stage}:householder:{self._backend}:{self._source.factor.dtype}:{shapes}"

    @property
    def debug_info(self):
        return dict(
            kind=f"device_qr_{self._stage}", dtype=str(self._source.factor.dtype),
            storage="householder", shapes={key: buf.shape for key, buf in self._arrays.items()},
        )
