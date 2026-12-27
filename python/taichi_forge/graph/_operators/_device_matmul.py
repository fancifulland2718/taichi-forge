"""Record a portable dense matrix product and its output dependency."""

from dataclasses import dataclass

from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedKernelExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.linalg._device_matmul import prepare_device_matmul


@dataclass(frozen=True)
class DeviceMatmulNode(NativeGraphNode, FrozenNativeRecipeSource):
    a: ScalarNdarray
    b: ScalarNdarray
    out: ScalarNdarray
    transpose_a: bool
    transpose_b: bool
    alpha: float
    beta: float

    def materialize(self):
        return self.compile()

    def compile(self):
        return _DeviceMatmul(
            self,
            *prepare_device_matmul(
                self.a, self.b, self.out, self.transpose_a, self.transpose_b, self.alpha, self.beta,
            ),
        )


class _DeviceMatmul(RetainedKernelExecutable):
    def __init__(self, source, kernel, arrays, alpha, beta):
        super().__init__(
            source,
            arrays,
            kernel,
            read_only=("a", "b"),
            read_write=("out",) if beta != 0 else (),
            resource_prefix="fixed_device_matmul_",
            reason="retained_device_matmul",
        )
        self._alpha = alpha
        self._beta = beta

    def _export_aot(self, context):
        self._export_retained_kernel(context, allow_shared_reads=True)

    @property
    def graph_physical_plan_id(self):
        s = self._source
        return (
            f"device-matmul:v1:{self._backend}:{s.a.dtype}:{s.a.shape}:{s.b.shape}:{s.out.shape}:"
            f"{s.transpose_a}:{s.transpose_b}:{self._alpha.hex()}:{self._beta.hex()}"
        )

    @property
    def debug_info(self):
        s = self._source
        return dict(
            kind="device_matmul", dtype=str(s.a.dtype), a_shape=s.a.shape, b_shape=s.b.shape,
            output_shape=s.out.shape, transpose_a=s.transpose_a, transpose_b=s.transpose_b,
            alpha=self._alpha, beta=self._beta,
        )
