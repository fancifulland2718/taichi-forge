"""Retain a mutable rectangular least-squares problem and its iteration buffers."""

from dataclasses import dataclass

from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedKernelExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.linalg._device_csr_least_squares import prepare_least_squares


@dataclass(frozen=True)
class DeviceCSRLeastSquaresNode(NativeGraphNode, FrozenNativeRecipeSource):
    row_offsets: ScalarNdarray
    column_indices: ScalarNdarray
    values: ScalarNdarray
    b: ScalarNdarray
    weights: ScalarNdarray
    x: ScalarNdarray
    gradient: ScalarNdarray
    direction: ScalarNdarray
    limit: ScalarNdarray
    status: ScalarNdarray
    iterations: ScalarNdarray
    extent: DeviceExtent
    mu: float
    atol: float

    def materialize(self):
        return self.compile()

    def compile(self):
        kernel, arrays, mu, atol = prepare_least_squares(
            self.row_offsets,
            self.column_indices,
            self.values,
            self.b,
            self.weights,
            self.x,
            self.gradient,
            self.direction,
            self.limit,
            self.status,
            self.iterations,
            extent=self.extent,
            mu=self.mu,
            atol=self.atol,
        )
        return _LeastSquares(self, arrays, kernel, mu, atol)


class _LeastSquares(RetainedKernelExecutable):
    def __init__(self, source, arrays, kernel, mu, atol):
        super().__init__(
            source,
            arrays,
            kernel,
            read_only=("row_offsets", "column_indices", "values", "b", "weights", "limit", "state"),
            resource_prefix="fixed_device_csr_least_squares_",
            reason="retained_device_csr_least_squares",
        )
        self._mu = mu
        self._atol = atol

    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        s = self._source
        return (
            f"device-csr-least-squares:v1:{self._backend}:{s.values.dtype}:i32:{s.extent.capacity}:"
            f"{s.b.shape[0]}:{s.x.shape[0]}:{self._mu.hex()}:{self._atol.hex()}"
        )

    @property
    def debug_info(self):
        s = self._source
        return dict(
            kind="device_csr_least_squares",
            dtype=str(s.values.dtype),
            capacity=s.extent.capacity,
            rows=s.b.shape[0],
            cols=s.x.shape[0],
            mu=self._mu,
            atol=self._atol,
        )
