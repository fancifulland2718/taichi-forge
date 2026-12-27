"""Retain the full rectangular batch as one box-constrained dispatch."""

from dataclasses import dataclass

from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedDispatchExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.linalg._device_csr_batch_box_least_squares import prepare_batch_box_least_squares


@dataclass(frozen=True)
class DeviceCSRBatchBoxLeastSquaresNode(NativeGraphNode, FrozenNativeRecipeSource):
    row_offsets: ScalarNdarray
    column_indices: ScalarNdarray
    values: ScalarNdarray
    b: ScalarNdarray
    weights: ScalarNdarray
    lower: ScalarNdarray
    upper: ScalarNdarray
    x: ScalarNdarray
    gradient: ScalarNdarray
    scale: ScalarNdarray
    limit: ScalarNdarray
    status: ScalarNdarray
    iterations: ScalarNdarray
    error: ScalarNdarray
    shapes: ScalarNdarray
    states: ScalarNdarray
    mu: float
    atol: float
    initial: ScalarNdarray | None
    upstream_status: ScalarNdarray | None

    def materialize(self):
        return self.compile()

    def compile(self):
        kernel, ports, arrays, options = prepare_batch_box_least_squares(
            self.row_offsets, self.column_indices, self.values, self.b, self.weights,
            self.lower, self.upper, self.x, self.gradient, self.scale, self.limit, self.status,
            self.iterations, self.error, initial=self.initial,
            shapes=self.shapes, states=self.states, mu=self.mu, atol=self.atol, upstream_status=self.upstream_status,
        )
        return _LeastSquares(self, arrays, ((kernel, ports),), options)


class _LeastSquares(RetainedDispatchExecutable):
    def __init__(self, source, arrays, dispatches, options):
        super().__init__(
            source, arrays, dispatches,
            read_only=("row_offsets", "column_indices", "values", "b", "weights", "limit", "shapes", "states",
                       "lower", "upper", "initial", "upstream_status"),
            resource_prefix="fixed_device_csr_batch_box_least_squares_",
            reason="retained_device_csr_batch_box_least_squares",
        )
        self._options = options

    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        o = self._options
        return (
            f"device-csr-batch-box-least-squares:v1:{self._backend}:{o.dtype}:i32:{o.slots}:"
            f"{o.rows}:{o.cols}:{o.capacity}:{o.mu.hex()}:{o.atol.hex()}:{o.chained}:{o.warm}"
        )

    @property
    def debug_info(self):
        return {**vars(self._options), "kind": "device_csr_batch_box_least_squares", "dtype": str(self._options.dtype)}
