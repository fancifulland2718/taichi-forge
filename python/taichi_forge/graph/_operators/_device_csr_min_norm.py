"""Retain a zero-start weighted CSR minimum-norm fit."""

from dataclasses import dataclass

from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedDispatchExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.linalg._device_csr_min_norm import prepare_min_norm


@dataclass(frozen=True)
class DeviceCSRMinNormNode(NativeGraphNode, FrozenNativeRecipeSource):
    row_offsets: ScalarNdarray
    column_indices: ScalarNdarray
    values: ScalarNdarray
    b: ScalarNdarray
    weights: ScalarNdarray
    x: ScalarNdarray
    scratch: ScalarNdarray
    metrics: ScalarNdarray
    limit: ScalarNdarray
    status: ScalarNdarray
    iterations: ScalarNdarray
    shapes: ScalarNdarray
    states: ScalarNdarray
    rtol: float | None
    upstream_status: ScalarNdarray | None

    def materialize(self):
        return self.compile()

    def compile(self):
        kernel, ports, arrays, options = prepare_min_norm(
            self.row_offsets, self.column_indices, self.values, self.b, self.weights, self.x,
            self.scratch, self.metrics, self.limit, self.status, self.iterations,
            shapes=self.shapes, states=self.states, rtol=self.rtol, upstream_status=self.upstream_status,
        )
        return _MinNorm(self, arrays, ((kernel, ports),), options)


class _MinNorm(RetainedDispatchExecutable):
    def __init__(self, source, arrays, dispatches, options):
        super().__init__(
            source, arrays, dispatches,
            read_only=("row_offsets", "column_indices", "values", "b", "weights", "limit", "shapes", "states",
                       "upstream_status"),
            resource_prefix="fixed_device_csr_min_norm_",
            reason="retained_device_csr_min_norm",
        )
        self._options = options

    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        o = self._options
        return (
            f"device-csr-min-norm:v1:{self._backend}:{o.dtype}:i32:{o.slots}:"
            f"{o.rows}:{o.cols}:{o.capacity}:{o.rtol.hex()}:{o.chained}"
        )

    @property
    def debug_info(self):
        return {**vars(self._options), "kind": "device_csr_min_norm", "dtype": str(self._options.dtype)}
