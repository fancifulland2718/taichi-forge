"""Capture mutable coefficients and prescribed values as read-only graph inputs."""

from dataclasses import dataclass

from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedDispatchExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.linalg._device_csr_system import prepare_combine, prepare_eliminate


@dataclass(frozen=True)
class DeviceCSRCombineNode(NativeGraphNode, FrozenNativeRecipeSource):
    left: tuple
    right: tuple
    coefficients: ScalarNdarray
    out: tuple
    status: ScalarNdarray
    left_extent: DeviceExtent
    right_extent: DeviceExtent
    extent: DeviceExtent
    cols: int
    left_status: ScalarNdarray | None
    right_status: ScalarNdarray | None

    def materialize(self):
        return self.compile()

    def compile(self):
        return _CSRSystem(self, "device_csr_combine", *prepare_combine(**vars(self)))


@dataclass(frozen=True)
class DeviceCSREliminateNode(NativeGraphNode, FrozenNativeRecipeSource):
    source: tuple
    rhs: ScalarNdarray
    fixed: ScalarNdarray
    prescribed: ScalarNdarray
    out: tuple
    out_rhs: ScalarNdarray
    status: ScalarNdarray
    source_extent: DeviceExtent
    extent: DeviceExtent
    upstream_status: ScalarNdarray | None

    def materialize(self):
        return self.compile()

    def compile(self):
        return _CSRSystem(self, "device_csr_eliminate", *prepare_eliminate(**vars(self)))


class _CSRSystem(RetainedDispatchExecutable):
    def __init__(self, source, kind, kernel, ports, arrays, options):
        super().__init__(
            source, arrays, ((kernel, ports),),
            read_only=("a_offsets", "a_columns", "a_values", "a_state", "a_status",
                       "b_offsets", "b_columns", "b_values", "b_state", "b_status",
                       "coefficients", "fixed", "prescribed", "rhs"),
            resource_prefix=f"fixed_{kind}_", reason=f"retained_{kind}",
        )
        self._kind = kind
        self._options = options

    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        o = self._options
        return (
            f"{self._kind}:v1:{self._backend}:{o.dtype}:i32:{o.rows}:{o.cols}:"
            f"{o.ca}:{o.cb}:{o.capacity}:{o.chained_a}:{o.chained_b}"
        )

    @property
    def debug_info(self):
        return {**vars(self._options), "kind": self._kind, "dtype": str(self._options.dtype)}
