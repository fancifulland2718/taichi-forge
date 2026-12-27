"""Retain a matrix-free device Laplacian solve, including its scratch storage."""

from dataclasses import dataclass

from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedDispatchExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.linalg._device_laplacian_solve import prepare_laplacian


@dataclass(frozen=True)
class DeviceLaplacianSolveNode(NativeGraphNode, FrozenNativeRecipeSource):
    src: ScalarNdarray
    dst: ScalarNdarray
    weights: ScalarNdarray
    b: ScalarNdarray
    x: ScalarNdarray
    removed: ScalarNdarray
    residual: ScalarNdarray
    labels: ScalarNdarray
    forest: ScalarNdarray
    workspace: ScalarNdarray
    limit: ScalarNdarray
    status: ScalarNdarray
    info: ScalarNdarray
    extent: DeviceExtent
    project: bool
    upstream_status: ScalarNdarray | None
    atol: float
    rtol: float
    flux: ScalarNdarray | None
    balance: ScalarNdarray | None
    boundary: tuple | None = None

    def materialize(self):
        return self.compile()

    def compile(self):
        dispatches, arrays, options = prepare_laplacian(**vars(self))
        return _Laplacian(self, arrays, dispatches, options)


class _Laplacian(RetainedDispatchExecutable):
    def __init__(self, source, arrays, dispatches, options):
        super().__init__(
            source, arrays, dispatches,
            read_only=("src", "dst", "values", "b", "limit", "state", "upstream_status",
                       "fixed", "prescribed", "conductance", "external"),
            resource_prefix="fixed_device_laplacian_solve_",
            reason="retained_device_laplacian_solve",
        )
        self._options = options

    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        o = self._options
        key = (
            f"device-laplacian-solve:v1:{self._backend}:{o.dtype}:i32:{o.n}:{o.capacity}:"
            f"{o.project}:{o.atol.hex()}:{o.rtol.hex()}:{o.chained}:{o.flux}"
        )
        return key + ":mixed" if o.mixed else key

    @property
    def debug_info(self):
        return {**vars(self._options), "kind": "device_laplacian_solve", "dtype": str(self._options.dtype)}
