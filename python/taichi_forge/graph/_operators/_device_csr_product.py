"""Retain bounded sparse composition and its disjoint CSR bindings."""

from dataclasses import dataclass

from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedDispatchExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.linalg._device_csr_product import prepare_product


@dataclass(frozen=True)
class DeviceCSRProductNode(NativeGraphNode, FrozenNativeRecipeSource):
    left: tuple
    right: tuple | None
    out: tuple
    status: ScalarNdarray
    left_extent: DeviceExtent
    right_extent: DeviceExtent | None
    extent: DeviceExtent
    left_cols: int
    right_cols: int | None
    transpose_left: bool
    transpose_right: bool
    left_status: ScalarNdarray | None
    right_status: ScalarNdarray | None
    diagonal: ScalarNdarray | None
    gram: bool

    def materialize(self):
        return self.compile()

    def compile(self):
        kernel, ports, arrays, options = prepare_product(**vars(self))
        return _CSRProduct(self, arrays, ((kernel, ports),), options)


class _CSRProduct(RetainedDispatchExecutable):
    def __init__(self, source, arrays, dispatches, options):
        super().__init__(
            source, arrays, dispatches,
            read_only=("a_offsets", "a_columns", "a_values", "a_state", "left_status",
                       "b_offsets", "b_columns", "b_values", "b_state", "right_status", "diagonal"),
            resource_prefix="fixed_device_csr_product_", reason="retained_device_csr_product",
        )
        self._options = options

    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        o = self._options
        return (
            f"device-csr-product:v1:{self._backend}:{o.dtype}:i32:{o.ar}:{o.ac}:{o.br}:{o.bc}:"
            f"{o.ca}:{o.cb}:{o.capacity}:{o.transpose_left}:{o.transpose_right}:"
            f"{o.chained_left}:{o.chained_right}:{o.gram}"
        )

    @property
    def debug_info(self):
        o = self._options
        kind = "device_csr_gram" if o.gram else "device_csr_product"
        return {**vars(o), "kind": kind, "dtype": str(o.dtype)}
