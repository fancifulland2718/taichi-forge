"""Retain a symmetric block assembly with independent sources and dynamic prefixes."""

from dataclasses import dataclass

from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedDispatchExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.linalg._device_csr_block import prepare_block


@dataclass(frozen=True)
class DeviceCSRBlockNode(NativeGraphNode, FrozenNativeRecipeSource):
    a: tuple
    j: tuple
    h: tuple
    out: tuple
    status: ScalarNdarray
    a_extent: DeviceExtent
    j_extent: DeviceExtent
    h_extent: DeviceExtent
    extent: DeviceExtent
    a_status: ScalarNdarray | None
    j_status: ScalarNdarray | None
    h_status: ScalarNdarray | None

    def materialize(self):
        return self.compile()

    def compile(self):
        return _CSRBlock(self, *prepare_block(**vars(self)))


class _CSRBlock(RetainedDispatchExecutable):
    def __init__(self, source, kernel, ports, arrays, options):
        super().__init__(
            source, arrays, ((kernel, ports),),
            read_only=tuple(k for k in arrays if k.startswith(("a_", "j_", "h_"))),
            resource_prefix="fixed_device_csr_block_", reason="retained_device_csr_block",
        )
        self._options = options

    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        o = self._options
        return (
            f"device-csr-block:v1:{self._backend}:{o.dtype}:i32:{o.n}:{o.m}:{o.ca}:{o.cj}:{o.ch}:"
            f"{o.capacity}:{o.check_a}:{o.check_j}:{o.check_h}"
        )

    @property
    def debug_info(self):
        return {**vars(self._options), "kind": "device_csr_symmetric_block", "dtype": str(self._options.dtype)}
