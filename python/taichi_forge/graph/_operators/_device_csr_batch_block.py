"""Retain batched symmetric block assembly with independent sources and dynamic prefixes."""

from dataclasses import dataclass

from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedDispatchExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.linalg._device_csr_batch_block import prepare_batch_block


@dataclass(frozen=True)
class DeviceCSRBatchBlockNode(NativeGraphNode, FrozenNativeRecipeSource):
    a: tuple
    j: tuple
    h: tuple
    out: tuple
    status: ScalarNdarray
    shapes: ScalarNdarray
    a_states: ScalarNdarray
    j_states: ScalarNdarray
    h_states: ScalarNdarray
    states: ScalarNdarray
    orders: ScalarNdarray
    a_status: ScalarNdarray | None
    j_status: ScalarNdarray | None
    h_status: ScalarNdarray | None

    def materialize(self):
        return self.compile()

    def compile(self):
        return _CSRBatchBlock(self, *prepare_batch_block(**vars(self)))


class _CSRBatchBlock(RetainedDispatchExecutable):
    def __init__(self, source, kernel, ports, arrays, options):
        super().__init__(
            source, arrays, ((kernel, ports),),
            read_only=tuple(k for k in arrays if k == "shapes" or k.startswith(("a_", "j_", "h_"))),
            resource_prefix="fixed_device_csr_batch_block_", reason="retained_device_csr_batch_block",
        )
        self._options = options

    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        o = self._options
        return (
            f"device-csr-batch-block:v1:{o.slots}:{self._backend}:{o.dtype}:i32:{o.n}:{o.m}:{o.ca}:{o.cj}:{o.ch}:"
            f"{o.capacity}:{o.check_a}:{o.check_j}:{o.check_h}"
        )

    @property
    def debug_info(self):
        return {**vars(self._options), "kind": "device_csr_batch_symmetric_block", "dtype": str(self._options.dtype)}
