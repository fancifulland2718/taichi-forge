"""Retained connectivity construction and batched numerical assembly."""

from dataclasses import dataclass

from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedDispatchExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.matrix import MatrixNdarray, VectorNdarray
from taichi_forge.linalg._device_bsr_elements import prepare_batch_assemble, prepare_element_pattern


@dataclass(frozen=True)
class ElementPatternNode(NativeGraphNode, FrozenNativeRecipeSource):
    connectivity: VectorNdarray
    row_offsets: ScalarNdarray
    columns: ScalarNdarray
    targets: ScalarNdarray
    pattern_status: ScalarNdarray
    extent: DeviceExtent
    pattern_extent: DeviceExtent
    upstream_status: ScalarNdarray | None

    def materialize(self):
        return self.compile()

    def compile(self):
        writes = ("row_offsets", "columns", "targets", "pattern_status", "pattern_state")
        return _ElementDispatch(self, "device_bsr_element_pattern", prepare_element_pattern(**vars(self)), writes)


@dataclass(frozen=True)
class ElementAssemblyNode(ElementPatternNode):
    local_blocks: MatrixNdarray
    local_loads: VectorNdarray
    diagonal: MatrixNdarray
    loads: VectorNdarray
    values: MatrixNdarray
    rhs: VectorNdarray
    status: ScalarNdarray
    active: ScalarNdarray

    def compile(self):
        writes = ("values", "rhs", "status")
        return _ElementDispatch(self, "device_bsr_batch_assemble", prepare_batch_assemble(**vars(self)), writes)


class _ElementDispatch(RetainedDispatchExecutable):
    def __init__(self, source, operation, prepared, writes):
        self._kind = operation
        kernel, ports, arrays = prepared
        super().__init__(
            source, arrays, ((kernel, ports),),
            read_only=tuple(name for name in arrays if name not in writes),
            resource_prefix="fixed_" + operation + "_", reason="retained_" + operation,
        )

    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def debug_info(self):
        s = self._source
        info = dict(
            kind=self._kind, nodes=s.row_offsets.shape[0]-1, arity=s.connectivity.n,
            elements=s.extent.capacity, blocks=s.pattern_extent.capacity, chained=s.upstream_status is not None,
        )
        if isinstance(s, ElementAssemblyNode):
            info.update(slots=s.active.shape[0], width=s.values.n, dtype=str(s.values.dtype))
        return info

    @property
    def graph_physical_plan_id(self):
        fields = ":".join(str(v) for v in self.debug_info.values())
        return f"device-bsr-elements:v1:{self._backend}:i32:{fields}"
