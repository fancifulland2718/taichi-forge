"""Retain topology construction separately from numerical refills."""

from dataclasses import dataclass

from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedDispatchExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.matrix import MatrixNdarray
from taichi_forge.linalg._device_coo_pattern import prepare_pattern, prepare_update


@dataclass(frozen=True)
class DeviceCOOPatternNode(NativeGraphNode, FrozenNativeRecipeSource):
    row_indices: ScalarNdarray
    column_indices: ScalarNdarray
    row_offsets: ScalarNdarray
    columns: ScalarNdarray
    targets: ScalarNdarray
    status: ScalarNdarray
    extent: DeviceExtent
    output_extent: DeviceExtent
    ncols: int
    upstream_status: ScalarNdarray | None

    def materialize(self):
        return self.compile()

    def compile(self):
        kernel, ports, arrays = prepare_pattern(**vars(self))
        return _PatternDispatch(
            self, arrays, ((kernel, ports),),
            read_only=("row_indices", "column_indices", "state", "upstream_status"),
            resource_prefix="fixed_device_coo_pattern_",
            reason="retained_device_coo_pattern",
        )


@dataclass(frozen=True)
class DeviceCOOUpdateNode(NativeGraphNode, FrozenNativeRecipeSource):
    values: ScalarNdarray | MatrixNdarray
    row_offsets: ScalarNdarray
    columns: ScalarNdarray
    targets: ScalarNdarray
    pattern_status: ScalarNdarray
    output_values: ScalarNdarray | MatrixNdarray
    status: ScalarNdarray
    extent: DeviceExtent
    pattern_extent: DeviceExtent
    ncols: int
    upstream_status: ScalarNdarray | None

    def materialize(self):
        return self.compile()

    def compile(self):
        kernel, ports, arrays = prepare_update(**vars(self))
        return _PatternDispatch(
            self, arrays, ((kernel, ports),),
            read_only=("values", "row_offsets", "columns", "targets", "pattern_status",
                       "state", "pattern_state", "upstream_status"),
            resource_prefix="fixed_device_coo_update_",
            reason="retained_device_coo_update",
        )


class _PatternDispatch(RetainedDispatchExecutable):
    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def debug_info(self):
        s = self._source
        update = isinstance(s, DeviceCOOUpdateNode)
        return dict(
            kind="device_coo_update" if update else "device_coo_pattern",
            dtype=str(s.values.dtype) if update else "i32",
            block_shape=(s.values.n, s.values.m) if update and isinstance(s.values, MatrixNdarray) else (),
            rows=s.row_offsets.shape[0] - 1, cols=s.ncols, inputs=s.extent.capacity,
            outputs=s.columns.shape[0], chained=s.upstream_status is not None,
        )

    @property
    def graph_physical_plan_id(self):
        return (
            "{kind}:v1:" + str(self._backend) + ":{dtype}:{block_shape}:i32:{rows}:{cols}:{inputs}:{outputs}:{chained}"
        ).format(**self.debug_info)
