"""Stable groups of integer rows in a retained graph."""

from dataclasses import dataclass

from taichi_forge.algorithms._operations._device_group_rows import prepare_group_rows
from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedDispatchExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent


@dataclass(frozen=True)
class DeviceGroupRowsNode(NativeGraphNode, FrozenNativeRecipeSource):
    keys: ScalarNdarray
    unique: ScalarNdarray
    offsets: ScalarNdarray
    members: ScalarNdarray
    inverse: ScalarNdarray
    status: ScalarNdarray
    extent: DeviceExtent
    group_extent: DeviceExtent
    member_extent: DeviceExtent
    upstream_status: ScalarNdarray | None

    def materialize(self):
        return self.compile()

    def compile(self):
        dispatches, arrays, options = prepare_group_rows(**vars(self))
        return _GroupRows(self, arrays, dispatches, options)


class _GroupRows(RetainedDispatchExecutable):
    def __init__(self, source, arrays, dispatches, options):
        super().__init__(
            source, arrays, dispatches,
            read_only=("keys", "state", "upstream_status"),
            resource_prefix="fixed_device_group_rows_", reason="retained_device_group_rows",
        )
        self._options = options

    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        o = self._options
        return f"device-group-rows:v1:{self._backend}:i32:{o.rows}:{o.width}:{o.groups}:{o.members}:{o.chained}"

    @property
    def debug_info(self):
        return {**vars(self._options), "kind": "device_group_rows"}
