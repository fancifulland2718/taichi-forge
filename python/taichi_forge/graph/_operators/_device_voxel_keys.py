"""Voxel keys for a retained point prefix."""

from dataclasses import dataclass

from taichi_forge.geometry._index.device_voxel_keys import prepare_voxel_keys
from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedDispatchExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent


@dataclass(frozen=True)
class DeviceVoxelKeysNode(NativeGraphNode, FrozenNativeRecipeSource):
    positions: ScalarNdarray
    groups: ScalarNdarray
    sources: ScalarNdarray
    keys: ScalarNdarray
    status: ScalarNdarray
    workspace: ScalarNdarray
    extent: DeviceExtent
    radius: float
    upstream_status: ScalarNdarray | None

    def materialize(self):
        return self.compile()

    def compile(self):
        dispatches, arrays, options = prepare_voxel_keys(**vars(self))
        return _VoxelKeys(self, arrays, dispatches, options)


class _VoxelKeys(RetainedDispatchExecutable):
    def __init__(self, source, arrays, dispatches, options):
        super().__init__(
            source, arrays, dispatches,
            read_only=("positions", "groups", "sources", "state", "upstream_status"),
            resource_prefix="fixed_device_voxel_keys_", reason="retained_device_voxel_keys",
        )
        self._options = options

    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        o = self._options
        return f"device-voxel-keys:v1:{self._backend}:f32:i32:{o.n}:{o.dim}:{o.width}:{o.chained}"

    @property
    def debug_info(self):
        return {**vars(self._options), "kind": "device_voxel_keys"}
