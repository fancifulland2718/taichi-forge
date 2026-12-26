"""Retain fixed bucket ports and their disjointness contract across JIT and AOT."""

from dataclasses import dataclass

from taichi_forge.algorithms._operations._stable_bucket import bucket_kernel, prepare_buckets
from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedKernelExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent


@dataclass(frozen=True)
class StableBucketNode(NativeGraphNode, FrozenNativeRecipeSource):
    keys: ScalarNdarray
    offsets: ScalarNdarray
    indices: ScalarNdarray
    output_extent: DeviceExtent
    extent: DeviceExtent | None

    def materialize(self):
        return self.compile()

    def compile(self):
        arrays = prepare_buckets(self.keys, self.offsets, self.indices, self.output_extent, self.extent)
        return _StableBucketExecutable(self, arrays)


class _StableBucketExecutable(RetainedKernelExecutable):
    def __init__(self, source, arrays):
        self._capacity = int(source.keys.shape[0])
        self._groups = int(source.offsets.shape[0]) - 1
        kernel = bucket_kernel(self._capacity, self._groups, source.extent is not None)
        super().__init__(
            source,
            arrays,
            kernel,
            read_only=("keys", "input_state"),
            resource_prefix="fixed_bucket_",
            reason="retained_stable_bucket_graph",
        )

    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        mode = "full" if self._source.extent is None else "prefix"
        return f"stable-bucket-indices:v1:{self._backend}:{self._capacity}:{self._groups}:{mode}"

    @property
    def debug_info(self):
        return dict(
            kind="stable_bucket_indices",
            capacity=self._capacity,
            groups=self._groups,
            bounded=self._source.extent is not None,
        )
