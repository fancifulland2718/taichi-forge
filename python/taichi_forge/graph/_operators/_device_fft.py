"""Record a fixed-shape portable FFT with a retained complex workspace."""

from dataclasses import dataclass
from typing import Optional

from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedKernelExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.linalg._device_fft import prepare_device_fft


@dataclass(frozen=True)
class DeviceFftNode(NativeGraphNode, FrozenNativeRecipeSource):
    src: ScalarNdarray
    dst: ScalarNdarray
    workspace: ScalarNdarray
    transform: str
    direction: Optional[str]
    output_scale: float
    spatial_rank: int = 1
    auxiliary: Optional[ScalarNdarray] = None
    axes: Optional[tuple] = None

    def materialize(self):
        return self.compile()

    def compile(self):
        return _DeviceFft(
            self,
            *prepare_device_fft(
                self.src, self.dst, self.workspace, self.transform, self.direction, self.output_scale,
                self.spatial_rank, self.auxiliary, self.axes,
            ),
        )


class _DeviceFft(RetainedKernelExecutable):
    def __init__(self, source, kernel, arrays, direction, scale, selected):
        super().__init__(
            source,
            arrays,
            kernel,
            read_only=("src",),
            resource_prefix="fixed_device_fft_",
            reason="retained_device_fft",
        )
        self._axes = selected
        self._direction = direction
        self._scale = scale

    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        s = self._source
        path = "mixed-radix:v3" if s.auxiliary is None else f"bluestein:v1:{s.auxiliary.shape}"
        if s.axes is not None:
            path += f":axes={self._axes}"
        return (
            f"device-fft:{path}:{self._backend}:{s.workspace.dtype}:{s.spatial_rank}d:{s.workspace.shape}:"
            f"{s.transform}:{self._direction}:{self._scale.hex()}"
        )

    @property
    def debug_info(self):
        return dict(
            kind="device_fft",
            dtype=str(self._source.workspace.dtype),
            workspace_shape=self._source.workspace.shape,
            auxiliary_shape=None if self._source.auxiliary is None else self._source.auxiliary.shape,
            spatial_rank=self._source.spatial_rank,
            axes=self._axes,
            transform=self._source.transform,
            direction=self._direction,
            output_scale=self._scale,
        )
