"""Retain a mutable CSR prefix and optional input status for one product."""

from dataclasses import dataclass
from typing import Optional, Union

from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedKernelExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.matrix import MatrixNdarray, VectorNdarray
from taichi_forge.linalg._device_csr_matvec import prepare_csr_matvec


@dataclass(frozen=True)
class DeviceCSRMatvecNode(NativeGraphNode, FrozenNativeRecipeSource):
    row_offsets: ScalarNdarray
    column_indices: ScalarNdarray
    values: Union[ScalarNdarray, MatrixNdarray]
    x: Union[ScalarNdarray, VectorNdarray]
    out: Union[ScalarNdarray, VectorNdarray]
    status: ScalarNdarray
    extent: DeviceExtent
    upstream_status: Optional[ScalarNdarray]
    transpose: bool
    blocked: bool = False
    rhs: Optional[VectorNdarray] = None
    alpha: float = 1.0
    beta: float = 0.0

    def materialize(self):
        return self.compile()

    def compile(self):
        kernel, arrays = prepare_csr_matvec(
            self.row_offsets,
            self.column_indices,
            self.values,
            self.x,
            self.out,
            self.status,
            self.extent,
            self.upstream_status,
            transpose=self.transpose,
            blocked=self.blocked,
            rhs=self.rhs,
            alpha=self.alpha,
            beta=self.beta,
            bind_weights=True,
        )
        layout = "bsr" if self.blocked else "csr"
        return _CSRProduct(
            self,
            arrays,
            kernel,
            read_only=("row_offsets", "column_indices", "values", "x", "state", "upstream_status", "rhs"),
            read_write=("out",) if self.beta != 0 else (),
            resource_prefix=f"fixed_device_{layout}_",
            reason=f"retained_device_{layout}_matvec",
        )


class _CSRProduct(RetainedKernelExecutable):
    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        s = self._source
        layout = f"bsr-matvec:v1:{s.values.n}x{s.values.m}" if s.blocked else "csr-matvec:v1"
        if s.rhs is not None:
            layout += ":residual"
        elif s.alpha != 1 or s.beta != 0:
            layout += f":affine:{float(s.alpha).hex()}:{float(s.beta).hex()}"
        return (
            f"device-{layout}:{self._backend}:{s.values.dtype}:i32:{s.extent.capacity}:"
            f"{s.x.shape[0]}:{s.out.shape[0]}:{int(s.transpose)}:{int(s.upstream_status is not None)}"
        )

    @property
    def debug_info(self):
        s = self._source
        layout = "bsr" if s.blocked else "csr"
        info = dict(
            kind=f"device_{layout}_transpose_matvec" if s.transpose else f"device_{layout}_matvec",
            dtype=str(s.values.dtype),
            capacity=s.extent.capacity,
            rows=s.row_offsets.shape[0] - 1,
            cols=s.out.shape[0] if s.transpose else s.x.shape[0],
            chained=s.upstream_status is not None,
        )
        if s.blocked:
            info["block_shape"] = (s.values.n, s.values.m)
        if s.rhs is not None:
            info["kind"] = "device_bsr_residual"
        elif s.alpha != 1 or s.beta != 0:
            info.update(alpha=float(s.alpha), beta=float(s.beta))
        return info
