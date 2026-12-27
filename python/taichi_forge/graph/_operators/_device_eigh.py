"""Retained symmetric eigensystems and interval projections."""

from dataclasses import dataclass

from taichi_forge.graph._native import NativeGraphNode
from taichi_forge.graph._operators._retained_kernel import RetainedKernelExecutable
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.linalg._device_eigh import prepare_eigh, prepare_modal_project


@dataclass(frozen=True)
class DeviceEighNode(NativeGraphNode, FrozenNativeRecipeSource):
    a: ScalarNdarray
    values: ScalarNdarray
    vectors: ScalarNdarray
    dual: ScalarNdarray
    status: ScalarNdarray
    metric_factor: object
    metric_status: object
    max_sweeps: int

    def materialize(self):
        return self.compile()

    def compile(self):
        kernel, arrays = prepare_eigh(
            self.a, self.values, self.vectors, self.dual, self.status,
            self.metric_factor, self.metric_status, self.max_sweeps,
        )
        weighted = self.metric_factor is not None
        reads = ("a", "factor", "factor_status") if weighted else ("a",)
        return _Modes(self, arrays, kernel, "generalized" if weighted else "standard", reads, self.max_sweeps)


@dataclass(frozen=True)
class DeviceModalProjectNode(NativeGraphNode, FrozenNativeRecipeSource):
    values: ScalarNdarray
    vectors: ScalarNdarray
    dual: ScalarNdarray
    eig_status: ScalarNdarray
    rhs: ScalarNdarray
    out: ScalarNdarray
    status: ScalarNdarray
    lower: object
    upper: object

    def materialize(self):
        return self.compile()

    def compile(self):
        kernel, arrays, bounds = prepare_modal_project(
            self.values, self.vectors, self.dual, self.eig_status, self.rhs, self.out, self.status,
            self.lower, self.upper,
        )
        reads = ("values", "vectors", "dual", "factor_status", "rhs")
        return _Modes(self, arrays, kernel, "project", reads, bounds)


class _Modes(RetainedKernelExecutable):
    def __init__(self, source, arrays, kernel, stage, reads, parameter):
        self._stage = stage
        self._parameter = parameter
        super().__init__(
            source, arrays, kernel, read_only=reads, resource_prefix="fixed_device_eigh_",
            reason=f"retained_device_eigh_{stage}",
        )

    def _export_aot(self, context):
        self._export_retained_kernel(context)

    @property
    def graph_physical_plan_id(self):
        shapes = tuple(buf.shape for buf in self._arrays.values())
        return f"device-eigh:v1:{self._stage}:{self._backend}:{self._source.vectors.dtype}:{shapes}:{self._parameter}"

    @property
    def debug_info(self):
        return dict(
            kind=f"device_eigh_{self._stage}", dtype=str(self._source.vectors.dtype),
            shapes={key: buf.shape for key, buf in self._arrays.items()},
            **({"bounds_bits": self._parameter} if self._stage == "project" else {"max_sweeps": self._parameter}),
        )
