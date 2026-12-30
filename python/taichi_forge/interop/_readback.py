"""Completion-scoped snapshots of compact Vulkan ndarrays."""

import math
import threading

import numpy as np

from taichi_forge._lib import core
from taichi_forge.lang import impl
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.matrix import MatrixNdarray, VectorNdarray
from taichi_forge.lang.util import to_numpy_type
from taichi_forge.types.primitive_types import u8


def capabilities():
    return {
        "available": impl.current_cfg().arch == core.Arch.vulkan
        and hasattr(impl.get_runtime().prog, "_submit_vulkan_readback"),
        "completion": "queue_prefix",
    }


class ReadbackTicket:
    """A queue-prefix completion. wait() returns NumPy arrays in input order."""

    def __init__(self, staging, completion, layouts):
        self._staging = staging
        self._completion = completion
        self._layouts = layouts
        self._result = None
        self._lock = threading.Lock()

    def done(self):
        return self._result is not None or self._completion.done()

    def wait(self):
        with self._lock:
            if self._result is not None:
                return self._result
            runtime = impl.get_runtime()
            with runtime._graph_execution_runtime_lock:
                if self._staging.arr is None or self._staging._runtime_prog is not runtime.prog:
                    raise RuntimeError("Cannot materialize a readback after its Vulkan runtime was reset")
                self._completion.wait()
                host = np.empty(self._staging.shape, dtype=np.uint8)
                runtime.prog._copy_host_readable_graph_observations_to_host([self._staging.arr], [host])
                self._result = tuple(
                    np.ndarray(shape, dtype=dtype, buffer=host, offset=offset)
                    for shape, dtype, offset in self._layouts
                )
                self._staging = None
                return self._result


def readback_batch(sources):
    """Enqueue one packed Vulkan snapshot. Consume its host arrays with ticket.wait()."""
    runtime = impl.get_runtime()
    with runtime._graph_execution_runtime_lock:
        if runtime.prog is None or impl.current_cfg().arch != core.Arch.vulkan:
            raise RuntimeError("readback_batch requires a Vulkan Program")
        sources = tuple(sources)
        layouts, size = _layout(sources, runtime.prog)
        staging = ScalarNdarray._graph_observation_storage(u8, (size,))
        completion = runtime.prog._submit_vulkan_readback([source.arr for source in sources], staging.arr)
        return ReadbackTicket(staging, completion, layouts)


def _layout(sources, program, row_counts=None):
    layouts = []
    size = 0
    for position, source in enumerate(sources):
        if not isinstance(source, (ScalarNdarray, VectorNdarray, MatrixNdarray)):
            raise TypeError("readback_batch requires compact scalar, vector or matrix ndarrays")
        if source.arr is None or source._runtime_prog is not program:
            raise ValueError("Readback source belongs to a retired or different Program")
        shape = tuple(source.shape) + tuple(source.element_shape)
        if row_counts and position in row_counts:
            shape = (row_counts[position], *source.element_shape)
        dtype = np.dtype(to_numpy_type(source.dtype))
        layouts.append((shape, dtype, size))
        size += math.prod(shape) * dtype.itemsize
    if not 0 < size <= 0x7fffffff:
        raise ValueError("Packed readback size must be between 1 and 2147483647 bytes")
    return layouts, size
