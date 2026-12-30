"""Segment layouts, offset checks and segmented scan and reduction."""

import numpy as np
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active, reject_unsupported_automatic_ad
from taichi_forge.algorithms._planning._primitive_capabilities import supported_primitive_methods
from taichi_forge._kernels import (
    ext_arr_to_tensor,
    segmented_layout_finalize_device_counts,
    segmented_layout_prepare_device_counts,
    tensor_to_ext_arr,
)
from taichi_forge.lang.impl import current_cfg, get_runtime, ndarray as ti_ndarray
from taichi_forge.lang._ndarray import Ndarray, ScalarNdarray
from taichi_forge.lang.field import ScalarField
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.algorithms._operations._scan_executor import PrefixSumExecutor
from taichi_forge.lang.misc import arm64, cuda, vulkan, x64
from taichi_forge.types.primitive_types import f32, f64, i32
from taichi_forge.algorithms._planning._diagnostics import _warn_cuda_toolkit_reference_method
from ._differentiable import experimental_grouped_reduce, experimental_transform
from ._grouped_reduce import GroupedReduceWorkspace, _grouped_reduce_value_type
from taichi_forge.algorithms._planning import _providers
from taichi_forge.algorithms._planning._providers import _call_optional_prog_method, _current_program, _prog_available, _prog_has, _prog_method
from ._transform import TransformWorkspace
from taichi_forge.algorithms._planning._views import (
    _SCAN_VALUE_DTYPES,
    _dense_field_view,
    _dtype_nbytes,
    _is_1d,
    _is_matrix_field,
    _is_opaque_raw_payload,
    _is_struct_scalar_member_view,
    _is_struct_tensor_member_view,
    _primitive_view,
    _primitive_view_descriptor_key,
)
from taichi_forge.algorithms._planning._workspaces import _get_default_workspace

_SUPPORTED_SEGMENTED_REDUCE_METHODS = supported_primitive_methods(
    "segmented_reduce"
)

_SUPPORTED_SEGMENTED_SCAN_METHODS = supported_primitive_methods("segmented_scan")

_SEGMENTED_SCAN_CUDA_GLOBAL_MIN_ITEMS = 1 << 16

_SEGMENTED_SCAN_CUDA_GLOBAL_MIN_SEGMENT_LENGTH = 1 << 12


def _segmented_host_integer_array(source, name):
    if isinstance(source, np.ndarray):
        host = np.asarray(source)
    elif hasattr(source, "to_numpy"):
        host = np.asarray(source.to_numpy())
    else:
        host = np.asarray(source)
    if host.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")
    if host.dtype.kind not in ("i", "u"):
        raise TypeError(f"{name} must contain integer values.")
    if host.size > 0 and not np.can_cast(host.dtype, np.int32, casting="safe"):
        if host.dtype.kind == "u":
            if np.any(host > np.iinfo(np.int32).max):
                raise ValueError(f"{name} values must fit in ti.i32.")
        elif np.any(host < np.iinfo(np.int32).min) or np.any(
            host > np.iinfo(np.int32).max
        ):
            raise ValueError(f"{name} values must fit in ti.i32.")
    return np.asarray(host, dtype=np.int32)


def _segment_ids_from_offsets(offsets, capacity):
    # Include inactive capacity in the same expansion. Repeated offsets
    # contribute zero copies and the final run always has the padding ID.
    lengths = np.empty(len(offsets), dtype=np.intp)
    np.subtract(offsets[1:], offsets[:-1], out=lengths[:-1])
    lengths[-1] = capacity - int(offsets[-1])
    segments = np.arange(len(offsets), dtype=np.int32)
    segments[-1] = -1
    return np.repeat(segments, lengths)


class SegmentedLayout:
    """Immutable, host-validated segment topology normalized onto the device.

    Construction intentionally synchronizes when the source is a Taichi
    array/field. Reusing the resulting layout keeps segmented operations and
    Graph replay device-resident.
    """

    def __init__(
        self,
        *,
        encoding,
        offsets_host,
        segment_ids_host,
        num_items,
        capacity,
        _owned_offsets=None,
    ):
        self._encoding = str(encoding)
        self._num_items = int(num_items)
        self._capacity = int(capacity)
        self._num_segments = int(offsets_host.size - 1)
        self._max_segment_length = int(
            np.max(np.diff(offsets_host), initial=0)
        )
        # Graph fingerprints and AOT share this immutable snapshot. Keep its
        # packed representation even if the caller supplied a mutable array.
        self._offsets_host = np.frombuffer(np.asarray(offsets_host, dtype=np.int32).tobytes(), dtype=np.int32)
        self._offsets = _owned_offsets
        if self._offsets is None:
            self._offsets = ScalarNdarray._private_scratch_storage(i32, (self._num_segments + 1,))
            self._offsets.from_numpy(np.asarray(offsets_host, dtype=np.int32))
        self._segment_ids = ScalarNdarray._private_scratch_storage(i32, (self._capacity,))
        self._segment_ids.from_numpy(
            np.asarray(segment_ids_host, dtype=np.int32)
        )
        self._topology_bytes = (self._num_segments + 1 + self._capacity) * 4
        self._runtime_prog = get_runtime().prog
        self._device_generation_stats = None

    @classmethod
    def _from_device_counts(
        cls,
        counts,
        *,
        num_items,
        max_segment_length,
        capacity=None,
    ):
        """Build an exact layout from device-resident per-segment counts.

        This private construction path performs count validation, an inclusive
        device scan, and deterministic segment-ID fill. Only three i32 control
        values are copied to the host before publication; topology payloads
        remain device-resident.
        """

        role = "SegmentedLayout._from_device_counts counts"
        if not isinstance(counts, ScalarNdarray):
            raise TaichiRuntimeError(
                f"{role} must be a scalar Taichi ndarray on the current "
                "runtime; no NumPy or host fallback was performed."
            )
        runtime = get_runtime()
        prog = runtime.prog
        if counts.arr is None or counts._runtime_prog is not prog:
            raise TaichiRuntimeError(
                f"{role} cannot be used after its Taichi runtime has been "
                "reset."
            )
        if counts.dtype != i32 or len(counts.shape) != 1:
            raise TaichiRuntimeError(
                f"{role} must be a one-dimensional ti.i32 ndarray."
            )
        num_segments = int(counts.shape[0])
        if num_segments <= 0:
            raise ValueError("device counts must contain at least one segment.")

        def normalize_integer(value, name):
            if isinstance(value, bool) or not isinstance(
                value, (int, np.integer)
            ):
                raise TypeError(f"{name} must be a Python integer.")
            return int(value)

        num_items = normalize_integer(num_items, "num_items")
        max_segment_length = normalize_integer(
            max_segment_length, "max_segment_length"
        )
        if num_items < 0 or num_items > 0x7FFFFFFF:
            raise ValueError("num_items must satisfy 0 <= value <= 2^31-1.")
        if max_segment_length < 0 or max_segment_length > 0x7FFFFFFF:
            raise ValueError(
                "max_segment_length must satisfy 0 <= value <= 2^31-1."
            )
        if num_segments * max_segment_length > 0x7FFFFFFF:
            raise ValueError(
                "num_segments * max_segment_length must fit in ti.i32 so "
                "device prefix sums cannot overflow."
            )
        if capacity is None:
            capacity = max(1, num_items)
        capacity = normalize_integer(capacity, "capacity")
        if capacity <= 0 or capacity > 0x7FFFFFFF:
            raise ValueError("capacity must satisfy 1 <= capacity <= 2^31-1.")
        if num_items > capacity:
            raise ValueError("num_items must not exceed fixed layout capacity.")

        arch = current_cfg().arch
        if arch == cuda:
            scan_available = "cuda_device_scan_available"
        elif arch == vulkan:
            scan_available = "vulkan_scan_available"
        elif arch in (x64, arm64):
            scan_available = "cpu_scan_available"
        else:
            raise TaichiRuntimeError(
                "SegmentedLayout._from_device_counts supports only "
                "CPU/CUDA/Vulkan native scan providers."
            )
        if not _prog_available(prog, scan_available):
            raise TaichiRuntimeError(
                "SegmentedLayout._from_device_counts requires the current "
                "backend native scan provider."
            )

        offsets = ti_ndarray(i32, shape=num_segments + 1)
        segment_ids = ScalarNdarray._private_scratch_storage(i32, (capacity,))
        control = ti_ndarray(i32, shape=3)
        segment_ids.fill(-1)
        segmented_layout_prepare_device_counts(
            counts,
            offsets,
            control,
            num_segments,
            max_segment_length,
        )
        PrefixSumExecutor(num_segments + 1).run(offsets)
        segmented_layout_finalize_device_counts(
            offsets,
            segment_ids,
            control,
            num_segments,
            capacity,
            num_items,
        )
        control_host = control.to_numpy()
        status = int(control_host[0])
        observed_items = int(control_host[1])
        actual_max_segment_length = int(control_host[2])
        if status & 1:
            raise TaichiRuntimeError(
                "device counts must satisfy 0 <= count <= "
                f"max_segment_length ({max_segment_length}); no layout was "
                "published."
            )
        if status & 2:
            raise TaichiRuntimeError(
                "device counts summed to "
                f"{observed_items}, expected exact num_items={num_items}; "
                "no layout was published."
            )

        shared_scan_workspace_bytes = None
        detailed_stats = getattr(
            prog, "_primitive_workspace_detailed_stats", None
        )
        if detailed_stats is not None:
            workspace_snapshot = detailed_stats()
            shared_scan_workspace_bytes = sum(
                int(group["reserved_bytes"])
                for group in workspace_snapshot["groups"]
                if group["family"] == "scan"
            )

        self = cls.__new__(cls)
        self._encoding = "device_counts"
        self._num_items = num_items
        self._capacity = capacity
        self._num_segments = num_segments
        self._max_segment_length = actual_max_segment_length
        self._offsets_host = None
        self._offsets = offsets
        self._segment_ids = segment_ids
        self._topology_bytes = (num_segments + 1 + capacity) * 4
        self._runtime_prog = prog
        self._device_generation_stats = {
            "schema_version": 1,
            "generation": {
                "encoding": "device_counts",
                "num_segments": num_segments,
                "num_items": num_items,
                "capacity": capacity,
                "max_segment_length": actual_max_segment_length,
            },
            "resources": {
                "borrowed_counts_bytes": num_segments * 4,
                "owned_offsets_bytes": (num_segments + 1) * 4,
                "owned_segment_ids_bytes": capacity * 4,
                "owned_topology_bytes": self._topology_bytes,
                "construction_control_bytes": 12,
                "construction_explicit_array_peak_bytes_excluding_shared_workspace": (
                    self._topology_bytes + 12
                ),
                "device_to_host_control_bytes": 12,
                "device_to_host_payload_bytes": 0,
                "device_kernel_published_topology_bytes": self._topology_bytes,
                "shared_scan_workspace_bytes_at_publish": (
                    shared_scan_workspace_bytes
                ),
            },
            "contract": {
                "counts_ownership": "borrowed_during_build",
                "counts_retained_after_build": False,
                "topology_ownership": "layout_generation",
                "construction_sync_count": 1,
                "payload_device_to_host": False,
                "failure_publishes_partial_layout": False,
                "row_local_order": "caller_fill_order",
                "shared_scan_workspace_ownership_scope": (
                    "program_scan_arena"
                ),
                "shared_scan_workspace_in_explicit_capacity": False,
                "explicit_array_bytes_are_logical_payload": True,
                "runtime_allocator_overhead_reported": False,
                "total_owned_bytes_reported": False,
            },
        }
        return self

    def _require_current_runtime(self):
        if (
            self._runtime_prog is not get_runtime().prog
            or self._offsets.arr is None
            or self._segment_ids.arr is None
        ):
            raise TaichiRuntimeError(
                "SegmentedLayout cannot be used after its Taichi runtime has "
                "been reset."
            )

    def _debug_device_generation_stats(self):
        self._require_current_runtime()
        if self._device_generation_stats is None:
            return None
        return {
            key: dict(value) if isinstance(value, dict) else value
            for key, value in self._device_generation_stats.items()
        }

    @classmethod
    def from_offsets(cls, offsets, *, capacity=None):
        """Build a layout from CSR-style offsets.

        Offsets must start at zero, be nondecreasing, and contain at least two
        entries. The final offset is the active item count. Empty segments are
        represented by repeated offsets.
        """

        owned_offsets = None
        if (
            type(offsets) is ScalarNdarray
            and offsets.dtype == i32
            and len(offsets.shape) == 1
            and offsets.shape[0] >= 2
            and offsets._runtime_prog is get_runtime().prog
            and current_cfg().arch in (cuda, vulkan)
        ):
            # Validate the same immutable allocation the layout will use, even
            # when the caller immediately overwrites its source after publication.
            owned_offsets = ScalarNdarray._private_scratch_storage(i32, offsets.shape)
            owned_offsets.copy_from(offsets)
            offsets_host = owned_offsets.to_numpy()
        else:
            offsets_host = _segmented_host_integer_array(offsets, "offsets")
        if offsets_host.size < 2:
            raise ValueError("offsets must contain at least [0, end].")
        if int(offsets_host[0]) != 0:
            raise ValueError("offsets must start at zero.")
        if np.any(offsets_host[1:] < offsets_host[:-1]):
            raise ValueError("offsets must be nondecreasing.")
        num_items = int(offsets_host[-1])
        if capacity is None:
            capacity = max(1, num_items)
        if isinstance(capacity, bool) or not isinstance(
            capacity, (int, np.integer)
        ):
            raise TypeError("capacity must be a Python integer or None.")
        capacity = int(capacity)
        if capacity <= 0 or capacity > 0x7FFFFFFF:
            raise ValueError("capacity must satisfy 1 <= capacity <= 2^31-1.")
        if num_items > capacity:
            raise ValueError(
                "offsets final value must not exceed fixed layout capacity."
            )
        return cls(
            encoding="offsets",
            offsets_host=offsets_host,
            segment_ids_host=_segment_ids_from_offsets(offsets_host, capacity),
            num_items=num_items,
            capacity=capacity,
            _owned_offsets=owned_offsets,
        )

    @classmethod
    def from_segment_ids(
        cls,
        segment_ids,
        num_segments,
        *,
        size=None,
        capacity=None,
    ):
        """Build a layout from nondecreasing, zero-based segment IDs.

        Missing IDs represent empty segments. The optional `size` selects an
        active prefix; remaining fixed-capacity entries are normalized to -1.
        """

        if isinstance(num_segments, bool) or not isinstance(
            num_segments, (int, np.integer)
        ):
            raise TypeError("num_segments must be a Python integer.")
        num_segments = int(num_segments)
        if num_segments <= 0 or num_segments > 0x7FFFFFFF:
            raise ValueError("num_segments must satisfy 1 <= value <= 2^31-1.")
        source = _segmented_host_integer_array(segment_ids, "segment_ids")
        source_size = int(source.size)
        if size is None:
            size = source_size
        if isinstance(size, bool) or not isinstance(size, (int, np.integer)):
            raise TypeError("size must be a Python integer or None.")
        size = int(size)
        if size < 0 or size > source_size:
            raise ValueError("size must satisfy 0 <= size <= segment_ids length.")
        active = source[:size]
        if active.size > 0:
            if np.any(active < 0) or np.any(active >= num_segments):
                raise ValueError(
                    "active segment_ids must be in [0, num_segments)."
                )
            if np.any(active[1:] < active[:-1]):
                raise ValueError("active segment_ids must be nondecreasing.")
        if capacity is None:
            capacity = max(1, source_size)
        if isinstance(capacity, bool) or not isinstance(
            capacity, (int, np.integer)
        ):
            raise TypeError("capacity must be a Python integer or None.")
        capacity = int(capacity)
        if capacity <= 0 or capacity > 0x7FFFFFFF:
            raise ValueError("capacity must satisfy 1 <= capacity <= 2^31-1.")
        if size > capacity:
            raise ValueError("active segment_ids size must not exceed capacity.")
        ids_host = np.full(capacity, -1, dtype=np.int32)
        ids_host[:size] = active
        counts = np.bincount(active, minlength=num_segments).astype(
            np.int64, copy=False
        )
        offsets_host = np.empty(num_segments + 1, dtype=np.int32)
        offsets_host[0] = 0
        offsets_host[1:] = np.cumsum(counts, dtype=np.int64).astype(np.int32)
        return cls(
            encoding="segment_ids",
            offsets_host=offsets_host,
            segment_ids_host=ids_host,
            num_items=size,
            capacity=capacity,
        )

    @property
    def encoding(self):
        return self._encoding

    @property
    def num_items(self):
        return self._num_items

    @property
    def capacity(self):
        return self._capacity

    @property
    def num_segments(self):
        return self._num_segments

    @property
    def max_segment_length(self):
        return self._max_segment_length

    @property
    def topology_bytes(self):
        return self._topology_bytes


class SegmentedWorkspace:
    """Reusable child workspaces for segmented scan and reduce."""

    def __init__(self, max_items=None, max_segments=None):
        self.max_items = max_items
        self.max_segments = max_segments
        self.workspace_bytes_current = 0
        self.workspace_bytes_peak = 0
        self._buffers = {}
        self._buffer_bytes = 0
        self._scan_executors = {}
        self._grouped_reduce_workspace = None
        self._transform_workspace = None
        self._last_scan_method = None
        self._definitions = {}

    @property
    def last_scan_method(self):
        """Return the concrete method selected by the latest scan call."""

        return self._last_scan_method

    def check_layout(self, layout):
        if not isinstance(layout, SegmentedLayout):
            raise TypeError("layout must be a SegmentedLayout instance.")
        layout._require_current_runtime()
        if self.max_items is not None and layout.capacity > self.max_items:
            raise ValueError(
                f"Layout capacity {layout.capacity} exceeds "
                f"max_items={self.max_items}."
            )
        if (
            self.max_segments is not None
            and layout.num_segments > self.max_segments
        ):
            raise ValueError(
                f"Layout segment count {layout.num_segments} exceeds "
                f"max_segments={self.max_segments}."
            )

    def _definition(self, kind, dtype, layout, method, ndarray_mode, *, inclusive=True, in_place=False):
        from ._segmented_definition import SegmentedDefinition

        # Selection remains request-specific; a shared workspace's latest call
        # does not determine another layout's route. Definitions hold no owner
        # or topology bytes and are reusable across equivalent layout facts.
        selected = (
            _select_segmented_scan_method(dtype, layout, method)
            if kind == "scan"
            else _select_segmented_reduce_method(dtype, method, ndarray_mode)
        )
        key = (kind, dtype, selected, ndarray_mode, layout.capacity, layout.num_segments, bool(inclusive), in_place)
        definition = self._definitions.get(key)
        if definition is None:
            definition = SegmentedDefinition(*key)
            self._definitions[key] = definition
        return definition

    def _get_grouped_reduce_workspace(self, layout):
        if self._grouped_reduce_workspace is None:
            self._grouped_reduce_workspace = GroupedReduceWorkspace(
                max_items=self.max_items,
                max_groups=self.max_segments,
            )
        self._grouped_reduce_workspace.check_shape(
            layout.capacity, layout.num_segments
        )
        return self._grouped_reduce_workspace

    def _get_transform_workspace(self, layout):
        if self._transform_workspace is None:
            self._transform_workspace = TransformWorkspace(
                max_items=self.max_items
            )
        self._transform_workspace.check_shape(layout.capacity)
        return self._transform_workspace

    def _get_scan_executor(self, layout):
        executor = self._scan_executors.get(layout.capacity)
        if executor is None:
            executor = PrefixSumExecutor(layout.capacity)
            self._scan_executors[layout.capacity] = executor
        return executor

    def _get_base_buffer(self, dtype, layout):
        return self._private_buffer("segment_bases", dtype, layout.num_segments)

    def _shifted_scan_storage(self, values, output, layout):
        if isinstance(values, ScalarField) and (values.snode.ptr.offset or output.snode.ptr.offset):
            # Native ndarray scans index from zero. Stage in logical Field order
            # and keep the same scratch resident across direct calls or replays.
            return self._private_buffer("global_scan", values.dtype, layout.capacity)
        return None

    def _private_buffer(self, role, dtype, count):
        key = (role, dtype, count)
        buffer = self._buffers.get(key)
        if buffer is None:
            buffer = ScalarNdarray._private_scratch_storage(dtype, (count,))
            self._buffers[key] = buffer
            self._buffer_bytes += count * _dtype_nbytes(dtype)
        return buffer

    def _scan_provider_workspace_bytes(self):
        prog = get_runtime().prog
        if prog is None:
            return 0
        arch = current_cfg().arch
        if arch == cuda:
            name = "cuda_device_scan_workspace_bytes"
        elif arch == vulkan:
            name = "vulkan_scan_workspace_bytes"
        elif arch in (x64, arm64):
            name = "cpu_scan_workspace_bytes"
        else:
            return 0
        if not _prog_has(prog, name):
            return 0
        return int(_prog_method(prog, name)())

    def _update_usage(self, *, include_scan_provider=False):
        grouped_current = (
            0
            if self._grouped_reduce_workspace is None
            else int(self._grouped_reduce_workspace.workspace_bytes_current)
        )
        grouped_peak = (
            0
            if self._grouped_reduce_workspace is None
            else int(self._grouped_reduce_workspace.workspace_bytes_peak)
        )
        transform_current = (
            0
            if self._transform_workspace is None
            else int(self._transform_workspace.workspace_bytes_current)
        )
        transform_peak = (
            0
            if self._transform_workspace is None
            else int(self._transform_workspace.workspace_bytes_peak)
        )
        field_scan_bytes = sum(
            executor.workspace_length * 4
            for executor in self._scan_executors.values()
            if executor.large_arr is not None
        )
        self.workspace_bytes_current = (
            self._buffer_bytes
            + grouped_current
            + transform_current
            + field_scan_bytes
        )
        provider_peak = (
            self._scan_provider_workspace_bytes()
            if include_scan_provider
            else 0
        )
        self.workspace_bytes_peak = max(
            self.workspace_bytes_peak,
            self._buffer_bytes
            + grouped_peak
            + transform_peak
            + field_scan_bytes
            + provider_peak,
            self.workspace_bytes_current,
        )

    def clear(self):
        if self._grouped_reduce_workspace is not None:
            self._grouped_reduce_workspace.clear()
        if self._transform_workspace is not None:
            self._transform_workspace.clear()
        prog = get_runtime().prog
        if prog is not None and current_cfg().arch == cuda:
            _call_optional_prog_method(prog, "cuda_device_scan_clear_workspace")
        self._buffers.clear()
        self._scan_executors.clear()
        self._grouped_reduce_workspace = None
        self._transform_workspace = None
        self._buffer_bytes = 0
        self.workspace_bytes_current = 0
        self.workspace_bytes_peak = 0
        self._last_scan_method = None
        self._definitions.clear()


def _check_segmented_request(
    op_name,
    values,
    layout,
    output,
    *,
    method,
    workspace,
    scan,
):
    supported_methods = (
        _SUPPORTED_SEGMENTED_SCAN_METHODS
        if scan
        else _SUPPORTED_SEGMENTED_REDUCE_METHODS
    )
    if method not in supported_methods:
        raise NotImplementedError(f"{op_name} method '{method}' is not implemented.")
    if not isinstance(layout, SegmentedLayout):
        raise TypeError(f"{op_name} layout must be a SegmentedLayout instance.")
    layout._require_current_runtime()
    if workspace is not None and not isinstance(workspace, SegmentedWorkspace):
        raise TypeError(
            f"{op_name} workspace must be a SegmentedWorkspace instance or None."
        )
    if workspace is not None:
        workspace.check_layout(layout)
    if _is_matrix_field(values) or _is_matrix_field(output):
        raise NotImplementedError(
            f"{op_name} scalar values/output are required in the first release."
        )
    if (
        _is_struct_scalar_member_view(values)
        or _is_struct_scalar_member_view(output)
        or _is_struct_tensor_member_view(values)
        or _is_struct_tensor_member_view(output)
        or _is_opaque_raw_payload(values)
        or _is_opaque_raw_payload(output)
    ):
        raise NotImplementedError(
            f"{op_name} StructNdarray member/raw payloads are not supported "
            "in the first release."
        )
    if not (_is_1d(values) and _is_1d(output)):
        raise ValueError(f"{op_name} expects 1D values and output.")
    if values.dtype not in _SCAN_VALUE_DTYPES or output.dtype != values.dtype:
        raise TypeError(
            f"{op_name} expects matching ti.i32/u32/i64/u64/f32/f64 values "
            "and output."
        )
    if int(values.shape[0]) != layout.capacity:
        raise ValueError(
            f"{op_name} values length must equal layout capacity "
            f"{layout.capacity}."
        )
    expected_output = layout.capacity if scan else layout.num_segments
    if int(output.shape[0]) != expected_output:
        role = "layout capacity" if scan else "layout segment count"
        raise ValueError(f"{op_name} output length must equal {role}.")
    views = []
    for operand in (values, output):
        # The Field kernels apply the logical index origin themselves. A
        # shifted Field need not qualify for a zero-origin raw array binding.
        if isinstance(operand, ScalarField) and operand.snode.ptr.offset:
            view = _dense_field_view(operand)
        else:
            view = _primitive_view(operand)
        if view is None:
            raise TypeError(f"{op_name} values/output must be plain ti.ndarray or root dense scalar ti.field.")
        views.append(view)
    ndarray_mode = isinstance(values, Ndarray) or isinstance(output, Ndarray)
    if ndarray_mode and not all(view.is_plain_ndarray for view in views):
        raise TypeError(f"{op_name} ndarray mode requires plain ti.ndarray values/output.")
    if not ndarray_mode and not all(view.is_dense_field for view in views):
        raise TypeError(f"{op_name} field mode requires root dense scalar fields.")
    in_place = _primitive_view_descriptor_key(views[0]) == _primitive_view_descriptor_key(views[1])
    if not scan and in_place:
        raise ValueError(f"{op_name} values/output must not alias.")
    return ndarray_mode, in_place


def _segmented_default_workspace(kind, values, layout, output, semantic_key):
    return _get_default_workspace(
        "segmented",
        (values, layout, output),
        (kind, *semantic_key, layout.capacity, layout.num_segments),
        lambda: SegmentedWorkspace(
            max_items=layout.capacity,
            max_segments=layout.num_segments,
        ),
    )


def _select_segmented_reduce_method(dtype, method, ndarray_mode):
    if not ndarray_mode or method == "serial":
        return "serial"
    if current_cfg().arch != vulkan:
        return "grouped"

    # The provider also covers storage-buffer CAS. A raw float-atomic
    # extension flag would incorrectly disable that path.
    prog = _current_program()
    value_type = _grouped_reduce_value_type(dtype)
    if _prog_available(prog, "vulkan_grouped_reduce_available") and _providers._prog_value_available(
        prog, "vulkan_grouped_reduce_atomic_value_type_available", value_type
    ):
        return "grouped"
    if method == "grouped" or is_tape_active():
        raise RuntimeError(
            f"segmented_reduce() Vulkan grouped ti.ndarray sum requires "
            f"atomic support for ti.{dtype}. Use method='serial' outside Tape; "
            "reverse AD requires a supported grouped provider."
        )
    return "serial"


def segmented_reduce(
    values,
    layout,
    output,
    *,
    op="sum",
    indices=None,
    method="auto",
    workspace=None,
):
    """Reduce fixed-capacity values over one immutable segment layout.

    For min/max on scalar ndarrays, use auto or serial. Optionally supply
    a disjoint i32 indices array to select the first original input index
    per segment. Empty and all-NaN segments have index -1.
    For sum, `method="grouped"` reuses native grouped-reduce providers for ndarrays.
    `method="serial"` reduces each segment in stable left-to-right order.
    Auto selects serial for dense fields and for Vulkan ndarrays without
    grouped atomic support for their dtype. Segments still run in parallel
    on the selected device. Reverse AD requires the grouped path.
    """

    _warn_cuda_toolkit_reference_method(method)
    if op not in ("sum", "min", "max") or (indices is not None and op == "sum"):
        raise ValueError("Segmented reduction supports sum, min and max. Indices require min or max.")
    if is_fwd_mode_active():
        raise RuntimeError(
            "segmented_reduce() does not support ti.ad.FwdMode()."
        )
    ndarray_mode, _in_place = _check_segmented_request(
        "segmented_reduce()",
        values,
        layout,
        output,
        method=method,
        workspace=workspace,
        scan=False,
    )
    if op != "sum":
        from taichi_forge.graph._operators._arg_reduction import check_extrema
        from taichi_forge.graph._operators._segmented_reduce_kernels import reduction_kernel

        if method == "grouped":
            raise ValueError("Grouped segmented reduction requires sum")
        check_extrema(values, output, indices, op, layout=layout)
        indexed = indices is not None
        if workspace is None:
            workspace = _segmented_default_workspace("reduce", values, layout, output, (op, method, indexed))
        fold = reduction_kernel(values.dtype, layout.num_segments, op=op, indexed=indexed)
        if indexed:
            fold(values, layout._offsets, output, indices)
        else:
            fold(values, layout._offsets, output)
        workspace._update_usage()
        return workspace
    if method == "grouped" and not ndarray_mode:
        raise RuntimeError(
            "segmented_reduce() method='grouped' requires plain "
            "ti.ndarray values/output."
        )
    if (method == "serial" or not ndarray_mode) and is_tape_active():
        raise RuntimeError(
            "segmented_reduce() reverse AD requires the ndarray "
            "grouped path; serial/dense-field mode is not differentiable."
        )
    if workspace is None:
        workspace = _segmented_default_workspace(
            "reduce", values, layout, output, (op, method)
        )
    workspace.check_layout(layout)
    definition = workspace._definition("reduce", values.dtype, layout, method, ndarray_mode)
    if definition.method == "grouped":
        grouped_workspace = workspace._get_grouped_reduce_workspace(layout)
        experimental_grouped_reduce(
            layout._segment_ids,
            values,
            output,
            op=op,
            method="auto",
            workspace=grouped_workspace,
        )
    else:
        definition.serial_kernel(values, layout._offsets, output, definition.num_segments)
    workspace._update_usage()
    return workspace


def _select_segmented_scan_method(dtype, layout, method):
    # Selection belongs to the request, not to a workspace's most recent call.
    if method == "auto":
        if (
            dtype not in (f32, f64)
            and current_cfg().arch == cuda
            and layout.num_items >= _SEGMENTED_SCAN_CUDA_GLOBAL_MIN_ITEMS
            and layout.max_segment_length >= _SEGMENTED_SCAN_CUDA_GLOBAL_MIN_SEGMENT_LENGTH
        ):
            return "global_scan"
        return "serial"
    if method == "global_scan" and dtype in (f32, f64):
        raise ValueError(
            "segmented_scan() global_scan is integer-only; use "
            "method='serial' for numerically stable floating-point segments."
        )
    return method


def segmented_scan(
    values,
    layout,
    output,
    *,
    inclusive=True,
    op="sum",
    method="auto",
    workspace=None,
):
    """Inclusive/exclusive scan within each immutable segment.

    Floating-point `auto` uses stable segment-local left-to-right accumulation.
    Integer `auto` uses that path on CPU/Vulkan and for short CUDA segments;
    sufficiently large CUDA layouts use global native scan plus a race-free
    two-kernel segment correction.
    """

    _warn_cuda_toolkit_reference_method(method)
    reject_unsupported_automatic_ad("segmented_scan")
    if op != "sum":
        raise ValueError("segmented_scan() currently supports op='sum'.")
    if not isinstance(inclusive, (bool, np.bool_)):
        raise TypeError("segmented_scan() inclusive must be bool.")
    ndarray_mode, in_place = _check_segmented_request(
        "segmented_scan()",
        values,
        layout,
        output,
        method=method,
        workspace=workspace,
        scan=True,
    )
    # Keep invalid floating global scans rejected before creating a workspace.
    selected_method = _select_segmented_scan_method(values.dtype, layout, method)
    if workspace is None:
        workspace = _segmented_default_workspace(
            "scan", values, layout, output, (op, method, bool(inclusive))
        )
    workspace.check_layout(layout)
    definition = workspace._definition(
        "scan", values.dtype, layout, selected_method, ndarray_mode, inclusive=inclusive, in_place=in_place
    )
    workspace._last_scan_method = definition.method
    if definition.method == "serial":
        definition.serial_kernel(values, layout._offsets, output, definition.num_segments, int(definition.inclusive))
        workspace._update_usage()
        return workspace
    scratch = workspace._shifted_scan_storage(values, output, layout)
    if scratch is not None:
        tensor_to_ext_arr(values, scratch)
    elif definition.copy is not None:
        experimental_transform(
            values,
            output,
            scale=definition.copy.scale,
            bias=definition.copy.bias,
            method="auto",
            workspace=workspace._get_transform_workspace(layout),
        )
    executor = workspace._get_scan_executor(layout)
    executor.run(output if scratch is None else scratch)
    if scratch is not None:
        ext_arr_to_tensor(scratch, output)
    bases = workspace._get_base_buffer(values.dtype, layout)
    gather, apply = definition.correction_kernels
    gather(output, layout._offsets, bases, definition.num_segments)
    apply(output, layout._offsets, bases, definition.num_segments, int(definition.inclusive))
    workspace._update_usage(include_scan_provider=True)
    return workspace


# Compatibility names for existing imports and serialized references.
experimental_segmented_reduce = segmented_reduce
experimental_segmented_scan = segmented_scan
