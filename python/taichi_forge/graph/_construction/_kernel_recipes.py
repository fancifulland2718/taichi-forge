"""Memory, sparse traversal, fusion and bounded dispatch recipe sources."""

import itertools
import math
import threading
from dataclasses import asdict
from taichi_forge._lib import core as _ti_core
from taichi_forge.lang import impl, kernel_impl
from taichi_forge.lang.exception import TaichiCompilationError, TaichiRuntimeError
from taichi_forge.graph._optimization import (
    _GraphMemoryRecipeManifest,
    _GraphOffloadFusionRecipeManifest,
    _GraphSparseTraversalRecipeManifest,
)
from ._arguments import ArgKind
from ._dispatch import _backend_name
from ._dispatch_ir import gen_cpp_kernel


def _graph_shared_staged_2d_contract(raw, task, args):
    if (
        task.get("range_mapping") != "shared_tiled_2d_one_to_one"
        or isinstance(task.get("selected_block_size"), bool)
        or not isinstance(task.get("selected_block_size"), int)
        or task["selected_block_size"] <= 0
        or not isinstance(task.get("static_shared_bytes"), int)
        or task["static_shared_bytes"] <= 0
        or task["static_shared_bytes"] > 32 * 1024
    ):
        raise TaichiRuntimeError(
            "Graph two-dimensional shared-staged task did not materialize "
            "its exact BLS mapping"
        )
    iteration_shape = tuple(task.get("staged_iteration_shape", ()))
    iteration_origin = tuple(task.get("staged_iteration_origin", ()))
    tile_shape = tuple(task.get("staged_tile_shape", ()))
    if (
        len(iteration_shape) != 2
        or len(iteration_origin) != 2
        or len(tile_shape) != 2
        or any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in (*iteration_shape, *iteration_origin, *tile_shape)
        )
        or any(value <= 0 for value in (*iteration_shape, *tile_shape))
        or tile_shape[0] * tile_shape[1] != task["selected_block_size"]
    ):
        raise TaichiRuntimeError(
            "Graph two-dimensional shared-staged task has no exact domain "
            "and tile policy"
        )
    staged_indices = tuple(task.get("staged_external_arg_indices", ()))
    halo_lows = tuple(tuple(axis) for axis in task.get("staged_halo_lows_nd", ()))
    halo_highs = tuple(tuple(axis) for axis in task.get("staged_halo_highs_nd", ()))
    access_offsets = tuple(
        tuple(tuple(offset) for offset in source)
        for source in task.get("staged_access_offsets", ())
    )
    byte_offsets = tuple(task.get("staged_byte_offsets", ()))
    element_bytes = tuple(task.get("staged_element_bytes", ()))
    scalar_bytes = tuple(task.get("staged_scalar_bytes", ()))
    element_shapes = tuple(
        tuple(shape) for shape in task.get("staged_element_shapes", ())
    )
    if (
        not 1 <= len(staged_indices) <= 2
        or any(
            len(values) != len(staged_indices)
            for values in (
                halo_lows,
                halo_highs,
                access_offsets,
                byte_offsets,
                element_bytes,
                scalar_bytes,
                element_shapes,
            )
        )
        or staged_indices != tuple(sorted(set(staged_indices)))
        or any(not 0 <= index < len(args) for index in staged_indices)
        or any(len(bounds) != 2 for bounds in (*halo_lows, *halo_highs))
        or any(
            len(offset) != 2
            for source_offsets in access_offsets
            for offset in source_offsets
        )
    ):
        raise TaichiRuntimeError(
            "Graph two-dimensional shared-staged task has incomplete ordered "
            "tile metadata"
        )

    metadata = raw["graph_metadata"]
    domain = metadata.get("iteration_domain", {})
    if (
        not metadata.get("available", False)
        or metadata.get("opaque", True)
        or metadata.get("blocker")
        or domain.get("kind") != "constant_range"
        or tuple(domain.get("logical_shape", ())) != iteration_shape
        or tuple(domain.get("logical_origin", ())) != iteration_origin
        or domain.get("begin") != 0
        or domain.get("end") != iteration_shape[0] * iteration_shape[1]
        or task.get("constant_range_size") != domain.get("end")
    ):
        raise TaichiRuntimeError(
            "Graph two-dimensional shared staging requires one compiler-proven "
            "canonical flattened ndrange"
        )

    effects = {}
    for effect in metadata.get("effects", ()):
        path = tuple(int(index) for index in effect.get("arg_id", ()))
        if effect.get("resource_kind") != "argument" or len(path) != 1:
            raise TaichiRuntimeError(
                "Graph two-dimensional shared staging supports top-level "
                "ndarray effects only"
            )
        index = path[0]
        if not 0 <= index < len(args):
            raise TaichiRuntimeError(
                "Graph shared-staged effect argument is outside the symbolic ABI"
            )
        symbolic = args[index]
        symbolic_element_shape = tuple(symbolic.element_shape)
        if (
            getattr(symbolic, "tag", None) != ArgKind.NDARRAY
            or symbolic.field_dim != 2
            or len(symbolic_element_shape) > 2
            or any(extent <= 0 for extent in symbolic_element_shape)
        ):
            raise TaichiRuntimeError(
                "Graph two-dimensional shared-staged effects require rank-two "
                "scalar, vector, or matrix ndarrays"
            )
        effects[index] = effect

    logical_output_count = iteration_shape[0] * iteration_shape[1]

    def staged_record_count(halo_low, halo_high):
        total = 0
        for outer in range(0, iteration_shape[0], tile_shape[0]):
            outer_records = (
                min(tile_shape[0], iteration_shape[0] - outer)
                + halo_high[0]
                - halo_low[0]
            )
            for inner in range(0, iteration_shape[1], tile_shape[1]):
                inner_records = (
                    min(tile_shape[1], iteration_shape[1] - inner)
                    + halo_high[1]
                    - halo_low[1]
                )
                total += outer_records * inner_records
        return total

    staged_sources = []
    source_names = []
    tile_end = 0
    for (
        index,
        halo_low,
        halo_high,
        offsets,
        byte_offset,
        reported_element_bytes,
        reported_scalar_bytes,
        reported_element_shape,
    ) in zip(
        staged_indices,
        halo_lows,
        halo_highs,
        access_offsets,
        byte_offsets,
        element_bytes,
        scalar_bytes,
        element_shapes,
    ):
        staged_effect = effects.get(index)
        footprint = (
            None if staged_effect is None else staged_effect.get("footprint", {})
        )
        proven_offsets = tuple(
            tuple(int(value) for value in offset)
            for offset in (
                () if footprint is None else footprint.get("affine_index_offsets", ())
            )
        )
        proven_halo = tuple(
            tuple(int(value) for value in axis)
            for axis in (() if footprint is None else footprint.get("halo", ()))
        )
        if (
            staged_effect is None
            or staged_effect.get("access") != "read"
            or footprint.get("pattern") != "stencil"
            or footprint.get("iteration_rank") != 2
            or tuple(offsets) != tuple(sorted(set(offsets)))
            or tuple(offsets) != proven_offsets
            or proven_halo != tuple(zip(halo_low, halo_high))
            or len(offsets) < 2
            or any(iteration_origin[axis] + halo_low[axis] < 0 for axis in range(2))
        ):
            raise TaichiRuntimeError(
                "Graph two-dimensional shared-staged input does not match its "
                "compiler-proven stencil footprint"
            )
        symbolic = args[index]
        source_name = symbolic.name
        source_dtype = symbolic.dtype()
        scalar_stride = _ti_core.data_type_size(source_dtype)
        alignment = _ti_core.data_type_alignment(source_dtype)
        source_element_shape = tuple(symbolic.element_shape)
        lane_count = math.prod(source_element_shape) if source_element_shape else 1
        record_stride = scalar_stride * lane_count
        tile_extents = tuple(
            tile_shape[axis] + halo_high[axis] - halo_low[axis] for axis in range(2)
        )
        tile_elements = tile_extents[0] * tile_extents[1]
        tile_bytes = tile_elements * record_stride
        expected_offset = (tile_end + alignment - 1) // alignment * alignment
        if (
            scalar_stride not in (2, 4, 8)
            or lane_count > 16
            or reported_scalar_bytes != scalar_stride
            or reported_element_shape != source_element_shape
            or reported_element_bytes != record_stride
            or byte_offset != expected_offset
            or byte_offset % alignment
            or tile_elements <= 0
            or byte_offset + tile_bytes > task["static_shared_bytes"]
        ):
            raise TaichiRuntimeError(
                "Graph two-dimensional shared-staged ordered tile layout is "
                "not exact"
            )
        direct_input_records = logical_output_count * len(offsets)
        staged_input_records = staged_record_count(halo_low, halo_high)
        tile_end = byte_offset + tile_bytes
        source_names.append(source_name)
        staged_sources.append(
            {
                "arg_index": index,
                "arg_name": source_name,
                "iteration_shape": iteration_shape,
                "iteration_origin": iteration_origin,
                "tile_shape": tile_shape,
                "halo_low": tuple(halo_low),
                "halo_high": tuple(halo_high),
                "element_bytes": record_stride,
                "scalar_bytes": scalar_stride,
                "element_shape": source_element_shape,
                "lane_count": lane_count,
                "alignment": alignment,
                "byte_offset": byte_offset,
                "tile_extents": tile_extents,
                "tile_elements": tile_elements,
                "tile_bytes": tile_bytes,
                "access_offsets": tuple(offsets),
                "logical_output_count": logical_output_count,
                "direct_input_records": direct_input_records,
                "staged_input_records": staged_input_records,
                "direct_input_bytes": direct_input_records * record_stride,
                "staged_input_bytes": staged_input_records * record_stride,
            }
        )
    if tile_end != task["static_shared_bytes"]:
        raise TaichiRuntimeError(
            "Graph two-dimensional shared-staged aggregate shared-memory "
            "budget is not exact"
        )

    def layout_requirement(name, minimum_shape, stride, alignment, shape):
        return (
            name,
            tuple(minimum_shape),
            stride,
            alignment,
            tuple(shape),
            "row_major_2d",
        )

    layout_requirements = [
        layout_requirement(
            source["arg_name"],
            tuple(
                iteration_origin[axis]
                + iteration_shape[axis]
                + source["halo_high"][axis]
                for axis in range(2)
            ),
            source["element_bytes"],
            source["alignment"],
            source["element_shape"],
        )
        for source in staged_sources
    ]
    output_names = []
    for index, effect in effects.items():
        if index in staged_indices:
            continue
        footprint = effect.get("footprint", {})
        if effect.get("access") == "read" and footprint.get("pattern") == "stencil":
            continue
        offsets = tuple(
            tuple(value for value in offset)
            for offset in footprint.get("affine_index_offsets", ())
        )
        if (
            effect.get("access") != "write"
            or footprint.get("pattern") != "exact_pointwise"
            or offsets != ((0, 0),)
        ):
            raise TaichiRuntimeError(
                "Graph two-dimensional shared-staged outputs must be proven "
                "write-only and pointwise"
            )
        symbolic = args[index]
        output_name = symbolic.name
        output_names.append(output_name)
        output_scalar_stride = _ti_core.data_type_size(symbolic.dtype())
        output_alignment = _ti_core.data_type_alignment(symbolic.dtype())
        output_element_shape = tuple(symbolic.element_shape)
        output_lane_count = (
            math.prod(output_element_shape) if output_element_shape else 1
        )
        output_stride = output_scalar_stride * output_lane_count
        if output_scalar_stride not in (2, 4, 8) or output_lane_count > 16:
            raise TaichiRuntimeError(
                "Graph two-dimensional shared-staged outputs use an unsupported "
                "record ABI"
            )
        layout_requirements.append(
            layout_requirement(
                output_name,
                tuple(
                    iteration_origin[axis] + iteration_shape[axis] for axis in range(2)
                ),
                output_stride,
                output_alignment,
                output_element_shape,
            )
        )
    if not output_names or set(source_names) & set(output_names):
        raise TaichiRuntimeError(
            "Graph two-dimensional shared-staged recipe requires distinct "
            "write-only outputs"
        )
    return (
        tuple(
            sorted(
                (source_name, output_name)
                for source_name in source_names
                for output_name in output_names
            )
        ),
        tuple(sorted(layout_requirements)),
        tuple(staged_sources),
    )


def _graph_shared_staged_contract(kernel_cpp, args):
    raw = impl.get_runtime().prog._kernel_gpu_semantics_snapshot(kernel_cpp)
    if _backend_name(raw["backend"]) != "cuda":
        raise TaichiRuntimeError(
            "Graph shared-staged memory recipes require the CUDA backend"
        )
    staged_tasks = tuple(
        task
        for task in raw["tasks"]
        if task.get("requested_memory_strategy")
        in ("shared_staged_1d", "shared_staged_2d")
    )
    if len(staged_tasks) != 1:
        raise TaichiRuntimeError(
            "Graph shared-staged recipe must materialize exactly one staged task"
        )
    task = staged_tasks[0]
    if task.get("requested_memory_strategy") == "shared_staged_2d":
        return _graph_shared_staged_2d_contract(raw, task, args)
    if (
        task.get("task_type") != "range_for"
        or task.get("range_mapping") != "shared_tiled_one_to_one"
        or isinstance(task.get("selected_block_size"), bool)
        or not isinstance(task.get("selected_block_size"), int)
        or task["selected_block_size"] <= 0
        or not isinstance(task.get("static_shared_bytes"), int)
        or task["static_shared_bytes"] <= 0
        or task["static_shared_bytes"] > 32 * 1024
    ):
        raise TaichiRuntimeError(
            "Graph shared-staged task did not materialize its exact BLS mapping"
        )

    staged_indices = tuple(task.get("staged_external_arg_indices", ()))
    halo_lows = tuple(task.get("staged_halo_lows", ()))
    halo_highs = tuple(task.get("staged_halo_highs", ()))
    byte_offsets = tuple(task.get("staged_byte_offsets", ()))
    element_bytes = tuple(task.get("staged_element_bytes", ()))
    scalar_bytes = tuple(task.get("staged_scalar_bytes", ()))
    element_shapes = tuple(
        tuple(shape) for shape in task.get("staged_element_shapes", ())
    )
    if (
        not 1 <= len(staged_indices) <= 2
        or any(
            len(values) != len(staged_indices)
            for values in (
                halo_lows,
                halo_highs,
                byte_offsets,
                element_bytes,
                scalar_bytes,
                element_shapes,
            )
        )
        or any(
            isinstance(value, bool) or not isinstance(value, int)
            for values in (
                staged_indices,
                halo_lows,
                halo_highs,
                byte_offsets,
                element_bytes,
                scalar_bytes,
            )
            for value in values
        )
        or any(
            len(shape) > 2
            or any(
                isinstance(extent, bool) or not isinstance(extent, int) or extent <= 0
                for extent in shape
            )
            for shape in element_shapes
        )
        or staged_indices != tuple(sorted(set(staged_indices)))
        or any(not 0 <= index < len(args) for index in staged_indices)
        or any(low >= high for low, high in zip(halo_lows, halo_highs))
    ):
        raise TaichiRuntimeError(
            "Graph shared-staged task has incomplete ordered tile metadata"
        )
    if (
        task.get("staged_external_arg_index") != staged_indices[0]
        or task.get("staged_halo_low") != halo_lows[0]
        or task.get("staged_halo_high") != halo_highs[0]
    ):
        raise TaichiRuntimeError(
            "Graph shared-staged compatibility metadata disagrees with its layout"
        )

    metadata = raw["graph_metadata"]
    if (
        not metadata.get("available", False)
        or metadata.get("opaque", True)
        or metadata.get("blocker")
    ):
        raise TaichiRuntimeError(
            "Graph shared-staged recipe requires proven pre-offload effects"
        )
    domain = metadata.get("iteration_domain", {})
    domain_begin = domain.get("begin")
    domain_end = domain.get("end")
    if (
        domain.get("kind") != "constant_range"
        or isinstance(domain_begin, bool)
        or not isinstance(domain_begin, int)
        or isinstance(domain_end, bool)
        or not isinstance(domain_end, int)
        or domain_begin < 0
        or domain_begin >= domain_end
        or task.get("constant_range_size") != domain_end - domain_begin
    ):
        raise TaichiRuntimeError(
            "Graph shared-staged recipe requires one exact non-empty constant domain"
        )
    effects = {}
    for effect in metadata.get("effects", ()):
        path = tuple(int(index) for index in effect.get("arg_id", ()))
        if effect.get("resource_kind") != "argument" or len(path) != 1:
            raise TaichiRuntimeError(
                "Graph shared-staged recipe supports top-level ndarray effects only"
            )
        index = path[0]
        if not 0 <= index < len(args):
            raise TaichiRuntimeError(
                "Graph shared-staged effect argument is outside the symbolic ABI"
            )
        symbolic = args[index]
        symbolic_element_shape = tuple(symbolic.element_shape)
        if (
            getattr(symbolic, "tag", None) != ArgKind.NDARRAY
            or symbolic.field_dim != 1
            or len(symbolic_element_shape) > 2
            or any(extent <= 0 for extent in symbolic_element_shape)
        ):
            raise TaichiRuntimeError(
                "Graph shared-staged effects require one-dimensional scalar, "
                "vector, or matrix ndarrays"
            )
        effects[index] = effect

    staged_sources = []
    source_names = []
    tile_end = 0
    for (
        index,
        halo_low,
        halo_high,
        byte_offset,
        reported_element_bytes,
        reported_scalar_bytes,
        reported_element_shape,
    ) in zip(
        staged_indices,
        halo_lows,
        halo_highs,
        byte_offsets,
        element_bytes,
        scalar_bytes,
        element_shapes,
    ):
        staged_effect = effects.get(index)
        footprint = (
            None if staged_effect is None else staged_effect.get("footprint", {})
        )
        try:
            halo = tuple(
                tuple(int(value) for value in axis)
                for axis in (() if footprint is None else footprint.get("halo", ()))
            )
        except (TypeError, ValueError):
            halo = ()
        try:
            access_offsets = tuple(
                int(value)
                for value in (
                    () if footprint is None else footprint.get("affine_offsets", ())
                )
            )
        except (TypeError, ValueError):
            access_offsets = ()
        if (
            staged_effect is None
            or staged_effect.get("access") != "read"
            or footprint.get("pattern") != "stencil"
            or halo != ((halo_low, halo_high),)
            or access_offsets != tuple(sorted(set(access_offsets)))
            or len(access_offsets) < 2
            or access_offsets[0] != halo_low
            or access_offsets[-1] != halo_high
            or domain_begin + halo_low < 0
        ):
            raise TaichiRuntimeError(
                "Graph shared-staged input does not match its proven stencil "
                "footprint"
            )

        symbolic = args[index]
        source_name = symbolic.name
        source_dtype = symbolic.dtype()
        scalar_stride = _ti_core.data_type_size(source_dtype)
        alignment = _ti_core.data_type_alignment(source_dtype)
        source_element_shape = tuple(symbolic.element_shape)
        lane_count = 1
        for extent in source_element_shape:
            lane_count *= extent
        record_stride = scalar_stride * lane_count
        if (
            scalar_stride not in (2, 4, 8)
            or lane_count > 16
            or reported_scalar_bytes != scalar_stride
            or reported_element_shape != source_element_shape
            or reported_element_bytes != record_stride
        ):
            raise TaichiRuntimeError(
                "Graph shared-staged input must publish its exact primitive-lane "
                "and packed-record layout"
            )
        expected_offset = (tile_end + alignment - 1) // alignment * alignment
        tile_elements = task["selected_block_size"] + halo_high - halo_low
        tile_bytes = tile_elements * record_stride
        logical_output_count = domain_end - domain_begin
        block_count = (logical_output_count + task["selected_block_size"] - 1) // task[
            "selected_block_size"
        ]
        direct_input_records = logical_output_count * len(access_offsets)
        staged_input_records = logical_output_count + block_count * (
            halo_high - halo_low
        )
        if (
            byte_offset != expected_offset
            or byte_offset % alignment
            or tile_elements <= 0
            or byte_offset + tile_bytes > task["static_shared_bytes"]
        ):
            raise TaichiRuntimeError(
                "Graph shared-staged ordered tile layout is not exact"
            )
        tile_end = byte_offset + tile_bytes
        source_names.append(source_name)
        staged_sources.append(
            {
                "arg_index": index,
                "arg_name": source_name,
                "halo_low": halo_low,
                "halo_high": halo_high,
                "element_bytes": record_stride,
                "scalar_bytes": scalar_stride,
                "element_shape": source_element_shape,
                "lane_count": lane_count,
                "alignment": alignment,
                "byte_offset": byte_offset,
                "tile_elements": tile_elements,
                "tile_bytes": tile_bytes,
                "access_offsets": access_offsets,
                "logical_output_count": logical_output_count,
                "direct_input_records": direct_input_records,
                "staged_input_records": staged_input_records,
                "direct_input_bytes": direct_input_records * record_stride,
                "staged_input_bytes": staged_input_records * record_stride,
            }
        )
    if tile_end != task["static_shared_bytes"]:
        raise TaichiRuntimeError(
            "Graph shared-staged aggregate shared-memory budget is not exact"
        )

    output_names = []

    def layout_requirement(name, minimum_records, record_stride, alignment, shape):
        if shape:
            return (
                name,
                minimum_records,
                record_stride,
                alignment,
                tuple(shape),
                "aos",
            )
        return (name, minimum_records, record_stride, alignment)

    layout_requirements = [
        layout_requirement(
            source["arg_name"],
            domain_end + source["halo_high"],
            source["element_bytes"],
            source["alignment"],
            source["element_shape"],
        )
        for source in staged_sources
    ]
    for index, effect in effects.items():
        if index in staged_indices:
            continue
        input_footprint = effect.get("footprint", {})
        if (
            effect.get("access") == "read"
            and input_footprint.get("pattern") == "stencil"
        ):
            # A generated GraphMemory recipe may stage only a proven subset
            # of independent stencil inputs. The remaining inputs retain
            # their ordinary global-load path and therefore need no staged
            # layout or alias contract.
            continue
        output_footprint = effect.get("footprint", {})
        if (
            effect.get("access") != "write"
            or output_footprint.get("pattern") != "exact_pointwise"
            or tuple(output_footprint.get("affine_offsets", ())) != (0,)
        ):
            raise TaichiRuntimeError(
                "Graph shared-staged outputs must be proven write-only and pointwise"
            )
        output_name = args[index].name
        output_names.append(output_name)
        output_dtype = args[index].dtype()
        output_scalar_stride = _ti_core.data_type_size(output_dtype)
        output_alignment = _ti_core.data_type_alignment(output_dtype)
        output_element_shape = tuple(args[index].element_shape)
        output_lane_count = 1
        for extent in output_element_shape:
            output_lane_count *= extent
        output_stride = output_scalar_stride * output_lane_count
        if output_scalar_stride not in (2, 4, 8) or output_lane_count > 16:
            raise TaichiRuntimeError(
                "Graph shared-staged outputs must use bounded two-, four-, or "
                "eight-byte primitive-lane records"
            )
        layout_requirements.append(
            layout_requirement(
                output_name,
                domain_end,
                output_stride,
                output_alignment,
                output_element_shape,
            )
        )
    if not output_names or set(source_names) & set(output_names):
        raise TaichiRuntimeError(
            "Graph shared-staged recipe requires distinct write-only outputs"
        )
    return (
        tuple(
            sorted(
                (source_name, output_name)
                for source_name in source_names
                for output_name in output_names
            )
        ),
        tuple(sorted(layout_requirements)),
        tuple(staged_sources),
    )


def _kernel_task_manifests(kernel_cpp):
    from taichi_forge.lang.task_manifest import OffloadedTaskManifest

    raw = impl.get_runtime().prog._kernel_task_manifest(kernel_cpp)
    return tuple(OffloadedTaskManifest._from_core(item) for item in raw)


def _graph_memory_symbolic_abi(args):
    return tuple(
        {
            "name": str(arg.name),
            "kind": str(getattr(arg, "tag", "")),
            "dtype": str(arg.dtype()),
            "rank": int(getattr(arg, "field_dim", 0)),
            "element_shape": tuple(getattr(arg, "element_shape", ())),
        }
        for arg in args
    )


def _graph_memory_candidate_preflight(kernel_cpp, args):
    """Reject impossible shared-stage shapes before native specialization."""

    raw = impl.get_runtime().prog._kernel_gpu_semantics_snapshot(kernel_cpp)
    metadata = raw.get("graph_metadata", {})
    if (
        _backend_name(raw.get("backend", "")) != "cuda"
        or not metadata.get("available", False)
        or metadata.get("opaque", True)
        or metadata.get("blocker")
    ):
        return False, "candidate has no proven CUDA pre-offload effects", (), (), ()
    domain = metadata.get("iteration_domain", {})
    begin = domain.get("begin")
    end = domain.get("end")
    if (
        domain.get("kind") != "constant_range"
        or isinstance(begin, bool)
        or not isinstance(begin, int)
        or isinstance(end, bool)
        or not isinstance(end, int)
        or begin < 0
        or begin >= end
    ):
        return False, "candidate has no exact non-empty constant range", (), (), ()

    logical_shape = tuple(domain.get("logical_shape", ()))
    logical_origin = tuple(domain.get("logical_origin", ()))
    if logical_shape or logical_origin:
        if (
            len(logical_shape) != 2
            or len(logical_origin) != 2
            or any(
                isinstance(value, bool) or not isinstance(value, int)
                for value in (*logical_shape, *logical_origin)
            )
            or any(value <= 0 for value in logical_shape)
            or logical_shape[0] * logical_shape[1] != end - begin
        ):
            return False, "candidate has invalid canonical ndrange metadata", (), (), ()
        expected_rank = 2
    else:
        expected_rank = 1

    staged_sources = set()
    outputs = set()
    for effect in metadata.get("effects", ()):
        path = tuple(effect.get("arg_id", ()))
        if (
            effect.get("resource_kind") != "argument"
            or len(path) != 1
            or isinstance(path[0], bool)
            or not isinstance(path[0], int)
            or not 0 <= path[0] < len(args)
        ):
            return (
                False,
                "candidate effects are not top-level symbolic arguments",
                (),
                (),
                (),
            )
        index = path[0]
        symbolic = args[index]
        if (
            getattr(symbolic, "tag", None) != ArgKind.NDARRAY
            or symbolic.field_dim != expected_rank
        ):
            return (
                False,
                "candidate effects do not match the compiler-proven ndarray rank",
                (),
                (),
                (),
            )
        footprint = effect.get("footprint", {})
        access = effect.get("access")
        pattern = footprint.get("pattern")
        if expected_rank == 1:
            offsets = tuple(footprint.get("affine_offsets", ()))
        else:
            offsets = tuple(
                tuple(offset) for offset in footprint.get("affine_index_offsets", ())
            )
        if access == "read" and pattern == "stencil":
            halo = tuple(tuple(axis) for axis in footprint.get("halo", ()))
            if (
                footprint.get("iteration_rank") != expected_rank
                or len(set(offsets)) < 2
                or len(halo) != expected_rank
                or any(len(axis) != 2 for axis in halo)
            ):
                return False, "staged input has incomplete affine offsets", (), (), ()
            staged_sources.add(index)
            continue
        zero = (0,) if expected_rank == 1 else ((0, 0),)
        if access == "write" and pattern == "exact_pointwise" and offsets == zero:
            outputs.add(index)
            continue
        return (
            False,
            "candidate effects do not form a stencil-to-pointwise route",
            (),
            (),
            (),
        )
    if not 1 <= len(staged_sources) <= 2:
        return False, "candidate requires one or two proven stencil inputs", (), (), ()
    if not outputs or staged_sources.intersection(outputs):
        return False, "candidate requires distinct write-only outputs", (), (), ()
    return (
        True,
        "",
        tuple(sorted(staged_sources)),
        logical_shape,
        logical_origin,
    )


def _graph_memory_recipe_manifest(
    plan,
    manifests,
    args,
    label,
    *,
    strategy,
    memory_disjoint_pairs=(),
    memory_layout_requirements=(),
    staged_sources=(),
):
    return _GraphMemoryRecipeManifest.from_payload(
        {
            "strategy": strategy,
            "dispatch_label": label,
            "symbolic_abi": _graph_memory_symbolic_abi(args),
            "semantic_kernel_identity": plan.semantic_kernel_identity,
            "offload_plan_identity": plan.identity,
            "offload_compilation_identity": plan.compilation_identity,
            "offload_plan": plan.stable_payload,
            "materialized_tasks": tuple(asdict(task) for task in manifests),
            "memory_disjoint_pairs": tuple(memory_disjoint_pairs),
            "memory_layout_requirements": tuple(memory_layout_requirements),
            "staged_sources": tuple(staged_sources),
        }
    )


class _GraphMemoryRecipeSource:
    """Frozen Graph-definition lineage with a lazy physical candidate cache."""

    def __init__(
        self, kernel_fn, args, label, baseline_kernel_cpp, template_args=None, task_facts=None
    ):
        self.kernel_fn = kernel_fn
        # Preserve the exact specialization inputs without serializing self or
        # cloning application resources. Candidate IR/manifest validation still
        # has to match the frozen baseline's semantic identity.
        self.template_args = None if template_args is None else dict(template_args)
        self.args = tuple(args)
        self.label = label
        self.baseline_kernel_cpp = baseline_kernel_cpp
        self._task_facts = task_facts
        self.baseline_manifests = None
        self.baseline_plan = None
        self.direct_manifest = None
        self.selected_recipe_id = ""
        self._definition_lock = threading.Lock()
        self._candidates = None
        self._candidate_failures = {}
        self._candidate_lock = threading.Lock()

    @classmethod
    def try_create(
        cls, kernel_fn, args, label, baseline_kernel_cpp, template_args, task_facts=None
    ):
        if impl.current_cfg().arch != _ti_core.Arch.cuda:
            return None
        if isinstance(kernel_fn, kernel_impl._OffloadExecutionPlanBinding):
            return None
        if not hasattr(kernel_fn, "with_launch_policy"):
            return None
        ndarray_names = {
            arg.name for arg in args if getattr(arg, "tag", None) == ArgKind.NDARRAY
        }

        if len(ndarray_names) < 2:
            # A shared-staged recipe requires at least one read-only source and
            # one distinct write-only output. Reject the impossible shape from
            # frozen symbolic ABI facts before asking the compiler to build a
            # shared-memory specialization.
            return None

        return cls(kernel_fn, args, label, baseline_kernel_cpp, template_args, task_facts)

    def _prepare_definition(self):
        if self.direct_manifest is not None:
            return
        with self._definition_lock:
            if self.direct_manifest is not None:
                return
            from taichi_forge.lang._offload_execution_plan import (
                _OffloadExecutionPlan,
            )

            manifests = (
                self._task_facts.snapshot.manifests
                if self._task_facts is not None
                else _kernel_task_manifests(self.baseline_kernel_cpp)
            )
            plan = _OffloadExecutionPlan.from_task_manifests(manifests)
            ranges = tuple(task for task in plan.tasks if task.task_kind == "range_for")
            if len(ranges) != 1:
                raise ValueError("GraphMemory requires exactly one range-for task")
            direct_manifest = _graph_memory_recipe_manifest(
                plan,
                manifests,
                self.args,
                self.label,
                strategy="direct",
            )
            self.baseline_manifests = manifests
            self.baseline_plan = plan
            self.direct_manifest = direct_manifest
            if not self.selected_recipe_id:
                self.selected_recipe_id = direct_manifest.recipe_id

    def _build_candidate(
        self,
        block_dim,
        source_indices,
        *,
        domain_shape=(),
        domain_origin=(),
        tile_shape=(),
    ):
        from taichi_forge.lang._offload_execution_plan import (
            _bind_offload_execution_plan,
        )

        self._prepare_definition()
        range_task = next(
            task for task in self.baseline_plan.tasks if task.task_kind == "range_for"
        )
        strategy = "shared_staged_2d" if tile_shape else "shared_staged_1d"
        staged_plan = self.baseline_plan.replace_task(
            range_task.task_index,
            workgroup_size=block_dim,
            memory_strategy=strategy,
            memory_source_arg_indices=tuple(source_indices),
            memory_domain_shape=tuple(domain_shape),
            memory_domain_origin=tuple(domain_origin),
            memory_tile_shape=tuple(tile_shape),
        )
        staged_binding = _bind_offload_execution_plan(self.kernel_fn, staged_plan)
        staged_kernel_cpp = gen_cpp_kernel(
            staged_binding,
            self.args,
            template_args=self.template_args,
            allow_graph_memory_recipe=True,
        )
        contracts, layout_requirements, staged_sources = _graph_shared_staged_contract(
            staged_kernel_cpp,
            self.args,
        )
        manifests = _kernel_task_manifests(staged_kernel_cpp)
        staged_plan.validate_materialization(manifests)
        manifest = _graph_memory_recipe_manifest(
            staged_plan,
            manifests,
            self.args,
            self.label,
            strategy=strategy,
            memory_disjoint_pairs=contracts,
            memory_layout_requirements=layout_requirements,
            staged_sources=staged_sources,
        )
        return (
            manifest,
            staged_kernel_cpp,
            contracts,
            layout_requirements,
        )

    def candidates(self):
        if self._candidates is not None:
            return self._candidates
        with self._candidate_lock:
            if self._candidates is not None:
                return self._candidates
            candidates = []
            try:
                self._prepare_definition()
                (
                    eligible,
                    reason,
                    source_indices,
                    domain_shape,
                    domain_origin,
                ) = _graph_memory_candidate_preflight(
                    self.baseline_kernel_cpp, self.args
                )
                if eligible:
                    subsets = tuple(
                        subset
                        for size in range(1, len(source_indices) + 1)
                        for subset in itertools.combinations(source_indices, size)
                    )
                    if domain_shape:
                        configurations = tuple(
                            (
                                tile_shape[0] * tile_shape[1],
                                subset,
                                tile_shape,
                            )
                            for tile_shape in ((8, 8), (8, 16), (16, 16))
                            for subset in subsets
                        )
                    else:
                        # Preserve the former 128-thread/all-source candidate
                        # as the first generated neighbor for compatibility.
                        configurations = ((128, source_indices, ()),) + tuple(
                            (block_dim, subset, ())
                            for block_dim in (64, 128, 256)
                            for subset in subsets
                            if (block_dim, subset) != (128, source_indices)
                        )
                    for block_dim, subset, tile_shape in configurations:
                        try:
                            candidates.append(
                                self._build_candidate(
                                    block_dim,
                                    subset,
                                    domain_shape=domain_shape,
                                    domain_origin=domain_origin,
                                    tile_shape=tile_shape,
                                )
                            )
                        except (
                            ValueError,
                            RuntimeError,
                            TaichiCompilationError,
                            TaichiRuntimeError,
                        ) as error:
                            self._candidate_failures[
                                (block_dim, subset, tuple(tile_shape))
                            ] = (str(error).strip() or type(error).__name__)
                else:
                    self._candidate_failures[()] = reason
            except (
                ValueError,
                RuntimeError,
                TaichiCompilationError,
                TaichiRuntimeError,
            ) as error:
                self._candidate_failures[()] = (
                    str(error).strip() or type(error).__name__
                )
            self._candidates = tuple(candidates)
            return self._candidates

    def candidate(self):
        candidates = self.candidates()
        return None if not candidates else candidates[0]

    @property
    def candidate_failure(self):
        self.candidates()
        return "; ".join(
            f"{key or 'domain'}: {value}"
            for key, value in self._candidate_failures.items()
        )

    def manifests(self):
        candidates = self.candidates()
        if not candidates:
            return ()
        return (self.direct_manifest, *(candidate[0] for candidate in candidates))

    def materialize(self, requested_recipe_id, *, record_selection=True):
        try:
            self._prepare_definition()
        except (
            TypeError,
            ValueError,
            RuntimeError,
            TaichiCompilationError,
            TaichiRuntimeError,
        ) as error:
            raise TaichiRuntimeError(
                "requested GraphMemory recipe cannot prepare its source plan: "
                + (str(error).strip() or type(error).__name__)
            ) from None
        if requested_recipe_id == self.direct_manifest.recipe_id:
            if record_selection:
                self.selected_recipe_id = requested_recipe_id
            return self.baseline_kernel_cpp, (), ()
        candidates = self.candidates()
        if not candidates:
            reason = self.candidate_failure or "candidate is unsupported"
            raise TaichiRuntimeError(
                "requested GraphMemory recipe cannot be materialized: " + reason
            )
        candidate = next(
            (item for item in candidates if item[0].recipe_id == requested_recipe_id),
            None,
        )
        if candidate is None:
            raise TaichiRuntimeError(
                "requested GraphMemory recipe is absent from this Graph definition"
            )
        manifest, kernel_cpp, contracts, layout_requirements = candidate
        if record_selection:
            self.selected_recipe_id = requested_recipe_id

        return kernel_cpp, contracts, layout_requirements


def _graph_sparse_traversal_recipe_manifest(
    plan,
    manifests,
    args,
    label,
    strategy,
):
    listgen_tasks = tuple(
        {
            "task_index": task.task_index,
            "task_kind": task.task_type,
            "logical_task_id": task.logical_task_id,
            "snode_id": task.sparse_list_snode_id,
            "parent_snode_id": task.sparse_list_parent_snode_id,
            "parent_grid_bound": task.sparse_list_parent_grid_bound,
            "selected_grid": task.selected_grid_size,
            "actual_grid": task.actual_grid_size,
            "policy": task.requested_sparse_list_policy,
        }
        for task in manifests
        if task.sparse_list_op == 2
    )
    physical_stages = tuple(
        {
            "name": f"offload_{index}_{task.task_type}",
            "kind": task.task_type,
            "source_task_logical_ids": plan.materialized_task_lineage[index],
            "manifest": asdict(task),
        }
        for index, task in enumerate(manifests)
    )
    return _GraphSparseTraversalRecipeManifest.from_payload(
        {
            "strategy": strategy,
            "dispatch_label": label,
            "symbolic_abi": _graph_memory_symbolic_abi(args),
            "semantic_kernel_identity": plan.semantic_kernel_identity,
            "offload_plan_identity": plan.identity,
            "offload_compilation_identity": plan.compilation_identity,
            "materialized_tasks": tuple(asdict(task) for task in manifests),
            "source_task_lineage": plan.materialized_task_lineage,
            "listgen_tasks": listgen_tasks,
            "physical_stages": physical_stages,
            "native_graph_capture": False,
        }
    )


class _GraphSparseTraversalRecipeSource:
    """Graph-owned complete policy for compiled sparse listgen tasks."""

    def __init__(self, kernel_fn, args, label, baseline_kernel_cpp, manifests):
        self.kernel_fn = kernel_fn
        self.args = tuple(args)
        self.label = label
        self.baseline_kernel_cpp = baseline_kernel_cpp
        self.baseline_manifests = tuple(manifests)
        self.baseline_plan = None
        self.direct_manifest = None
        self.selected_recipe_id = ""
        self._recipe_source_key = ""
        self._definition_lock = threading.Lock()
        self._candidate = None
        self._candidate_prepared = False
        self._candidate_failure = ""
        self._candidate_lock = threading.Lock()

    @classmethod
    def try_create(
        cls, kernel_fn, args, label, baseline_kernel_cpp, template_args, task_facts=None
    ):
        if impl.current_cfg().arch != _ti_core.Arch.cuda or template_args:
            return None
        if isinstance(kernel_fn, kernel_impl._OffloadExecutionPlanBinding):
            return None
        if not hasattr(kernel_fn, "with_launch_policy"):
            return None
        from taichi_forge.graph._recipes.task_facts import GraphKernelTaskFacts

        try:
            facts = (task_facts or GraphKernelTaskFacts(baseline_kernel_cpp)).snapshot
        except (RuntimeError, TaichiRuntimeError):
            return None
        if not facts.bounded_sparse_parent:
            return None
        return cls(kernel_fn, args, label, baseline_kernel_cpp, facts.manifests)

    def _prepare_definition(self):
        if self.direct_manifest is not None:
            return
        with self._definition_lock:
            if self.direct_manifest is not None:
                return
            from taichi_forge.lang._offload_execution_plan import (
                _OffloadExecutionPlan,
            )

            plan = _OffloadExecutionPlan.from_task_manifests(self.baseline_manifests)
            direct_manifest = _graph_sparse_traversal_recipe_manifest(
                plan,
                self.baseline_manifests,
                self.args,
                self.label,
                "saturating",
            )
            self.baseline_plan = plan
            self.direct_manifest = direct_manifest
            if not self.selected_recipe_id:
                self.selected_recipe_id = direct_manifest.recipe_id

    def candidate(self):
        if self._candidate_prepared:
            return self._candidate
        with self._candidate_lock:
            if self._candidate_prepared:
                return self._candidate
            try:
                from taichi_forge.lang._offload_execution_plan import (
                    _bind_offload_execution_plan,
                )

                self._prepare_definition()
                plan = self.baseline_plan
                for task in self.baseline_manifests:
                    if task.sparse_list_op == 2:
                        plan = plan.replace_task(
                            task.task_index,
                            sparse_list_policy="parent_capacity_bound",
                        )
                binding = _bind_offload_execution_plan(self.kernel_fn, plan)
                kernel_cpp = gen_cpp_kernel(binding, self.args)
                manifests = _kernel_task_manifests(kernel_cpp)
                plan.validate_materialization(manifests)
                manifest = _graph_sparse_traversal_recipe_manifest(
                    plan,
                    manifests,
                    self.args,
                    self.label,
                    "parent_capacity_bound",
                )
                self._candidate = (manifest, kernel_cpp)
            except (
                TypeError,
                ValueError,
                RuntimeError,
                TaichiCompilationError,
                TaichiRuntimeError,
            ) as error:
                self._candidate_failure = str(error).strip() or type(error).__name__
            self._candidate_prepared = True
            return self._candidate

    @property
    def candidate_failure(self):
        self.candidate()
        return self._candidate_failure

    def manifests(self):
        self._prepare_definition()
        candidate = self.candidate()
        return (
            (self.direct_manifest,)
            if candidate is None
            else (self.direct_manifest, candidate[0])
        )

    def materialize(self, requested_recipe_id, *, record_selection=True):
        self._prepare_definition()
        if requested_recipe_id == self.direct_manifest.recipe_id:
            if record_selection:
                self.selected_recipe_id = requested_recipe_id
            return self.baseline_kernel_cpp
        candidate = self.candidate()
        if candidate is None or requested_recipe_id != candidate[0].recipe_id:
            reason = self.candidate_failure or "recipe is absent from this definition"
            raise TaichiRuntimeError(
                "requested sparse traversal recipe cannot be materialized: " + reason
            )
        if record_selection:
            self.selected_recipe_id = requested_recipe_id
        return candidate[1]


def _offload_fusion_group_candidates(tasks, *, limit=64):
    """Enumerate complete, disjoint phase-fusion choices in useful order."""

    tasks = tuple(tasks)
    result = []
    seen = set()

    def visit(index, groups):
        if len(result) >= limit:
            return
        if index == len(tasks):
            if groups and groups not in seen:
                seen.add(groups)
                result.append(groups)
            return
        for size in (4, 3, 2):
            end = index + size
            if end <= len(tasks) and all(
                task.task_kind == "range_for" for task in tasks[index:end]
            ):
                visit(end, groups + (tuple(range(index, end)),))
        visit(index + 1, groups)

    visit(0, ())
    return tuple(result)


def _graph_offload_disjoint_pairs(args):
    names = tuple(
        sorted(
            {arg.name for arg in args if getattr(arg, "tag", None) == ArgKind.NDARRAY}
        )
    )
    return tuple(itertools.combinations(names, 2))


def _graph_offload_fusion_recipe_manifest(
    plan,
    manifests,
    args,
    label,
    strategy,
    *,
    memory_disjoint_pairs=(),
):
    lineage = plan.materialized_task_lineage
    physical_stages = tuple(
        {
            "name": f"offload_{index}_{manifest.task_type}",
            "kind": manifest.task_type,
            "source_task_logical_ids": lineage[index],
            "manifest": asdict(manifest),
        }
        for index, manifest in enumerate(manifests)
    )
    return _GraphOffloadFusionRecipeManifest.from_payload(
        {
            "strategy": strategy,
            "dispatch_label": label,
            "symbolic_abi": _graph_memory_symbolic_abi(args),
            "semantic_kernel_identity": plan.semantic_kernel_identity,
            "offload_plan_identity": plan.identity,
            "offload_compilation_identity": plan.compilation_identity,
            "offload_plan": plan.stable_payload,
            "materialized_tasks": tuple(asdict(task) for task in manifests),
            "source_task_lineage": lineage,
            "fusion_groups": plan.fusion_groups,
            "memory_disjoint_pairs": tuple(memory_disjoint_pairs),
            "physical_stages": physical_stages,
        }
    )


class _GraphOffloadFusionRecipeSource:
    """Graph-owned compiler-IR topology domain for one semantic dispatch."""

    def __init__(
        self, kernel_fn, args, label, baseline_kernel_cpp, manifests, template_args=None
    ):
        self.kernel_fn = kernel_fn
        self.template_args = None if template_args is None else dict(template_args)
        self.args = tuple(args)
        self.label = label
        self.baseline_kernel_cpp = baseline_kernel_cpp
        self.baseline_manifests = tuple(manifests)
        self.baseline_plan = None
        self.direct_manifest = None
        self.selected_recipe_id = ""
        self._recipe_source_key = ""
        self._definition_lock = threading.Lock()
        self._candidates = None
        self._candidate_failures = {}
        self._candidate_lock = threading.Lock()

    @classmethod
    def try_create(
        cls, kernel_fn, args, label, baseline_kernel_cpp, template_args, task_facts=None
    ):
        if impl.current_cfg().arch != _ti_core.Arch.cuda:
            return None
        if isinstance(kernel_fn, kernel_impl._OffloadExecutionPlanBinding):
            return None
        if not hasattr(kernel_fn, "with_launch_policy"):
            return None
        from taichi_forge.graph._recipes.task_facts import GraphKernelTaskFacts

        try:
            facts = (task_facts or GraphKernelTaskFacts(baseline_kernel_cpp)).snapshot
        except (RuntimeError, TaichiRuntimeError):
            return None
        # Every fusion candidate needs consecutive range-for tasks. Do not
        # retain bound methods or template owners for an impossible domain.
        if not facts.fusible_ranges:
            return None
        return cls(kernel_fn, args, label, baseline_kernel_cpp, facts.manifests, template_args)

    def _prepare_definition(self):
        if self.direct_manifest is not None:
            return
        with self._definition_lock:
            if self.direct_manifest is not None:
                return
            from taichi_forge.lang._offload_execution_plan import (
                _OffloadExecutionPlan,
            )

            plan = _OffloadExecutionPlan.from_task_manifests(self.baseline_manifests)
            direct_manifest = _graph_offload_fusion_recipe_manifest(
                plan,
                self.baseline_manifests,
                self.args,
                self.label,
                "direct",
            )
            self.baseline_plan = plan
            self.direct_manifest = direct_manifest
            if not self.selected_recipe_id:
                self.selected_recipe_id = direct_manifest.recipe_id

    def _build_candidate(self, groups):
        from taichi_forge.lang._offload_execution_plan import (
            _bind_offload_execution_plan,
        )

        self._prepare_definition()
        plan = self.baseline_plan.with_fused_task_groups(*groups)
        binding = _bind_offload_execution_plan(self.kernel_fn, plan)
        kernel_cpp = gen_cpp_kernel(
            binding, self.args, template_args=self.template_args
        )
        manifests = _kernel_task_manifests(kernel_cpp)
        plan.validate_materialization(manifests)
        manifest = _graph_offload_fusion_recipe_manifest(
            plan,
            manifests,
            self.args,
            self.label,
            "bounded_pointwise_phase_fusion",
            memory_disjoint_pairs=_graph_offload_disjoint_pairs(self.args),
        )
        return (
            manifest,
            kernel_cpp,
            tuple(tuple(pair) for pair in manifest.to_dict()["memory_disjoint_pairs"]),
        )

    def candidates(self):
        if self._candidates is not None:
            return self._candidates
        with self._candidate_lock:
            if self._candidates is not None:
                return self._candidates
            candidates = []
            try:
                self._prepare_definition()
                groups_domain = _offload_fusion_group_candidates(
                    self.baseline_plan.tasks
                )
                for groups in groups_domain:
                    try:
                        candidates.append(self._build_candidate(groups))
                    except (
                        ValueError,
                        RuntimeError,
                        TaichiCompilationError,
                        TaichiRuntimeError,
                    ) as error:
                        self._candidate_failures[groups] = (
                            str(error).strip() or type(error).__name__
                        )
            except (
                ValueError,
                RuntimeError,
                TaichiCompilationError,
                TaichiRuntimeError,
            ) as error:
                self._candidate_failures[()] = (
                    str(error).strip() or type(error).__name__
                )
            self._candidates = tuple(candidates)
            return self._candidates

    @property
    def candidate_failure(self):
        self.candidates()
        return "; ".join(
            f"{key or 'domain'}: {value}"
            for key, value in self._candidate_failures.items()
        )

    def manifests(self):
        candidates = self.candidates()
        if not candidates:
            return ()
        return (self.direct_manifest, *(candidate[0] for candidate in candidates))

    def materialize(self, requested_recipe_id, *, record_selection=True):
        self._prepare_definition()
        if requested_recipe_id == self.direct_manifest.recipe_id:
            if record_selection:
                self.selected_recipe_id = requested_recipe_id
            return self.baseline_kernel_cpp, ()
        candidate = next(
            (
                item
                for item in self.candidates()
                if item[0].recipe_id == requested_recipe_id
            ),
            None,
        )
        if candidate is None:
            reason = self.candidate_failure or "candidate is unsupported"
            raise TaichiRuntimeError(
                "requested Graph offload-fusion recipe cannot be materialized: "
                + reason
            )
        manifest, kernel_cpp, memory_disjoint_pairs = candidate
        if record_selection:
            self.selected_recipe_id = manifest.recipe_id
        return kernel_cpp, memory_disjoint_pairs


class _GraphBoundedRecipeSource:
    """Replayable device-bounded source with explicit physical selection."""

    def __init__(
        self,
        kernel_fn,
        args,
        *,
        extent,
        capacity,
        block_dim,
        block_mode,
        launch_state,
        template_args,
        label,
        selected_strategy,
        selected_block,
    ):
        self.kernel_fn = kernel_fn
        self.args = tuple(args)
        self.extent = extent
        self.capacity = int(capacity)
        self.block_dim = block_dim
        self.block_mode = block_mode
        self.launch_state = launch_state
        self.template_args = template_args
        self.label = label
        self.selected_strategy = selected_strategy
        self.selected_block = None if selected_block is None else int(selected_block)
        self._recipe_group_key = ""

    def materialize(self, builder, strategy):
        try:
            route, update_policy = {
                "logical_exact": ("auto", "auto"),
                "adaptive_per_node": ("device_update", "per_node"),
                "adaptive_grouped": ("device_update", "grouped_stateful"),
                "masked_capacity": ("masked_capacity", "auto"),
            }[strategy]
        except KeyError as error:
            raise TaichiRuntimeError(
                f"unknown complete Graph bounded strategy {strategy!r}"
            ) from error
        return builder.dispatch_bounded(
            self.kernel_fn,
            *self.args,
            extent=self.extent,
            capacity=self.capacity,
            block_dim=self.block_dim,
            block_mode=self.block_mode,
            physical_grid="auto",
            launch_state=self.launch_state,
            template_args=self.template_args,
            label=self.label,
            _recipe_route=route,
            _recipe_update_policy=update_policy,
            _register_recipe_source=False,
        )
