"""One workgroup per variable prefix, with no persistent scratch bindings."""

from dataclasses import replace
from functools import lru_cache

import taichi_forge as ti
from taichi_forge.graph._ir import BoundedDomain
from taichi_forge.lang import impl
from taichi_forge.lang.exception import TaichiRuntimeError

from ._reduction_ops import indexed_combiner, partition_identity, reduction_combiner


@lru_cache(maxsize=None)
def _prefix_kernel(dtype, op, indexed, width):
    initial = partition_identity(dtype, op)
    combine = indexed_combiner(dtype, op) if indexed else reduction_combiner(dtype, op)

    @ti.func
    def stripe(values: ti.template(), n, lane):
        best, origin = initial(), ti.i32(-1)
        index = lane
        if index < n:
            if ti.static(indexed):
                best, origin = combine(best, origin, values[index], index)
            else:
                best = values[index]
            # Prove the next index is in range before adding, even at INT32_MAX.
            while index < n - width:
                index += width
                if ti.static(indexed):
                    best, origin = combine(best, origin, values[index], index)
                else:
                    best = combine(best, values[index])
        if ti.static(width > 1):
            partials = ti.simt.block.SharedArray((width,), dtype)
            partials[lane] = best
            if ti.static(indexed):
                origins = ti.simt.block.SharedArray((width,), ti.i32)
                origins[lane] = origin
                ti.simt.block.sync()
                if lane == 0:
                    for j in range(1, ti.min(n, width)):
                        best, origin = combine(best, origin, partials[j], origins[j])
            else:
                ti.simt.block.sync()
                if lane == 0:
                    for j in range(1, ti.min(n, width)):
                        best = combine(best, partials[j])
        return best, origin

    if indexed:
        @ti.kernel
        def reduce(
            values: ti.types.ndarray(dtype, 1),
            output: ti.types.ndarray(dtype, 1),
            indices: ti.types.ndarray(ti.i32, 1),
            n: ti.i32,
        ):
            ti.loop_config(block_dim=width)
            for lane in range(width):
                result, origin = stripe(values, n, lane)
                if lane == 0:
                    output[0], indices[0] = result, origin
    else:
        @ti.kernel
        def reduce(values: ti.types.ndarray(dtype, 1), output: ti.types.ndarray(dtype, 1), n: ti.i32):
            ti.loop_config(block_dim=width)
            for lane in range(width):
                result, _ = stripe(values, n, lane)
                if lane == 0:
                    output[0] = result

    return reduce


def append_bounded_reduction(builder, source, count, label):
    from taichi_forge.graph._construction._dispatch import HostBoundedDispatchHandle, _bounded_kernel_geometry
    from taichi_forge.graph._construction._dispatch_ir import gen_cpp_kernel

    capacity, op = source.semantics.count, source.semantics.operation
    if count.name in {port.name for port in source.ports}:
        raise ValueError("Graph reduction count and arrays require distinct names")
    for port, required in zip(source.ports, (capacity, 1, 1)):
        owner = builder._runtime_graph_fixed_args.get(port.name)
        if owner is not None and owner.shape[0] < required:
            raise ValueError(f"Graph reduction capacity for {port.name!r} must be at least {required}")

    backend = source.backend
    if backend == "vulkan" and source.dtype == ti.f64:
        if not impl.get_runtime().prog.get_device_caps().get("spirv_has_int64"):
            raise TaichiRuntimeError("Vulkan f64 reduction array storage requires shaderInt64")
    width = 1 if backend == "cpu" else 64
    kernel = _prefix_kernel(source.dtype, op, source.indices is not None, width)
    args = (*source.ports, count)
    compiled = gen_cpp_kernel(kernel, args)
    if width > 1 and _bounded_kernel_geometry(compiled, backend) != width:
        raise TaichiRuntimeError("Graph prefix reduction requires one complete workgroup")

    # Retain the contract in the sequence snapshot as well as the live graph.
    # This launch always runs to publish a fresh result, including when n == 0.
    sequence = builder.create_sequential()
    sequence._record_dispatch(compiled, args, str(label or "graph_prefix_reduction"))
    sequence._ir_nodes[-1] = replace(
        sequence._ir_nodes[-1],
        bounded_domain=BoundedDomain(
            extent=count.name, capacity=capacity, count_source="host_scalar",
            physical_grid_requirement="logical_exact", block_dim=width,
        ),
        **source.memory_contracts(),
    )
    handle = HostBoundedDispatchHandle(count_name=count.name, capacity=capacity, block_dim=width, backend=backend)
    sequence._lifetime_leases.append(builder._host_count_contract(handle))
    builder.append(sequence)
