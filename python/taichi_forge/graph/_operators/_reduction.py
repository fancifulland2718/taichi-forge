"""Typed Graph-owned reduction recipes for offline CompileIQ selection."""

import hashlib
import json
import threading
from dataclasses import asdict, replace
from itertools import combinations

import taichi_forge as ti
from taichi_forge._lib import core as _ti_core
from taichi_forge.graph._ir import (
    GraphAccess,
    NativeCallNode,
    ReductionSemantics,
    ResourceEffect,
    SequentialRegion,
)
from taichi_forge.graph._operators._reduction_ops import reduction_backend, reduction_combiner
from taichi_forge.graph._optimization import _GraphReductionRecipeManifest, _strided_fold_layout
from taichi_forge.lang import impl
from taichi_forge.lang.exception import TaichiRuntimeError

_BLOCK_DIM = 256
_ITEMS_PER_THREAD = 4
_GENERATED_BLOCK_ITEMS = ((256, 4), (128, 4), (64, 2))


@ti.kernel
def _graph_reduce_direct_f32(
    values: ti.types.ndarray(dtype=ti.f32, ndim=1),
    output: ti.types.ndarray(dtype=ti.f32, ndim=1),
    count: ti.i32,
):
    output[0] = 0.0
    for index in range(count):
        ti.atomic_add(output[0], values[index])


@ti.kernel
def _graph_reduce_direct_i32(
    values: ti.types.ndarray(dtype=ti.i32, ndim=1),
    output: ti.types.ndarray(dtype=ti.i32, ndim=1),
    count: ti.i32,
):
    output[0] = 0
    for index in range(count):
        ti.atomic_add(output[0], values[index])


_DIRECT_KERNELS = {
    ti.f32: _graph_reduce_direct_f32,
    ti.i32: _graph_reduce_direct_i32,
}

_GENERATED_KERNELS = {}


def _strided_fold_kernel(dtype, op):
    """Portable, nonempty stripes avoid atomics, subgroup assumptions and host staging."""
    key = (dtype, op)
    if key in _GENERATED_KERNELS:
        return _GENERATED_KERNELS[key]
    combine = reduction_combiner(dtype, op)

    @ti.kernel
    def fold(
        values: ti.types.ndarray(dtype=dtype, ndim=1),
        output: ti.types.ndarray(dtype=dtype, ndim=1),
        count: ti.i32,
        lanes: ti.i32,
    ):
        for lane in range(lanes):
            index = lane
            value = values[index]
            # Check before incrementing: count may be INT32_MAX.
            while index < count - lanes:
                index += lanes
                value = combine(value, values[index])
            output[lane] = value

    _GENERATED_KERNELS[key] = fold
    return fold


def _generated_reduction_kernels(dtype, block_dim, items_per_thread):
    """Build a coalesced warp-shuffle kernel pair for a topology point."""

    key = (dtype, int(block_dim), int(items_per_thread))
    cached = _GENERATED_KERNELS.get(key)
    if cached is not None:
        return cached
    zero = 0.0 if dtype == ti.f32 else 0
    warp_count = block_dim // 32

    @ti.kernel
    def partial_kernel(
        values: ti.types.ndarray(dtype=dtype, ndim=1),
        partial: ti.types.ndarray(dtype=dtype, ndim=1),
        count: ti.i32,
        worker_count: ti.i32,
    ):
        ti.loop_config(block_dim=block_dim)
        for worker in range(worker_count):
            lane = worker % block_dim
            warp_lane = lane % 32
            warp_id = lane // 32
            warp_sums = ti.simt.block.SharedArray((warp_count,), dtype)
            value = zero
            for item in ti.static(range(items_per_thread)):
                index = (
                    (worker // block_dim) * block_dim * items_per_thread
                    + item * block_dim
                    + lane
                )
                if index < count:
                    value += values[index]
            value = ti.algorithms.warp_sum(value, dtype, False)
            if warp_lane == 0:
                warp_sums[warp_id] = value
            ti.simt.block.sync()
            if warp_id == 0:
                value = zero
                if warp_lane < warp_count:
                    value = warp_sums[warp_lane]
                value = ti.algorithms.warp_sum(value, dtype, False)
                if warp_lane == 0:
                    partial[worker // block_dim] = value
            # A physical block can execute several logical worker groups via
            # the backend grid-stride loop. Keep later warps from publishing
            # the next group's partials before warp zero consumes this group.
            ti.simt.block.sync()

    @ti.kernel
    def finalize_kernel(
        partial: ti.types.ndarray(dtype=dtype, ndim=1),
        output: ti.types.ndarray(dtype=dtype, ndim=1),
        partial_count: ti.i32,
    ):
        ti.loop_config(block_dim=block_dim)
        for lane in range(block_dim):
            warp_lane = lane % 32
            warp_id = lane // 32
            warp_sums = ti.simt.block.SharedArray((warp_count,), dtype)
            value = zero
            index = lane
            while index < partial_count:
                value += partial[index]
                index += block_dim
            value = ti.algorithms.warp_sum(value, dtype, False)
            if warp_lane == 0:
                warp_sums[warp_id] = value
            ti.simt.block.sync()
            if warp_id == 0:
                value = zero
                if warp_lane < warp_count:
                    value = warp_sums[warp_lane]
                value = ti.algorithms.warp_sum(value, dtype, False)
                if warp_lane == 0:
                    output[0] = value

    cached = (partial_kernel, finalize_kernel)
    _GENERATED_KERNELS[key] = cached
    return cached


def _canonical_hash(value):
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _require_symbolic_ndarray(value, role, arg_kind):
    if getattr(value, "tag", None) != arg_kind:
        raise TypeError(f"Graph reduction {role} must be a symbolic ndarray")
    if int(getattr(value, "field_dim", -1)) != 1:
        raise ValueError(f"Graph reduction {role} must be one-dimensional")
    if tuple(getattr(value, "element_shape", ())):
        raise TypeError(f"Graph reduction {role} must contain scalar elements")
    return value


class _GraphReductionRecipeSource:
    """Shared typed semantics with backend-specific physical candidates."""

    def __init__(
        self,
        values,
        output,
        count,
        *,
        operation,
        absolute_tolerance,
        relative_tolerance,
        indices=None,
    ):
        from taichi_forge.graph._graph import ArgKind

        arch = impl.current_cfg().arch
        values = _require_symbolic_ndarray(values, "input", ArgKind.NDARRAY)
        output = _require_symbolic_ndarray(output, "output", ArgKind.NDARRAY)
        if indices is not None:
            from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active

            if is_fwd_mode_active() or is_tape_active():
                raise TaichiRuntimeError("Graph extremum location does not support automatic differentiation")
            _require_symbolic_ndarray(indices, "indices", ArgKind.NDARRAY)
            if indices.dtype() != ti.i32:
                raise TypeError("Graph reduction indices must have dtype i32")
        if values.name == output.name:
            raise ValueError("Graph reduction input and output must be distinct")
        dtype = values.dtype()
        if dtype not in (ti.i32, ti.u32, ti.f32, ti.i64, ti.u64, ti.f64) or output.dtype() != dtype:
            raise TypeError("Graph reduction input/output must share a 32- or 64-bit integer or floating dtype")
        self.backend = reduction_backend(dtype, operation)
        identity, associativity, order, determinism = ReductionSemantics.properties(operation, str(dtype))
        if determinism == "within_tolerance" and (absolute_tolerance is None or relative_tolerance is None):
            raise ValueError(f"{dtype} Graph reduction requires explicit absolute_tolerance and relative_tolerance")
        for role, value in (("absolute_tolerance", absolute_tolerance), ("relative_tolerance", relative_tolerance)):
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
                raise TypeError(f"Graph reduction {role} must be a number")
        semantics = ReductionSemantics(
            operation=operation,
            dtype=str(dtype),
            count=count,
            identity=identity,
            associativity=associativity,
            reduction_order=order,
            determinism=determinism,
            absolute_tolerance=0.0 if absolute_tolerance is None else absolute_tolerance,
            relative_tolerance=0.0 if relative_tolerance is None else relative_tolerance,
            input=values.name,
            output=output.name,
            indices=None if indices is None else indices.name,
        )
        self._cuda_sum = arch == _ti_core.Arch.cuda and operation == "sum" and dtype in _DIRECT_KERNELS
        self.values = values
        self.output = output
        self.indices = indices
        self.ports = (values, output) if indices is None else (values, output, indices)
        self.dtype = dtype
        self.semantics = semantics
        reduction_threads = (count + _ITEMS_PER_THREAD - 1) // _ITEMS_PER_THREAD
        self.partial_count = (reduction_threads + _BLOCK_DIM - 1) // _BLOCK_DIM
        self.worker_count = self.partial_count * _BLOCK_DIM
        digest = _canonical_hash(semantics.to_dict())[:16]
        self.prefix = f"__ti_graph_reduce_{digest}"
        self.selected_recipe_id = ""
        self.selected_strategy = ""
        self._manifests = None
        self._recipe_specs = {}
        self._manifest_lock = threading.Lock()

    @property
    def semantic_root(self):
        return SequentialRegion(
            (
                NativeCallNode(
                    name="typed_graph_reduction",
                    effects=(
                        ResourceEffect(self.values.name, GraphAccess.READ),
                        *(ResourceEffect(port.name, GraphAccess.WRITE) for port in self.ports[1:]),
                    ),
                    bindings=(),
                    opaque=False,
                    reduction_semantics=self.semantics,
                ),
            ),
            name="graph",
        )

    @property
    def selected_physical_dispatches(self):
        if not self.selected_recipe_id:
            return 1
        return self._recipe_specs.get(
            self.selected_recipe_id,
            {"levels": 1},
        )["levels"]

    def _symbolic_arguments(self, suffix=""):
        from taichi_forge.graph._graph import Arg, ArgKind

        suffix = f"_{suffix}" if suffix else ""
        partial = Arg(
            ArgKind.NDARRAY,
            f"{self.prefix}_partial{suffix}",
            self.dtype,
            ndim=1,
        )
        count = Arg(ArgKind.SCALAR, f"{self.prefix}_count{suffix}", ti.i32)
        worker_count = Arg(
            ArgKind.SCALAR,
            f"{self.prefix}_worker_count{suffix}",
            ti.i32,
        )
        partial_count = Arg(
            ArgKind.SCALAR,
            f"{self.prefix}_partial_count{suffix}",
            ti.i32,
        )
        return partial, count, worker_count, partial_count

    def _stage(self, name, kernel_cpp):
        from taichi_forge.graph._graph import _kernel_task_manifests

        tasks = []
        for task in _kernel_task_manifests(kernel_cpp):
            stable = asdict(task)
            # These three identifiers intentionally include the Python kernel
            # counter and therefore depend on unrelated import/definition
            # order. They remain available through the raw compiler task
            # manifest, but cannot participate in a reconstructible recipe ID.
            for volatile_name in (
                "task_id",
                "logical_task_id",
                "task_name",
            ):
                stable.pop(volatile_name, None)
            tasks.append(stable)
        return {
            "name": name,
            "dispatch_count": 1,
            "tasks": tasks,
        }

    def _indexed_stages(self, lanes, count, width, partial, origins):
        from taichi_forge.graph._operators._arg_reduction import indexed_kernels

        fold, merge = indexed_kernels(self.dtype, self.semantics.operation)
        if lanes > 1:
            yield fold, (self.values, partial, origins, count, width)
            yield merge, (partial, origins, self.output, self.indices)
        else:
            yield fold, (self.values, self.output, self.indices, count, width)

    def _prepare_manifests(self):
        if self._manifests is not None:
            return
        with self._manifest_lock:
            if self._manifests is not None:
                return
            from taichi_forge.graph._graph import gen_cpp_kernel

            semantics = self.semantics.to_dict()
            symbolic_abi = [
                {
                    "name": value.name,
                    "kind": "ndarray",
                    "dtype": str(value.dtype()),
                    "rank": int(value.field_dim),
                    "element_shape": list(value.element_shape),
                }
                for value in self.ports
            ]
            if not self._cuda_sum:
                lanes, topology, workspace = _strided_fold_layout(self.semantics)
                partial, count, width, _ = self._symbolic_arguments("fold")
                if self.indices is not None:
                    from taichi_forge.graph._graph import Arg, ArgKind

                    origins = Arg(ArgKind.NDARRAY, f"{self.prefix}_origins", ti.i32, ndim=1)
                    calls = self._indexed_stages(lanes, count, width, partial, origins)
                else:
                    fold = _strided_fold_kernel(self.dtype, self.semantics.operation)
                    pairs = [(self.values, partial), (partial, self.output)] if lanes > 1 else [(self.values, self.output)]
                    calls = ((fold, (src, dst, count, width)) for src, dst in pairs)
                stages = [
                    self._stage(f"fold_{i}", gen_cpp_kernel(kernel, args))
                    for i, (kernel, args) in enumerate(calls)
                ]
                manifest = _GraphReductionRecipeManifest.from_payload(
                    {
                        "strategy": "strided_fold",
                        "semantics": semantics,
                        "symbolic_abi": symbolic_abi,
                        "topology": topology,
                        "physical_stages": stages,
                        "workspace": workspace,
                    }
                )
                self._recipe_specs[manifest.recipe_id] = dict(levels=len(stages), lanes=lanes)
                self.selected_recipe_id = manifest.recipe_id
                self.selected_strategy = manifest.strategy
                self._manifests = (manifest,)
                return
            _, count, _, _ = self._symbolic_arguments("direct")
            direct_cpp = gen_cpp_kernel(_DIRECT_KERNELS[self.dtype], (self.values, self.output, count))
            element_bytes = _ti_core.data_type_size(self.dtype)
            direct_manifest = _GraphReductionRecipeManifest.from_payload(
                {
                    "strategy": "direct_atomic_tls",
                    "semantics": semantics,
                    "symbolic_abi": symbolic_abi,
                    "topology": {
                        "kind": "direct_atomic_tls",
                        "block_dim": 0,
                        "items_per_thread": 1,
                        "levels": 1,
                        "load": "scalar_coalesced",
                        "in_block_reduction": "tls_atomic",
                    },
                    "physical_stages": [self._stage("direct_atomic_tls", direct_cpp)],
                    "workspace": {
                        "ownership": "none",
                        "exclusive_submission": False,
                        "elements": 0,
                        "bytes": 0,
                    },
                }
            )
            manifests = [direct_manifest]
            self._recipe_specs[direct_manifest.recipe_id] = {
                "strategy": "direct_atomic_tls",
                "block_dim": 0,
                "items_per_thread": 1,
                "levels": 1,
                "partial_counts": (),
            }
            for block_dim, items_per_thread in _GENERATED_BLOCK_ITEMS:
                tag = f"b{block_dim}_i{items_per_thread}"
                partial, stage_count, worker_count, partial_count = (
                    self._symbolic_arguments(tag)
                )
                first_count = (
                    self.semantics.count + items_per_thread - 1
                ) // items_per_thread
                first_partial_count = (first_count + block_dim - 1) // block_dim
                first_worker_count = first_partial_count * block_dim
                partial_kernel, finalize = _generated_reduction_kernels(
                    self.dtype,
                    block_dim,
                    items_per_thread,
                )
                partial_cpp = gen_cpp_kernel(
                    partial_kernel,
                    (self.values, partial, stage_count, worker_count),
                )
                finalize_cpp = gen_cpp_kernel(
                    finalize,
                    (partial, self.output, partial_count),
                )
                topology = {
                    "kind": "block_partial_finalize",
                    "block_dim": block_dim,
                    "items_per_thread": items_per_thread,
                    "levels": 2,
                    "load": "scalar_coalesced",
                    "in_block_reduction": "warp_shuffle_shared_finalize",
                }
                manifest = _GraphReductionRecipeManifest.from_payload(
                    {
                        "strategy": "block_partial_finalize",
                        "semantics": semantics,
                        "symbolic_abi": symbolic_abi,
                        "topology": topology,
                        "physical_stages": [
                            self._stage(f"map_partial_{tag}", partial_cpp),
                            self._stage(f"finalize_{tag}", finalize_cpp),
                        ],
                        "workspace": {
                            "ownership": "graph_instance",
                            "exclusive_submission": True,
                            "elements": first_partial_count,
                            "bytes": first_partial_count * element_bytes,
                        },
                    }
                )
                manifests.append(manifest)
                self._recipe_specs[manifest.recipe_id] = {
                    "strategy": manifest.strategy,
                    "block_dim": block_dim,
                    "items_per_thread": items_per_thread,
                    "levels": 2,
                    "partial_counts": (first_partial_count,),
                    "worker_counts": (first_worker_count,),
                }

                if (block_dim, items_per_thread) == (
                    _BLOCK_DIM,
                    _ITEMS_PER_THREAD,
                ) and first_partial_count > block_dim:
                    second_partial_count = (
                        first_partial_count + block_dim * items_per_thread - 1
                    ) // (block_dim * items_per_thread)
                    second_worker_count = second_partial_count * block_dim
                    partial_two, count_two, worker_two, final_two = (
                        self._symbolic_arguments(tag + "_l2")
                    )
                    partial_two_cpp = gen_cpp_kernel(
                        partial_kernel,
                        (partial, partial_two, count_two, worker_two),
                    )
                    hierarchical_finalize_cpp = gen_cpp_kernel(
                        finalize,
                        (partial_two, self.output, final_two),
                    )
                    hierarchical = _GraphReductionRecipeManifest.from_payload(
                        {
                            "strategy": "hierarchical_partial_finalize",
                            "semantics": semantics,
                            "symbolic_abi": symbolic_abi,
                            "topology": {
                                **topology,
                                "kind": "hierarchical_partial_finalize",
                                "levels": 3,
                            },
                            "physical_stages": [
                                self._stage(
                                    f"map_partial_{tag}",
                                    partial_cpp,
                                ),
                                self._stage(
                                    f"hierarchical_partial_{tag}",
                                    partial_two_cpp,
                                ),
                                self._stage(
                                    f"finalize_hierarchical_{tag}",
                                    hierarchical_finalize_cpp,
                                ),
                            ],
                            "workspace": {
                                "ownership": "graph_instance",
                                "exclusive_submission": True,
                                "elements": (
                                    first_partial_count + second_partial_count
                                ),
                                "bytes": (first_partial_count + second_partial_count)
                                * element_bytes,
                            },
                        }
                    )
                    manifests.append(hierarchical)
                    self._recipe_specs[hierarchical.recipe_id] = {
                        "strategy": hierarchical.strategy,
                        "block_dim": block_dim,
                        "items_per_thread": items_per_thread,
                        "levels": 3,
                        "partial_counts": (
                            first_partial_count,
                            second_partial_count,
                        ),
                        "worker_counts": (
                            first_worker_count,
                            second_worker_count,
                        ),
                    }
            self._manifests = tuple(manifests)
            if not self.selected_recipe_id:
                self.selected_recipe_id = direct_manifest.recipe_id
                self.selected_strategy = direct_manifest.strategy

    def manifests(self):
        self._prepare_manifests()
        return self._manifests

    def memory_contracts(self):
        return dict(
            memory_layout_requirements=tuple(
                (
                    port.name,
                    self.semantics.count if i == 0 else 1,
                    _ti_core.data_type_size(port.dtype()),
                    _ti_core.data_type_alignment(port.dtype()),
                )
                for i, port in enumerate(self.ports)
            ),
            memory_disjoint_pairs=tuple(combinations((port.name for port in self.ports), 2)),
        )

    def materialize(
        self,
        builder,
        requested_recipe_id=None,
        *,
        label=None,
        record_selection=True,
    ):
        if self.indices is not None:
            # Fixed-only graphs can publish an empty public binding. Reject
            # undersized managed and private arrays before compiling any stage.
            for port, required in zip(self.ports, (self.semantics.count, 1, 1)):
                owner = builder._runtime_graph_fixed_args.get(port.name)
                if owner is not None and owner.shape[0] < required:
                    raise ValueError(f"Graph extremum capacity for {port.name!r} must be at least {required}")
        self._prepare_manifests()
        manifest_by_id = {manifest.recipe_id: manifest for manifest in self._manifests}
        if requested_recipe_id is None:
            manifest = self._manifests[0]
        else:
            try:
                manifest = manifest_by_id[requested_recipe_id]
            except KeyError as error:
                raise TaichiRuntimeError(
                    "requested Graph reduction recipe is absent from this typed "
                    "definition"
                ) from error

        sequence = builder.create_sequential()
        recipe_spec = self._recipe_specs[manifest.recipe_id]
        label = "" if label is None else str(label)
        if self.indices is not None:
            lanes = recipe_spec["lanes"]
            count = sequence._bind_internal_scalar(f"{self.prefix}_count", ti.i32, self.semantics.count)
            width = sequence._bind_internal_scalar(f"{self.prefix}_width", ti.i32, lanes)
            partial = origins = None
            if lanes > 1:
                partial = sequence.private_ndarray(f"{self.prefix}_partial", self.dtype, lanes, exclusive_submission=True)
                origins = sequence.private_ndarray(f"{self.prefix}_origins", ti.i32, lanes, exclusive_submission=True)
            for i, (kernel, args) in enumerate(self._indexed_stages(lanes, count, width, partial, origins)):
                sequence.dispatch(kernel, *args, label=f"{label or 'graph_arg_reduction'}/fold_{i}")
        elif manifest.strategy == "strided_fold":
            fold = _strided_fold_kernel(self.dtype, self.semantics.operation)
            lanes = recipe_spec["lanes"]
            prefix = label or "graph_reduction"
            count = sequence._bind_internal_scalar(f"{self.prefix}_count", ti.i32, self.semantics.count)
            source = self.values
            if lanes > 1:
                partial = sequence.private_ndarray(
                    f"{self.prefix}_partial", self.dtype, lanes, exclusive_submission=True
                )
                width = sequence._bind_internal_scalar(f"{self.prefix}_width", ti.i32, lanes)
                sequence.dispatch(fold, source, partial, count, width, label=f"{prefix}/partial")
                source, count = partial, width
            one = sequence._bind_internal_scalar(f"{self.prefix}_one", ti.i32, 1)
            sequence.dispatch(fold, source, self.output, count, one, label=f"{prefix}/finalize")
        elif manifest.strategy == "direct_atomic_tls":
            _, count, _, _ = self._symbolic_arguments("direct")
            count = sequence._bind_internal_scalar(
                count.name,
                ti.i32,
                self.semantics.count,
            )
            sequence.dispatch(
                _DIRECT_KERNELS[self.dtype],
                self.values,
                self.output,
                count,
                label=f"{label}/direct" if label else "graph_reduction/direct",
            )
        else:
            block_dim = recipe_spec["block_dim"]
            items_per_thread = recipe_spec["items_per_thread"]
            partial_kernel, finalize = _generated_reduction_kernels(
                self.dtype,
                block_dim,
                items_per_thread,
            )
            current_values = self.values
            current_count = self.semantics.count
            tag = f"b{block_dim}_i{items_per_thread}"
            for level, (partial_count_value, worker_count_value) in enumerate(
                zip(
                    recipe_spec["partial_counts"],
                    recipe_spec["worker_counts"],
                ),
                start=1,
            ):
                partial, count, worker_count, _ = self._symbolic_arguments(
                    f"{tag}_l{level}"
                )
                partial = sequence.private_ndarray(
                    partial.name,
                    self.dtype,
                    partial_count_value,
                    exclusive_submission=True,
                )
                count = sequence._bind_internal_scalar(
                    count.name,
                    ti.i32,
                    current_count,
                )
                worker_count = sequence._bind_internal_scalar(
                    worker_count.name,
                    ti.i32,
                    worker_count_value,
                )
                sequence.dispatch(
                    partial_kernel,
                    current_values,
                    partial,
                    count,
                    worker_count,
                    label=(
                        f"{label}/partial:{level}"
                        if label
                        else f"graph_reduction/partial:{level}"
                    ),
                )
                current_values = partial
                current_count = partial_count_value
            _, _, _, final_count = self._symbolic_arguments(tag + "_final")
            final_count = sequence._bind_internal_scalar(
                final_count.name,
                ti.i32,
                current_count,
            )
            sequence.dispatch(
                finalize,
                current_values,
                self.output,
                final_count,
                label=f"{label}/finalize" if label else "graph_reduction/finalize",
            )

        start = len(builder._pending_ir_nodes)
        builder.append(sequence)
        contracts = self.memory_contracts()
        for index in range(start, len(builder._pending_ir_nodes)):
            node = builder._pending_ir_nodes[index]
            builder._pending_ir_nodes[index] = replace(node, **contracts)
        if record_selection:
            self.selected_recipe_id = manifest.recipe_id
            self.selected_strategy = manifest.strategy

        return manifest


def append_typed_graph_reduction(
    builder,
    values,
    output,
    *,
    count,
    capacity=None,
    op="sum",
    indices=None,
    absolute_tolerance=None,
    relative_tolerance=None,
    label=None,
    requested_recipe_id=None,
):
    source = _GraphReductionRecipeSource(
        values,
        output,
        count if capacity is None else capacity,
        operation=op,
        indices=indices,
        absolute_tolerance=absolute_tolerance,
        relative_tolerance=relative_tolerance,
    )
    if capacity is not None:
        from ._bounded_reduction import append_bounded_reduction

        append_bounded_reduction(builder, source, count, label)
    else:
        source.materialize(builder, requested_recipe_id, label=label)
    return source


__all__ = []
