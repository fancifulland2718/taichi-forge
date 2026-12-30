"""Public Graph construction, sequential scopes and AOT snapshots."""

from contextlib import contextmanager
from dataclasses import replace
from taichi_forge._lib import core as _ti_core
from taichi_forge.graph._array_extent import private_array_shape
from taichi_forge.lang import impl, kernel_impl
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.types.primitive_types import i32, u32
from taichi_forge.graph._native import (
    BoundedPublicationTarget,
    compile_native_graph_node,
    validate_native_auto_admission,
)
from taichi_forge.graph._ir import BoundedDomain, DispatchNode, SequentialRegion
from ._arguments import Arg, ArgKind, _runtime_arg_names, flatten_args
from taichi_forge.graph._control_flow._control import (
    Sequential,
    _AOTSequentialSnapshot,
    _CompiledIfGraphNode,
    _CompiledSwitchGraphNode,
    _CompiledWhileGraphNode,
    _GraphSequentialRecipeSnapshot,
    _allocate_private_scope_prefix,
    _bind_managed_array_arguments,
    _compile_sequential_runtime_node,
    _declared_private_arguments,
    _graph_control_name,
    _graph_control_names,
    _new_sequential_region,
)
from ._dispatch import (
    BoundedDispatchHandle,
    HostBoundedDispatchHandle,
    _ActiveBoundedPublication,
    _DeviceExtentGraphContract,
    _OrderedOffsetsGraphContract,
    _backend_name,
    _bounded_dispatch_ids,
    _bounded_kernel_geometry,
    _bounded_launch_policy,
    _bounded_route,
    _cuda_bounded_update_policy,
    _normalize_bounded_physical_grid_policy,
    _prepare_bounded_dispatch_packet,
    _prepare_ordered_segment_dispatch,
    _prepare_ordered_segment_state,
    _require_bounded_symbolic_ndarray,
    _validate_vulkan_indirect_grid_capacity,
    _verify_bounded_host_range,
    _vulkan_bounded_packet_policy,
)
from ._dispatch_ir import (
    _bounded_semantic_kernel_identity,
    _compiled_dispatch_ir_nodes,
    _dispatch_ir_node,
    _new_runtime_graph_builder,
    _normalize_dispatch_label,
    gen_cpp_kernel,
)
from ._kernel_recipes import (
    _GraphBoundedRecipeSource,
    _GraphMemoryRecipeSource,
    _GraphOffloadFusionRecipeSource,
    _GraphSparseTraversalRecipeSource,
    _graph_shared_staged_contract,
)
from taichi_forge.graph._execution._runtime_nodes import (
    _CompiledCGraphNode,
    _CompiledNativeGraphNode,
    _RecordingDispatch,
    _recordable_cuda_capture,
)
from taichi_forge.graph._execution._snapshot_replay import _CompiledObservationGraphNode
from taichi_forge.graph._execution._storage import GraphOwnedNdarray, _GraphInternalNdarraySpec


class _AOTGraphBuilderPlan:
    def __init__(self):
        self._items = []
        self._runtime_arg_names = set()
        self._runtime_arg_name_sets = {}
        self._has_indirect_dispatch = False
        self._has_internal_fixed_bindings = False

    def dispatch(self, kernel_cpp, args, label=""):
        runtime_arg_names = self._share_runtime_arg_names(_runtime_arg_names(args))
        self._items.append(("dispatch", kernel_cpp, args, label, runtime_arg_names))
        self._runtime_arg_names.update(runtime_arg_names)

    def dispatch_indirect(self, kernel_cpp, args, dispatch_packet, label=""):
        runtime_arg_names = self._share_runtime_arg_names(
            (*_runtime_arg_names(args), dispatch_packet.name)
        )
        self._items.append(
            (
                "indirect",
                kernel_cpp,
                args,
                dispatch_packet,
                label,
                runtime_arg_names,
            )
        )
        self._runtime_arg_names.update(runtime_arg_names)
        self._has_indirect_dispatch = True

    def _share_runtime_arg_names(self, names):
        names = frozenset(names)
        return self._runtime_arg_name_sets.setdefault(names, names)

    @property
    def runtime_arg_names(self):
        """Return symbolic arguments recorded by the durable AOT plan.

        Low-level graph adapters historically dispatched a precompiled kernel
        directly to both ``_aot_graph_plan`` and the native graph builder.  In
        that path ``GraphBuilder.dispatch()`` cannot update its fast-path name
        cache, but the AOT plan still owns the complete symbolic argument list.
        Recovering names here keeps strict runtime validation compatible with
        those adapters without accepting genuinely unknown arguments.
        """
        return frozenset(self._runtime_arg_names)

    def mark_internal_fixed_bindings(self):
        self._has_internal_fixed_bindings = True

    def runtime_arg_names_since(self, cursor):
        if cursor < 0 or cursor > len(self._items):
            raise TaichiRuntimeError(f"Invalid AOT graph plan cursor {cursor}")
        return frozenset().union(*(item[-1] for item in self._items[cursor:]))

    def append(self, node):
        # Freeze each append at the point where the runtime builder consumes it.
        # Reusing and then mutating one Sequential between appends must not make
        # the lazily compiled AOT plan observe only its final definition.
        runtime_arg_names = self._share_runtime_arg_names(node._runtime_arg_names)
        self._items.append(
            (
                "append",
                _AOTSequentialSnapshot(node._dispatches, node._dispatch_labels),
                1,
                runtime_arg_names,
            )
        )
        self._runtime_arg_names.update(runtime_arg_names)
        self._has_indirect_dispatch = (
            self._has_indirect_dispatch or node._has_indirect_dispatch
        )

    def snapshot(self):
        items = []
        for item in self._items:
            if item[0] == "dispatch":
                _, kernel_cpp, args, label, runtime_arg_names = item
                items.append(
                    (
                        "dispatch",
                        kernel_cpp,
                        tuple(args),
                        label,
                        runtime_arg_names,
                    )
                )
            elif item[0] == "indirect":
                (
                    _,
                    kernel_cpp,
                    args,
                    dispatch_packet,
                    label,
                    runtime_arg_names,
                ) = item
                items.append(
                    (
                        "indirect",
                        kernel_cpp,
                        tuple(args),
                        dispatch_packet,
                        label,
                        runtime_arg_names,
                    )
                )
            elif item[0] == "append":
                _, node, count, runtime_arg_names = item
                items.append(
                    (
                        "append",
                        _AOTSequentialSnapshot(node._dispatches, node._dispatch_labels),
                        count,
                        runtime_arg_names,
                    )
                )
            else:
                raise TaichiRuntimeError(f"Unknown AOT graph item kind {item[0]}")

        snapshot = _AOTGraphBuilderPlan()
        # Items already share immutable sets. The frozen plan needs no copy
        # of the authoring lookup table and cannot retain obsolete entries.
        snapshot._items = tuple(items)
        snapshot._runtime_arg_names = set(self._runtime_arg_names)
        snapshot._has_indirect_dispatch = self._has_indirect_dispatch
        snapshot._has_internal_fixed_bindings = self._has_internal_fixed_bindings
        return snapshot

    def _compile(self, map_composer_max_group_size, allowed_source_groups):
        if self._has_internal_fixed_bindings:
            raise TaichiRuntimeError(
                "Module.add_graph cannot reconstruct internal fixed bindings. "
                "Use Module.add_execution_plan for supported bounded dispatches."
            )
        if self._has_indirect_dispatch:
            raise TaichiRuntimeError(
                "Graph indirect dispatch is currently JIT-only and cannot "
                "be added to an AOT module"
            )
        if (
            isinstance(map_composer_max_group_size, bool)
            or not isinstance(map_composer_max_group_size, int)
            or map_composer_max_group_size < 1
            or map_composer_max_group_size > 4
        ):
            raise TaichiRuntimeError(
                "AOT Graph map composer group size must be in [1, 4]"
            )
        builder = _ti_core.GraphBuilder()
        if map_composer_max_group_size > 1:
            builder._set_map_composer_max_group_size(map_composer_max_group_size)
        if allowed_source_groups:
            builder._set_map_composer_allowed_groups(allowed_source_groups)
        for item in self._items:
            if item[0] == "dispatch":
                _, kernel_cpp, args, label, _ = item
                builder.dispatch(kernel_cpp, args, label)
            elif item[0] == "append":
                _, node, count, _ = item
                seq = builder.create_sequential()
                node._dispatch_to(seq)
                for _ in range(count):
                    builder.seq().append(seq)
            else:
                raise TaichiRuntimeError(f"Unknown AOT graph item kind {item[0]}")
        return builder.compile()

    def compile(self, *, map_composer_max_group_size=1):
        return self._compile(map_composer_max_group_size, ())

    def _compile_map_recipes(self, source_groups):
        source_groups = tuple(
            tuple(int(item) for item in group) for group in source_groups
        )
        if not source_groups:
            raise TaichiRuntimeError("Map recipe compilation requires source groups")
        claimed = set()
        for group in source_groups:
            if len(group) < 2 or len(group) > 4 or len(set(group)) != len(group):
                raise TaichiRuntimeError(
                    "Map recipe source groups must contain two to four unique IDs"
                )
            if claimed.intersection(group):
                raise TaichiRuntimeError("Map recipe source groups must be disjoint")
            claimed.update(group)
        return self._compile(max(len(group) for group in source_groups), source_groups)

    @property
    def item_count(self):
        return len(self._items)


class _GraphAssembly:
    """Record dispatches and own the mutable state until the builder freezes it."""

    def __init__(
        self,
        *,
        _capture_recipe_sources=True,
        _explicit_map_source_groups=None,
        _map_recipe=None,
        _component_capture=None,
    ):
        self._component_capture = _component_capture
        self._disjoint_requests = []
        self._shape_requests = []
        self._aot_graph_plan = _AOTGraphBuilderPlan()
        self._aot_plan_cursor = 0
        self._explicit_map_source_groups = _explicit_map_source_groups

        self._runtime_graph_builder = _new_runtime_graph_builder(
            _explicit_map_source_groups,
            _map_recipe,
        )
        self._capture_recipe_sources = bool(_capture_recipe_sources)

        self._runtime_graph_recipe_operations = []

        # Selected physical commands survive recipe materialization, which
        # deliberately drops authoring/search sources. Retain this order only
        # for segments mixing kernels with captured backend commands.
        self._runtime_graph_recording_operations = []

        self._dispatch_count = 0
        self._runtime_graph_arg_names = set()
        self._runtime_graph_dispatches = []
        self._nodes = []
        self._pending_ir_nodes = []
        self._observation_names = set()
        self._runtime_graph_fixed_args = {}
        self._runtime_graph_lifetime_leases = []
        self._bounded_extent_contracts = {}
        self._bounded_count_contracts = {}
        self._ordered_offsets_contracts = {}
        self._runtime_graph_source_native_count = 0
        self._runtime_graph_native_action_manifests = []
        self._active_bounded_publication = None
        self._declared_private_bindings = {}
        self._private_scope_state = [0]
        self._private_scope_prefix = ""
        self._graph_memory_sources = []
        self._graph_offload_fusion_sources = []
        self._graph_sparse_traversal_sources = []
        self._graph_range_dispatch_sources = []
        self._graph_kernel_configuration_sources = []
        self._recipe_task_facts = {}
        self._graph_bounded_sources = []
        self._parallel_dispatch_groups = ()

        self._graph_reduction_sources = []
        self._graph_native_algorithm_sources = []

    @contextmanager
    def _private_recording_scope(self):
        """Isolate a complete normal recording using existing region names.

        Used for independently callable component lifecycle phases. Explicit
        resource arguments remain shared; only new private declarations and
        their child regions inherit this scope.
        """
        previous = self._private_scope_prefix
        self._private_scope_prefix = _allocate_private_scope_prefix(self)
        try:
            yield
        finally:
            self._private_scope_prefix = previous

    def private_scalar(self, name, dtype, value):
        """Bind an immutable scalar in this recording scope (not device state)."""
        from taichi_forge.graph._lowering import fixed_scalar_resource

        if not isinstance(name, str) or not name:
            raise ValueError("Graph private scalar name must be nonempty")
        if type(value) not in (bool, int, float):
            raise TypeError("Graph private scalar requires a Python numeric value")
        name = self._private_scope_prefix + name
        symbolic = Arg(ArgKind.SCALAR, name, dtype)
        fixed_scalar_resource(name, str(symbolic.dtype()), value)
        if name in self._runtime_graph_fixed_args or name in self._declared_private_bindings:
            raise TaichiRuntimeError(f"Graph private binding {name!r} is already defined")
        self._bind_internal_runtime_arg(symbolic, value)
        return symbolic

    def private_ndarray(
        self,
        name,
        dtype,
        shape,
        *,
        exclusive_submission=True,
    ):
        """Declare one Graph-instance-owned private ndarray argument."""

        if not isinstance(name, str) or not name:
            raise ValueError("Graph private ndarray name must be nonempty")
        name = self._private_scope_prefix + name
        if name in self._declared_private_bindings:
            raise TaichiRuntimeError(
                f"Graph private binding {name!r} is already defined"
            )
        shape, shape_bindings = private_array_shape(shape, self._component_capture)
        requirement = GraphOwnedNdarray(
            dtype,
            shape,
            exclusive_submission=exclusive_submission,
            shape_bindings=shape_bindings,
        )
        symbolic = Arg(
            ArgKind.NDARRAY,
            name,
            dtype,
            ndim=len(requirement.shape),
        )
        self._declared_private_bindings[name] = (symbolic, requirement)
        return symbolic

    def _bind_declared_private_args(self, args):
        for symbolic, requirement in _declared_private_arguments(
            self._declared_private_bindings, args
        ):
            self._bind_internal_runtime_arg(symbolic, requirement)

    def dispatch(self, kernel_fn, *args, template_args=None, label=None):
        label = _normalize_dispatch_label(label)
        if self._component_capture is not None:
            return self._component_capture.dispatch(self, kernel_fn, args, template_args, label)
        args = _bind_managed_array_arguments(self, args)
        kernel_cpp = gen_cpp_kernel(kernel_fn, args, template_args=template_args)
        unzipped_args = flatten_args(args)
        task_facts = None
        if impl.current_cfg().arch in (_ti_core.Arch.cuda, _ti_core.Arch.vulkan):
            from taichi_forge.graph._recipes.task_facts import GraphKernelTaskFacts

            task_facts = self._recipe_task_facts.get(kernel_cpp)
            if task_facts is None:
                task_facts = GraphKernelTaskFacts(kernel_cpp)
                self._recipe_task_facts[kernel_cpp] = task_facts
        source = _GraphMemoryRecipeSource.try_create(
            kernel_fn,
            unzipped_args,
            label,
            kernel_cpp,
            template_args,
            task_facts,
        )
        offload_source = _GraphOffloadFusionRecipeSource.try_create(
            kernel_fn,
            unzipped_args,
            label,
            kernel_cpp,
            template_args,
            task_facts,
        )
        sparse_source = _GraphSparseTraversalRecipeSource.try_create(
            kernel_fn,
            unzipped_args,
            label,
            kernel_cpp,
            template_args,
            task_facts,
        )
        from taichi_forge.graph._recipes.range_dispatch import GraphRangeDispatchSource

        range_source = (
            GraphRangeDispatchSource.try_create(
                kernel_fn, unzipped_args, label, kernel_cpp, template_args, task_facts
            )
            if self._capture_recipe_sources else None
        )
        if range_source is not None:
            range_source._recipe_source_key = f"range-dispatch:{len(self._graph_range_dispatch_sources)}"
        from taichi_forge.graph._recipes.kernel_configuration import GraphKernelConfigurationSource

        configuration_source = (
            GraphKernelConfigurationSource.try_create(
                kernel_fn, args, kernel_cpp, template_args, task_facts
            )
            if self._capture_recipe_sources else None
        )
        if configuration_source is not None:
            configuration_source._recipe_source_key = (
                f"kernel-configuration:{len(self._graph_kernel_configuration_sources)}"
            )
        contracts, layout_requirements = (), ()
        if source is not None:
            source._recipe_source_key = f"memory:{len(self._graph_memory_sources)}"
        if offload_source is not None:
            offload_source._recipe_source_key = (
                f"offload-fusion:{len(self._graph_offload_fusion_sources)}"
            )
        if sparse_source is not None:
            sparse_source._recipe_source_key = (
                f"sparse-traversal:{len(self._graph_sparse_traversal_sources)}"
            )
        self._record_dispatch(
            kernel_cpp,
            unzipped_args,
            label,
            _recipe_source=source,
            _offload_recipe_source=offload_source,
            _sparse_recipe_source=sparse_source,
            _range_recipe_source=range_source,
            _configuration_recipe_source=configuration_source,
        )
        if contracts or layout_requirements:
            self._pending_ir_nodes[-1] = replace(
                self._pending_ir_nodes[-1],
                memory_disjoint_pairs=contracts,
                memory_layout_requirements=layout_requirements,
            )
        if source is not None:
            self._graph_memory_sources.append(source)
        if offload_source is not None:
            self._graph_offload_fusion_sources.append(offload_source)
        if sparse_source is not None:
            self._graph_sparse_traversal_sources.append(sparse_source)
        if range_source is not None:
            self._graph_range_dispatch_sources.append(range_source)
        if configuration_source is not None:
            self._graph_kernel_configuration_sources.append(configuration_source)

    def reduce(
        self,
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
    ):
        """Append one typed, complete Graph reduction phase.

        Reduce a rank-one prefix into `output[0]` using sum (default), min or max.
        Supply a fixed positive `count` or a symbolic i32 `count` with positive
        `capacity`. The latter shares the graph-wide clamped count with bounded
        dispatches. Empty prefixes write zero for sums, NaN for floating
        extrema, the integer identity otherwise, and -1 for any index.
        Arrays must be disjoint and have the same i32/u32/f32 or supported
        i64/u64/f64 dtype.
        CPU, CUDA and Vulkan execute on device. Floating sums require both
        tolerances with at least one positive. Extrema prefer numbers to NaNs
        and order negative zero below positive zero. For min/max, optionally
        write the first original index to a distinct i32 indices[0], or -1
        if all candidates are NaN. A later dispatch can read both results.
        """

        from taichi_forge.graph._operators._reduction import (
            append_typed_graph_reduction,
        )

        operation_start = len(self._runtime_graph_recipe_operations)

        if capacity is not None:
            if getattr(count, "tag", None) != ArgKind.SCALAR or count.dtype() != i32:
                raise TypeError("Graph reduction with capacity requires a symbolic i32 count")
            if isinstance(capacity, bool) or not isinstance(capacity, int) or not 1 <= capacity <= 0x7FFFFFFF:
                raise ValueError("Graph reduction capacity must be an integer in [1, 2^31-1]")
        elif getattr(count, "tag", None) == ArgKind.SCALAR:
            raise ValueError("Graph reduction with a symbolic count requires capacity")
        if indices is not None:
            values, output, indices = _bind_managed_array_arguments(self, (values, output, indices))
        elif capacity is not None:
            values, output = _bind_managed_array_arguments(self, (values, output))
        self._bind_declared_private_args((values, output) if indices is None else (values, output, indices))
        source = append_typed_graph_reduction(
            self,
            values,
            output,
            count=count,
            capacity=capacity,
            op=op,
            indices=indices,
            absolute_tolerance=absolute_tolerance,
            relative_tolerance=relative_tolerance,
            label=label,
            requested_recipe_id=None,
        )
        if capacity is not None:
            # The bounded kernel and its count contract were recorded together.
            # Fixed-count recipe selection must not replace this operation.
            return self
        source._recipe_source_key = (
            f"graph_reduction:{len(self._graph_reduction_sources)}"
        )

        if self._capture_recipe_sources:
            del self._runtime_graph_recipe_operations[operation_start:]
            self._runtime_graph_recipe_operations.append(
                ("graph_reduction", source, label)
            )

        self._graph_reduction_sources.append(source)
        return self

    def device_cholesky_factor(self, a, factor, factor_status):
        """Record linalg.device_cholesky_factor on retained arrays."""
        from taichi_forge.graph._operators._device_cholesky import DeviceCholeskyFactorNode

        return self._append_native(DeviceCholeskyFactorNode(a, factor, factor_status))

    def device_cholesky_solve(self, factor, factor_status, rhs, out, status):
        """Record linalg.device_cholesky_solve without refactoring the matrix."""
        from taichi_forge.graph._operators._device_cholesky import DeviceCholeskySolveNode

        return self._append_native(DeviceCholeskySolveNode(factor, factor_status, rhs, out, status))

    def device_lu_factor(self, a, factor, perm, factor_status):
        """Record linalg.device_lu_factor on retained arrays."""
        from taichi_forge.graph._operators._device_lu import DeviceLUFactorNode

        return self._append_native(DeviceLUFactorNode(a, factor, perm, factor_status))

    def device_lu_solve(self, factor, perm, factor_status, rhs, out, status, *, transpose=False):
        """Record a normal or transposed solve using retained LU factors."""
        from taichi_forge.graph._operators._device_lu import DeviceLUSolveNode

        return self._append_native(DeviceLUSolveNode(factor, perm, factor_status, rhs, out, status, transpose))

    def device_qr_factor(self, a, factor, tau, factor_status):
        """Record compact Householder QR on retained arrays."""
        from taichi_forge.graph._operators._device_qr import DeviceQRFactorNode

        return self._append_native(DeviceQRFactorNode(a, factor, tau, factor_status))

    def device_qr_apply(self, factor, tau, factor_status, rhs, out, status, *, transpose=False):
        """Record left application of Q or its transpose."""
        from taichi_forge.graph._operators._device_qr import DeviceQRApplyNode

        return self._append_native(DeviceQRApplyNode(factor, tau, factor_status, rhs, out, status, transpose))

    def device_qr_solve(self, factor, tau, factor_status, rhs, out, workspace, status):
        """Record undamped least squares with a reusable QR factorization."""
        from taichi_forge.graph._operators._device_qr import DeviceQRSolveNode

        return self._append_native(DeviceQRSolveNode(factor, tau, factor_status, rhs, out, workspace, status))

    def device_svd_factor(self, a, u, s, v, factor_status, *, max_sweeps=32):
        """Record a thin, one-sided Jacobi SVD on retained arrays."""
        from taichi_forge.graph._operators._device_svd import DeviceSVDFactorNode

        return self._append_native(DeviceSVDFactorNode(a, u, s, v, factor_status, max_sweeps))

    def device_svd_solve(self, u, s, v, factor_status, rhs, out, rank, status, *, rcond=None):
        """Record a minimum-norm solve using read-only SVD factors."""
        from taichi_forge.graph._operators._device_svd import DeviceSVDSolveNode

        return self._append_native(DeviceSVDSolveNode(u, s, v, factor_status, rhs, out, rank, status, rcond))

    def device_eigh(self, a, values, vectors, dual, status, *, metric_factor=None, metric_status=None, max_sweeps=32):
        """Record a symmetric eigensystem, optionally using a retained Cholesky metric."""
        from taichi_forge.graph._operators._device_eigh import DeviceEighNode

        return self._append_native(DeviceEighNode(a, values, vectors, dual, status, metric_factor, metric_status,
                                                 max_sweeps))

    def device_modal_project(self, values, vectors, dual, eig_status, rhs, out, status, *, lower=None, upper=None):
        """Record a projection using the retained eigensystem and a half-open spectral interval."""
        from taichi_forge.graph._operators._device_eigh import DeviceModalProjectNode

        return self._append_native(DeviceModalProjectNode(values, vectors, dual, eig_status, rhs, out, status,
                                                         lower, upper))

    def device_grid_interpolation(
        self, cells, fractions, nodes, offsets, columns, weights, status, workspace,
        *, point_extent, node_extent, extent, basis="linear", upstream_status=None, gradient_spacing=None,
    ):
        """Record geometry.device_grid_interpolation with optional physical gradient rows."""
        from taichi_forge.graph._operators._device_grid_interpolation import DeviceGridInterpolationNode

        return self._append_native(
            DeviceGridInterpolationNode(
                cells, fractions, nodes, offsets, columns, weights, status, workspace,
                point_extent, node_extent, extent, basis, upstream_status, gradient_spacing,
            )
        )

    def device_grid_lookup(
        self, sources, queries, shifts, offsets, columns, slots, status, workspace,
        *, source_extent, query_extent, extent, upstream_status=None,
    ):
        """Record geometry.device_grid_lookup on two active integer key tables."""
        from taichi_forge.graph._operators._device_grid_lookup import DeviceGridLookupNode

        return self._append_native(
            DeviceGridLookupNode(
                sources, queries, shifts, offsets, columns, slots, status, workspace,
                source_extent, query_extent, extent, upstream_status,
            )
        )

    def device_voxel_keys(
        self, positions, groups, sources, keys, status, workspace,
        *, extent, radius, upstream_status=None,
    ):
        """Record geometry.device_voxel_keys on the active prefix."""
        from taichi_forge.graph._operators._device_voxel_keys import DeviceVoxelKeysNode

        return self._append_native(
            DeviceVoxelKeysNode(
                positions, groups, sources, keys, status, workspace,
                extent, radius, upstream_status,
            )
        )

    def device_knn(
        self, positions, groups, sources, offsets, neighbors, squared_distances, status, workspace,
        *, extent, k, source_extent=None, query=None, query_extent=None, upstream_status=None,
    ):
        """Record geometry.device_knn on the current grouped point prefixes."""
        from taichi_forge.graph._operators._device_knn import DeviceKnnNode

        return self._append_native(
            DeviceKnnNode(
                positions, groups, sources, offsets, neighbors, squared_distances, status, workspace,
                extent, k, source_extent, query, query_extent, upstream_status,
            )
        )

    def device_radius(
        self, positions, groups, sources, offsets, neighbors, status, workspace, *, extent, radius,
        radii=None, closed=True, unordered=False, source_extent=None, query=None, query_extent=None,
        query_radii=None, upstream_status=None, squared_distances=None,
    ):
        """Record geometry.device_radius with a fresh spatial directory on every run."""
        from taichi_forge.graph._operators._device_radius import DeviceRadiusNode

        return self._append_native(
            DeviceRadiusNode(
                positions, groups, sources, offsets, neighbors, status, workspace,
                extent, radius, radii, closed, unordered, source_extent, query, query_extent,
                query_radii, upstream_status, squared_distances,
            )
        )

    def device_matmul(self, a, b, out, *, transpose_a=False, transpose_b=False, alpha=1.0, beta=0.0):
        """Record linalg.device_matmul with fixed storage and coefficients."""
        from taichi_forge.graph._operators._device_matmul import DeviceMatmulNode

        return self._append_native(DeviceMatmulNode(a, b, out, transpose_a, transpose_b, alpha, beta))

    def device_fft(
        self, src, dst, workspace, *, transform="c2c", direction=None, output_scale=1.0, spatial_rank=..., auxiliary=None,
        axes=None,
    ):
        """Record linalg.device_fft with the same ordered logical axes and workspace rules."""
        from taichi_forge.graph._operators._device_fft import DeviceFftNode
        from taichi_forge.linalg._device_fft import _fft_rank

        rank = _fft_rank(spatial_rank, axes)
        selected = None if axes is None else tuple(axes)
        return self._append_native(
            DeviceFftNode(src, dst, workspace, transform, direction, output_scale, rank, auxiliary, selected)
        )

    def device_csr_box_qp(
        self, row_offsets, column_indices, values, b, lower, upper, x, gradient, limit, status, iterations, error,
        *, extent=None, orders=None, states=None, atol=1e-5, initial=None, upstream_status=None,
    ):
        """Record linalg.device_csr_box_qp with mutable CSR, bounds, seeds and budgets."""
        from taichi_forge.graph._operators._device_csr_box_qp import DeviceCSRBoxQPNode

        return self._append_native(
            DeviceCSRBoxQPNode(
                row_offsets, column_indices, values, b, lower, upper, x, gradient, limit, status,
                iterations, error, extent, orders, states, atol, initial, upstream_status,
            )
        )

    def device_csr_box_least_squares(
        self, row_offsets, column_indices, values, b, weights, lower, upper, x, gradient, scale,
        limit, status, iterations, error, *, extent, mu, atol=1e-5, initial=None
    ):
        """Record linalg.device_csr_box_least_squares with mutable bounds and optional seed."""
        from taichi_forge.graph._operators._device_csr_box_least_squares import DeviceCSRBoxLeastSquaresNode

        return self._append_native(
            DeviceCSRBoxLeastSquaresNode(
                row_offsets, column_indices, values, b, weights, lower, upper, x, gradient, scale,
                limit, status, iterations, error, extent, mu, atol, initial,
            )
        )

    def device_csr_least_squares(
        self, row_offsets, column_indices, values, b, weights, x, gradient, direction, limit,
        status, iterations, *, extent, mu, atol=1e-5
    ):
        """Record linalg.device_csr_least_squares and publish device status on every replay."""
        from taichi_forge.graph._operators._device_csr_least_squares import DeviceCSRLeastSquaresNode

        return self._append_native(
            DeviceCSRLeastSquaresNode(
                row_offsets, column_indices, values, b, weights, x, gradient, direction, limit,
                status, iterations, extent, mu, atol,
            )
        )

    def device_coo_to_csr(
        self, row_indices, column_indices, values, row_offsets, csr_columns, csr_values, status,
        *, extent, output_extent, ncols, upstream_status=None,
    ):
        """Record linalg.device_coo_to_csr for one mutable rectangular prefix."""
        from taichi_forge.graph._operators._device_coo_to_csr import DeviceCOOToCSRNode

        return self._append_native(
            DeviceCOOToCSRNode(
                row_indices, column_indices, values, row_offsets, csr_columns, csr_values, status,
                extent, output_extent, None, ncols, upstream_status, batched=False,
            )
        )

    def device_coo_pattern(
        self, row_indices, column_indices, row_offsets, columns, targets, status,
        *, extent, output_extent, ncols, upstream_status=None,
    ):
        """Record a device COO pattern build without any coefficient inputs."""
        from taichi_forge.graph._operators._device_coo_pattern import DeviceCOOPatternNode

        return self._append_native(
            DeviceCOOPatternNode(
                row_indices, column_indices, row_offsets, columns, targets, status,
                extent, output_extent, ncols, upstream_status,
            )
        )

    def device_coo_update(
        self, values, row_offsets, columns, targets, pattern_status, output_values, status,
        *, extent, pattern_extent, ncols, upstream_status=None,
    ):
        """Record a value-only refill for a previously built device pattern."""
        from taichi_forge.graph._operators._device_coo_pattern import DeviceCOOUpdateNode

        return self._append_native(
            DeviceCOOUpdateNode(
                values, row_offsets, columns, targets, pattern_status, output_values, status,
                extent, pattern_extent, ncols, upstream_status,
            )
        )

    def device_coo_to_bsr(
        self, row_indices, column_indices, values, row_offsets, bsr_columns, bsr_values, status,
        *, extent, output_extent, ncols, upstream_status=None,
    ):
        """Record linalg.device_coo_to_bsr with retained matrix records."""
        from taichi_forge.graph._operators._device_coo_to_csr import DeviceCOOToCSRNode

        return self._append_native(
            DeviceCOOToCSRNode(
                row_indices, column_indices, values, row_offsets, bsr_columns, bsr_values, status,
                extent, output_extent, None, ncols, upstream_status, batched=False, blocked=True,
            )
        )

    def device_bsr_to_csr(
        self, row_offsets, column_indices, values, csr_offsets, csr_columns, csr_values, status,
        *, extent, output_extent, ncols, upstream_status=None,
    ):
        """Record linalg.device_bsr_to_csr for a mutable block prefix."""
        from taichi_forge.graph._operators._device_bsr_to_csr import DeviceBSRToCSRNode

        return self._append_native(
            DeviceBSRToCSRNode(
                row_offsets, column_indices, values, csr_offsets, csr_columns, csr_values, status,
                extent, output_extent, ncols, upstream_status,
            )
        )

    def device_coo_batch_to_csr(
        self, row_indices, column_indices, values, row_offsets, csr_columns, csr_values, status,
        *, orders=None, states, output_states, upstream_status=None, shapes=None, ncols=None,
    ):
        """Record linalg.device_coo_batch_to_csr for independent square or rectangular slots."""
        from taichi_forge.graph._operators._device_coo_to_csr import DeviceCOOToCSRNode

        return self._append_native(
            DeviceCOOToCSRNode(
                row_indices, column_indices, values, row_offsets, csr_columns, csr_values, status,
                states, output_states, orders, ncols, upstream_status, batched=True, shapes=shapes,
            )
        )

    def device_csr_batch_box_least_squares(
        self, row_offsets, column_indices, values, b, weights, lower, upper, x, gradient, scale,
        limit, status, iterations, error, *, shapes, states, mu, atol=1e-5, initial=None, upstream_status=None,
    ):
        """Record independent box-constrained fits with optional projected initial values."""
        from taichi_forge.graph._operators._device_csr_batch_box_least_squares import DeviceCSRBatchBoxLeastSquaresNode

        return self._append_native(
            DeviceCSRBatchBoxLeastSquaresNode(
                row_offsets, column_indices, values, b, weights, lower, upper, x, gradient, scale,
                limit, status, iterations, error, shapes, states, mu, atol, initial, upstream_status,
            )
        )

    def device_csr_min_norm(
        self, row_offsets, column_indices, values, b, weights, x, scratch, metrics, limit, status, iterations,
        *, shapes, states, rtol=None, upstream_status=None,
    ):
        """Record undamped weighted minimum-norm fits over dynamic rectangular slots."""
        from taichi_forge.graph._operators._device_csr_min_norm import DeviceCSRMinNormNode

        return self._append_native(
            DeviceCSRMinNormNode(
                row_offsets, column_indices, values, b, weights, x, scratch, metrics, limit, status, iterations,
                shapes, states, rtol, upstream_status,
            )
        )

    def device_csr_batch_least_squares(
        self, row_offsets, column_indices, values, b, weights, x, gradient, direction, limit, status, iterations,
        *, shapes, states, mu, atol=1e-5, upstream_status=None,
    ):
        """Record independent weighted, damped least squares with mutable slot dimensions."""
        from taichi_forge.graph._operators._device_csr_batch_least_squares import DeviceCSRBatchLeastSquaresNode

        return self._append_native(
            DeviceCSRBatchLeastSquaresNode(
                row_offsets, column_indices, values, b, weights, x, gradient, direction, limit, status, iterations,
                shapes, states, mu, atol, upstream_status,
            )
        )

    def device_csr_batch_solve(
        self, row_offsets, column_indices, values, b, x, residual, workspace, limit, status, iterations,
        *, orders, states, method="cg", preconditioner=None, initial=None, upstream_status=None, atol=1e-5, rtol=0.0,
        restart=None, transpose=False, inverse_diagonal=None, block_cholesky=None,
    ):
        """Record a single device dispatch for the entire batch of independent systems."""
        from taichi_forge.graph._operators._device_csr_batch import DeviceCSRBatchSolveNode

        return self._append_native(
            DeviceCSRBatchSolveNode(
                row_offsets, column_indices, values, b, x, residual, workspace, limit, status, iterations,
                orders, states, method, preconditioner, initial, upstream_status, atol, rtol, restart, transpose, inverse_diagonal, block_cholesky,
            )
        )

    def device_csr_batch_matvec(
        self, row_offsets, column_indices, values, x, out, status,
        *, orders=None, states, upstream_status=None, shapes=None, transpose=False,
    ):
        """Record batched CSR products with optional per-slot upstream status."""
        from taichi_forge.graph._operators._device_csr_batch import DeviceCSRBatchMatvecNode

        return self._append_native(
            DeviceCSRBatchMatvecNode(
                row_offsets, column_indices, values, x, out, status, orders, states, upstream_status, shapes, transpose,
            )
        )

    def device_laplacian_batch_solve(
        self, src, dst, weights, b, x, removed, residual, labels, forest, workspace, limit, status, info,
        *, counts, project=False, upstream_status=None, atol=0.0, rtol=1e-5, flux=None, balance=None, boundary=None,
    ):
        """Record linalg.device_laplacian_batch_solve with independent per-slot counts and status."""
        from taichi_forge.graph._operators._device_laplacian_solve import DeviceLaplacianSolveNode

        return self._append_native(
            DeviceLaplacianSolveNode(
                src, dst, weights, b, x, removed, residual, labels, forest, workspace, limit, status, info,
                counts, project, upstream_status, atol, rtol, flux, balance, boundary, batched=True,
            )
        )

    def device_laplacian_solve(
        self, src, dst, weights, b, x, removed, residual, labels, forest, workspace, limit, status, info,
        *, extent, project=False, upstream_status=None, atol=0.0, rtol=1e-5, flux=None, balance=None, boundary=None,
    ):
        """Record linalg.device_laplacian_solve on a changing undirected edge prefix."""
        from taichi_forge.graph._operators._device_laplacian_solve import DeviceLaplacianSolveNode

        return self._append_native(
            DeviceLaplacianSolveNode(
                src, dst, weights, b, x, removed, residual, labels, forest, workspace, limit, status, info,
                extent, project, upstream_status, atol, rtol, flux, balance, boundary,
            )
        )

    def device_bsr_element_pattern(
        self, connectivity, row_offsets, columns, targets, pattern_status,
        *, extent, pattern_extent, upstream_status=None,
    ):
        """Record a shared BSR table including isolated node diagonals."""
        from taichi_forge.graph._operators._device_bsr_elements import ElementPatternNode

        return self._append_native(ElementPatternNode(
            connectivity, row_offsets, columns, targets, pattern_status, extent, pattern_extent, upstream_status,
        ))

    def device_bsr_batch_assemble(
        self, connectivity, row_offsets, columns, targets, pattern_status, local_blocks, local_loads, diagonal,
        loads, values, rhs, status, *, extent, pattern_extent, active, upstream_status=None,
    ):
        """Record batched BSR and load assembly from upper block triangles."""
        from taichi_forge.graph._operators._device_bsr_elements import ElementAssemblyNode

        return self._append_native(ElementAssemblyNode(
            connectivity, row_offsets, columns, targets, pattern_status, extent, pattern_extent, upstream_status,
            local_blocks, local_loads, diagonal, loads, values, rhs, status, active,
        ))

    def device_bsr_batch_update(
        self, values, row_offsets, columns, targets, pattern_status, output_values, status,
        *, extent, pattern_extent, ncols, active, upstream_status=None,
    ):
        """Record a shared-pattern refill with one set of contributions per slot."""
        from taichi_forge.graph._operators._device_bsr_batch import BatchUpdateNode

        return self._append_native(BatchUpdateNode(
            values, row_offsets, columns, targets, pattern_status, output_values, status,
            extent, pattern_extent, ncols, active, upstream_status,
        ))

    def device_bsr_batch_solve(
        self, row_offsets, column_indices, values, b, x, residual, workspace, limit, status, iterations,
        *, extent, active, preconditioner=None, initial=None, upstream_status=None, atol=1e-5, rtol=0.0,
    ):
        """Record independent CG or block Jacobi PCG on one shared BSR structure."""
        from taichi_forge.graph._operators._device_bsr_batch import BatchSolveNode

        return self._append_native(BatchSolveNode(
            row_offsets, column_indices, values, b, x, residual, workspace, limit, status, iterations,
            extent, active, preconditioner, initial, upstream_status, atol, rtol,
        ))

    def device_bsr_batch_dirichlet(
        self, row_offsets, column_indices, values, b, x, residual, workspace, limit, status, iterations,
        *, extent, active, fixed, prescribed, reaction, preconditioner=None, initial=None, upstream_status=None,
        atol=1e-5, rtol=0.0,
    ):
        """Record a shared BSR solve with device-side boundary data and original-equation reactions."""
        from taichi_forge.graph._operators._device_bsr_batch import BatchDirichletNode

        return self._append_native(BatchDirichletNode(
            row_offsets, column_indices, values, b, x, residual, workspace, limit, status, iterations,
            extent, active, preconditioner, initial, upstream_status, atol, rtol, fixed, prescribed, reaction,
        ))

    def device_bsr_batch_matvec(
        self, row_offsets, column_indices, values, x, out, status, *, extent, active, upstream_status=None,
    ):
        """Record a forward BSR product gated by each slot's mask and status."""
        from taichi_forge.graph._operators._device_bsr_batch import BatchMatvecNode

        return self._append_native(BatchMatvecNode(
            row_offsets, column_indices, values, x, out, status, extent, active, upstream_status,
        ))

    def device_bsr_solve(
        self, row_offsets, column_indices, values, b, x, residual, workspace, limit, status, iterations,
        *, extent, preconditioner=None, initial=None, upstream_status=None, atol=1e-5, rtol=0.0,
    ):
        """Record linalg.device_bsr_solve, refreshing block Jacobi on every submission."""
        from taichi_forge.graph._operators._device_bsr_solve import DeviceBSRSolveNode

        return self._append_native(
            DeviceBSRSolveNode(
                row_offsets, column_indices, values, b, x, residual, workspace, limit, status, iterations,
                extent, preconditioner, initial, upstream_status, atol, rtol,
            )
        )

    def device_csr_solve(
        self, row_offsets, column_indices, values, b, x, residual, workspace, limit, status, iterations,
        *, extent, method="cg", preconditioner=None, initial=None, upstream_status=None, atol=1e-5, rtol=0.0,
        restart=None, transpose=False, inverse_diagonal=None, block_cholesky=None,
    ):
        """Record linalg.device_csr_solve with mutable CSR data, seed and step budget."""
        from taichi_forge.graph._operators._device_csr_solve import DeviceCSRSolveNode

        return self._append_native(
            DeviceCSRSolveNode(
                row_offsets, column_indices, values, b, x, residual, workspace, limit, status, iterations,
                extent, method, preconditioner, initial, upstream_status, atol, rtol, restart, transpose, inverse_diagonal, block_cholesky,
            )
        )

    def device_csr_symmetric_block(
        self, a, j, h, out, status, *, a_extent, j_extent, h_extent, extent,
        a_status=None, j_status=None, h_status=None,
    ):
        """Record linalg.device_csr_symmetric_block with three independent CSR inputs."""
        from taichi_forge.graph._operators._device_csr_block import DeviceCSRBlockNode

        return self._append_native(
            DeviceCSRBlockNode(
                a, j, h, out, status, a_extent, j_extent, h_extent, extent, a_status, j_status, h_status,
            )
        )

    def device_csr_batch_symmetric_block(
        self, a, j, h, out, status, *, shapes, a_states, j_states, h_states, states, orders,
        a_status=None, j_status=None, h_status=None,
    ):
        """Record linalg.device_csr_batch_symmetric_block with live per-slot shapes."""
        from taichi_forge.graph._operators._device_csr_batch_block import DeviceCSRBatchBlockNode

        return self._append_native(
            DeviceCSRBatchBlockNode(
                a, j, h, out, status, shapes, a_states, j_states, h_states, states, orders,
                a_status, j_status, h_status,
            )
        )

    def device_csr_combine(
        self, left, right, coefficients, out, status, *, left_extent, right_extent, extent, cols,
        left_status=None, right_status=None,
    ):
        """Record linalg.device_csr_combine with two device coefficients."""
        from taichi_forge.graph._operators._device_csr_system import DeviceCSRCombineNode

        return self._append_native(
            DeviceCSRCombineNode(
                left, right, coefficients, out, status, left_extent, right_extent, extent, cols,
                left_status, right_status,
            )
        )

    def device_csr_eliminate(
        self, source, rhs, fixed, prescribed, out, out_rhs, status, *, source_extent, extent, upstream_status=None,
    ):
        """Record linalg.device_csr_eliminate with mutable boundary values and mask."""
        from taichi_forge.graph._operators._device_csr_system import DeviceCSREliminateNode

        return self._append_native(
            DeviceCSREliminateNode(
                source, rhs, fixed, prescribed, out, out_rhs, status, source_extent, extent, upstream_status,
            )
        )

    def device_csr_product(
        self, left, right, out, status, *, left_extent, right_extent, extent, left_cols, right_cols,
        transpose_left=False, transpose_right=False, left_status=None, right_status=None,
    ):
        """Record linalg.device_csr_product with mutable input prefixes."""
        from taichi_forge.graph._operators._device_csr_product import DeviceCSRProductNode

        return self._append_native(
            DeviceCSRProductNode(
                left, right, out, status, left_extent, right_extent, extent, left_cols, right_cols,
                transpose_left, transpose_right, left_status, right_status, None, False,
            )
        )

    def device_csr_gram(
        self, source, diagonal, out, status, *, source_extent, extent, cols, upstream_status=None,
    ):
        """Record linalg.device_csr_gram using one source table for both factors."""
        from taichi_forge.graph._operators._device_csr_product import DeviceCSRProductNode

        return self._append_native(
            DeviceCSRProductNode(
                source, None, out, status, source_extent, None, extent, cols, None,
                True, False, upstream_status, None, diagonal, True,
            )
        )

    def device_csr_multi_solve(
        self, row_offsets, column_indices, values, b, x, residual, workspace, limit, status, iterations,
        *, extent=None, orders=None, states=None, method="cg", restart=None, transpose=False,
        initial=None, upstream_status=None, atol=1e-5, rtol=0.0,
    ):
        """Record linalg.device_csr_multi_solve with one CSR per slot and independent columns."""
        from taichi_forge.graph._operators._device_csr_multi_solve import DeviceCSRMultiSolveNode

        return self._append_native(
            DeviceCSRMultiSolveNode(
                row_offsets, column_indices, values, b, x, residual, workspace, limit, status, iterations,
                extent, orders, states, method, restart, transpose, atol, rtol, initial, upstream_status,
            )
        )

    def device_csr_matmul(
        self, row_offsets, column_indices, values, x, out, status, *, extent, transpose=False, upstream_status=None,
        column_status=False,
    ):
        """Record linalg.device_csr_matmul with a mutable CSR prefix."""
        from taichi_forge.graph._operators._device_csr_matmul import DeviceCSRMatmulNode

        return self._append_native(
            DeviceCSRMatmulNode(
                row_offsets, column_indices, values, x, out, status, extent, upstream_status, transpose, False,
                column_status=column_status,
            )
        )

    def device_csr_batch_matmul(
        self, row_offsets, column_indices, values, x, out, status,
        *, orders=None, states, upstream_status=None, shapes=None, transpose=False, column_status=False,
    ):
        """Record linalg.device_csr_batch_matmul with independent CSR slots."""
        from taichi_forge.graph._operators._device_csr_matmul import DeviceCSRMatmulNode

        return self._append_native(
            DeviceCSRMatmulNode(
                row_offsets, column_indices, values, x, out, status, states, upstream_status, transpose, True,
                orders, shapes, column_status,
            )
        )

    def device_csr_matvec(
        self, row_offsets, column_indices, values, x, out, status, *, extent, upstream_status=None
    ):
        """Record linalg.device_csr_matvec with retained arrays and device status."""
        from taichi_forge.graph._operators._device_csr_matvec import DeviceCSRMatvecNode

        return self._append_native(
            DeviceCSRMatvecNode(
                row_offsets, column_indices, values, x, out, status, extent, upstream_status,
                transpose=False,
            )
        )

    def device_csr_transpose_matvec(
        self, row_offsets, column_indices, values, x, out, status, *, extent, upstream_status=None
    ):
        """Record linalg.device_csr_transpose_matvec with retained arrays and device status."""
        from taichi_forge.graph._operators._device_csr_matvec import DeviceCSRMatvecNode

        return self._append_native(
            DeviceCSRMatvecNode(
                row_offsets, column_indices, values, x, out, status, extent, upstream_status,
                transpose=True,
            )
        )

    def device_bsr_matvec(
        self, row_offsets, column_indices, values, x, out, status, *, extent, upstream_status=None,
        alpha=1.0, beta=0.0,
    ):
        """Record linalg.device_bsr_matvec with retained arrays and fixed coefficients."""
        from taichi_forge.graph._operators._device_csr_matvec import DeviceCSRMatvecNode

        return self._append_native(
            DeviceCSRMatvecNode(
                row_offsets, column_indices, values, x, out, status, extent, upstream_status,
                transpose=False, blocked=True, alpha=alpha, beta=beta,
            )
        )

    def device_bsr_residual(
        self, row_offsets, column_indices, values, x, rhs, out, status, *, extent, upstream_status=None,
    ):
        """Record linalg.device_bsr_residual with a retained right-hand side."""
        from taichi_forge.graph._operators._device_csr_matvec import DeviceCSRMatvecNode

        if rhs is None:
            raise TypeError("rhs must be a one-dimensional VectorNdarray")
        return self._append_native(
            DeviceCSRMatvecNode(
                row_offsets, column_indices, values, x, out, status, extent, upstream_status,
                transpose=False, blocked=True, rhs=rhs,
            )
        )

    def device_bsr_transpose_matvec(
        self, row_offsets, column_indices, values, x, out, status, *, extent, upstream_status=None
    ):
        """Record linalg.device_bsr_transpose_matvec with retained arrays and device status."""
        from taichi_forge.graph._operators._device_csr_matvec import DeviceCSRMatvecNode

        return self._append_native(
            DeviceCSRMatvecNode(
                row_offsets, column_indices, values, x, out, status, extent, upstream_status,
                transpose=True, blocked=True,
            )
        )

    def device_csr_components(
        self, row_offsets, column_indices, labels, component_ids, representatives, status,
        *, extent, component_extent, vertex_extent, upstream_status=None,
    ):
        """Record algorithms.device_csr_components for a mutable CSR edge prefix."""
        from taichi_forge.graph._operators._device_csr_components import DeviceCSRComponentsNode

        return self._append_native(
            DeviceCSRComponentsNode(
                row_offsets, column_indices, labels, component_ids, representatives, status,
                extent, component_extent, vertex_extent, upstream_status,
            )
        )

    def device_group_rows(
        self, keys, unique, offsets, members, inverse, status,
        *, extent, group_extent, member_extent, upstream_status=None,
    ):
        """Record algorithms.device_group_rows on the active prefix."""
        from taichi_forge.graph._operators._device_group_rows import DeviceGroupRowsNode

        return self._append_native(
            DeviceGroupRowsNode(
                keys, unique, offsets, members, inverse, status,
                extent, group_extent, member_extent, upstream_status,
            )
        )

    def device_segmented_coalesce(
        self, ids, offsets, values, unique_ids, output_offsets, counts, sums, inverse, status,
        *, extent, output_extent
    ):
        """Record algorithms.device_segmented_coalesce with retained arrays and extents.

        Each replay combines unsorted contributions by group and ID. Pass
        unique_ids, output_offsets and output_extent to device_segmented_match.
        """
        from taichi_forge.graph._operators._device_segmented_coalesce import DeviceSegmentedCoalesceNode

        return self._append_native(
            DeviceSegmentedCoalesceNode(
                ids, offsets, values, unique_ids, output_offsets, counts, sums, inverse, status,
                extent, output_extent
            )
        )

    def device_segmented_match(
        self, previous_ids, previous_offsets, current_ids, current_offsets, current_to_previous,
        previous_to_current, status, *, previous_extent, current_extent
    ):
        """Match stable IDs within each group using the algorithms.device_segmented_match contract.

        Replay reads both active lists and replaces both maps. Check status
        before updating caller-owned history.
        """
        from taichi_forge.graph._operators._device_segmented_match import DeviceSegmentedMatchNode

        return self._append_native(
            DeviceSegmentedMatchNode(
                previous_ids, previous_offsets, current_ids, current_offsets, current_to_previous,
                previous_to_current, status, previous_extent, current_extent
            )
        )

    def device_segmented_topk(
        self, scores, offsets, indices, output_offsets, output_extent, status, *, extent, k, largest=False
    ):
        """Select current records using the algorithms.device_segmented_topk contract.

        Fix k and direction at construction. Each replay reads fresh scores,
        segment boundaries and input extent and replaces the packed results.
        """
        from taichi_forge.graph._operators._device_segmented_topk import DeviceSegmentedTopKNode

        return self._append_native(
            DeviceSegmentedTopKNode(scores, offsets, indices, output_offsets, output_extent, status, extent, k, largest)
        )

    def expand_counts(self, counts, offsets, output_extent, status, *, extent, sources=None, ordinals=None):
        """Expand current counts using the algorithms.expand_counts contract.

        Each replay uses the current input extent and publishes a separate
        record extent. Supply both sources and ordinals for reverse lookup.
        """
        from taichi_forge.graph._operators._expand_counts import ExpandCountsNode

        return self._append_native(ExpandCountsNode(counts, offsets, output_extent, status, extent, sources, ordinals))

    def device_gather(self, values, indices, output, output_extent, status, *, source_extent, index_extent):
        """Record algorithms.device_gather with fixed arrays and mutable lengths.

        The graph validates the entire active index prefix before copying any
        column. Downstream operators can consume output_extent directly.
        """
        from taichi_forge.algorithms._operations._device_indexed import columns
        from taichi_forge.graph._operators._device_gather import DeviceGatherNode

        return self._append_native(
            DeviceGatherNode(columns(values), indices, columns(output), output_extent, status, source_extent, index_extent)
        )

    def device_scatter_sum(
        self, values, indices, output, output_extent, status, *, contribution_extent, target_extent
    ):
        """Record algorithms.device_scatter_sum with device-published counts.

        Each submission clears the outputs and validates all active records
        before the first indexed write. Consume output_extent downstream.
        """
        from taichi_forge.algorithms._operations._device_indexed import columns
        from taichi_forge.graph._operators._device_scatter_sum import DeviceScatterSumNode

        return self._append_native(
            DeviceScatterSumNode(
                columns(values), indices, columns(output), output_extent, status, contribution_extent, target_extent
            )
        )

    def device_segmented_reduce(self, values, offsets, output, status, *, extent, op="sum", indices=None):
        """Record algorithms.device_segmented_reduce with fixed buffers and mutable boundaries.

        Each replay replaces all group results and status. For min/max, pass
        i32 indices to gather from the current input after checking status.
        """
        from taichi_forge.graph._operators._device_segmented_reduce import DeviceSegmentedReduceNode

        return self._append_native(
            DeviceSegmentedReduceNode(values, offsets, output, status, extent, op, indices)
        )

    def device_segmented_scan(
        self, values, offsets, output, totals, status, *, extent, inclusive=False, segment_capacity=None
    ):
        """Scan current device segments with the algorithms.device_segmented_scan contract.

        Each replay validates the offsets and extent and overwrites the
        prefixes, totals and status. For allocation use exclusive prefixes,
        set segment_capacity and guard subsequent writes with status[0] == 0.
        """
        from taichi_forge.graph._operators._device_segmented_scan import DeviceSegmentedScanNode

        return self._append_native(
            DeviceSegmentedScanNode(values, offsets, output, totals, status, extent, inclusive, segment_capacity)
        )

    def segmented_scan(
        self,
        values,
        layout,
        output,
        *,
        inclusive=True,
        op="sum",
    ):
        """Scan disjoint scalar ndarrays within fixed segments on CPU, CUDA or Vulkan.

        Use sum, min or max. Each exclusive prefix starts with the empty
        reduction value. Only the active prefix of the output is written.
        """

        from taichi_forge.graph._operators._native_algorithm import (
            append_graph_segmented_scan,
        )

        source = append_graph_segmented_scan(
            self,
            values,
            layout,
            output,
            inclusive=inclusive,
            op=op,
            requested_recipe_id=None,
        )
        source._recipe_source_key = (
            f"native_algorithm:{len(self._graph_native_algorithm_sources)}"
        )

        source._recipe_node_index = len(self._nodes) - 1

        self._graph_native_algorithm_sources.append(source)
        return self

    def generate_mips(self, image, pixels=None, *, shape, mip_levels, source_level=0, reduction="mean"):
        """Record Texture.generate_mips for fixed 2D r32f geometry.

        Use a TEXTURE symbol and an optional 2D f32 NDARRAY of base pixels.
        Select "mean", "min" or "max". Generation repeats on every
        submission. AOT export needs the texture in source_bindings.
        """
        from taichi_forge.graph._operators._mip_generation import append

        return append(self, image, pixels, shape, mip_levels, source_level, reduction)

    def generate_height_bounds(self, lower, upper, pixels=None, *, shape, mip_levels, source_level=0):
        """Generate disjoint min and max textures for algorithms.height_bounds.

        Supply the same base pixels for both chains, or omit pixels to
        refresh each chain from its own initialized source level. AOT
        reconstructs two distinct Runtime-owned images.
        """
        from taichi_forge.graph._operators._mip_generation import append_pair

        return append_pair(self, lower, upper, pixels, shape, mip_levels, source_level)

    def segmented_reduce(self, values, layout, output, *, op="sum", indices=None):
        """Reduce fixed segments of a scalar ndarray on CPU, CUDA or Vulkan.

        Write one sum, min or max per segment to a separate output. Empty
        segments yield zero for sum, the opposite bound for integer extrema
        and NaN for floating extrema. Integer addition wraps at the dtype width.
        With min/max, a separate i32 indices array receives the first original
        input index per segment, or -1 for an empty or all-NaN segment.
        """
        from taichi_forge.graph._operators._segmented_reduce import append_graph_segmented_reduce

        source = append_graph_segmented_reduce(self, values, layout, output, op=op, indices=indices)
        source._recipe_source_key = (
            f"native_algorithm:{len(self._graph_native_algorithm_sources)}"
        )
        source._recipe_node_index = len(self._nodes) - 1
        self._graph_native_algorithm_sources.append(source)
        return self

    def keyed_reduce(self, keys, values, output, *, op="sum", indices=None, extent=None):
        """Group values by unsorted i32 keys on CPU, CUDA or Vulkan.

        Each replay reads the current keys, ignores out-of-range keys and
        overwrites every output group. Sum, min and max have the same empty
        result as segmented_reduce. For min/max, optional i32 indices receive
        the first winning input position (-1 if absent). A DeviceExtent with
        matching capacity limits selection to the current device prefix.
        Both outputs must be disjoint from each other and all inputs.
        """

        from taichi_forge.graph._operators._aggregation import (
            append_graph_keyed_aggregation,
        )

        source = append_graph_keyed_aggregation(
            self,
            keys,
            values,
            output,
            op=op,
            indices=indices,
            extent=extent,
        )
        source._recipe_source_key = (
            f"native_algorithm:{len(self._graph_native_algorithm_sources)}"
        )
        source._recipe_node_index = len(self._nodes) - 1
        self._graph_native_algorithm_sources.append(source)
        return self

    def stable_bucket_indices(self, keys, offsets, indices, output_extent, *, extent=None):
        """Record stable grouping of fixed i32 keys on CPU, CUDA or Vulkan.

        Supply one index per key, one more offset than groups and a separate
        output DeviceExtent. Replay reads the current optional input extent.
        Only positions below the last offset are valid for gathering.
        """
        from taichi_forge.graph._operators._stable_bucket import StableBucketNode

        return self._append_native(StableBucketNode(keys, offsets, indices, output_extent, extent))

    def _dispatch_shared_staged_1d(
        self, kernel_fn, *args, template_args=None, label=None
    ):
        """Materialize one private Graph-owned external shared-stage recipe."""

        if not isinstance(kernel_fn, kernel_impl._OffloadExecutionPlanBinding):
            raise TaichiRuntimeError(
                "Graph shared-staged dispatch requires an exact offload plan binding"
            )
        if (
            sum(
                task.memory_strategy in ("shared_staged_1d", "shared_staged_2d")
                for task in kernel_fn.plan.tasks
            )
            != 1
        ):
            raise TaichiRuntimeError(
                "Graph shared-staged dispatch requires exactly one staged task"
            )
        label = _normalize_dispatch_label(label)
        kernel_cpp = gen_cpp_kernel(
            kernel_fn,
            args,
            template_args=template_args,
            allow_graph_memory_recipe=True,
        )
        unzipped_args = flatten_args(args)
        contracts, layout_requirements, _ = _graph_shared_staged_contract(
            kernel_cpp, unzipped_args
        )
        self._record_dispatch(kernel_cpp, unzipped_args, label)
        self._pending_ir_nodes[-1] = replace(
            self._pending_ir_nodes[-1],
            memory_disjoint_pairs=contracts,
            memory_layout_requirements=layout_requirements,
        )

    def dispatch_indirect(
        self,
        kernel_fn,
        *args,
        dispatch_packet,
        template_args=None,
        label=None,
    ):
        label = _normalize_dispatch_label(label)
        kernel_cpp = gen_cpp_kernel(kernel_fn, args, template_args=template_args)
        unzipped_args = flatten_args(args)
        self._record_indirect_dispatch(
            kernel_cpp, unzipped_args, dispatch_packet, label
        )

    def _record_indirect_dispatch(
        self,
        kernel_cpp,
        unzipped_args,
        dispatch_packet,
        label="",
        *,
        preserve_bounded_publication=False,
    ):
        self._bind_declared_private_args((*unzipped_args, dispatch_packet))
        if not preserve_bounded_publication:
            self._active_bounded_publication = None
        self._aot_graph_plan.dispatch_indirect(
            kernel_cpp, unzipped_args, dispatch_packet, label
        )
        self._ensure_runtime_graph_builder().dispatch_indirect(
            kernel_cpp, unzipped_args, dispatch_packet, label
        )
        self._runtime_graph_arg_names.update(_runtime_arg_names(unzipped_args))
        self._runtime_graph_arg_names.add(dispatch_packet.name)
        self._pending_ir_nodes.append(
            _dispatch_ir_node(
                kernel_cpp,
                unzipped_args,
                dispatch_packet=dispatch_packet,
                dispatch_label=label,
            )
        )
        self._runtime_graph_dispatches.append(
            _RecordingDispatch(
                kernel_cpp,
                tuple(unzipped_args),
                dispatch_packet,
            )
        )
        self._dispatch_count += 1

    def _bind_internal_runtime_arg(self, symbolic, value):
        name = symbolic.name
        previous = self._runtime_graph_fixed_args.get(name)
        if (
            previous is not None
            and previous is not value
            and not (
                isinstance(previous, (int, float))
                and isinstance(value, (int, float))
                and previous == value
            )
        ):
            raise TaichiRuntimeError(
                f"Graph internal fixed binding {name!r} is already defined"
            )
        self._runtime_graph_fixed_args[name] = value
        self._runtime_graph_arg_names.add(name)
        self._aot_graph_plan.mark_internal_fixed_bindings()

    def _retain_runtime_graph_lease(self, lease):
        if all(
            existing is not lease for existing in self._runtime_graph_lifetime_leases
        ):
            self._runtime_graph_lifetime_leases.append(lease)
        self._aot_graph_plan.mark_internal_fixed_bindings()

    @staticmethod
    def _reads_published_extent(dispatch, extent):
        # Keep direct writers on their original three-word path, including
        # opaque kernels and stores that lower to a no-op. The final compiled
        # region still has to prove all other writers disjoint at replay.
        indices = {i for i, arg in enumerate(dispatch.args) if arg.name == extent.name}
        if not indices:
            return True
        query = getattr(impl.get_runtime().prog, "_kernel_resource_effects", None)
        if query is None:
            return False
        metadata = query(dispatch.kernel)
        if not metadata.get("available") or metadata.get("opaque", True):
            return False
        reads = set()
        for effect in metadata.get("effects", ()):
            path = effect.get("arg_id", ())
            if effect.get("resource_kind") == "argument" and path and path[0] in indices:
                if effect.get("access") != "read":
                    return False
                reads.add(path[0])
        return reads == indices

    def _vulkan_bounded_publication(self, extent, capacity, block_dim):
        if _vulkan_bounded_packet_policy()[1] == "per_consumer":
            self._active_bounded_publication = None
            return None
        key = (extent.name, int(capacity), int(block_dim))
        active = self._active_bounded_publication
        if active is not None and active.key == key:
            owns_packet = not active.packet_claimed
            active.packet_claimed = True
            return (
                active.packet_arg,
                active.packet,
                owns_packet,
                0,
            )

        self._active_bounded_publication = None
        gap = self._dispatch_count
        producer_index = len(self._nodes) - 1
        # Packing reads the declared scalars and writes private buffers.
        # Do not cross a user command here. The guarded gap optimization
        # needs its ordinary dispatches in the producer's recorded region.
        if not gap and _vulkan_bounded_packet_policy()[0] == "auto":
            while producer_index >= 0 and isinstance(self._nodes[producer_index], _CompiledObservationGraphNode):
                producer_index -= 1
        if producer_index < 0 or not isinstance(self._nodes[producer_index], _CompiledNativeGraphNode):
            return None
        if gap and (
            _vulkan_bounded_packet_policy()[0] != "auto"
            or len(self._runtime_graph_recording_operations) != gap
            or any(op[0] != "dispatch" for op in self._runtime_graph_recording_operations)
            or any(
                not isinstance(node, DispatchNode) or node.bounded_domain is not None
                for node in self._pending_ir_nodes
            )
            or any(
                arg.tag not in (ArgKind.NDARRAY, ArgKind.SCALAR)
                for dispatch in self._runtime_graph_dispatches
                for arg in dispatch.args
            )
            or not all(
                self._reads_published_extent(dispatch, extent)
                for dispatch in self._runtime_graph_dispatches
            )
        ):
            return None
        producer = self._nodes[producer_index]
        unique = next(_bounded_dispatch_ids)
        packet = _GraphInternalNdarraySpec(u32, (4,), 4)
        packet_arg = Arg(
            ArgKind.NDARRAY,
            f"__ti_bounded_publication_{unique}",
            u32,
            ndim=1,
        )
        target = BoundedPublicationTarget(
            backend="vulkan",
            extent_name=extent.name,
            capacity=capacity,
            block_dim=block_dim,
            packet_binding=packet_arg,
            packet_storage=packet,
            intervening_dispatches=bool(gap) or producer_index != len(self._nodes) - 1,
        )
        action = producer.executable.recordable_bounded_publication(target)
        if action is None:
            return None
        if not action.supports_backend("vulkan"):
            raise TaichiRuntimeError(
                "Bounded publication specialization does not support Vulkan"
            )
        self._nodes[producer_index] = _CompiledNativeGraphNode(
            producer.executable,
            recordable_action=action,
        )
        self._active_bounded_publication = _ActiveBoundedPublication(
            key=key,
            packet_arg=packet_arg,
            packet=packet,
            packet_claimed=True,
        )
        return packet_arg, packet, True, gap

    def _host_count_contract(self, handle):
        name = handle.count_name
        contract = self._bounded_count_contracts.setdefault(name, handle)
        if contract.capacity != handle.capacity:
            raise TaichiRuntimeError(f"Bounded count {name!r} changes capacity within one Graph")
        return contract

    def _bounded_extent_contract(self, extent_name, capacity, *, expected_extent=None):
        contract = self._bounded_extent_contracts.get(extent_name)
        if contract is None:
            contract = _DeviceExtentGraphContract(extent_name, capacity)
            self._bounded_extent_contracts[extent_name] = contract
        elif contract.capacity != capacity:
            raise TaichiRuntimeError(
                f"Bounded extent {extent_name!r} changes capacity within one Graph"
            )
        if expected_extent is not None:
            contract.require_identity(expected_extent)
        self._retain_runtime_graph_lease(contract)
        return contract

    def _ordered_offsets_contract(self, offsets_name, segment_count):
        contract = self._ordered_offsets_contracts.get(offsets_name)
        if contract is None:
            contract = _OrderedOffsetsGraphContract(offsets_name, segment_count)
            self._ordered_offsets_contracts[offsets_name] = contract
        elif contract.segment_count != segment_count:
            raise TaichiRuntimeError(
                f"Ordered offsets {offsets_name!r} change segment count within one Graph"
            )
        self._retain_runtime_graph_lease(contract)
        return contract

    _bounded_launch_policy = staticmethod(_bounded_launch_policy)

    def dispatch_bounded(
        self,
        kernel_fn,
        *args,
        extent=None,
        count=None,
        capacity,
        block_dim=None,
        block_mode="require",
        physical_grid="auto",
        launch_state=None,
        template_args=None,
        label=None,
        _recipe_route=None,
        _recipe_update_policy=None,
        _register_recipe_source=True,
    ):
        """Append one bounded payload dispatch.

        Pass either a device ``extent`` ndarray or a host scalar ``count``.
        The device payload must mask its semantic body with
        ``device_extent_count(extent)`` as a defensive guard. Device-known
        routes execute only the clamped logical prefix; backends may use CPU
        scheduler chunks, a CUDA device-bounded grid-stride range, or Vulkan
        indirect dispatch. A host count is accepted only when compiler
        metadata proves it is the payload's sole range domain, and is clamped
        before launch. All dispatches using that scalar name see the same
        clamped value and must agree on capacity. Export host counts with
        ``Module.add_execution_plan`` for ordinary CPU/CUDA/Vulkan kernels.
        ``physical_grid='extent'`` requires a no-readback
        backend route whose physical work tracks the clamped device extent;
        ``'capacity'`` is the explicit fixed-grid baseline, and ``'auto'``
        keeps the backend's conservative admission policy.
        """

        operation_start = len(self._runtime_graph_recipe_operations)

        ir_start = len(self._pending_ir_nodes)

        physical_grid = _normalize_bounded_physical_grid_policy(physical_grid)
        if isinstance(capacity, bool) or not isinstance(capacity, int):
            raise TypeError("bounded dispatch capacity must be an integer")
        if capacity <= 0 or capacity > 0x7FFFFFFF:
            raise ValueError("bounded dispatch capacity must be in [1, 2^31-1]")
        if (extent is None) == (count is None):
            raise ValueError("bounded dispatch requires exactly one of extent or count")
        if count is not None and physical_grid != "auto":
            raise ValueError(
                "host-known bounded dispatch already uses an exact launch; "
                "physical_grid must remain 'auto'"
            )
        if launch_state is not None:
            from taichi_forge.lang.device_extent import DeviceDispatchState

            if count is not None:
                raise ValueError(
                    "producer-owned launch_state is valid only for device extents"
                )
            if physical_grid == "capacity":
                raise ValueError(
                    "producer-owned launch_state cannot be combined with "
                    "physical_grid='capacity'"
                )
            if not isinstance(launch_state, DeviceDispatchState):
                raise TypeError(
                    "bounded dispatch launch_state must be a DeviceDispatchState"
                )
            launch_state._validate_current()
            if launch_state.capacity != capacity:
                raise ValueError(
                    "bounded dispatch launch_state capacity does not match capacity"
                )
            if block_dim is None:
                block_dim = launch_state.block_dim
            elif block_dim != launch_state.block_dim:
                raise ValueError(
                    "bounded dispatch block_dim must match launch_state.block_dim"
                )
        unzipped_args = flatten_args(args)
        backend = _backend_name(_ti_core.arch_name(impl.current_cfg().arch))
        if backend not in ("cpu", "cuda", "vulkan"):
            raise TaichiRuntimeError(
                f"bounded dispatch is unavailable on backend {backend}"
            )
        if launch_state is not None and backend == "cuda":
            raise TaichiRuntimeError(
                "CUDA bounded dispatch does not consume producer-owned "
                "DeviceDispatchState packets. Pass extent= without "
                "launch_state; CUDA will select its qualified logical/physical "
                "route from the DeviceExtent."
            )
        selected_route = (
            None
            if count is not None
            else _bounded_route(
                backend,
                False,
                physical_grid=physical_grid,
                requested_route=_recipe_route,
                requested_update_policy=_recipe_update_policy,
            )
        )
        exact_device_grid = bool(
            selected_route is not None and selected_route.exact_grid
        )
        logical_exact = bool(
            selected_route is not None and selected_route.logical_iteration_exact
        )
        cuda_bounded_range = backend == "cuda" and logical_exact
        cuda_adaptive_grid = bool(
            cuda_bounded_range and selected_route.route == "adaptive_device_grid_update"
        )
        cuda_update_policy = (
            _cuda_bounded_update_policy(_recipe_update_policy)[1]
            if cuda_adaptive_grid
            else ""
        )
        cuda_grouped_update = cuda_update_policy == "grouped_stateful"
        specialized_range = exact_device_grid or cuda_bounded_range
        policy = self._bounded_launch_policy(block_dim, block_mode, backend)
        kernel_cpp = gen_cpp_kernel(
            kernel_fn,
            args,
            template_args=template_args,
            task_launch_policy=policy,
            range_one_to_one=specialized_range,
        )
        bounded_semantic_kernel_identity = ""
        if backend == "cuda" and physical_grid == "auto":
            semantic_kernel_cpp = kernel_cpp
            if not specialized_range:
                semantic_kernel_cpp = gen_cpp_kernel(
                    kernel_fn,
                    args,
                    template_args=template_args,
                    task_launch_policy=policy,
                    range_one_to_one=True,
                )
            bounded_semantic_kernel_identity = _bounded_semantic_kernel_identity(
                semantic_kernel_cpp
            )
        label = _normalize_dispatch_label(label)

        if count is not None:
            if getattr(count, "tag", None) != ArgKind.SCALAR or count.dtype() != i32:
                raise TaichiRuntimeError(
                    "host-known bounded dispatch count must be a symbolic i32 scalar"
                )
            if count.name not in _runtime_arg_names(unzipped_args):
                raise TaichiRuntimeError(
                    "bounded dispatch payload arguments must include the count argument"
                )
            selected_block = _bounded_kernel_geometry(
                kernel_cpp, backend, allow_range_setup=True
            )
            _verify_bounded_host_range(kernel_cpp, unzipped_args, count)
            handle = HostBoundedDispatchHandle(
                count_name=count.name, capacity=capacity, block_dim=selected_block, backend=backend
            )
            contract = self._host_count_contract(handle)
            self._record_dispatch(kernel_cpp, unzipped_args, label)
            self._pending_ir_nodes[-1] = replace(
                self._pending_ir_nodes[-1],
                bounded_domain=BoundedDomain(
                    extent=count.name,
                    capacity=capacity,
                    block_dim=selected_block,
                    block_mode=policy.mode,
                    physical_grid_requirement="logical_exact",
                    count_source="host_scalar",
                ),
            )
            # Keep per-dispatch geometry for reporting but bind each scalar once.
            self._retain_runtime_graph_lease(contract)
            return handle

        selected_block = _bounded_kernel_geometry(
            kernel_cpp,
            backend,
            require_one_to_one=specialized_range,
        )
        if (
            launch_state is not None
            and backend in ("cuda", "vulkan")
            and selected_block != launch_state.block_dim
        ):
            raise TaichiRuntimeError(
                "bounded dispatch selected block dimension does not match "
                "the producer-owned launch state"
            )
        effective_launch_state = launch_state if backend == "vulkan" else None
        extent = _require_bounded_symbolic_ndarray(extent, "extent", i32)
        if extent.name not in _runtime_arg_names(unzipped_args):
            raise TaichiRuntimeError(
                "bounded dispatch payload arguments must include the extent argument"
            )
        packet = None
        packet_allocation_owner = True
        preparation_dispatches = None
        preserve_vulkan_packet = False
        vulkan_indirect = bool(
            backend == "vulkan" and selected_route.route == "exact_indirect"
        )
        if vulkan_indirect:
            _validate_vulkan_indirect_grid_capacity(capacity, selected_block)
            publication = (
                None
                if effective_launch_state is not None
                else self._vulkan_bounded_publication(extent, capacity, selected_block)
            )
            gap = 0
            if publication is not None:
                packet_arg, packet, packet_allocation_owner, gap = publication
                preparation_dispatches = 0
                preserve_vulkan_packet = True
            else:
                unique = next(_bounded_dispatch_ids)
                packet = (
                    effective_launch_state.packet
                    if effective_launch_state is not None
                    else _GraphInternalNdarraySpec(u32, (3,), 4)
                )
                packet_arg = Arg(
                    ArgKind.NDARRAY,
                    f"__ti_bounded_packet_{unique}",
                    u32,
                    ndim=1,
                )
            if effective_launch_state is None and (publication is None or gap):
                if gap:
                    # Keep a complete, alias-safe program for unknown bindings,
                    # serialization and diagnostic paths. Lowering can elide
                    # this prepare only after the dispatch effects are known.
                    unique = next(_bounded_dispatch_ids)
                    preparation_dispatches = 1
                capacity_arg = Arg(
                    ArgKind.SCALAR, f"__ti_bounded_capacity_{unique}", i32
                )
                block_arg = Arg(ArgKind.SCALAR, f"__ti_bounded_block_{unique}", i32)
                prepare_args = (extent, packet_arg, capacity_arg, block_arg)
                prepare_cpp = gen_cpp_kernel(
                    _prepare_bounded_dispatch_packet, prepare_args
                )
                self._record_dispatch(prepare_cpp, list(prepare_args))
                if gap:
                    self._runtime_graph_dispatches[-1] = replace(
                        self._runtime_graph_dispatches[-1], publication_gap=gap
                    )
                self._bind_internal_runtime_arg(capacity_arg, capacity)
                self._bind_internal_runtime_arg(block_arg, selected_block)
                # The packet remains valid for consecutive consumers of the
                # same extent contract. Any intervening action clears this
                # conservative builder-local publication state.
                if _vulkan_bounded_packet_policy()[1] == "reuse_consecutive":
                    self._active_bounded_publication = _ActiveBoundedPublication(
                        key=(
                            extent.name,
                            int(capacity),
                            int(selected_block),
                        ),
                        packet_arg=packet_arg,
                        packet=packet,
                        packet_claimed=True,
                    )
                    preserve_vulkan_packet = True
            self._record_indirect_dispatch(
                kernel_cpp,
                unzipped_args,
                packet_arg,
                label,
                preserve_bounded_publication=preserve_vulkan_packet,
            )
            self._bind_internal_runtime_arg(packet_arg, packet)
        elif cuda_bounded_range:
            self._record_cuda_bounded_dispatch(
                kernel_cpp,
                unzipped_args,
                extent,
                capacity,
                selected_block,
                cuda_adaptive_grid,
                cuda_grouped_update,
                label=label,
            )
        elif backend == "cpu" and exact_device_grid:
            self._record_cpu_bounded_dispatch(
                kernel_cpp,
                unzipped_args,
                extent,
                capacity,
                label,
            )
        else:
            self._record_dispatch(kernel_cpp, unzipped_args, label)

        bounded_domain = BoundedDomain(
            extent=extent.name,
            capacity=capacity,
            block_dim=selected_block,
            block_mode=policy.mode,
            physical_grid_policy=physical_grid,
            physical_grid_requirement=(
                "adaptive_grid"
                if cuda_adaptive_grid
                else (
                    "logical_exact"
                    if cuda_bounded_range
                    else (
                        "require_exact"
                        if exact_device_grid
                        else (
                            "fixed_capacity" if physical_grid == "capacity" else "auto"
                        )
                    )
                )
            ),
            update_policy=cuda_update_policy,
            semantic_kernel_identity=bounded_semantic_kernel_identity,
        )
        self._pending_ir_nodes[-1] = replace(
            self._pending_ir_nodes[-1], bounded_domain=bounded_domain
        )
        self._bounded_extent_contract(
            extent.name,
            capacity,
            expected_extent=(
                None
                if effective_launch_state is None
                else effective_launch_state.extent
            ),
        )
        handle = BoundedDispatchHandle(
            extent_name=extent.name,
            capacity=capacity,
            block_dim=selected_block,
            backend=backend,
            packet=packet,
            launch_state=effective_launch_state,
            preparation_dispatches=preparation_dispatches,
            packet_allocation_owner=packet_allocation_owner,
            capabilities=selected_route,
            publication_reuse=(
                "grouped_stateful"
                if cuda_grouped_update
                else "per_consumer" if backend == "cuda" else None
            ),
        )
        if _register_recipe_source:
            source = _GraphBoundedRecipeSource(
                kernel_fn,
                args,
                extent=extent,
                capacity=capacity,
                block_dim=block_dim,
                block_mode=block_mode,
                launch_state=launch_state,
                template_args=template_args,
                label=label,
                selected_strategy=(
                    "adaptive_grouped"
                    if cuda_grouped_update
                    else (
                        "adaptive_per_node"
                        if cuda_adaptive_grid
                        else (
                            "logical_exact" if cuda_bounded_range else "masked_capacity"
                        )
                    )
                ),
                selected_block=selected_block,
            )
            source._recipe_source_key = f"bounded:{len(self._graph_bounded_sources)}"
            source._recipe_physical_dispatches = len(self._pending_ir_nodes) - ir_start
            self._graph_bounded_sources.append(source)
            if self._capture_recipe_sources:
                del self._runtime_graph_recipe_operations[operation_start:]
                self._runtime_graph_recipe_operations.append(("bounded", source))

        return handle

    def dispatch_ordered_segments(
        self,
        kernel_fn,
        *args,
        offsets,
        extent,
        capacity,
        segment_count,
        block_dim=None,
        block_mode="require",
        template_args=None,
        label=None,
    ):
        """Append globally ordered ranges using one reusable payload kernel.

        ``segment_state`` is injected as the payload kernel's final ndarray
        argument. Read it with ``segmented_dispatch_begin/end/index/count``
        and mask local indices against ``segmented_dispatch_count``. No offset
        or count is read back while the Graph executes.
        """

        if isinstance(capacity, bool) or not isinstance(capacity, int):
            raise TypeError("ordered dispatch capacity must be an integer")
        if capacity <= 0 or capacity > 0x7FFFFFFF:
            raise ValueError("ordered dispatch capacity must be in [1, 2^31-1]")
        if isinstance(segment_count, bool) or not isinstance(segment_count, int):
            raise TypeError("ordered dispatch segment_count must be an integer")
        if not 1 <= segment_count <= 4096:
            raise ValueError("ordered dispatch segment_count must be in [1, 4096]")
        offsets = _require_bounded_symbolic_ndarray(offsets, "offsets", i32)
        extent = _require_bounded_symbolic_ndarray(extent, "extent", i32)
        public_args = flatten_args(args)
        public_names = _runtime_arg_names(public_args)
        for symbolic, role in ((offsets, "offsets"), (extent, "extent")):
            if symbolic.name not in public_names:
                raise TaichiRuntimeError(
                    f"ordered dispatch payload arguments must include {role}"
                )
        backend = _backend_name(_ti_core.arch_name(impl.current_cfg().arch))
        if backend not in ("cpu", "cuda", "vulkan"):
            raise TaichiRuntimeError(
                f"ordered segmented dispatch is unavailable on backend {backend}"
            )
        ordered_route = _bounded_route(backend, True)
        if backend in ("cpu", "cuda") and ordered_route.logical_iteration_exact:
            raise TaichiRuntimeError(
                f"{backend.upper()} exact bounded dispatch does not yet support ordered "
                "segmented dispatch; select masked_capacity for this graph"
            )
        unique = next(_bounded_dispatch_ids)
        packet = (
            _GraphInternalNdarraySpec(u32, (3,), 4) if backend == "vulkan" else None
        )
        segment_state = _GraphInternalNdarraySpec(
            i32, (BoundedDispatchHandle._SEGMENT_STATE_SIZE,), 4
        )
        state_arg = Arg(ArgKind.NDARRAY, f"__ti_segment_state_{unique}", i32, ndim=1)
        capacity_arg = Arg(ArgKind.SCALAR, f"__ti_segment_capacity_{unique}", i32)
        count_arg = Arg(ArgKind.SCALAR, f"__ti_segment_count_{unique}", i32)
        packet_arg = None
        block_arg = None
        if backend == "vulkan":
            packet_arg = Arg(
                ArgKind.NDARRAY, f"__ti_segment_packet_{unique}", u32, ndim=1
            )
            block_arg = Arg(ArgKind.SCALAR, f"__ti_segment_block_{unique}", i32)
        payload_args = (*args, state_arg)
        policy = self._bounded_launch_policy(block_dim, block_mode, backend)
        payload_cpp = gen_cpp_kernel(
            kernel_fn,
            payload_args,
            template_args=template_args,
            task_launch_policy=policy,
            range_one_to_one=backend == "vulkan",
        )
        selected_block = _bounded_kernel_geometry(payload_cpp, backend)
        if backend == "vulkan":
            _validate_vulkan_indirect_grid_capacity(capacity, selected_block)
        payload_flattened = flatten_args(payload_args)
        base_label = _normalize_dispatch_label(label)

        self._bind_internal_runtime_arg(state_arg, segment_state)
        self._bind_internal_runtime_arg(capacity_arg, capacity)
        self._bind_internal_runtime_arg(count_arg, segment_count)
        if backend == "vulkan":
            self._bind_internal_runtime_arg(packet_arg, packet)
            self._bind_internal_runtime_arg(block_arg, selected_block)
        for segment in range(segment_count):
            index_arg = Arg(
                ArgKind.SCALAR,
                f"__ti_segment_index_{unique}_{segment}",
                i32,
            )
            if backend == "vulkan":
                prepare_args = (
                    offsets,
                    extent,
                    packet_arg,
                    state_arg,
                    index_arg,
                    count_arg,
                    capacity_arg,
                    block_arg,
                )
                prepare_kernel = _prepare_ordered_segment_dispatch
            else:
                prepare_args = (
                    offsets,
                    extent,
                    state_arg,
                    index_arg,
                    count_arg,
                    capacity_arg,
                )
                prepare_kernel = _prepare_ordered_segment_state
            prepare_cpp = gen_cpp_kernel(prepare_kernel, prepare_args)
            prepare_label = f"{base_label}/prepare:{segment}" if base_label else ""
            payload_label = f"{base_label}/segment:{segment}" if base_label else ""
            self._record_dispatch(prepare_cpp, list(prepare_args), prepare_label)
            if backend == "vulkan":
                self._record_indirect_dispatch(
                    payload_cpp,
                    payload_flattened,
                    packet_arg,
                    payload_label,
                )
            else:
                self._record_dispatch(payload_cpp, payload_flattened, payload_label)
            self._pending_ir_nodes[-1] = replace(
                self._pending_ir_nodes[-1],
                bounded_domain=BoundedDomain(
                    extent=extent.name,
                    capacity=capacity,
                    block_dim=selected_block,
                    block_mode=policy.mode,
                    ordered=True,
                    segment_index=segment,
                    segment_count=segment_count,
                ),
            )
            self._bind_internal_runtime_arg(index_arg, segment)

        self._bounded_extent_contract(extent.name, capacity)
        self._ordered_offsets_contract(offsets.name, segment_count)
        handle = BoundedDispatchHandle(
            extent_name=extent.name,
            offsets_name=offsets.name,
            capacity=capacity,
            block_dim=selected_block,
            backend=backend,
            ordered=True,
            segment_count=segment_count,
            packet=packet,
            segment_state=segment_state,
        )
        return handle

    def _record_dispatch(
        self,
        kernel_cpp,
        unzipped_args,
        label="",
        _recipe_source=None,
        _offload_recipe_source=None,
        _sparse_recipe_source=None,
        _range_recipe_source=None,
        _configuration_recipe_source=None,
    ):
        self._bind_declared_private_args(unzipped_args)
        self._active_bounded_publication = None
        self._aot_graph_plan.dispatch(kernel_cpp, unzipped_args, label)
        self._ensure_runtime_graph_builder().dispatch(kernel_cpp, unzipped_args, label)
        self._runtime_graph_dispatches.append(
            _RecordingDispatch(kernel_cpp, tuple(unzipped_args))
        )
        self._runtime_graph_arg_names.update(_runtime_arg_names(unzipped_args))
        self._pending_ir_nodes.append(
            _dispatch_ir_node(kernel_cpp, unzipped_args, dispatch_label=label)
        )
        self._runtime_graph_recording_operations.append(
            ("dispatch", kernel_cpp, tuple(unzipped_args), label)
        )
        if self._capture_recipe_sources:
            self._runtime_graph_recipe_operations.append(
                (
                    "dispatch",
                    kernel_cpp,
                    tuple(unzipped_args),
                    label,
                    _recipe_source,
                    _offload_recipe_source,
                    _sparse_recipe_source,
                    _range_recipe_source,
                    _configuration_recipe_source,
                )
            )

        self._dispatch_count += 1

    def _record_cuda_bounded_dispatch(
        self,
        kernel_cpp,
        unzipped_args,
        extent,
        capacity,
        block_dim,
        adaptive_grid,
        grouped_update,
        label="",
    ):
        self._bind_declared_private_args(unzipped_args)
        self._active_bounded_publication = None
        # The public AOT graph schema stays backend-neutral. The exact CUDA
        # node is a JIT-only specialization carried by the runtime builder.
        self._aot_graph_plan.dispatch(kernel_cpp, unzipped_args, label)
        self._ensure_runtime_graph_builder().dispatch_cuda_bounded(
            kernel_cpp,
            unzipped_args,
            extent,
            capacity,
            block_dim,
            adaptive_grid,
            grouped_update,
            label,
        )
        self._runtime_graph_dispatches.append(
            _RecordingDispatch(kernel_cpp, tuple(unzipped_args))
        )
        self._runtime_graph_arg_names.update(_runtime_arg_names(unzipped_args))
        self._pending_ir_nodes.append(
            _dispatch_ir_node(kernel_cpp, unzipped_args, dispatch_label=label)
        )
        self._dispatch_count += 1

    def _record_cpu_bounded_dispatch(
        self,
        kernel_cpp,
        unzipped_args,
        extent,
        capacity,
        label="",
    ):
        self._bind_declared_private_args(unzipped_args)
        self._active_bounded_publication = None
        self._aot_graph_plan.dispatch(kernel_cpp, unzipped_args, label)
        self._ensure_runtime_graph_builder().dispatch_cpu_bounded(
            kernel_cpp,
            unzipped_args,
            extent,
            capacity,
            label,
        )
        self._runtime_graph_dispatches.append(
            _RecordingDispatch(kernel_cpp, tuple(unzipped_args))
        )
        self._runtime_graph_arg_names.update(_runtime_arg_names(unzipped_args))
        self._pending_ir_nodes.append(
            _dispatch_ir_node(kernel_cpp, unzipped_args, dispatch_label=label)
        )
        self._dispatch_count += 1

    def create_sequential(self, *, private_scope=False):
        """Create a region, optionally isolating names of its private arrays."""
        return _new_sequential_region(self, private_scope)

    def append(self, node):
        # TODO: support appending dispatch node as well.
        assert isinstance(node, Sequential)
        self._active_bounded_publication = None
        if node._source_native_count or node._structured_depth:
            self._flush_graph_builder()
            self._nodes.append(
                _compile_sequential_runtime_node(
                    (node,), name="sequential", region_kind="sequential"
                )
            )
            return self
        self._aot_graph_plan.append(node)
        recording_dispatches = node._dispatch_to(self._runtime_graph_builder)
        for binding_name, value in node._fixed_runtime_args.items():
            existing = self._runtime_graph_fixed_args.get(binding_name)
            if existing is not None and existing is not value:
                if not (
                    isinstance(existing, (int, float))
                    and isinstance(value, (int, float))
                    and existing == value
                ):
                    raise TaichiRuntimeError(
                        "Appended Graph sequences provide conflicting fixed "
                        f"binding {binding_name!r}"
                    )
            self._runtime_graph_fixed_args[binding_name] = value
        for lease in node._lifetime_leases:
            self._retain_runtime_graph_lease(lease)
        if node._fixed_runtime_args:
            self._aot_graph_plan.mark_internal_fixed_bindings()
        self._runtime_graph_dispatches.extend(recording_dispatches)
        self._runtime_graph_arg_names.update(node._runtime_arg_names)
        self._dispatch_count += node._dispatch_count
        self._pending_ir_nodes.extend(node._ir_nodes)
        operation = ("sequential", _GraphSequentialRecipeSnapshot(node))
        self._runtime_graph_recording_operations.append(operation)
        if self._capture_recipe_sources:
            self._runtime_graph_recipe_operations.append(operation)

        return self

    def _ensure_runtime_graph_builder(self):
        return self._runtime_graph_builder

    def _set_parallel_dispatch_groups(self, groups):
        groups = tuple(tuple(int(index) for index in group) for group in groups)
        if self._dispatch_count == 0 or len(groups) < 2:
            raise TaichiRuntimeError(
                "Parallel Graph schedule requires an active CGraph segment"
            )
        self._runtime_graph_builder._set_parallel_dispatch_groups(groups)
        self._parallel_dispatch_groups = groups

    def _flush_graph_builder(self):
        if self._dispatch_count == 0:
            return
        # ``_aot_graph_plan`` is the durable source of truth for dispatches.
        # Only recover items added since the previous flush: legacy low-level
        # adapters can bypass ``_record_dispatch()``, but names from an older
        # segment must not leak across a native node boundary.
        self._runtime_graph_arg_names.update(
            self._aot_graph_plan.runtime_arg_names_since(self._aot_plan_cursor)
        )
        self._aot_plan_cursor = self._aot_graph_plan.item_count
        compiled_graph = self._runtime_graph_builder.compile()
        ir_nodes = _compiled_dispatch_ir_nodes(compiled_graph, self._pending_ir_nodes)
        self._nodes.append(
            _CompiledCGraphNode(
                compiled_graph,
                self._dispatch_count,
                self._runtime_graph_arg_names,
                SequentialRegion(ir_nodes, name="cgraph"),
                recording_dispatches=self._runtime_graph_dispatches,
                fixed_runtime_args=self._runtime_graph_fixed_args,
                lifetime_leases=self._runtime_graph_lifetime_leases,
                source_native_count=self._runtime_graph_source_native_count,
                native_action_manifests=(self._runtime_graph_native_action_manifests),
                recipe_operations=self._runtime_graph_recipe_operations,
                recording_operations=(
                    self._runtime_graph_recording_operations
                    if any(
                        manifest.execution_kind == "backend_command"
                        for manifest in self._runtime_graph_native_action_manifests
                    )
                    else ()
                ),
                parallel_dispatch_groups=self._parallel_dispatch_groups,
            )
        )
        self._runtime_graph_builder = _new_runtime_graph_builder(
            self._explicit_map_source_groups
        )
        self._dispatch_count = 0
        self._runtime_graph_arg_names = set()
        self._runtime_graph_dispatches = []
        self._pending_ir_nodes = []
        self._runtime_graph_fixed_args = {}
        self._runtime_graph_lifetime_leases = []
        self._runtime_graph_source_native_count = 0
        self._runtime_graph_native_action_manifests = []
        self._runtime_graph_recipe_operations = []
        self._runtime_graph_recording_operations = []
        self._parallel_dispatch_groups = ()

        self._active_bounded_publication = None

    def _append_native(self, node, *, prewarm=False, admission="explicit"):
        if admission not in ("explicit", "auto"):
            raise TaichiRuntimeError(
                "Graph native admission must be 'explicit' or 'auto'"
            )
        if self._component_capture is not None:
            return self._component_capture.append_native(self, compile_native_graph_node(node), admission=admission)
        describe = None if prewarm else getattr(node, "_graph_recipe_description", None)
        executable = None if describe is None else describe()
        if executable is None:
            executable = compile_native_graph_node(node)
        if prewarm:
            executable.prewarm()
        return self._append_native_executable(executable, admission=admission)

    def _append_native_executable(self, executable, *, admission):
        """Record a frozen native executable during build, never during replay."""
        root_actions = executable.recordable_root_actions(
            f"__native_root_{len(self._nodes)}_{self._dispatch_count}"
        )
        if root_actions is not None:
            root_actions = tuple(root_actions)
            if not root_actions:
                raise TaichiRuntimeError("A native root expansion must contain an action")
            for action in root_actions:
                self._append_native_executable(action, admission=admission)
            return self
        structured = executable.recordable_sequence
        if structured is not None:
            sequence = Sequential()
            sequence._append_recordable_sequence(structured, executable)
            return self.append(sequence)
        action = executable.recordable_action
        if action is not None and action.backend_command_recording is not None:
            backend = _backend_name(_ti_core.arch_name(impl.current_cfg().arch))
            if not action.supports_backend(backend):
                raise TaichiRuntimeError(
                    "Backend command action is compiled for "
                    f"{action.backend_command_recording.backend}, not the active "
                    f"{backend} backend"
                )
            capture_recipe = _recordable_cuda_capture(action, backend)
            if capture_recipe is not None:
                compiled = _CompiledNativeGraphNode(executable)
                # Retained addon workspace and other private resources belong
                # to the CGraph binding frame too. Validate conflicts before
                # mutating the native builder, at this cold build boundary.
                for name, value in compiled.fixed_runtime_args.items():
                    existing = self._runtime_graph_fixed_args.get(name)
                    if existing is not None and existing is not value:
                        raise TaichiRuntimeError(
                            "CUDA capture actions provide conflicting fixed "
                            f"binding {name!r}"
                        )
                capture_recipe.append_to_graph(
                    self._ensure_runtime_graph_builder(),
                    impl.get_runtime().prog,
                )
                self._dispatch_count += 1
                self._runtime_graph_arg_names.update(
                    compiled.recording_runtime_arg_names
                )
                self._runtime_graph_fixed_args.update(compiled.fixed_runtime_args)
                self._runtime_graph_lifetime_leases.extend(compiled.lifetime_leases)
                self._runtime_graph_source_native_count += compiled.source_native_count
                self._runtime_graph_native_action_manifests.extend(
                    compiled.native_action_manifests
                )
                self._pending_ir_nodes.append(compiled.ir_node)
                self._runtime_graph_recording_operations.append(("native", executable))
                if self._capture_recipe_sources:
                    self._runtime_graph_recipe_operations.append(
                        ("native", executable, admission)
                    )
                # Provider pointers are JIT-only and must never leak into the
                # backend-neutral serialized Graph schema.
                self._aot_graph_plan.mark_internal_fixed_bindings()
                return self
        if admission == "auto":
            backend = _backend_name(_ti_core.arch_name(impl.current_cfg().arch))
            validate_native_auto_admission(executable, backend)
        self._active_bounded_publication = None
        self._flush_graph_builder()
        compiled = _CompiledNativeGraphNode(executable)
        if action is not None:
            # Public provider ports can refer to storage owned by the enclosing
            # Graph. Keep the provider's symbolic schema intact, but carry the
            # enclosing declarations into the compiled node's binding frame.
            symbol_groups = [executable.graph_binding_symbols]
            symbol_groups.extend(symbols for _, symbols in action.dispatches)
            for symbols in symbol_groups:
                for symbol in symbols:
                    declared = self._declared_private_bindings.get(symbol.name)
                    if declared is None:
                        continue
                    expected, requirement = declared
                    if symbol is not expected:
                        raise TaichiRuntimeError(
                            f"Graph private binding {symbol.name!r} must use the "
                            "symbol returned by private_ndarray()"
                        )
                    previous = compiled.fixed_runtime_args.get(symbol.name)
                    if previous is not None and previous is not requirement:
                        raise TaichiRuntimeError(
                            f"Graph internal fixed binding {symbol.name!r} is already defined"
                        )
                    compiled.fixed_runtime_args[symbol.name] = requirement
                    self._aot_graph_plan.mark_internal_fixed_bindings()
        self._nodes.append(compiled)
        return self

    @staticmethod
    def _control_name(value, role):
        return _graph_control_name(value, role)

    @classmethod
    def _control_names(cls, values, role):
        return _graph_control_names(values, role)

    def while_loop(
        self,
        condition,
        body,
        *,
        predicate,
        max_iterations,
        control_inputs=(),
        carried_state=(),
        counter=None,
        status=None,
        chunk_size=None,
        vulkan_first_chunk_strategy="auto",
        masked_execution=False,
        lowering_mode="auto",
        name="while",
    ):
        """Append a structured, capped while region.

        ``condition`` computes ``predicate`` from any number of declared
        ``control_inputs``. Nonzero means continue. ``body`` updates the fixed
        ``carried_state`` and optional exact iteration ``counter``. An optional
        user-defined ``status`` resource records why iteration terminated; it
        is observed with the predicate but never interpreted by Graph. Backend
        lowering is selected automatically unless ``lowering_mode`` requests
        a portable or required-native path. Vulkan compound submission honors
        an explicit per-region ``chunk_size`` and can select ``compact`` or
        ``coarse_conditional`` for its first chunk through
        ``vulkan_first_chunk_strategy``.
        """
        self._flush_graph_builder()
        predicate_name = self._control_name(predicate, "while predicate")
        counter_name = (
            None if counter is None else self._control_name(counter, "while counter")
        )
        status_name = (
            None if status is None else self._control_name(status, "while status")
        )
        self._nodes.append(
            _CompiledWhileGraphNode(
                condition,
                body,
                predicate=predicate_name,
                control_inputs=self._control_names(
                    control_inputs, "while control_inputs"
                ),
                carried_state=self._control_names(carried_state, "while carried_state"),
                max_iterations=max_iterations,
                counter=counter_name,
                status=status_name,
                chunk_size=chunk_size,
                vulkan_first_chunk_strategy=vulkan_first_chunk_strategy,
                masked_execution=masked_execution,
                lowering_mode=lowering_mode,
                name=name,
            )
        )
        return self

    def if_then_else(
        self,
        condition,
        then_region,
        *,
        predicate,
        control_inputs=(),
        else_region=None,
        lowering_mode="auto",
        name="if",
    ):
        """Append a structured conditional region."""
        self._flush_graph_builder()
        self._nodes.append(
            _CompiledIfGraphNode(
                condition,
                then_region,
                else_region,
                predicate=self._control_name(predicate, "if predicate"),
                control_inputs=self._control_names(control_inputs, "if control_inputs"),
                lowering_mode=lowering_mode,
                name=name,
            )
        )
        return self

    def switch(
        self,
        condition,
        branches,
        *,
        selector,
        control_inputs=(),
        default_region=None,
        lowering_mode="auto",
        name="switch",
    ):
        """Append a zero-based structured switch region."""
        self._flush_graph_builder()
        self._nodes.append(
            _CompiledSwitchGraphNode(
                condition,
                tuple(branches),
                default_region,
                selector=self._control_name(selector, "switch selector"),
                control_inputs=self._control_names(
                    control_inputs, "switch control_inputs"
                ),
                lowering_mode=lowering_mode,
                name=name,
            )
        )
        return self

    def observe(self, *values, name="observation"):
        """Append a deferred snapshot of symbolic scalar storage arguments.

        ``Graph.submit()`` captures values on device and returns before host
        readback. Consume the immutable snapshot through
        ``SubmissionTicket.observations()``. Bind ndim=0 ndarrays, canonical dense
        scalar fields, or their program-owned views.
        """
        if name in self._observation_names:
            raise TaichiRuntimeError(
                f"Graph observation name {name!r} is already defined"
            )
        node = _CompiledObservationGraphNode(values, name)
        self._flush_graph_builder()
        self._nodes.append(node)
        self._observation_names.add(name)
        return self

    def append_native(self, node, *, prewarm=False, admission="explicit"):
        """Append a native provider under explicit or fail-closed admission.

        ``admission='auto'`` accepts only a provider that can be integrated
        into the enclosing backend Graph.  ``'explicit'`` preserves the
        diagnostic segmented route for providers whose backend command plan
        is not yet integrated.
        """
        return self._append_native(node, prewarm=prewarm, admission=admission)

    def dispatch_loaded(self, entry, *args):
        """Record a void loaded AOT Kernel on the current borrowed Runtime.

        Arguments are SCALAR, NDARRAY or ARGPACK symbols. Bind JIT arrays with ``bind``
        to prepare once and reuse their storage without copies. The module
        remains an explicit owner; closing it invalidates this Graph. This
        command boundary is not a Python kernel compilation or a serializable
        AOT definition. Sequential regions preserve this segmented boundary;
        native-required control needs a separate device-region qualification.
        """
        from taichi_forge.graph._loaded import LoadedKernelExecutable

        executable = LoadedKernelExecutable(entry, args)
        self._append_native_executable(executable, admission="explicit")
        self._aot_graph_plan.mark_internal_fixed_bindings()
        return self

    def dispatch_loaded_plan(self, module, name, arguments, *, execution="preserve"):
        """Record one module-scoped Plan call with named Graph input symbols.

        Control, private resources and initialization stay in the native Plan.
        ``execution='device'`` requires a prepared CUDA Graph/Vulkan command path;
        ``'preserve'`` keeps the artifact's selected executor, including Host
        control. This outer boundary remains segmented. Bind then initialize
        explicitly to keep one-time initialization out of repeat submission.
        """
        from taichi_forge.graph._loaded import LoadedPlanExecutable

        self._append_native_executable(
            LoadedPlanExecutable(module, name, arguments, execution=execution), admission="explicit"
        )
        self._aot_graph_plan.mark_internal_fixed_bindings()
        return self

    def dispatch_loaded_component(
        self, instance, *, values=None, dimensions=None, arguments=None, execution="preserve"
    ):
        """Record an instance's complete loaded component Plan.

        Only public values, non-layout active counts and explicit arguments
        require Graph symbols. The instance supplies its hidden resource ABI.
        Preparation captures immutable arguments and pins this exact instance;
        closing it revokes new submissions. Internal Plan control remains
        native, while the outer call retains an explicit segmented boundary.
        """
        from taichi_forge.graph._loaded import LoadedComponentExecutable

        self._append_native_executable(
            LoadedComponentExecutable(
                instance, values=values, dimensions=dimensions, arguments=arguments, execution=execution
            ),
            admission="explicit",
        )
        self._aot_graph_plan.mark_internal_fixed_bindings()
        return self
