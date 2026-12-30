"""Graph lifecycle, binding, preflight and submission."""

import itertools
import math
import os
import struct
import threading
import time
import warnings
import weakref
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from types import MappingProxyType
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from taichi_forge._lib import core as _ti_core
from taichi_forge._contracts import (
    DYNAMIC_WORK_SCHEMA_VERSION,
    GRAPH_PIPELINE_SCHEMA_VERSION,
    STRUCTURED_CONTROL_SCHEMA_VERSION,
)
from taichi_forge.aot.utils import produce_injected_args_for_graph
from taichi_forge.graph._control_flow._control_policy import ControlPolicy, _ObservedControlPolicy, _RotatingChoicePolicy
from taichi_forge.graph._array_extent import ArrayExtent, private_array_shape
from taichi_forge.lang import _torch_saved, enums, impl, kernel_impl, ops
from taichi_forge.lang._ndarray import Ndarray, ScalarNdarray, StructNdarray
from taichi_forge.lang._storage_view import (
    DenseNdarrayView,
    StorageDescription,
    analyze_storage_alias,
    describe_storage,
    ndarray_view,
    validate_storage_owner,
)
from taichi_forge.lang._texture import Texture, TextureCollection
from taichi_forge.lang.argpack import ArgPack, ArgPackType
from taichi_forge.lang.exception import TaichiCompilationError, TaichiRuntimeError
from taichi_forge.lang.field import ScalarField
from taichi_forge.lang.util import to_numpy_type
from taichi_forge.lang.matrix import Matrix, MatrixField, MatrixType
from taichi_forge.types._argument_descriptor import (
    describe_element_type,
)
from taichi_forge.types import ndarray_type
from taichi_forge.types.annotations import template
from taichi_forge.types.primitive_types import f32, i32, u32, u64
from taichi_forge.types.ray_type import _AccelerationStructureResource
from taichi_forge.types.texture_type import FORMAT2TY_CH, TY_CH2FORMAT
from taichi_forge.graph._native import (
    BackendCommandGraphAction,
    BoundedPublicationTarget,
    GraphTemporaryBuffer,
    NativeActionManifest,
    PreparedGraphBindings,
    ProviderOwnedNdarrayBinding,
    RecordableGraphAction,
    VulkanBufferCommand,
    VulkanBufferCommandRecording,
    _CudaGraphCaptureRecipe,
    compile_native_graph_node,
    native_action_manifest,
    validate_native_auto_admission,
)
from taichi_forge.graph._ir import (
    BoundedDomain,
    DispatchNode,
    IfRegion,
    GraphAccess,
    InternalNdarrayRequirement,
    NativeCallNode,
    ObservationNode,
    ParallelBranchSummary,
    ParallelEffectDependency,
    ResourceEffect,
    RuntimeBinding,
    SequentialRegion,
    SwitchRegion,
    WhileRegion,
    analyze_elementwise_fusion,
    analyze_graph_ir,
    analyze_parallel_candidate,
    graph_ir_to_dict,
    plan_temporary_memory,
)
from taichi_forge.graph._execution._submission import (
    SubmissionPacer,
    _new_submission_lane,
    _reserve_paced_submission,
)
from taichi_forge.graph._optimization import (
    _CUDA_CONDITIONAL_CONTROL_RECIPE_ID,
    _CUDA_CONTROL_RECIPE_IDS,
    _CUDA_MASKED_CONTROL_RECIPE_ID,
    _CUDA_NESTED_DEVICE_UPDATE_CONTROL_RECIPE_ID,
    _CUDA_NESTED_CONDITIONAL_CONTROL_RECIPE_ID,
    _CUDA_NESTED_MASKED_CONTROL_RECIPE_ID,
    _GraphBoundedExecutionRecipeManifest,
    _GraphFusionQualificationCache,
    _GraphMemoryRecipeManifest,
    _GraphOffloadFusionRecipeManifest,
    _GraphSparseTraversalRecipeManifest,
    _build_executable_optimization_space,
)
from taichi_forge.graph._recipes import GraphDefinition
from taichi_forge.graph._construction._arguments import Arg, ArgKind, flatten_args
from taichi_forge.graph._execution._bindings import (
    GraphBindingSet,
    GraphInvocationBatch,
    _GraphBindingPlan,
    _GraphBindingVersion,
    _GraphControlBindingCertificate,
    _GraphMemoryRecipeCertificate,
    _PreparedGraphInvocation,
    _graph_submission_guards,
    _snapshot_graph_binding_value,
)
from taichi_forge.graph._construction._builder import _GraphAssembly
from taichi_forge.graph._control_flow._capabilities import (
    _CUDA_NESTED_CONDITIONAL_ROUTE,
    _CUDA_NESTED_DEVICE_UPDATE_ROUTE,
    _CUDA_NESTED_MASKED_ROUTE,
    _cuda_structured_control_lowering,
    _cuda_structured_control_routes,
    dynamic_work_capabilities,
    structured_control_capabilities,
)
from taichi_forge.graph._control_flow._control import (
    _CompiledIfGraphNode,
    _CompiledSequentialRegionNode,
    _CompiledSwitchGraphNode,
    _CompiledWhileGraphNode,
    _compile_native_nested_while_runtime_node,
    _control_scalar_values,
    _prepare_structured_definition_tree,
    _save_cuda_branch_decision,
    _structured_control_binding_plan,
    _structured_root_call_sites,
    _try_trial_arms,
    _vulkan_compound_strategy_codes,
)
from taichi_forge.graph._construction._dispatch import (
    BoundedDispatchCapabilities,
    BoundedDispatchHandle,
    BoundedDispatchSnapshot,
    HostBoundedDispatchHandle,
    OrderedSegmentDispatchSnapshot,
    OrderedSegmentedDispatchSnapshot,
    _DeviceExtentGraphContract,
    _backend_name,
    _cuda_nested_device_update_available,
    _prepare_bounded_dispatch_packet,
    _prepare_ordered_segment_dispatch,
    _vulkan_max_compute_work_group_count_x,
    bounded_dispatch_capabilities,
    segmented_dispatch_begin,
    segmented_dispatch_count,
    segmented_dispatch_end,
    segmented_dispatch_index,
)
from taichi_forge.graph._construction._dispatch_ir import (
    _compiled_dispatch_ir_nodes,
    _decode_exact_map_partition,
    _metadata_resource_effect,
    _new_runtime_graph_builder,
    gen_cpp_kernel,
)
from taichi_forge.graph._construction._fusion import (
    _QualifiedFusionRuntimeSelector,
    _graph_fusion_group_size,
    _graph_fusion_runtime_scope,
    _graph_fusion_source_groups,
)
from taichi_forge.graph._execution._instances import (
    _CudaWhileSubmissionRegion,
    _GraphExecutable,
    _GraphInstance,
    _GraphWorkspaceLanePool,
    _control_policy_for_submission,
    _cuda_loop_choice,
    _prefer_slot_local_probes,
    _with_probe_frame,
    _workspace_lane_configuration,
)
from taichi_forge.graph._construction._kernel_recipes import _graph_memory_symbolic_abi, _kernel_task_manifests
from taichi_forge.graph._execution._observations import (
    GraphObservationSnapshot,
    _GraphObservationArenaLease,
    _GroupedObservationLayout,
    _LatestObservations,
    _SKIP_OBSERVATION,
    _copy_observation_result,
)
from taichi_forge.graph._construction._pipeline import (
    _discover_branch_join_sources,
    _discover_cuda_recording_partition_sources,
    _gpu_plan_logical_order,
    _graph_pipeline_definition,
    _lower_mixed_backend_regions,
    _normalize_parallel_branch_indices,
    _parallel_logical_root_children,
    _pipeline_task_manifests,
    _structured_compiled_regions,
)
from taichi_forge.graph._reporting._pipeline_reports import (
    GraphPipelineBoundedDispatchReport,
    GraphPipelineReport,
    GraphPipelineStageReport,
    GraphSubmissionExecutionTelemetry,
    GraphSubmissionQueueTelemetry,
    GraphSubmissionRegionTelemetry,
    GraphSubmissionTelemetry,
)
from taichi_forge.graph._construction._recording import (
    _merge_fixed_runtime_args,
    _merge_temporary_actions,
    _plain_snapshot_segment,
    _recording_dispatch_ir_nodes,
)
from taichi_forge.graph._construction._replay_recipes import (
    _CONTROL_RECIPE_ROUTES,
    _clone_control_recipe_runtime_node,
    _clone_recipe_sequential,
    _cuda_structured_control_recipe_domain,
    _dispatch_leaf_count,
    _record_frozen_recipe_dispatch,
    _restore_frozen_recipe_bindings,
)
from taichi_forge.graph._reporting._reports import (
    GraphBranchReport,
    GraphControlFlowInvocation,
    GraphControlFlowTrace,
    GraphExecutionCounters,
    GraphExecutionReport,
    GraphExecutionSegmentReport,
    GraphReplayAttribution,
    GraphWhileReport,
    ParallelCandidateReport,
    ParallelRuntimeAliasFact,
    ParallelStorageFact,
    _empty_backend_stats,
    _execution_report,
)
from taichi_forge.graph._construction._array_shape import freeze_shapes, recorded_symbols, shape_request
from taichi_forge.graph._construction._disjoint import freeze_pairs, validate_pairs
from taichi_forge.graph._construction._requirements import (
    _certify_graph_invocation_pair,
    _check_saved_graph_value,
    _describe_parallel_storage,
    _graph_bounded_recipe_scope,
    _graph_definition_semantic_root,
    _graph_memory_disjoint_pairs,
    _graph_memory_layout_requirements,
    _graph_native_preparation_nodes,
    _graph_public_resource_accesses,
    _graph_resource_binding_requirements,
    _parallel_storage_description,
    _parallel_storage_fact,
    _saved_collective_reader,
    _unsupported_parallel_storage_fact,
    _workspace_concurrency_spec_eligible,
)
from taichi_forge.graph._execution._runtime_nodes import (
    _CompiledCGraphNode,
    _CompiledNativeGraphNode,
    _FrozenNativeGraphNode,
    _GraphRunContext,
    _PublicationGuard,
    _RecordingDispatch,
    _optix_scene_signature,
)
from taichi_forge.graph._execution._snapshot_replay import (
    _CompiledObservationGraphNode,
    _ObservationReplay,
    _OrderedCapture,
    _control_probe_bindings,
    _decision_runs,
    _decision_suffix,
    _observation_pack_batch_kernel,
    _optional_control_segments,
    _ordered_submission_nodes,
    _same_snapshot_binding,
    _snapshot_dispatch_effects,
    _snapshot_only_dispatches,
    _vulkan_choice_recording,
)
from taichi_forge.graph._execution._storage import (
    GraphOwnedNdarray,
    _GraphInternalNdarraySpec,
    _GraphOrderedTemporaryArena,
    _GraphTemporaryArena,
    _graph_internal_storage_bytes,
    _materialize_graph_internal_bindings,
)
from taichi_forge.graph._reporting._telemetry import (
    _ControlFlowTraceRecorder,
    _GraphStructuredTelemetryRecorder,
    _normalize_submission_telemetry_mode,
    _pack_structured_submission_telemetry,
    _queue_submission_delta,
    _queue_submission_snapshot,
)
from taichi_forge.graph._execution._tickets import SubmissionTicket, _GraphTerminalControlReport, _GraphTerminalObservation


def _replay_recipe_cgraph_node(
    node,
    assembly,
    map_source_groups,
    *,
    parallel_dispatch_groups=(),
    parallel_disjoint_pairs=(),
):
    if not node.recipe_operations:
        raise TaichiRuntimeError(
            "selected complete Graph recipe has no frozen CGraph replay source"
        )
    builder = GraphBuilder(
        _capture_recipe_sources=False,
        _explicit_map_source_groups=tuple(map_source_groups),
    )
    for operation in node.recipe_operations:
        kind = operation[0]
        if kind == "dispatch":
            _, kernel_cpp, args, label, *recipe_sources = operation
            contracts = ()
            layout_requirements = ()
            rewriters = tuple(
                rewriter
                for rewriter in map(assembly.dispatch_rewriter, recipe_sources)
                if rewriter is not None
            )
            if len(rewriters) > 1:
                raise TaichiRuntimeError(
                    "one Graph dispatch cannot select multiple physical "
                    "kernel recipe families simultaneously"
                )
            if rewriters:
                kernel_cpp, contracts, layout_requirements = rewriters[0]()
            _record_frozen_recipe_dispatch(builder, node, kernel_cpp, args, label)
            if contracts or layout_requirements:
                builder._pending_ir_nodes[-1] = replace(
                    builder._pending_ir_nodes[-1],
                    memory_disjoint_pairs=contracts,
                    memory_layout_requirements=layout_requirements,
                )
            continue
        if kind == "sequential":
            builder.append(
                _clone_recipe_sequential(operation[1], None, assembly=assembly)
            )
            continue
        if kind == "native":
            _, executable, admission = operation
            rewriter = assembly.operation_rewriter(executable)
            if rewriter is None:
                from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource

                if isinstance(executable, FrozenNativeRecipeSource):
                    executable.append_to_graph(builder, admission=admission)
                    continue
                builder._append_native_executable(executable, admission=admission)
            else:
                rewriter(builder, operation)
            continue
        if kind == "bounded":
            source = operation[1]
            rewriter = assembly.operation_rewriter(source)
            if rewriter is None:
                source.materialize(builder, source.selected_strategy)
            else:
                rewriter(builder, operation)
            continue
        if kind == "graph_reduction":
            _, source, label = operation
            # Inputs/outputs may be private aliases. Restore only these stable
            # endpoints; the chosen recipe declares its own scratch and counts.
            _restore_frozen_recipe_bindings(builder, node, (source.values, source.output))
            rewriter = assembly.operation_rewriter(source)
            if rewriter is None:
                source.materialize(
                    builder,
                    None,
                    label=label,
                    record_selection=False,
                )
            else:
                rewriter(builder, operation)
            continue
        raise TaichiRuntimeError(f"unknown frozen Graph recipe operation {kind!r}")
    if parallel_dispatch_groups:
        branch_start = parallel_dispatch_groups[0][0]
        current = builder._pending_ir_nodes[branch_start]
        builder._pending_ir_nodes[branch_start] = replace(
            current,
            memory_disjoint_pairs=tuple(
                sorted(
                    set(current.memory_disjoint_pairs).union(parallel_disjoint_pairs)
                )
            ),
        )
        builder._set_parallel_dispatch_groups(parallel_dispatch_groups)
    builder._flush_graph_builder()
    if len(builder._nodes) != 1 or not isinstance(
        builder._nodes[0], _CompiledCGraphNode
    ):
        raise TaichiRuntimeError(
            "complete Graph CGraph replay did not produce one physical segment"
        )
    return builder._nodes[0]


def _replay_recording_partition_nodes(node, source):
    """Rebuild one frozen CGraph as two ordered backend Graph segments."""

    operations = tuple(node.recipe_operations)
    children = tuple(getattr(node.ir_node, "children", ()))
    if (
        source.dispatch_count != len(operations)
        or len(children) != len(operations)
        or not 0 < source.cut_index < len(operations)
        or any(operation[0] != "dispatch" for operation in operations)
        or any(not isinstance(child, DispatchNode) for child in children)
    ):
        raise TaichiRuntimeError(
            "recording-partition recipe no longer matches its frozen CGraph source"
        )

    builder = GraphBuilder(
        _capture_recipe_sources=False,
        _explicit_map_source_groups=(),
    )
    for index, (operation, child) in enumerate(zip(operations, children), start=1):
        _, kernel_cpp, args, label, *_ = operation
        _record_frozen_recipe_dispatch(builder, node, kernel_cpp, args, label)
        # Keep the frozen semantic/effect contract verbatim.  Recompiling the
        # dispatch recovers the executable packet; it must not silently erase
        # memory, alias, or logical identity metadata owned by the definition.
        builder._pending_ir_nodes[-1] = child
        if index == source.cut_index:
            builder._flush_graph_builder()
    builder._flush_graph_builder()
    nodes = tuple(builder._nodes)
    if (
        len(nodes) != 2
        or any(not isinstance(item, _CompiledCGraphNode) for item in nodes)
        or tuple(item.dispatch_count for item in nodes)
        != (source.cut_index, source.dispatch_count - source.cut_index)
    ):
        raise TaichiRuntimeError(
            "recording-partition recipe did not produce its declared CUDA segments"
        )
    return nodes


class _GraphSpec:
    def _with_recipe_nodes(self, nodes):
        # Frozen specs own control-node paths, reports and native caches. A
        # rebuilt recipe must not acquire those mutable instances, even when
        # its selection only replaces an unrelated map/native region.
        nodes = tuple(
            _clone_control_recipe_runtime_node(node, None)
            if any(
                getattr(root, "_graph_owner_token", None) is not None
                for root in _structured_root_call_sites(node)
            )
            else node
            for node in nodes
        )
        return _GraphSpec(
            nodes,
            declared_disjoint=self.declared_disjoint,
            declared_shapes=self.declared_shapes,
            graph_memory_sources=self._graph_memory_sources,
            graph_offload_fusion_sources=self._graph_offload_fusion_sources,
            graph_sparse_traversal_sources=self._graph_sparse_traversal_sources,
            graph_range_dispatch_sources=self._graph_range_dispatch_sources,
            graph_kernel_configuration_sources=self._graph_kernel_configuration_sources,
            graph_bounded_sources=self._graph_bounded_sources,
            graph_reduction_sources=self._graph_reduction_sources,
            graph_native_algorithm_sources=self._graph_native_algorithm_sources,
        )

    def freeze_native_recipe_sources(self):
        """Detach opt-in native owners without mutating any live Graph/builder."""
        from copy import copy
        from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource

        nodes = []
        changed = False
        for node in self.nodes:
            if isinstance(node, _CompiledNativeGraphNode) and not isinstance(
                node, _FrozenNativeGraphNode
            ):
                freeze = getattr(node.executable, "_freeze_graph_recipe_source", None)
                source = None if freeze is None else freeze()
                if source is not None:
                    if not isinstance(source, FrozenNativeRecipeSource):
                        raise TypeError(
                            "native recipe freeze requires a cold reconstruction source"
                        )
                    if (
                        node.fixed_runtime_args
                        or node.temporary_actions
                        or node.derived_runtime_arg_names
                    ):
                        raise ValueError(
                            "detachable native recipes cannot retain private Graph bindings"
                        )
                    node = _FrozenNativeGraphNode(node, source)
                    changed = True
            if not isinstance(node, _CompiledCGraphNode):
                nodes.append(node)
                continue
            operations = []
            removed_leases, retained_leases = set(), set()
            detached = False
            for operation in node.recipe_operations:
                if operation[0] == "native":
                    executable = operation[1]
                    freeze = getattr(executable, "_freeze_graph_recipe_source", None)
                    source = None if freeze is None else freeze()
                    if source is not None:
                        if not isinstance(source, FrozenNativeRecipeSource):
                            raise TypeError("native recipe freeze requires a cold reconstruction source")
                        action = executable.recordable_action
                        if action.fixed_bindings or action.temporary_bindings:
                            raise ValueError("detachable native recipes cannot retain private Graph bindings")
                        removed_leases.update(id(lease) for lease in (executable, *executable.lifetime_leases))
                        operation = ("native", source, operation[2])
                        detached = True
                    elif not isinstance(executable, FrozenNativeRecipeSource):
                        retained_leases.update(id(lease) for lease in (executable, *executable.lifetime_leases))
                operations.append(operation)
            if detached:
                node = copy(node)
                node._frozen_pipeline_task_manifests = _pipeline_task_manifests(node)
                node.compiled_graph = None
                node._jit_cache = None
                node.recipe_operations = tuple(operations)
                # The frozen definition has no physical recording. Its next
                # materialization creates new commands with independent leases.
                node.recording_operations = ()
                node.lifetime_leases = tuple(
                    lease
                    for lease in node.lifetime_leases
                    if id(lease) not in removed_leases or id(lease) in retained_leases
                )
                node._requires_recipe_materialization = True
                changed = True
            nodes.append(node)
        return self._with_recipe_nodes(nodes) if changed else self

    def materialize_baseline_sources(self, definition):
        """Instantiate detached segments and mutable control state at compile."""
        if (
            not self.structured_control_count
            and not self.observation_count
            and not any(
                isinstance(node, _FrozenNativeGraphNode)
                or getattr(node, "_requires_recipe_materialization", False)
                for node in self.nodes
            )
        ):
            return self
        from taichi_forge.graph._recipes.runtime_assembly import (
            GraphRuntimeRecipeAssembly,
        )

        assembly = GraphRuntimeRecipeAssembly(definition)
        nodes = []
        for node in self.nodes:
            if isinstance(
                node, (_FrozenNativeGraphNode, _CompiledObservationGraphNode)
            ):
                node = node.materialize()
            elif getattr(node, "_requires_recipe_materialization", False):
                groups = tuple(
                    tuple(int(item.split(":")[1]) for item in group)
                    for group in node.composer_source_groups
                    if len(group) > 1 and all(item is not None for item in group)
                )
                node = _replay_recipe_cgraph_node(node, assembly, groups)
            nodes.append(node)
        variant = self._with_recipe_nodes(nodes)
        variant._definition_source_spec = self
        return variant

    def __init__(
        self,
        nodes,
        aot_graph_builder=None,
        aot_compiled_graph=None,
        graph_memory_sources=(),
        graph_offload_fusion_sources=(),
        graph_sparse_traversal_sources=(),
        graph_range_dispatch_sources=(),
        graph_kernel_configuration_sources=(),
        graph_bounded_sources=(),
        graph_reduction_sources=(),
        graph_native_algorithm_sources=(),
        declared_disjoint=(),
        declared_shapes=(),
    ):
        self.declared_disjoint = declared_disjoint
        self.declared_shapes = declared_shapes
        source_nodes = tuple(nodes)
        structured_control_nodes = _prepare_structured_definition_tree(source_nodes)
        resource_requirements, self._image_aliases = _graph_resource_binding_requirements(source_nodes)
        self._argpack_binding_requirements = tuple(
            arg for arg in resource_requirements if arg.tag == getattr(ArgKind, "ARGPACK", None)
        )
        self._texture_binding_requirements = tuple(
            arg
            for arg in resource_requirements
            if arg.tag
            in (
                ArgKind.TEXTURE,
                ArgKind.RWTEXTURE,
                getattr(ArgKind, "TEXTURE_COLLECTION", None),
            )
        )
        self._acceleration_structure_binding_requirements = tuple(
            arg
            for arg in resource_requirements
            if arg.tag == getattr(ArgKind, "ACCELERATION_STRUCTURE", None)
        )
        structured_owner_token = object()
        self.pre_optimization_ir_root = SequentialRegion(
            tuple(node.ir_node for node in source_nodes), name="graph"
        )
        self.pre_optimization_ir_analysis = analyze_graph_ir(
            self.pre_optimization_ir_root
        )
        self.memory_disjoint_pairs = _graph_memory_disjoint_pairs(
            self.pre_optimization_ir_root
        )
        self.memory_layout_requirements = _graph_memory_layout_requirements(
            self.pre_optimization_ir_root
        )
        self.memory_recipe_binding_names = tuple(
            sorted(
                {
                    *(item[0] for item in self.memory_layout_requirements),
                    *(name for pair in self.memory_disjoint_pairs for name in pair),
                }
            )
        )
        self.temporary_memory_plan = plan_temporary_memory(
            self.pre_optimization_ir_root
        )
        self.nodes, self.optimization = _lower_mixed_backend_regions(source_nodes)
        variants = tuple(
            node.publication_variant for node in self.nodes
            if isinstance(node, _CompiledCGraphNode) and node.publication_variant is not None
        )
        self.publication_guard = (
            _PublicationGuard(pair for variant in variants for pair in variant.disjoint_pairs)
            if variants else None
        )
        self._pipeline_definition_cache = None
        applied_groups = sum(
            getattr(node, "composer_applied_groups", 0) for node in self.nodes
        )
        applied_source_groups = tuple(
            tuple(f"graph/{source_index}:{node.ir_node.name}/{item}" for item in group)
            for source_index, node in enumerate(source_nodes)
            for group in getattr(node, "composer_source_groups", ())
            if all(item is not None for item in group)
        )
        lowering_available = any(
            getattr(node, "composer_lowering_available", False) for node in self.nodes
        )
        self.fusion_plan = analyze_elementwise_fusion(
            self.pre_optimization_ir_root,
            applied_groups=applied_groups,
            applied_source_groups=applied_source_groups,
            lowering_available=lowering_available,
        )
        backend = _backend_name(_ti_core.arch_name(impl.current_cfg().arch))
        self._graph_branch_join_sources = _discover_branch_join_sources(
            source_nodes,
            backend,
        )
        self._graph_recording_partition_sources = (
            _discover_cuda_recording_partition_sources(source_nodes, backend)
        )
        control_recipe_domains = []
        for node_index, source_node in enumerate(source_nodes):
            roots = tuple(_structured_root_call_sites(source_node))
            if not roots:
                continue
            controls = tuple(
                node
                for node in structured_control_nodes
                if any(
                    node.region_path == root.region_path
                    or node.region_path.startswith(root.region_path + "/")
                    for root in roots
                )
            )
            recipe_ids, selected_recipe_id = _cuda_structured_control_recipe_domain(
                (source_node,),
                controls,
                backend,
            )
            if recipe_ids:
                control_recipe_domains.append(
                    (node_index, tuple(recipe_ids), selected_recipe_id)
                )
        self.control_recipe_domains = tuple(control_recipe_domains)
        # Retain the selected single-domain metadata for the complete-recipe
        # provider. Qualified runtime fusion has its own map-only space.
        if len(self.control_recipe_domains) == 1:
            _, control_recipe_ids, selected_control_recipe_id = (
                self.control_recipe_domains[0]
            )
        else:
            control_recipe_ids, selected_control_recipe_id = (), ""
        self.control_recipe_ids = tuple(control_recipe_ids)
        self.selected_control_recipe_id = selected_control_recipe_id

        self._optimization_backend = backend
        self._executable_optimization_space = None
        self._graph_memory_sources = tuple(graph_memory_sources)
        self._graph_offload_fusion_sources = tuple(graph_offload_fusion_sources)
        self._graph_sparse_traversal_sources = tuple(graph_sparse_traversal_sources)
        self._graph_range_dispatch_sources = tuple(graph_range_dispatch_sources)
        self._graph_kernel_configuration_sources = tuple(graph_kernel_configuration_sources)
        self._graph_bounded_sources = tuple(graph_bounded_sources)

        self._graph_reduction_sources = tuple(graph_reduction_sources)
        self._graph_native_algorithm_sources = tuple(graph_native_algorithm_sources)
        self._aot_graph_builder = aot_graph_builder
        self._aot_compiled_graph = aot_compiled_graph
        self.needs_runtime_args = any(n.needs_runtime_args for n in self.nodes)
        self.dispatch_count = sum(getattr(n, "dispatch_count", 0) for n in self.nodes)
        self.native_count = sum(
            getattr(n, "source_native_count", 0) for n in self.nodes
        )
        self.structured_control_nodes = structured_control_nodes
        self.structured_control_roots = tuple(
            node for node in structured_control_nodes if node.control_depth == 1
        )
        self.structured_while_roots = tuple(
            node
            for node in self.structured_control_roots
            if isinstance(node, _CompiledWhileGraphNode)
        )
        self.supports_native_structured_submission = bool(
            self.structured_control_roots
        ) and all(
            node.supports_native_submission for node in self.structured_control_roots
        )
        self.control_binding_plan = _structured_control_binding_plan(
            self.structured_control_nodes
        )
        self.structured_control_count = len(self.structured_control_nodes)
        # Only loops allocate telemetry records. Keep the arena and every
        # executable on the same dense ordering even across branches.
        self.telemetry_loops = tuple(
            node for node in self.structured_control_nodes if isinstance(node, _CompiledWhileGraphNode)
        )
        self.structured_while_count = len(self.telemetry_loops)
        self.max_structured_depth = max(
            (node.control_depth for node in self.structured_control_nodes),
            default=0,
        )
        self.observation_nodes = tuple(
            n for n in self.nodes if isinstance(n, _CompiledObservationGraphNode)
        )
        self.observation_count = len(self.observation_nodes)
        self._native_preparers = tuple(
            (n, n.recordable_action.backend_command_recording)
            for n in _graph_native_preparation_nodes(self.nodes)
            if isinstance(n.recordable_action, BackendCommandGraphAction)
            and callable(
                getattr(
                    n.recordable_action.backend_command_recording,
                    "prepare_graph_execute",
                    None,
                )
            )
        )
        self.temporary_actions = _merge_temporary_actions(self.nodes)
        self._temporary_binding_cache = {}
        self._snapshot_payloads = None
        self._decision_runs = ()
        self._choice_recording = None
        self._idle_tail = (), None
        self._fresh_snapshot_outputs = set()
        self._fresh_arm_inputs = set()
        self._has_optional_phase = False
        # Mutable compatibility dictionaries still need a fresh owner check on
        # every replay. The cache skips only the exhaustive layout/alias proof
        # after collision-free descriptor equality. Fast-qualified
        # GraphBindingSet versions retain the returned certificate and do not
        # revisit this cache.
        self._memory_recipe_binding_cache = {}
        self.temporary_runtime_arg_names = frozenset().union(
            *(frozenset(action.temporary_bindings) for action in self.temporary_actions)
        )
        self.fixed_runtime_args = _merge_fixed_runtime_args(self.nodes)
        self._probe_bindings = self.fixed_runtime_args
        # These values are immutable scalars or retained ndarray allocations
        # whose identity cannot change before runtime teardown, just like a
        # public ndarray binding. Internal requirements resolve per instance.
        # A single workspace lane may therefore flatten them once together
        # with a published BindingVersion. Provider-controlled or otherwise
        # replaceable fixed values remain on the validated replay path.
        self._stable_fixed_binding_frame = bool(self.fixed_runtime_args) and all(
            isinstance(
                value,
                (InternalNdarrayRequirement, Ndarray, ProviderOwnedNdarrayBinding,
                 DenseNdarrayView, ScalarField, MatrixField, int, float),
            )
            for value in self.fixed_runtime_args.values()
        )
        self.internal_storage_bytes = _graph_internal_storage_bytes(
            self.fixed_runtime_args
        )
        lifetime_leases = []
        seen_lifetime_leases = set()
        for node in self.nodes:
            for lease in getattr(node, "lifetime_leases", ()):
                identity = id(lease)
                if identity not in seen_lifetime_leases:
                    seen_lifetime_leases.add(identity)
                    lifetime_leases.append(lease)
        self.lifetime_leases = tuple(lifetime_leases)
        # Some providers already fail stale handles closed under the native
        # submission/resource lock. They still remain strong lifetime owners,
        # but do not need a Python validation call before every replay.
        self.runtime_lifetime_leases = tuple(
            lease
            for lease in self.lifetime_leases
            if getattr(lease, "validate_graph_lifetime", None) is not None
            and getattr(lease, "graph_runtime_lifetime_check_required", True)
        )
        self.exclusive_provider_submission = any(
            bool(getattr(lease, "exclusive_graph_submission", False))
            for lease in self.lifetime_leases
        )
        self.native_execution_observer_leases = tuple(
            lease
            for lease in self.lifetime_leases
            if getattr(lease, "_record_synchronous_graph_execution", None) is not None
            or getattr(lease, "_begin_graph_submission_observation", None) is not None
        )
        self.derived_runtime_arg_names = frozenset().union(
            *(
                getattr(node, "derived_runtime_arg_names", frozenset())
                for node in self.nodes
            )
        )
        all_runtime_arg_names = frozenset().union(
            *(
                getattr(
                    node,
                    "recording_runtime_arg_names",
                    node.runtime_arg_names,
                )
                for node in self.nodes
            )
        )
        self._saved_read_only = None
        self.runtime_arg_names = all_runtime_arg_names.difference(
            (
                *self.fixed_runtime_args,
                *self.temporary_runtime_arg_names,
                *self.derived_runtime_arg_names,
            )
        )
        for shape in self.declared_shapes:
            if shape.name not in self.runtime_arg_names:
                raise ValueError(f"require_shape needs a public ndarray port, got {shape.name!r}")
        self.snode_tree_dependencies = frozenset().union(
            *(n.snode_tree_dependencies for n in self.nodes)
        )
        self.snode_tree_dependency_info = frozenset().union(
            *(n.snode_tree_dependency_info for n in self.nodes)
        )
        public_names = tuple(sorted(self.runtime_arg_names))
        static_fast_path_blockers = []
        if self.runtime_lifetime_leases:
            static_fast_path_blockers.append("volatile_lifetime_provider")
        has_uncertified_binding_validation = any(
            callable(getattr(lease, "validate_graph_bindings", None))
            and getattr(
                lease,
                "graph_publish_time_binding_validation_stable",
                False,
            )
            is not True
            for lease in self.lifetime_leases
        )
        has_dynamic_argument_binding = any(
            callable(getattr(lease, "bind_graph_arguments", None))
            for lease in self.lifetime_leases
        )
        has_dynamic_submission_owners = any(
            callable(getattr(lease, "graph_submission_owners", None))
            for lease in self.lifetime_leases
        )
        has_dynamic_binding_hook = (
            has_dynamic_argument_binding or has_dynamic_submission_owners
        )
        if has_uncertified_binding_validation or has_dynamic_binding_hook:
            # A certified type/shape check can be discharged when publishing
            # an immutable BindingVersion. Resource replacement and exact
            # per-submission owners are dynamic by definition and therefore
            # always keep replay on the validated slow path.
            static_fast_path_blockers.append("volatile_runtime_provider")
        if self.fixed_runtime_args:
            static_fast_path_blockers.append("lane_fixed_bindings")
        if self.derived_runtime_arg_names:
            static_fast_path_blockers.append("provider_derived_bindings")
        if self.temporary_actions:
            static_fast_path_blockers.append("lane_temporary_bindings")
        dynamic_overlay_names = frozenset(
            (
                *self.fixed_runtime_args,
                *self.derived_runtime_arg_names,
                *self.temporary_runtime_arg_names,
            )
        )
        self.control_publish_frame_stable = (
            not has_dynamic_argument_binding
            and not dynamic_overlay_names.intersection(self.control_binding_plan.names)
        )
        self.memory_recipe_publish_frame_stable = (
            not has_dynamic_argument_binding
            and not dynamic_overlay_names.intersection(self.memory_recipe_binding_names)
        )
        self.native_publish_frame_stable = (
            # A final native frame can be checked at bind/update even if an
            # unrelated binding keeps the enclosing Graph on its slow path.
            not has_dynamic_argument_binding
            and all(
                not dynamic_overlay_names.intersection(recording.binding_names)
                for _, recording in self._native_preparers
            )
        )
        self.observation_publish_frame_stable = (
            not has_dynamic_argument_binding
            and all(
                not dynamic_overlay_names.intersection(node.runtime_arg_names)
                for node in self.observation_nodes
            )
        )
        self.binding_plan = _GraphBindingPlan(
            public_names=public_names,
            public_name_set=self.runtime_arg_names,
            slot_by_name=MappingProxyType(
                {name: index for index, name in enumerate(public_names)}
            ),
            fixed_names=tuple(sorted(self.fixed_runtime_args)),
            derived_names=tuple(sorted(self.derived_runtime_arg_names)),
            temporary_names=tuple(sorted(self.temporary_runtime_arg_names)),
            control_names=self.control_binding_plan.names,
            control_publish_frame_stable=self.control_publish_frame_stable,
            memory_recipe_names=self.memory_recipe_binding_names,
            memory_recipe_publish_frame_stable=(
                self.memory_recipe_publish_frame_stable
            ),
            static_fast_path_blockers=tuple(static_fast_path_blockers),
        )
        self._binding_statistics = {
            "version_builds": 0,
            "flattened_frame_builds": 0,
            "raw_replay_validations": 0,
            "version_fast_replays": 0,
            "version_volatile_replays": 0,
            "control_publish_validations": 0,
            "control_replay_validations": 0,
        }
        self.repeat_count = 0
        self.ir_root = SequentialRegion(
            tuple(node.ir_node for node in self.nodes), name="graph"
        )
        self.ir_analysis = analyze_graph_ir(self.ir_root)
        for node in self.structured_control_nodes:
            node._graph_owner_token = structured_owner_token

    @property
    def definition_semantic_root(self):
        """Return the physical-choice-free input for GraphDefinition."""

        native_algorithm_definition = bool(
            len(self._graph_native_algorithm_sources) == 1
            and not self._graph_reduction_sources
            and not self._graph_memory_sources
            and self.native_count == 1
            and self.dispatch_count == 0
            and self.structured_control_count == 0
            and self.observation_count == 0
            and len(self.nodes) == 1
        )
        if native_algorithm_definition:
            return self._graph_native_algorithm_sources[0].semantic_root

        reduction_definition = bool(
            len(self._graph_reduction_sources) == 1
            and not self._graph_memory_sources
            and self.native_count == 0
            and self.structured_control_count == 0
            and self.observation_count == 0
            and len(self.nodes) == 1
            and self.dispatch_count
            == self._graph_reduction_sources[0].selected_physical_dispatches
        )
        if reduction_definition:
            return self._graph_reduction_sources[0].semantic_root

        return _graph_definition_semantic_root(self.pre_optimization_ir_root)

    @property
    def definition_semantic_sources(self):
        """Return provider source facts without materializing any candidate."""

        sources = []
        for ordinal, source in enumerate(self._graph_memory_sources):
            sources.append(
                {
                    "provider": "graph_memory",
                    "ordinal": ordinal,
                    "label": source.label,
                    "symbolic_abi": _graph_memory_symbolic_abi(source.args),
                }
            )
        for ordinal, source in enumerate(self._graph_offload_fusion_sources):
            sources.append(
                {
                    "provider": "offload_phase_fusion",
                    "ordinal": ordinal,
                    "label": source.label,
                    "symbolic_abi": _graph_memory_symbolic_abi(source.args),
                }
            )
        for ordinal, source in enumerate(self._graph_reduction_sources):
            sources.append(
                {
                    "provider": "graph_reduction",
                    "ordinal": ordinal,
                    "semantics": source.semantics.to_dict(),
                }
            )
        for ordinal, source in enumerate(self._graph_native_algorithm_sources):
            sources.append(
                {
                    "provider": "graph_native_algorithm",
                    "ordinal": ordinal,
                    "semantics": source.semantics,
                }
            )
        return tuple(sources)

    def materialize_complete_recipe(
        self,
        definition,
        recipe,
        assembly,
        *,
        workspace_lanes,
        workspace_saturation,
    ):
        """Build one explicit variant from provider-installed runtime hooks."""

        from taichi_forge.graph._recipes.runtime_assembly import (
            GraphRuntimeRecipeAssembly,
        )

        if not isinstance(assembly, GraphRuntimeRecipeAssembly):
            raise TypeError(
                "complete Graph materialization requires a runtime assembly plan"
            )
        if assembly.definition is not definition or assembly.spec is not self:
            raise ValueError("runtime Graph assembly belongs to another definition")

        map_groups = assembly.map_source_groups

        nodes = []
        node_source_regions = []
        dispatch_offset = 0
        consumed_map_groups = set()
        for node_index, node in enumerate(self.nodes):
            source_indices = assembly.source_node_indices(node_index)
            source_regions = tuple(
                source.region_id
                for source in definition.sources
                if any(source.path.startswith(f"graph/{index}:") for index in source_indices)
            )
            node_expander = assembly.node_expander(node_index)
            if node_expander is not None:
                expanded = tuple(node_expander(node))
                nodes.extend(expanded)
                node_source_regions.extend(source_regions for _ in expanded)
                if isinstance(node, _CompiledCGraphNode):
                    dispatch_offset += _dispatch_leaf_count(node.ir_node)
                continue
            if isinstance(node, _CompiledCGraphNode):
                dispatch_count = _dispatch_leaf_count(node.ir_node)
                local_groups = []
                for group_index, group in enumerate(map_groups):
                    inside = all(
                        dispatch_offset <= index < dispatch_offset + dispatch_count
                        for index in group
                    )
                    intersects = any(
                        dispatch_offset <= index < dispatch_offset + dispatch_count
                        for index in group
                    )
                    if intersects and not inside:
                        raise TaichiRuntimeError(
                            "map-fusion fragment crosses a materialization segment"
                        )
                    if inside:
                        local_groups.append(
                            tuple(index - dispatch_offset for index in group)
                        )
                        consumed_map_groups.add(group_index)
                selected_operation = any(
                    assembly.operation_has_selection(operation)
                    for operation in node.recipe_operations
                )
                parallel_groups, parallel_disjoint_pairs = assembly.parallel_schedule(
                    node_index
                )
                # A complete recipe describes the exact map partition for the
                # whole frozen Graph.  Uncovered dispatches are singleton
                # baseline regions, not permission to inherit the ordinary
                # GraphBuilder's process-wide auto composer.  Replay every
                # fusion-capable CGraph segment even when its exact group list
                # is empty so baseline and partial recipes remain physically
                # faithful to their declared coverage.
                if (
                    self.fusion_plan.candidate_recipes
                    or getattr(node, "_requires_recipe_materialization", False)
                    or local_groups
                    or selected_operation
                    or parallel_groups
                ):
                    node = _replay_recipe_cgraph_node(
                        node,
                        assembly,
                        local_groups,
                        parallel_dispatch_groups=parallel_groups,
                        parallel_disjoint_pairs=parallel_disjoint_pairs,
                    )
                dispatch_offset += dispatch_count
            node_rewriter = assembly.node_rewriter(node_index)
            if node_rewriter is not None:
                node = node_rewriter(node)
            elif isinstance(node, _FrozenNativeGraphNode):
                node = node.materialize()
            elif isinstance(node, _CompiledObservationGraphNode):
                node = node.materialize()
            if assembly.control_has_dispatch_selection(node):
                node = _clone_control_recipe_runtime_node(node, None, assembly=assembly)
            nodes.append(node)
            node_source_regions.append(source_regions)

        if len(consumed_map_groups) != len(map_groups):
            raise TaichiRuntimeError(
                "map-fusion fragment is outside the frozen Graph source topology"
            )
        variant = self._with_recipe_nodes(nodes)
        variant._definition_source_spec = self
        variant._recipe_node_source_regions = tuple(node_source_regions)
        variant._complete_recipe_id = recipe.recipe_id
        variant._disable_qualified_fusion_selector = True
        variant._binding_executor_factory = assembly.binding_executor_factory
        variant._storage_plans = assembly.storage_plans
        concurrent_workspace_pair = assembly.workspace_pair
        if variant._binding_executor_factory is not None and (concurrent_workspace_pair or workspace_lanes != 1):
            raise TaichiRuntimeError("This prepared-binding submission recipe requires one workspace lane")
        if concurrent_workspace_pair:
            workspace_lanes = 2
            workspace_saturation = "wait"
        return Graph(
            variant,
            workspace_lanes=workspace_lanes,
            workspace_saturation=workspace_saturation,
            definition=definition,
            _cuda_concurrent_workspace_pair=concurrent_workspace_pair,
        )

    def terminal_control_report(self, logical_iterations):
        """Synthesize the control report for one terminal-only submission."""

        roots = self.structured_while_roots
        if len(roots) != 1 or not self.supports_native_structured_submission:
            raise TaichiRuntimeError(
                "Terminal-only Graph observation requires exactly one "
                "submission-capable root while region"
            )
        node = roots[0]
        logical_iterations = int(logical_iterations)
        if logical_iterations < 0 or logical_iterations > node.max_iterations:
            raise TaichiRuntimeError(
                "Terminal-only Graph observation returned an invalid "
                "logical iteration count"
            )
        arch = impl.current_cfg().arch
        if arch == _ti_core.Arch.vulkan:
            encoded_iterations = node.max_iterations
            executed_iterations = encoded_iterations
            lowering = "vulkan_compact_indirect"
            boundaries = (encoded_iterations,) if encoded_iterations else ()
        elif arch == _ti_core.Arch.cuda:
            lowering = node._cuda_control_lowering or "cuda_conditional_graph"
            encoded_iterations = (
                node.max_iterations
                if lowering == "cuda_masked_bounded_graph"
                else logical_iterations
            )
            executed_iterations = logical_iterations
            boundaries = (0, executed_iterations)
        else:
            raise TaichiRuntimeError(
                "Terminal-only Graph observation requires CUDA or Vulkan"
            )
        return _GraphTerminalControlReport(
            logical_iterations=logical_iterations,
            executed_iterations=executed_iterations,
            observation_batches=0,
            observation_boundaries=boundaries,
            lowering=lowering,
            encoded_iterations=encoded_iterations,
            masked_iterations=encoded_iterations - logical_iterations,
            chunk_sizes=((encoded_iterations,) if encoded_iterations else ()),
        )

    @property
    def pipeline_definition(self):
        if self._pipeline_definition_cache is None:
            self._pipeline_definition_cache = _graph_pipeline_definition(self.nodes)
        return self._pipeline_definition_cache

    def validate_lifetime_leases(self):
        for lease in self.runtime_lifetime_leases:
            validate = getattr(lease, "validate_graph_lifetime", None)
            if validate is not None:
                validate()

    def provider_memory_reports(self):
        from taichi_forge.graph._native import collect_provider_memory_reports

        return collect_provider_memory_reports(self.lifetime_leases)

    def graph_submission_owners(self):
        owners = []
        seen = set()
        for lease in self.lifetime_leases:
            acquire = getattr(lease, "graph_submission_owners", None)
            if acquire is None:
                continue
            for owner in tuple(acquire()):
                identity = id(owner)
                if identity not in seen:
                    seen.add(identity)
                    owners.append(owner)
        return tuple(owners)

    def record_synchronous_native_execution(self):
        """Notify opt-in native leases after one successful synchronous run."""

        for lease in self.native_execution_observer_leases:
            record = getattr(lease, "_record_synchronous_graph_execution", None)
            if record is not None:
                record()

    def begin_native_submission_observations(self, completion):
        """Create ticket-owned observations for opt-in native leases."""

        observations = []
        for lease in self.native_execution_observer_leases:
            begin = getattr(lease, "_begin_graph_submission_observation", None)
            if begin is not None:
                observation = begin()
                if observation is not None:
                    observations.append(observation)
        if not completion.has_backend_work:
            for observation in observations:
                observation._observe_graph_completion()
            return ()
        return tuple(observations)

    def _binding_value_volatile_reason(self, name, value, *, ordinary_replay=False):
        from taichi_forge.lang.device_extent import DeviceExtent

        if isinstance(value, ArgPack):
            # Ordinary packs permit member rebinding. A Graph binding version
            # must not retain a stale flattened resource inventory.
            return f"volatile_argpack:{name}"
        if isinstance(value, DeviceExtent):
            certified = any(
                isinstance(lease, _DeviceExtentGraphContract)
                and lease.extent_name == name
                and lease.graph_publish_time_binding_validation_stable is True
                for lease in self.lifetime_leases
            )
            if certified:
                # Like an Ndarray, the certified extent has dynamic device
                # contents but a stable allocation identity. Graph.bind()
                # snapshots its owner, flattens that allocation once, and
                # qualifies the runtime generation after the bounded contract
                # has proved its exact capacity and optional owner identity.
                return None
            return f"volatile_device_extent:{name}"
        if isinstance(value, ProviderOwnedNdarrayBinding):
            # This object pins one immutable native allocation and its exact
            # owner. Providers that publish replacements remain blocked by
            # their bind_graph_arguments/lifetime hooks, not by this value.
            return None
        if isinstance(value, DenseNdarrayView) and (
            name in self.binding_plan.memory_recipe_names
            and self.binding_plan.memory_recipe_publish_frame_stable
        ):
            # A GraphMemory BindingVersion retains the canonical owner and an
            # exact generation-qualified RuntimeStorageArgument. Rank, pitch,
            # offset, and owner liveness are therefore publish-time facts, not
            # reasons to reconstruct a descriptor during every replay.
            return None
        if isinstance(value, (DenseNdarrayView, ScalarField, MatrixField)):
            # Compact program-owned storage has an immutable descriptor and
            # native owner-generation checks, just like GraphMemory bindings.
            # Freeze its flattened argument at publication instead of rebuilding
            # Field layout metadata on every replay.
            description = (
                value.description
                if isinstance(value, DenseNdarrayView)
                else describe_storage(value)
            )
            descriptor = description.descriptor
            props = description.properties
            # A CUDA column slice of a Program ndarray keeps its allocation,
            # offset and pitch for the entire binding version. Ordinary replay
            # flattens the checked storage argument below, retaining the source.
            # Do not extend this to external owners, batches or native actions.
            if (
                ordinary_replay
                and type(value) is DenseNdarrayView
                and type(value._source) is ScalarNdarray
                and descriptor is not None
                and descriptor.owner_kind == "kProgramNdarray"
                and len(descriptor.index_shape) == 2
                and impl.current_cfg().arch == _ti_core.Arch.cuda
                and self.dispatch_count == 1
                and not (self.native_count or self.structured_control_count or self.observation_count)
            ):
                return None
            if (
                descriptor is not None
                and props["compact_contiguous"]
                and props["ndarray_abi_compatible"]
            ):
                if descriptor.owner_kind in ("kProgramNdarray", "kSNodePayload"):
                    return None
                if ordinary_replay and descriptor.owner_kind == "kExternalManaged":
                    from taichi_forge.interop._dlpack import ExternalDenseView

                    # The import pins a generation and layout, not live access.
                    # Keep both the close guard and per-launch native lease.
                    if (
                        type(value) is ExternalDenseView
                        and value._graph_submission_guard is not None
                    ):
                        return None
            return f"volatile_dense_storage:{name}"
        if isinstance(value, Matrix) and value.is_host_access:
            return f"volatile_host_matrix:{name}"
        if isinstance(
            value,
            (
                int,
                float,
                Matrix,
                Ndarray,
                Texture,
                TextureCollection,
                _AccelerationStructureResource,
            ),
        ):
            return None
        if _optix_scene_signature(value) is not None:
            return None
        raise TaichiRuntimeError(
            "Only Python scalars, ti.Matrix, ti.Ndarray, DeviceExtent, "
            "canonical dense Field, DenseNdarrayView, Texture, TextureCollection, "
            "and InstanceTLAS are supported "
            "as Graph runtime arguments but got "
            f"{type(value)} for {name!r}"
        )

    @staticmethod
    def _bind_memory_recipe_certificate(certificate, flattened_args):
        runtime_bindings = []
        for name, description in certificate.bindings:
            flattened = flattened_args.get(name)
            if not isinstance(flattened, tuple) or len(flattened) != 2:
                raise TaichiRuntimeError(
                    "Graph memory-recipe fast binding requires a canonical "
                    f"runtime storage argument for {name!r}"
                )
            runtime_argument = flattened[1]
            runtime_descriptor = getattr(runtime_argument, "descriptor", None)
            if runtime_descriptor is None or not runtime_descriptor.exactly_matches(
                description.descriptor
            ):
                raise TaichiRuntimeError(
                    "Graph memory-recipe runtime storage changed while its "
                    f"BindingVersion was being published for {name!r}"
                )
            runtime_bindings.append((name, runtime_argument))
        return replace(certificate, runtime_bindings=tuple(runtime_bindings))

    def _validate_texture_bindings(self, snapshot):
        # Check the entire invocation before any dispatch, both for raw
        # mappings and at BindingVersion publication. Fast replay can reuse it.
        for arg in self._texture_binding_requirements:
            if arg.name not in snapshot:
                continue  # Provider-owned overlays are resolved by their owner.
            value = snapshot[arg.name]
            if arg.tag == getattr(ArgKind, "TEXTURE_COLLECTION", None):
                if (
                    not isinstance(value, TextureCollection)
                    or value.collection is None
                ):
                    raise TaichiRuntimeError(
                        f"Graph argument {arg.name!r} requires a live "
                        "TextureCollection"
                    )
                if value._runtime_prog is not impl.get_runtime().prog:
                    raise TaichiRuntimeError(
                        "Graph TextureCollection belongs to another runtime"
                    )
                if value.num_dims != arg.field_dim:
                    raise TaichiRuntimeError(
                        f"Graph TextureCollection {arg.name!r} has the wrong "
                        "dimensionality"
                    )
                if tuple(arg.element_shape) != (value.capacity,):
                    raise TaichiRuntimeError(
                        f"Graph TextureCollection {arg.name!r} has the wrong "
                        "capacity"
                    )
                continue
            if not isinstance(value, Texture) or value.tex is None:
                raise TaichiRuntimeError(
                    f"Graph argument {arg.name!r} requires a live Texture"
                )
            if value._runtime_prog is not impl.get_runtime().prog:
                raise TaichiRuntimeError("Graph Texture belongs to another runtime")
            if value.num_dims != len(arg.texture_shape):
                raise TaichiRuntimeError(
                    f"Graph Texture {arg.name!r} has the wrong dimensionality"
                )
            if arg.tag == ArgKind.RWTEXTURE:
                matches_format = (
                    value.fmt == arg.texture_format
                    if arg.texture_format != enums.Format.unknown
                    else FORMAT2TY_CH[value.fmt] == (arg.channel_format(), arg.num_channels)
                )
                if not matches_format:
                    raise TaichiRuntimeError(
                        f"Graph RWTexture {arg.name!r} has the wrong format"
                    )
                if impl.current_cfg().arch == _ti_core.host_arch() and value.mip_levels != 1:
                    raise TaichiRuntimeError("CPU RWTexture requires a single-level image")
                if impl.current_cfg().arch == _ti_core.Arch.cuda:
                    value.tex._validate_cuda_rw_texture()
        if self._image_aliases:
            self._validate_image_aliases(snapshot)

    def _validate_image_aliases(self, snapshot):
        for write, other in self._image_aliases:
            if write not in snapshot or other not in snapshot:
                continue
            # Vulkan permits disjoint mip views of the same image.
            if snapshot[write].mip_levels != 1:
                continue
            value = snapshot[other]
            members = value.members if isinstance(value, TextureCollection) else (value,)
            if any(snapshot[write].tex is member.tex for member in members):
                raise TaichiRuntimeError(
                    f"RWTexture {write!r} cannot alias {other!r} in the same dispatch"
                )

    def build_binding_version(
        self,
        args,
        revision,
        *,
        fixed_runtime_args=None,
        allow_fixed_binding_fast_path=False,
        allow_fast_path=True,
        entrypoint="Graph.bind",
    ):
        self._validate_runtime_arg_names(args, entrypoint)
        slot_values = tuple(
            _snapshot_graph_binding_value(args[name])
            for name in self.binding_plan.public_names
        )
        snapshot = MappingProxyType(
            dict(zip(self.binding_plan.public_names, slot_values))
        )
        for arg in self._acceleration_structure_binding_requirements:
            if arg.name not in snapshot:
                continue
            value = snapshot[arg.name]
            if not isinstance(value, _AccelerationStructureResource):
                raise TaichiRuntimeError(
                    f"Graph argument {arg.name!r} requires an InstanceTLAS"
                )
            value._validate_lifetime()
            if value._runtime_prog is not impl.get_runtime().prog:
                raise TaichiRuntimeError(
                    "Graph acceleration structure belongs to another runtime"
                )
        blockers = list(self.binding_plan.static_fast_path_blockers)
        if not allow_fast_path:
            blockers.append("qualified_fusion_selector")
        fixed_binding_fast_path = bool(
            fixed_runtime_args
            and allow_fixed_binding_fast_path
            and self._stable_fixed_binding_frame
            and frozenset(fixed_runtime_args) == frozenset(self.fixed_runtime_args)
        )
        if fixed_binding_fast_path:
            blockers.remove("lane_fixed_bindings")
            for name, value in fixed_runtime_args.items():
                reason = self._binding_value_volatile_reason(name, value)
                if reason is not None:
                    blockers.append(reason)
        # Only ordinary single invocations consume the checked replay
        # argument. Retained capture executors require a stronger contract.
        ordinary_replay = (
            entrypoint in ("Graph.bind", "GraphBindingSet.update")
            and getattr(self, "_binding_executor_factory", None) is None
        )
        for name, value in zip(self.binding_plan.public_names, slot_values):
            reason = self._binding_value_volatile_reason(
                name, value, ordinary_replay=ordinary_replay
            )
            if reason is not None:
                blockers.append(reason)

        validation_args = snapshot
        if fixed_runtime_args:
            validation_args = dict(fixed_runtime_args)
            validation_args.update(snapshot)
            validation_args = MappingProxyType(validation_args)
        # Validate at publication whenever the relevant bindings already form
        # the final frame, even if an unrelated blocker keeps replay on the
        # slow path. A provider that can replace resources defers its proof
        # until the prepared invocation frame exists.
        control_binding_certificate = None
        if self.control_binding_plan.bindings and self.control_publish_frame_stable:
            self._binding_statistics["control_publish_validations"] += 1
            control_binding_certificate = self._validate_structured_control_bindings(
                validation_args, build_certificate=True
            )
        elif (
            fixed_binding_fast_path and not blockers
            and self._decision_runs and self.structured_control_count == 1
            and (self._choice_recording or (
                impl.current_cfg().arch == _ti_core.Arch.cuda
                and not self.structured_control_roots[0]._has_nested_control
                and self.structured_control_roots[0].lowering_mode == "auto"
                and not self.exclusive_provider_submission and self.publication_guard is None
                and not getattr(self, "_storage_plans", ())
            ))
            and len(self.control_binding_plan.names) == 1
            and self.control_binding_plan.names[0] in self._probe_bindings
            and self._fresh_snapshot_outputs != self._probe_bindings.keys()
            and all(isinstance(v, (Ndarray, int, float)) for v in validation_args.values())
        ):
            # This instance owns the selector on one stable lane. Validate
            # the complete frame, including observations of private scalars,
            # before freezing it. No slot can replace this carried frame.
            try:
                if not self.observation_publish_frame_stable:
                    for node in self.observation_nodes:
                        node.validate_bindings(validation_args)
                control_binding_certificate = self._validate_structured_control_bindings(
                    validation_args, build_certificate=True
                )
            except TaichiRuntimeError:
                # Preserve deferred errors on the original replay path.
                pass
            else:
                self._binding_statistics["control_publish_validations"] += 1
        memory_recipe_certificate = self._validate_bound_runtime_args(
            validation_args,
            validate_memory_recipe=self.memory_recipe_publish_frame_stable,
            validate_control_bindings=False,
            validate_observation_bindings=self.observation_publish_frame_stable,
        )
        if (
            not blockers
            and self.memory_recipe_binding_names
            and memory_recipe_certificate is None
        ):
            blockers.append("uncertified_memory_recipe")
        if (
            not blockers
            and self.control_binding_plan.bindings
            and control_binding_certificate is None
        ):
            blockers.append("uncertified_control_bindings")

        flattened = None
        if not blockers:
            context = _GraphRunContext()
            context.begin(validation_args if fixed_binding_fast_path else snapshot)
            try:
                # This private dict is never exposed for mutation. It owns the
                # exact scalar/matrix snapshot and generation-qualified runtime
                # storage arguments consumed by the compiled CGraph.
                flattened = dict(context.flattened_args())
            finally:
                context.end()
            if memory_recipe_certificate is not None:
                memory_recipe_certificate = self._bind_memory_recipe_certificate(
                    memory_recipe_certificate, flattened
                )
            self._binding_statistics["flattened_frame_builds"] += 1
        self._binding_statistics["version_builds"] += 1
        return _GraphBindingVersion(
            revision=int(revision),
            runtime_generation=int(impl.runtime_generation()),
            slot_values=slot_values,
            arguments=snapshot,
            execution_arguments=validation_args,
            flattened_args=flattened,
            memory_recipe_certificate=memory_recipe_certificate,
            control_binding_certificate=control_binding_certificate,
            fixed_bindings_flattened=bool(
                fixed_binding_fast_path and flattened is not None
            ),
            fast_path_qualified=not blockers,
            volatile_reasons=tuple(blockers),
            submission_guards=_graph_submission_guards(validation_args),
            native_actions=(
                self._prepare_native_actions(validation_args)
                if not blockers or self.native_publish_frame_stable
                else None
            ),
        )

    def validate_raw_replay_names(self, args, entrypoint):
        self._binding_statistics["raw_replay_validations"] += 1
        self._validate_runtime_arg_names(args, entrypoint)

    def _check_saved_writes(self, arguments):
        # Publish-time validation cannot see future autograd saves. Cache
        # names only, then resolve aliases from this exact invocation frame.
        if self._saved_read_only is None:
            accesses = _graph_public_resource_accesses(
                self.pre_optimization_ir_root,
                self.runtime_arg_names.union(self.fixed_runtime_args, self.derived_runtime_arg_names),
            )
            self._saved_read_only = frozenset(
                name for name, access in accesses.items() if access == (True, False)
            )
        for name, value in arguments.items():
            if name not in self._saved_read_only:
                try:
                    _check_saved_graph_value(value)
                except _torch_saved.ReservedWriteError:
                    if not isinstance(value, (Ndarray, DenseNdarrayView)) or not _saved_collective_reader(
                        self.nodes, name
                    ):
                        raise
                    # Active external writers exclude even proven readers.
                    _check_saved_graph_value(value, reader=True)
                    self._saved_read_only = self._saved_read_only.union((name,))
            elif _torch_saved._external_writes:
                _check_saved_graph_value(value, reader=True)

    def prepare_invocation(
        self,
        args,
        temporaries=None,
        fixed_runtime_args=None,
        *,
        entrypoint,
        binding_version=None,
        raw_names_checked=False,
    ):
        if binding_version is not None and binding_version.fast_path_qualified:
            for guard in binding_version.submission_guards:
                guard()
            if temporaries or (
                fixed_runtime_args and not binding_version.fixed_bindings_flattened
            ):
                raise TaichiRuntimeError(
                    "Fast Graph BindingVersion unexpectedly requires a lane overlay"
                )
            if _torch_saved._live and entrypoint != "Graph.submit_batch":
                self._check_saved_writes(binding_version.execution_arguments)
            self._binding_statistics["version_fast_replays"] += 1
            return _PreparedGraphInvocation(
                binding_version.execution_arguments,
                (binding_version,),
                binding_version.flattened_args,
                binding_version,
                binding_version.native_actions,
            )

        if binding_version is None:
            if not raw_names_checked:
                self.validate_raw_replay_names(args, entrypoint)
        else:
            self._binding_statistics["version_volatile_replays"] += 1
            args = binding_version.arguments
            self._validate_runtime_arg_names(args, entrypoint)
        prepared = self.prepare_runtime_args(
            args, temporaries, fixed_runtime_args,
            native_actions=(
                binding_version.native_actions
                if binding_version is not None and self.native_publish_frame_stable
                else None
            ),
        )
        if self.control_binding_plan.bindings:
            self._binding_statistics["control_replay_validations"] += 1
        self._validate_bound_runtime_args(prepared.arguments)
        for guard in _graph_submission_guards(prepared.arguments):
            guard()
        if _torch_saved._live:
            self._check_saved_writes(prepared.arguments)
        if binding_version is None:
            return prepared
        return _PreparedGraphInvocation(
            prepared.arguments,
            (*prepared.submission_owners, binding_version),
            None,
            binding_version,
            prepared.native_actions,
        )

    def binding_statistics(self):
        return MappingProxyType(
            {
                "schema_version": 1,
                **self._binding_statistics,
                "slot_order": self.binding_plan.public_names,
                "static_fast_path_qualified": (
                    not self.binding_plan.static_fast_path_blockers
                ),
                "static_fast_path_blockers": (
                    self.binding_plan.static_fast_path_blockers
                ),
            }
        )

    def prepare_runtime_args(
        self, args, temporaries=None, fixed_runtime_args=None, *, native_actions=None
    ):
        if isinstance(args, _PreparedGraphInvocation):
            return args
        if fixed_runtime_args:
            overlap = fixed_runtime_args.keys() & args.keys()
            if overlap:
                raise TaichiRuntimeError(
                    "Graph runtime arguments collide with provider-owned "
                    "fixed bindings: " + ", ".join(sorted(overlap))
                )
            bound = dict(fixed_runtime_args)
            bound.update(args)
        else:
            bound = args
        provider_args = bound
        binding_owners = {}
        submission_owners = []
        submission_owner_ids = set()
        for lease in self.lifetime_leases:
            bind = getattr(lease, "bind_graph_arguments", None)
            if bind is None:
                continue
            prepared = bind(provider_args)
            if isinstance(prepared, PreparedGraphBindings):
                replacements = prepared.replacements
                lease_submission_owners = prepared.submission_owners
            else:
                replacements = prepared
                acquire = getattr(lease, "graph_submission_owners", None)
                lease_submission_owners = () if acquire is None else tuple(acquire())
            if replacements is None:
                replacements = {}
            elif not isinstance(replacements, Mapping):
                raise TaichiRuntimeError(
                    "Graph provider argument bindings must be a mapping"
                )
            else:
                # Bindings and owners describe one provider generation.
                # Snapshot the mapping at this boundary so a mutable/custom
                # Mapping cannot splice values from another generation into
                # the prepared frame.
                replacements = dict(replacements)
            for owner in lease_submission_owners:
                identity = id(owner)
                if identity not in submission_owner_ids:
                    submission_owner_ids.add(identity)
                    submission_owners.append(owner)
            if not replacements:
                continue
            if bound is args:
                bound = dict(args)
            for name, value in replacements.items():
                if (
                    name not in self.runtime_arg_names
                    and name not in self.derived_runtime_arg_names
                    and name not in (fixed_runtime_args or {})
                ):
                    raise TaichiRuntimeError(
                        f"Graph provider attempted to bind unknown argument {name!r}"
                    )
                previous = binding_owners.get(name)
                if previous is not None and bound[name] is not value:
                    previous_descriptor = getattr(bound[name], "descriptor", None)
                    value_descriptor = getattr(value, "descriptor", None)
                    equivalent = (
                        previous_descriptor is not None
                        and value_descriptor is not None
                        and int(previous_descriptor.fingerprint)
                        == int(value_descriptor.fingerprint)
                    )
                    if not equivalent:
                        raise TaichiRuntimeError(
                            "Graph providers produced conflicting argument "
                            f"bindings for {name!r}"
                        )
                    value = bound[name]
                bound[name] = value
                binding_owners[name] = lease
        missing_derived = self.derived_runtime_arg_names.difference(bound)
        if missing_derived:
            raise TaichiRuntimeError(
                "Graph provider did not bind derived arguments: "
                + ", ".join(sorted(missing_derived))
            )
        temporary_args = self.bind_temporary_args(temporaries)
        if temporary_args:
            if bound is args:
                bound = dict(args)
            for name, value in temporary_args.items():
                if name in bound:
                    raise TaichiRuntimeError(
                        "Graph temporary binding collides with runtime argument "
                        f"{name!r}"
                    )
                bound[name] = value
        if native_actions is None and self._native_preparers:
            native_actions = self._prepare_native_actions(bound)
        return _PreparedGraphInvocation(
            bound,
            tuple(submission_owners),
            native_actions=native_actions,
        )

    def _prepare_native_actions(self, arguments):
        """Bind optional command packets once per immutable binding frame.

        Preparation must not submit work. The packet retains its precise bindings;
        runtime owners still retire/invalidate through their existing native gates.
        Sequential/control regions share this frame; providers without the hook
        retain their current route. No control condition is evaluated here.
        """
        if not self._native_preparers:
            return None
        prepared = {}
        for node, recording in self._native_preparers:
            execute = recording.prepare_graph_execute(
                {name: arguments[name] for name in recording.binding_names}
            )
            if not callable(execute):
                raise TypeError("Prepared native Graph action must be callable")
            prepared[node] = execute
        return MappingProxyType(prepared) if prepared else None

    def bind_runtime_args(self, args, temporaries=None, fixed_runtime_args=None):
        return self.prepare_runtime_args(
            args, temporaries, fixed_runtime_args
        ).arguments

    def bind_temporary_args(self, temporaries):
        if not self.temporary_actions:
            return {}
        if temporaries is None:
            raise TaichiRuntimeError(
                "Recordable Graph temporaries were not materialized"
            )
        cache_key = tuple(
            sorted(
                (
                    name,
                    id(binding.storage),
                    binding.offset,
                    binding.bytes,
                    binding.alignment,
                    binding.slot,
                )
                for name, binding in temporaries.items()
            )
        )
        cached = self._temporary_binding_cache.get(cache_key)
        if cached is not None:
            return cached
        resolved = {}
        owners = {}
        for action in self.temporary_actions:
            declarations = dict(action.temporary_bindings)
            required = set(declarations.values())
            missing = sorted(required.difference(temporaries))
            if missing:
                raise TaichiRuntimeError(
                    "Recordable action temporary requirements were not "
                    "materialized: " + ", ".join(missing)
                )
            provided = action.bind_graph_temporaries(
                {name: temporaries[name] for name in required}
            )
            if provided is None:
                raise TaichiRuntimeError(
                    "Recordable action rejected the active Graph temporary slot"
                )
            if not isinstance(provided, Mapping):
                raise TaichiRuntimeError(
                    "Recordable action temporary bindings must be a mapping"
                )
            provided = dict(provided)
            if provided.keys() != declarations.keys():
                raise TaichiRuntimeError(
                    "Recordable action returned unexpected temporary symbols"
                )
            for name, value in provided.items():
                if value is None:
                    raise TaichiRuntimeError(
                        f"Recordable action returned no storage for {name!r}"
                    )
                previous = owners.get(name)
                if previous is not None and resolved[name] is not value:
                    raise TaichiRuntimeError(
                        "Recordable actions produced conflicting temporary "
                        f"binding {name!r}"
                    )
                resolved[name] = value
                owners[name] = action
        if resolved.keys() != self.temporary_runtime_arg_names:
            raise TaichiRuntimeError(
                "Recordable action temporary binding coverage changed"
            )
        self._temporary_binding_cache[cache_key] = resolved
        return resolved

    def _validate_runtime_arg_names(self, args, entrypoint):
        if not isinstance(args, (dict, MappingProxyType)):
            raise TaichiRuntimeError(
                f"{entrypoint}() expects a dict of runtime arguments, got {type(args)}"
            )
        if args.keys() == self.runtime_arg_names:
            return

        missing = sorted(self.runtime_arg_names.difference(args.keys()))
        unexpected = sorted(args.keys() - self.runtime_arg_names)
        details = []
        if missing:
            details.append(f"Missing graph runtime arguments: {', '.join(missing)}")
        if unexpected:
            details.append(
                f"Unexpected graph runtime arguments: {', '.join(unexpected)}"
            )
        raise TaichiRuntimeError("; ".join(details))

    def _validate_bound_runtime_args(
        self,
        validation_args,
        *,
        validate_memory_recipe=True,
        validate_control_bindings=True,
        validate_observation_bindings=True,
    ):
        for shape in self.declared_shapes:
            shape.validate(validation_args)
        if self.declared_disjoint:
            validate_pairs(self.declared_disjoint, validation_args)
        if self._texture_binding_requirements:
            self._validate_texture_bindings(validation_args)
        if validate_observation_bindings:
            for node in self.observation_nodes:
                node.validate_bindings(validation_args)
        if validate_control_bindings:
            self._validate_structured_control_bindings(validation_args)
        memory_recipe_certificate = (
            self._validate_memory_recipe_contracts(validation_args)
            if validate_memory_recipe
            else None
        )
        for lease in self.lifetime_leases:
            validate = getattr(lease, "validate_graph_bindings", None)
            if validate is not None:
                validate(validation_args)
        return memory_recipe_certificate

    def validate_runtime_args(
        self,
        args,
        entrypoint="Graph.run",
        fixed_runtime_args=None,
    ):
        self._validate_runtime_arg_names(args, entrypoint)
        validation_args = args
        if fixed_runtime_args:
            validation_args = dict(fixed_runtime_args)
            validation_args.update(args)
        return self._validate_bound_runtime_args(validation_args)

    def parallel_candidate_report(self, branches, args=None):
        root_children = _parallel_logical_root_children(self.pre_optimization_ir_root)
        branch_indices = _normalize_parallel_branch_indices(
            branches, len(root_children)
        )
        branch_regions = tuple(
            SequentialRegion(
                tuple(root_children[index] for index in indices),
                name=f"parallel_candidate_branch_{branch_index}",
            )
            for branch_index, indices in enumerate(branch_indices)
        )
        plan = analyze_parallel_candidate(branch_regions)
        blockers = list(plan.blockers)
        conflicts = list(plan.conflicts)
        unresolved = list(plan.unresolved_aliases)
        runtime_aliases = []
        storage_facts = []
        runtime_generation = None
        backend = None

        if args is not None:
            self.validate_runtime_args(args, "Graph._parallel_candidate_report")
            runtime_generation = int(impl.runtime_generation())
            backend = _backend_name(_ti_core.arch_name(impl.current_cfg().arch))
            values = dict(self.fixed_runtime_args)
            values.update(args)
            descriptions = {}

            def storage(resource):
                cached = descriptions.get(resource)
                if cached is not None:
                    return cached
                if resource not in values:
                    fact = ParallelStorageFact(
                        resource=resource,
                        supported=False,
                        owner_status="kMissingRuntimeBinding",
                        failure_reason="kMissingRuntimeBinding",
                        source_kind="",
                        owner_kind="",
                        program_domain=None,
                        resource_identity=None,
                        tree_identity=None,
                        byte_offset=None,
                        byte_begin=None,
                        byte_end=None,
                        compact_contiguous=None,
                        index_shape=(),
                        index_strides_bytes=(),
                        element_shape=(),
                        scalar_count=None,
                        record_stride=None,
                    )
                    result = (fact, None)
                else:
                    result = _parallel_storage_description(resource, values[resource])
                descriptions[resource] = result
                storage_facts.append(result[0])
                return result

            unresolved_after_binding = []
            for dependency in unresolved:
                left_fact, left_description = storage(dependency.left_resource)
                right_fact, right_description = storage(dependency.right_resource)
                alias = "kUnknown"
                if (
                    left_description is not None
                    and right_description is not None
                    and left_fact.supported
                    and right_fact.supported
                    and left_fact.owner_status == "kNone"
                    and right_fact.owner_status == "kNone"
                ):
                    try:
                        alias = analyze_storage_alias(
                            left_description, right_description
                        )
                    except Exception:
                        alias = "kUnknown"
                runtime_aliases.append(
                    ParallelRuntimeAliasFact(
                        left_branch=dependency.left_branch,
                        right_branch=dependency.right_branch,
                        left_resource=dependency.left_resource,
                        right_resource=dependency.right_resource,
                        result=alias,
                        dependencies=dependency.dependencies,
                    )
                )
                if alias == "kProvenOverlap":
                    conflicts.append(replace(dependency, alias="proven_overlap"))
                elif alias != "kProvenDisjoint":
                    unresolved_after_binding.append(
                        replace(dependency, alias="unknown")
                    )
                    blockers.append(
                        "runtime_alias_not_proven:"
                        f"{dependency.left_resource}:"
                        f"{dependency.right_resource}"
                    )
            unresolved = unresolved_after_binding

        if blockers or conflicts:
            decision = "rejected"
            safe = False
        elif unresolved:
            decision = "runtime_binding_required"
            safe = None
        else:
            decision = "safe"
            safe = True
        return ParallelCandidateReport(
            schema_version=1,
            analysis_only=True,
            execution_changed=False,
            selection_domain="pre_optimization_logical_root",
            branch_node_indices=branch_indices,
            decision=decision,
            safe=safe,
            runtime_binding_provided=args is not None,
            runtime_generation=runtime_generation,
            backend=backend,
            branches=plan.branches,
            conflicts=tuple(conflicts),
            unresolved_aliases=tuple(unresolved),
            runtime_aliases=tuple(runtime_aliases),
            storage=tuple(sorted(storage_facts, key=lambda fact: fact.resource)),
            blockers=tuple(sorted(set(blockers))),
            sequential_fallback_peak_bytes=(plan.sequential_fallback_peak_bytes),
            parallel_branch_temporary_bytes=(plan.parallel_branch_temporary_bytes),
            parallel_peak_bytes=plan.parallel_peak_bytes,
            memory_overhead_vs_sequential=(plan.memory_overhead_vs_sequential),
            partial_output_bytes=0,
        )

    def _validate_structured_control_bindings(self, args, *, build_certificate=False):
        plan = self.control_binding_plan
        if not plan.bindings:
            return None

        descriptions = {}
        allocation_keys = {}
        for path, role, name in plan.bindings:
            if name in descriptions:
                continue
            value = args.get(name)
            if not isinstance(value, (Ndarray, ProviderOwnedNdarrayBinding)):
                raise TaichiRuntimeError(
                    f"Structured Graph control {name!r} at {path!r} must be "
                    "a canonical device ndarray scalar"
                )
            if value.arr is None:
                raise TaichiRuntimeError(
                    f"Structured Graph control {name!r} at {path!r} belongs "
                    "to a reset or retired runtime"
                )
            try:
                description = _describe_parallel_storage(value)
                owner_status = validate_storage_owner(description)
            except Exception as exc:
                raise TaichiRuntimeError(
                    f"Structured Graph control {name!r} at {path!r} could not "
                    "be validated for the current Program"
                ) from exc
            descriptor = description.descriptor
            if descriptor is None:
                raise TaichiRuntimeError(
                    f"Structured Graph control {name!r} at {path!r} is not "
                    f"describable: {description.failure_reason}"
                )
            if owner_status != "kNone":
                raise TaichiRuntimeError(
                    f"Structured Graph control {name!r} at {path!r} does not "
                    f"belong to the current Program: {owner_status}"
                )
            if (
                descriptor.scalar_type != i32
                or tuple(descriptor.element_shape)
                or any(int(extent) != 1 for extent in descriptor.index_shape)
            ):
                raise TaichiRuntimeError(
                    f"Structured Graph control {name!r} at {path!r} must "
                    "contain exactly one scalar i32 value"
                )
            resource_identity = descriptor.resource_identity
            if resource_identity is None:
                raise TaichiRuntimeError(
                    f"Structured Graph control {name!r} at {path!r} has no "
                    "stable device allocation identity"
                )
            descriptions[name] = description
            allocation_keys[name] = (
                int(descriptor.program_domain),
                tuple(resource_identity),
                int(descriptor.byte_offset),
            )

        certified_groups = [] if build_certificate else None
        for scope, group_bindings in plan.distinct_groups:
            owners = {}
            certified = [] if build_certificate else None
            for path, role, name in group_bindings:
                key = allocation_keys[name]
                previous = owners.get(key)
                if previous is not None:
                    previous_path, previous_role, previous_name = previous
                    raise TaichiRuntimeError(
                        "Structured Graph engine-control resources must not "
                        f"alias within {scope}; {previous_name!r} "
                        f"({previous_path!r} {previous_role}) and {name!r} "
                        f"({path!r} {role}) resolve to the same allocation "
                        "and byte offset"
                    )
                owners[key] = (path, role, name)
                if build_certificate:
                    certified.append((path, role, name, key))
            if build_certificate:
                certified_groups.append((scope, tuple(certified)))

        if not build_certificate:
            return None

        return _GraphControlBindingCertificate(
            runtime_generation=int(impl.runtime_generation()),
            bindings=tuple(
                (name, descriptions[name], allocation_keys[name]) for name in plan.names
            ),
            distinct_groups=tuple(certified_groups),
        )

    def _validate_memory_recipe_contracts(self, args):
        if not self.memory_layout_requirements and not self.memory_disjoint_pairs:
            return None

        # Descriptor fingerprints cover owner generation, allocation identity,
        # layout, shape, strides, and byte offset. Mutable raw dictionaries
        # reconstruct these facts and revalidate owner liveness on every call.
        # A fast-qualified immutable GraphBindingVersion retains the successful
        # certificate, its canonical Ndarray owners, and the native
        # RuntimeStorageArguments; runtime-generation invalidation then makes
        # replay-time reconstruction redundant.
        # Keep the compatibility cache-hit path deliberately thin: descriptor
        # construction, owner liveness, fingerprint lookup, and collision-proof
        # exact equality only. Layout properties and ParallelStorageFact objects
        # are materialized only for a new descriptor tuple.
        descriptions = {}
        owner_statuses = {}
        failure_reasons = {}
        cacheable = True
        for name in self.memory_recipe_binding_names:
            try:
                description = _describe_parallel_storage(args[name])
            except Exception as exc:
                descriptions[name] = None
                owner_statuses[name] = "kUnknown"
                failure_reasons[name] = f"{type(exc).__name__}:{exc}"
                cacheable = False
                continue
            descriptions[name] = description
            descriptor = description.descriptor
            if descriptor is None:
                owner_statuses[name] = description.failure_reason
                failure_reasons[name] = description.failure_reason
                cacheable = False
                continue
            try:
                owner_status = validate_storage_owner(description)
            except Exception as exc:
                owner_status = f"{type(exc).__name__}:{exc}"
            owner_statuses[name] = owner_status
            failure_reasons[name] = "kNone"
            if owner_status != "kNone":
                cacheable = False

        cache_key = None
        if cacheable:
            binding_fingerprints = tuple(
                (name, int(descriptions[name].descriptor.fingerprint))
                for name in self.memory_recipe_binding_names
            )
            cache_key = (
                int(impl.runtime_generation()),
                binding_fingerprints,
            )
            cached_certificate = self._memory_recipe_binding_cache.get(cache_key)
            if cached_certificate is not None and all(
                descriptions[name].descriptor.exactly_matches(
                    cached_description.descriptor
                )
                for name, cached_description in cached_certificate.bindings
            ):
                return cached_certificate

        storage = {}
        for name in self.memory_recipe_binding_names:
            description = descriptions[name]
            if description is None:
                fact = _unsupported_parallel_storage_fact(
                    name,
                    failure_reasons[name],
                    owner_statuses[name],
                )
            else:
                fact = _parallel_storage_fact(
                    name,
                    description,
                    owner_statuses[name],
                )
            storage[name] = (fact, description)

        for requirement in self.memory_layout_requirements:
            expected_index_shape = ()
            if len(requirement) == 4:
                name, minimum_records, record_stride, alignment = requirement
                expected_element_shape = ()
                expected_layout = "scalar"
            elif len(requirement) == 6:
                (
                    name,
                    minimum_extent,
                    record_stride,
                    alignment,
                    expected_element_shape,
                    expected_layout,
                ) = requirement
                expected_element_shape = tuple(expected_element_shape)
                if isinstance(minimum_extent, (tuple, list)):
                    expected_index_shape = tuple(int(value) for value in minimum_extent)
                    minimum_records = None
                else:
                    minimum_records = int(minimum_extent)
            else:
                raise TaichiRuntimeError(
                    "Graph memory recipe has an invalid layout certificate"
                )
            fact, _ = storage[name]
            if expected_index_shape:
                layout_valid = (
                    expected_layout == "row_major_2d"
                    and len(expected_index_shape) == 2
                    and len(fact.index_shape) == 2
                    and len(fact.index_strides_bytes) == 2
                    and all(
                        actual >= minimum
                        for actual, minimum in zip(
                            fact.index_shape, expected_index_shape
                        )
                    )
                    and fact.index_strides_bytes[0]
                    >= fact.index_shape[1] * record_stride
                    and fact.index_strides_bytes[1] == record_stride
                )
                minimum_description = (
                    f"index shape at least {expected_index_shape}, positive "
                    f"row pitch, and packed {record_stride}-byte inner records"
                )
            else:
                layout_valid = (
                    bool(fact.compact_contiguous)
                    and len(fact.index_shape) == 1
                    and fact.index_shape[0] >= minimum_records
                    and expected_layout in ("scalar", "aos")
                )
                minimum_description = (
                    f"at least {minimum_records} scalar elements"
                    if not expected_element_shape
                    else f"at least {minimum_records} records and element shape "
                    f"{expected_element_shape}"
                )
            if (
                not fact.supported
                or fact.owner_status != "kNone"
                or not layout_valid
                or fact.element_shape != expected_element_shape
                or fact.record_stride != record_stride
                or fact.byte_offset is None
                or fact.byte_offset % alignment != 0
            ):
                raise TaichiRuntimeError(
                    "Graph memory recipe requires a certified layout for "
                    f"{name!r}, aligned to {alignment} bytes with "
                    f"{minimum_description}"
                )
        for left, right in self.memory_disjoint_pairs:
            left_fact, left_description = storage[left]
            right_fact, right_description = storage[right]
            alias = "kUnknown"
            if (
                left_description is not None
                and right_description is not None
                and left_fact.supported
                and right_fact.supported
                and left_fact.owner_status == "kNone"
                and right_fact.owner_status == "kNone"
            ):
                try:
                    alias = analyze_storage_alias(left_description, right_description)
                except Exception:
                    alias = "kUnknown"
            if alias != "kProvenDisjoint":
                raise TaichiRuntimeError(
                    "Graph memory recipe requires proven "
                    f"disjoint storage for {left!r} and {right!r}; got {alias}"
                )
        certificate = _GraphMemoryRecipeCertificate(
            runtime_generation=int(impl.runtime_generation()),
            bindings=tuple(
                (name, storage[name][1]) for name in self.memory_recipe_binding_names
            ),
            layout_requirements=self.memory_layout_requirements,
            disjoint_pairs=self.memory_disjoint_pairs,
        )
        if cache_key is not None:
            self._memory_recipe_binding_cache[cache_key] = certificate
            while len(self._memory_recipe_binding_cache) > 16:
                del self._memory_recipe_binding_cache[
                    next(iter(self._memory_recipe_binding_cache))
                ]
        return certificate

    def instantiate(self, key=None):
        if key is None:
            key = self.instance_key()
        return _GraphInstance(self, key)

    def _invalidate_runtime(self):
        # A builder or frozen definition can outlive its Graph wrapper. Its
        # cached native executables must retire before the Device registry,
        # even when the wrapper has already left the runtime's weak registry.
        self.invalidate_runtime()

    def invalidate_runtime(self, preserve_executables=False):
        self._temporary_binding_cache.clear()
        self._memory_recipe_binding_cache.clear()
        if self._idle_tail[1] is not None:
            self._idle_tail[1].invalidate_runtime(preserve_executables=preserve_executables)
        if self._snapshot_payloads:
            for payload in self._snapshot_payloads.values():
                if payload is not None:
                    payload.invalidate_runtime(preserve_executables=preserve_executables)
        for node in self.nodes:
            invalidate = getattr(node, "invalidate_runtime", None)
            if invalidate is not None:
                invalidate(preserve_executables=preserve_executables)

    def instance_key(self):
        runtime = impl.get_runtime()
        return (impl.runtime_generation(), impl.current_cfg().arch, id(runtime.prog))

    def compiled_graph(self):
        if self.declared_shapes:
            raise TaichiRuntimeError("Declared array shapes require Module.add_execution_plan()")
        if self.declared_disjoint:
            raise TaichiRuntimeError("Declared disjoint pairs require Module.add_execution_plan()")
        if self.native_count or self.structured_control_count or self.observation_count:
            raise TaichiRuntimeError(
                "Graphs containing native, observation, or structured-control nodes cannot "
                "be serialized as AOT CGraph yet"
            )
        if self._aot_compiled_graph is None:
            if self._aot_graph_builder is None:
                raise TaichiRuntimeError("This graph does not have an AOT CGraph")
            self._aot_compiled_graph = self._aot_graph_builder.compile()
        return self._aot_compiled_graph

    @property
    def debug_info(self):
        info = {
            "node_count": len(self.nodes),
            "dispatch_count": self.dispatch_count,
            "native_count": self.native_count,
            "observation_count": self.observation_count,
            "structured_control_count": self.structured_control_count,
            "max_structured_depth": self.max_structured_depth,
            "repeat_count": self.repeat_count,
            "nodes": [n.debug_info for n in self.nodes],
            "optimization": dict(self.optimization),
        }
        if hasattr(self._aot_graph_builder, "item_count"):
            info["aot_item_count"] = self._aot_graph_builder.item_count
        return info

    @property
    def executable_optimization_space(self):
        """Build the qualified map-fusion space only for its real consumers."""

        if self._executable_optimization_space is None:
            self._executable_optimization_space = _build_executable_optimization_space(
                self.pre_optimization_ir_root,
                self.fusion_plan,
                self._optimization_backend,
            )
        return self._executable_optimization_space

    @property
    def ir_debug_info(self):
        return {
            "metadata_version": 1,
            "analysis_only": not bool(self.optimization["mixed_backend_regions"]),
            "analysis": self.ir_analysis.to_dict(),
            "root": graph_ir_to_dict(self.ir_root),
            "pre_optimization_analysis": (self.pre_optimization_ir_analysis.to_dict()),
            "pre_optimization_root": graph_ir_to_dict(self.pre_optimization_ir_root),
            "optimization": dict(self.optimization),
            "fusion_plan": self.fusion_plan.to_dict(),
            "executable_optimization": (self.executable_optimization_space.to_dict()),
            "temporary_memory_plan": self.temporary_memory_plan.to_dict(),
        }

    @property
    def execution_definition(self):
        nodes = []
        for node in self.nodes:
            nodes.append(
                {
                    "kind": (
                        "cgraph"
                        if isinstance(node, _CompiledCGraphNode)
                        else (
                            "structured_sequence"
                            if isinstance(node, _CompiledSequentialRegionNode)
                            else (
                                "while"
                                if isinstance(node, _CompiledWhileGraphNode)
                                else (
                                    "if"
                                    if isinstance(node, _CompiledIfGraphNode)
                                    else (
                                        "switch"
                                        if isinstance(node, _CompiledSwitchGraphNode)
                                        else (
                                            "observation"
                                            if isinstance(
                                                node, _CompiledObservationGraphNode
                                            )
                                            else "native"
                                        )
                                    )
                                )
                            )
                        )
                    ),
                    "dispatch_count": getattr(node, "dispatch_count", 0),
                    "physical_dispatch_count": getattr(
                        node,
                        "physical_dispatch_count",
                        getattr(node, "dispatch_count", 0),
                    ),
                    "runtime_arg_count": len(node.runtime_arg_names),
                    "region_kind": getattr(node, "region_kind", "opaque"),
                    "source_native_count": getattr(node, "source_native_count", 0),
                    "dependency_info": tuple(sorted(node.snode_tree_dependency_info)),
                }
            )
        return {
            "nodes": tuple(nodes),
            "dispatch_count": self.dispatch_count,
            "native_count": self.native_count,
            "observation_count": self.observation_count,
            "structured_control_count": self.structured_control_count,
            "max_structured_depth": self.max_structured_depth,
            "runtime_arg_count": len(self.runtime_arg_names),
            "fixed_runtime_arg_count": len(self.fixed_runtime_args),
            "internal_storage_bytes": self.internal_storage_bytes,
            "dependency_info": tuple(sorted(self.snode_tree_dependency_info)),
            "temporary_memory_plan": self.temporary_memory_plan.to_dict(),
        }


class GraphBuilder(_GraphAssembly):
    @classmethod
    def for_owners(cls, *owners):
        """Create a recorder for the numerical owners used by a Host caller.

        Source owners use the ordinary frontend builder. Owners from one loaded
        definition package use its native Plan recorder, including consumer-time
        specialization. Independent packages and mixed JIT/AOT recordings need
        explicit composition and are rejected here. Selection does not compile
        numerical code or allocate Graph workspace.
        """
        from taichi_forge_runtime.aot._package_graph import graph_builder_for_owners

        return graph_builder_for_owners(owners, cls)

    def require_shape(self, port, *, exact=None, minimum=None):
        """Require an exact index shape or a per-axis minimum on an ndarray Arg.

        Only outer axes count. Scalar type and vector or matrix dimensions
        must match the recorded element type independently of capacity.
        Declare before freezing the top-level builder. Each axis must be a
        nonnegative integer. Multiple declarations apply together. Neither
        the active count nor the actual size of a binding is changed.
        """
        if self._component_capture is not None:
            raise TaichiRuntimeError("require_shape needs a top-level GraphBuilder")
        self._shape_requests.append(shape_request(port, exact, minimum))
        return self

    def require_disjoint(self, left, right):
        """Require disjoint storage for two scalar, vector or matrix ndarray ports.

        Pass public ndarray Args or concrete arrays from dispatches or
        retained kernels. Declare pairs independently before freeze/compile.
        Rebinding checks actual storage before the graph runs. Export with
        Module.add_execution_plan and name concrete arrays in source_bindings.
        """
        if self._component_capture is not None:
            raise TaichiRuntimeError("require_disjoint needs a top-level GraphBuilder")
        self._disjoint_requests.append((left, right))
        return self

    def freeze(self):
        """Freeze this builder into an immutable semantic Graph definition."""

        self._flush_graph_builder()
        symbols = recorded_symbols(self._nodes) if self._shape_requests or self._disjoint_requests else {}
        declared_disjoint = freeze_pairs(self._nodes, self._disjoint_requests, symbols)
        declared_shapes = freeze_shapes(symbols, self._shape_requests)
        if not self._nodes:
            compiled_graph = self._ensure_runtime_graph_builder().compile()
            spec = _GraphSpec(
                [
                    _CompiledCGraphNode(
                        compiled_graph,
                        0,
                        (),
                        SequentialRegion((), name="cgraph"),
                    )
                ],
                aot_compiled_graph=compiled_graph,
            )
        else:
            spec = _GraphSpec(
                self._nodes,
                declared_disjoint=declared_disjoint,
                declared_shapes=declared_shapes,
                aot_graph_builder=self._aot_graph_plan.snapshot(),
                graph_memory_sources=tuple(self._graph_memory_sources),
                graph_offload_fusion_sources=tuple(self._graph_offload_fusion_sources),
                graph_sparse_traversal_sources=tuple(
                    self._graph_sparse_traversal_sources
                ),
                graph_range_dispatch_sources=tuple(self._graph_range_dispatch_sources),
                graph_kernel_configuration_sources=tuple(self._graph_kernel_configuration_sources),
                graph_bounded_sources=tuple(self._graph_bounded_sources),
                graph_reduction_sources=tuple(self._graph_reduction_sources),
                graph_native_algorithm_sources=tuple(
                    self._graph_native_algorithm_sources
                ),
            )
        backend = _backend_name(_ti_core.arch_name(impl.current_cfg().arch))
        return GraphDefinition._from_graph_spec(
            spec,
            backend,
            core_commit=str(_ti_core.get_commit_hash()).lower(),
        )

    def compile(self, *, workspace_lanes=1, workspace_saturation="wait"):
        return self.freeze().compile(
            workspace_lanes=workspace_lanes,
            workspace_saturation=workspace_saturation,
        )


class Graph:
    def __init__(
        self,
        compiled_graph,
        *,
        workspace_lanes=1,
        workspace_saturation="wait",
        definition=None,
        _cuda_concurrent_workspace_pair=False,
        _retained=False,
    ) -> None:
        self._lifecycle_lock = threading.Lock()
        self._terminal_observation_token = object()
        self._stale_snode_tree_dependencies = set()
        (
            self._workspace_lane_capacity,
            self._workspace_saturation,
        ) = _workspace_lane_configuration(workspace_lanes, workspace_saturation)
        if isinstance(compiled_graph, _GraphSpec):
            self._spec = compiled_graph
        elif isinstance(compiled_graph, _CompiledCGraphNode):
            self._spec = _GraphSpec(
                [compiled_graph], aot_compiled_graph=compiled_graph.compiled_graph
            )
        else:
            node = _CompiledCGraphNode(compiled_graph, 0, ())
            self._spec = _GraphSpec([node], aot_compiled_graph=compiled_graph)
        if definition is None:
            backend = _backend_name(_ti_core.arch_name(impl.current_cfg().arch))
            definition = GraphDefinition._from_graph_spec(
                self._spec,
                backend,
                core_commit=str(_ti_core.get_commit_hash()).lower(),
            )
        elif (
            definition._runtime_spec is not self._spec
            and getattr(
                self._spec,
                "_definition_source_spec",
                None,
            )
            is not definition._runtime_spec
        ):
            raise TaichiRuntimeError(
                "GraphDefinition baseline spec does not match this Graph"
            )
        self._definition = definition
        self._cuda_concurrent_workspace_pair = bool(_cuda_concurrent_workspace_pair)
        if self._cuda_concurrent_workspace_pair and self._workspace_lane_capacity != 2:
            raise TaichiRuntimeError(
                "CUDA concurrent workspace pair recipes require exactly two lanes"
            )
        if (
            self._spec.exclusive_provider_submission
            and self._workspace_lane_capacity != 1
        ):
            raise TaichiRuntimeError(
                "Graphs with exclusive provider-owned fixed storage require "
                "workspace_lanes=1; use independent providers for concurrency"
            )
        self._contains_native_nodes_value = self._spec.native_count > 0
        self._contains_structured_control_value = (
            self._spec.structured_control_count > 0
        )
        self._contains_structured_while_value = self._spec.structured_while_count > 0
        self._contains_observations_value = self._spec.observation_count > 0
        self._has_native_execution_observers = bool(
            self._spec.native_execution_observer_leases
        )
        self._last_observations = {}
        self._latest_samples = _LatestObservations()
        self._latest_control_flow_was_async = False
        self._submission_lane = _new_submission_lane("graph")
        self._execution_definition = self._spec.execution_definition
        self._execution_arch = _ti_core.arch_name(impl.current_cfg().arch)
        # Immutable dispatch choice, not a resource/lifetime certificate. run()
        # can choose submit() after reset without dereferencing the retired spec;
        # submit's existing locked validation remains the only safety boundary.
        self._run_via_native_submission = (
            self._contains_structured_control_value
            and self._spec.max_structured_depth > 1
            and not any(getattr(node, "_ordered_condition", ()) for node in self._spec.structured_control_roots)
            and self._spec.supports_native_structured_submission
            and self._execution_arch in ("cuda", "vulkan")
        )
        self._qualified_fusion_selector = (
            None
            if getattr(self._spec, "_disable_qualified_fusion_selector", False)
            else _QualifiedFusionRuntimeSelector.from_environment(
                self._spec
            )
        )
        self._instances = {}
        self._workspace_pool = self._workspace_pool_for_current_runtime()
        self._instance = self._workspace_pool.primary
        replay = self._instance._backend_executable
        self._control_policy = (
            _control_policy_for_submission(self._spec, self._instance._executable)
            if self._workspace_lane_capacity == 1 and self._qualified_fusion_selector is None
            else None
        )
        indirect_probes = isinstance(replay, _ObservationReplay) and replay.indirect_probes
        automatic_snapshots = (
            self._workspace_lane_capacity == 1
            and self._workspace_saturation == "wait"
            and self._qualified_fusion_selector is None
            and not self._spec.exclusive_provider_submission
            # Keep provider owners and nonexclusive launch packets on
            # every step. Only the proven private probe frame can move.
            and (not self._spec.lifetime_leases or indirect_probes)
        )
        executable = self._instance._executable
        arena = self._instance._observation_arena
        if (automatic_snapshots and isinstance(executable, _GraphExecutable)
                and executable._sampled_choice_region is not None
                and arena.readback_mode == "completion_attached_pinned_copy"):
            # Only the admitted joined CUDA choice changes its private slot
            # layout. All routes keep their original pack dispatches.
            arena._grouped = _GroupedObservationLayout.create(arena.nodes, arena._packet_bytes)
        # None means no proven payload. An empty set also qualifies for
        # the existing capture rotation policy. A nonempty set can waive
        # the exclusive lease only for explicitly nonexclusive storage.
        payload = replay if isinstance(replay, _ObservationReplay) else executable
        names = payload.payload_private_names if isinstance(payload, (_ObservationReplay, _GraphExecutable)) else None
        empty_payload_frame = names is not None and not names
        self._optional_snapshot_workspace = automatic_snapshots and names is not None and (
            empty_payload_frame or (
                self._instance._exclusive_internal_storage
                and not getattr(self._spec, "_storage_plans", ())
                and all(not self._spec._probe_bindings[name].exclusive_submission for name in names)
            )
        )
        bounded_snapshots = (
            automatic_snapshots
            and 1 < self._instance._observation_arena.capacity <= 4
            and not getattr(self._spec, "_storage_plans", ())
        )
        # Idle elision alone is insufficient. Each storage declaration
        # that moves must have its own complete definition on this step.
        repeated_replay = isinstance(replay, _ObservationReplay) and self._spec._has_optional_phase
        eligible_probes = (
            bounded_snapshots
            and (empty_payload_frame or self._contains_structured_control_value or repeated_replay or indirect_probes)
            and self._instance._exclusive_internal_storage
            and self._spec._fresh_snapshot_outputs == self._spec._probe_bindings.keys()
        )
        if bounded_snapshots and isinstance(executable, _GraphExecutable):
            executable.prepare_probe_region()
        self._slot_local_probes = eligible_probes and _prefer_slot_local_probes(executable)
        self._rotating_probes = self._spec._probe_bindings
        mixed_probes = False
        self._choice_probes = None
        # A previous-step reader pins its source but need not pin a
        # different scalar. Keep all explicitly ordered state at the
        # canonical address, including inputs to this step's decision.
        if (bounded_snapshots and not empty_payload_frame
                and (self._spec._fresh_snapshot_outputs or self._spec._fresh_arm_inputs)
                and self._instance._exclusive_internal_storage and not self._slot_local_probes):
            exclusive = {name: value for name, value in self._spec._probe_bindings.items()
                         if value.exclusive_submission}
            fresh = self._spec._fresh_snapshot_outputs
            # In a joined Vulkan choice the payload and capture both
            # bind the selected arm from this submission's argument map.
            # Leave the segmented path and control resources untouched.
            arm_frame = (
                bool(self._spec._fresh_arm_inputs) and isinstance(executable, _GraphExecutable)
                and any(capture.includes_choice for capture in executable.captures)
            )
            if arm_frame:
                fresh = fresh | self._spec._fresh_arm_inputs
            if exclusive and exclusive.keys() <= fresh:
                if isinstance(executable, _GraphExecutable) and executable._sampled_choice_region is not None:
                    # Joined CUDA choices already record each capture slot separately.
                    self._choice_probes = exclusive
                elif (impl.current_cfg().arch == _ti_core.Arch.vulkan
                      and (isinstance(replay, _ObservationReplay) or (
                          isinstance(executable, _GraphExecutable) and self._contains_structured_control_value))
                      and (arm_frame or exclusive.keys() < self._spec._probe_bindings.keys())
                      and not self._optional_snapshot_workspace
                      and exclusive.keys().isdisjoint(self._spec.control_binding_plan.names)):
                    self._rotating_probes = exclusive
                    mixed_probes = True
                    self._slot_local_probes = True
                    # With overlapping captures the canonical lease no
                    # longer protects one patchable recording.
                    if isinstance(executable, _GraphExecutable):
                        for capture in executable.captures:
                            capture.slot_caches = {}
        self._prefer_capture_slot = (
            self._slot_local_probes and impl.current_cfg().arch == _ti_core.Arch.vulkan
            and isinstance(executable, _GraphExecutable)
            and any(capture.slot_caches is not None for capture in executable.captures)
        )
        self._rotate_replay_probes = self._slot_local_probes and (indirect_probes or mixed_probes)
        self._allow_unpacked_probe = mixed_probes
        # Keep the capture address stable on straight CUDA replays.
        # An idle replay has its own cache. When one of several writes
        # feeds a current reader, it can borrow fresh scratch independently.
        self._reuse_idle_probes = (
            (eligible_probes or mixed_probes) and not self._optional_snapshot_workspace
            and (impl.current_cfg().arch == _ti_core.Arch.vulkan or repeated_replay)
        )
        # A repeated count can still need one definition on idle steps
        # even when a hand schedule has no explicit control nodes.
        self._start_idle_probe = self._reuse_idle_probes and (
            self._spec._has_optional_phase or self._rotate_replay_probes
            or any(getattr(node, "_ordered_condition", ()) for node in self._spec.structured_control_roots)
        )
        if self._cuda_concurrent_workspace_pair:
            self._workspace_pool.materialize_pair()
        self._latest_instance = self._instance
        self._prepared_telemetry_modes = set()
        self._runtime_valid = True
        self._run_impl = self._instance.run_impl
        impl.get_runtime().register_runtime_object(self)
        impl.get_runtime().register_runtime_object(self._spec)
        # Cold owner association, not a replay validator. A provider that owns
        # addresses embedded in recorded device commands can retire this Graph
        # before freeing its resources. Owners keep weak references only.
        try:
            for lease in self._spec.lifetime_leases:
                register = getattr(lease, "_register_graph_owner", None)
                if register is not None:
                    register(self)
            if self._execution_arch == "cuda" and not _retained:
                self._prepare_cuda_kernels()
        except BaseException:
            self.close()
            raise

    def _prepare_cuda_kernels(self):
        from taichi_forge.graph._execution._cuda_preparation import prepare_cuda_kernels

        prepare_cuda_kernels(self._spec.nodes, self._instance._executable)
        if self._qualified_fusion_selector is not None:
            self._qualified_fusion_selector.prepare(self)

    def prepare(self, arguments, *, execution_domain, mutable_parameters=()):
        """Prepare one immutable instance of a qualified CUDA/Vulkan Graph.

        Call ``initialize()`` once during setup, then ``submit(wait_for=...)``
        to enqueue exact device dependencies and receive a completion ticket.
        A full instance/domain returns ``None`` without submitting work. Each
        preparation owns independent arguments and private workspace. Shared
        application arrays and Fields require explicit dependencies.

        Declare replay-only ``i32/u32/i64/u64`` (also ``f32/f64`` on qualified
        CUDA and Vulkan domains) names in ``mutable_parameters`` to
        supply them via ``submit(values={...})``. Every declared value is required
        on every submit. CUDA permits one in-flight use per parameterized
        instance; Vulkan stages each admitted queue slot separately. Prepare
        separate instances when independent mutable workspace is required.
        """
        from ._execution_domain import prepare_graph

        return prepare_graph(self, arguments, execution_domain=execution_domain,
                             mutable_parameters=mutable_parameters)

    def bind(self, arguments):
        """Create a versioned runtime binding source for repeat invocation.

        Raw dictionaries remain supported and are fully validated on every
        replay. A returned :class:`GraphBindingSet` can reuse an unchanged,
        preflattened frame only when every resource has a provably stable
        identity; ``statistics()`` reports conservative qualification blockers.
        """

        return GraphBindingSet(self, arguments)

    def bind_batch(self, invocations):
        """Publish exactly two independent binding frames for pair execution.

        This is the workload boundary used by the complete workspace-
        concurrency recipe.  It accepts no lane or saturation parameter: the
        recipe owns a fixed two-lane physical executor, while CompileIQ chooses
        between that executor and the serial complete-Graph baseline.
        """

        if not isinstance(invocations, (tuple, list)) or len(invocations) != 2:
            raise TaichiRuntimeError(
                "Graph.bind_batch() requires exactly two invocation mappings"
            )
        if not all(isinstance(item, Mapping) for item in invocations):
            raise TypeError("Graph.bind_batch() invocations must be mappings")
        with self._lifecycle_lock:
            self._check_runtime_valid()
            if not _workspace_concurrency_spec_eligible(
                self._spec, self._execution_arch
            ):
                raise TaichiRuntimeError(
                    "Graph.bind_batch() requires an eligible CUDA JIT Graph "
                    "with exclusive private workspace"
                )
            instances = (
                self._workspace_pool.materialize_pair()
                if self._cuda_concurrent_workspace_pair
                else (self._instance, self._instance)
            )
            versions = tuple(
                self._spec.build_binding_version(
                    arguments,
                    index + 1,
                    fixed_runtime_args=instance._fixed_runtime_args,
                    allow_fixed_binding_fast_path=True,
                    allow_fast_path=self._qualified_fusion_selector is None,
                    entrypoint="Graph.bind_batch",
                )
                for index, (arguments, instance) in enumerate(
                    zip(invocations, instances)
                )
            )
            if not all(version.fast_path_qualified for version in versions):
                blockers = sorted(
                    {
                        blocker
                        for version in versions
                        for blocker in version.volatile_reasons
                    }
                )
                raise TaichiRuntimeError(
                    "Graph.bind_batch() requires immutable fast-qualified "
                    "bindings; blockers: " + ", ".join(blockers)
                )
            disjoint_pairs = _certify_graph_invocation_pair(self._spec, versions)
            return GraphInvocationBatch(
                self,
                int(impl.runtime_generation()),
                versions,
                disjoint_pairs,
            )

    @property
    def definition(self):
        """Return the immutable semantic definition used by this Graph."""

        return self._definition

    def binding_plan(self):
        """Return the immutable compiled public binding slot plan."""

        return self._spec.binding_plan.to_dict()

    def binding_statistics(self):
        """Return host binding preparation counters for this Graph."""

        with self._lifecycle_lock:
            return self._spec.binding_statistics()

    def _initialize_binding_set(self, binding_set, arguments):
        with self._lifecycle_lock:
            self._check_runtime_valid()
            version = self._spec.build_binding_version(
                arguments,
                1,
                fixed_runtime_args=self._instance._fixed_runtime_args,
                allow_fixed_binding_fast_path=(self._workspace_lane_capacity == 1),
                allow_fast_path=self._qualified_fusion_selector is None,
            )
            with binding_set._lock:
                binding_set._version = self._instance.prepare_binding_version(version)
                # Keep only immutable report metadata, not the executable spec.
                # close/reset releases the spec before callers may collect their
                # final binding report. No work is added to repeat invocation.
                binding_set._memory_recipe_names = self._spec.memory_recipe_binding_names
                binding_set._control_names = self._spec.control_binding_plan.names

    def _update_binding_set(self, binding_set, values, *, replace_all):
        if not isinstance(values, Mapping):
            raise TypeError("GraphBindingSet bindings must be a mapping")
        with self._lifecycle_lock:
            self._check_runtime_valid()
            if binding_set._graph is not self:
                raise TaichiRuntimeError(
                    "GraphBindingSet belongs to a different compiled Graph"
                )
            with binding_set._lock:
                current = binding_set._version
                if current.runtime_generation != int(impl.runtime_generation()):
                    raise TaichiRuntimeError(
                        "GraphBindingSet was published before ti.reset() or a "
                        "runtime reinitialization"
                    )
                if replace_all:
                    candidate = dict(values)
                else:
                    unexpected = values.keys() - self._spec.runtime_arg_names
                    if unexpected:
                        raise TaichiRuntimeError(
                            "Unexpected graph runtime arguments: "
                            + ", ".join(sorted(unexpected))
                        )
                    candidate = dict(current.arguments)
                    candidate.update(values)
                revision = current.revision + 1
                if revision > 0x7FFFFFFFFFFFFFFF:
                    raise TaichiRuntimeError(
                        "GraphBindingSet revision space is exhausted"
                    )
                version = self._spec.build_binding_version(
                    candidate,
                    revision,
                    fixed_runtime_args=self._instance._fixed_runtime_args,
                    allow_fixed_binding_fast_path=(self._workspace_lane_capacity == 1),
                    allow_fast_path=self._qualified_fusion_selector is None,
                    entrypoint="GraphBindingSet.update",
                )
                version = self._instance.prepare_binding_version(version)
                binding_set_ref = weakref.ref(binding_set)
                retired_revision = current.revision

                def discard_retired_version(retired_ref):
                    owner = binding_set_ref()
                    if owner is None:
                        return
                    # Cyclic GC can invoke this callback on the thread already
                    # publishing an update, hence the binding lock is
                    # re-entrant. The monotonic revision plus identity check
                    # keeps removal exact even after a container replacement.
                    with owner._lock:
                        retired_versions = owner._retired_versions
                        if retired_versions.get(retired_revision) is retired_ref:
                            retired_versions.pop(retired_revision, None)
                            if not retired_versions:
                                # Drop the potentially high-water dict table
                                # after the last ticket/in-flight owner exits.
                                owner._retired_versions = {}

                retired_ref = weakref.ref(current, discard_retired_version)
                binding_set._retired_versions[retired_revision] = retired_ref
                binding_set._version = version

    def _snapshot_binding_source(self, source):
        if not isinstance(source, GraphBindingSet):
            if not isinstance(source, (dict, MappingProxyType)):
                return source, None
            # Compatibility mappings have no revision notification. A
            # MappingProxyType can still wrap a caller-owned mutable dict, so
            # copy both accepted mapping forms after admission. Later caller
            # mutation then cannot change the frame between validation and a
            # pybind launch that releases the GIL. Use a GraphBindingSet when
            # rebinding must be atomic across threads.
            return {
                name: _snapshot_graph_binding_value(value)
                for name, value in source.items()
            }, None
        if source._graph is not self:
            raise TaichiRuntimeError(
                "GraphBindingSet belongs to a different compiled Graph"
            )
        with source._lock:
            version = source._version
        if version.runtime_generation != int(impl.runtime_generation()):
            raise TaichiRuntimeError(
                "GraphBindingSet was published before ti.reset() or a runtime "
                "reinitialization"
            )
        return version.arguments, version

    def _materialize_qualified_fusion_instance(self, selected_spec):
        if (
            self._workspace_lane_capacity != 1
            or self._spec.native_count
            or self._spec.structured_control_count
            or self._spec.observation_count
            or self._spec.fixed_runtime_args
            or self._spec.temporary_actions
            or self._spec.lifetime_leases
            or len(self._spec.nodes) != 1
            or not isinstance(self._spec.nodes[0], _CompiledCGraphNode)
            or self._spec._aot_graph_builder is None
        ):
            raise TaichiRuntimeError(
                "Qualified fusion materialization requires one ordinary JIT "
                "CGraph without provider, structured, temporary, or fixed state"
            )
        source = self._spec.nodes[0]
        if not isinstance(source.ir_node, SequentialRegion):
            raise TaichiRuntimeError(
                "Qualified fusion materialization lost its logical source region"
            )
        _graph_fusion_group_size(selected_spec)
        source_groups = _graph_fusion_source_groups(
            selected_spec, self._spec.fusion_plan
        )
        compiled_graph = self._spec._aot_graph_builder._compile_map_recipes(
            source_groups
        )
        ir_nodes = _compiled_dispatch_ir_nodes(compiled_graph, source.ir_node.children)
        variant_node = _CompiledCGraphNode(
            compiled_graph,
            source.dispatch_count,
            source.recording_runtime_arg_names,
            SequentialRegion(ir_nodes, name=source.ir_node.name),
            recording_dispatches=source.recording_dispatches,
            lifetime_leases=source.lifetime_leases,
            source_native_count=source.source_native_count,
            region_kind=source.region_kind,
            fixed_runtime_args=source.fixed_runtime_args,
            temporary_actions=source.temporary_actions,
            native_action_manifests=source.native_action_manifests,
        )
        variant_spec = _GraphSpec(
            [variant_node],
            declared_disjoint=self._spec.declared_disjoint,
            declared_shapes=self._spec.declared_shapes,
            aot_graph_builder=self._spec._aot_graph_builder,
        )
        variant_space = variant_spec.executable_optimization_space
        if (
            variant_space.semantic_plan_id
            != self._spec.executable_optimization_space.semantic_plan_id
            or variant_space.selected_spec_id != selected_spec.spec_id
            or variant_space.selected is None
            or variant_space.selected.execution_identity
            != selected_spec.execution_identity
        ):
            raise TaichiRuntimeError(
                "Qualified fusion recipe did not materialize its exact "
                "semantic and physical executable identity"
            )
        if self._execution_arch == "cuda":
            compiled_graph._prepare_cuda_kernels(impl.get_runtime().prog)
        return variant_spec.instantiate()

    def _qualified_execution_instance(self, args):
        if self._qualified_fusion_selector is None:
            return self._instance
        return self._qualified_fusion_selector.select(self, args)

    def _supports_terminal_observation(self):
        with self._lifecycle_lock:
            self._check_runtime_valid()
            roots = tuple(
                node
                for node in self._spec.structured_control_nodes
                if node.control_depth == 1 and isinstance(node, _CompiledWhileGraphNode)
            )
            return bool(
                len(roots) == 1
                and self._spec.supports_native_structured_submission
                and impl.current_cfg().arch
                in (_ti_core.Arch.cuda, _ti_core.Arch.vulkan)
            )

    def _observe_terminal_submission(
        self,
        ticket,
        materialize,
        *,
        logical_iterations,
    ):
        """Wait, materialize one terminal value, and derive control metadata."""

        if (
            not isinstance(ticket, SubmissionTicket)
            or ticket._graph_token is not self._terminal_observation_token
        ):
            raise TaichiRuntimeError(
                "Terminal-only Graph observation requires this Graph's "
                "SubmissionTicket"
            )
        if not callable(materialize) or not callable(logical_iterations):
            raise TaichiRuntimeError(
                "Terminal-only Graph observation requires materialization "
                "and logical-iteration callbacks"
            )
        with self._lifecycle_lock:
            self._check_runtime_valid()
            if not self._spec.supports_native_structured_submission:
                raise TaichiRuntimeError(
                    "Terminal-only Graph observation is unavailable for this Graph"
                )
        ticket.wait()
        value = materialize()
        logical = logical_iterations(value)
        with self._lifecycle_lock:
            self._check_runtime_valid()
            report = self._spec.terminal_control_report(logical)
        return _GraphTerminalObservation(
            value=value,
            control_report=report,
            backend=ticket.backend,
            sequence=ticket.sequence,
            workspace_lane=ticket.workspace_lane,
        )

    def _parallel_candidate_report(self, branches, args=None):
        """Analyze a possible root-level fork/join without executing it.

        ``branches`` contains at least two ordered, contiguous groups of root
        node indices. Supplying ``args`` resolves storage aliases against the
        current runtime; unknown aliases remain fail-closed. This private
        contract is intentionally analysis-only while parallel lowering is
        being qualified.
        """
        with self._lifecycle_lock:
            self._check_runtime_valid()
            return self._spec.parallel_candidate_report(branches, args)

    def task_manifest(self):
        """Return immutable per-task metadata for this JIT CGraph.

        This observation may compile a cold specialization, but it does not
        launch the Graph or allocate device telemetry. Native actions and
        structured-control regions do not yet have a single serializable
        CGraph task list and therefore reject this query explicitly.
        """
        from taichi_forge.lang.task_manifest import GraphTaskManifest

        with self._lifecycle_lock:
            self._check_runtime_valid()
            nodes = self._spec.nodes
            if len(nodes) != 1 or not isinstance(nodes[0], _CompiledCGraphNode):
                raise TaichiRuntimeError(
                    "Graph.task_manifest() currently requires one JIT CGraph "
                    "segment without native, observation, or structured-control nodes"
                )
            compiled_graph = nodes[0].compiled_graph
            raw = impl.get_runtime().prog._graph_task_manifest(compiled_graph)
        return tuple(GraphTaskManifest._from_core(item) for item in raw)

    def _gpu_semantics_snapshot(self):
        """Build a lazy, value-only CUDA/Vulkan executable-plan snapshot."""

        from taichi_forge.lang._gpu_semantics_graph import (
            _build_gpu_executable_plan_semantics,
        )

        with self._lifecycle_lock:
            self._check_runtime_valid()
            program = impl.get_runtime().prog
            stages = []
            pipeline = self._spec.pipeline_definition
            for node, stage in zip(self._spec.nodes, pipeline):
                raw = (
                    program._graph_gpu_semantics_snapshot(node.compiled_graph)
                    if isinstance(node, _CompiledCGraphNode)
                    else {"backend": self._execution_arch, "segments": ()}
                )
                if raw["backend"] != self._execution_arch:
                    raise TaichiRuntimeError(
                        "Graph GPU semantics backend changed after compilation"
                    )
                logical_order = _gpu_plan_logical_order(node.ir_node)
                actions = tuple(action.to_dict() for action in stage["native_actions"])
                topology_static = "structured" not in logical_order
                if not topology_static:
                    logical_order = tuple(
                        "native" if kind == "structured" else kind
                        for kind in logical_order
                    )
                    actions = (
                        *actions,
                        {
                            "name": f"structured:{stage['path_id']}",
                            "recordable": bool(
                                getattr(node, "supports_native_submission", False)
                            ),
                            "backends": (self._execution_arch,),
                            "runtime_bindings": tuple(
                                {
                                    "name": name,
                                    "kind": "opaque",
                                    "required": True,
                                }
                                for name in sorted(node.runtime_arg_names)
                            ),
                            "derived_runtime_bindings": (),
                            "effects": (),
                            "fixed_binding_names": (),
                        },
                    )
                stages.append(
                    {
                        "stage_index": int(stage["stage_index"]),
                        "path_id": str(stage["path_id"]),
                        "kind": str(stage["kind"]),
                        "region_kind": str(stage["region_kind"]),
                        "logical_order": logical_order,
                        "topology_static": topology_static,
                        "raw": raw,
                        "native_actions": actions,
                    }
                )
            temporary = self._spec.temporary_memory_plan
            definition = {
                "backend": self._execution_arch,
                "stages": tuple(stages),
                "workspace_lane_capacity": self._workspace_lane_capacity,
                "fixed_internal_storage_bytes": self._spec.internal_storage_bytes,
                "temporary_peak_bytes": (
                    temporary.planned_peak_bytes + temporary.opaque_bytes
                ),
                "lifetime_lease_count": len(self._spec.lifetime_leases),
                "executable_optimization": (
                    self._spec.executable_optimization_space.to_dict()
                ),
            }
        return _build_gpu_executable_plan_semantics(definition)

    def physical_plan(self):
        """Return the immutable logical-to-physical Graph execution plan.

        This is a compile/materialization report, not per-submit telemetry.
        Queue submissions remain ``None`` until a ticket is submitted with
        ``telemetry=True``.
        """

        with self._lifecycle_lock:
            self._check_runtime_valid()
            backend = _backend_name(self._execution_arch)
            stages = []
            recordable_actions = 0
            opaque_actions = 0
            loose_actions = 0
            loose_helper_count = 0
            loose_helper_count_exact = True
            rejection_reasons = []
            publications = {}
            for stage in self._spec.pipeline_definition:
                actions = tuple(stage["native_actions"])
                stage_reasons = []
                for action in actions:
                    if action.recordable and backend in action.backends:
                        recordable_actions += 1
                    else:
                        loose_actions += 1
                        if not action.recordable or action.opaque:
                            opaque_actions += 1
                            stage_reasons.append(
                                f"{action.name}:{action.fragmentation_reason}"
                            )
                        else:
                            stage_reasons.append(
                                f"{action.name}:backend_not_recordable:{backend}"
                            )
                        if action.loose_helper_count_exact:
                            loose_helper_count += int(action.loose_helper_count)
                        else:
                            loose_helper_count_exact = False
                rejection_reasons.extend(stage_reasons)
                for bounded in stage["bounded_dispatches"]:
                    key = tuple(bounded["publication_key"])
                    publication = publications.setdefault(
                        key,
                        {
                            "count_source": str(bounded["count_source"]),
                            "extent": str(bounded["count_name"]),
                            "capacity": int(bounded["capacity"]),
                            "block_dim": bounded["domain"].block_dim,
                            "publication_generation": bounded[
                                "domain"
                            ].publication_epoch,
                            "consumer_count": 0,
                        },
                    )
                    publication["consumer_count"] += 1
                stages.append(
                    MappingProxyType(
                        {
                            "stage_index": int(stage["stage_index"]),
                            "path_id": str(stage["path_id"]),
                            "name": str(stage["name"]),
                            "kind": str(stage["kind"]),
                            "logical_dispatches": int(stage["dispatch_count"]),
                            "physical_dispatches": int(
                                stage["physical_dispatch_count"]
                            ),
                            "native_actions": len(actions),
                            "providers": tuple(action.name for action in actions),
                            "recordable_native_actions": sum(
                                action.recordable and backend in action.backends
                                for action in actions
                            ),
                            "loose_native_actions": len(stage_reasons),
                            "backend_command_count": sum(
                                int(action.backend_command_count or 0)
                                for action in actions
                                if action.backend_command_count_exact
                            ),
                            "backend_command_count_exact": all(
                                action.backend_command_count_exact for action in actions
                            ),
                            "host_observation": stage["kind"] == "observation",
                            "rejection_reasons": tuple(stage_reasons),
                        }
                    )
                )
            temporary_plan = self._spec.temporary_memory_plan
            publication_plan = tuple(
                MappingProxyType(dict(publication))
                for _, publication in sorted(
                    publications.items(), key=lambda item: repr(item[0])
                )
            )
            return MappingProxyType(
                {
                    "schema_version": 1,
                    "backend": backend,
                    "logical_submission_count": 1,
                    "logical_node_count": len(self._spec.nodes),
                    "logical_dispatch_count": int(self._spec.dispatch_count),
                    "physical_dispatch_count": sum(
                        stage["physical_dispatches"] for stage in stages
                    ),
                    "native_action_count": recordable_actions + loose_actions,
                    "recordable_native_action_count": recordable_actions,
                    "opaque_native_action_count": opaque_actions,
                    "loose_native_action_count": loose_actions,
                    # An opaque native action can contain one or more backend
                    # helpers.  Until that provider publishes a command plan,
                    # reporting the action count as an exact helper count
                    # would be misleading.
                    "loose_helper_count": (
                        loose_helper_count
                        if loose_actions and loose_helper_count_exact
                        else None
                    ),
                    "loose_helper_count_exact": bool(
                        loose_actions and loose_helper_count_exact
                    ),
                    "host_observation_boundary_count": int(
                        self._spec.observation_count
                    ),
                    "backend_recording_complete": loose_actions == 0,
                    "fragmented_native_plan": loose_actions > 0,
                    "backend_graph_launches": None,
                    "backend_graph_launches_exact": False,
                    "physical_queue_submissions": None,
                    "physical_queue_submission_source": ("SubmissionTicket.telemetry"),
                    "rejection_reasons": tuple(sorted(set(rejection_reasons))),
                    "workspace_topology": MappingProxyType(
                        {
                            "fixed_internal_storage_bytes": int(
                                self._spec.internal_storage_bytes
                            ),
                            "temporary_declared_bytes": int(
                                temporary_plan.declared_bytes
                            ),
                            "temporary_peak_bytes": int(
                                temporary_plan.planned_peak_bytes
                            ),
                            "temporary_slot_count": int(temporary_plan.slot_count),
                        }
                    ),
                    "dynamic_publication_count": len(publication_plan),
                    "dynamic_publication_reuse_count": sum(
                        max(0, publication["consumer_count"] - 1)
                        for publication in publication_plan
                    ),
                    "dynamic_publications": publication_plan,
                    "stages": tuple(stages),
                }
            )

    def run(self, args, *, trace=False):
        """Run synchronously, optionally returning every control invocation.

        ``trace=False`` preserves the allocation-free default for dynamic path
        snapshots. ``trace=True`` returns an immutable
        :class:`GraphControlFlowTrace`; reports in
        :meth:`control_flow_stats` remain one last invocation per static
        definition. On CUDA/Vulkan, a production depth-2 structured Graph uses
        the same single-submission native lowering as :meth:`submit` and waits
        only at the terminal completion boundary. Flat structured regions
        already use their native synchronous lowering and retain their existing
        report contract. The depth-2 fast path intentionally does not collect
        host control-flow reports; request ``trace=True`` or explicit submission
        telemetry when diagnostic observations are required.
        """
        if not isinstance(trace, bool):
            raise TaichiRuntimeError("Graph.run() trace must be a bool")
        if not trace and self._run_via_native_submission:
            # Production depth-2 execution is a single backend transaction.
            # Reusing submit's qualified native path avoids the portable
            # per-iteration host observations without enabling telemetry or
            # mutating replay diagnostics. The returned ticket is an internal
            # completion owner only; Graph.run() waits exactly once.
            self.submit(args).wait()
            return None
        trace_recorder = _ControlFlowTraceRecorder() if trace else None
        # A graph invocation is one host-side transaction, including mixed
        # CGraph/native sequences. The lock is per Graph and does not wait for
        # GPU completion, so independent graphs remain independently submitable.
        with self._lifecycle_lock:
            self._check_runtime_valid()
            runtime_args, binding_version = self._snapshot_binding_source(args)
            if self._control_policy is not None:
                self._control_policy.interrupt()
            runtime = impl.pytaichi
            submission_state = runtime._active_graph_submissions
            if submission_state < 0:
                raise TaichiRuntimeError(
                    "Graph.run() is primal-only and cannot start while another "
                    "Python thread is entering ti.ad.Tape() or ti.ad.FwdMode(). "
                    "Wait for automatic AD setup to finish."
                )
            if runtime.target_tape is not None:
                raise TaichiRuntimeError(
                    "Graph.run() is primal-only and cannot execute inside an "
                    "active ti.ad.Tape(). Graph dispatches are opaque to Tape "
                    "and would omit gradients. Run the Graph outside automatic "
                    "AD, or manually run an explicit grad-kernel Graph outside "
                    "the Tape context."
                )
            if runtime.fwd_mode_manager is not None:
                raise TaichiRuntimeError(
                    "Graph.run() is primal-only and cannot execute inside an "
                    "active ti.ad.FwdMode(). Graph dispatches are opaque to "
                    "forward AD and would omit dual propagation. Run the Graph "
                    "outside automatic AD."
                )
            if self._qualified_fusion_selector is None:
                execution_instance = self._instance
                execution_run = self._run_impl
            else:
                execution_instance = self._qualified_execution_instance(runtime_args)
                execution_run = execution_instance.run_impl
            # Runtime AD state is process-global rather than thread-local. The
            # signed state closes the window where a native call releases the
            # GIL and another Python thread enters Tape/FwdMode. Publish the
            # increment before the first native call: otherwise two independent
            # Graphs can both snapshot zero, overwrite the count with one, and
            # drive it negative when their paired finally blocks run.
            internal_storage_lease = (
                execution_instance.acquire_exclusive_internal_storage()
            )
            temporary_lease = execution_instance.acquire_temporary_lease()
            observation_lease = None
            try:
                observation_lease = execution_instance.acquire_observation_lease()
                temporary_bindings = (
                    temporary_lease.bindings if temporary_lease is not None else None
                )
                runtime._active_graph_submissions = submission_state + 1
                try:
                    execution_instance.bind_temporary_buffers(temporary_bindings)
                    execution_instance.bind_observation_buffers(
                        observation_lease.bindings
                        if observation_lease is not None
                        else None
                    )
                    prepared = self._spec.prepare_invocation(
                        runtime_args,
                        temporary_bindings,
                        execution_instance._fixed_runtime_args,
                        entrypoint="Graph.run",
                        binding_version=binding_version,
                    )
                    if self._spec.publication_guard is not None and trace_recorder is None:
                        prepared = replace(
                            prepared, reuse_publications=self._spec.publication_guard.admits(prepared.arguments)
                        )
                    runtime.prog._record_runtime_graph_submission()
                    if trace_recorder is None:
                        execution_run(prepared)
                    else:
                        execution_instance.run_traced(prepared, trace_recorder)
                    if self._has_native_execution_observers:
                        self._spec.record_synchronous_native_execution()
                    self._latest_control_flow_was_async = False
                    if observation_lease is not None:
                        self._last_observations = observation_lease.materialize()
                    self._latest_instance = execution_instance
                finally:
                    execution_instance.clear_observation_buffers()
                    execution_instance.clear_temporary_buffers()
                    runtime._active_graph_submissions -= 1
            finally:
                if observation_lease is not None:
                    observation_lease.cancel()
                if temporary_lease is not None:
                    temporary_lease.cancel()
                if internal_storage_lease is not None:
                    internal_storage_lease.cancel()
        if trace_recorder is not None:
            return trace_recorder.finish()
        return None

    def submit(
        self,
        args,
        *,
        pacer=None,
        lane=None,
        on_saturation="wait",
        telemetry=False,
        workspace_lane=None,
        wait_mode="default",
        observations=True,
    ):
        """Submit one Graph invocation and return a ``SubmissionTicket``.

        Submission is asynchronous on CUDA/Vulkan when backend work remains;
        CPU tickets are already complete. The runtime argument, lifecycle,
        concurrency, and automatic-differentiation rules are identical to
        ``run()``. A shared ``SubmissionPacer`` can bound backend backlog and
        fairly arbitrate complete host submissions before they enqueue work.
        ``telemetry=True`` and ``telemetry="timestamps"`` add ticket-owned GPU
        timing. ``telemetry="summary"`` retains structured device snapshots,
        queue/submission accounting, and pipeline metadata without inserting
        backend timestamp markers. All results are exposed through
        ``SubmissionTicket.telemetry()``.
        Graphs compiled with multiple workspace lanes select a ready lane
        automatically. ``workspace_lane`` pins a submission to one lane.
        ``wait_mode="blocking"`` selects a low CPU host wait for this ticket:
        CUDA uses a blocking event, Vulkan uses its fence wait, and CPU is
        already complete. The default CUDA event retains its low-latency
        busy wait. Select the mode at submission; event flags are immutable.

        By default each ticket retains its own observations. False omits
        snapshot commands. "latest" offers a complete snapshot to
        poll_observations() without waiting for a slot. "requested" does
        the same only after request_observation(). These opt-in modes
        leave ticket.observations() empty and preserve all payload work.
        "exact_and_latest" and "exact_and_requested" retain the exact
        ticket on every step and also offer its packet to the respective
        display consumer. Exact admission (including backpressure) applies.
        """
        display = isinstance(observations, str)
        if type(observations) is not bool and not (
            display and observations in ("latest", "requested", "exact_and_latest", "exact_and_requested")
        ):
            raise ValueError('observations must be True, False, "latest", "requested", '
                             '"exact_and_latest" or "exact_and_requested"')
        shared = display and observations in ("exact_and_latest", "exact_and_requested")
        latest = display and not shared
        if display and not self._contains_observations_value:
            raise ValueError(f"{observations} requires a Graph with observations")
        if not isinstance(wait_mode, str) or wait_mode not in ("default", "blocking"):
            raise ValueError("wait_mode must be 'default' or 'blocking'")
        if wait_mode == "blocking":
            arch = impl.current_cfg().arch
            if arch not in (
                _ti_core.Arch.x64,
                _ti_core.Arch.arm64,
                _ti_core.Arch.cuda,
                _ti_core.Arch.vulkan,
            ):
                raise ValueError("blocking wait_mode requires CPU, CUDA or Vulkan")
        telemetry = _normalize_submission_telemetry_mode(telemetry)
        telemetry_enabled = telemetry is not False
        timestamp_telemetry = telemetry == "timestamps"
        runtime = impl.pytaichi
        # Admission may wait. Runtime arguments are intentionally snapshotted
        # and validated only after that wait: the post-admission transaction is
        # the safety boundary for reset, rebind, and alias changes. A cheap
        # pacer generation check still wakes/rejects reset waiters.
        admission = _reserve_paced_submission(
            pacer,
            runtime,
            self._submission_lane,
            lane=lane,
            on_saturation=on_saturation,
        )
        temporary_lease = None
        internal_storage_lease = None
        observation_lease = None
        observation_state = None
        telemetry_lease = None
        telemetry_state = None
        submission_owners = ()
        completion_observations = ()
        runtime_owner_retained = False
        submission_instance = self._instance
        control_sample = control_serial = None
        policy = self._control_policy
        workspace_lane_index = 0
        transaction = None
        try:
            with self._lifecycle_lock:
                self._check_runtime_valid()
                if (
                    self._contains_structured_control_value
                    and not self._spec.supports_native_structured_submission
                ):
                    raise TaichiRuntimeError(
                        "Graph.submit() supports structured control only when every "
                        "region has a submission-capable backend lowering"
                    )
                if runtime is not impl.pytaichi:
                    raise TaichiRuntimeError(
                        "This graph was compiled before ti.reset() or a "
                        "runtime reinitialization. Please rebuild the graph "
                        "after ti.init()."
                    )
                runtime_args, binding_version = self._snapshot_binding_source(args)
                submission_state = runtime._active_graph_submissions
                if submission_state < 0:
                    raise TaichiRuntimeError(
                        "Graph submission cannot start while another Python "
                        "thread is entering ti.ad.Tape() or ti.ad.FwdMode()."
                    )
                if runtime.target_tape is not None:
                    raise TaichiRuntimeError(
                        "Graph submission is primal-only and cannot execute "
                        "inside an active ti.ad.Tape()."
                    )
                if runtime.fwd_mode_manager is not None:
                    raise TaichiRuntimeError(
                        "Graph submission is primal-only and cannot execute "
                        "inside an active ti.ad.FwdMode()."
                    )

                # Publish the AD exclusion count before transaction creation:
                # the pybind call may release the GIL while waiting for another
                # runtime submission reader/writer boundary.
                qualified_instance = (
                    self._instance
                    if self._qualified_fusion_selector is None
                    else self._qualified_execution_instance(runtime_args)
                )
                if policy is not None and not policy.disabled:
                    if (binding_version is None or telemetry_enabled or admission is not None
                            or workspace_lane is not None or wait_mode != "default"):
                        policy.interrupt()
                    else:
                        control_serial = policy.begin(binding_version, observations, time.perf_counter_ns())
                # Only a successful capture consumes demand. In the single
                # automatic lane we can decide slot admission before reserving
                # the workspace. A payload with no references to that storage
                # must leave an earlier capture's lease and fence untouched.
                if shared:
                    self._instance._observation_arena.require_attached_readback()
                # A full exact ring may wait for and copy an older result.
                # Check keys on the private post-admission snapshot first.
                # Values and aliases still require the final workspace frame.
                check_names = binding_version is None and self._contains_observations_value
                if check_names:
                    self._spec.validate_raw_replay_names(runtime_args, "Graph.submit")
                display_idle = (
                    observations in ("requested", "exact_and_requested")
                    and not self._latest_samples.request_pending
                )
                idle = display_idle and not shared
                automatic_lane = workspace_lane is None and not telemetry_enabled
                optional_workspace = automatic_lane and self._optional_snapshot_workspace
                # Keep ordered inputs and indirect packets in place when
                # a replay uses a fresh scalar frame. Acquire
                # the slot first: if the ring is full, preserve the oldest
                # result before reusing any address. Only displays may skip.
                rotate_scratch = automatic_lane and admission is None and wait_mode == "default"
                choice_capture = self._choice_probes is not None and control_serial is not None
                rotate_capture = rotate_scratch and (self._slot_local_probes or choice_capture)
                exact_probe = (
                    (observations is True or shared) and rotate_capture
                    and (self._contains_structured_control_value or self._rotate_replay_probes)
                )
                # A captured frame can own fresh scratch through the last
                # current-step read. Mandatory producers also run on idle.
                early_slot = exact_probe or (latest and not idle and (optional_workspace or rotate_capture))
                capture_version = None
                if early_slot:
                    if (exact_probe and self._prefer_capture_slot and binding_version is not None
                            and binding_version.fast_path_qualified):
                        capture_version = binding_version
                    observation_lease = self._instance.acquire_observation_lease(
                        latest=latest, capture_version=capture_version
                    )
                skip_workspace = optional_workspace and (
                    not observations or idle or (early_slot and observation_lease is None)
                )
                # Never replace the canonical fence when using local storage.
                # A local address stays with its slot across consumer changes.
                slot_capture = early_slot and observation_lease is not None and (
                    self._slot_local_probes or choice_capture
                )
                borrow_choice = choice_capture and not self._optional_snapshot_workspace
                reuse_idle = self._reuse_idle_probes or borrow_choice
                local_probe = slot_capture and (
                    (not reuse_idle or observation_lease.probe_available)
                    if observation_lease.has_probe else not self._instance.exclusive_internal_storage_available
                )
                borrowed_probe = None
                if (reuse_idle and rotate_scratch and observation_lease is None
                        and (rotate_capture or idle or not observations)
                        and not self._instance.exclusive_internal_storage_available):
                    borrowed_probe = self._instance._observation_arena.available_probe(
                        allow_first_use=self._start_idle_probe or borrow_choice,
                        allow_unpacked=self._allow_unpacked_probe,
                    )
                skip_workspace = skip_workspace or local_probe or borrowed_probe is not None
                if skip_workspace:
                    submission_instance = self._instance
                elif qualified_instance is self._instance:
                    workspace_lane_index, submission_instance = (
                        self._workspace_pool.acquire(workspace_lane)
                    )
                else:
                    # Qualified materialization excludes Graph-owned mutable
                    # storage, so the ordinary lane pool would also return its
                    # primary instance. Preserve that exact lane contract.
                    if workspace_lane not in (None, 0):
                        raise TaichiRuntimeError(
                            "Qualified fusion variants require workspace_lane 0"
                        )
                    workspace_lane_index = 0
                    submission_instance = qualified_instance
                if not skip_workspace:
                    internal_storage_lease = submission_instance.acquire_exclusive_internal_storage()
                temporary_lease = submission_instance.acquire_temporary_lease()
                if idle:
                    submission_instance._observation_arena.require_attached_readback()
                elif observations and not early_slot:
                    observation_lease = submission_instance.acquire_observation_lease(latest=latest)
                telemetry_lease = (
                    submission_instance.acquire_structured_telemetry_lease(telemetry)
                    if telemetry_enabled
                    else None
                )
                temporary_bindings = (
                    temporary_lease.bindings if temporary_lease is not None else None
                )
                runtime._active_graph_submissions = submission_state + 1
                try:
                    submission_instance.bind_temporary_buffers(temporary_bindings)
                    submission_instance.bind_observation_buffers(
                        observation_lease.bindings
                        if observation_lease is not None
                        else _SKIP_OBSERVATION
                    )
                    # Native-only Graphs may never have compiled a kernel.
                    # Finish cold root/AOT storage transitions before the
                    # transaction takes its SNode lifecycle read guard:
                    # finalization needs the corresponding exclusive guard.
                    if runtime._materialize_dirty or runtime._pending_aot_snode_trees:
                        with runtime._kernel_compilation_lock:
                            runtime.materialize()
                    # Cold native binding may import storage and acquire SNode
                    # lifecycle locks. Finish it before the submission transaction
                    # holds those locks; preparation must not launch application work.
                    prepared = self._spec.prepare_invocation(
                        runtime_args,
                        temporary_bindings,
                        submission_instance._fixed_runtime_args,
                        entrypoint="Graph.submit",
                        binding_version=binding_version,
                        raw_names_checked=check_names,
                    )
                    if borrowed_probe is not None or local_probe:
                        declarations = self._choice_probes if choice_capture else self._rotating_probes
                        if borrowed_probe is not None:
                            prepared = _with_probe_frame(prepared, borrowed_probe, declarations, capture=False)
                        else:
                            prepared = _with_probe_frame(
                                prepared, observation_lease.claim_local_probe(), declarations, capture=True
                            )
                    elif (
                        observation_lease is not None
                        and workspace_lane is None
                        and not telemetry_enabled
                        and isinstance(submission_instance._executable, _GraphExecutable)
                        and submission_instance._executable._probe_region is not None
                    ):
                        prepared = replace(prepared, probe_slot=observation_lease.probe_slot)
                    if self._spec.publication_guard is not None and not telemetry_enabled:
                        prepared = replace(
                            prepared, reuse_publications=self._spec.publication_guard.admits(prepared.arguments)
                        )
                    if telemetry_lease is not None:
                        submission_instance._structured_telemetry_arena.prepare_snapshots(
                            telemetry_lease.recorder._storage, prepared.arguments
                        )
                    queue_before = (
                        _queue_submission_snapshot() if telemetry_enabled else None
                    )
                    host_submit_start_ns = time.perf_counter_ns()
                    transaction = runtime.prog._begin_runtime_submission_transaction(
                        timestamp_telemetry
                    )
                    runtime.prog._record_runtime_graph_submission()
                    if latest and observation_lease is not None:
                        observation_lease.before_launch()
                    telemetry_recorder = (
                        telemetry_lease.recorder
                        if telemetry_lease is not None
                        else None
                    )
                    if self._contains_structured_control_value:
                        if telemetry_recorder is not None:
                            if timestamp_telemetry:
                                telemetry_recorder.attach_gpu_timing(transaction)
                        try:
                            submission_instance.run_for_submission(
                                prepared,
                                telemetry_recorder,
                            )
                        finally:
                            if telemetry_recorder is not None and timestamp_telemetry:
                                telemetry_recorder.detach_gpu_timing()
                        self._latest_control_flow_was_async = True
                    elif timestamp_telemetry:
                        submission_instance.run_with_gpu_timing(prepared, transaction)
                    else:
                        submission_instance.run(prepared)
                    # Raw dictionaries also create native binding packets. Keep
                    # them through completion, just as immutable BindingVersions
                    # are retained, so their destruction cannot wait in submit().
                    submission_owners = prepared.submission_owners
                    if prepared.native_actions is not None:
                        submission_owners = (*submission_owners, prepared.native_actions)
                    # CGraph/kernel paths publish work themselves. Native plans
                    # use Program methods outside that launch path, so publish
                    # once for the whole native portion without changing run().
                    if self._contains_native_nodes_value:
                        transaction._mark_submission()
                    if telemetry_recorder is not None:
                        telemetry_recorder.capture_bounded(
                            prepared.arguments, public_args=runtime_args
                        )
                    observation_lease_taken = observation_lease is not None
                    if observation_lease_taken:
                        observation_lease.enqueue_tail_readback()
                    completion = (
                        transaction._finish_blocking()
                        if wait_mode == "blocking"
                        else transaction._finish()
                    )
                    if borrowed_probe is not None:
                        if completion.has_backend_work:
                            borrowed_probe["probe_use"] = completion
                        borrowed_probe["probe_reuses"] = borrowed_probe.get("probe_reuses", 0) + 1
                    submission_statistics = (
                        transaction._submission_statistics()
                        if telemetry_enabled
                        else None
                    )
                    if telemetry == "summary":
                        # The public Graph invocation is exact without backend
                        # instrumentation. Per-kind backend counters require
                        # the timestamp transaction's scoped native recorder;
                        # keep their zero placeholders explicitly inexact
                        # instead of sampling process-global counters that may
                        # include concurrent Graphs.
                        submission_statistics = dict(submission_statistics)
                        submission_statistics["graph_submissions"] = 1
                        submission_statistics["_exact"] = False
                    host_submit_ns = time.perf_counter_ns() - host_submit_start_ns
                    queue_after = (
                        _queue_submission_snapshot() if telemetry_enabled else None
                    )
                    if temporary_lease is not None:
                        temporary_lease.attach(completion)
                        temporary_lease = None
                    if observation_lease is not None:
                        observation_state = observation_lease.attach(completion, capture_version=capture_version)
                        observation_lease = None
                    if telemetry_lease is not None:
                        telemetry_state = telemetry_lease.attach(
                            completion,
                            _queue_submission_delta(queue_before, queue_after),
                            host_submit_ns,
                            submission_statistics,
                        )
                        telemetry_lease = None
                    if internal_storage_lease is not None:
                        internal_storage_lease.attach(completion)
                        internal_storage_lease = None
                    if display:
                        self._latest_samples.publish(
                            observation_state, completion, workspace_lane_index, idle=display_idle, shared=shared
                        )
                        if not shared:
                            observation_state = None
                    self._latest_instance = submission_instance
                    if control_serial is not None:
                        control_sample = policy.published(
                            control_serial, observation_lease_taken, time.perf_counter_ns()
                        )
                finally:
                    submission_instance.clear_observation_buffers()
                    submission_instance.clear_temporary_buffers()
                    runtime._active_graph_submissions -= 1

                if (
                    self._contains_native_nodes_value or submission_owners
                ) and completion.has_backend_work:
                    runtime.retain_runtime_submission_owner(
                        completion, (self, *submission_owners)
                    )
                    runtime_owner_retained = True
        except BaseException:
            if control_serial is not None:
                policy.interrupt()
            # A retained Python traceback otherwise keeps the native batch
            # open while lease cancellation or caller teardown tries to wait.
            # Close explicitly: inner traceback frames can also retain it.
            # Older shims keep their destructor-based cleanup behavior.
            if transaction is not None:
                abort = getattr(transaction, "_abort", None)
                if abort is not None:
                    abort()
            transaction = None
            if observation_lease is not None:
                observation_lease.cancel()
            if telemetry_lease is not None:
                telemetry_lease.cancel()
            if temporary_lease is not None:
                temporary_lease.cancel()
            if internal_storage_lease is not None:
                internal_storage_lease.cancel()
            if admission is not None:
                admission._cancel()
            raise
        if admission is not None:
            admission._attach(completion)
        if self._has_native_execution_observers:
            completion_observations = self._spec.begin_native_submission_observations(
                completion
            )
        ticket = SubmissionTicket(
            completion,
            runtime,
            admission,
            observation=observation_state,
            telemetry=telemetry_state,
            workspace_lane=workspace_lane_index,
            submission_owners=submission_owners,
            completion_observations=completion_observations,
            runtime_owner_retained=runtime_owner_retained,
            graph_token=self._terminal_observation_token,
        )
        ticket._control_sample = control_sample
        return ticket

    def submit_batch(self, batch, *, telemetry=False):
        """Submit one certified two-invocation workload as one transaction.

        The serial baseline replays both binding frames on the default stream
        and one private workspace.  A materialized CUDA concurrency recipe
        replays the complete Graph once on each private lane, then joins both
        streams back to the default stream before publishing one completion.
        """

        telemetry = _normalize_submission_telemetry_mode(
            telemetry, "Graph.submit_batch()"
        )
        telemetry_enabled = telemetry is not False
        timestamp_telemetry = telemetry == "timestamps"
        if not isinstance(batch, GraphInvocationBatch) or batch._graph is not self:
            raise TaichiRuntimeError(
                "Graph.submit_batch() requires this Graph's GraphInvocationBatch"
            )
        runtime = impl.pytaichi
        internal_storage_leases = []
        telemetry_lease = None
        telemetry_state = None
        transaction = None
        submission_owners = ()
        runtime_owner_retained = False
        completion = None
        instances = ()
        lane_indices = ()
        try:
            with self._lifecycle_lock:
                self._check_runtime_valid()
                if runtime is not impl.pytaichi or batch.runtime_generation != int(
                    impl.runtime_generation()
                ):
                    raise TaichiRuntimeError(
                        "GraphInvocationBatch was published before ti.reset() "
                        "or a runtime reinitialization"
                    )
                if not _workspace_concurrency_spec_eligible(
                    self._spec, self._execution_arch
                ):
                    raise TaichiRuntimeError(
                        "Graph.submit_batch() requires an eligible CUDA JIT Graph"
                    )
                submission_state = runtime._active_graph_submissions
                if submission_state < 0:
                    raise TaichiRuntimeError(
                        "Graph batch submission cannot start while another Python "
                        "thread is entering automatic differentiation"
                    )
                if (
                    runtime.target_tape is not None
                    or runtime.fwd_mode_manager is not None
                ):
                    raise TaichiRuntimeError(
                        "Graph batch submission is primal-only and cannot execute "
                        "inside automatic differentiation"
                    )
                if self._cuda_concurrent_workspace_pair:
                    instances = self._workspace_pool.materialize_pair()
                    lane_indices = (0, 1)
                else:
                    instances = (self._instance, self._instance)
                    lane_indices = (0, 0)
                # Both published frames are immutable and fast-qualified.
                # Reject a conflict in the second before launching the first.
                if _torch_saved._live:
                    for version in batch.versions:
                        self._spec._check_saved_writes(version.execution_arguments)
                for instance in dict.fromkeys(instances):
                    lease = instance.acquire_exclusive_internal_storage()
                    if lease is not None:
                        internal_storage_leases.append(lease)
                telemetry_lease = (
                    instances[0].acquire_structured_telemetry_lease(telemetry)
                    if telemetry_enabled
                    else None
                )
                runtime._active_graph_submissions = submission_state + 1
                try:
                    queue_before = (
                        _queue_submission_snapshot() if telemetry_enabled else None
                    )
                    host_submit_start_ns = time.perf_counter_ns()
                    transaction = runtime.prog._begin_runtime_submission_transaction(
                        timestamp_telemetry,
                        self._cuda_concurrent_workspace_pair,
                    )
                    owners = []
                    for instance, version in zip(instances, batch.versions):
                        runtime.prog._record_runtime_graph_submission()
                        prepared = self._spec.prepare_invocation(
                            version.arguments,
                            None,
                            None,
                            entrypoint="Graph.submit_batch",
                            binding_version=version,
                        )
                        if self._cuda_concurrent_workspace_pair:
                            instance.run_cuda_concurrent_batch(prepared)
                        else:
                            instance.run(prepared)
                        owners.extend(prepared.submission_owners)
                    completion = transaction._finish()
                    submission_statistics = (
                        transaction._submission_statistics()
                        if telemetry_enabled
                        else None
                    )
                    transaction = None
                    if telemetry == "summary":
                        submission_statistics = dict(submission_statistics)
                        submission_statistics["graph_submissions"] = 2
                        submission_statistics["_exact"] = bool(
                            self._cuda_concurrent_workspace_pair
                        )
                    host_submit_ns = time.perf_counter_ns() - host_submit_start_ns
                    queue_after = (
                        _queue_submission_snapshot() if telemetry_enabled else None
                    )
                    if telemetry_lease is not None:
                        telemetry_state = telemetry_lease.attach(
                            completion,
                            _queue_submission_delta(queue_before, queue_after),
                            host_submit_ns,
                            submission_statistics,
                        )
                        telemetry_lease = None
                    for lease in internal_storage_leases:
                        lease.attach(completion)
                    internal_storage_leases.clear()
                    submission_owners = tuple(owners)
                    self._latest_instance = instances[-1]
                finally:
                    runtime._active_graph_submissions -= 1

                if submission_owners and completion.has_backend_work:
                    runtime.retain_runtime_submission_owner(
                        completion, (self, *submission_owners)
                    )
                    runtime_owner_retained = True
        except BaseException:
            if transaction is not None:
                del transaction
            if telemetry_lease is not None:
                telemetry_lease.cancel()
            for lease in internal_storage_leases:
                lease.cancel()
            raise
        return SubmissionTicket(
            completion,
            runtime,
            telemetry=telemetry_state,
            workspace_lane=lane_indices[0],
            workspace_lanes=lane_indices,
            submission_owners=submission_owners,
            runtime_owner_retained=runtime_owner_retained,
            graph_token=self._terminal_observation_token,
        )

    def prepare_telemetry(self, mode, *, slots=1):
        """Move opt-in telemetry allocation and JIT setup off the first sample.

        This method never executes the Graph or reads user resources. It
        prepares ``slots`` telemetry records for every currently materialized
        workspace lane. Timestamp mode also performs one empty instrumented
        runtime transaction so backend event/query initialization occurs at
        this explicit boundary rather than inside the first measured submit.
        """

        mode = _normalize_submission_telemetry_mode(mode, "Graph.prepare_telemetry()")
        if mode is False:
            return self
        with self._lifecycle_lock:
            self._check_runtime_valid()
            for instance in self._workspace_pool.instances:
                instance.prepare_structured_telemetry(slots)

            if (
                mode == "timestamps"
                and "timestamps" not in self._prepared_telemetry_modes
            ):
                transaction = (
                    impl.get_runtime().prog._begin_runtime_submission_transaction(True)
                )
                for node in self._instance._structured_telemetry_nodes:
                    transaction._begin_gpu_region_timing(node.region_path)
                    transaction._end_gpu_region_timing(node.region_path)
                completion = transaction._finish()
                completion.wait()
                self._prepared_telemetry_modes.add("timestamps")
            self._prepared_telemetry_modes.add("summary")
        return self

    def _workspace_pool_for_current_runtime(self):
        key = self._spec.instance_key()
        pool = self._instances.get(key)
        if pool is None:
            pool = _GraphWorkspaceLanePool(
                self._spec,
                key,
                self._workspace_lane_capacity,
                self._workspace_saturation,
            )
            self._instances[key] = pool
        return pool

    def _prewarm(self):
        with self._lifecycle_lock:
            self._check_runtime_valid()
            self._instance.prewarm()
        return self

    def _check_runtime_valid(self):
        if not self._runtime_valid:
            raise TaichiRuntimeError(
                "This graph is closed or was compiled before ti.reset() or a runtime "
                "reinitialization. Please rebuild the graph after ti.init()."
            )
        self._spec.validate_lifetime_leases()
        if self._stale_snode_tree_dependencies:
            dependencies = ", ".join(
                f"id={tree_id} generation={generation}"
                for tree_id, generation in sorted(self._stale_snode_tree_dependencies)
            )
            raise TaichiRuntimeError(
                "This graph references a destroyed SNodeTree "
                f"({dependencies}); rebuild the Graph."
            )

    def _retire_snode_tree(self, dependency):
        dependency = tuple(dependency)
        with self._lifecycle_lock:
            if (
                self._spec is None
                or dependency not in self._spec.snode_tree_dependencies
            ):
                return False
            if dependency in self._stale_snode_tree_dependencies:
                return True
            self._stale_snode_tree_dependencies.add(dependency)
            for pool in self._instances.values():
                pool.invalidate_runtime(preserve_executables=True)
            if self._qualified_fusion_selector is not None:
                self._qualified_fusion_selector.invalidate_runtime(
                    preserve_executables=True
                )
            self._spec.invalidate_runtime(preserve_executables=True)
            return True

    def _cancel_snode_tree_retirement(self, dependency):
        with self._lifecycle_lock:
            self._stale_snode_tree_dependencies.discard(tuple(dependency))

    def close(self):
        """Retire this executable and its owned resources; safe to call twice.

        Backend retirement waits for this executable's retained work when
        necessary. Caller-owned arrays/textures and frozen definitions remain
        owned by their callers. No close-time work is added to normal replay.
        """
        self._invalidate_runtime()

    def _invalidate_runtime(self):
        with self._lifecycle_lock:
            self._runtime_valid = False
            self._run_impl = None
            if self._latest_samples is not None:
                for *_, state in self._latest_samples.pending:
                    state.drop_display(retiring=True)
            for pool in self._instances.values():
                pool.invalidate_runtime()
            if self._qualified_fusion_selector is not None:
                self._qualified_fusion_selector.invalidate_runtime()
            if self._spec is not None:
                self._spec.invalidate_runtime()
            self._instance = None
            self._latest_instance = None
            self._latest_samples = None
            self._instances.clear()
            self._qualified_fusion_selector = None
            # Definition nodes currently own mixed-graph JIT caches and native
            # executables. Release them before Program/backend teardown so
            # backend allocation leases cannot outlive their Device registry.
            self._spec = None
            self._workspace_pool = None

    @property
    def _debug_info(self):
        with self._lifecycle_lock:
            self._check_runtime_valid()
            return self._spec.debug_info

    @property
    def _ir_debug_info(self):
        with self._lifecycle_lock:
            self._check_runtime_valid()
            return self._spec.ir_debug_info

    @property
    def _executable_optimization_space(self):
        with self._lifecycle_lock:
            self._check_runtime_valid()
            return self._spec.executable_optimization_space

    @property
    def _qualified_fusion_stats(self):
        with self._lifecycle_lock:
            self._check_runtime_valid()
            if self._qualified_fusion_selector is None:
                return MappingProxyType(
                    {
                        "configured": False,
                        "attempts": 0,
                        "qualified_selections": 0,
                        "baseline_fallbacks": 0,
                        "materializations": 0,
                        "retained_variants": 0,
                        "last_reason": "not_configured",
                        "last_entry_id": None,
                    }
                )
            return self._qualified_fusion_selector.stats

    @property
    def _instance_debug_info(self):
        with self._lifecycle_lock:
            self._check_runtime_valid()
            return self._latest_instance.debug_info

    @property
    def _graph_stats(self):
        with self._lifecycle_lock:
            self._check_runtime_valid()
            return self._latest_instance.debug_graph_stats

    def control_flow_stats(self):
        """Return the last invocation of each definition in the latest run.

        Repeated nested definitions overwrite their prior report. Use
        ``Graph.run(..., trace=True)`` to retain every invocation. Production
        depth-2 native structured execution deliberately does not capture
        these diagnostics.
        """
        with self._lifecycle_lock:
            self._check_runtime_valid()
            if self._latest_control_flow_was_async:
                raise TaichiRuntimeError(
                    "Control-flow reports are unavailable after asynchronous "
                    "submission or production native structured execution. "
                    "Use Graph.run(..., trace=True) for a diagnostic trace, "
                    "or submit with explicit telemetry for ticket-owned "
                    "terminal observations."
                )
            control_nodes = self._spec.structured_control_nodes
            for node in control_nodes:
                materialize = getattr(node, "materialize_pending_report", None)
                if materialize is not None:
                    materialize()
            return tuple(
                node.last_report
                for node in control_nodes
                if node.last_report is not None
            )

    def request_observation(self):
        """Ask for the next available Graph-owned snapshot.

        "requested" skips capture until asked. "exact_and_requested"
        still captures the exact ticket on every step. Requests coalesce
        until a display submission captures a sample. Return True only when arming a new request. A full arena
        leaves it armed. This never launches work or waits for the device.
        """
        with self._lifecycle_lock:
            self._check_runtime_valid()
            if not self._contains_observations_value:
                raise ValueError("request_observation requires a Graph with observations")
            self._instance._observation_arena.require_attached_readback()
            samples = self._latest_samples
            if samples.request_pending:
                return False
            samples.request_pending = True
            return True

    def poll_observations(self):
        """Take the newest completed latest-only sample, or None without waiting.

        Indexes count successful display submissions, including shared,
        idle and capacity-skipped steps. Newer in-flight samples and those
        being copied by a ticket remain eligible until superseded. A poll
        never consumes the ticket's right to read the same packet.
        """
        with self._lifecycle_lock:
            self._check_runtime_valid()
            return self._latest_samples.poll()

    def latest_observation_stats(self):
        """Return lifetime latest-only sample counts and the current backlog."""
        with self._lifecycle_lock:
            self._check_runtime_valid()
            return self._latest_samples.statistics()

    def latest_observations(self):
        """Return the most recent synchronous ``run()`` snapshot."""
        with self._lifecycle_lock:
            self._check_runtime_valid()
            return _copy_observation_result(self._last_observations)

    def execution_stats(self):
        """Return an immutable execution-path and static-Field report.

        Calling this method never changes subsequent Graph execution. In
        particular, production replay remains free of timing attribution and
        per-run diagnostic counters. Use explicit submission telemetry when a
        measured diagnostic execution is required.
        """
        with self._lifecycle_lock:
            if not self._runtime_valid:
                lifecycle_state = "runtime_invalid"
                instance_kind = "unavailable"
                backend_stats = ()
            elif self._stale_snode_tree_dependencies:
                lifecycle_state = "stale_field_dependency"
                instance_kind = self._latest_instance.debug_info["kind"]
                backend_stats = ()
            else:
                lifecycle_state = "ready"
                instance_kind = self._latest_instance.debug_info["kind"]
                backend_stats = self._latest_instance.snapshot_graph_stats
            temporary_arena_stats = (
                self._workspace_pool.temporary_arena_stats
                if lifecycle_state == "ready"
                else {}
            )
            observation_arena_stats = (
                self._workspace_pool.observation_arena_stats
                if lifecycle_state == "ready"
                else {}
            )
            telemetry_arena_stats = (
                self._workspace_pool.structured_telemetry_arena_stats
                if lifecycle_state == "ready"
                else {}
            )
            internal_storage_stats = (
                self._workspace_pool.internal_storage_stats
                if lifecycle_state == "ready"
                else {}
            )
            observation_staging_bytes = 0
            if lifecycle_state == "ready" and (
                self._contains_structured_control_value
                or self._contains_observations_value
            ):
                observation_staging_bytes = int(
                    impl.get_runtime().prog._graph_observation_staging_stats()[
                        "persistent_bytes"
                    ]
                )
                observation_staging_bytes += self._latest_samples.packet_bytes
            provider_memory = (
                self._spec.provider_memory_reports() if self._spec is not None else ()
            )
            from taichi_forge.graph._recipes.runtime_storage import storage_pool_reports

            storage_pools = storage_pool_reports(self._workspace_pool.instances) if lifecycle_state == "ready" else ()
            definition = self._execution_definition
            if lifecycle_state == "ready" and instance_kind == "observation_replay":
                definition = self._latest_instance._backend_executable.execution_definition(definition)
            elif lifecycle_state == "ready" and self._latest_instance._executable is not None:
                executable = self._latest_instance._executable
                regions = executable.last_regions
                # Only attribute a semantic container if a single executed
                # region covered the whole payload, including parent work.
                single = (len(regions) == 1 and isinstance(regions[0], _CudaWhileSubmissionRegion)
                          and regions[0].last_combined)
                if executable.last_snapshot_skipped or self._control_policy is not None or single:
                    nodes = list(definition["nodes"])
                    for i, node in enumerate(nodes):
                        if node["kind"] == "observation" and executable.last_snapshot_skipped:
                            nodes[i] = dict(node, skipped=True)
                        elif single and node["kind"] in ("while", "structured_sequence"):
                            nodes[i] = dict(node, control_path=regions[0].control_path())
                        elif node["kind"] == "while" and self._control_policy is not None:
                            for region in regions:
                                if isinstance(region, _CudaWhileSubmissionRegion):
                                    nodes[i] = dict(node, control_path=region.control_path())
                                    break
                    definition = dict(definition, nodes=tuple(nodes))
            return _execution_report(
                definition,
                self._execution_arch,
                lifecycle_state,
                instance_kind,
                backend_stats,
                observation_staging_bytes=observation_staging_bytes,
                temporary_memory_plan=self._execution_definition[
                    "temporary_memory_plan"
                ],
                temporary_arena_stats=temporary_arena_stats,
                observation_arena_stats=observation_arena_stats,
                telemetry_arena_stats=telemetry_arena_stats,
                internal_storage_stats=internal_storage_stats,
                provider_memory=provider_memory,
                storage_pools=storage_pools,
                submitted_device_control=(
                    self._latest_control_flow_was_async and self._execution_arch in ("cuda", "vulkan")
                ),
            )

    @property
    def _compiled_graph(self):
        with self._lifecycle_lock:
            self._check_runtime_valid()
            return self._spec.compiled_graph()

    @property
    def _contains_native_nodes(self):
        return self._contains_native_nodes_value

__all__ = [
    "GraphBuilder",
    "Graph",
    "GraphDefinition",
    "GraphBindingSet",
    "GraphInvocationBatch",
    "SubmissionTicket",
    "SubmissionPacer",
    "NativeActionManifest",
    "VulkanBufferCommand",
    "VulkanBufferCommandRecording",
    "GraphObservationSnapshot",
    "GraphExecutionCounters",
    "GraphReplayAttribution",
    "GraphExecutionSegmentReport",
    "GraphExecutionReport",
    "BoundedDispatchCapabilities",
    "GraphOwnedNdarray",
    "ArrayExtent",
    "BoundedDispatchHandle",
    "HostBoundedDispatchHandle",
    "BoundedDispatchSnapshot",
    "OrderedSegmentDispatchSnapshot",
    "OrderedSegmentedDispatchSnapshot",
    "GraphWhileReport",
    "GraphBranchReport",
    "GraphControlFlowInvocation",
    "GraphControlFlowTrace",
    "GraphSubmissionRegionTelemetry",
    "GraphSubmissionQueueTelemetry",
    "GraphSubmissionExecutionTelemetry",
    "GraphPipelineBoundedDispatchReport",
    "GraphPipelineStageReport",
    "GraphPipelineReport",
    "GraphSubmissionTelemetry",
    "bounded_dispatch_capabilities",
    "dynamic_work_capabilities",
    "segmented_dispatch_begin",
    "segmented_dispatch_end",
    "segmented_dispatch_index",
    "segmented_dispatch_count",
    "structured_control_capabilities",
    "Arg",
    "ArgKind",
]
