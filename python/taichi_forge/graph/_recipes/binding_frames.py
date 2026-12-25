"""Whole-Graph immutable argument-image and executable-reuse recipes."""

from dataclasses import replace

from taichi_forge.graph._recipes.families import (
    GraphRuntimeFragmentProvider,
    _fragment,
    runtime_family_provider_descriptor,
)
from taichi_forge.graph._recipes.fragments import GraphFragmentTask


def _cuda_frame_rejections(spec, backend):
    from taichi_forge._lib import core
    from taichi_forge.graph._graph import _CompiledCGraphNode, _CompiledNativeGraphNode
    from taichi_forge.lang import impl

    if backend != "cuda" or impl.current_cfg().arch != core.Arch.cuda:
        return ("backend_not_cuda",)
    reasons = []
    if spec._acceleration_structure_binding_requirements:
        reasons.append("acceleration_structure_bindings_not_supported")
    native = getattr(core, "_CudaGraphBindingExecutor", None)
    if native is None or not native.available():
        return (*reasons, "native_binding_executor_unavailable")
    retained_events = getattr(native, "retains_completion_events_until_close", None)
    if retained_events is None or not retained_events():
        reasons.append("retained_completion_events_unavailable")
    if spec._texture_binding_requirements:
        supports_textures = getattr(native, "supports_sampled_texture_bindings", None)
        if supports_textures is None or not supports_textures():
            reasons.append("sampled_texture_bindings_unavailable")
        if any(
            arg.tag not in (core.ArgKind.TEXTURE, core.ArgKind.TEXTURE_COLLECTION)
            for arg in spec._texture_binding_requirements
        ):
            reasons.append("storage_texture_bindings_not_supported")
    config = impl.current_cfg()
    if config.debug or config.kernel_profiler:
        reasons.append("debug_or_kernel_profiler_enabled")
    if spec.snode_tree_dependency_info:
        reasons.append("snode_bindings_not_supported")
    if any(
        isinstance(item, _CompiledNativeGraphNode)
        and not getattr(getattr(item.executable, "_recording", None), "_graph_binding_frame_capture_safe", False)
        for item in spec.nodes
    ):
        reasons.append("native_command_not_capture_safe")
    if len(spec.nodes) != 1:
        return (*reasons, "requires_single_compiled_graph")
    node = spec.nodes[0]
    if not isinstance(node, _CompiledCGraphNode):
        return (*reasons, "requires_single_compiled_graph")
    if getattr(node, "source_native_count", 0):
        supports_commands = getattr(native, "supports_capture_commands", None)
        if supports_commands is None or not supports_commands():
            reasons.append("native_command_capture_unavailable")
        # Frozen definitions expose sources; materialized segments expose their
        # actual execution leases. Neither discovery path creates vendor plans.
        sources = tuple(
            getattr(operation[1], "_recording", None)
            for operation in node.recipe_operations
            if operation[0] == "native"
        ) or tuple(
            lease for lease in node.lifetime_leases if getattr(lease, "_graph_binding_frame_capture_safe", False)
        )
        if len(sources) != node.source_native_count or not all(
            getattr(source, "_graph_binding_frame_capture_safe", False) for source in sources
        ):
            reasons.append("native_command_not_capture_safe")
    if not spec.needs_runtime_args:
        reasons.append("no_runtime_bindings")
    if node.temporary_actions:
        reasons.append("temporary_actions_not_supported")
    if node.parallel_dispatch_groups:
        reasons.append("parallel_dispatch_groups_not_supported")
    if any(operation[0] not in ("dispatch", "native") for operation in node.recipe_operations):
        reasons.append("operation_topology_not_supported")
    return tuple(reasons)


def _eligible(spec, backend):
    return not _cuda_frame_rejections(spec, backend)


class _BindingFrameExecutor:
    """Installed once; public binding versions own the immutable native frames."""

    execution_kind = "cuda_prepared_binding_graph"
    physical_submission_mode = "cuda_immutable_argument_frames_exec_reuse"

    @staticmethod
    def _validate_aot_export(spec, backend):
        from taichi_forge.lang.exception import TaichiRuntimeError

        if not _eligible(spec, backend):
            raise TaichiRuntimeError(
                "AOT CUDA binding frames require one qualified fixed buffer/sampled-Texture Graph"
            )
        # The persistent consumer must retain the shared executable, private
        # state and provider plans. An ordinary fixed plan would lose that
        # selected resource and submission contract across bindings.
        return "cuda_immutable_argument_frames"

    def __init__(self, instance):
        from taichi_forge._lib import core
        from taichi_forge.graph._graph import _GraphRunContext
        from taichi_forge.lang import impl

        spec = instance.spec
        if not _eligible(spec, "cuda"):
            raise ValueError(
                "immutable argument frames require one CUDA buffer/sampled-Texture Graph "
                "with qualified fixed-plan commands"
            )
        node = spec.nodes[0]
        recordings = tuple(
            lease for lease in node.lifetime_leases if getattr(lease, "_graph_binding_frame_capture_safe", False)
        )
        retained_owners = {
            id(owner) for recording in recordings for owner in (recording, getattr(recording, "plan", None))
        }
        if any(id(lease) not in retained_owners for lease in spec.runtime_lifetime_leases):
            raise ValueError("immutable frames cannot discharge an unrelated provider lifetime")
        self._provider_validators = tuple(lease.validate_graph_lifetime for lease in spec.runtime_lifetime_leases)
        for validate in self._provider_validators:
            validate()
        self._native = core._CudaGraphBindingExecutor(node.compiled_graph, impl.current_cfg(), impl.get_runtime().prog)
        self._dispatch_count = node.physical_dispatch_count
        self._task_count = sum(len(stage["tasks"]) for stage in spec.pipeline_definition)
        self._raw_context = _GraphRunContext()
        self._spec = spec
        # Pin the concrete matrix, not merely its replaceable Python wrapper.
        # FFT execution resources are pinned by the native frame executor.
        self._provider_owners = tuple(
            lease.matrix.matrix
            for lease in node.lifetime_leases
            if getattr(lease, "_graph_binding_frame_capture_safe", False) and hasattr(lease, "matrix")
        )
        # Only this materialized, single-lane spec uses the retained native
        # executor. Its lifetime pins retire with that executor on close/reset;
        # ordinary Graph specs and caller-owned plans keep their old policy.
        spec.runtime_lifetime_leases = ()

    def prewarm(self):
        return self

    def prepare_binding_version(self, version):
        if not version.fast_path_qualified:
            if not self._spec.native_count or set(version.volatile_reasons).difference(
                ("volatile_lifetime_provider", "volatile_runtime_provider")
            ):
                raise ValueError("immutable argument frames require a publication-qualified Graph binding")
            # This executor only accepts certified fixed-plan commands. Validate
            # their current owners here; native preparation validates shapes,
            # aliasing and allocation lifetime before capturing immutable args.
            for validate in self._provider_validators:
                validate()
            context = self._raw_context
            context.begin(version.execution_arguments)
            try:
                flattened = dict(context.flattened_args())
            finally:
                context.end()
            version = replace(version, flattened_args=flattened)
        frame = self._native.prepare(version.flattened_args)
        return replace(version, execution_frame=frame, fast_path_qualified=True, volatile_reasons=())

    def run_prepared(self, invocation):
        version = invocation.binding_version
        if version is None:
            # A mapping has no immutable publication identity: this is an
            # explicit prepare+run call, not an allegedly upload-free replay.
            context = self._raw_context
            context.begin(invocation.arguments, flattened_args=invocation.flattened_args)
            try:
                frame = self._native.prepare(context.flattened_args())
            finally:
                context.end()
        else:
            frame = version.execution_frame
        self._native.run(frame)

    def invalidate_runtime(self, preserve_executables=False):
        self._native.close()
        self._provider_owners = ()
        self._raw_context = None

    @property
    def snapshot_graph_stats(self):
        from taichi_forge.graph._graph import _empty_backend_stats

        native = self._native.snapshot()
        result = _empty_backend_stats()
        result.update(
            backend="cuda",
            # This names the installed plan, not a counted last launch. No
            # replay counters or timing instrumentation are enabled by reading.
            last_path="cuda_prepared_binding_plan",
            diagnostics_counters_complete=False,
            known_compiled_dispatches=self._dispatch_count,
            known_compiled_tasks=self._task_count,
            known_persistent_argument_bytes=native["argument_bytes"],
            binding_frame_state=native,
        )
        return result

    @property
    def debug_graph_stats(self):
        return self.snapshot_graph_stats


class GraphBindingFrameRecipeProvider(GraphRuntimeFragmentProvider):
    descriptor = runtime_family_provider_descriptor(
        "binding_frames",
        capabilities=(
            "immutable-argument-images",
            "whole-graph-executable-reuse",
            "typed-runtime-fragment",
            "fixed-plan-provider-capture",
            "sampled-texture-resource-retention",
            "vulkan-secondary-image-recording",
            "vulkan-readonly-tlas-recording",
            "vulkan-fixed-dense-root-retention",
            "vulkan-ordered-graphics-boundaries",
            "vulkan-ordered-compute-boundaries",
            "vulkan-complete-recipe-publication",
            "vulkan-complete-graphics-queue-recording",
            "vulkan-independent-graphics-fork-join",
            "vulkan-prepared-native-command-factories",
        ),
        domain_version="immutable-binding-frame-domain-v14",
        semantic_fingerprint="cuda-vulkan-composed-native-command-factories-v14",
    )

    def explain_discovery(self, definition):
        if definition.backend != "cuda":
            return None
        reasons = _cuda_frame_rejections(definition._runtime_spec, definition.backend)
        return {
            "scope": "cuda_immutable_argument_frames",
            "eligible": not reasons,
            "reasons": reasons,
            "limitation": (
                "This is immutable-frame recipe admission, not whole-backend CUDA capture availability. "
                "The baseline can still replay eligible kernel segments around ordered native commands."
            ),
        }

    def fragments(self, definition):
        spec = definition._runtime_spec
        vulkan = definition.backend == "vulkan"
        boundaries = ()
        if vulkan:
            from taichi_forge.graph._recipes.vulkan_binding_frames import eligible, prepared_boundaries

            # Some existing providers own their whole-Graph submission recipe.
            # Preserve that identity without knowing any hardware family here.
            if any(
                getattr(
                    getattr(getattr(node, "executable", None), "_recording", None),
                    "_owns_vulkan_binding_frame_recipe",
                    False,
                )
                for node in spec.nodes
            ) or not eligible(spec, definition.backend):
                return ()
            boundaries = prepared_boundaries(spec)
        elif not _eligible(spec, definition.backend):
            return ()
        native = bool(spec.native_count)
        graphics_only = all(node.recordable_action.backend_command_recording.queue == "graphics" for node in boundaries)
        fragments = (
            _fragment(
                definition,
                family="binding_frames",
                source_key="whole-graph-bindings",
                choice_id="immutable-argument-images",
                coverage=tuple(region.region_id for region in (definition.regions if vulkan else definition.sources)),
                tasks=(
                    GraphFragmentTask.create(
                        "whole-graph-bindings:execute",
                        ("vulkan_complete_graph_binding_reuse" if vulkan else "cuda_complete_graph_binding_reuse"),
                        effects=spec.pre_optimization_ir_root.effects,
                        bindings=spec.pre_optimization_ir_root.bindings,
                        physical={
                            "argument_images": "immutable_per_published_binding",
                            "argument_upload": "preparation_only",
                            "argument_lifetime": "published_binding_and_inflight_work",
                            "workspace_lanes": 1,
                            **(
                                {
                                    "publication": "complete_recipe_boundary",
                                    "submission": (
                                        (
                                            "secondary_compute_segments_with_ordered_graphics"
                                            if graphics_only
                                            else "secondary_compute_segments_with_ordered_native"
                                        )
                                        if boundaries
                                        else "embedded_secondary_commands"
                                    ),
                                    **(
                                        {
                                            "ordered_boundaries": tuple(
                                                {
                                                    "node_index": spec.nodes.index(node),
                                                    **node.recordable_action.backend_command_recording.to_dict(),
                                                }
                                                for node in boundaries
                                            ),
                                            (
                                                "graphics_parameters" if graphics_only else "native_parameters"
                                            ): "prepared_per_binding",
                                            (
                                                "graphics_commands" if graphics_only else "native_commands"
                                            ): "original_recording_replay_mode",
                                        }
                                        if boundaries
                                        else {}
                                    ),
                                    "image_layouts": "closed_cycle_with_entry_repair_after_layout_change",
                                    "binding_transition": "select_immutable_secondary",
                                    "snode_dependencies": "fixed_dense_roots_retained_until_parent_command_retirement",
                                    "snode_invalidation": "tree_destroy_retires_dependent_frames",
                                }
                                if vulkan
                                else {
                                    "queue": "default",
                                    "executable_count": 1,
                                    "binding_transition": "whole_executable_update",
                                    "completion_events": "reuse_observed_peak_until_executor_close",
                                }
                            ),
                            **(
                                {
                                    "provider_parameters": (
                                        "prepared_per_binding_with_ordered_boundaries"
                                        if boundaries
                                        else "captured_per_binding_fixed_plan"
                                    )
                                }
                                if native
                                else {}
                            ),
                        },
                    ),
                ),
                provider_descriptor=self.descriptor,
                executor_kind=("vulkan_immutable_argument_frames" if vulkan else "cuda_immutable_argument_frames"),
            ),
        )
        if vulkan:
            from taichi_forge.graph._recipes.vulkan_binding_frames import (
                graphics_queue_eligible,
            )

            if graphics_queue_eligible(spec):
                fragments += (
                    _fragment(
                        definition,
                        family="binding_frames",
                        source_key="whole-graph-bindings",
                        choice_id="graphics-queue-argument-images",
                        coverage=tuple(region.region_id for region in definition.regions),
                        tasks=(
                            GraphFragmentTask.create(
                                "whole-graph-bindings:execute",
                                "vulkan_complete_graphics_queue_binding_reuse",
                                effects=spec.pre_optimization_ir_root.effects,
                                bindings=spec.pre_optimization_ir_root.bindings,
                                physical={
                                    "queue": "graphics_compute_capable",
                                    "submission": "single_primary_complete_graph",
                                    "argument_images": "immutable_per_published_binding",
                                    "argument_upload": "preparation_only",
                                    "graphics_parameters": "existing_prepared_packet",
                                    "image_layouts": "closed_cycle_with_entry_repair_after_layout_change",
                                    "dependencies": "ordered_compute_graphics_memory_and_image_barriers",
                                    "pipeline_invalidation": "owner_close_retires_dependent_frames",
                                    "workspace_lanes": 1,
                                },
                            ),
                        ),
                        provider_descriptor=self.descriptor,
                        executor_kind="vulkan_graphics_queue_immutable_argument_frames",
                    ),
                )
                from taichi_forge.graph._recipes.vulkan_binding_frames import (
                    independent_graphics_eligible,
                )

                if independent_graphics_eligible(spec):
                    fragments += (
                        _fragment(
                            definition,
                            family="binding_frames",
                            source_key="whole-graph-bindings",
                            choice_id="independent-graphics-argument-images",
                            coverage=tuple(region.region_id for region in definition.regions),
                            tasks=(
                                GraphFragmentTask.create(
                                    "whole-graph-bindings:execute",
                                    "vulkan_complete_graphics_fork_join_binding_reuse",
                                    effects=spec.pre_optimization_ir_root.effects,
                                    bindings=spec.pre_optimization_ir_root.bindings,
                                    physical={
                                        "queues": ("compute", "graphics"),
                                        "submission": "compute_prefix_parallel_graphics_then_joined_consumer",
                                        "argument_images": "immutable_per_published_binding",
                                        "alias_proof": "bound_allocations_and_dense_roots_checked_at_preparation",
                                        "graphics_parameters": "existing_prepared_packet",
                                        "image_layouts": "shader_read_cycle_across_graphics_and_consumer",
                                        "completion": "consumer_compute_tail_covers_both_branches",
                                        "workspace_lanes": 1,
                                    },
                                ),
                            ),
                            provider_descriptor=self.descriptor,
                            executor_kind="vulkan_graphics_fork_join_immutable_argument_frames",
                        ),
                    )
        return fragments

    def matches_execution_contract(self, recipe, *, queue):
        """Own the mapping from public requirements to private physical choices."""
        from taichi_forge.graph._recipes.families import GraphFamilySelection

        if len(recipe.fragments) != 1:
            return False
        fragment = recipe.fragments[0]
        if fragment.provider_namespace != self.descriptor.namespace:
            return False
        selection = GraphFamilySelection.from_fragment(fragment)
        expected = {
            "preserve": "immutable-argument-images",
            "graphics": "graphics-queue-argument-images",
        }[queue]
        return selection.source_key == "whole-graph-bindings" and selection.choice_id == expected

    def contribute_runtime(self, assembly, selection):
        if selection.source_key != "whole-graph-bindings":
            raise ValueError("unknown whole-Graph immutable binding selection")
        if selection.choice_id == "independent-graphics-argument-images" and assembly.definition.backend == "vulkan":
            from taichi_forge.graph._recipes.vulkan_binding_frames import (
                VulkanIndependentGraphicsBindingExecutor,
            )

            assembly.select_binding_executor(VulkanIndependentGraphicsBindingExecutor)
            return
        if selection.choice_id == "graphics-queue-argument-images" and assembly.definition.backend == "vulkan":
            from taichi_forge.graph._recipes.vulkan_binding_frames import (
                VulkanGraphicsQueueBindingExecutor,
            )

            assembly.select_binding_executor(VulkanGraphicsQueueBindingExecutor)
            return
        if selection.choice_id != "immutable-argument-images":
            raise ValueError("unknown whole-Graph immutable binding selection")
        if assembly.definition.backend == "vulkan":
            from taichi_forge.graph._recipes.vulkan_binding_frames import VulkanBindingFrameExecutor

            assembly.select_binding_executor(VulkanBindingFrameExecutor)
        else:
            assembly.select_binding_executor(_BindingFrameExecutor)

    def describe(self, definition, fragment_key):
        if definition.backend == "vulkan":
            if str(fragment_key).endswith(":independent-graphics-argument-images"):
                return {
                    **super().describe(definition, fragment_key),
                    "display_name": "Whole-Graph independent graphics fork/join",
                    "changes": (
                        "run a disjoint compute prefix and one graphics pass on separate queues",
                        "join both branches before the compute consumer; keep a complete completion token",
                        "reuse immutable commands and bindings without replay-time alias checks",
                    ),
                    "limitations": (
                        "one graphics pass between buffer-only compute prefix and compute consumer",
                        "binding publication rejects actual allocation aliases, even with distinct argument names",
                        "no host-readback, external synchronization domain, image/AS prefix or general DAG scheduling",
                        "extra submissions can outweigh overlap on small workloads; compare the full window",
                    ),
                }
            if "graphics-queue-argument-images" in str(fragment_key):
                return {
                    **super().describe(definition, fragment_key),
                    "display_name": "Whole-Graph compute and graphics queue recording",
                    "changes": (
                        "record kernels and prepared graphics packets into one immutable primary command buffer",
                        "replace internal queue handoffs with explicit device memory and image dependencies",
                        "prepare bindings once; retain resources until the last complete frame finishes",
                    ),
                    "limitations": (
                        "flat fixed-binding Graph on a compute-capable Vulkan graphics queue",
                        "original operation order is preserved; no asynchronous graphics/compute overlap is promised",
                        "raw mapping calls include preparation; publish a Graph binding to amortize setup",
                        "pipeline close retires dependent frames; recreate them before reuse",
                        "ordinary runtime queue selection is unchanged; compare complete workload cost before choosing",
                    ),
                }
            return {
                **super().describe(definition, fragment_key),
                "display_name": "Whole-Graph immutable Vulkan binding frames",
                "changes": (
                    "prepare arguments, descriptors and secondary commands at binding publication",
                    "retain buffer/image/TLAS, BLAS and fixed dense roots until frame and parent command retirement",
                    "record a closed image-layout cycle; repair entry layouts only after layout changes",
                    "split reusable compute segments at qualified prepared graphics actions; keep their original queues and replay modes",
                ),
                "limitations": (
                    "flat Vulkan kernel/native Graph, one workspace lane; only fixed dense SNode trees and no external synchronization domains",
                    "TLAS bindings are read-only; AS builds/refits use their existing ordered commands outside the frame",
                    "managed 2D storage mip views; simultaneous sampled/storage alias in one task is unavailable",
                    "raw mapping calls include argument preparation; use Graph.bind to amortize it",
                    "uploads and intervening graphics operations retain their existing explicit boundaries",
                    "prepared graphics actions are not immutable draw-command replay; no host-readback or explicit-stream actions enter this recipe",
                    "driver-owned command/descriptor memory remains opaque; benefit requires workload measurements",
                ),
            }
        return {
            **super().describe(definition, fragment_key),
            "display_name": "Whole-Graph immutable argument frames",
            "changes": (
                "prepare argument images when bindings are published",
                "reuse one executable across prepared bindings without reuploading arguments",
                "retain argument images and allocation leases until last device use",
                "retain sampled Texture objects in each immutable binding frame",
                "reuse completed event handles up to the observed queue peak until executor close",
            ),
            "limitations": (
                "one CUDA Graph and one workspace lane; only certified fixed-plan FFT/SpMM/matmul commands may join JIT dispatches",
                "no SNode, external synchronization domain or device-controlled topology; capture must contain only kernel nodes",
                "raw mapping calls include argument preparation; use Graph.bind to amortize it",
                "Texture content uploads remain explicit; published frames own sampled resources until retirement",
                "prepared frames trade retained argument memory and setup for binding-switch cost",
                "cached completion handles retain opaque driver storage, not measured ndarray or peak VRAM bytes",
                "wraps baseline or explicitly compatible FFT/SpMM/matmul region strategies; unrelated replacements remain unavailable",
                "benefit and driver-owned memory require workload measurements",
            ),
        }


__all__ = ["GraphBindingFrameRecipeProvider"]
