"""Execution instances, replay state, workspace lanes and retirement."""

import weakref
import numpy as np
from dataclasses import replace
from taichi_forge._lib import core as _ti_core
from taichi_forge.graph._control_flow._control_policy import ControlPolicy, _ObservedControlPolicy, _RotatingChoicePolicy
from taichi_forge.lang import impl
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.graph._ir import DispatchNode
from taichi_forge.graph._control_flow._capabilities import _cuda_structured_control_routes
from taichi_forge.graph._control_flow._control import (
    _BranchArms,
    _CompiledIfGraphNode,
    _CompiledSequentialRegionNode,
    _CompiledSwitchGraphNode,
    _CompiledWhileGraphNode,
    _is_structured_control_node,
    _reset_control_flow_reports,
    _submit_trial_decision,
)
from taichi_forge.graph._construction._dispatch_ir import _new_runtime_graph_builder
from ._observations import _GraphObservationArena, _SKIP_OBSERVATION
from taichi_forge.graph._construction._recording import _plain_snapshot_segment, _record_backend_dispatch, _recording_dispatch_ir_nodes
from taichi_forge.graph._reporting._reports import _empty_backend_stats
from ._runtime_nodes import (
    _CGraphJITExecutable,
    _CompiledCGraphNode,
    _CompiledNativeGraphNode,
    _GraphRunContext,
    _NativeReplayExecutable,
)
from ._snapshot_replay import (
    _CompiledObservationGraphNode,
    _ObservationReplay,
    _OrderedCapture,
    _device_submission_nodes,
    _optional_control_segments,
    _ordered_idle_tail,
    _ordered_submission_nodes,
    _plain_idle_payload,
    _record_snapshot,
    _same_snapshot_binding,
    _snapshot_arguments,
    _snapshot_storage_bindings,
)
from ._storage import (
    GraphOwnedNdarray,
    _GraphExclusiveInternalStorageLease,
    _GraphInternalNdarraySpec,
    _GraphOrderedTemporaryArena,
    _GraphTemporaryArena,
    _graph_internal_storage_bytes,
    _graph_slot_capacity,
    _materialize_graph_internal_bindings,
)
from taichi_forge.graph._reporting._telemetry import _GraphStructuredTelemetryArena, _submission_telemetry_region_nodes


def _with_probe_frame(prepared, slot, declarations, *, capture):
    if "probe" not in slot:
        bindings, _ = _materialize_graph_internal_bindings(declarations)
        flattened = _GraphRunContext()._flatten_runtime_args(bindings)
        slot.update(probe=bindings, probe_frame=flattened,
                    probe_bytes=_graph_internal_storage_bytes(declarations), probe_captures=0)
    # Never mutate the canonical arguments of a published BindingVersion.
    frame = prepared.flattened_args
    return replace(
        prepared,
        arguments={**prepared.arguments, **slot["probe"]},
        flattened_args=None if frame is None else {**frame, **slot["probe_frame"]},
        probe_slot=slot["index"] if capture else None,
    )


class _CudaWhileSubmissionRegion:
    """Materialized straight-line prefix, one WHILE, and suffix in one root."""

    def __init__(self, before, control, after, *, without_snapshot=False):
        self.nodes = (*before, control, *after)
        self.control = control
        self.last_combined = False
        self.last_masked = False
        self.terminal = None
        self.join_conditional = False
        self.without_snapshot = without_snapshot
        self.policy = None
        # Keep retry/capture state separate from the standalone loop: failed
        # preparation of a prefix must not poison a valid fallback body.
        caches = control._native_region_caches
        if without_snapshot not in caches:
            caches[without_snapshot] = control.new_submission_cache()
        self._conditional_cache = caches[without_snapshot]
        self._last_cache = self._conditional_cache
        self._snapshots = []
        body = (control._chunks[1],) if control.max_iterations else ()
        prefix = (*before, control._condition)
        parts = (*prefix, *body, *after)
        builder = _new_runtime_graph_builder(())
        self.runtime_arg_names = frozenset().union(*(
            node.runtime_arg_names if isinstance(node, _CompiledObservationGraphNode)
            else node.recording_runtime_arg_names for node in parts
        ))
        reserved = set(self.runtime_arg_names)
        for node in parts:
            if isinstance(node, _CompiledObservationGraphNode):
                bindings = _record_snapshot(builder, node, reserved, len(self._snapshots))
                self._snapshots.append((node, bindings))
                continue
            dispatches = node.recording_dispatches
            for dispatch, ir_node in zip(dispatches, _recording_dispatch_ir_nodes(node, len(dispatches))):
                _record_backend_dispatch(builder, "cuda", dispatch, ir_node)
        self.compiled_graph = builder.compile()

        # The conditional backend splits physical dispatches. A four-value
        # pack still occupies exactly one command, on either side of WHILE.
        def count(nodes):
            return sum(
                node.physical_dispatch_count if isinstance(node, _CompiledObservationGraphNode)
                else node.dispatch_count for node in nodes
            )

        self.prefix_count = count(prefix)
        self.suffix_count = count(after)

    def _choice_arguments(self, args, prepared, destination):
        # All packs in a joined recording use the same arena slot. Its
        # destination is stable but its first busy replay may switch from
        # canonical scratch to the slot's own fresh outputs.
        version = prepared.binding_version
        if self._capture_frames is None or version is None or version.execution_frame is None:
            return _snapshot_arguments(args, self._snapshots)
        overlay = prepared.probe_slot
        if overlay is None and (
            version.flattened_args is not args or version.execution_arguments is not prepared.arguments
        ):
            return _snapshot_arguments(args, self._snapshots)

        # The submission lock serializes changes. Retain at most one
        # version's frames, shared by both schedules. A retired binding
        # must also release its argument owners without another submit.
        frames = self._capture_frames.get(version)
        if frames is not None:
            previous = frames.get(destination)
            if previous is not None and previous[0] == overlay:
                return previous[1]
        values = _snapshot_arguments(args, self._snapshots)
        prepare = getattr(self.compiled_graph, "_prepare_cuda_loop_arguments", None)
        frame = prepare(values) if prepare is not None else None
        if frame is None:
            return values
        if frames is None:
            self._capture_frames.clear()
            frames = self._capture_frames[version] = {}
        frames[destination] = (overlay, frame)
        return frame

    def _bindings_and_cache(self, context, probe_slot, *, masked, prepared=None):
        args = context.flattened_args(self.runtime_arg_names)
        if not masked and not self._snapshots and self.terminal is None:
            return args, self._conditional_cache
        key = self.without_snapshot
        if self._snapshots:
            if self.terminal is not None:
                destination = id(self._snapshots[0][0]._active_buffers)
                key = ("choice", destination)
                args = self._choice_arguments(args, prepared, destination)
            else:
                args = _snapshot_arguments(args, self._snapshots)
                key = ("capture", probe_slot)
        caches = self.control._trial_masked_caches if masked else self.control._native_region_caches
        if self.terminal is not None:
            # Keep the captured latch and the pack destinations local to
            # this schedule and slot. All observations share one arena slot.
            if not self._snapshots:
                key = "terminal"
            if key not in caches:
                cache = _ti_core.CompiledGraphJITCache._for_masked_loop_choice(*self.choice_layout)
                if self.control._submission_diagnostics:
                    cache._debug_graph_stats()
                caches[key] = cache
        elif key not in caches:
            caches[key] = self.control.new_submission_cache()
        return args, caches[key]

    def try_trial(self, context, probe_slot=None, *, masked, prepared=None):
        control = self.control
        predicate = getattr(context.runtime_args()[control.predicate], "arr", None)
        if predicate is None:
            return False
        args, cache = self._bindings_and_cache(context, probe_slot, masked=masked, prepared=prepared)
        if self.terminal is not None:
            # Idle replays may also borrow a probe. Only an unchanged
            # canonical frame can use the binding's idle arguments.
            version = prepared.binding_version
            if (not self._snapshots and version is not None and version.execution_frame is not None
                    and version.flattened_args is args and version.execution_arguments is prepared.arguments):
                args = version.execution_frame
            self.terminal._last_report = self.terminal._pending_report = None
        if self.compiled_graph.jit_submit_adaptive_cuda_region_cached(
            context.compile_config(), args, cache, predicate, control.max_iterations,
            self.prefix_count, self.suffix_count, control.condition_dispatch_count, masked,
        ):
            control._last_report = None
            self.policy.shared_prepared = True
            self._last_cache = cache
            self.last_combined = True
            self.last_masked = masked
            return True
        # A declined capture launched nothing. Never catch and retry
        # an exception from a potentially submitted graph.
        self.policy.interrupt(disable=True)
        return False

    def run(self, context, temporaries=None, *, probe_slot=None):
        if self.policy is not None and self.policy.masked and self.try_trial(context, probe_slot, masked=True):
            return
        control = self.control
        predicate = getattr(context.runtime_args()[control.predicate], "arr", None)
        self.last_combined = self.last_masked = False
        if predicate is not None:
            config = context.compile_config()
            args, cache = self._bindings_and_cache(context, probe_slot, masked=False)
            bounds = predicate, control.max_iterations, self.prefix_count, self.suffix_count
            adaptive = self.policy is not None and self.policy.active
            if adaptive:
                submitted = self.compiled_graph.jit_submit_adaptive_cuda_region_cached(
                    config, args, cache, *bounds,
                    control.condition_dispatch_count, False,
                )
            else:
                submitted = self.compiled_graph.jit_submit_bounded_cuda_region_cached(
                    config, args, cache, *bounds
                )
            if submitted:
                if adaptive:
                    self.policy.shared_prepared = True
                elif self.policy is not None and not self.policy.disabled and not self.policy.shared_prepared:
                    # Replaying this ordinary capture through the adaptive
                    # entry would leave the gated kernels cold until trial.
                    # Keep the existing registration for this graph instead.
                    self.policy.interrupt(disable=True)
                control._last_report = None
                self._last_cache = cache
                self.last_combined = True
                return
        for node in self.nodes:
            if node is control:
                node.run_for_submission(context, temporaries)
            else:
                node.run(context, temporaries)

    def control_path(self):
        # A completed batch may already have chosen the next route. Attribute
        # the submission just executed, never that pending decision.
        cache = self._last_cache if self.last_combined else self.control._native_jit_cache
        return cache._debug_graph_stats(False)["last_path"]


def _decision_loop_regions(spec, executable):
    """Find the same unconditional WHILE before the same choice on every route."""
    if spec.structured_control_count != 2 or not spec.observation_count:
        return (), None
    routes = [executable._cuda_submission_regions]
    if executable._idle_regions:
        routes.append(executable._idle_regions)
    if executable.captures:
        routes.append(executable._capture_steps)
    regions = []
    decision = None
    for steps in routes:
        controls = [step for step in steps if not isinstance(
            step, (_CompiledCGraphNode, _CompiledObservationGraphNode, _OrderedCapture)
        )]
        if len(controls) != 2 or not isinstance(controls[0], _CudaWhileSubmissionRegion):
            return (), None
        region, step = controls
        branch = step
        if isinstance(branch, _BranchArms):
            # An ordered condition is unconditional. Never move a trial
            # into a branch arm, where this submission might skip it.
            branch = branch.branch
        if (not isinstance(branch, (_CompiledIfGraphNode, _CompiledSwitchGraphNode))
                or branch.lowering_mode != "auto"
                or (regions and (region.control is not regions[0].control or step is not decision))):
            return (), None
        regions.append(region)
        decision = step
    return tuple(regions), decision


def _cuda_loop_choice(spec, executable, decision, branch, *, capture=False):
    """Record one fully ordered route, preserving the chosen consumers."""
    if (
        not hasattr(_ti_core.CompiledGraphJITCache, "_for_masked_loop_choice")
        or spec.publication_guard is not None or getattr(spec, "_storage_plans", ())
        or spec._choice_recording
    ):
        return None
    steps = executable._cuda_submission_regions
    if not capture:
        steps = executable._idle_regions or steps
    nodes = []
    control = None
    for step in steps:
        if isinstance(step, _CompiledObservationGraphNode):
            if capture:
                nodes.append(step)
            continue
        if isinstance(step, _CudaWhileSubmissionRegion):
            control = step.control
            nodes.extend(step.nodes)
        elif step is decision:
            # An ordered decision exposed all condition commands, including
            # its loop. A flat one still owns its one-shot condition.
            if not isinstance(step, _BranchArms):
                nodes.append(branch._condition)
            nodes.append(branch._native_branches)
        else:
            nodes.append(step)

    # One prepared argument frame must serve every dispatch. Keep private
    # binding identity and reject ambiguous declarations before recording.
    if capture:
        snapshots = tuple(n for n in nodes if isinstance(n, _CompiledObservationGraphNode))
        if snapshots != spec.observation_nodes:
            return None
    declarations = {}
    for node in nodes:
        if isinstance(node, _CompiledObservationGraphNode):
            for _, arg in node._pack_inputs:
                if not _same_snapshot_binding(spec, declarations.setdefault(arg.name, arg), arg, choice=True):
                    return None
            continue
        parts = (control._condition, control._chunks[1]) if node is control else (node,)
        for part in parts:
            if (not _plain_snapshot_segment(part) or part.publication_variant is not None
                    or any(spec.fixed_runtime_args.get(k) is not v for k, v in part.fixed_runtime_args.items())):
                return None
            for dispatch in part.recording_dispatches:
                for arg in dispatch.args:
                    if not _same_snapshot_binding(spec, declarations.setdefault(arg.name, arg), arg, choice=True):
                        return None
    is_if = isinstance(branch, _CompiledIfGraphNode)
    selector = branch.predicate if is_if else branch.selector
    if selector not in declarations:
        return None
    index = nodes.index(control)
    arm_index = nodes.index(branch._native_branches)
    # The latch goes after every pack between the loop and the choice.
    # One physical pack can read up to four logical values.
    before_arms = sum(
        n.physical_dispatch_count if isinstance(n, _CompiledObservationGraphNode) else n.dispatch_count
        for n in nodes[index + 1:arm_index]
    )
    joined = _CudaWhileSubmissionRegion(nodes[:index], control, nodes[index + 1:], without_snapshot=not capture)
    joined.terminal = branch
    joined._capture_frames = weakref.WeakKeyDictionary() if capture else None
    # Older native libraries ignore terminal metadata on a conditional
    # WHILE and would execute every arm as unconditional suffix work.
    joined.join_conditional = getattr(
        _ti_core.CompiledGraphJITCache, "_supports_conditional_loop_choice", lambda: False
    )()
    joined.choice_layout = (
        selector, before_arms, branch._native_branch_dispatch_counts,
        0 if is_if else 2, -1 if is_if else branch._native_default_branch,
    )
    return joined


def _control_policy_for_submission(spec, executable):
    if (
        not isinstance(executable, _GraphExecutable)
        or not executable._cuda_submission_regions
        or spec.native_count or spec.lifetime_leases or spec.temporary_actions
        or getattr(spec, "_complete_recipe_id", None) is not None
        or impl.current_cfg().debug or impl.current_cfg().kernel_profiler
    ):
        return None
    decision_regions, decision = _decision_loop_regions(spec, executable)
    if decision_regions:
        region = decision_regions[0]
    elif spec.structured_control_count == 1:
        # An inline snapshot can split an otherwise eligible sequence.
        nodes = _ordered_submission_nodes(spec.nodes) if spec.observation_count else spec.nodes
        if (len(executable._cuda_submission_regions) != 1
                and not all(isinstance(n, (_CompiledCGraphNode, _CompiledObservationGraphNode, _CompiledWhileGraphNode))
                            for n in nodes)):
            return None
        region = next(n for n in executable._cuda_submission_regions if isinstance(n, _CudaWhileSubmissionRegion))
    else:
        return None
    control = region.control
    # Opt-in masked loops only. Bound the alternate recording independently
    # of the native capability limit. Never replace an explicit recipe.
    if (
        control.lowering_mode != "auto" or not control.masked_execution
        or not hasattr(region.compiled_graph, "jit_submit_adaptive_cuda_region_cached")
        or control._definition_chunk_size is not None
        or not 1 <= control.max_iterations <= 16
        or control.max_iterations * control.dispatch_count > 64
        or "cuda_masked_bounded_graph" not in _cuda_structured_control_routes()
    ):
        return None
    if decision_regions:
        policy = _ObservedControlPolicy
        # A single trial covers the full step. Only add ordinary, already
        # admitted arms that still fit the bounded dispatch budget.
        branch = decision.branch if isinstance(decision, _BranchArms) else decision
        if (
            branch._cuda_control_lowering == "cuda_conditional_graph"
            and branch.supports_native_submission
            and hasattr(_ti_core.CompiledGraphJITCache, "_for_adaptive_arms")
            and _plain_snapshot_segment(branch._native_branches)
            and control.max_iterations * control.dispatch_count + sum(branch._native_branch_dispatch_counts) <= 64
        ):
            executable._trial_decision = decision
            joined = _cuda_loop_choice(spec, executable, decision, branch)
            if joined is not None:
                executable._masked_idle_region = joined
                decision_regions = (*decision_regions, joined)
                # Match the small-ring limit for separate ordered captures.
                # Each route keeps one recording per admitted slot, never an
                # eviction or a new wait to accommodate another destination.
                if joined.join_conditional and 1 <= executable._observation_capacity <= 4:
                    sampled = _cuda_loop_choice(spec, executable, decision, branch, capture=True)
                    if sampled is not None:
                        executable._sampled_choice_region = sampled
                        decision_regions = (*decision_regions, sampled)
                policy = _RotatingChoicePolicy
        shared = policy()
        for route in decision_regions:
            route.policy = shared
        if executable._trial_decision is not None:
            executable._decision_policy = shared
        return shared
    region.policy = _ObservedControlPolicy() if spec.observation_count else ControlPolicy()
    if spec.observation_count == 1:
        # The snapshot copy is an ordering boundary only while active. Keep
        # every other dispatch in source order unless already proven optional
        # by the private-probe analysis (including extra readers and aliases).
        retained = executable._without_snapshots(_ordered_submission_nodes(spec.nodes))
        if (len(executable._idle_regions) == 1
                and isinstance(executable._idle_regions[0], _CudaWhileSubmissionRegion)
                and executable._idle_regions[0].without_snapshot):
            # Mixed segments already have an ordered conditional replay.
            # Share its recording for masked trials, never its native cache.
            executable._idle_regions[0].policy = region.policy
        elif retained != region.nodes:
            joined = _cuda_while_submission_regions(retained)
            if len(joined) == 1 and isinstance(joined[0], _CudaWhileSubmissionRegion):
                idle = joined[0]
                idle.without_snapshot = True
                idle.policy = region.policy
                executable._masked_idle_region = idle
    return region.policy


def _cuda_while_submission_regions(nodes, optional=(), *, without_snapshot=False):
    if impl.current_cfg().arch != _ti_core.Arch.cuda:
        return ()

    def plain(node):
        return (
            isinstance(node, _CompiledCGraphNode)
            and node not in optional
            and node.dispatch_count > 0
            and len(node.recording_dispatches) == node.dispatch_count
            and not node.source_native_count
            and not node.composer_applied_groups
            and not node.parallel_dispatch_groups
            and all(item.dispatch_packet is None for item in node.recording_dispatches)
            and all(
                not isinstance(item, DispatchNode) or item.bounded_domain is None
                for item in _recording_dispatch_ir_nodes(node, node.dispatch_count)
            )
        )

    def eligible(node):
        return (
            isinstance(node, _CompiledWhileGraphNode)
            and node.supports_native_submission
            and not node._has_nested_control
            and node._cuda_control_lowering == "cuda_conditional_graph"
            and plain(node._condition)
            and (node.max_iterations == 0 or plain(node._chunks[1]))
        )

    regions = []
    cursor = 0
    while cursor < len(nodes):
        control_index = cursor
        while control_index < len(nodes) and plain(nodes[control_index]):
            control_index += 1
        if control_index == len(nodes) or not eligible(nodes[control_index]):
            regions.extend(nodes[cursor : control_index + 1])
            cursor = control_index + 1
            continue
        end = control_index + 1
        while end < len(nodes) and plain(nodes[end]):
            end += 1
        regions.append(
            _CudaWhileSubmissionRegion(
                nodes[cursor:control_index], nodes[control_index], nodes[control_index + 1 : end],
                without_snapshot=without_snapshot,
            )
        )
        cursor = end
    return (
        tuple(regions)
        if any(isinstance(node, _CudaWhileSubmissionRegion) for node in regions)
        else ()
    )


class _GraphExecutable:
    def __init__(self, spec, fixed_runtime_args=None, *, observation_capacity=0):
        self.spec = spec
        self.fixed_runtime_args = (
            spec.fixed_runtime_args
            if fixed_runtime_args is None
            else fixed_runtime_args
        )
        self._context = _GraphRunContext() if self.spec.needs_runtime_args else None
        self._telemetry_region_indices = {
            node.region_path: index
            for index, node in enumerate(self.spec.telemetry_loops)
        }
        # Portable control remains valid for run(), including inside a parent
        # sequence. Only build the native schedule after its admission succeeds;
        # submit() independently enforces the same immutable spec capability.
        flattened = tuple(_device_submission_nodes(self.spec.nodes))
        self._submission_steps = (
            self._build_submission_steps(flattened)
            if self.spec.supports_native_structured_submission
            else ()
        )
        # Flatten semantic containers before materialization, including a step
        # embedded in a parent Graph. The original nodes still own leases and
        # invalidation; each WHILE owns both standalone and region caches.
        # As with the original nodes, the spec owns the alternate JIT caches.
        if spec._snapshot_payloads is None:
            if spec.structured_control_count:
                variants = _optional_control_segments(spec)
                spec._idle_tail = _ordered_idle_tail(spec, variants)
            else:
                variants = _plain_idle_payload(spec, observation_capacity)
            spec._snapshot_payloads = variants
        optional = self._optional_segments = spec._snapshot_payloads
        self.last_skipped = ()
        self.last_regions = ()
        self.last_snapshot_skipped = False
        # Pure probes can stand alone. Splitting a mixed segment would
        # penalize every capture, even when the consumer requests every step.
        pure = tuple(node for node, payload in optional.items() if payload is None)
        self._trial_decision = self._decision_policy = None
        self._cuda_submission_regions = _cuda_while_submission_regions(flattened, pure)
        self._idle_regions = ()
        self._masked_idle_region = None
        self._sampled_choice_region = None
        self._observation_capacity = observation_capacity
        self._probe_region = None
        self._idle_steps = ()
        self._plain_idle = ()
        self.payload_private_names = None
        members, tail = spec._idle_tail
        self.last_idle_tail = False
        if optional or tail is not None:
            retained = self._without_snapshots(flattened)
            if optional:
                # Joining alone never waives the workspace lease.
                self.payload_private_names = set(spec._probe_bindings).intersection(
                    name for node in retained for name in node.recording_runtime_arg_names
                )
            if tail is not None:
                if spec._choice_recording:
                    retained = (*self._without_snapshots(spec._choice_recording.prefix), tail)
                else:
                    retained = (*retained[:-len(members)], tail)
            if not spec.structured_control_count:
                self._plain_idle = retained
            elif self._cuda_submission_regions:
                if len(pure) != len(optional):
                    self._idle_regions = _cuda_while_submission_regions(retained, without_snapshot=True)
                else:
                    regions = self._without_snapshots(self._cuda_submission_regions)
                    self._idle_regions = (*regions[:-len(members)], tail) if tail is not None else regions
            else:
                self._idle_steps = self._build_submission_steps(retained)

        self.last_capture = False
        self.captures = []
        self.capture_by_node = {}
        if self._plain_idle and tail is not None:
            # Large rings never rotate the private frame. Exclusive
            # storage protects a shared recording even on later slots.
            capture = _OrderedCapture.try_create(spec, spec.nodes, observation_capacity)
            if capture is not None:
                self.captures.append(capture)
                self.capture_by_node.update(dict.fromkeys(capture.members, capture))
        if spec._decision_runs:
            # Plan after lowering. Never take a prefix or suffix away from
            # an existing CUDA loop recording.
            steps = self._cuda_submission_regions or flattened
            planned = spec._decision_runs
            if spec._choice_recording:
                planned = spec._choice_recording.capture_runs(steps, planned)
            runs = {run[0]: run for run in planned}
            result = []
            i = 0
            while i < len(steps):
                run = runs.get(steps[i])
                if run and steps[i:i + len(run)] == run:
                    capture = _OrderedCapture.try_create(spec, run, observation_capacity)
                    if capture is not None:
                        self.captures.append(capture)
                        self.capture_by_node.update(dict.fromkeys(capture.members, capture))
                        result.append(capture)
                        i += len(run)
                        continue
                result.append(steps[i])
                i += 1
            if self.captures:
                self._capture_steps = (
                    tuple(result) if self._cuda_submission_regions else self._build_submission_steps(result)
                )

    def prepare_probe_region(self):
        # Joining commands does not authorize elision or rotating storage.
        # A separate first-use proof covers the whole private frame.
        spec = self.spec
        if (
            not self._cuda_submission_regions
            or not spec.observation_count
            or spec.structured_control_count != 1
            or spec.native_count or spec.temporary_actions
            or getattr(spec, "_complete_recipe_id", None) is not None
            or any(not isinstance(v, GraphOwnedNdarray) for v in _snapshot_storage_bindings(spec).values())
        ):
            return
        region = next(n for n in self._cuda_submission_regions if isinstance(n, _CudaWhileSubmissionRegion))
        nodes = tuple(_ordered_submission_nodes(spec.nodes))
        if any(
            not _plain_snapshot_segment(node) or node.publication_variant is not None
            for node in nodes if node is not region.control and not isinstance(node, _CompiledObservationGraphNode)
        ):
            return
        retained = self._without_snapshots(nodes)
        if region.policy is not None and spec.observation_count == 1 and retained == region.nodes:
            # An isolated edge snapshot does not split this adaptive payload.
            return
        index = nodes.index(region.control)
        self._probe_region = _CudaWhileSubmissionRegion(nodes[:index], region.control, nodes[index + 1:])
        self._probe_region.policy = region.policy
        # The absence of a snapshot removes only its packing commands.
        # Reuse the original liveness proof for any omitted producers.
        if retained == region.nodes:
            self._idle_regions = (region,)
        elif len(self._idle_regions) != 1:
            self._idle_regions = _cuda_while_submission_regions(retained, without_snapshot=True)
        self._idle_regions[0].policy = region.policy
        self._masked_idle_region = None

    def _without_snapshots(self, nodes):
        return tuple(
            payload for node in nodes
            if not isinstance(node, _CompiledObservationGraphNode)
            and (payload := self._optional_segments.get(node, node)) is not None
        )

    def _build_submission_steps(self, nodes):
        steps = []

        def append(node):
            if isinstance(node, _CompiledSequentialRegionNode):
                if not node.supports_native_submission:
                    raise TaichiRuntimeError(
                        "Structured sequence submission requires every control "
                        "region to provide submission-capable native lowering"
                    )
                for child in node.nodes:
                    append(child)
                return

            if isinstance(
                node,
                (
                    _CompiledWhileGraphNode,
                    _CompiledIfGraphNode,
                    _CompiledSwitchGraphNode,
                ),
            ):
                telemetry_entries = ()
                if isinstance(node, _CompiledWhileGraphNode):
                    try:
                        telemetry_entries = tuple(
                            (
                                self._telemetry_region_indices[item.region_path],
                                item,
                            )
                            for item in _submission_telemetry_region_nodes(node)
                        )
                    except KeyError as exc:
                        raise TaichiRuntimeError(
                            "Graph submission telemetry region is absent from the "
                            "structured definition"
                        ) from exc
                steps.append(
                    (
                        node.run_for_submission,
                        telemetry_entries,
                        tuple(reversed(telemetry_entries)),
                    )
                )
                return

            steps.append((node.run, (), ()))

        for node in nodes:
            append(node)
        return tuple(steps)

    def run(self, args, temporaries=None, trace_recorder=None):
        # Graph.run() holds a per-Graph lock, so this context can safely reuse
        # flattened runtime arguments and resource signatures across invocations.
        _reset_control_flow_reports(self.spec.structured_control_nodes)
        context = self._context
        if context is not None:
            prepared = self.spec.prepare_runtime_args(
                args, temporaries, self.fixed_runtime_args
            )
            context.begin(
                prepared.arguments,
                None,
                trace_recorder,
                flattened_args=prepared.flattened_args,
                native_actions=prepared.native_actions,
                reuse_publications=prepared.reuse_publications,
            )
        try:
            # Select before launching any work. The idle recording never
            # receives a destination, even when all slots are held.
            idle = bool(self._plain_idle) and self.spec.observation_nodes[0]._active_buffers is _SKIP_OBSERVATION
            nodes = self._plain_idle if idle else self.spec.nodes
            if not idle and self._plain_idle and self.captures and self.captures[0].accepts_slot():
                nodes = self.captures
            for node in nodes:
                node.run(context, temporaries)
            self.last_skipped = self._optional_segments if idle else ()
            self.last_regions = ()
            self.last_snapshot_skipped = idle
            self.last_capture = nodes is self.captures
            self.last_idle_tail = idle and self.spec._idle_tail[1] is not None
        finally:
            if context is not None:
                context.end()

    def run_for_submission(self, args, temporaries=None, telemetry=None):
        context = self._context
        if context is not None:
            prepared = self.spec.prepare_runtime_args(
                args, temporaries, self.fixed_runtime_args
            )
            context.begin(
                prepared.arguments,
                flattened_args=prepared.flattened_args,
                native_actions=prepared.native_actions,
                reuse_publications=prepared.reuse_publications,
            )
        try:
            skip_capture = (
                self.spec.observation_count > 0
                and self.spec.observation_nodes[0]._active_buffers is _SKIP_OBSERVATION
            )
            idle = skip_capture and telemetry is None and self._optional_segments
            self.last_idle_tail = skip_capture and telemetry is None and self.spec._idle_tail[1] is not None
            self.last_capture = not skip_capture and telemetry is None and bool(self.captures)
            if self.spec._choice_recording:
                self.last_capture = self.last_capture and all(c.accepts_slot() for c in self.captures)
                if self.last_capture or self.last_idle_tail:
                    _reset_control_flow_reports(self.spec.structured_control_nodes)
            if telemetry is None and self._cuda_submission_regions:
                joined = self._masked_idle_region if skip_capture else self._sampled_choice_region
                if (
                    joined is not None and joined.policy.active
                    and (joined.policy.masked or joined.join_conditional)
                    and joined.try_trial(context, masked=joined.policy.masked, prepared=prepared)
                ):
                    self.last_skipped = idle or ()
                    self.last_regions = (joined,)
                    self.last_capture = False
                    self.last_snapshot_skipped = skip_capture
                    return
                joined_idle = skip_capture and self._probe_region is not None
                use_idle = idle or joined_idle or self.last_idle_tail
                regions = self._idle_regions if use_idle else self._cuda_submission_regions
                if self.last_capture:
                    regions = self._capture_steps
                probe_slot = prepared.probe_slot if context is not None else None
                if probe_slot is not None and self._probe_region is not None:
                    regions = (self._probe_region,)
                    self._probe_region.run(context, temporaries, probe_slot=probe_slot)
                else:
                    for node in regions:
                        if node is self._trial_decision and self._decision_policy.active:
                            _submit_trial_decision(node, self._decision_policy, context)
                        elif _is_structured_control_node(node):
                            node.run_for_submission(context, temporaries)
                        else:
                            node.run(context, temporaries)
                self.last_skipped = idle or ()
                self.last_regions = regions
                self.last_snapshot_skipped = skip_capture
                return
            steps = self._idle_steps if idle or self.last_idle_tail else self._submission_steps
            if self.last_capture:
                steps = self._capture_steps
            for run, telemetry_entries, reversed_telemetry_entries in steps:
                if telemetry is None or not telemetry_entries:
                    run(context, temporaries)
                    continue
                for index, telemetry_node in telemetry_entries:
                    telemetry.begin_region(index, telemetry_node, context)
                try:
                    index, root = telemetry_entries[0]
                    if root._predicate_submission:
                        run(context, temporaries, measurement=(telemetry, index))
                    else:
                        run(context, temporaries)
                finally:
                    for index, telemetry_node in reversed_telemetry_entries:
                        telemetry.end_region(index, telemetry_node, context)
            self.last_skipped = idle or ()
            self.last_regions = ()
            self.last_snapshot_skipped = skip_capture
        finally:
            if context is not None:
                context.end()


def _prefer_slot_local_probes(executable):
    # Straight-line CUDA replay already records one graph per display slot.
    # On the MPM grid, overlapping those graphs shortened submit but lost
    # end-to-end time. Require an inline conditional capture on CUDA.
    return impl.current_cfg().arch == _ti_core.Arch.vulkan or (
        isinstance(executable, _GraphExecutable) and executable._probe_region is not None
    )


def _shared_segment_stats(node, stats, recording, owner, diagnostic):
    shared = recording._selected_stats(diagnostic)
    if not owner:
        shared = dict(_empty_backend_stats(), backend=shared["backend"], last_path=shared["last_path"],
                      last_fallback_reason=shared["last_fallback_reason"])
    shared["diagnostics_counters_complete"] = False
    return node._include_other_cache(shared, stats)


class _GraphInstance:
    def __init__(self, spec, key):
        # Rollback can run as early as storage validation or binding.
        self._storage_owners = ()
        self._backend_executable = None
        self._executable = None
        self._observation_arena = None
        try:
            self._initialize(spec, key)
        except BaseException as construction_error:
            try:
                self.invalidate_runtime()
            except BaseException as cleanup_error:
                raise cleanup_error from construction_error
            raise

    def _initialize(self, spec, key):
        self.spec = spec
        self.key = key
        storage_plans = getattr(spec, "_storage_plans", ())
        allocators, arena_allocator, arena_capacity = {}, None, None
        ordered_temporary_reuse = False
        if storage_plans:
            from taichi_forge.graph._recipes.runtime_storage import create_storage_owners, validate_storage_plans

            validate_storage_plans(spec, storage_plans)
            allocators, arena_allocator, arena_capacity, ordered_temporary_reuse = (
                create_storage_owners(self, storage_plans)
            )
        (
            self._fixed_runtime_args,
            self._internal_storages,
        ) = _materialize_graph_internal_bindings(spec.fixed_runtime_args, allocators)
        self._exclusive_internal_storage = (
            any(
                isinstance(value, _GraphInternalNdarraySpec) and value.exclusive_submission
                for value in spec.fixed_runtime_args.values()
            )
            or spec.exclusive_provider_submission
        )
        self._exclusive_internal_completion = None
        self._exclusive_internal_reserved = False
        self._exclusive_internal_waits = 0
        self._exclusive_internal_reuses = 0
        self._native_nodes = None
        self._run_context = None
        arena_type = (
            _GraphOrderedTemporaryArena
            if ordered_temporary_reuse
            else _GraphTemporaryArena
        )
        self._temporary_arena = arena_type(
            spec.temporary_memory_plan, capacity=arena_capacity
        )
        if arena_allocator is not None:
            self._temporary_arena.prepare_storage(arena_allocator)
        if ordered_temporary_reuse:
            bindings = self._temporary_arena._lease.bindings
            resolved = spec.bind_temporary_args(bindings)
            for action in spec.temporary_actions:
                for symbol, name in action.temporary_bindings.items():
                    if resolved[symbol] is not bindings[name].storage:
                        raise ValueError(
                            "Ordered temporary binding must use its generation-owned storage"
                        )
        self._temporary_bindings = None
        self._observation_nodes = tuple(
            node
            for node in spec.nodes
            if isinstance(node, _CompiledObservationGraphNode)
        )
        self._observation_arena = _GraphObservationArena(self._observation_nodes)
        self._structured_telemetry_nodes = spec.telemetry_loops
        self._structured_telemetry_arena = _GraphStructuredTelemetryArena(
            self._structured_telemetry_nodes,
            lambda: spec.pipeline_definition,
        )

        binding_factory = getattr(spec, "_binding_executor_factory", None)
        if binding_factory is not None:
            executable = binding_factory(self)
            self._backend_executable = executable
            self._kind = executable.execution_kind
            self._set_run_impl(self._run_prepared_backend)
        elif len(spec.nodes) == 1 and isinstance(spec.nodes[0], _CompiledCGraphNode):
            node = spec.nodes[0]
            if spec.needs_runtime_args:
                self._run_context = _GraphRunContext()
            kind = (
                "mixed_backend_region" if node.source_native_count else "single_cgraph"
            )
            self._install_backend_executable(
                _CGraphJITExecutable(node.compiled_graph, node.publication_variant), kind
            )
        elif (observation_replay := _ObservationReplay.try_create(spec, self._observation_arena.capacity)) is not None:
            self._run_context = _GraphRunContext()
            self._install_backend_executable(observation_replay, "observation_replay")
        elif not spec.needs_runtime_args:
            self._native_nodes = spec.nodes
            self._kind = "native_only"
            self._set_run_impl(self._run_native_only)
        else:
            self._executable = self._create_executable()
            self._kind = "dispatch_loop"
            self._set_run_impl(self._run_general)

        self._maybe_install_native_replay()

    @property
    def run_impl(self):
        return self.run

    def _set_run_impl(self, run_impl):
        # Store an unbound class function. Keeping a bound method here creates
        # a self-cycle (instance -> method -> instance), which can defer a JIT
        # cache and its backend leases until after Program teardown.
        self._run_impl = run_impl.__func__

    def run(self, args):
        self._run_impl(self, args, self._temporary_bindings)

    def run_with_gpu_timing(self, args, transaction):
        # Instrument the existing executor, including immutable binding frames.
        # Never split a cached mixed command buffer just to invent per-pass times.
        # Multi-root/coalesced executors retain whole-ticket timing until they
        # expose an equivalent native region boundary.
        if len(self.spec.nodes) != 1:
            timed_run = getattr(self._backend_executable, "run_prepared_with_gpu_timing", None)
            if timed_run is not None:
                return timed_run(args, transaction)
            return self.run(args)
        path_id = self.spec.pipeline_definition[0]["path_id"]
        transaction._begin_gpu_region_timing(path_id)
        try:
            self.run(args)
        finally:
            transaction._end_gpu_region_timing(path_id)

    def run_cuda_concurrent_batch(self, args):
        if not isinstance(self._backend_executable, _CGraphJITExecutable):
            raise TaichiRuntimeError(
                "Concurrent workspace pair requires one JIT CGraph"
            )
        context = self._run_context
        if context is None:
            raise TaichiRuntimeError(
                "Concurrent workspace pair requires runtime bindings"
            )
        prepared = self.spec.prepare_runtime_args(args, None, self._fixed_runtime_args)
        context.begin(
            prepared.arguments,
            flattened_args=prepared.flattened_args,
            native_actions=prepared.native_actions,
        )
        try:
            self._backend_executable.run_cuda_concurrent_batch(context)
        finally:
            context.end()

    def acquire_exclusive_internal_storage(self):
        if not self._exclusive_internal_storage:
            return None
        if self._exclusive_internal_reserved:
            raise TaichiRuntimeError("Graph internal workspace is already reserved")
        completion = self._exclusive_internal_completion
        if completion is not None:
            if not completion.done():
                completion.wait()
                self._exclusive_internal_waits += 1
            self._exclusive_internal_completion = None
            self._exclusive_internal_reuses += 1
        self._exclusive_internal_reserved = True
        return _GraphExclusiveInternalStorageLease(self)

    @property
    def exclusive_internal_storage_available(self):
        if not self._exclusive_internal_storage:
            return True
        if self._exclusive_internal_reserved:
            return False
        completion = self._exclusive_internal_completion
        return completion is None or completion.done()

    def _attach_exclusive_internal_storage(self, completion):
        if not self._exclusive_internal_reserved:
            raise TaichiRuntimeError(
                "Graph internal workspace attachment lost its reservation"
            )
        self._exclusive_internal_reserved = False
        self._exclusive_internal_completion = (
            completion if completion.has_backend_work else None
        )

    def _cancel_exclusive_internal_storage(self):
        self._exclusive_internal_reserved = False

    @property
    def internal_storage_stats(self):
        return {
            "reserved_bytes": int(self.spec.internal_storage_bytes) + 4 * sum(
                getattr(node, "_cuda_decision", None) is not None for node in self.spec.structured_control_nodes
            ),
            "exclusive": self._exclusive_internal_storage,
            "waits": self._exclusive_internal_waits,
            "reuses": self._exclusive_internal_reuses,
        }

    def _create_executable(self):
        return _GraphExecutable(self.spec, self._fixed_runtime_args, observation_capacity=self._observation_arena.capacity)

    def run_traced(self, args, trace_recorder):
        if not self.spec.structured_control_nodes:
            self.run(args)
            return
        if self._executable is None:
            self._executable = self._create_executable()
        self._executable.run(
            args,
            self._temporary_bindings,
            trace_recorder,
        )

    def run_for_submission(self, args, telemetry=None):
        if not self.spec.supports_native_structured_submission:
            return self.run(args)
        if self._executable is None:
            self._executable = self._create_executable()
        self._executable.run_for_submission(args, self._temporary_bindings, telemetry)

    def bind_temporary_buffers(self, bindings):
        self._temporary_bindings = bindings

    def clear_temporary_buffers(self):
        self._temporary_bindings = None

    def acquire_temporary_lease(self):
        return self._temporary_arena.acquire()

    @property
    def temporary_arena_stats(self):
        return self._temporary_arena.stats

    def acquire_observation_lease(self, *, latest=False, capture_version=None):
        return self._observation_arena.acquire(latest=latest, capture_version=capture_version)

    def bind_observation_buffers(self, bindings):
        for node in self._observation_nodes:
            node.bind_snapshot_buffers(
                _SKIP_OBSERVATION if bindings is _SKIP_OBSERVATION else bindings[node.name]
            )

    def clear_observation_buffers(self):
        for node in self._observation_nodes:
            node.clear_snapshot_buffers()

    def acquire_structured_telemetry_lease(self, mode):
        return self._structured_telemetry_arena.acquire(mode)

    def prepare_structured_telemetry(self, slots=1):
        self._structured_telemetry_arena.prepare(slots)
        return self

    @property
    def structured_telemetry_arena_stats(self):
        return self._structured_telemetry_arena.stats

    @property
    def observation_arena_stats(self):
        return self._observation_arena.stats

    def _maybe_install_native_replay(self):
        arch = impl.current_cfg().arch
        if arch not in (_ti_core.Arch.cuda, _ti_core.Arch.x64, _ti_core.Arch.arm64):
            return
        if not all(
            isinstance(node, _CompiledNativeGraphNode) for node in self.spec.nodes
        ):
            return
        if self.spec.needs_runtime_args:
            return
        kind = (
            "cuda_native_replay" if arch == _ti_core.Arch.cuda else "cpu_native_replay"
        )
        self._install_backend_executable(
            _NativeReplayExecutable(self.spec.nodes),
            kind,
        )

    def _install_backend_executable(self, executable, kind):
        self._backend_executable = executable
        self._kind = kind
        self._set_run_impl(self._run_backend)
        return self

    def invalidate_runtime(self, preserve_executables=False):
        try:
            if not preserve_executables and self._observation_arena is not None:
                self._observation_arena.retire_latest()
            if self._executable is not None:
                sampled = self._executable._sampled_choice_region
                if sampled is not None and sampled._capture_frames is not None:
                    sampled._capture_frames.clear()
                for capture in self._executable.captures:
                    capture.invalidate_runtime(preserve_executables=preserve_executables)
            if self._backend_executable is not None:
                invalidate = getattr(self._backend_executable, "invalidate_runtime", None)
                if invalidate is not None:
                    invalidate(preserve_executables=preserve_executables)
        finally:
            if self._storage_owners:
                from taichi_forge.graph._recipes.runtime_storage import retire_storage_owners

                retire_storage_owners(self)

    def prewarm(self):
        if self._backend_executable is not None:
            prewarm = getattr(self._backend_executable, "prewarm", None)
            if prewarm is not None:
                prewarm()
            return self

        for node in self.spec.nodes:
            if isinstance(node, _CompiledNativeGraphNode):
                node.executable.prewarm()
        return self

    def _run_backend(self, args, temporaries=None):
        if self._backend_executable is None:
            return self._run_general(args, temporaries)
        context = self._run_context
        if context is not None:
            prepared = self.spec.prepare_runtime_args(
                args, temporaries, self._fixed_runtime_args
            )
            context.begin(
                prepared.arguments,
                flattened_args=prepared.flattened_args,
                native_actions=prepared.native_actions,
                reuse_publications=prepared.reuse_publications,
            )
        try:
            self._backend_executable.run(context, temporaries)
        finally:
            if context is not None:
                context.end()

    def _run_native_only(self, args, temporaries=None):
        for node in self._native_nodes:
            node.run(None, temporaries)

    def prepare_binding_version(self, version):
        prepare = getattr(self._backend_executable, "prepare_binding_version", None)
        if prepare is not None:
            return prepare(version)
        if (self._backend_executable is None and version.fast_path_qualified
                and version.flattened_args is not None and isinstance(self._executable, _GraphExecutable)):
            joined = self._executable._masked_idle_region
            if joined is not None and joined.terminal is not None:
                prepare = getattr(joined.compiled_graph, "_prepare_cuda_loop_arguments", None)
                if prepare is not None:
                    frame = prepare(version.flattened_args)
                    if frame is not None:
                        return replace(version, execution_frame=frame)
        return version

    def _run_prepared_backend(self, prepared, temporaries=None):
        self._backend_executable.run_prepared(prepared)

    @property
    def physical_submission_mode(self):
        return getattr(self._backend_executable, "physical_submission_mode", "runtime_managed")

    @property
    def physical_execution_queue(self):
        """Whole-executable queue assignment, if owned by its materializer."""
        return getattr(self._backend_executable, "physical_execution_queue", None)

    def refine_physical_topology(self, tasks, commands):
        refine = getattr(self._backend_executable, "refine_physical_topology", None)
        return (tasks, commands) if refine is None else refine(tasks, commands)

    def _run_general(self, args, temporaries=None):
        self._executable.run(args, temporaries)

    @property
    def debug_info(self):
        return {"kind": self._kind}

    def _segment_stats(self, node, diagnostic):
        stats = node._selected_stats(diagnostic)
        variants = self.spec._snapshot_payloads
        members, tail = self.spec._idle_tail
        if not variants and not self.spec._decision_runs and not members:
            return stats
        idle = self._executable is not None and bool(self._executable.last_skipped)
        capture = self._executable.capture_by_node.get(node) if self._executable is not None else None
        if capture is not None:
            owner = node is capture.members[0]
            if self._executable.last_capture:
                stats = _shared_segment_stats(node, stats, capture, owner, diagnostic)
            elif owner:
                node._include_other_cache(stats, capture._selected_stats(diagnostic))
        if node in members:
            # Charge the shared cache once. Keep logical segment positions
            # without attributing aggregate task counts to individual runs.
            owner = node is members[0]
            if self._executable is None or not self._executable.last_idle_tail:
                if owner:
                    node._include_other_cache(stats, tail._selected_stats(diagnostic))
                stats["snapshot_producer_skips"] = 0
                return stats
            shared = _shared_segment_stats(node, stats, tail, owner, diagnostic)
            payload = variants.get(node, node)
            shared["snapshot_producer_skips"] = node.dispatch_count - payload.dispatch_count
            shared["variant_physical_dispatches"] = payload.physical_dispatch_count
            return shared
        if node not in variants:
            return stats
        payload = variants[node]
        if payload is None:
            stats["snapshot_producer_skips"] = node.dispatch_count if idle else 0
            return stats
        other = payload._selected_stats(diagnostic)
        if idle:
            stats, other = other, stats
        stats["snapshot_producer_skips"] = node.dispatch_count - payload.dispatch_count if idle else 0
        if idle:
            stats["variant_physical_dispatches"] = payload.physical_dispatch_count
        return node._include_other_cache(stats, other)

    def _sequence_stats(self, sequence, diagnostic):
        # Preserve nested report positions and count the payload cache
        # even when its source segment belongs to a semantic sequence.
        key = "debug_graph_stats" if diagnostic else "snapshot_graph_stats"
        result = []
        for node in sequence.nodes:
            if isinstance(node, _CompiledCGraphNode):
                result.append(self._segment_stats(node, diagnostic))
            elif isinstance(node, _CompiledSequentialRegionNode):
                result.append(self._sequence_stats(node, diagnostic))
            else:
                result.append(getattr(node, key, ()))
        return tuple(result)

    @property
    def debug_graph_stats(self):
        backend_stats = getattr(self._backend_executable, "debug_graph_stats", None)
        if backend_stats is not None:
            return [backend_stats]
        result = []
        for node in self.spec.nodes:
            if isinstance(node, _CompiledCGraphNode):
                result.append(self._segment_stats(node, True))
            elif isinstance(
                node,
                (
                    _CompiledWhileGraphNode,
                    _CompiledIfGraphNode,
                    _CompiledSwitchGraphNode,
                ),
            ):
                result.extend(node.debug_graph_stats)
            elif isinstance(node, _CompiledSequentialRegionNode):
                result.extend(self._sequence_stats(node, True))
        return result

    @property
    def snapshot_graph_stats(self):
        backend_stats = getattr(self._backend_executable, "snapshot_graph_stats", None)
        if backend_stats is not None:
            return [backend_stats]
        # _execution_report consumes one entry per top-level CGraph. Nested
        # caches own memory, but must never occupy a later segment's position.
        direct, nested = [], []
        skipped = self._executable.last_skipped if self._executable is not None else ()
        regions = self._executable.last_regions if self._executable is not None else ()
        combined = {}
        for region in regions:
            if isinstance(region, _CudaWhileSubmissionRegion) and region.last_combined:
                path = region.control_path()
                for child in region.nodes:
                    combined[child] = path
        for node in self.spec.nodes:
            if isinstance(node, _CompiledCGraphNode):
                stats = self._segment_stats(node, False)
                active = skipped[node] if node in skipped else node
                if active is None or active in combined:
                    # Keep resident bytes and historical counters. Do not
                    # attribute the region's entire task count to each child.
                    stats = dict(
                        stats,
                        last_path="snapshot_skipped" if active is None else combined[active],
                        last_fallback_reason="none",
                        known_compiled_dispatches=0,
                        known_compiled_tasks=0,
                        diagnostics_counters_complete=False,
                    )
                direct.append(stats)
            elif isinstance(node, _CompiledSequentialRegionNode):
                nested.extend(self._sequence_stats(node, False))
            elif _is_structured_control_node(node):
                nested.extend(node.snapshot_graph_stats)
        return direct + nested


class _GraphWorkspaceLanePool:
    def __init__(self, spec, key, capacity, saturation):
        self._spec = spec
        self._key = key
        self._capacity = capacity
        self._saturation = saturation
        self._instances = [None] * capacity
        self._instances[0] = spec.instantiate((*key, 0))
        self._next_lane = 0
        self._acquisitions = 0
        self._waits = 0
        self._saturation_errors = 0

    @property
    def primary(self):
        return self._instances[0]

    @property
    def instances(self):
        return tuple(instance for instance in self._instances if instance is not None)

    def _materialize(self, index):
        instance = self._instances[index]
        if instance is None:
            instance = self._spec.instantiate((*self._key, index))
            self._instances[index] = instance
        return instance

    def materialize_pair(self):
        if not self.primary._exclusive_internal_storage:
            raise TaichiRuntimeError(
                "Graph invocation pairs require exclusive Graph-owned storage"
            )
        if self._capacity == 1:
            return (self.primary, self.primary)
        if self._capacity != 2:
            raise TaichiRuntimeError(
                "Complete workspace concurrency recipes require exactly two lanes"
            )
        return (self._materialize(0), self._materialize(1))

    def acquire(self, requested_lane=None):
        if not self.primary._exclusive_internal_storage:
            if requested_lane not in (None, 0):
                raise TaichiRuntimeError(
                    "Graph workspace lanes require exclusive Graph-owned "
                    "internal storage"
                )
            self._acquisitions += 1
            return 0, self.primary
        if requested_lane is not None:
            if isinstance(requested_lane, bool) or not isinstance(
                requested_lane, (int, np.integer)
            ):
                raise TaichiRuntimeError(
                    "Graph.submit() workspace_lane must be an integer or None"
                )
            requested_lane = int(requested_lane)
            if requested_lane < 0 or requested_lane >= self._capacity:
                raise TaichiRuntimeError(
                    "Graph.submit() workspace_lane is outside the configured "
                    f"range [0, {self._capacity})"
                )
            candidates = (requested_lane,)
        else:
            candidates = tuple(
                (self._next_lane + offset) % self._capacity
                for offset in range(self._capacity)
            )

        for index in candidates:
            instance = self._instances[index]
            if instance is None or instance.exclusive_internal_storage_available:
                self._next_lane = (index + 1) % self._capacity
                self._acquisitions += 1
                return index, self._materialize(index)

        if self._saturation == "raise":
            self._saturation_errors += 1
            raise TaichiRuntimeError(
                "All Graph workspace lanes are occupied; wait for a prior "
                "SubmissionTicket or compile with workspace_saturation='wait'"
            )

        index = candidates[0]
        self._waits += 1
        self._next_lane = (index + 1) % self._capacity
        self._acquisitions += 1
        return index, self._materialize(index)

    def invalidate_runtime(self, preserve_executables=False):
        for instance in self.instances:
            instance.invalidate_runtime(preserve_executables=preserve_executables)

    @staticmethod
    def _sum_stats(instances, attribute):
        result = {}
        for instance in instances:
            for name, value in getattr(instance, attribute).items():
                if isinstance(value, bool):
                    result[name] = bool(result.get(name, False) or value)
                elif isinstance(value, (int, np.integer)):
                    result[name] = int(result.get(name, 0)) + int(value)
                elif name not in result:
                    result[name] = value
        return result

    @property
    def temporary_arena_stats(self):
        return self._sum_stats(self.instances, "temporary_arena_stats")

    @property
    def observation_arena_stats(self):
        return self._sum_stats(self.instances, "observation_arena_stats")

    @property
    def structured_telemetry_arena_stats(self):
        return self._sum_stats(self.instances, "structured_telemetry_arena_stats")

    @property
    def internal_storage_stats(self):
        stats = self._sum_stats(self.instances, "internal_storage_stats")
        stats.update(
            {
                "lane_capacity": self._capacity,
                "lanes_materialized": len(self.instances),
                "lanes_busy": sum(
                    not instance.exclusive_internal_storage_available
                    for instance in self.instances
                ),
                "lane_acquisitions": self._acquisitions,
                "lane_waits": self._waits,
                "lane_saturation_errors": self._saturation_errors,
                "lane_saturation_policy": self._saturation,
            }
        )
        return stats


def _workspace_lane_configuration(workspace_lanes, workspace_saturation):
    if isinstance(workspace_lanes, bool) or not isinstance(
        workspace_lanes, (int, np.integer)
    ):
        raise TaichiRuntimeError("Graph workspace_lanes must be an integer")
    workspace_lanes = _graph_slot_capacity(workspace_lanes, "Graph workspace_lanes")
    if workspace_saturation not in ("wait", "raise"):
        raise TaichiRuntimeError("Graph workspace_saturation must be 'wait' or 'raise'")
    return workspace_lanes, workspace_saturation
