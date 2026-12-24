"""Snapshot producer analysis, ordered replay and observation dispatches."""

import numpy as np
from dataclasses import dataclass
from taichi_forge._lib import core as _ti_core
from taichi_forge.lang import impl, kernel_impl
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang._storage_view import DenseNdarrayView, describe_storage
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.lang.util import to_numpy_type
from taichi_forge.types._argument_descriptor import describe_element_type
from taichi_forge.types import ndarray_type
from taichi_forge.types.primitive_types import i32, u32
from taichi_forge.graph._ir import (
    DispatchNode,
    GraphAccess,
    NativeCallNode,
    ObservationNode,
    ResourceEffect,
    RuntimeBinding,
    SequentialRegion,
)
from taichi_forge.graph._construction._arguments import Arg, ArgKind
from taichi_forge.graph._control_flow._control import (
    _BranchArms,
    _CompiledIfGraphNode,
    _CompiledSequentialRegionNode,
    _CompiledSwitchGraphNode,
    _CompiledWhileGraphNode,
    _is_structured_control_node,
)
from taichi_forge.graph._construction._dispatch import _vulkan_bounded_packet_policy
from taichi_forge.graph._construction._dispatch_ir import _compiled_dispatch_ir_nodes, _new_runtime_graph_builder, gen_cpp_kernel
from ._observations import _SKIP_OBSERVATION
from taichi_forge.graph._construction._recording import (
    _effect_publishes_resource,
    _plain_snapshot_segment,
    _record_backend_dispatch,
    _recording_dispatch_ir_nodes,
)
from ._runtime_nodes import _CGraphJITExecutable, _CompiledCGraphNode, _GraphRunContext
from ._storage import GraphOwnedNdarray, _GraphInternalNdarraySpec

_OBSERVATION_PACK_KERNELS = {}

_OBSERVATION_BATCH_KERNELS = {}


class _GraphObservationBuffers(dict):
    """A snapshot slot plus its cold-flattened private packing arguments."""

    def __init__(self, buffers, arguments):
        super().__init__(buffers)
        self.arguments = arguments


def _observation_pack_kernel(dtype):
    key = str(dtype)
    kernel = _OBSERVATION_PACK_KERNELS.get(key)
    if kernel is not None:
        return kernel

    @kernel_impl.kernel
    def pack_scalar_snapshot(
        source: ndarray_type.ndarray(dtype=dtype, ndim=0),
        destination: ndarray_type.ndarray(dtype=dtype, ndim=1),
        index: i32,
    ):
        destination[index] = source[None]

    _OBSERVATION_PACK_KERNELS[key] = pack_scalar_snapshot
    return pack_scalar_snapshot


def _observation_pack_batch_kernel(dtypes, indices):
    """Pack at most four typed scalars in one task without a pointer-table ABI."""
    key = (tuple(str(dtype) for dtype in dtypes), tuple(indices))
    cached = _OBSERVATION_BATCH_KERNELS.get(key)
    if cached is not None:
        return cached
    count = len(dtypes)
    d0, d1, d2, d3 = (*dtypes, *((dtypes[-1],) * (4 - count)))
    i0, i1, i2, i3 = (*indices, *((indices[-1],) * (4 - count)))

    @kernel_impl.kernel
    def pack_snapshot_batch(
        s0: ndarray_type.ndarray(dtype=d0, ndim=0),
        s1: ndarray_type.ndarray(dtype=d1, ndim=0),
        s2: ndarray_type.ndarray(dtype=d2, ndim=0),
        s3: ndarray_type.ndarray(dtype=d3, ndim=0),
        o0: ndarray_type.ndarray(dtype=d0, ndim=1),
        o1: ndarray_type.ndarray(dtype=d1, ndim=1),
        o2: ndarray_type.ndarray(dtype=d2, ndim=1),
        o3: ndarray_type.ndarray(dtype=d3, ndim=1),
    ):
        for _ in range(1):
            o0[i0] = s0[None]
            if impl.static(count > 1):
                o1[i1] = s1[None]
            if impl.static(count > 2):
                o2[i2] = s2[None]
            if impl.static(count > 3):
                o3[i3] = s3[None]

    _OBSERVATION_BATCH_KERNELS[key] = pack_snapshot_batch
    return pack_snapshot_batch


def _ordered_submission_nodes(nodes):
    """Visit ordered sequence children without crossing any control boundary."""
    for node in nodes:
        if isinstance(node, _CompiledSequentialRegionNode):
            yield from _ordered_submission_nodes(node.nodes)
        else:
            yield node


def _snapshot_dispatch_effects(node):
    effects = _recording_dispatch_ir_nodes(node, node.dispatch_count)
    if any(ir.opaque for ir in effects):
        # Sequential action runs retain their conservative definition
        # IR. Recover effects locally only for one-to-one recorded
        # kernels, without changing the selected recipe or control IR.
        sources = getattr(node.compiled_graph, "_physical_jit_execution_sources", ())
        if len(sources) == node.dispatch_count and all(
            source[0] == "dispatch" and source[1] is dispatch.kernel
            and [a.name for a in source[2]] == [a.name for a in dispatch.args]
            for source, dispatch in zip(sources, node.recording_dispatches)
        ):
            effects = _compiled_dispatch_ir_nodes(node.compiled_graph, effects)
    return effects


def _fresh_branch_selector(node, candidates, prove):
    """Recognize a private decision written in full before packet generation."""
    if getattr(node, "_vulkan_branch", None) is None:
        return None
    name = node.predicate if isinstance(node, _CompiledIfGraphNode) else node.selector
    if name not in candidates or name in node._native_branches.recording_runtime_arg_names:
        return None
    # A full store by the final classifier cannot justify rotating an
    # address already consumed by preparation, even inside a loop.
    if any(name in part.recording_runtime_arg_names for part in node._ordered_condition[:-1]):
        return None
    condition = node._submission_condition
    if (not _plain_snapshot_segment(condition) or condition.publication_variant is not None
            or condition.dispatch_count != 1):
        return None
    dispatch, = condition.recording_dispatches
    indices = [i for i, arg in enumerate(dispatch.args) if arg.name == name]
    if len(indices) != 1 or not prove(dispatch.kernel, indices):
        return None
    return name


def _snapshot_control_reads(node, names):
    """Prove reads of an earlier scalar definition at a control boundary."""
    if not names or node._has_nested_control:
        return set()
    if isinstance(node, _CompiledWhileGraphNode):
        if not node.max_iterations:
            packets = (node._condition,)
        elif node._vulkan_structured is not None:
            packets = (node._vulkan_structured,)
        else:
            # CUDA runs the entry check, then zero or more copies of
            # the body and check. Inspect both even on a zero-trip input.
            packets = (node._condition, node._chunks.get(1))
        # These have additional backend uses outside the dispatch effects.
        candidates = names.difference((node.predicate, node.counter, node.status, *node.carried_state))
    elif getattr(node, "_vulkan_branch", None) is not None:
        # Only accept inputs confined to the condition. The indirect
        # sequence includes the selector, packet writers and every arm.
        packets = (node._condition,)
        candidates = names.difference(node._vulkan_branch.recording_runtime_arg_names)
    else:
        return set()
    return _snapshot_packet_reads(packets, candidates)


def _snapshot_arm_reads(node, names):
    """Retain a pre-branch definition for any possible arm, including default."""
    arms = getattr(node, "_native_branches", None)
    if not names or arms is None:
        return set()
    # Inspect all source arms before insertion of Vulkan gates. The
    # selector also has an implicit backend use outside these dispatches.
    selector = node.predicate if isinstance(node, _CompiledIfGraphNode) else node.selector
    candidates = (names & arms.recording_runtime_arg_names) - {selector}
    reads = _snapshot_packet_reads((arms,), candidates)
    shared = reads & node._condition.recording_runtime_arg_names
    if not shared:
        return reads

    # A value can drive the decision and feed the selected arm. Every
    # prefix segment that touches it must agree, including loop bodies
    # even when the current input takes zero iterations.
    proved = set()
    for part in node._ordered_condition or (node._condition,):
        used = shared & part.recording_runtime_arg_names
        if not used:
            continue
        if isinstance(part, _CompiledWhileGraphNode):
            verified = _snapshot_control_reads(part, used)
        else:
            verified = _snapshot_packet_reads((part,), used)
        reads.difference_update(used - verified)
        proved.update(verified)
    return reads - (shared - proved)


def _snapshot_packet_reads(packets, candidates):
    if not candidates:
        return set()
    seen = set()
    for packet in packets:
        if not _plain_snapshot_segment(packet) or packet.publication_variant is not None:
            return set()
        effects = _snapshot_dispatch_effects(packet)
        if len(effects) != packet.dispatch_count:
            return set()
        for dispatch, ir in zip(packet.recording_dispatches, effects):
            for arg in dispatch.args:
                if arg.name in candidates:
                    if not _snapshot_reads_only(ir, arg.name):
                        return set()
                    seen.add(arg.name)
    return seen


def _snapshot_reads_only(ir, name):
    accesses = [e for e in ir.effects if e.resource == name]
    return not ir.opaque and bool(accesses) and all(
        e.runtime_bound and e.access == GraphAccess.READ for e in accesses
    )


def _snapshot_write_targets(dispatch, ir, private, prove):
    """A joint reduction is indivisible. Prove every output together."""
    outputs = {e.resource for e in ir.effects if _effect_publishes_resource(e)}
    if (not outputs or not outputs <= private or ir.opaque
            or any(not e.runtime_bound for e in ir.effects)
            or any(effect != "atomic" for effect in ir.side_effects)):
        return set()
    indices = [i for i, arg in enumerate(dispatch.args) if arg.name in outputs]
    if len(indices) != len(outputs) or {dispatch.args[i].name for i in indices} != outputs:
        return set()
    return outputs if prove(dispatch.kernel, indices) else set()


def _snapshot_scalar_phases(name, events, targets, pinned_inputs):
    """Split an ordered private scalar only at proven complete definitions.

    A snapshot and each reader see the preceding definition. Keep reader
    identities so a display-only chain can release just the definitions it
    consumed. A missing proof invalidates the entire split.
    """
    readers = {}
    sampled = set()
    current = None
    carried = False
    for kind, dispatch, ir in events:
        if kind == "define":
            current = id(dispatch)
            if current in readers or name not in targets(dispatch, ir):
                return None
            readers[current] = set()
        elif current is None:
            # A leading read (including a snapshot) consumes the last
            # definition of the preceding submission, not a later write.
            carried = True
        elif kind == "observe":
            sampled.add(current)
        else:
            # A possible control read never belongs to an optional dispatch.
            readers[current].add(id(dispatch) if dispatch is not None else None)
    if carried:
        if current is None:
            return None
        # The next invocation can have a different capture policy. Keep
        # the final store even on idle steps and never move the address.
        # Earlier complete definitions still have their own reader sets.
        readers[current].add(None)
        pinned_inputs.add(name)
    return {key: users for key, users in readers.items() if key in sampled or users}


def _fixed_snapshot_parameter(arg, fixed):
    # A constant bound at construction needs no per-submit argument
    # validation. Keep public scalars and mismatched declarations live.
    if arg.tag != ArgKind.SCALAR:
        return False
    value = fixed.get(arg.name)
    dtype = str(arg.dtype())
    if type(value) is int:
        return dtype == "i32" and -(1 << 31) <= value < (1 << 31)
    return type(value) is float and dtype == "f32" and abs(value) <= float(np.finfo(np.float32).max)


def _snapshot_only_dispatches(spec, *, fresh=None, omitted=(), replay_readers=False):
    """Return elidable producers and separately mark fresh private storage.

    Only snapshot dependencies are candidates for elision. A mandatory
    intermediate may use the capture's frame without being read back.
    """
    prove = getattr(_ti_core, "_graph_overwrites_snapshot_scalars", None)
    if prove is None or not spec.fixed_runtime_args:
        return set()

    # Materialization shares allocations by declaration identity. An alias
    # under another internal name invalidates a symbol-only use count.
    # Equal immutable launch constants do not alias scalar storage.
    arrays = [v for v in spec.fixed_runtime_args.values() if isinstance(v, _GraphInternalNdarraySpec)]
    if len({id(v) for v in arrays}) != len(arrays):
        return set()
    private = {
        name for name, storage in spec.fixed_runtime_args.items()
        if isinstance(storage, GraphOwnedNdarray) and not storage.shape
    }
    # Count every occurrence, including opaque readers and repeated bindings.
    # Any observation before a write can expose the previous invocation.
    first_snapshot = {}
    vulkan_control = spec.structured_control_count > 0 and impl.current_cfg().arch == _ti_core.Arch.vulkan
    sampled_control = spec.structured_control_count == 1 or (
        spec.structured_control_count == 2 and spec.structured_while_count == 1
        and spec.telemetry_loops[0].masked_execution
    )
    # A mandatory reader rules out elision, but need not keep the previous
    # invocation's allocation live. Track first use separately from liveness.
    first_use = {}
    non_readers = set()
    # Apply the same overwrite proof to plain, guarded and conditional
    # schedules. A control use without read-only evidence removes the
    # scalar below, including every use inside an ordered decision.
    phases = {name: [] for name in private} if fresh is not None else {}
    selectors = set()
    pinned_inputs = set()
    arm_inputs = set()
    checked = {}
    uses = {}
    records = []
    for position, node in enumerate(_ordered_submission_nodes(spec.nodes)):
        if isinstance(node, _CompiledObservationGraphNode):
            for name in node.runtime_arg_names:
                first_snapshot.setdefault(name, position)
                if name in phases:
                    phases[name].append(("observe", None, None))
            continue
        if _is_structured_control_node(node):
            # Every possible use keeps the producer live. Only a proved
            # read after a definition can share that invocation's frame.
            names = node.recording_runtime_arg_names
            # The condition prefix always executes, including each initial
            # loop check. A body or an arm may never validate its arguments.
            # Retain the binding object identity, not just its public name.
            for part in getattr(node, "_ordered_condition", ()):
                source = part._condition if isinstance(part, _CompiledWhileGraphNode) else part
                if _plain_snapshot_segment(source):
                    for item in source.recording_dispatches:
                        for arg in item.args:
                            checked.setdefault(id(arg), position)
            if phases:
                selector = _fresh_branch_selector(node, phases.keys() - first_snapshot.keys(), prove)
                if selector is not None:
                    selectors.add(selector)
            inputs = names & first_use.keys() & phases.keys()
            reads = _snapshot_control_reads(node, inputs)
            arm_reads = _snapshot_arm_reads(node, inputs)
            # A condition or a possibly untaken arm can be the first
            # reader of the preceding submission. Check those arguments
            # separately so an unknown one cannot weaken an existing proof.
            leading = (names & phases.keys()) - first_use.keys()
            carried = _snapshot_control_reads(node, leading) | _snapshot_arm_reads(node, leading)
            # The Vulkan gates use only the selector and launch shapes.
            # A scalar read by the original arms can follow its definition
            # if the entire choice is recorded with that same frame.
            pinned = set(carried)
            if vulkan_control and getattr(node, "_vulkan_branch", None) is not None:
                arm_inputs.update(arm_reads)
            else:
                pinned.update(arm_reads)
            if not vulkan_control:
                pinned.update(reads)
            pinned_inputs.update(pinned)
            non_readers.update(pinned)
            reads.update(arm_reads, carried)
            for name in names:
                if name not in reads:
                    non_readers.add(name)
                    phases.pop(name, None)
                elif name in phases:
                    phases[name].append(("read", None, None))
                uses[name] = uses.get(name, 0) + 1
            continue
        effects = _snapshot_dispatch_effects(node)
        for dispatch, ir in zip(node.recording_dispatches, effects):
            records.append((position, dispatch, ir))
            for arg in dispatch.args:
                name = arg.name
                if name in private:
                    read = _snapshot_reads_only(ir, name)
                    if name not in first_use:
                        first_use[name] = dispatch
                    elif first_use[name] is dispatch or not read:
                        non_readers.add(name)
                    if name in phases:
                        phases[name].append(("read" if read else "define", dispatch, ir))
                uses[name] = uses.get(name, 0) + 1

    # Count before any elision. Only the branch itself may reference
    # this selector, apart from observations after its full definition.
    if selectors:
        fresh.update(name for name in selectors if uses[name] == 1)

    # Each native proof lowers a kernel. Share it across all outputs
    # of this dispatch, including failed proofs.
    targets_by_dispatch = {}

    def targets(dispatch, ir):
        key = id(dispatch)
        if key not in targets_by_dispatch:
            targets_by_dispatch[key] = _snapshot_write_targets(dispatch, ir, phases.keys(), prove)
        return targets_by_dispatch[key]

    # A joint dispatch may reuse one destination while each of its
    # siblings is written just once. Account for all of their readers
    # in the same decision, including reads after the reused value dies.
    # A single-write sibling cannot connect to another writer. Repeated
    # destinations are all roots, so one pass covers the entire group.
    tracked = set()
    for name in non_readers & phases.keys():
        writes = [(d, ir) for kind, d, ir in phases[name] if kind == "define"]
        if len(writes) > 1:
            tracked.add(name)
            for dispatch, ir in writes:
                tracked.update(targets(dispatch, ir))

    definitions = {}
    for name in tracked:
        split = _snapshot_scalar_phases(name, phases[name], targets, pinned_inputs)
        if split is not None:
            fresh.add(name)
            for key, users in split.items():
                definitions.setdefault(key, {})[name] = users

    # Release inputs backwards from snapshots. A repeated destination
    # needs every reader of this particular value to be optional. A write
    # with no reader or snapshot is outside this proof.
    needed_by_snapshot = set(first_snapshot)
    candidates = {}
    retained = set()
    for position, dispatch, ir in reversed(records):
        key = id(dispatch)
        outputs = {e.resource for e in ir.effects if _effect_publishes_resource(e)}
        if key in definitions:
            readers = definitions[key]
            if outputs == readers.keys() and all(users <= candidates.keys() for users in readers.values()):
                candidates[key] = outputs
        elif (
            outputs and outputs <= private
            and not ir.opaque
            and all(effect.runtime_bound for effect in ir.effects)
            and all(effect == "atomic" for effect in ir.side_effects)
            and all(first_snapshot.get(name, position + 1) > position for name in outputs)
        ):
            sampled = outputs <= needed_by_snapshot
            sole_use = all(uses.get(name) == 1 for name in outputs)
            optional = sampled and sole_use
            # A current reader can keep a sampled definition live without
            # carrying its old value. CUDA can use this proof for one loop
            # or a loop with a terminal choice. Rotation still requires an
            # admitted recording. Vulkan also supports unsampled inputs.
            rotate = (
                not sole_use and fresh is not None
                and (vulkan_control or (sampled and (sampled_control or replay_readers)))
                and not outputs & non_readers and all(first_use.get(name) is dispatch for name in outputs)
            )
            indices = [i for i, arg in enumerate(dispatch.args) if arg.name in outputs]
            overwritten = (rotate or optional) and prove(dispatch.kernel, indices)
            if overwritten and rotate:
                fresh.update(outputs)
            if overwritten and optional:
                candidates[key] = outputs
        if key in candidates:
            for arg in dispatch.args:
                if arg.name in private and arg.name not in outputs:
                    uses[arg.name] -= 1
                    needed_by_snapshot.add(arg.name)
        elif key not in omitted:
            # A guarded publication can remove this prepare. It cannot
            # vouch for validation of an idle probe's public inputs.
            retained.update(id(arg) for arg in dispatch.args)

    # Check public input validation against the final mandatory commands,
    # regardless of where they occur. If a command must stay to validate a
    # binding, restore its private dependencies too. Do not let two optional
    # commands vouch for each other merely because they share an input.
    required = set()
    skip = set()
    for position, dispatch, _ in reversed(records):
        key = id(dispatch)
        outputs = candidates.get(key)
        if not outputs:
            continue
        # A reader restored for validation only restores the definition
        # it used, never earlier or later writes to the same address.
        if key in definitions:
            live = any(not users <= skip for users in definitions[key].values())
        else:
            live = bool(outputs & required)
        if live or any(
            arg.name not in private and id(arg) not in retained and checked.get(id(arg), position) >= position
            and not _fixed_snapshot_parameter(arg, spec.fixed_runtime_args)
            for arg in dispatch.args
        ):
            required.update(arg.name for arg in dispatch.args if arg.name in private)
        else:
            skip.add(key)
    # An ordered solve and the selected arm remain even if every plain
    # dispatch outside the branch only computes display data.
    if len(skip) == len(records) and not any(
        getattr(node, "_ordered_condition", ()) for node in spec.structured_control_roots
    ):
        return set()
    if fresh is not None:
        spec._has_optional_phase = not definitions.keys().isdisjoint(skip)
        for key in skip:
            fresh.update(candidates[key])
        fresh.difference_update(pinned_inputs)
        # Keep the general proof independent of branch recording. Only
        # the final Vulkan schedule can certify the uses in gated arms.
        if arm_inputs:
            spec._fresh_arm_inputs = fresh & arm_inputs
            fresh.difference_update(arm_inputs)
    return skip


def _generated_control_names(node):
    branch = getattr(node, "_vulkan_branch", None)
    names = set()
    if branch is not None:
        names.update(branch.fixed_runtime_args.keys() - node._native_branches.recording_runtime_arg_names
                     - node._condition.recording_runtime_arg_names)
    if isinstance(node, _CompiledWhileGraphNode) and node._predicate_submission and node._submission_counter:
        names.add(node._submission_counter)
    # A semantic parent projects the same declaration through every
    # containing sequence, including an enclosing branch condition.
    for _, children in node._definition_children:
        for child in children:
            names.update(name for name in _generated_control_names(child)
                         if name in node.fixed_runtime_args
                         and node.fixed_runtime_args[name] is child.fixed_runtime_args[name])
    return names


def _snapshot_storage_bindings(spec):
    # Immutable arguments belong to every invocation, never to the
    # rotating scratch frame. Keep them in the prepared binding map.
    return {k: v for k, v in spec.fixed_runtime_args.items() if type(v) not in (int, float)}


def _control_probe_bindings(spec):
    """Keep branch-local packets on the canonical ordered device stream."""
    fixed = _snapshot_storage_bindings(spec)
    if all(isinstance(v, GraphOwnedNdarray) for v in fixed.values()):
        return fixed
    if impl.current_cfg().arch != _ti_core.Arch.vulkan:
        return None
    # Of the remaining storage, exclude only fully published nonexclusive
    # packets generated by the lowering, never a user array.
    generated = set()
    for node in spec.structured_control_roots:
        generated.update(_generated_control_names(node))
    frame = {}
    for name, value in fixed.items():
        if isinstance(value, GraphOwnedNdarray):
            frame[name] = value
        elif name not in generated or type(value) is not _GraphInternalNdarraySpec or value.exclusive_submission:
            return None
    return frame


def _optional_control_segments(spec):
    """Map each affected segment to its ordered payload, or None for pure probes."""
    if (
        not spec.supports_native_structured_submission
        or not spec.observation_count
        or spec.native_count
        or spec.temporary_actions
        or spec.lifetime_leases
        or any(node._has_nested_control and not getattr(node, "_ordered_condition", ())
               for node in spec.structured_control_roots)
        or getattr(spec, "_complete_recipe_id", None) is not None
        or impl.current_cfg().arch not in (_ti_core.Arch.cuda, _ti_core.Arch.vulkan)
    ):
        return {}
    frame = _control_probe_bindings(spec)
    if frame is None:
        return {}
    if not frame and (spec.publication_guard is not None or spec.exclusive_provider_submission
                      or getattr(spec, "_storage_plans", ())):
        return {}
    segments = []
    for node in _ordered_submission_nodes(spec.nodes):
        if isinstance(node, _CompiledObservationGraphNode) or _is_structured_control_node(node):
            continue
        if not _plain_snapshot_segment(node) or node.publication_variant is not None:
            return {}
        segments.append(node)
    spec._probe_bindings = frame
    # Recording across an observation does not require eliding any
    # producer. Keep this independent of the liveness proof below.
    spec._decision_runs = _decision_runs(spec.nodes)
    if not frame:
        # An application can own every counter. Preserve all public writes,
        # including the final value on submissions without a display.
        return {}
    return _snapshot_segment_variants(spec, segments)


def _snapshot_segment_variants(spec, segments):
    skip = _snapshot_only_dispatches(spec, fresh=spec._fresh_snapshot_outputs)
    variants = {}
    for node in segments:
        effects = _recording_dispatch_ir_nodes(node, node.dispatch_count)
        kept = [(d, ir) for d, ir in zip(node.recording_dispatches, effects) if id(d) not in skip]
        if len(kept) == node.dispatch_count:
            continue
        if not kept:
            variants[node] = None
            continue
        builder = _new_runtime_graph_builder(())
        names = {arg.name for d, _ in kept for arg in d.args}
        for dispatch, ir in kept:
            builder.dispatch(dispatch.kernel, dispatch.args, ir.dispatch_label)
        variants[node] = _CompiledCGraphNode(
            builder.compile(), len(kept), names,
            SequentialRegion(tuple(ir for _, ir in kept), name="snapshot_payload"),
            recording_dispatches=tuple(d for d, _ in kept),
            fixed_runtime_args={key: value for key, value in node.fixed_runtime_args.items() if key in names},
        )
    return variants


def _decision_runs(nodes):
    """Maximal ordinary runs in a submission containing a device choice."""
    if not any(isinstance(n, (_CompiledIfGraphNode, _CompiledSwitchGraphNode)) for n in nodes):
        return ()
    runs = []
    start = 0
    for end in range(len(nodes) + 1):
        if end < len(nodes) and isinstance(nodes[end], (_CompiledCGraphNode, _CompiledObservationGraphNode)):
            continue
        run = tuple(nodes[start:end])
        if (any(isinstance(n, _CompiledObservationGraphNode) for n in run)
                and any(isinstance(n, _CompiledCGraphNode) for n in run)):
            runs.append(run)
        start = end + 1
    if impl.current_cfg().arch == _ti_core.Arch.cuda:
        # A separate capture before the decision delayed completion on
        # CUDA despite cheaper host submission. Keep the existing suffix.
        return _decision_suffix(nodes, runs)
    return tuple(runs)


def _decision_suffix(nodes, runs):
    if not runs or runs[-1][-1] is not nodes[-1]:
        return ()
    preceding = nodes[len(nodes) - len(runs[-1]) - 1]
    return (runs[-1],) if isinstance(preceding, (_CompiledIfGraphNode, _CompiledSwitchGraphNode)) else ()


@dataclass(frozen=True)
class _VulkanChoiceRecording:
    # Submission steps through the WHILE, including its initial condition
    # and every repeated test. Only the following commands are combined.
    prefix: tuple
    commands: tuple

    def capture_runs(self, steps, runs):
        # Keep earlier top-level runs with their existing cache owners.
        # Rebuild only the tail using this instance's _BranchArms wrapper.
        before = [run for run in runs if run[-1] in self.prefix]
        return (*before, steps[len(self.prefix):])


def _vulkan_choice_recording(spec):
    """Expand an already lowered choice for recording only, never for liveness."""
    if (impl.current_cfg().arch != _ti_core.Arch.vulkan or impl.current_cfg().debug
            or spec.structured_control_count not in (1, 2) or not spec._decision_runs
            or spec.publication_guard is not None or spec.exclusive_provider_submission
            or getattr(spec, "_storage_plans", ())):
        return None
    ordinary = (_CompiledCGraphNode, _CompiledObservationGraphNode)
    if any(not isinstance(n, ordinary) and not _is_structured_control_node(n) for n in spec.nodes):
        return None
    steps = tuple(_device_submission_nodes(spec.nodes))
    prefix = ()
    if spec.structured_control_count == 2:
        loops = [n for n in steps if isinstance(n, _CompiledWhileGraphNode)]
        if len(loops) != 1 or loops[0]._has_nested_control or loops[0].lowering_mode != "auto":
            return None
        end = steps.index(loops[0]) + 1
        prefix, steps = steps[:end], steps[end:]
        if (not all(isinstance(n, ordinary) for n in prefix[:-1])
                or not any(isinstance(n, _CompiledObservationGraphNode) for n in steps)):
            return None

    choices = [n for n in steps if not isinstance(n, ordinary)]
    if len(choices) != 1:
        return None
    marker, = choices
    index = steps.index(marker)
    before, after = steps[:index], steps[index + 1:]
    if not any(isinstance(n, _CompiledCGraphNode) for n in after):
        return None
    if isinstance(marker, _BranchArms):
        # The entire ordered condition is already present in the steps.
        # Re-evaluating it here could advance the simulation a second time.
        choice = marker.branch
        condition = ()
    elif isinstance(marker, (_CompiledIfGraphNode, _CompiledSwitchGraphNode)):
        choice = marker
        if (choice._has_nested_control or not _plain_snapshot_segment(choice._condition)
                or choice._condition.publication_variant is not None
                or not prefix and not any(isinstance(n, _CompiledCGraphNode) for n in before)):
            return None
        condition = (choice._condition,)
    else:
        return None
    if (choice.lowering_mode != "auto" or choice._vulkan_branch is None
            or choice._vulkan_branch.publication_variant is not None
            or not _plain_snapshot_segment(choice._vulkan_branch, allow_packets=True)):
        return None
    # Publish all packets before any selected command can change the selector.
    return _VulkanChoiceRecording(prefix, (*before, *condition, choice._vulkan_branch, *after))


def _ordered_idle_tail(spec, variants):
    recording = _vulkan_choice_recording(spec)
    if recording:
        members, combined = _join_idle_segments(spec, recording.commands, variants, choice=True)
        owners = tuple(n for n in members if n in spec.nodes)
        if combined is not None and owners:
            spec._choice_recording = recording
            return owners, combined
    suffix = _decision_suffix(spec.nodes, spec._decision_runs)
    if not suffix:
        return (), None
    return _join_idle_segments(spec, suffix[0], variants)


def _same_snapshot_binding(spec, first, arg, *, choice=False):
    if first is arg:
        return True
    # A flat recording can spell the same public scalar array again
    # in another segment. Keep both declarations on the dispatches.
    # This never promotes a binding to checked for producer elision.
    return (
        (choice or not spec.structured_control_count) and first.name == arg.name and arg.name not in spec.fixed_runtime_args
        and first.tag == arg.tag == ArgKind.NDARRAY
        and first.field_dim == arg.field_dim == 0
        and not first.element_shape and not arg.element_shape
        and first.dtype() == arg.dtype() and first.needs_grad == arg.needs_grad
    )


def _join_idle_segments(spec, tail, variants, *, choice=False):
    members = []
    for node in tail:
        if isinstance(node, _CompiledObservationGraphNode):
            continue
        payload = variants.get(node, node)
        if payload is not None:
            if not _plain_snapshot_segment(payload, allow_packets=choice) or payload.publication_variant is not None:
                return (), None
            # Use the instance's prepared frame, never materialize another
            # copy of a private count shared with an earlier decision.
            if any(spec.fixed_runtime_args.get(key) is not value for key, value in payload.fixed_runtime_args.items()):
                return (), None
            members.append(node)
    if len(members) < 2:
        return (), None
    arguments = {}
    commands = []
    for node in members:
        payload = variants.get(node, node)
        effects = _recording_dispatch_ir_nodes(payload, payload.dispatch_count)
        for dispatch, ir in zip(payload.recording_dispatches, effects):
            if not isinstance(ir, DispatchNode):
                return (), None
            args = dispatch.args
            if dispatch.dispatch_packet is not None:
                args = (*args, dispatch.dispatch_packet)
            for arg in args:
                if not _same_snapshot_binding(spec, arguments.setdefault(arg.name, arg), arg, choice=choice):
                    return (), None
            commands.append((dispatch, ir))
    builder = _new_runtime_graph_builder(())
    for dispatch, ir in commands:
        _record_backend_dispatch(builder, None, dispatch, ir)
    combined = _CompiledCGraphNode(
        builder.compile(), len(commands), arguments.keys(),
        SequentialRegion(tuple(ir for _, ir in commands), name="idle_tail"),
        recording_dispatches=tuple(d for d, _ in commands),
        fixed_runtime_args={key: spec.fixed_runtime_args[key] for key in arguments if key in spec.fixed_runtime_args},
    )
    return tuple(members), combined


def _plain_idle_payload(spec, capacity):
    """Large snapshot rings can still replay work that touches no slot."""
    if (
        capacity <= 4 or not spec.observation_count or spec.structured_control_count
        or spec.native_count or spec.temporary_actions or spec.lifetime_leases
        or spec.publication_guard is not None or spec.exclusive_provider_submission
        or getattr(spec, "_storage_plans", ()) or getattr(spec, "_complete_recipe_id", None) is not None
        or impl.current_cfg().arch not in (_ti_core.Arch.cuda, _ti_core.Arch.vulkan)
    ):
        return {}
    frame = _snapshot_storage_bindings(spec)
    if any(not isinstance(value, GraphOwnedNdarray) for value in frame.values()):
        return {}
    segments = [n for n in spec.nodes if not isinstance(n, _CompiledObservationGraphNode)]
    if not segments or any(not _plain_snapshot_segment(n) or n.publication_variant is not None for n in segments):
        return {}
    spec._probe_bindings = frame
    variants = _snapshot_segment_variants(spec, segments) if frame else {}
    spec._idle_tail = _join_idle_segments(spec, segments, variants)
    return variants


def _record_snapshot(capture, node, reserved, index):
    """Record the existing pack kernels with collision-free private names."""
    remap = dict(node._pack_inputs)
    private = {}
    for kernel, args, label in node._pack_dispatches:
        for arg in args:
            if arg.name in remap:
                continue
            key = f"__ti_snapshot_{index}_{arg.name}"
            while key in reserved:
                key += "_"
            reserved.add(key)
            private[key] = arg.name
            remap[arg.name] = (
                Arg(ArgKind.SCALAR, key, arg.dtype())
                if arg.tag == ArgKind.SCALAR
                else Arg(ArgKind.NDARRAY, key, arg.dtype(), ndim=1)
            )
        capture.dispatch(kernel, tuple(remap[arg.name] for arg in args), label)
    return tuple(private.items())


class _OrderedCapture(_CGraphJITExecutable):
    """Pack in source order with a cache protected by the workspace or snapshot slot."""

    @classmethod
    def try_create(cls, spec, nodes, capacity):
        exclusive = any(value.exclusive_submission for value in spec._probe_bindings.values())
        # A canonical exclusive frame protects one patchable recording.
        # Otherwise let each admitted snapshot slot protect its own replay.
        # Use the same bound as plain replay. Do not rotate private values.
        if spec.structured_control_count:
            if exclusive:
                if spec._fresh_snapshot_outputs == spec._probe_bindings.keys():
                    return None
            elif not spec._choice_recording and not 1 <= capacity <= 4:
                return None
        elif capacity <= 4 or impl.current_cfg().arch != _ti_core.Arch.vulkan:
            return None

        # The idle proof never inspected omitted commands or packing
        # sources for redeclarations. Check the complete recording too.
        declarations = {}
        choice = spec._choice_recording if nodes[-1] is spec.nodes[-1] else None
        recording = choice.commands if choice else nodes
        for node in recording:
            if isinstance(node, _CompiledObservationGraphNode):
                args = (arg for _, arg in node._pack_inputs)
            else:
                args = (arg for dispatch in node.recording_dispatches for arg in dispatch.args)
            for arg in args:
                if not _same_snapshot_binding(spec, declarations.setdefault(arg.name, arg), arg,
                                              choice=bool(choice)):
                    return None
        capture = cls(recording, set(spec.runtime_arg_names).union(spec.fixed_runtime_args), exclusive)
        capture.includes_choice = bool(choice)
        if choice:
            capture.members = tuple(n for n in capture.members if n in spec.nodes)
        return capture

    def __init__(self, nodes, reserved, exclusive):
        builder = _new_runtime_graph_builder(())
        self.members = tuple(n for n in nodes if isinstance(n, _CompiledCGraphNode))
        self.snapshots = []
        for node in nodes:
            if isinstance(node, _CompiledObservationGraphNode):
                bindings = _record_snapshot(builder, node, reserved, len(self.snapshots))
                self.snapshots.append((node, bindings))
            else:
                effects = _recording_dispatch_ir_nodes(node, node.dispatch_count)
                for dispatch, ir in zip(node.recording_dispatches, effects):
                    _record_backend_dispatch(builder, node.parallel_backend, dispatch, ir)
        super().__init__(builder.compile())
        self.slot_caches = None if exclusive else {}

    def accepts_slot(self):
        # Never evict or rebind a recording whose slot may still be held.
        # Other slots keep their original segmented submission.
        buffers = self.snapshots[0][0]._active_buffers
        return buffers is not None and buffers is not _SKIP_OBSERVATION and (
            self.slot_caches is None or len(self.slot_caches) < 4 or id(buffers) in self.slot_caches
        )

    def run(self, context, temporaries=None):
        frame = _snapshot_arguments(context.flattened_args(), self.snapshots)
        if self.slot_caches is not None:
            self._jit_cache = _snapshot_cache(self.slot_caches, self.snapshots, initial=self._jit_cache)
        self.compiled_graph.jit_run_cached(context.compile_config(), frame, self._jit_cache)

    def invalidate_runtime(self, preserve_executables=False):
        caches = self.slot_caches.values() if self.slot_caches else (self._jit_cache,)
        _invalidate_snapshot_caches(caches, preserve_executables)

    def _selected_stats(self, diagnostic):
        result = super()._selected_stats(diagnostic)
        for cache in (self.slot_caches or {}).values():
            if cache is not self._jit_cache:
                self._include_other_cache(result, cache._debug_graph_stats(diagnostic))
        return result


def _invalidate_snapshot_caches(caches, preserve_executables):
    for cache in caches:
        if preserve_executables:
            cache.retire_snode_tree_runtime_state()
        else:
            cache.clear_runtime_state()


def _snapshot_cache(caches, snapshots, *, shared=False, initial=None):
    # All observations of one submission use the same arena slot. Its
    # buffers have stable identities for the lifetime of this instance.
    slot = 0 if shared else id(snapshots[0][0]._active_buffers)
    cache = caches.get(slot)
    if cache is None:
        cache = initial if not caches and initial is not None else _ti_core.CompiledGraphJITCache()
        caches[slot] = cache
    return cache


def _snapshot_arguments(frame, snapshots):
    frame = dict(frame)
    for node, bindings in snapshots:
        arguments = node._active_buffers.arguments
        for key, source in bindings:
            frame[key] = arguments[source]
    return frame


def _ordered_indirect_observations(spec, capacity):
    """Admit recorded Vulkan dispatches without dropping any payload commands."""
    if (
        impl.current_cfg().arch != _ti_core.Arch.vulkan or capacity > 4 or not spec.fixed_runtime_args
        # The spec validates binding owners and publication guards before
        # replay. Provider workspaces still require the original executor.
        or spec.temporary_actions or spec.exclusive_provider_submission
        or getattr(spec, "_storage_plans", ())
    ):
        return False
    packets = set()
    for node in spec.nodes:
        if isinstance(node, _CompiledObservationGraphNode):
            continue
        if (
            not isinstance(node, _CompiledCGraphNode)
            or node.parallel_dispatch_groups or node.composer_applied_groups
            or not node.recording_dispatches or len(node.recording_dispatches) != node.dispatch_count
            or node.recording_operations or node.derived_runtime_arg_names
            or len(node.native_action_manifests) != node.source_native_count
        ):
            return False
        for action in node.native_action_manifests:
            if (
                action.execution_kind != "kernel_dispatch" or action.opaque or action.synchronization
                or action.synchronization_domain != "runtime_ordered" or action.update_policy != "immutable"
            ):
                return False
        for command in node.recording_dispatches:
            if any(arg.tag not in (ArgKind.NDARRAY, ArgKind.SCALAR) for arg in command.args):
                return False
            if command.dispatch_packet is not None:
                packets.add(command.dispatch_packet.name)
    if not packets or _vulkan_bounded_packet_policy()[0] != "auto":
        return False
    return all(
        type(value) is _GraphInternalNdarraySpec and value.dtype == u32 and value.shape in ((3,), (4,))
        and not value.exclusive_submission and not value.shape_bindings
        for value in (spec.fixed_runtime_args.get(key) for key in packets)
    ) and all(
        key in packets or type(value) is int or (isinstance(value, GraphOwnedNdarray) and not value.shape_bindings)
        for key, value in spec.fixed_runtime_args.items()
    )


def _indirect_snapshot_producers(spec, omitted):
    """Separate private observations from the ordered launch packets."""
    frame = {k: v for k, v in spec.fixed_runtime_args.items() if isinstance(v, GraphOwnedNdarray)}
    if (not frame or spec.native_execution_observer_leases
            or spec.binding_plan.static_fast_path_blockers != ("lane_fixed_bindings",)):
        return set()
    # Only ordinary kernels can define a fresh frame. An indirect
    # consumer may run zero lanes, so only its proven reads qualify.
    # Keep provider commands, binding checks and packets mandatory.
    for node in spec.nodes:
        if isinstance(node, _CompiledObservationGraphNode):
            continue
        effects = _recording_dispatch_ir_nodes(node, node.dispatch_count)
        for command, ir in zip(node.recording_dispatches, effects):
            if not isinstance(ir, (DispatchNode, NativeCallNode)):
                return set()
            private = {arg.name for arg in command.args if arg.name in frame}
            private.update(effect.resource for effect in ir.effects if effect.resource in frame)
            if not private:
                continue
            if not isinstance(ir, DispatchNode) or ir.synchronization or id(command) in omitted:
                return set()
            if command.dispatch_packet is not None or ir.bounded_domain is not None:
                if not all(_snapshot_reads_only(ir, name) for name in private):
                    return set()
    spec._probe_bindings = frame
    return _snapshot_only_dispatches(spec, fresh=spec._fresh_snapshot_outputs, omitted=omitted, replay_readers=True)


class _ObservationReplay:
    """Record an ordered payload with and without its inline snapshot dispatches."""

    @classmethod
    def try_create(cls, spec, capacity):
        if (
            not spec.observation_count
            or impl.current_cfg().arch not in (_ti_core.Arch.cuda, _ti_core.Arch.vulkan)
            or getattr(spec, "_complete_recipe_id", None) is not None
        ):
            return None
        # An entry observation reads the previous generation before reset.
        # The indirect replay validates every command and records each pack
        # in place, including any before the first payload dispatch.
        if _ordered_indirect_observations(spec, capacity):
            omit = set()
            if spec.publication_guard is not None:
                # A successful frame-wide guard certifies precisely the
                # prepares omitted by the original mixed regions. Preserve
                # every intervening reader and pack at its recorded position.
                omit = {
                    id(node.recording_dispatches[index])
                    for node in spec.nodes
                    if isinstance(node, _CompiledCGraphNode) and node.publication_variant is not None
                    for index in node.publication_variant.skipped_indices
                }
            skip = _indirect_snapshot_producers(spec, omit)
            replay = cls(spec, skip, False)
            replay.indirect_probes = bool(spec._fresh_snapshot_outputs)
            if omit:
                replay._published = cls(spec, skip, False, omit=omit)
            return replay
        if isinstance(spec.nodes[0], _CompiledObservationGraphNode):
            # The remaining entry path requires a plain payload. An
            # observation alone has nothing to replay when unsampled.
            if (not any(isinstance(node, _CompiledCGraphNode) for node in spec.nodes)
                    or spec.native_count or spec.temporary_actions or spec.lifetime_leases
                    or spec.publication_guard is not None or spec.exclusive_provider_submission
                    or getattr(spec, "_storage_plans", ())):
                return None
        elif not isinstance(spec.nodes[0], _CompiledCGraphNode):
            return None
        frame = _snapshot_storage_bindings(spec)
        if any(not isinstance(v, GraphOwnedNdarray) for v in frame.values()):
            return None
        if any(
            not isinstance(node, _CompiledObservationGraphNode) and not _plain_snapshot_segment(node)
            for node in spec.nodes
        ):
            return None
        # An exclusive private probe already orders captures. For large
        # rings, patch a single capture cache under that lease instead of
        # allocating one replay per slot. Keep unrelated graphs segmented.
        shared_capture = capacity > 4
        if shared_capture and not any(v.exclusive_submission for v in frame.values()):
            return None
        spec._probe_bindings = frame
        # A hand-guarded schedule can have the same ordered inputs and
        # current readers as a device choice. Check single definitions as
        # well as repeated writes before assigning any slot-local storage.
        mixed_frame = (
            impl.current_cfg().arch == _ti_core.Arch.vulkan and 1 < capacity <= 4
            and any(v.exclusive_submission for v in frame.values())
            and any(not v.exclusive_submission for v in frame.values())
        )
        skip = _snapshot_only_dispatches(spec, fresh=spec._fresh_snapshot_outputs, replay_readers=mixed_frame)
        if shared_capture and not skip:
            return None
        return cls(spec, skip, shared_capture)

    def __init__(self, spec, skip, shared_capture, *, omit=()):
        self._published = None
        self.indirect_probes = False
        self._publication_skips = len(omit)
        self._reused_publication = False
        self.capturing = False
        # Keep source order, including snapshots between two writes. Never
        # introduce new map fusion or use the public name of a slot binding.
        capture = _new_runtime_graph_builder(())
        payload = _new_runtime_graph_builder(())
        reserved = set(spec.runtime_arg_names).union(spec.fixed_runtime_args)
        self.snapshots = []
        self.shared_capture = shared_capture
        self.skipped_producers = len(skip)
        self.payload_private_names = None
        if skip:
            self.payload_private_names = set(spec._probe_bindings).intersection(
                arg.name
                for node in spec.nodes if isinstance(node, _CompiledCGraphNode)
                for dispatch in node.recording_dispatches if id(dispatch) not in skip
                for arg in dispatch.args
            )
        for node in spec.nodes:
            if isinstance(node, _CompiledCGraphNode):
                effects = _recording_dispatch_ir_nodes(node, node.dispatch_count)
                for dispatch, ir in zip(node.recording_dispatches, effects):
                    if omit and id(dispatch) in omit:
                        continue
                    _record_backend_dispatch(capture, node.parallel_backend, dispatch, ir)
                    if id(dispatch) not in skip:
                        _record_backend_dispatch(payload, node.parallel_backend, dispatch, ir)
                continue
            private = _record_snapshot(capture, node, reserved, len(self.snapshots))
            self.snapshots.append((node, private))
        self.graphs = (payload.compile(), capture.compile())
        # A snapshot ring rotates its destinations even with fixed payload
        # bindings. Reusing one cache would patch the entire replay each step.
        self.payload_cache = _ti_core.CompiledGraphJITCache()
        self.capture_caches = {}
        self.selected = self.payload_cache

    def run(self, context, temporaries=None):
        frame = context.flattened_args()
        reuse = self._published is not None and context.reuse_publications
        plan = self._published if reuse else self
        capture = plan.snapshots[0][0]._active_buffers is not _SKIP_OBSERVATION
        if capture:
            frame = _snapshot_arguments(frame, plan.snapshots)
            cache = _snapshot_cache(plan.capture_caches, plan.snapshots, shared=plan.shared_capture)
        else:
            cache = plan.payload_cache
        plan.graphs[capture].jit_run_cached(context.compile_config(), frame, cache)
        self.selected = cache
        self.capturing = capture
        self._reused_publication = reuse

    @property
    def caches(self):
        other = self._published.caches if self._published is not None else ()
        return (self.payload_cache, *self.capture_caches.values(), *other)

    def invalidate_runtime(self, preserve_executables=False):
        _invalidate_snapshot_caches(self.caches, preserve_executables)

    def _stats(self, diagnostic):
        selected = self.selected._debug_graph_stats(diagnostic)
        selected["snapshot_producer_skips"] = 0 if self.capturing else self.skipped_producers
        if self._reused_publication:
            selected["publication_prepare_skips"] = self._published._publication_skips
        for cache in self.caches:
            if cache is self.selected:
                continue
            other = cache._debug_graph_stats(diagnostic)
            if other["known_compiled_dispatches"]:
                selected["diagnostics_counters_complete"] = False
            for key in ("known_persistent_argument_bytes", "known_deferred_host_argument_bytes"):
                selected[key] += other[key]
        return selected

    @property
    def debug_graph_stats(self):
        return self._stats(True)

    @property
    def snapshot_graph_stats(self):
        return self._stats(False)

    def execution_definition(self, definition):
        # One physical replay. Preserve logical observations for attribution
        # without counting the packing tasks again.
        nodes = definition["nodes"]
        start = next(i for i, node in enumerate(nodes) if node["kind"] == "cgraph")
        plan = self._published if self._reused_publication else self
        payload = dict(
            nodes[start],
            dispatch_count=definition["dispatch_count"],
            physical_dispatch_count=plan.graphs[self.capturing]._composer_stats["physical_dispatches"],
            dependency_info=definition["dependency_info"],
            runtime_arg_count=definition["runtime_arg_count"],
        )
        observations = tuple(
            dict(node, skipped=not self.capturing)
            for node in nodes if node["kind"] == "observation"
        )
        return dict(definition, nodes=(*observations[:start], payload, *observations[start:]))


class _CompiledObservationGraphNode:
    needs_runtime_args = True
    snode_tree_dependencies = frozenset()
    snode_tree_dependency_info = frozenset()
    source_native_count = 0
    region_kind = "observation"

    def __init__(self, values, name):
        if not isinstance(name, str) or not name:
            raise TaichiRuntimeError(
                "Graph observation name must be a non-empty string"
            )
        values = tuple(values)
        if not values:
            raise TaichiRuntimeError("Graph observation requires at least one value")
        groups = {}
        entries = []
        for value in values:
            if getattr(value, "tag", None) != ArgKind.NDARRAY:
                raise TaichiRuntimeError(
                    "Graph observation values must be symbolic ndarray arguments"
                )
            descriptor = describe_element_type(value.dtype())
            if (
                value.field_dim != 0
                or value.element_shape
                or descriptor.category != "scalar"
            ):
                raise TaichiRuntimeError(
                    "Graph observation values must be scalar ndarrays with ndim=0"
                )
            dtype = value.dtype()
            key = str(dtype)
            group = groups.setdefault(key, {"dtype": dtype, "names": []})
            index = len(group["names"])
            group["names"].append(value.name)
            entries.append((value.name, key, index, dtype))
        names = tuple(entry[0] for entry in entries)
        if len(set(names)) != len(names):
            raise TaichiRuntimeError(
                "Graph observation values must have unique argument names"
            )
        self.name = name
        self._groups = tuple(
            (key, group["dtype"], tuple(group["names"]))
            for key, group in groups.items()
        )
        self._entries = tuple(entries)
        # Packing is an ordinary compiled Graph segment. It consumes the same
        # generation-qualified storage frame as payload kernels, including dense
        # fields, without falling back through Python kernel argument conversion.
        builder = _new_runtime_graph_builder(())
        self._pack_inputs = tuple((f"source_{i}", value) for i, value in enumerate(values))
        pack_dispatches = []
        self._pack_sources = []
        self._pack_destinations = {}
        self._pack_indices = {}
        for start in range(0, len(entries), 4):
            batch = entries[start : start + 4]
            sources, destinations = [], []
            for ordinal, (arg_name, key, index, dtype) in enumerate(batch, start):
                source_name = f"source_{ordinal}"
                destination_name = self._pack_destinations.setdefault(
                    key, f"destination_{len(self._pack_destinations)}"
                )
                sources.append(Arg(ArgKind.NDARRAY, source_name, dtype, ndim=0))
                destinations.append(
                    Arg(ArgKind.NDARRAY, destination_name, dtype, ndim=1)
                )
                self._pack_sources.append((source_name, arg_name))
            if len(batch) == 1:
                index_name = f"index_{start}"
                args = (
                    sources[0],
                    destinations[0],
                    Arg(ArgKind.SCALAR, index_name, i32),
                )
                self._pack_indices[index_name] = batch[0][2]
                kernel = gen_cpp_kernel(_observation_pack_kernel(batch[0][3]), args)
            else:
                args = tuple(
                    sources
                    + [sources[-1]] * (4 - len(batch))
                    + destinations
                    + [destinations[-1]] * (4 - len(batch))
                )
                kernel = gen_cpp_kernel(
                    _observation_pack_batch_kernel(
                        tuple(entry[3] for entry in batch),
                        tuple(entry[2] for entry in batch),
                    ),
                    args,
                )
            label = f"{name}:snapshot:{start // 4}"
            builder.dispatch(kernel, args, label)
            pack_dispatches.append((kernel, args, label))
        self._pack_dispatches = tuple(pack_dispatches)
        self._pack_sources = tuple(self._pack_sources)
        self._pack_graph = builder.compile()
        self._jit_cache = _ti_core.CompiledGraphJITCache()
        self._active_buffers = None
        self.runtime_arg_names = frozenset(names)
        self.dispatch_count = len(entries)
        self.physical_dispatch_count = (len(entries) + 3) // 4
        self.ir_node = ObservationNode(
            name=name,
            effects=tuple(
                ResourceEffect(arg_name, GraphAccess.READ) for arg_name in names
            ),
            bindings=tuple(RuntimeBinding(arg_name, "ndarray") for arg_name in names),
            batch=name,
            synchronization=False,
            opaque=False,
        )

    def allocate_snapshot_buffers(self, *, completion_attached=False):
        buffers = {}
        byte_count = 0
        for key, dtype, names in self._groups:
            if completion_attached:
                buffers[key] = ScalarNdarray._graph_observation_storage(
                    dtype, (len(names),)
                )
            else:
                buffers[key] = ScalarNdarray(dtype, (len(names),))
            byte_count += np.dtype(to_numpy_type(dtype)).itemsize * len(names)
        return self.snapshot_bindings(buffers), byte_count

    def snapshot_bindings(self, buffers):
        private_args = dict(self._pack_indices)
        private_args.update(
            (self._pack_destinations[key], storage) for key, storage in buffers.items()
        )
        context = _GraphRunContext()
        context.begin(private_args)
        try:
            flattened = dict(context.flattened_args())
        finally:
            context.end()
        return _GraphObservationBuffers(buffers, flattened)

    def bind_snapshot_buffers(self, buffers):
        self._active_buffers = buffers

    def clear_snapshot_buffers(self):
        self._active_buffers = None

    def validate_bindings(self, runtime_args):
        for arg_name, _, _, dtype in self._entries:
            value = runtime_args[arg_name]
            description = (
                value.description
                if isinstance(value, DenseNdarrayView)
                else describe_storage(value)
            )
            descriptor = description.descriptor
            if (
                descriptor is None
                or descriptor.index_shape
                or descriptor.element_shape
                or descriptor.scalar_type != dtype
                or not description.properties["ndarray_abi_compatible"]
            ):
                raise TaichiRuntimeError(
                    f"Graph observation {arg_name} requires a scalar ndarray, "
                    f"canonical dense field or view with ndim=0 and dtype {dtype}"
                )

    def run(self, context, temporaries=None):
        if self._active_buffers is _SKIP_OBSERVATION:
            return
        if self._active_buffers is None:
            raise TaichiRuntimeError("Graph observation snapshot slot was not bound")
        frame = context.flattened_args(self.runtime_arg_names)
        arguments = {alias: frame[name] for alias, name in self._pack_sources}
        arguments.update(self._active_buffers.arguments)
        self._pack_graph.jit_run_cached(
            context.compile_config(), arguments, self._jit_cache
        )

    def materialize(self):
        from copy import copy

        node = copy(self)
        node._active_buffers = None
        node._jit_cache = _ti_core.CompiledGraphJITCache()
        return node

    def invalidate_runtime(self, preserve_executables=False):
        if preserve_executables:
            self._jit_cache.retire_snode_tree_runtime_state()
        else:
            self._jit_cache.clear_runtime_state()

    @property
    def debug_info(self):
        return {
            "kind": "observation",
            "name": self.name,
            "value_count": len(self._entries),
            "packed_group_count": len(self._groups),
            "asynchronous": True,
        }


def _device_submission_nodes(nodes):
    for node in _ordered_submission_nodes(nodes):
        if getattr(node, "_ordered_condition", ()) and node.supports_native_submission:
            # Expose each loop to normal telemetry, preparation and CUDA
            # prefix/suffix joining. Never move a command across the choice.
            yield from node._ordered_condition
            yield _BranchArms(node)
        else:
            yield node
