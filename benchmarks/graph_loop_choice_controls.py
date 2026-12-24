"""Construction controls and post-wait checks for the loop and choice benchmarks."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

from taichi_forge.graph import _graph

LOOP_MODES = ("conditional_", "adaptive_", "percall_", "ungrouped_", "looponly_", "separate_", "fullcycle_",
              "splitchoice_", "idleonly_", "boundidle_", "batchonly_")


class _BatchOnlyChoicePolicy(_graph._RotatingChoicePolicy):
    """Keep both joined routes but ignore waits after fewer than four steps."""

    _min_batch = 4


@contextmanager
def loop_recording(label):
    """Change only preparation. Restore all hooks before the first submission."""
    with ExitStack() as stack:
        if label.startswith(("batchonly_", "idleonly_", "boundidle_", "splitchoice_")):
            stack.enter_context(patch.object(_graph, "_RotatingChoicePolicy", _BatchOnlyChoicePolicy))
        if label.startswith("ungrouped_"):
            stack.enter_context(patch.object(_graph._GroupedObservationLayout, "create", return_value=None))
        elif label.startswith("percall_"):
            original = _graph._cuda_loop_choice

            def percall(*args, capture=False):
                region = original(*args, capture=capture)
                if capture and region is not None:
                    region._capture_frames = None
                return region

            stack.enter_context(patch.object(_graph, "_cuda_loop_choice", percall))
        elif label.startswith("conditional_"):
            stack.enter_context(patch.object(_graph, "_control_policy_for_submission", return_value=None))
        elif label.startswith(("looponly_", "separate_")):
            stack.enter_context(patch.object(_graph, "_cuda_loop_choice", return_value=None))
        elif label.startswith(("fullcycle_", "splitchoice_", "idleonly_", "boundidle_")):
            original = _graph._cuda_loop_choice

            def idle(*args, capture=False):
                if capture:
                    return None
                region = original(*args)
                if region and label.startswith(("fullcycle_", "splitchoice_")):
                    region.join_conditional = False
                return region

            stack.enter_context(patch.object(_graph, "_cuda_loop_choice", idle))
            if not label.startswith("boundidle_"):
                stack.enter_context(patch.object(_graph._ti_core.CompiledGraph, "_prepare_cuda_loop_arguments",
                                                 None, create=True))
            if label.startswith("fullcycle_"):
                stack.enter_context(patch.object(_graph, "_RotatingChoicePolicy", _graph._ObservedControlPolicy))
        yield


def use_canonical_workspace(graph):
    """Keep the schedule and caches, disable capture and idle borrowing before first use."""
    graph._choice_probes = None
    graph._slot_local_probes = False
    graph._reuse_idle_probes = False


def scratch_stats(graphs, memory):
    slots = []
    for graph in graphs:
        arena = graph._instance._observation_arena
        slots.extend(arena._slots)
        slots.append(arena._next_probe)
    return dict(argument_bytes=sum(m.persistent_argument_bytes for m in memory),
                observation_bytes=sum(m.persistent_observation_bytes for m in memory),
                scratch_captures=sum(s.get("probe_captures", 0) for s in slots),
                idle_reuses=sum(s.get("probe_reuses", 0) for s in slots))


def loop_comparison(graph, bound):
    # Inspect caches only after the last timed wait. Preparing a recording
    # does not imply the schedule was selected for subsequent batches.
    policy = graph._control_policy
    arm_trial = any(getattr(n, "_trial_arm_cache", None) is not None for n in graph._spec.structured_control_nodes)
    idle_choice = joined_conditional = False
    sampled = [0, 0]
    for node in graph._spec.structured_control_nodes:
        if not isinstance(node, _graph._CompiledWhileGraphNode):
            continue
        for index, caches in enumerate((node._native_region_caches, node._trial_masked_caches)):
            for key, cache in caches.items():
                if key != "terminal" and not (isinstance(key, tuple) and key[0] == "choice"):
                    continue
                path = cache._debug_graph_stats(False)["last_path"]
                if not (path.startswith("cuda_masked_") if index else
                        path in ("cuda_capture", "cuda_exact_replay", "cuda_patched_replay")):
                    continue
                if key != "terminal":
                    sampled[index] += 1
                elif index:
                    idle_choice = True
                else:
                    joined_conditional = True
    version = getattr(bound, "_version", None)
    joined = getattr(graph._instance._executable, "_sampled_choice_region", None)
    frames = getattr(joined, "_capture_frames", None)
    prepared_slots = len(frames.get(version, ())) if frames and version is not None else 0
    slots = graph._instance._observation_arena._slots
    return dict(readback_sources=[len(slot["sources"]) for slot in slots],
                prepared_capture_slots=prepared_slots, eligible=policy is not None, arm_trial=bool(arm_trial or idle_choice or sampled[1]),
                idle_choice=idle_choice, joined_conditional=joined_conditional,
                prepared_arguments=isinstance(getattr(version, "execution_frame", None),
                                              getattr(_graph._ti_core, "_CudaLoopArguments", ())),
                sampled_conditional_slots=sampled[0], sampled_masked_slots=sampled[1],
                masked_batches=policy.masked_batches if policy else 0,
                decisions=policy.decisions if policy else 0, disabled=bool(policy and policy.disabled),
                period=len(policy._pattern) if policy else 0,
                measurement_batches=len(policy._sample) if policy else 0)
