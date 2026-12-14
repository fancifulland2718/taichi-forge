"""Run one execution diagnostics mode per fresh process. See docs/forge/execution_diagnostics_validation.md."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter_ns

import numpy as np


def counter_delta(before, after):
    if before.program_domain != after.program_domain:
        raise RuntimeError("Program changed during the measurement")
    result = {}
    for group in ("submission", "graph", "synchronization", "transfer"):
        a, b = asdict(getattr(before, group)), asdict(getattr(after, group))
        result[group] = {k: v - a[k] if v is not None and a[k] is not None else None for k, v in b.items()}
    return result


def collect_tickets(tickets, telemetry):
    """Called after the block sync. Materialization still enters ticket.wait()."""
    rows = []
    for ticket in tickets:
        row = {"program_domain": ticket.program_domain, "sequence": ticket.sequence}
        if telemetry:
            report = ticket.telemetry()
            if report is None or report.sequence != ticket.sequence:
                raise RuntimeError("Missing or mismatched Graph ticket telemetry")
            for key in ("gpu_timestamp_status", "gpu_timestamp_scope", "gpu_timestamp_exact",
                        "gpu_duration_ns", "gpu_measurement_path_changed", "host_readback_bytes",
                        "device_snapshot_bytes", "gpu_timestamp_resource_bytes_known",
                        "gpu_timestamp_resource_bytes"):
                row[key] = getattr(report, key)
        else:
            row["gpu_timestamp_status"] = "not_requested"
        rows.append(row)
    tickets.clear()
    return rows


GRAPH_CASES = {
    "A": ("run", "off"),
    "B": ("submit", "off"),
    "C": ("summary", "off"),
    "D": ("timestamps", "off"),
    "E_sample": ("run", "sample"),
    "E_full": ("run", "full"),
}


def _flat_graph_route(result, graph, sub, accounting):
    """Validate the flat benchmark only. Compound graphs may record several paths per call."""
    backend = result.get("backend", result.get("arch"))
    if result.get("workload", "graph") != "graph" or backend not in (None, "cuda", "vulkan"):
        return "unverified", "unsupported_workload_or_backend"
    if accounting["expected_submissions"] is None:
        return "unverified", "invalid_window"
    for group, fields in (
        (sub, ("graph_submissions", "failed_submissions")),
        (graph, ("replays", "captures", "recaptures", "ordinary_fallbacks", "replay_slot_saturation_fallbacks")),
    ):
        for field in fields:
            value = group.get(field)
            if value is None:
                return "unverified", f"missing_{field}"
            if type(value) is not int or value < 0:
                return "unverified", f"invalid_{field}"

    # Both native flat paths count recaptures within captures. Vulkan also
    # counts a saturated ordinary dispatch in both fallback counters.
    count = sub["graph_submissions"]
    accounted = graph["replays"] + graph["captures"] + graph["ordinary_fallbacks"]
    accounting.update(accounted_submissions=accounted, unaccounted_submissions=count - accounted)
    accounting["submission_gap"] = accounting["expected_submissions"] - count
    if sub["failed_submissions"]:
        return "unverified", "failed_submissions"
    if count != accounting["expected_submissions"]:
        return "unverified", "submission_count_mismatch"
    if graph["recaptures"] > graph["captures"]:
        return "unverified", "recaptures_exceed_captures"
    if graph["replay_slot_saturation_fallbacks"] > graph["ordinary_fallbacks"]:
        return "unverified", "saturation_exceeds_fallbacks"
    if accounted != count:
        return "unverified", "route_count_mismatch"
    if graph["replay_slot_saturation_fallbacks"]:
        if backend == "cuda":
            return "unverified", "unexpected_cuda_slot_saturation"
        return "slot_saturation", None
    if graph["ordinary_fallbacks"]:
        return ("ordinary" if graph["ordinary_fallbacks"] == count else "mixed"), None
    if not graph["replays"]:
        return "unverified", "capture_only"
    return ("replay_with_capture" if graph["captures"] else "replay"), None


def graph_evidence(result):
    """Classify only this unstructured four-dispatch benchmark."""
    counters = result.get("counters") or {}
    graph = counters.get("graph") or {}
    sub = counters.get("submission") or {}
    calls, rounds = result.get("calls"), result.get("rounds")
    count = calls * rounds if all(type(n) is int and n > 0 for n in (calls, rounds)) else None
    accounting = {
        "expected_submissions": count,
        "graph_submissions": sub.get("graph_submissions"),
        "failed_submissions": sub.get("failed_submissions"),
        "submission_gap": None,
        "accounted_submissions": None,
        "unaccounted_submissions": None,
    }
    route, reason = _flat_graph_route(result, graph, sub, accounting)
    batches = result["batches"]
    tickets = [row for b in batches for row in b.get("tickets", ())]
    valid = [
        row["gpu_duration_ns"] for row in tickets
        if row["gpu_timestamp_status"] == "instrumented_exact"
        and row["gpu_timestamp_scope"] == "whole_ticket" and row["gpu_timestamp_exact"]
        and row["gpu_duration_ns"] is not None and row["gpu_duration_ns"] >= 0
    ]
    changed = {r.get("gpu_measurement_path_changed") for r in tickets}
    return {
        "route": route,
        "route_reason": reason,
        "accounting": accounting,
        "graph": graph,
        "timestamp_status": sorted({r["gpu_timestamp_status"] for r in tickets}),
        "exact_whole_tickets": len(valid),
        "median_gpu_ns": median(valid) if len(valid) == count else None,
        "measurement_path_changed": changed.pop() if len(changed) == 1 else None,
        "median_run_us": result["median_run_us"],
        "median_collect_us": result["median_collect_us"],
        "median_with_clear_us": result["median_with_clear_us"],
        "collection_wait_calls": sum(b.get("telemetry_wait_calls", 0) for b in batches),
        "collection_backend_waits": [b["collection_counters"]["synchronization"]["backend_waits"] for b in batches],
        "collection_completion_wait_ns": sum(
            b["collection_counters"]["synchronization"]["completion_wait_ns"] for b in batches
        ),
    }


def replay_comparison(reference, observed):
    """Mixed fallbacks cannot qualify a replay-preserving observation."""
    native = {"replay", "replay_with_capture"}
    if reference not in native:
        return "baseline_not_qualified"
    if observed == "ordinary":
        return "lost_replay"
    if observed not in native:
        return "unverified"
    return "replay_with_capture" if "replay_with_capture" in (reference, observed) else "replay"


def compare_graph(args, parser):
    """One workload per fresh process, only on explicit request."""
    if args.arch == "cpu":
        parser.error("--compare-dir requires a CUDA or Vulkan GPU")
    if args.workload != "graph" or args.graph_entry != "run" or args.mode != "off" or args.inspect:
        parser.error("--compare-dir requires off --workload graph without --inspect or a submit entry")
    directory = Path(args.compare_dir)
    directory.mkdir(parents=True, exist_ok=False)
    evidence = {}
    identity = None
    targets_verified = True
    for label, (entry, mode) in GRAPH_CASES.items():
        command = [sys.executable, str(Path(__file__).resolve()), args.arch, mode, "--workload", "graph",
                   "--graph-entry", entry, "--calls", str(args.calls), "--rounds", str(args.rounds)]
        output = subprocess.check_output(command)
        result = json.loads(output.splitlines()[-1])
        (directory / f"{label}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        current = result["identity"]
        # A device name alone cannot distinguish two identical adapters.
        if identity is not None and any(
            current[k] != identity[k] for k in ("device", "adapter_tag", "runtime_file", "extension_file")
        ):
            raise RuntimeError("Adapter, driver or build changed between cases")
        targets_verified = targets_verified and current.get("binding_verified", False)
        identity = current
        evidence[label] = dict(graph_evidence(result), source_file=f"{label}.json")

    # Capabilities come from E_full. Never join Program-relative sequences
    # between fresh processes or attribute E's device measurements to D.
    identity.pop("program_domain")
    pairs = {}
    for base, target in (("A", "B"), ("B", "C"), ("B", "D"), ("C", "D"), ("A", "E_sample"), ("A", "E_full")):
        pairs[f"{target}_vs_{base}"] = (
            replay_comparison(evidence[base]["route"], evidence[target]["route"])
            if identity["adapter_tag"] else "adapter_unverified"
        )
    comparison = {
        "identity": identity,
        "same_adapter_verified": bool(identity["adapter_tag"]),
        "target_verified": targets_verified if args.arch == "vulkan" else None,
        "capability_source": "E_full",
        "cases": evidence,
        "replay_comparison": pairs,
    }
    text = json.dumps(comparison, indent=2)
    (directory / "comparison.json").write_text(text, encoding="utf-8")
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", choices=("cpu", "cuda", "vulkan"))
    parser.add_argument("mode", choices=("off", "sample", "full", "trace", "debug"))
    parser.add_argument("--workload", choices=("single", "periodic", "graph"), default="single")
    parser.add_argument("--graph-entry", choices=("run", "submit", "summary", "timestamps"), default="run",
                        help="Use submit with no telemetry, summary or timestamps in a separate off-mode run")
    parser.add_argument("--compare-dir", help="Run separate A-E Graph processes into a new directory (7 x 128)")
    parser.add_argument("--calls", type=int)
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--inspect", action="store_true", help="Collect interval sums outside timed batches")
    args = parser.parse_args()
    if args.calls is None:
        args.calls = 128 if args.compare_dir else 512
    if args.rounds is None:
        args.rounds = 7 if args.compare_dir else 9
    if min(args.calls, args.rounds) < 1:
        parser.error("calls and rounds must be positive")
    if args.compare_dir:
        return compare_graph(args, parser)
    submit = args.graph_entry != "run"
    if submit and (args.workload != "graph" or args.mode != "off"):
        parser.error("submit entries require --workload graph and off mode")
    telemetry = args.graph_entry if args.graph_entry in ("summary", "timestamps") else False
    # Retain exactly one block, including the 63-call warmup. Recycling a
    # smaller arena could force an early wait or readback inside submit.
    slots = max(args.calls, 63)
    if telemetry:
        os.environ["TI_GRAPH_TELEMETRY_SLOTS"] = str(slots)
    timing = args.mode in ("sample", "full")
    stride = 16 if args.mode == "sample" else 1
    os.environ["TI_KERNEL_PROFILER_SAMPLE_EVERY"] = str(stride)
    import taichi_forge as ti

    init_start = perf_counter_ns()
    ti.init(
        arch=getattr(ti, args.arch),
        enable_fallback=False,
        kernel_profiler=timing,
        debug=args.mode == "debug",
        offline_cache=False,
        cpu_max_num_threads=4,
    )
    initialized = perf_counter_ns()
    binding = None
    if args.arch == "vulkan" and args.workload == "graph":
        if __package__:
            from .qualification.runtime_common import vulkan_device_identity
        else:
            from qualification.runtime_common import vulkan_device_identity
        if "TI_VULKAN_EXPECTED_UUID" in os.environ:
            binding = vulkan_device_identity(ti)
            if not binding["binding_verified"]:
                raise RuntimeError(
                    f"Vulkan target verification failed ({binding['verification']}), "
                    f"device {binding['selected_device_index']} via {binding['selection_reason']}, "
                    f"observed adapter tag {binding['adapter_tag']}"
                )
    values = ti.ndarray(ti.i32, shape=4096)
    values.from_numpy(np.zeros(4096, np.int32))

    @ti.kernel
    def bump(x: ti.types.ndarray(ti.i32, ndim=1)):
        for i in x:
            x[i] += 1

    @ti.kernel
    def double_increment(x: ti.types.ndarray(ti.i32, ndim=1)):
        for i in x:
            x[i] += 2

    sequence = (bump, bump, bump, double_increment)
    if args.workload == "graph":
        builder = ti.graph.GraphBuilder()
        x = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "x", ti.i32, ndim=1)
        for task in sequence:
            builder.dispatch(task, x)
        graph = builder.compile()
        arguments = {"x": values}

    tickets = []
    preparation = None
    if telemetry:
        prep_before = ti.runtime.stats()
        prep_start = perf_counter_ns()
        graph.prepare_telemetry(telemetry, slots=slots)
        prep_end = perf_counter_ns()
        preparation = {"ms": (prep_end - prep_start) / 1e6, "slots": slots,
                       "counters": counter_delta(prep_before, ti.runtime.stats())}

    def run(count):
        if submit:
            for _ in range(count):
                tickets.append(graph.submit(arguments, telemetry=telemetry))
        elif args.workload == "graph":
            for _ in range(count):
                graph.run(arguments)
        elif args.workload == "periodic":
            for _ in range(count):
                for task in sequence:
                    task(values)
        else:
            for _ in range(count):
                bump(values)
        ti.sync()

    first_start = perf_counter_ns()
    run(1)
    first_ready = perf_counter_ns()
    if submit:
        collect_tickets(tickets, telemetry)
    run(63)
    if submit:
        collect_tickets(tickets, telemetry)
    warmed = perf_counter_ns()
    tasks = len(bump.task_manifest(values)) if timing and args.workload == "single" else None
    batches = []
    # Structural counters are captured outside all timed regions.
    before = ti.runtime.stats()
    with tempfile.TemporaryDirectory() as tmp:
        capture = nullcontext()
        if args.mode == "trace":
            capture = ti.runtime.trace(
                Path(tmp) / "run.json", max_threads=1, events_per_thread=max(8192, args.rounds * (8 * args.calls + 2))
            )
        opened = perf_counter_ns()
        with capture as trace:
            begin = perf_counter_ns()
            for _ in range(args.rounds):
                clear_start = perf_counter_ns()
                if timing:
                    ti.profiler.clear_kernel_profiler_info()
                cleared = perf_counter_ns()
                if args.workload == "graph":
                    block_before = ti.runtime.stats()
                start = perf_counter_ns()
                run(args.calls)
                end = perf_counter_ns()
                if args.workload == "graph":
                    completed = ti.runtime.stats()
                collect_start = perf_counter_ns()
                coverage = ti.profiler.get_kernel_profiler_coverage() if timing else None
                rows = collect_tickets(tickets, telemetry) if submit else None
                collected = perf_counter_ns()
                batch = {
                    "run_us": (end - start) / (1000 * args.calls),
                    "collect_us": (collected - collect_start) / (1000 * args.calls) if timing or submit else 0,
                    "clear_us": (cleared - clear_start) / (1000 * args.calls) if timing else 0,
                }
                if args.workload == "graph":
                    block_after = ti.runtime.stats()
                    batch["execution_counters"] = counter_delta(block_before, completed)
                    batch["collection_counters"] = counter_delta(completed, block_after)
                if submit:
                    batch["tickets"] = rows
                    batch["telemetry_wait_calls"] = len(rows) if telemetry else 0
                if timing:
                    batch["coverage"] = asdict(coverage)
                    batch["recorded"] = coverage.recorded_tasks + coverage.recorded_graphs
                    opportunities = getattr(coverage, "sampling_opportunities", None)
                    if opportunities is not None:
                        groups, remainder = divmod(opportunities, stride)
                        if not groups <= batch["recorded"] <= groups + bool(remainder):
                            raise RuntimeError(f"Unexpected interval count. {coverage}")
                    if tasks is not None and "timestamp_unavailable" not in coverage.reasons:
                        groups, remainder = divmod(args.calls * tasks, stride)
                        if not groups <= coverage.recorded_tasks <= groups + bool(remainder):
                            raise RuntimeError(f"Unexpected timing coverage for {tasks} tasks per call. {coverage}")
                    if args.inspect:
                        inspect_start = perf_counter_ns()
                        summary = ti.profiler.kernel_profiler_summary(include_names=True)
                        batch["inspect_us"] = (perf_counter_ns() - inspect_start) / (1000 * args.calls)
                        batch["interval_sum_ms"] = summary["sum_ms"]
                        batch["duration_domain"] = summary["duration_domain"]
                        batch["intervals"] = summary["intervals"]
                batches.append(batch)
            closing = perf_counter_ns()
        closed = perf_counter_ns()
        if trace is not None and trace.summary.dropped_events:
            raise RuntimeError(f"Trace overflow. {trace.summary}")
    after = ti.runtime.stats()
    expected = (64 + args.rounds * args.calls) * (1 if args.workload == "single" else 5)
    np.testing.assert_array_equal(values.to_numpy(), np.full(4096, expected, np.int32))
    stats = counter_delta(before, after)
    # Hashing and capability queries are cold, after correctness and timing.
    report = ti.runtime.diagnostic_report() if args.workload == "graph" else {}
    config = report.get("profiler_config", {})
    device = report.get("device_capabilities", {})
    adapter_tag = None
    if args.workload == "graph":
        try:
            if args.arch == "vulkan":
                binding = binding or vulkan_device_identity(ti)
                adapter_tag = binding["adapter_tag"]
            elif args.arch == "cuda":
                from taichi_forge.interop import current_cuda_device_uuid

                adapter_tag = hashlib.sha256(current_cuda_device_uuid()).hexdigest()
        except (AttributeError, KeyError, RuntimeError, OSError):
            # Keep the measured counters even if adapter identity is unavailable.
            pass
    metadata = {
        "adapter_tag": adapter_tag,
        "program_domain": after.program_domain,
        "device": device,
        "driver_version": device.get("driver_version"),
        "runtime_file": report.get("runtime_file"),
        "extension_file": report.get("extension_file"),
        "timestamp_valid_bits": config.get("timestamp_valid_bits") if args.arch == "vulkan" else None,
        "timestamp_period_ns": config.get("timestamp_period_ns") if args.arch == "vulkan" else None,
    }
    if binding is not None:
        metadata.update({key: binding[key] for key in (
            "device_identified", "binding_verified", "verification", "selection_reason", "selected_device_index"
        )})
    if adapter_tag is None:
        metadata["adapter_tag_unavailable"] = binding["verification"] if binding else "no_device_uuid"
    if "driver_version" not in device:
        metadata["driver_unavailable"] = "not_in_runtime_report"
    if metadata["timestamp_valid_bits"] is None:
        metadata["timestamp_info_unavailable"] = (
            "check_matching_task_profile_process" if args.arch == "vulkan" else "not_vulkan"
        )
    activation = (begin - opened) / 1000 if trace is not None else 0
    export = (closed - closing) / 1000 if trace is not None else 0
    totals = [b["run_us"] + b["collect_us"] + b["clear_us"] for b in batches]
    if submit:
        keys = [(r["program_domain"], r["sequence"]) for b in batches for r in b["tickets"]]
        if len(set(keys)) != args.calls * args.rounds or any(key[0] != after.program_domain for key in keys):
            raise RuntimeError("Missing, duplicate or foreign submission ticket")
    print(json.dumps({
        **vars(args),
        "backend": after.backend,
        "expected": expected,
        "verified_elements": 4096,
        "identity": metadata if args.workload == "graph" else None,
        "ticket_limit": slots if submit else None,
        "telemetry_preparation": preparation,
        "first_call_ms": (first_ready - first_start) / 1e6,
        "counters": stats,
        "tasks_per_call": tasks,
        "init_ms": (initialized - init_start) / 1e6,
        "first_ready_ms": (first_ready - initialized) / 1e6,
        "remaining_warmup_ms": (warmed - first_ready) / 1e6,
        "trace_start_us": activation,
        "trace_stop_export_us": export,
        "trace_dropped": trace.summary.dropped_events if trace else None,
        "median_run_us": median(b["run_us"] for b in batches),
        "median_collect_us": median(b["collect_us"] for b in batches),
        "median_us": median(b["run_us"] + b["collect_us"] for b in batches),
        "median_with_clear_us": median(totals),
        "mean_with_trace_export_us": (sum(totals) + (activation + export) / args.calls) / len(totals),
        "batches": batches,
    }))



if __name__ == "__main__":
    main()
