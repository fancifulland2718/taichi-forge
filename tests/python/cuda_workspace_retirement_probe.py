"""Fresh-process CUDA workspace growth, Graph ownership and physical-memory probe.

No readback, event query, or synchronization is inserted between growth submits.
Memory snapshots and timing synchronization occur only at explicit batch ends.
Run the same file against the old and candidate native runtime in fresh processes.
"""

import argparse
import ctypes
import json
import os
from pathlib import Path
import statistics
import time

import numpy as np
import taichi_forge as ti


def synchronization_count_deltas(before, after):
    # Lock telemetry belongs to the same statistics group but measures normal
    # submissions too. Only these operation counts establish added GPU waits,
    # synchronization, or completion polling; preserve all telemetry separately.
    counts = ("program_syncs", "completion_polls", "completion_waits", "backend_waits")
    result = {}
    for name in counts:
        previous, current = before[name], after[name]
        if previous is None or current is None:
            assert previous is current, (name, before, after)
            result[name] = None
        else:
            result[name] = int(current) - int(previous)
    return result


class DriverMemory:
    def __init__(self):
        self.driver = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
        for name, arguments in {
            "cuCtxGetCurrent": [ctypes.POINTER(ctypes.c_void_p)],
            "cuCtxSetCurrent": [ctypes.c_void_p],
            "cuDeviceGet": [ctypes.POINTER(ctypes.c_int), ctypes.c_int],
            "cuDeviceGetAttribute": [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int],
            "cuDevicePrimaryCtxRetain": [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int],
            "cuDevicePrimaryCtxRelease_v2": [ctypes.c_int],
            "cuMemGetInfo_v2": [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)],
        }.items():
            function = getattr(self.driver, name)
            function.restype = ctypes.c_int
            function.argtypes = arguments
        self.device = ctypes.c_int()
        self.call("cuDeviceGet", ctypes.byref(self.device), 0)

    def call(self, name, *arguments):
        result = getattr(self.driver, name)(*arguments)
        if result:
            raise RuntimeError(f"{name} failed with CUDA result {result}")

    def pool_supported(self):
        supported = ctypes.c_int()
        # CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED, from CUDA Driver API.
        self.call("cuDeviceGetAttribute", ctypes.byref(supported), 115, self.device)
        return bool(supported.value)

    def snapshot(self):
        previous, primary = ctypes.c_void_p(), ctypes.c_void_p()
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        self.call("cuCtxGetCurrent", ctypes.byref(previous))
        self.call("cuDevicePrimaryCtxRetain", ctypes.byref(primary), self.device)
        try:
            self.call("cuCtxSetCurrent", primary)
            self.call("cuMemGetInfo_v2", ctypes.byref(free), ctypes.byref(total))
        finally:
            self.call("cuCtxSetCurrent", previous)
            self.call("cuDevicePrimaryCtxRelease_v2", self.device)
        result = {"driver_free_bytes": free.value, "driver_total_bytes": total.value}
        try:
            import pynvml

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            result["nvml_device_used_bytes"] = int(pynvml.nvmlDeviceGetMemoryInfo(handle).used)
            name = pynvml.nvmlDeviceGetName(handle)
            result["nvml_device_name"] = name.decode() if isinstance(name, bytes) else name
            pynvml.nvmlShutdown()
        except Exception as error:  # NVML is supplementary, not the correctness gate.
            result["nvml_unavailable"] = type(error).__name__
        return result


def exercise(*, counts=(65536, 262144, 1048576), repeats=40, expect_retirement=False):
    """Use an initialized ordinary CUDA Program; return inspectable evidence."""
    program = ti.lang.impl.get_runtime().prog
    memory = DriverMemory()
    pool_supported = memory.pool_supported()

    @ti.kernel
    def reset(keys: ti.types.ndarray(dtype=ti.u32, ndim=1),
              values: ti.types.ndarray(dtype=ti.u32, ndim=1)):
        for index in keys:
            keys[index] = ti.cast(index, ti.u32) * 397 % 1021
            values[index] = index

    def make(count):
        keys, values = ti.ndarray(ti.u32, count), ti.ndarray(ti.u32, count)
        reset(keys, values)
        return keys, values, ti.algorithms.prepare_sort(keys, values)

    def check(item):
        keys, values, _ = item
        ordinal = np.arange(keys.shape[0], dtype=np.uint32)
        source = ordinal * np.uint32(397) % np.uint32(1021)
        order = np.argsort(source, kind="stable")
        np.testing.assert_array_equal(keys.to_numpy(), source[order])
        np.testing.assert_array_equal(values.to_numpy(), ordinal[order])

    items = [make(count) for count in counts]
    graph_item = make(4097)
    graph_plan = graph_item[2]
    recording = graph_plan.record(persistent=True)
    builder = ti.graph.GraphBuilder()
    builder.append_native(recording)
    graph = builder.compile()
    try:
        # Compile/load kernels, prove the persistent recording works, then
        # remove only the ordinary arena before measuring its growth history.
        graph_plan.run()
        graph.run({})
        ti.sync()
        check(graph_item)
        program.cuda_device_radix_sort_clear_workspace()
        before_growth = memory.snapshot()
        sync_before = program._runtime_statistics_snapshot()["synchronization"]
        growth_owned_bytes = []
        for _, _, plan in items:
            plan.run()
            growth_owned_bytes.append(int(program.cuda_device_radix_sort_workspace_bytes()))
        sync_after = program._runtime_statistics_snapshot()["synchronization"]
        sync_deltas = synchronization_count_deltas(sync_before, sync_after)
        assert all(delta in (0, None) for delta in sync_deltas.values()), {
            "before": sync_before, "after": sync_after, "count_deltas": sync_deltas,
        }
        ti.sync()
        after_growth = memory.snapshot()
        for item in items:
            check(item)

        # Compare grown arena ownership against a clean single final capacity.
        # The physical snapshots are separate from the ownership counters.
        program.cuda_device_radix_sort_clear_workspace()
        after_clear = memory.snapshot()
        items[-1][2].run()
        single_owned_bytes = int(program.cuda_device_radix_sort_workspace_bytes())
        ti.sync()
        after_single = memory.snapshot()
        if expect_retirement and pool_supported:
            assert growth_owned_bytes[-1] == single_owned_bytes, (growth_owned_bytes, single_owned_bytes)

        # The old persistent Graph remains live across both ordinary growth and
        # explicit arena clear. Replay it with new input, not an already sorted
        # buffer, to detect premature reclamation of captured workspace storage.
        reset(graph_item[0], graph_item[1])
        graph.run({})
        ti.sync()
        check(graph_item)

        for _ in range(3):
            reset(items[-1][0], items[-1][1])
            items[-1][2].run()
        ti.sync()
        steady = []
        count_per_batch = max(1, repeats // 5)
        for _ in range(5):
            started = time.perf_counter()
            for _ in range(count_per_batch):
                reset(items[-1][0], items[-1][1])
                items[-1][2].run()
            submitted = time.perf_counter()
            ti.sync()
            completed = time.perf_counter()
            steady.append({"host_submit_ms": (submitted - started) * 1000 / count_per_batch,
                           "complete_ms": (completed - started) * 1000 / count_per_batch})
        check(items[-1])
        final_owned_bytes = int(program.cuda_device_radix_sort_workspace_bytes())
        assert final_owned_bytes == single_owned_bytes
        return {
            "taichi_source": ti.__file__,
            "memory_pool_supported": pool_supported,
            "counts": list(counts),
            "growth_owned_bytes": growth_owned_bytes,
            "single_owned_bytes": single_owned_bytes,
            "ordinary_submit_synchronization_delta": sum(delta or 0 for delta in sync_deltas.values()),
            "ordinary_submit_synchronization": {
                "before": sync_before, "after": sync_after, "count_deltas": sync_deltas,
            },
            "persistent_graph_survived_growth_and_clear": True,
            "stable_key_payload_results_exact": True,
            "physical_snapshots_after_batch_completion": {
                "before_growth": before_growth, "after_growth": after_growth,
                "after_clear": after_clear, "after_single": after_single,
            },
            "driver_growth_bytes": before_growth["driver_free_bytes"] - after_growth["driver_free_bytes"],
            "driver_single_bytes": after_clear["driver_free_bytes"] - after_single["driver_free_bytes"],
            "steady_reset_and_sort_batches": steady,
            "steady_complete_median_ms": statistics.median(row["complete_ms"] for row in steady),
            "accounting_note": "owned bytes exclude enqueued retirements, not proof of physical release; physical snapshots are batch-end driver/NVML observations",
        }
    finally:
        graph.close()
        for _, _, plan in items + [graph_item]:
            plan.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="unspecified")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--expect-retirement", action="store_true")
    parser.add_argument("--repeats", type=int, default=40)
    arguments = parser.parse_args()
    ti.init(arch=ti.cuda, offline_cache=False)
    result = exercise(repeats=arguments.repeats, expect_retirement=arguments.expect_retirement)
    result["label"] = arguments.label
    encoded = json.dumps(result, indent=2)
    if arguments.output:
        arguments.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
