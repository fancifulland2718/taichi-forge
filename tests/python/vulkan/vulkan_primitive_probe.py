"""Cross-adapter Vulkan checks. Run via python -m tests.python.vulkan.vulkan_primitive_probe."""

import argparse
import ctypes as C
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from benchmarks.qualification.runtime_common import runtime_device_identity, vulkan_binding


def check_sort(keys, values, execute, n):
    for multiplier, modulus in ((17, 23), (0, 1), (31, 251)):
        x = ((np.arange(n) * multiplier + 3) % modulus).astype(np.uint32)
        if modulus == 251:
            x *= np.uint32(2654435761)
            x[-3:] = 0xFFFFFFFF
        payload = np.arange(n, dtype=np.int32)
        order = np.argsort(x, kind="stable")
        sentinels = (0x1234567, 0x7654321)

        def guarded(data):
            return np.pad(data, 1, constant_values=sentinels)

        keys.from_numpy(guarded(x))
        values.from_numpy(guarded(payload))
        execute()
        np.testing.assert_array_equal(keys.to_numpy(), guarded(x[order]))
        np.testing.assert_array_equal(values.to_numpy(), guarded(payload[order]))


def prepared_sort(ti):
    for n in (2049, 2047, 2048, 257 * 2048 - 3):
        keys = ti.ndarray(ti.u32, n + 2)
        values = ti.ndarray(ti.i32, n + 2)
        views = [ti.experimental.ndarray_view(a, slices=(slice(1, n + 1),)) for a in (keys, values)]
        with ti.algorithms.prepare_sort(*views) as plan:
            builder = ti.graph.GraphBuilder()
            builder.append_native(plan.record())
            graph = builder.compile()
            try:
                check_sort(keys, values, plan.run, n)
                check_sort(keys, values, lambda: graph.run({}), n)
                print("prepared + graph", n, plan.report()["physical_plan_id"])
            finally:
                graph.close()


def scan(ti, width):
    prog = ti.lang.impl.get_runtime().prog
    a = ti.ndarray(ti.i32, 256)
    x = np.arange(256, dtype=np.int32) % 7
    a.from_numpy(x)
    ti.algorithms.PrefixSumExecutor(256).run(a)
    np.testing.assert_array_equal(a.to_numpy(), np.cumsum(x))
    if not width or 2 * width > 256:
        print("No usable subgroup width for the FP32 perturbation")
        return
    for n in (256, 257, 4097):
        for reverse in (False, True):
            for strided in (False, True):
                if strided:
                    a = ti.ndarray(ti.types.struct(value=ti.f32, tag=ti.i32), n)
                else:
                    a = ti.ndarray(ti.f32, n)
                for tail in (0, 2**25):
                    x = np.zeros(n, np.float32)
                    x[0], x[2 * width - 1] = 1, tail
                    if reverse:
                        x = x[::-1].copy()
                    if strided:
                        host = np.zeros(n, dtype=a.numpy_dtype)
                        host["value"] = x
                        host["tag"] = np.arange(n) + 31
                        a.from_numpy(host)
                        if reverse:
                            prog.vulkan_inclusive_reverse_scan_member_ndarray(a.arr, 1, 0, host.itemsize)
                        else:
                            ti.algorithms.PrefixSumExecutor(n).run(a.field("value"))
                        result = a.to_numpy()
                        np.testing.assert_array_equal(result["tag"], host["tag"])
                        y = result["value"]
                    else:
                        a.from_numpy(x)
                        if reverse:
                            prog.vulkan_inclusive_reverse_scan_ndarray(a.arr, 1)
                        else:
                            ti.algorithms.PrefixSumExecutor(n).run(a)
                        y = a.to_numpy()
                    if reverse:
                        y = y[::-1]
                    np.testing.assert_array_equal(y[:2 * width - 1], 1)
                    np.testing.assert_array_equal(y[2 * width - 1:], np.float32(1 + tail))
        print("scan inclusive, reverse and strided", n, "OK")


def compact_chain(ti):
    """Alternate device-produced masks, then observe several frames in reverse."""
    from benchmarks.execution_diagnostics_bench import counter_delta

    n = 4097
    vector = ti.types.ndarray(ti.i32, ndim=1)

    @ti.kernel
    def produce(values: vector, flags: vector, packed: vector, mode: ti.i32):
        for i in range(n):
            values[i] = i * 13 + mode * 17
            flags[i] = (mode == 1) or (mode >= 2 and (i + mode) % 3 == 0)
            packed[i] = -41

    @ti.kernel
    def consume(packed: vector, count: vector, out: vector):
        for i in range(n):
            out[i] = -73
            if i < count[0]:
                out[i] = packed[i] * 2

    @ti.kernel
    def finish(out: vector, count: vector):
        for i in range(n):
            if i < count[0]:
                out[i] += i

    for generation in range(2):
        values, flags, packed, out = [ti.ndarray(ti.i32, n) for _ in range(4)]
        count = ti.ndarray(ti.i32, 1)
        bindings = dict(values=values, flags=flags, packed=packed, out=out, count=count)
        args = {key: ti.graph.Arg(ti.graph.ArgKind.NDARRAY, key, ti.i32, ndim=1) for key in bindings}
        with ti.algorithms.prepare_compact(values, flags, packed, count) as plan:
            graph = ti.graph.GraphBuilder()
            graph.dispatch(produce, args["values"], args["flags"], args["packed"],
                           ti.graph.Arg(ti.graph.ArgKind.SCALAR, "mode", ti.i32))
            graph.append_native(plan.record())
            graph.dispatch(consume, args["packed"], args["count"], args["out"])
            graph.dispatch(finish, args["out"], args["count"])
            compiled = graph.compile()
            try:
                pending = []
                before = ti.runtime.stats()
                for mode in (1, 2 + generation, 0, 4 + generation):
                    compiled.run(dict(bindings, mode=mode))
                    pending.append((mode, ti.interop.readback_batch([count, packed, out])))
                counters = counter_delta(before, ti.runtime.stats())
                print("compact chain submissions before ticket waits", generation, json.dumps(counters))
                for mode, ticket in reversed(pending):
                    length, data, result = ticket.wait()
                    indices = np.arange(n, dtype=np.int32)
                    if mode != 1:
                        indices = indices[(indices + mode) % 3 == 0] if mode else indices[:0]
                    expected = indices * 13 + mode * 17
                    k = len(expected)
                    context = f"allocation={generation}, mode={mode}"
                    np.testing.assert_array_equal(length, [k], err_msg=context)
                    np.testing.assert_array_equal(data[:k], expected, err_msg=context)
                    np.testing.assert_array_equal(data[k:], -41, err_msg=context)
                    np.testing.assert_array_equal(result[:k], expected * 2 + np.arange(k), err_msg=context)
                    np.testing.assert_array_equal(result[k:], -73, err_msg=context)
            finally:
                compiled.close()
    print("compact chain with asynchronous readback OK")


def standalone_uuid(runtime):
    from tests.python.cuda.aot_external_memory_probe import VkDeviceId, VkProperties, VkRuntimeInfo

    info = VkRuntimeInfo()
    export = runtime._api.library.ti_export_vulkan_runtime
    export.argtypes, export.restype = [C.c_void_p, C.POINTER(VkRuntimeInfo)], None
    runtime._api.call(export, runtime._handle, C.byref(info))
    prototype = C.WINFUNCTYPE if os.name == "nt" else C.CFUNCTYPE
    get = prototype(C.c_void_p, C.c_void_p, C.c_char_p)(info.get_instance_proc_addr)
    addr = get(info.instance, b"vkGetPhysicalDeviceProperties2")
    if not addr:
        raise RuntimeError("Standalone Vulkan UUID query unavailable")
    identity = VkDeviceId(1000071004)
    props = VkProperties(1000059001, C.addressof(identity))
    prototype(None, C.c_void_p, C.POINTER(VkProperties))(addr)(info.physical_device, C.byref(props))
    return bytes(identity.deviceUUID).hex()


def aot(ti, target, width):
    from taichi_forge_runtime.aot import Runtime

    n = 2049
    module = ti.aot.Module()
    module.add_execution_plan("order", ti.aot.ExecutionPlan([dict(kind="sort", keys="keys", values="values")]))
    module.add_execution_plan(
        "scan", ti.aot.ExecutionPlan(
            [dict(kind="native", provider="builtin", operation="scan", version=1,
                  parameters=dict(size=256, dtype="f32"), bindings=dict(values="values"))],
            resources=[dict(kind="ndarray_view", name="values", array="parent", offset=1, shape=[256])],
        ),
    )
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "sort.tcm"
        module.archive(str(path))
        with Runtime("vulkan", device_index=target["selected_device_index"]) as runtime:
            uuid = standalone_uuid(runtime)
            binding = vulkan_binding({"device_uuid": uuid}, target["expected_uuid"])
            if not binding["binding_verified"]:
                raise RuntimeError(f"Standalone adapter mismatch: {binding}")
            print("standalone adapter", binding["adapter_tag"])
            with runtime.load_module(path) as loaded:
                for seed in (3, 11):
                    keys, values = runtime.ndarray("u32", n), runtime.ndarray("i32", n)
                    with loaded.prepare_execution("order", dict(keys=keys, values=values)) as call:
                        for step in (0, 1):
                            x = ((np.arange(n) * 17 + seed + step) % 23).astype(np.uint32)
                            keys.write(x)
                            values.write(np.arange(n, dtype=np.int32))
                            call()
                            order = np.argsort(x, kind="stable")
                            np.testing.assert_array_equal(np.frombuffer(values.read(), np.int32), order)
                            np.testing.assert_array_equal(np.frombuffer(keys.read(), np.uint32), x[order])
                    keys.close()
                    values.close()
                if 0 < width <= 128:
                    parent = runtime.ndarray("f32", 258)
                    with loaded.prepare_execution("scan", dict(parent=parent)) as call:
                        for tail in (0, 2**25, 0):
                            source = np.zeros(258, np.float32)
                            source[0], source[-1], source[1], source[2 * width] = 73, -59, 1, tail
                            parent.write(source)
                            call()
                            source[1:-1] = np.cumsum(source[1:-1], dtype=np.float32)
                            np.testing.assert_array_equal(np.frombuffer(parent.read(), np.float32), source)
                    parent.close()
                    print("standalone scan with sentinels OK")
            print("standalone prepared sort OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--operation", choices=("scan", "sort", "chain", "aot", "all"), default="all")
    args = parser.parse_args()
    import taichi_forge as ti

    ti.init(arch=ti.vulkan, enable_fallback=False, kernel_profiler=args.profile)
    target = runtime_device_identity(ti, "vulkan")
    if not target["binding_verified"]:
        raise RuntimeError(f"Set TI_VULKAN_EXPECTED_UUID from an independent inventory: {target}")
    diagnostics = ti.tools.vulkan_runtime_diagnostics()
    print(json.dumps(diagnostics, default=str))
    if target["selected_device_index"] is None:
        raise RuntimeError("Use a build with selected_device_index diagnostics")
    if args.operation in ("sort", "all"):
        prepared_sort(ti)
    if args.operation in ("scan", "all"):
        scan(ti, diagnostics["device"]["subgroup_size"])
    if args.operation in ("chain", "all"):
        compact_chain(ti)
    if args.profile:
        ti.sync()
        prog = ti.lang.impl.get_runtime().prog
        prog.sync_kernel_profiler()
        prog.update_kernel_profiler()
        names = sorted({record.name for record in prog.get_kernel_profiler_records()})
        print("profiled tasks", [n for n in names if any(op in n for op in ("sort", "scan", "compact"))])
    if args.operation in ("aot", "all"):
        aot(ti, target, diagnostics["device"]["subgroup_size"])


if __name__ == "__main__":
    main()
