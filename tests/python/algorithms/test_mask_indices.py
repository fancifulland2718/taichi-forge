"""Stable packed active sets with a device-owned count and overflow flag."""

import numpy as np
import pytest

import taichi_forge as ti
from taichi_forge_runtime.aot import Runtime
from tests import test_utils


@pytest.mark.parametrize("method", ["indices", "mapped", "parallel", "short_scratch"])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], debug=False, offline_cache=False)
def test_mask_indices_replay(tmp_path, method):
    mapped = method != "indices"
    parallel = method in ("parallel", "short_scratch")
    width = 1 if ti.cfg.arch == ti.cpu else 128
    n = 8195
    sizes = {"words": 1 + (n + 31) // 32, "indices": n + 2, "state": 2, "params": 4, "population": width}
    sizes["source"] = n
    if parallel:
        # The two-pass path needs word offsets in place of the per-lane count buffer.
        sizes["population"] = (n + 31) // 32 - int(method == "short_scratch")
    source_values = np.arange(n, dtype=np.int32) * 11 + 7
    arr = ti.types.ndarray(ti.i32, 1)

    @ti.func
    def transform(x, index, rank):
        return x + 3 * index - rank

    @ti.kernel
    def build(words: arr, indices: arr, state: arr, params: arr, population: arr, source: arr):
        if ti.static(parallel):
            ti.algorithms.device_mask_map(
                words, source, indices, population, state, params[0], params[1], width, transform, params[2], params[3]
            )
        else:
            ti.loop_config(block_dim=width)
            for lane in range(width):
                count = 0
                if ti.static(mapped):
                    count = ti.algorithms.workgroup_mask_map(
                        words, source, indices, params[0], params[1], width, transform, params[2], params[3]
                    )
                else:
                    count = ti.algorithms.workgroup_mask_indices(
                        words, indices, params[0], params[1], width, params[2], params[3]
                    )
                population[lane] = count
                if lane == 0:
                    ti.device_extent_publish(state, params[1], count)

    def exercise(args, write, run):
        write(args["source"], source_values)
        # Poison both padding and the skipped word. Leave both destination guards intact.
        for size, capacity, active in (
            (67, 6, [0, 1, 31, 32, 63, 66]),
            (n, 4, [31, 4095, 4096, 4101, 8191, 8192, 8194]),
            (64, 64, []),
            (0, 0, []),
            (n, n, np.arange(n)),
            (32, 0, [31]),
            (1, 1, [0]),
            (n + 1, 1, [0]),  # Fits the mask, exceeds the mapped input.
            (n + 32, n, []),
            (1, n + 2, []),
            (1, -1, [0]),
            (-1, 1, []),
        ):
            bits = np.ones(32 * (sizes["words"] - 1), np.uint8)
            bits[:max(0, size)] = 0
            bits[active] = 1
            packed = np.packbits(bits).view(">u4").astype(np.uint32).view(np.int32)
            write(args["words"], np.r_[np.int32(-1), packed])
            write(args["params"], np.array([size, capacity, 1, 1], np.int32))
            expected = np.full(n + 2, -7, np.int32)
            write(args["indices"], expected)
            run()
            invalid = not (0 <= size <= (n if mapped else bits.size) and 0 <= capacity <= n + 1)
            if parallel and size > sizes["population"] * 32:
                invalid = True
            count = -1 if invalid else len(active)
            kept = 0 if invalid else min(capacity, count)
            rows = np.asarray(active[:kept], dtype=np.int32)
            expected[1:1 + kept] = source_values[rows] + 3 * rows - np.arange(kept) if mapped else rows
            if not parallel:
                np.testing.assert_array_equal(args["population"].to_numpy(), np.full(width, count))
            np.testing.assert_array_equal(args["state"].to_numpy(), [kept, int(invalid or count > capacity)])
            np.testing.assert_array_equal(args["indices"].to_numpy(), expected)

    args = {name: ti.ndarray(ti.i32, size) for name, size in sizes.items()}
    exercise(args, lambda a, x: a.from_numpy(x), lambda: build(*args.values()))
    builder = ti.graph.GraphBuilder()
    builder.dispatch(build, *(ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=1) for name in sizes))
    graph = builder.compile()
    try:
        exercise(args, lambda a, x: a.from_numpy(x), lambda: graph.run(args))
        module = ti.aot.Module()
        module.add_execution_plan("active", graph)
        module.save(str(tmp_path))
    finally:
        graph.close()

    with Runtime(str(ti.cfg.arch).split(".")[-1]) as runtime:
        loaded = runtime.load_module(tmp_path)
        args = {name: runtime.ndarray("i32", size) for name, size in sizes.items()}
        with loaded.execution_plan("active").prepare(loaded, args) as plan:

            def run():
                plan.run()
                runtime.wait()

            exercise(args, lambda a, x: a.write(x.tobytes()), run)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], debug=False, offline_cache=False)
def test_mask_indices_serial_field():
    words = ti.field(ti.u32, shape=3)
    output = ti.field(ti.i32, shape=4)

    @ti.kernel
    def serial(size: ti.i32) -> ti.i32:
        return ti.algorithms.workgroup_mask_indices(words, output, size, 4, 1)

    words.from_numpy(np.array([0x80000001, 0x80000000, 0xFFFFFFFF], np.uint32))
    assert serial(67) == 6
    np.testing.assert_array_equal(output.to_numpy(), [0, 31, 32, 64])
    assert serial(64) == 3
    assert serial(0) == 0
    assert serial(97) == -1
