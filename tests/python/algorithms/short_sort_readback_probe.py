"""Standalone Vulkan sort/readback reproducer, also usable with a released wheel.

Run each case in a fresh process, e.g.
python -u short_sort_readback_probe.py vulkan auto --checks
Omit --checks to isolate the sort. Add --fence to localize deferred failures.
"""

import argparse

import numpy as np
import taichi_forge as ti
import taichi_forge.algorithms as alg


def exercise(method, *, checks, fence=False):
    if checks:
        flags = ti.ndarray(ti.i32, shape=257)
        flags.from_numpy(np.arange(-128, 129, dtype=np.int32))
        assert alg.count_if(flags).to_int() == 256
        assert alg.any_if(flags).to_bool()
        assert not alg.all_if(flags).to_bool()
        assert alg.index_bounds_check(flags, upper=128).to_int() == 129
        print("checks completed", flush=True)

    # 31 live lanes, nonuniform first digit, signed extrema and repeated keys.
    data = np.resize(
        np.array([0, 1, 2, 0, 2147483647, -2147483648, 134217729, 134217728, 1, 2, 0, 3], np.int32),
        31,
    )
    keys = ti.ndarray(ti.i32, shape=data.size)
    payload = ti.ndarray(ti.i32, shape=data.size)
    keys.from_numpy(data)
    payload.from_numpy(np.arange(data.size, dtype=np.int32))
    print("uploaded", flush=True)
    if fence:
        ti.sync()
        print("upload synchronized", flush=True)
    alg.sort(keys, payload, method=method)
    print("sort returned", flush=True)
    if fence:
        ti.sync()
        print("sort synchronized", flush=True)
    # The first read must also work as the only completion boundary.
    sorted_keys = keys.to_numpy()
    print("keys read", flush=True)
    permutation = payload.to_numpy()
    order = np.argsort(data, kind="stable")
    np.testing.assert_array_equal(sorted_keys, data[order])
    np.testing.assert_array_equal(permutation, order)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", choices=("cpu", "vulkan"))
    parser.add_argument("method", choices=("auto", "host_stable"))
    parser.add_argument("--checks", action="store_true")
    parser.add_argument("--fence", action="store_true")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, offline_cache=False, fast_math=False)
    exercise(args.method, checks=args.checks, fence=args.fence)
    print("PASS", flush=True)
