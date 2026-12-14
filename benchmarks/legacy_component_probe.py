"""Independent reproducers for legacy expression failures, without running a scan.

Run with python benchmarks/legacy_component_probe.py vulkan field
or python benchmarks/legacy_component_probe.py cpu temporary.
Both probes must pass on a rebuilt runtime. Older runtimes may fail either check.
"""

import argparse

import numpy as np
import taichi_forge as ti


def field():
    n = 512
    x, y = ti.field(ti.i32, n), ti.field(ti.i32, n)

    @ti.kernel
    def fill(split: ti.template()):
        for i in x:
            x[i] = i + 1
            if ti.static(not split):
                y[i] = x[i]
        if ti.static(split):
            for i in x:
                y[i] = x[i]

    for separate in (True, False):
        x.from_numpy(np.zeros(n, "i"))
        y.from_numpy(np.zeros(n, "i"))
        fill(separate)
        a, b = x.to_numpy(), y.to_numpy()
        print("separate loops", separate, "mismatches", np.count_nonzero(a != b))
        np.testing.assert_array_equal(a, np.arange(1, n + 1))
        np.testing.assert_array_equal(b, a)


def temporary():
    @ti.kernel
    def pick(mode: ti.template()) -> ti.i32:
        v = ti.math.ivec3(2, 3, 5)
        r = 0
        if ti.static(mode == 0):
            pair = v.zy
            r = pair.x
        elif ti.static(mode == 1):
            r = v.zy.x
        else:
            r = v[1:3][1]
        return r

    assert pick(0) == 5
    errors = []
    for mode in (1, 2):
        try:
            assert pick(mode) == 5
        except (RuntimeError, AssertionError) as exc:
            errors.append((mode, str(exc).splitlines()[:1]))
    if errors:
        raise AssertionError(errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arch", choices=["cpu", "cuda", "vulkan"])
    parser.add_argument("case", choices=["field", "temporary"])
    args = parser.parse_args()
    ti.init(
        arch=getattr(ti, args.arch),
        enable_fallback=False,
        offline_cache=False,
        debug=args.case == "temporary",
    )
    (field if args.case == "field" else temporary)()
