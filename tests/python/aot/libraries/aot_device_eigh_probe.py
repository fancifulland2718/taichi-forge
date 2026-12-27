"""Replay metric and standard eigenproblems with only the standalone Runtime."""

from array import array
from contextlib import ExitStack
import math
import os
import sys

from taichi_forge_runtime.aot import AotError, Runtime


MODES = ("values", "vectors", "dual", "eig_status")
I = [1, 0, 0, 1]
M = [2, 1, 1, 2]
K = [3, 0, 0, 0]
SHIFT = [5, 1, 1, 2]
PEER = [-1, 0, 0, 4]
A = [0, 2, 0, 0, 2, 0, 0, 0, 0, 0, 1, -1, 0, 0, -1, 1]


def shapes(group):
    batch, n, r = {"batch": ((2,), 2, 2), "single": ((), 4, 1)}[group]
    a = {k: (*batch, n, n) for k in ("a", "vectors", "dual")}
    a.update(values=(*batch, n), rhs=(*batch, n, r), out=(*batch, n, r),
             eig_status=batch or (1,), status=batch or (1,))
    if batch:
        a.update(m=a["a"], factor=a["a"], factor_status=batch)
    return a


def reads(name):
    if name == "refresh":
        return "m", "a", "rhs"
    if name == "stiffness":
        return "factor", "factor_status", "a", "rhs"
    if name in ("standard", "limited"):
        return "a", "rhs"
    return (*MODES, "rhs")


def cases(dtype, group="batch", extended=False):
    if group == "single":
        initial = dict(a=A, rhs=[1, 0, 0, 0])
        yield "signed", "standard", initial, (0, 0)
        yield "zero-mode", "null", dict(rhs=[0, 0, 1, 0]), (0, 0)
        yield "zero", "standard", dict(a=[0] * 16), (0, 0)
        yield "full", "null", {}, (0, 0)
        dense = [3, 1, 2, 3, 1, -2, 1, 0, 2, 1, 4, 1, 3, 0, 1, 1]
        yield "limit", "limited", dict(a=dense), (1, -2)
        yield "recovered", "limited", initial, (0, 0)
        return

    ok = (0, 0, 0)
    initial = dict(m=M + I, a=K + PEER, rhs=I + I)
    yield "weighted", "refresh", initial, ok
    yield "shift", "stiffness", dict(a=SHIFT + PEER), ok
    yield "rhs", "project", dict(rhs=[2, -1, 3, 0] + I), ok
    exponent = 90 if dtype == "f32" else 700
    for power in (exponent, -exponent):
        scale = 2.0**power
        change = dict(a=[v * scale for v in K] + PEER, m=[v * scale for v in M] + I)
        yield "large" if power > 0 else "small", "refresh", change, ok
    if extended:
        yield "singular", "refresh", dict(m=[1] * 4 + I), (2, -2, -2)
        yield "invalid-m", "refresh", dict(m={0: math.inf}), (-1, -2, -2)
        yield "restore", "refresh", initial, ok
        yield "invalid-k", "stiffness", dict(a={2: math.nan}), (0, -1, -2)
        yield "previous", "project", {}, (0, -1, -2)
        yield "repair-k", "stiffness", dict(a=K + PEER), ok
        yield "invalid-x", "project", dict(rhs={3: math.inf}), (0, 0, -1)
        yield "repair-x", "project", dict(rhs=I + I), ok
        yield "unordered", "project", dict(values={0: 3}), (0, 0, -2)
        yield "broken-factor", "stiffness", dict(factor={0: 0}), (0, -2, -2)
        yield "restored", "refresh", initial, ok


def check(label, name, dtype, data, codes):
    batch = "m" in data
    n, r = (2, 2) if batch else (4, 1)
    states = [data[k] for k in (("factor_status",) if batch else ()) + ("eig_status", "status")]
    assert states == [[code, 0] if batch else [code] for code in codes], (label, states, codes)
    # Signed spectrum, original residual, reconstruction, orthogonality, dual,
    # repeated eigenspace projector and action on the supplied RHS.
    metrics = [0.0] * 7
    tol = 3e-5 if dtype == "f32" else 5e-13

    def compare(slot, x, y):
        err = abs(x - y)
        assert err < tol, (label, name, slot, x, y)
        metrics[slot] = max(metrics[slot], err)

    for p in range(2 if batch else 1):
        def part(key):
            size = len(data[key]) // (2 if batch else 1)
            return data[key][p * size:(p + 1) * size]

        values, q, d, rhs, out = map(part, ("values", "vectors", "dual", "rhs", "out"))
        if data["status"][p]:
            assert not any(out)
            if data["eig_status"][p]:
                assert not any(values + q + d)
            continue

        a = part("a")
        if batch:
            m = part("m")
            scale = m[0] / 2 if not p else 1.0
            expected = [-1, 4] if p else ([1, 3] if a[2] else [0, 2])
            target = [0, 0, *rhs[2:]] if p else [*rhs[:2], -rhs[0] / 2, -rhs[1] / 2]
        else:
            m = [int(i == j) for i in range(n) for j in range(n)]
            scale = 1.0
            expected = [-2, 0, 2, 2] if any(a) else [0] * 4
            if any(a):
                target = [0, 0, 0.5, 0.5] if name == "null" else [0.5, 0.5, 0, 0]
            else:
                target = rhs if name == "null" else [0] * 4

        # Normalize K and M by the same known scalar for absolute errors.
        q = [x * math.sqrt(scale) for x in q]
        d = [x / math.sqrt(scale) for x in d]
        mq = [math.fsum(m[i*n+k] / scale * q[k*n+j] for k in range(n)) for i in range(n) for j in range(n)]
        for i in range(n):
            compare(0, values[i], expected[i])
            for j in range(n):
                compare(1, math.fsum(a[i*n+k] / scale * q[k*n+j] for k in range(n)), mq[i*n+j] * values[j])
                compare(2, math.fsum(d[i*n+k] * values[k] * d[j*n+k] for k in range(n)), a[i*n+j] / scale)
                compare(3, math.fsum(q[k*n+i] * mq[k*n+j] for k in range(n)), int(i == j))
                compare(4, d[i*n+j], mq[i*n+j])
                if not batch and any(a):
                    proj = 0.5 if i // 2 == j // 2 else 0.0
                    if i >= 2 and i != j:
                        proj = -proj
                    compare(5, math.fsum(q[i*n+k] * q[j*n+k] for k in (2, 3)), proj)
            for j in range(r):
                compare(6, out[i*r+j], target[i*r+j])
    print("CHECK", name, label, dtype, *metrics, *states)


def storage(name, dtype):
    if name in ("factor_status", "eig_status", "status"):
        return "i32", "i"
    return dtype, "f" if dtype == "f32" else "d"


def replay(runtime, module, dtype, group="batch", extended=False):
    layout = shapes(group)
    frames = list(cases(dtype, group, extended))
    buffers = {k: runtime.ndarray(storage(k, dtype)[0], shape) for k, shape in layout.items()}

    def write(k, values):
        if isinstance(values, dict):
            old = read(k)
            for pos, v in values.items():
                old[pos] = v
            values = old
        buffers[k].write(array(storage(k, dtype)[1], values))

    def read(k):
        values = array(storage(k, dtype)[1])
        values.frombytes(buffers[k].read())
        return values.tolist()

    for k, shape in layout.items():
        write(k, [42] * math.prod(shape))
    before = {k: buf.read() for k, buf in buffers.items()}
    plans = {}
    with ExitStack() as stack:
        for name in dict.fromkeys(frame[1] for frame in frames):
            plan = module.execution_plan(name)
            keys = set(reads(name)) | set(MODES) | {"out", "status"}
            if name == "refresh":
                keys.update(("factor", "factor_status"))
            a = {k: buffers[k] for k in keys}
            bad = [
                dict(values=runtime.ndarray("i32", layout["values"])),
                dict(vectors=runtime.ndarray(dtype, (2,))),
                dict(rhs=runtime.ndarray(dtype, (math.prod(layout["rhs"]),))),
                dict(eig_status=runtime.ndarray("i32", (3,))),
                dict(status=a["eig_status"]), dict(out=a["rhs"]), dict(dual=a["vectors"]),
            ]
            if "factor" in a:
                bad.extend((dict(factor=a["vectors"]), dict(factor_status=a["eig_status"])))
            for replacement in bad:
                try:
                    with plan.prepare(module, dict(a, **replacement)):
                        pass
                except (AotError, RuntimeError, ValueError, TypeError):
                    continue
                raise AssertionError("Accepted incompatible mode bindings")
            plans[name] = stack.enter_context(plan.prepare(module, a))
        assert before == {k: buf.read() for k, buf in buffers.items()}
        for label, name, changes, codes in frames:
            for key, vals in changes.items():
                write(key, vals)
            saved = {k: buffers[k].read() for k in reads(name)}
            with plans[name].submit() as ticket:
                ticket.wait()
            assert all(buffers[k].read() == v for k, v in saved.items())
            data = {k: read(k) for k in layout}
            check(label, name, dtype, data, codes)
        for name, call in plans.items():
            assert call.info["dispatch_count"] == (3 if name == "refresh" else 1 if name in ("project", "null") else 2)
            assert call.info["launches"] == sum(f[1] == name for f in frames)
            print("PLAN", runtime.arch, name, dtype, call.info)


def main(arch, path, dtype="f32", mode="batch"):
    index = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=index) as runtime:
        if arch == "vulkan":
            caps = runtime.device_capabilities()
            print("Vulkan device", index, "f64", caps.get("spirv_has_float64"), "i64", caps.get("spirv_has_int64"))
        with runtime.load_module(path) as module:
            replay(runtime, module, dtype, extended=mode == "all")
            if mode == "all":
                replay(runtime, module, dtype, "single")
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
