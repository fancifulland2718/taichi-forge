"""Compare ABI-compatible runtime builds on the same Vulkan device.

python benchmarks/vulkan_field_coherence.py old/native current/native [candidate/native]
Use directories containing the shared runtime. The first is an unfixed control.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np


def decorations(kernels, ti):
    module = ti.aot.Module(ti.vulkan)
    for kernel in kernels.values():
        module.add_kernel(kernel)
    counts = {}
    with tempfile.TemporaryDirectory() as out:
        module.save(out)
        for name in kernels:
            paths = list(Path(out).glob(name + "*.spv"))
            assert len(paths) == (2 if name == "pingpong" else 1), paths
            counts[name] = 0
            for spv in paths:
                words = np.fromfile(spv, "<u4")
                i = 5  # SPIR-V header
                while i < len(words):
                    size = int(words[i]) >> 16
                    assert size > 0
                    # OpDecorate <target> Coherent
                    if int(words[i]) & 65535 == 71 and words[i + 2] == 23:
                        counts[name] += 1
                    i += size
    return counts


def worker(n, batch):
    import taichi_forge as ti
    from taichi_forge_runtime import _native

    ti.init(arch=ti.vulkan, enable_fallback=False, offline_cache=False)
    path = Path(_native.loaded_path()).resolve()
    assert path.parent == Path(os.environ["TAICHI_NATIVE_RUNTIME_DIR"]).resolve(), path
    x, y = ti.field(ti.f32, n), ti.field(ti.f32, n)
    ti.sync()
    # Separate root for a control with no read/write descriptor.
    z = ti.field(ti.f32, n)

    @ti.kernel
    def separate():
        for i in range(n):
            z[i] = x[i] + 1

    @ti.kernel
    def copy():
        for i in range(n):
            y[i] = x[i] + 1

    @ti.kernel
    def stencil():
        for i in range(n):
            s = 0.0
            for j in ti.static(range(-4, 5)):
                s += x[(i + j) & (n - 1)]
            y[i] = s

    @ti.kernel
    def mixed():
        # Same nine reads, plus a read/write sibling in the same SNode root.
        # A correct split still has a Coherent decoration for y.
        for i in range(n):
            s = 0.0
            for j in ti.static(range(-4, 5)):
                s += x[(i + j) & (n - 1)]
            y[i] = y[i] + s

    @ti.kernel
    def gather():
        for i in range(n):
            y[i] = x[(i * 997) & (n - 1)]

    # Periodic 2D Jacobi update. Opposite field effects in the second
    # dispatch must still create a dependency on the first dispatch.
    width = 1 << ((n.bit_length() - 1) // 2)

    @ti.func
    def smooth(src: ti.template(), i):
        row = i & ~(width - 1)
        left = row | ((i - 1) & (width - 1))
        right = row | ((i + 1) & (width - 1))
        return 0.5 * src[i] + 0.125 * (
            src[left]
            + src[right]
            + src[(i - width) & (n - 1)]
            + src[(i + width) & (n - 1)]
        )

    @ti.kernel
    def pingpong():
        for i in range(n):
            y[i] = smooth(x, i)
        for i in range(n):
            x[i] = smooth(y, i)

    @ti.kernel
    def inplace():
        for i in range(n):
            x[i] = x[i] + 1

    @ti.kernel
    def reload():
        for i in range(n):
            x[i] = ti.cast(i, ti.f32)
            y[i] = x[i]

    kernels = dict(
        separate=separate,
        copy=copy,
        stencil=stencil,
        mixed=mixed,
        gather=gather,
        inplace=inplace,
        reload=reload,
        pingpong=pingpong,
    )
    a = np.arange(n, dtype=np.int32)
    initial = (a % 251).astype("f")
    ref = dict(
        separate=initial + 1,
        copy=initial + 1,
        inplace=initial + 1,
        stencil=sum(np.roll(initial, j) for j in range(-4, 5)),
        gather=initial[(a * 997) & (n - 1)],
        reload=a,
    )
    ref["mixed"] = ref["stencil"] + 1
    grid = initial.reshape(-1, width)
    for _ in range(2):
        grid = 0.5 * grid + 0.125 * sum(
            np.roll(grid, d, axis) for axis in (0, 1) for d in (-1, 1)
        )
    ref["pingpong"] = grid.ravel()
    errors = {}
    for name, kernel in kernels.items():
        x.from_numpy(initial if name != "reload" else np.full(n, -1, "f"))
        if name == "mixed":
            y.fill(1)
        kernel()
        out = x if name in ("inplace", "pingpong") else z if name == "separate" else y
        errors[name] = int(np.count_nonzero(out.to_numpy() != ref[name]))
        if name == "reload":
            np.testing.assert_array_equal(x.to_numpy(), a)
    ti.sync()
    print(
        "RESULT",
        json.dumps(
            dict(path=str(path), errors=errors, coherent=decorations(kernels, ti))
        ),
        flush=True,
    )
    for line in sys.stdin:
        name = line.strip()
        kernel = kernels[name]
        x.from_numpy(initial)
        if name == "mixed":
            y.fill(1)
        kernel()
        ti.sync()
        t = time.perf_counter_ns()
        for _ in range(batch):
            kernel()
        ti.sync()
        elapsed = (time.perf_counter_ns() - t) / batch / 1000
        print("RESULT", elapsed, flush=True)


def receive(p):
    for line in p.stdout:
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    raise RuntimeError(f"worker exited with {p.wait()}")


def compare(args):
    procs = []
    metadata = []
    samples = []
    try:
        for directory in args.runtime:
            env = dict(
                os.environ, TAICHI_NATIVE_RUNTIME_DIR=str(Path(directory).resolve())
            )
            p = subprocess.Popen(
                [
                    sys.executable,
                    __file__,
                    "--worker",
                    "--n",
                    str(args.n),
                    "--batch",
                    str(args.batch),
                ],
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            )
            procs.append(p)
            info = receive(p)
            print(info, flush=True)
            metadata.append(info)
            for name, count in info["errors"].items():
                if count and (len(procs) != 1 or name != "reload"):
                    raise AssertionError((directory, name, count))
        names = list(metadata[0]["errors"])
        order = list(range(len(procs)))
        for r in range(-2, args.rounds):
            row = {}
            for j, name in enumerate(names):
                values = [None] * len(order)
                k = (r // 2 + j) % len(order)
                seq = order[k:] + order[:k]
                for i in (seq if r % 2 == 0 else reversed(seq)):
                    p = procs[i]
                    p.stdin.write(name + "\n")
                    p.stdin.flush()
                    values[i] = receive(p)
                row[name] = values
            if r >= 0:
                samples.append(row)
        Path(args.out).write_text(
            json.dumps(
                dict(n=args.n, batch=args.batch, builds=metadata, microseconds=samples),
                indent=2,
            )
        )
        for name in names:
            a = np.array([row[name] for row in samples])
            print(
                name,
                "us p50/p90",
                np.round(np.percentile(a, [50, 90], axis=0), 2).tolist(),
                "paired %",
                np.round(np.median(a / a[:, :1] - 1, axis=0) * 100, 1).tolist(),
            )
    finally:
        for p in procs:
            p.stdin.close()
            p.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", nargs="*")
    parser.add_argument("--n", type=int, default=2**21)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=24)
    parser.add_argument("--out", default="coherence.json")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not (
        0 < args.n <= 2**24
        and args.n & (args.n - 1) == 0
        and args.batch > 0
        and args.rounds > 0
    ):
        parser.error("n must be a power of two up to 2**24 and counts must be positive")
    if args.worker:
        worker(args.n, args.batch)
    elif len(args.runtime) >= 2:
        compare(args)
    else:
        parser.error("provide at least two runtime directories")
