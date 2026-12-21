"""Compare ABI-compatible runtime builds on the same Vulkan device.

python vulkan_integer_reductions.py old/native current/native [candidate/native]
Use the same Forge Python installation for all builds. Each worker loads
one native runtime. The parent alternates the order of the timed batches.
"""

import argparse
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


def worker(n, batch):
    import taichi_forge as ti
    from taichi_forge_runtime import _native

    ti.init(arch=ti.vulkan, enable_fallback=False, offline_cache=False)
    path = Path(_native.loaded_path()).resolve()
    if path.parent != Path(os.environ["TAICHI_NATIVE_RUNTIME_DIR"]).resolve():
        raise RuntimeError(f"unexpected native runtime {path}")
    src = ti.field(ti.i32, n)
    total = ti.field(ti.i32, ())
    other = ti.field(ti.i32, ())
    bins = ti.field(ti.i32, 32)
    outputs = [ti.field(ti.i32) for _ in range(16)]
    ti.root.place(*outputs)
    data = np.random.default_rng(17).integers(-127, 128, n, dtype=np.int32)
    src.from_numpy(data)

    def reduction(op):
        @ti.kernel
        def run():
            for i in range(n):
                op(total[None], src[i])

        return run

    @ti.kernel
    def count():
        for i in range(n):
            total[None] += 1

    @ti.kernel
    def returned() -> ti.i32:
        value = 17
        for i in range(n):
            value += src[i]
        return value

    @ti.kernel
    def short():
        for i in range(4096):
            total[None] += src[i]

    @ti.kernel
    def scatter():
        for i in range(n):
            bins[i & 31] += src[i]

    @ti.kernel
    def shifted(k: ti.i32):
        for i in range(n):
            total[None] += src[i] + k

    @ti.kernel
    def fixed():
        for i in range(n):
            bins[3] += src[i]

    @ti.kernel
    def dynamic(size: ti.i32):
        for i in range(size):
            total[None] += src[i]

    @ti.kernel
    def predicate(k: ti.i32):
        for i in range(n):
            total[None] += ti.cast(src[i] > k, ti.i32)

    @ti.kernel
    def branch(k: ti.i32):
        for i in range(n):
            if src[i] > k:
                total[None] += 1

    @ti.kernel
    def masked():
        for i in range(n):
            if i & 1:
                total[None] += src[i - 1]

    @ti.kernel
    def pair():
        for i in range(n):
            total[None] += src[i]
            other[None] += src[i] & 1

    @ti.kernel
    def many(width: ti.template()):
        for i in range(n):
            value = src[i]
            for j in ti.static(range(width)):
                outputs[j][None] += value + j

    @ti.kernel
    def cells():
        for i in range(n):
            for j in ti.static(range(4)):
                bins[j] += src[i] + j

    cases = {
        "count": (count, n),
        "add": (reduction(ti.atomic_add), data.sum()),
        "sub": (reduction(ti.atomic_sub), -data.sum()),
        "min": (reduction(ti.atomic_min), min(0, data.min())),
        "max": (reduction(ti.atomic_max), max(0, data.max())),
        "and": (reduction(ti.atomic_and), np.bitwise_and.reduce(data)),
        "or": (reduction(ti.atomic_or), np.bitwise_or.reduce(data)),
        "xor": (reduction(ti.atomic_xor), np.bitwise_xor.reduce(data)),
        "returned": (returned, 17 + data.sum()),
        "shifted": (partial(shifted, 1), data.sum() + n),
        "fixed": (fixed, data.sum()),
        "dynamic": (partial(dynamic, n), data.sum()),
        "dynamic_short": (partial(dynamic, 4096), data[:4096].sum()),
        "predicate": (partial(predicate, 3), (data > 3).sum()),
        "branch": (partial(branch, 3), (data > 3).sum()),
        "rare": (partial(branch, 126), (data > 126).sum()),
        "never": (partial(branch, 127), 0),
        "masked": (masked, data[: n - 1 : 2].sum()),
        "cells": (cells, data.sum() + n * np.arange(4, dtype=np.int64)),
        "pair": (pair, np.array([data.sum(), (data & 1).sum()])),
        "short": (short, data[:4096].sum()),
        "scatter": (scatter, np.bincount(np.arange(n) & 31, weights=data)),
    }

    for width in (3, 4, 8, 16):
        expected = data.sum() + n * np.arange(width, dtype=np.int64)
        cases[f"targets_{width}"] = (partial(many, width), expected)

    def init(name):
        if name.startswith("targets_"):
            for field in outputs[: len(cases[name][1])]:
                field[None] = 0
            return
        if name in ("scatter", "fixed", "cells"):
            bins.fill(0)
        elif name != "returned":
            total[None] = -1 if name == "and" else 0
            if name == "pair":
                other[None] = 0

    errors = {}
    for name, (kernel, expected) in cases.items():
        init(name)
        actual = kernel()
        if name.startswith("targets_"):
            actual = np.array([field[None] for field in outputs[: len(expected)]])
        elif name == "pair":
            actual = np.array([total[None], other[None]])
        elif name == "fixed":
            actual = bins[3]
        elif name == "cells":
            actual = bins.to_numpy()[:4]
        elif name != "returned":
            actual = bins.to_numpy() if name == "scatter" else total[None]
        errors[name] = int(np.count_nonzero(actual != expected))
    print(
        "RESULT",
        json.dumps(
            dict(
                pid=os.getpid(),
                path=str(path),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                commit=ti._lib.core.get_commit_hash(),
                errors=errors,
            )
        ),
        flush=True,
    )
    for line in sys.stdin:
        name = line.strip()
        kernel = cases[name][0]
        init(name)
        kernel()
        ti.sync()
        # Field reductions enqueue a batch. The returned scalar synchronizes
        # each call, so compare it only against the same case on another build.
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
                    "-IBu" if sys.flags.isolated else "-Bu",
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
                if count:
                    raise AssertionError((directory, name, count))
        names = list(metadata[0]["errors"])
        order = list(range(len(procs)))
        # Discard two warm rounds, then counterbalance worker order by case.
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
    parser.add_argument("--n", type=int, default=2**20 + 3)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=24)
    parser.add_argument("--out", default="integer_reductions.json")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not (4096 <= args.n <= 2**24 and args.batch > 0 and args.rounds > 0):
        parser.error("n must be in [4096, 2**24] and counts must be positive")
    if args.worker:
        worker(args.n, args.batch)
    elif len(args.runtime) >= 2:
        compare(args)
    else:
        parser.error("provide at least two runtime directories")
