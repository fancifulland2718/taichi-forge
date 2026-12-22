"""Reuse one Forge feature matrix across two forwards before reverse backward.

The first column also supplies a late cotangent through an independent
Forge reader. Alternate which projection has its own save hook. Compare
a spare matrix, a manual copy, per-module snapshots and caller selection.
The first two paths assume the caller already knows every reader. The
inline path guards backward but has no gap before either current read.
Local and group both reserve the two readers at publication.
"""

import argparse
from contextlib import nullcontext
from statistics import median
from time import perf_counter_ns

import torch

import taichi_forge as ti


@ti.kernel
def publish(x: ti.types.ndarray(ti.f32, 2), level: ti.f32):
    for i, j in x:
        x[i, j] = level + (i + j) % 4


@ti.kernel
def column(x: ti.types.ndarray(ti.f32, 2), out: ti.types.ndarray(ti.f32, 1)):
    for i in out:
        out[i] = x[i, 0]


@ti.kernel
def combine(a: ti.types.ndarray(ti.f32, 1), b: ti.types.ndarray(ti.f32, 1), out: ti.types.ndarray(ti.f32, 1)):
    for i in out:
        out[i] = a[i] + 2 * b[i]


def project(x, w):
    with ti.interop.torch_cuda_saved_values():
        return x @ w


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=16)
    options = parser.parse_args()
    rows = options.rows
    if rows < 4 or rows % 4 or options.steps < 2:
        parser.error("use a positive multiple of four rows and at least two steps")
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    default, worker = torch.cuda.default_stream(), torch.cuda.Stream()
    banks = [ti.ndarray(ti.f32, (rows, 64)) for _ in range(2)]
    views = [ti.interop.torch_cuda_view(bank) for bank in banks]
    param = torch.ones(64, device="cuda", requires_grad=True)
    late = [torch.empty(rows, device="cuda") for _ in banks]
    out = torch.empty_like(param)
    modes = ("spare", "clone", "inline", "local", "group")

    def step(mode, first_local, check=False):
        queued = mode in ("local", "group")
        guarded = queued or mode == "inline"
        jobs = []
        with ti.interop.torch_cuda_pipeline() as pipe:
            for i in range(2):
                slot = i if mode == "spare" else 0
                bank, source = banks[slot], views[slot]
                pipe.launch_batch([(publish, (bank, float(i + 1)))])
                forward = ti.interop.defer_torch_cuda_read(bank) if queued else source
                current = ti.interop.defer_torch_cuda_read(bank) if queued else bank
                with torch.cuda.stream(worker):
                    if mode in ("group", "inline"):
                        policy = ti.interop.torch_cuda_saved_group(protect=True, snapshot=(forward,) if not i else ())
                    elif mode == "local":
                        policy = ti.interop.torch_cuda_saved_group()
                    else:
                        policy = nullcontext()
                    with policy as group, pipe.access(reads=(forward, param)) as resolved:
                        x = resolved[0] if queued else source
                        if mode == "local":
                            # The scheduler has to pass the selection into
                            # each module and protect the plain branch too.
                            with ti.interop.torch_cuda_saved_values(snapshot=(x,) if not i else ()):
                                y = x @ param
                        elif mode in ("group", "inline"):
                            y = project(x, param) if first_local == (i == 0) else x @ param
                        else:
                            if mode == "clone" and not i:
                                x = x.clone()
                            y = x @ param
                if check and guarded:
                    assert group.saved_count == 1 and group.snapshot_bytes == (0 if i else source.nbytes)
                    if queued:
                        assert forward.closed and not current.closed
                pipe.launch_batch([(column, (current, late[i]))])
                if check and queued:
                    assert current.closed
                jobs.append((y, group, x if not guarded else None, late[i]))
            grads = []
            for y, group, saved, cotangent in reversed(jobs):
                with torch.cuda.stream(worker):
                    if guarded:
                        access = group.consume(pipeline=pipe, reads=(cotangent,))
                    else:
                        access = pipe.access(reads=(saved, cotangent))
                    with access:
                        (dw,) = torch.autograd.grad(y, param, grad_outputs=cotangent)
                        grads.append(dw)
        ti.interop.launch_torch_batch([(combine, (grads[1], grads[0], out))])
        if check:
            for i, (y, _, _, _) in enumerate(jobs):
                torch.testing.assert_close(y, torch.full_like(y, (i + 2.5) * 64))

    # Four distinct rows repeat. Compute the reference independently.
    i = torch.arange(4, device="cuda")[:, None]
    j = torch.arange(64, device="cuda")[None, :]

    def reference(level):
        return ((level + (i + j) % 4) * (level + i)).sum(0).float() * (rows // 4)

    expected = reference(1) + 2 * reference(2)
    samples = {mode: [] for mode in modes}
    for mode in modes:
        for local_first in (True, False):
            step(mode, local_first, check=True)
            torch.testing.assert_close(out, expected)
    default.synchronize()
    for trial in range(8 * len(modes)):
        start = trial % len(modes)
        order = modes[start:] + modes[:start]
        if trial // len(modes) % 2:
            order = order[::-1]
        for mode in order:
            begin = perf_counter_ns()
            for index in range(options.steps):
                step(mode, index % 2 == 0)
            default.synchronize()
            samples[mode].append((perf_counter_ns() - begin) / options.steps / 1e6)
    for mode in modes:
        copied = 0 if mode == "spare" else views[0].nbytes
        print(f"{mode:8s} {median(samples[mode]):.4f} ms/pair, {copied} B copied/pair")


if __name__ == "__main__":
    main()
