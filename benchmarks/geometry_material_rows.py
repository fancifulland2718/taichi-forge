"""Cost of fixed and changing material supports. No application assets."""

import argparse
import json
import tracemalloc
from time import perf_counter

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry import MaterialRows
from taichi_forge.geometry._material.world_surface import WorldSurface

from benchmarks.geometry_ray_precision import identity


def measured(fn):
    ti.sync()
    start = perf_counter()
    fn()
    ti.sync()
    return (perf_counter() - start) * 1000


def profile(worlds, layout, concentrated, reps, width=4, reuse=False):
    # One shared request table. The two distributions have identical field sizes.
    rng = np.random.default_rng(3304)
    count = 64
    n = count * width
    indices = np.arange(n, dtype="i").reshape(count, width)
    if concentrated:
        indices[:] = indices[0]
    alt = (indices + width) % n
    faces = np.arange(count, dtype="i")
    cells = faces.copy() if width == 4 else np.full(count, -1, "i")
    p = rng.random((n, 3), dtype=np.float32)
    mesh = ti.Mesh(p, np.arange(n, dtype="i").reshape(count, width))
    surface = mesh.boundary if width == 4 else mesh.faces
    shape = (worlds * n,) if layout == "flat" else (n, worlds)
    x, v, out = [ti.Vector.field(3, ti.f32, shape=shape) for _ in range(3)]

    def pack(a):
        return a.reshape(-1, 3) if layout == "flat" else a.transpose(1, 0, 2).copy()

    x.from_numpy(pack(np.tile(p, (worlds, 1, 1))))
    v.from_numpy(pack(rng.uniform(-1, 1, (worlds, n, 3)).astype("f")))
    view = WorldSurface(surface, worlds, x, v, out, layout=layout)
    view.update_all()
    weights = rng.random((worlds, count, width), dtype=np.float32)
    weights /= weights.sum(2, keepdims=True)
    other = np.roll(weights, 1, axis=2)
    J = rng.uniform(-1, 1, (worlds, count, 3)).astype("f")
    start = perf_counter()
    rows = MaterialRows(view, indices, faces, cells, capacity=worlds * count)
    rows.refresh(J, weights=weights)
    ti.sync()
    cold = (perf_counter() - start) * 1.0e3
    summary = ti.Vector.ndarray(3, ti.f32, shape=1)

    @ti.kernel
    def read(y: ti.types.ndarray(ti.math.vec3, 1)):
        y[0] = out[view.row(worlds - 1, 0)]

    def clear():
        out.fill(0)

    def reset():
        rows.replace(indices, faces, cells)
        rows.refresh(J, weights=weights)

    def frame(method, refresh=False, change=False, repeat=1):
        if change:
            rows.replace(alt if flip[0] else indices, faces, cells)
            rows.refresh(J, weights=other if flip[0] else weights)
        elif refresh:
            rows.refresh(None, weights=other if flip[0] else weights)
        clear()
        for _ in range(repeat):
            rows.apply(method=method)
        read(summary)
        summary.to_numpy()

    methods = ("atomic", "stable", "shared")
    flip = [0]
    # One cold run per specialization. Compare stable repeatability and
    # roundoff separately against a source-order independent f64 sum.
    compile_ms = {}
    diffs = {}
    expected = np.zeros((worlds, n, 3))
    for j in range(count):
        expected[:, indices[j]] += weights[:, j, :, None].astype(float) * J[:, j, None, :]
    for m in methods:
        compile_ms[m] = round(measured(lambda: frame(m)), 4)
        actual = out.to_numpy()
        err = np.max(abs(actual - pack(expected)))
        assert err < 2.0e-5
        frame(m)
        diffs[m] = [float(err), int(np.count_nonzero(actual != out.to_numpy()))]
        if m != "atomic":
            assert diffs[m][1] == 0
    if reuse:
        # Measure the complete lifetime of a permutation, not just one sum.
        for repeat in (8, 128):
            pairs = []
            for trial in range(reps):
                pair = {}
                for m in (("atomic", "shared") if trial % 2 == 0 else ("shared", "atomic")):

                    def lifetime():
                        reset()
                        for _ in range(repeat):
                            frame(m)

                    pair[m] = measured(lifetime)
                pairs.append([pair["atomic"], pair["shared"]])
            pairs = np.array(pairs)
            print(
                "lifetime",
                repeat,
                np.percentile(pairs, [50, 99], axis=0).T.round(4).tolist(),
                int(np.sum(pairs[:, 1] < pairs[:, 0])),
                flush=True,
            )
        return
    stable_bytes = rows.prepare_stable().topology_bytes
    shared_bytes = rows.prepare_shared().topology_bytes

    def q(data):
        return np.percentile(data, [50, 99]).round(5).tolist()

    def compare(tasks):
        samples = {key: [] for key in tasks}
        order = list(tasks)
        for i in range(-2, reps):
            flip[0] = i % 2
            for key in order:
                elapsed = measured(tasks[key])
                if i >= 0:
                    samples[key].append(elapsed)
            order = order[1:] + order[:1]
        return {key: q(seq) for key, seq in samples.items()}

    fixed = compare({m: lambda m=m: frame(m) for m in methods})
    apply = compare({m: lambda m=m: rows.apply(method=m) for m in methods})

    def readback():
        read(summary)
        summary.to_numpy()

    parts = compare(
        {
            "clear": clear,
            "refresh": lambda: rows.refresh(None, weights=other if flip[0] else weights),
            "readback": readback,
            "idle_sync": ti.sync,
        }
    )
    changed = compare({m: lambda m=m: frame(m, refresh=True) for m in methods})
    full = compare({m: lambda m=m: frame(m, change=True) for m in methods})
    construction = {"support": [], "stable": [], "shared": []}
    for _ in range(reps):
        construction["support"].append(measured(reset))
        construction["stable"].append(measured(rows.prepare_stable))
        construction["shared"].append(measured(rows.prepare_shared))
    build = {key: q(seq) for key, seq in construction.items()}
    peaks = {}
    for m in methods:
        tracemalloc.start()
        frame(m, change=True)
        ti.sync()
        peaks[m] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    print(
        json.dumps(
            dict(
                worlds=worlds,
                width=width,
                layout=layout,
                hotspot=concentrated,
                cold=round(cold, 4),
                first=compile_ms,
                errors=diffs,
                topology=[stable_bytes, shared_bytes],
                buffers=12 * (rows.entries + worlds * n),
                host_peak=peaks,
                build=build,
                parts=parts,
                apply=apply,
                fixed=fixed,
                weights=changed,
                replace=full,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arch", choices=["cpu", "cuda", "vulkan"])
    p.add_argument("--reps", type=int, default=24)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--reuse", action="store_true")
    a = p.parse_args()
    arch = getattr(ti, a.arch)
    ti.init(arch=arch, enable_fallback=False, fast_math=False, offline_cache=False)
    assert ti.cfg.arch == arch
    print(identity(arch), a.reps)
    if a.reuse:
        profile(1024, "flat", True, a.reps, reuse=True)
        raise SystemExit
    for w in ([1] if a.quick else [1, 128, 1024]):
        for hotspot in (False, True):
            profile(w, "flat", hotspot, a.reps)
    profile(128, "columns", True, a.reps)
    profile(128, "flat", True, a.reps, width=3)
