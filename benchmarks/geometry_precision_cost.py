"""Precision throughput. Instrumentation is a separate static specialization."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._queries.triangle import _ray_dispatch as _geo_ray_dispatch
from taichi_forge.geometry._queries.triangle import _ray_policy as _geo_ray_policy

from benchmarks.geometry_ray_boundary import arrays, endpoint_families
from benchmarks.geometry_ray_precision import identity


def measure(save, n=65536):
    assert n % 4096 == 0
    modes = ("r4", "mixed", "full")
    policies = {m: _geo_ray_policy(m) for m in modes}
    mask = ti.ndarray(ti.i32, shape=n)
    output = ti.Vector.ndarray(4, ti.f32, shape=n)
    vec = ti.types.ndarray(ti.math.vec3, 1)

    @ti.kernel
    def batch(
        tri: ti.types.ndarray(ti.math.vec3, 2),
        p: vec,
        d: vec,
        flags: ti.types.ndarray(ti.i32, 1),
        out: ti.types.ndarray(ti.math.vec4, 1),
        policy: ti.template(),
        diagnostics: ti.template(),
    ):
        for i in range(p.shape[0]):
            h = ti.select(flags[i] != 0, 1.0, 2.0)
            ok, t, w, front, risk, integer = _geo_ray_dispatch(
                p[i], d[i], tri[i, 0], tri[i, 1], tri[i, 2], 0.0, h, policy
            )
            if ti.static(diagnostics):
                out[i] = ti.math.vec4(
                    ti.cast(risk, ti.f32),
                    ti.cast(integer, ti.f32),
                    ti.cast(ok, ti.f32),
                    w[1] + t + ti.cast(front, ti.f32),
                )
            else:
                out[i] = ti.math.vec4(ti.cast(ok, ti.f32), t, w[1], ti.cast(front, ti.f32))

    rng = np.random.default_rng(58)
    for name, (tri, p, d) in endpoint_families():
        if name not in ("k20", "shift0"):
            continue
        args = [arrays(np.tile(x, (n // 4096,) + (1,) * (x.ndim - 1))) for x in (tri, p, d)]
        for rate in ((0, 1, 10, 100) if name == "k20" else (100,)):
            for clustered in ((True, False) if rate in (1, 10) else (True,)):
                flags = np.zeros(n, np.int32)
                flags[: round(n * rate / 100)] = 1
                if not clustered:
                    rng.shuffle(flags)
                mask.from_numpy(flags)
                info = {}
                times = {k: [] for k in modes}

                def call(m, diagnostics):
                    batch(*args, mask, output, policies[m], diagnostics)

                for m in modes:
                    call(m, True)
                    y = output.to_numpy()
                    groups = y[:, 0].reshape(-1, 32).sum(1)
                    for _ in range(5):
                        call(m, False)
                    result = output.to_numpy()
                    info[m] = dict(
                        rows=n,
                        risk=int(y[:, 0].sum()),
                        integer=int(y[:, 1].sum()),
                        wide=int((y[:, 0] - y[:, 1]).sum()) if policies[m] & 2 else 0,
                        groups32=np.bincount(groups.astype(int), minlength=33).tolist(),
                        errors=int((result[:, 0] == 0).sum()),
                    )
                    if m != "r4":
                        assert info[m]["errors"] == 0, info[m]
                for _ in range(21):
                    for m in rng.permutation(modes):
                        begin = time.perf_counter_ns()
                        for _ in range(8):
                            call(m, False)
                        ti.sync()
                        times[m].append((time.perf_counter_ns() - begin) / 8000.0)
                for m in modes:
                    us = float(np.median(times[m]))
                    info[m].update(batch_us=us, million_per_second=n / us)
                key = f"{name}-{rate}-" + ("packed" if clustered else "random")
                print(key, [round(info[m]["batch_us"], 2) for m in modes], flush=True)
                save(key, info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.output.read_text()) if args.output.exists() else {}
    for name in ("cpu", "cuda", "vulkan"):
        if data.get(name, {}).get("complete"):
            continue
        arch = getattr(ti, name)
        ti.init(arch=arch, enable_fallback=False, offline_cache=False)
        assert ti.cfg.arch == arch
        data[name] = dict(device=identity(arch))

        def save(key, value):
            data[name][key] = value
            tmp = args.output.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=1) + "\n")
            tmp.replace(args.output)

        measure(save)
        save("complete", True)
        ti.reset()
