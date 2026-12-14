"""Probe arithmetic feature masks, independently of f64 atomic support."""

import argparse
import json

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._queries.triangle import _ray_dispatch as _geo_ray_dispatch
from taichi_forge.geometry._queries.triangle import _ray_policy as _geo_ray_policy
from benchmarks.geometry_ray_boundary import endpoint_families
from benchmarks.geometry_ray_precision import identity


def probe(mode):
    policy = _geo_ray_policy("mixed", f64=mode in ("both", "fp"), i64=mode in ("both", "int"))
    tri, o, d = dict(endpoint_families(32))["shift13"]
    x = np.concatenate((tri, o[:, None], d[:, None]), axis=1).astype(np.float32)
    output = np.zeros((32, 4), np.float32)

    @ti.kernel
    def arithmetic_probe(source: ti.types.ndarray(ti.math.vec3, 2), result: ti.types.ndarray(ti.f32, 2)):
        for i in range(source.shape[0]):
            hit, t, w, front, _, _ = _geo_ray_dispatch(
                source[i, 3], source[i, 4], source[i, 0], source[i, 1], source[i, 2], 0.0, 1.0, policy
            )
            result[i, 0] = ti.cast(hit, ti.f32)
            result[i, 1] = t
            result[i, 2] = w[1]
            result[i, 3] = ti.cast(front, ti.f32)

    arithmetic_probe(x, output)
    if policy & 2:
        assert output[:, 0].all()
    return dict(policy=policy, misses=int((output[:, 0] == 0).sum()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arch", choices=["cpu", "cuda", "vulkan"])
    p.add_argument("mask", choices=["both", "fp", "int", "none"])
    p.add_argument("--ir", action="store_true")
    args = p.parse_args()
    arch = getattr(ti, args.arch)
    ti.init(arch=arch, offline_cache=False, enable_fallback=False, print_ir=args.ir)
    assert ti.cfg.arch == arch and ti.cfg.default_fp == ti.f32
    print(json.dumps(dict(**identity(arch), **probe(args.mask))))
