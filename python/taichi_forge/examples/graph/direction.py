"""A double-precision direction and a fourfold anisotropy response."""

import argparse
from contextlib import closing
import math

import numpy as np
import taichi_forge as ti


@ti.kernel
def directions(
    gy: ti.types.ndarray(ti.f64, 1),
    gx: ti.types.ndarray(ti.f64, 1),
    radians: ti.types.ndarray(ti.f64, 1),
    theta: ti.types.ndarray(ti.f64, 1),
    sine: ti.types.ndarray(ti.f64, 1),
    cosine: ti.types.ndarray(ti.f64, 1),
):
    for i in gy:
        theta[i] = ti.atan2(gy[i], gx[i])
        sine[i] = ti.sin(radians[i])
        cosine[i] = ti.cos(radians[i])


@ti.kernel
def response(
    theta: ti.types.ndarray(ti.f64, 1),
    alpha: ti.types.ndarray(ti.f64, 1),
    coefficient: ti.types.ndarray(ti.f64, 1),
    derivative: ti.types.ndarray(ti.f64, 1),
):
    for i in theta:
        phi = 4 * (theta[i] - alpha[i])
        coefficient[i] = 1.0 + ti.cos(phi) * 0.125
        derivative[i] = -ti.sin(phi) * 0.5


OUTPUTS = ("theta", "sine", "cosine", "coefficient", "derivative")


def build_graph(size):
    arrays = {k: ti.ndarray(ti.f64, size) for k in ("gy", "gx", "radians", "alpha", *OUTPUTS)}
    builder = ti.graph.GraphBuilder()
    builder.dispatch(directions, *(arrays[k] for k in ("gy", "gx", "radians", "theta", "sine", "cosine")))
    builder.dispatch(response, *(arrays[k] for k in ("theta", "alpha", "coefficient", "derivative")))
    return builder.compile(), arrays


def export(graph, arrays, path):
    caps = ["spirv_has_float64", "spirv_has_int64"] if ti.cfg.arch == ti.vulkan else []
    module = ti.aot.Module(caps=caps)
    module.add_execution_plan("direction", graph, source_bindings=arrays)
    module.archive(str(path))


def run(archive=None):
    eps = 2.0**-33
    y = [3, -3, 3, -3, 1 + eps, 1 - eps, eps, -eps, 3 * 2.0**500, 3 * 2.0**-500, 2.0**-500, -1]
    x = [-4, 4, 4, -4, 1, 1, -1, -1, -4 * 2.0**500, -4 * 2.0**-500, 2.0**514, 2.0**-500]
    angles = [0, eps, -eps, 0.5, math.pi / 2 - eps, math.pi / 2 + eps, math.pi, -1, 2.0**40 + 0.125, -2.0**60, 2, -3]
    graph, arrays = build_graph(len(y))
    with closing(graph):
        if archive:
            export(graph, arrays, archive)
        bound = graph.bind({})
        for step in range(2):
            for name, values in (("gy", y), ("gx", x), ("radians", angles)):
                arrays[name].from_numpy(np.roll(np.asarray(values, dtype=np.float64), step))
            arrays["alpha"].fill(step * 0.125)
            graph.submit(bound).wait()
            paths = tuple(s.last_path for s in graph.execution_stats().segments)
            yield step, {k: arrays[k].to_numpy() for k in OUTPUTS}, paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--archive")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), fast_math=False, default_fp=ti.f32, enable_fallback=False, offline_cache=False)
    for step, results, paths in run(args.archive):
        print(step, {k: v.tolist() for k, v in results.items()}, paths)
