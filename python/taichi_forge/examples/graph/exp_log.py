"""Double-precision decay and log-volume terms followed by a device update."""

import argparse
from contextlib import closing

import numpy as np
import taichi_forge as ti


@ti.kernel
def evaluate(
    exponent: ti.types.ndarray(ti.f64, 1),
    volume: ti.types.ndarray(ti.f64, 1),
    factor: ti.types.ndarray(ti.f64, 1),
    strain: ti.types.ndarray(ti.f64, 1),
):
    for i in exponent:
        factor[i] = ti.exp(exponent[i])
        strain[i] = ti.log(volume[i])


@ti.kernel
def update(
    factor: ti.types.ndarray(ti.f64, 1),
    strain: ti.types.ndarray(ti.f64, 1),
    weighted: ti.types.ndarray(ti.f64, 1),
):
    for i in factor:
        weighted[i] = factor[i] * strain[i]


def build_graph(size):
    arrays = {k: ti.ndarray(ti.f64, size) for k in ("exponent", "volume", "factor", "strain", "weighted")}
    builder = ti.graph.GraphBuilder()
    builder.dispatch(evaluate, arrays["exponent"], arrays["volume"], arrays["factor"], arrays["strain"])
    builder.dispatch(update, arrays["factor"], arrays["strain"], arrays["weighted"])
    return builder.compile(), arrays


def export(graph, arrays, path):
    caps = ["spirv_has_float64", "spirv_has_int64"] if ti.cfg.arch == ti.vulkan else []
    module = ti.aot.Module(caps=caps)
    module.add_execution_plan("exp_log", graph, source_bindings=arrays)
    module.archive(str(path))


def run(archive=None):
    eps = 2.0**-33
    exponents = np.array([-eps, eps, -0.25, 0.5, -500, 500, 0, 1], dtype=np.float64)
    volumes = np.array([1 - eps, 1 + eps, 0.75, 1.5, 2.0**-500, 2.0**500, 1, 2], dtype=np.float64)
    graph, arrays = build_graph(len(exponents))
    with closing(graph):
        if archive:
            export(graph, arrays, archive)
        bound = graph.bind({})
        for step in range(2):
            arrays["exponent"].from_numpy(np.roll(exponents, step))
            arrays["volume"].from_numpy(np.roll(volumes, -step))
            graph.submit(bound).wait()
            results = {k: arrays[k].to_numpy() for k in ("factor", "strain", "weighted")}
            paths = tuple(s.last_path for s in graph.execution_stats().segments)
            yield step, results, paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--archive")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), fast_math=False, default_fp=ti.f32, enable_fallback=False, offline_cache=False)
    for step, results, paths in run(args.archive):
        print(step, {k: v.tolist() for k, v in results.items()}, paths)
