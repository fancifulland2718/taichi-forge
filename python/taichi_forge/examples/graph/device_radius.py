"""Rebuild grouped sphere neighbors and sum two features without reading an intermediate count."""

import argparse
from contextlib import closing, nullcontext

import numpy as np
import taichi_forge as ti


def buffers(dim=3, capacity=6, *, spheres=True):
    n = 5
    extent = ti.DeviceExtent(capacity)
    a = dict(
        positions=ti.ndarray(ti.f32, (n, dim)), groups=ti.ndarray(ti.i32, n), sources=ti.ndarray(ti.i32, n),
        workspace=ti.ndarray(ti.i32, ti.geometry.device_radius_workspace_size(n, dim)),
        offsets=ti.ndarray(ti.i32, n + 1), neighbors=ti.ndarray(ti.i32, capacity),
        status=ti.ndarray(ti.i32, 1), state=extent.state, weights=ti.ndarray(ti.f32, capacity),
        features=ti.ndarray(ti.f32, (n, 2)), sums=ti.ndarray(ti.f32, (n, 2)), consumer=ti.ndarray(ti.i32, 1),
    )
    if spheres:
        a["radii"] = ti.ndarray(ti.f32, n)
    return a, extent


def apply(a, extent, builder=None, *, closed=True, unordered=True):
    search = ti.geometry if builder is None else builder
    product = ti.linalg if builder is None else builder
    search.device_radius(
        a["positions"], a["groups"], a["sources"], a["offsets"], a["neighbors"], a["status"], a["workspace"],
        extent=extent, radius=1.0, radii=a.get("radii"), closed=closed, unordered=unordered,
        squared_distances=a.get("squared_distances"),
    )
    product.device_csr_matmul(
        a["offsets"], a["neighbors"], a["weights"], a["features"], a["sums"], a["consumer"],
        extent=extent, upstream_status=a["status"],
    )


def build_graph(a, extent, **options):
    builder = ti.graph.GraphBuilder()
    apply(a, extent, builder, **options)
    return builder.compile()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--eager", action="store_true")
    mode.add_argument("--archive")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, default_fp=ti.f32, fast_math=False)
    a, extent = buffers()
    with nullcontext() if args.eager else closing(build_graph(a, extent)) as graph:
        if graph is not None:
            if args.archive:
                caps = ["spirv_has_float64", "spirv_has_int64"] if ti.cfg.arch == ti.vulkan else []
                module = ti.aot.Module(caps=caps)
                module.add_execution_plan("neighbors", graph, source_bindings=a)
                module.archive(args.archive)
            bound = graph.bind({})
        x = np.zeros((5, 3), np.float32)
        a["groups"].from_numpy(np.array([7, 7, 7, 7, -1], np.int32))
        a["sources"].from_numpy(np.array([9, -3, 4, 8, 9], np.int32))
        a["radii"].from_numpy(np.array([0.25, 0.125, 0.5, 0.25, 0.5], np.float32))
        a["features"].from_numpy(np.arange(10, dtype=np.float32).reshape(5, 2))
        a["weights"].fill(1)
        for position in (0.75, 0.8125, 0.75):
            x[:, 0] = [0, 0, position, 0.875, 0]
            a["positions"].from_numpy(x)
            if graph is None:
                apply(a, extent)
                ti.sync()
            else:
                graph.submit(bound).wait()
            if a["consumer"][0]:
                raise RuntimeError("Aggregation failed", a["status"][0], a["consumer"][0])
            print("position", position, "edges", a["state"][0], "sum for ID 4", *a["sums"].to_numpy()[2])


if __name__ == "__main__":
    main()
