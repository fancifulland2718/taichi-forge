"""Rebuild connected components, sum vertex loads and sample each component mean."""

import argparse
from contextlib import closing, nullcontext
from functools import lru_cache

import numpy as np
import taichi_forge as ti


def buffers(dtype=ti.f32, direct=False):
    # Direct CSR uses a smaller group table to demonstrate overflow handling.
    g = 3 if direct else 7
    indices = dict(rows=8, columns=8, assembled=1, labels=7, ids=7, representatives=g,
                   status=1, ones=7, sizes=g, reduced=1, gathered=1, counts=7)
    floats = dict(loads=7, sums=g, samples=7)
    capacities = dict(edges=8, groups=g, vertices=7, totals=g, result=7)
    if not direct:
        indices.update(raw_rows=10, raw_cols=10)
        floats.update(weights=10, values=8)
        capacities["source"] = 10
    extents = {k: ti.DeviceExtent(n) for k, n in capacities.items()}
    a = {k: ti.ndarray(ti.i32, n) for k, n in indices.items()}
    a.update({k: ti.ndarray(dtype, n) for k, n in floats.items()})
    a.update({k: e.state for k, e in extents.items()})
    return a, extents


@lru_cache(maxsize=2)
def _average(dtype):
    vector = ti.types.ndarray(dtype, 1)

    @ti.kernel
    def average(sizes: ti.types.ndarray(ti.i32, 1), samples: vector):
        for i in samples:
            if sizes[i] > 0:
                samples[i] = samples[i] / ti.cast(sizes[i], dtype)
            else:
                samples[i] = dtype(0.0)

    return average


def apply(a, e, builder=None):
    op = ti.algorithms if builder is None else builder
    if "source" in e:
        assembly = ti.linalg if builder is None else builder
        assembly.device_coo_to_csr(
            a["raw_rows"], a["raw_cols"], a["weights"], a["rows"], a["columns"], a["values"],
            a["assembled"], extent=e["source"], output_extent=e["edges"], ncols=7,
        )
    op.device_csr_components(
        a["rows"], a["columns"], a["labels"], a["ids"], a["representatives"], a["status"],
        extent=e["edges"], component_extent=e["groups"], vertex_extent=e["vertices"],
        upstream_status=a["assembled"],
    )
    op.device_scatter_sum(
        (a["ones"], a["loads"]), a["ids"], (a["sizes"], a["sums"]), e["totals"], a["reduced"],
        contribution_extent=e["vertices"], target_extent=e["groups"],
    )
    op.device_gather(
        (a["sizes"], a["sums"]), a["ids"], (a["counts"], a["samples"]), e["result"], a["gathered"],
        source_extent=e["totals"], index_extent=e["vertices"],
    )
    # The two disjoint gathered columns now hold a count and a sum at
    # each vertex. Replace the vertex sum with its mean, keeping group sums.
    average = _average(a["loads"].dtype)
    if builder is None:
        average(a["counts"], a["samples"])
    else:
        builder.dispatch(average, a["counts"], a["samples"])


def build_graph(a, extents):
    builder = ti.graph.GraphBuilder()
    apply(a, extents, builder)
    return builder.compile()


def upload(a, data):
    for key, values in data.items():
        dtype = {ti.i32: np.int32, ti.f32: np.float32, ti.f64: np.float64}[a[key].dtype]
        a[key].from_numpy(np.asarray(values, dtype=dtype))


def frames():
    # The bridge has weight zero. Its presence alone connects the two groups.
    yield dict(
        raw_rows=[0, 3, 1, 4, 5] + [-1]*5, raw_cols=[3, 5, 4, 2, 4] + [-1]*5,
        weights=[1, 1, 1, 1, 0] + [0]*5, source=[4, 0],
        loads=[3, -3, 1, 0, 0, -1, 0], ones=[1]*7,
    )
    yield dict(source=[5, 0])
    yield dict(source=[4, 0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--dtype", choices=("f32", "f64"), default="f32")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--eager", action="store_true")
    mode.add_argument("--archive")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, default_fp=ti.f32, fast_math=False)
    a, e = buffers(getattr(ti, args.dtype))
    with nullcontext() if args.eager else closing(build_graph(a, e)) as graph:
        if graph is not None:
            if args.archive:
                caps = ["spirv_has_float64", "spirv_has_int64"] if ti.cfg.arch == ti.vulkan and args.dtype == "f64" else []
                module = ti.aot.Module(caps=caps)
                module.add_execution_plan("assembled", graph, source_bindings=a)
                module.archive(args.archive)
            bound = graph.bind({})
        for data in frames():
            upload(a, data)
            if graph is None:
                apply(a, e)
                ti.sync()
            else:
                graph.submit(bound).wait()
            for key in ("assembled", "status", "reduced", "gathered"):
                if a[key][0]:
                    raise RuntimeError(key, a[key][0])
            print("labels", a["labels"].to_numpy().tolist(), "means", a["samples"].to_numpy().tolist())


if __name__ == "__main__":
    main()
