"""Vary fixed potentials and finite exchange in one device graph."""

import argparse
from contextlib import closing, nullcontext

import numpy as np
import taichi_forge as ti


def buffers(dtype=ti.f32, direct=False):
    indices = dict(src=8, dst=8, assembled=1, labels=6, forest=6, limit=1, status=1, info=2, fixed=6, reduced=1)
    floats = dict(
        weights=8, loads=6, x=6, residual=6, removed=6, work=60, flux=8, balance=6,
        prescribed=6, conductance=6, external=6, exchange=6, reaction=6, injections=6,
    )
    capacities = dict(edges=8, vertices=6, targets=6, result=6)
    if not direct:
        indices.update(rows=8, columns=8, picks=8)
        floats.update(values=8)
        capacities.update(source=8, active=8)
    extents = {k: ti.DeviceExtent(n) for k, n in capacities.items()}
    a = {k: ti.ndarray(ti.i32, n) for k, n in indices.items()}
    a.update({k: ti.ndarray(dtype, n) for k, n in floats.items()})
    a.update({k: e.state for k, e in extents.items()})
    return a, extents


def apply(a, e, builder=None):
    # Two policies for this example. The API accepts either policy with
    # any upstream producer, including direct input without a status.
    project = "source" not in e
    if not project:
        op = ti.algorithms if builder is None else builder
        op.device_gather(
            (a["rows"], a["columns"], a["values"]), a["picks"],
            (a["src"], a["dst"], a["weights"]), e["edges"], a["assembled"],
            source_extent=e["source"], index_extent=e["active"],
        )
    op = ti.linalg if builder is None else builder
    op.device_laplacian_solve(
        a["src"], a["dst"], a["weights"], a["loads"], a["x"], a["removed"], a["residual"],
        a["labels"], a["forest"], a["work"], a["limit"], a["status"], a["info"],
        extent=e["edges"], project=project, upstream_status=a["assembled"],
        boundary=tuple(a[k] for k in ("fixed", "prescribed", "conductance", "external", "exchange", "reaction")),
        flux=a["flux"], balance=a["balance"],
        rtol=1e-5 if a["loads"].dtype == ti.f32 else 1e-12,
    )
    # Consume actual reactions at all prescribed vertices, indexed by
    # minimum vertex. Invalid labels reject and clear a failed frame.
    op = ti.algorithms if builder is None else builder
    op.device_scatter_sum(
        a["reaction"], a["labels"], a["injections"], e["result"], a["reduced"],
        contribution_extent=e["vertices"], target_extent=e["targets"],
    )


def build_graph(a, extents):
    builder = ti.graph.GraphBuilder()
    apply(a, extents, builder)
    return builder.compile()


def upload(a, data):
    for key, values in data.items():
        dtype = {ti.i32: np.int32, ti.f32: np.float32, ti.f64: np.float64}[a[key].dtype]
        a[key].from_numpy(np.asarray(values, dtype=dtype))


def frames(direct=False):
    rows = [0, 1, 2, 3] + [-1]*4
    columns = [1, 2, 3, 4] + [-1]*4
    init = dict(
        loads=[1, 2, 0, 3, -1, 0], limit=[16], fixed=[1, 0, 0, 0, 0, 0],
        prescribed=[4, 0, 0, 0, 0, 0], external=[0, 0, 0, 0, 1, 0], vertices=[6, 0], targets=[6, 0],
    )
    if direct:
        init.update(src=rows, dst=columns, edges=[4, 0], assembled=[0])
    else:
        init.update(rows=rows, columns=columns, source=[4, 0], active=[4, 0], picks=list(range(8)))
    for bridge, port in ((0, 0), (2, 0), (0, 2), (0, 0)):
        init["weights" if direct else "values"] = [1, 1, bridge, 1] + [0]*4
        init["conductance"] = [0, 0, 0, 0, port, 0]
        yield init
        init = {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--dtype", choices=("f32", "f64"), default="f32")
    parser.add_argument("--project", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--eager", action="store_true")
    mode.add_argument("--archive")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, default_fp=ti.f32, fast_math=False)
    a, e = buffers(getattr(ti, args.dtype), args.project)
    with nullcontext() if args.eager else closing(build_graph(a, e)) as graph:
        if graph is not None:
            if args.archive:
                caps = ["spirv_has_float64", "spirv_has_int64"] if ti.cfg.arch == ti.vulkan and args.dtype == "f64" else []
                module = ti.aot.Module(caps=caps)
                module.add_execution_plan("direct" if args.project else "assembled", graph, source_bindings=a)
                module.archive(args.archive)
            bound = graph.bind({})
        for data in frames(args.project):
            upload(a, data)
            if graph is None:
                apply(a, e)
                ti.sync()
            else:
                graph.submit(bound).wait()
            if a["status"][0] == 6 and not args.project:
                print("incompatible component", a["info"][1])
            elif a["status"][0] or a["reduced"][0]:
                raise RuntimeError("solve", a["status"][0])
            else:
                for key in ("labels", "removed", "x", "flux", "exchange", "reaction", "injections"):
                    print(key, a[key].to_numpy().tolist())


if __name__ == "__main__":
    main()
