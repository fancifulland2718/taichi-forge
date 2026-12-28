"""Switch independent small graphs on the device and consume each successful graph."""

import argparse
from contextlib import closing, nullcontext

import numpy as np
import taichi_forge as ti


def buffers(dtype=ti.f32, project=False):
    indices = dict(src=24, dst=24, assembled=3, labels=18, forest=18, limit=3, status=3, info=6, fixed=18, counts=6)
    floats = dict(
        weights=24, loads=18, x=18, residual=18, removed=18, work=180, flux=24, balance=18,
        prescribed=18, conductance=18, external=18, exchange=18, reaction=18,
    )
    if not project:
        indices.update(request=9)
    a = {k: ti.ndarray(ti.i32, n) for k, n in indices.items()}
    a.update({k: ti.ndarray(dtype, n) for k, n in floats.items()})
    return a, project


@ti.kernel
def publish(request: ti.types.ndarray(ti.i32, 1), counts: ti.types.ndarray(ti.i32, 1)):
    for s in range(3):
        enabled = request[3*s] != 0
        counts[2*s] = request[3*s+1] if enabled else 0
        counts[2*s+1] = request[3*s+2] if enabled else 0


@ti.kernel
def consume(
    status: ti.types.ndarray(ti.i32, 1), labels: ti.types.ndarray(ti.i32, 1),
    reaction: ti.types.ndarray(ndim=1), injections: ti.types.ndarray(ndim=1),
):
    for s in range(3):
        start = s*6
        for i in range(start, start+6):
            injections[i] = 0
        if status[s] == 0:
            for i in range(start, start+6):
                g = labels[i]
                if g >= 0:
                    injections[start+g] = injections[start+g] + reaction[i]


def apply(a, project, builder=None):
    dispatch = (lambda fn, *args: fn(*args)) if builder is None else builder.dispatch
    # Demonstrate a device producer in strict mode and direct counts in
    # projected mode. Both modes accept counts from either source.
    if not project:
        dispatch(publish, a["request"], a["counts"])
    op = ti.linalg if builder is None else builder
    op.device_laplacian_batch_solve(
        a["src"], a["dst"], a["weights"], a["loads"], a["x"], a["removed"], a["residual"],
        a["labels"], a["forest"], a["work"], a["limit"], a["status"], a["info"],
        counts=a["counts"], project=project, upstream_status=a["assembled"],
        boundary=tuple(a[k] for k in ("fixed", "prescribed", "conductance", "external", "exchange", "reaction")),
        flux=a["flux"], balance=a["balance"],
        rtol=1e-5 if a["loads"].dtype == ti.f32 else 1e-12,
    )
    # Repurpose the first scratch vector only after the solver finishes.
    # It is already required to be disjoint from labels and reaction.
    dispatch(consume, a["status"], a["labels"], a["reaction"], a["work"])


def build_graph(a, project):
    builder = ti.graph.GraphBuilder()
    apply(a, project, builder)
    return builder.compile()


def upload(a, data):
    for key, values in data.items():
        dtype = {ti.i32: np.int32, ti.f32: np.float32, ti.f64: np.float64}[a[key].dtype]
        a[key].from_numpy(np.asarray(values, dtype=dtype))


def frames(project=False):
    for port, limited in ((0, False), (2, False), (2, True), (2, False)):
        inputs = dict(
            src=[0, 1, 2, 3] + [-1]*4 + [0] + [-1]*15,
            dst=[1, 2, 3, 4] + [-1]*4 + [1] + [-1]*15,
            weights=[1, 1, 2, 1] + [0]*4 + [1] + [0]*15,
            loads=[1, 2, 0, 3, -1, 0, 3, -1] + [0]*10,
            limit=[1 if limited else 16, 4, 0], assembled=[0]*3,
            fixed=[1] + [0]*11 + [1] + [0]*5, prescribed=[4] + [0]*11 + [7] + [0]*5,
            conductance=[0]*7 + [port] + [0]*10, external=[0]*7 + [1] + [0]*10,
        )
        if project:
            inputs.update(counts=[6, 4, 2, 1, int(limited), 0])
        else:
            inputs.update(request=[1, 6, 4, 1, 2, 1, int(limited), 1, 0])
        yield inputs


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
    a, project = buffers(getattr(ti, args.dtype), args.project)
    with nullcontext() if args.eager else closing(build_graph(a, project)) as graph:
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
                apply(a, project)
                ti.sync()
            else:
                graph.submit(bound).wait()
            for key in ("status", "info", "labels", "removed", "x", "flux", "exchange", "reaction"):
                print(key, a[key].to_numpy().tolist())
            print("injections", a["work"].to_numpy()[:18].tolist())


if __name__ == "__main__":
    main()
