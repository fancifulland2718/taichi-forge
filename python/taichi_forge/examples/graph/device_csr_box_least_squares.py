"""Redistribute a two-channel command as bounds tighten, lock and release."""

import argparse

import numpy as np
import taichi_forge as ti


@ti.kernel
def measure(
    fitted: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    weights: ti.types.ndarray(ti.f32, 1),
    x: ti.types.ndarray(ti.f32, 1),
    fit_status: ti.types.ndarray(ti.i32, 1),
    objective: ti.types.ndarray(ti.f32, 1),
):
    # This example has one row and mu = 1.
    for writer in range(1):
        objective[0] = ti.f32(-1.0)
        if fit_status[0] == 0:
            residual = fitted[0] - b[0]
            objective[0] = weights[0] * residual * residual + x[0] * x[0] + x[1] * x[1]


@ti.kernel
def accept(x: ti.types.ndarray(ti.f32, 1), fit_status: ti.types.ndarray(ti.i32, 1), saved: ti.types.ndarray(ti.f32, 1)):
    for j in range(2):
        if fit_status[0] == 0:
            saved[j] = x[j]


def _frames():
    free = [0, 0], [2, 2]
    tight = [0, 0], [0.5, 2]
    locked = [0, 0], [0, 2]
    row = [2, 0], [0, 2], [0, 1, -1], [1, 1, 0], [3], [1]
    return (
        ("free", *row, *free, 64),
        ("clipped", *row, *tight, 0),
        ("tight", *row, *tight, 64),
        ("locked", *row, *locked, 64),
        ("limited", *row, *free, 1),
        ("invalid", *row, [1, 0], [0.5, 2], 64),
        ("overflow", [3, 1], *row[1:], *free, 64),
        ("released", *row, *free, 64),
        ("fixed", *row, [1.25, 0], [1.25, 2], 64),
        ("changed", [3, 0], [0, 3], [1, 1, 1], [0.25, 0.25, 0.5], [6], [0.5], *free, 64),
        ("empty", [0, 0], [0, 0], *row[2:], [1, -2], [2, -0.25], 64),
    )


def _lengths():
    return dict(
        offsets=2,
        columns=3,
        values=3,
        b=1,
        weights=1,
        lower=2,
        upper=2,
        x=2,
        gradient=2,
        scale=2,
        limit=1,
        status=1,
        iterations=1,
        error=1,
        fitted=1,
        fit_status=1,
        objective=1,
        saved=2,
    )


def _apply(a, nnz, builder=None):
    linalg = builder if builder is not None else ti.linalg
    matrix = (a["offsets"], a["columns"], a["values"])
    # saved is caller-owned input until the last dispatch commits a success.
    linalg.device_csr_box_least_squares(
        *matrix,
        a["b"],
        a["weights"],
        a["lower"],
        a["upper"],
        a["x"],
        a["gradient"],
        a["scale"],
        a["limit"],
        a["status"],
        a["iterations"],
        a["error"],
        extent=nnz,
        mu=1.0,
        atol=1e-6,
        initial=a["saved"],
    )
    linalg.device_csr_matvec(
        *matrix,
        a["x"],
        a["fitted"],
        a["fit_status"],
        extent=nnz,
        upstream_status=a["status"],
    )
    inputs = (a["fitted"], a["b"], a["weights"], a["x"], a["fit_status"], a["objective"])
    if builder is None:
        measure(*inputs)
        accept(a["x"], a["fit_status"], a["saved"])
    else:
        builder.dispatch(measure, *inputs)
        builder.dispatch(accept, a["x"], a["fit_status"], a["saved"])


def run(archive=None, *, eager=False):
    if eager and archive:
        raise ValueError("Select graph execution to export the example")
    ints = {"offsets", "columns", "limit", "status", "iterations", "fit_status", "state"}
    a = {name: ti.ndarray(ti.i32 if name in ints else ti.f32, n) for name, n in _lengths().items()}
    nnz = ti.DeviceExtent(3)
    a["state"] = nnz.state
    a["saved"].fill(0)
    results = []
    graph = None
    if not eager:
        builder = ti.graph.GraphBuilder()
        _apply(a, nnz, builder)
        graph = builder.compile()
    try:
        if archive:
            module = ti.aot.Module()
            module.add_execution_plan("channels", graph, source_bindings=a)
            module.archive(str(archive))
        if graph is not None:
            bound = graph.bind({})
        for name, state, rows, cols, values, b, weights, lower, upper, limit in _frames():
            inputs = dict(
                state=state,
                offsets=rows,
                columns=cols,
                values=values,
                b=b,
                weights=weights,
                lower=lower,
                upper=upper,
                limit=[limit],
            )
            for key, items in inputs.items():
                a[key].from_numpy(np.array(items, np.int32 if key in ints else np.float32))
            if eager:
                _apply(a, nnz)
                ti.sync()
                paths = ("eager",)
            else:
                graph.submit(bound).wait()
                paths = tuple(s.last_path for s in graph.execution_stats().segments)
            results.append((name, {k: buf.to_numpy().tolist() for k, buf in a.items()}, paths))
    finally:
        if graph is not None:
            graph.close()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--archive")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False)
    for name, data, _ in run(args.archive, eager=args.eager):
        print(
            name,
            "status",
            data["status"][0],
            "steps",
            data["iterations"][0],
            "x",
            data["x"],
            "gradient",
            data["gradient"],
            "error",
            data["error"][0],
            "fit",
            data["fitted"][0],
            "objective",
            data["objective"][0],
            "saved",
            data["saved"],
        )


if __name__ == "__main__":
    main()
