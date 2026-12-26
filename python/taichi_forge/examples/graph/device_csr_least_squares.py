"""Solve changing weighted constraints and accept only verified corrections."""

import argparse

import numpy as np
import taichi_forge as ti


@ti.kernel
def data_residual(
    fitted: ti.types.ndarray(ti.f32, 1),
    b: ti.types.ndarray(ti.f32, 1),
    fit_status: ti.types.ndarray(ti.i32, 1),
    residual: ti.types.ndarray(ti.f32, 1),
):
    for i in range(3):
        residual[i] = ti.f32(0.0)
        if fit_status[0] == 0:
            residual[i] = fitted[i] - b[i]


@ti.kernel
def accept(x: ti.types.ndarray(ti.f32, 1), fit_status: ti.types.ndarray(ti.i32, 1), saved: ti.types.ndarray(ti.f32, 1)):
    for j in range(4):
        if fit_status[0] == 0:
            saved[j] = x[j]


def _frames():
    rows = [0, 3, 3, 7]
    cols = [2, 0, 2, 3, 1, 2, 2]
    values = [0.25, -1, 0.75, 1, 1, -0.5, -1.5]
    first = ([7, 0], rows, cols, values)
    next_cols = [1, 2, 0, 2, -1, -1, -1]
    changed = ([4, 0], [0, 1, 4, 4], next_cols, [-0.5, 1.5, 2, -1, 0, 0, 0])
    target, weights, disabled = [3, 5.25, 3], [2, 1, 1], [0, 1, 1]
    return (
        ("full", *first, target, weights, 16),
        ("changed", *changed, target, weights, 16),
        ("disabled", *changed, target, disabled, 16),
        ("limited", *changed, target, weights, 1),
        ("bad_column", changed[0], changed[1], [-1] + next_cols[1:], changed[3], target, disabled, 16),
        ("overflow", [7, 1], rows, cols, values, target, weights, 16),
        ("numerical", *first, [1e25, 5.25, 3], weights, 16),
        ("recover", *first, target, weights, 16),
        ("empty", [0, 0], [0] * 4, cols, values, target, weights, 16),
    )


def _lengths():
    return dict(
        raw_offsets=4,
        raw_columns=7,
        raw_values=7,
        offsets=4,
        columns=5,
        values=5,
        counts=5,
        inverse=7,
        merge_status=1,
        b=3,
        weights=3,
        x=4,
        gradient=4,
        direction=4,
        limit=1,
        status=1,
        iterations=1,
        fitted=3,
        residual=3,
        fit_status=1,
        saved=4,
    )


def _apply(a, source, nnz, builder=None):
    algorithms = builder if builder is not None else ti.algorithms
    linalg = builder if builder is not None else ti.linalg
    algorithms.device_segmented_coalesce(
        a["raw_columns"],
        a["raw_offsets"],
        a["raw_values"],
        a["columns"],
        a["offsets"],
        a["counts"],
        a["values"],
        a["inverse"],
        a["merge_status"],
        extent=source,
        output_extent=nnz,
    )
    matrix = (a["offsets"], a["columns"], a["values"])
    linalg.device_csr_least_squares(
        *matrix,
        a["b"],
        a["weights"],
        a["x"],
        a["gradient"],
        a["direction"],
        a["limit"],
        a["status"],
        a["iterations"],
        extent=nnz,
        mu=1.0,
        atol=1e-5,
    )
    # A nonzero solver status also blocks the fit and the final write.
    linalg.device_csr_matvec(
        *matrix,
        a["x"],
        a["fitted"],
        a["fit_status"],
        extent=nnz,
        upstream_status=a["status"],
    )
    inputs = (a["fitted"], a["b"], a["fit_status"], a["residual"])
    if builder is None:
        data_residual(*inputs)
        accept(a["x"], a["fit_status"], a["saved"])
    else:
        builder.dispatch(data_residual, *inputs)
        builder.dispatch(accept, a["x"], a["fit_status"], a["saved"])


def run(archive=None, *, eager=False):
    if eager and archive:
        raise ValueError("Select graph execution to export the example")
    floats = {"raw_values", "values", "b", "weights", "x", "gradient", "direction", "fitted", "residual", "saved"}
    a = {name: ti.ndarray(ti.f32 if name in floats else ti.i32, n) for name, n in _lengths().items()}
    source, nnz = ti.DeviceExtent(7), ti.DeviceExtent(5)
    a.update(input_state=source.state, nnz_state=nnz.state)
    a["saved"].fill(0)
    results = []
    graph = None
    if not eager:
        builder = ti.graph.GraphBuilder()
        _apply(a, source, nnz, builder)
        graph = builder.compile()
    try:
        if archive:
            module = ti.aot.Module()
            module.add_execution_plan("corrections", graph, source_bindings=a)
            module.archive(str(archive))
        if graph is not None:
            bound = graph.bind({})
        for name, state, rows, cols, values, b, weights, limit in _frames():
            inputs = dict(
                input_state=state,
                raw_offsets=rows,
                raw_columns=cols,
                raw_values=values,
                b=b,
                weights=weights,
                limit=[limit],
            )
            for key, items in inputs.items():
                a[key].from_numpy(np.array(items, np.float32 if key in floats else np.int32))
            if eager:
                _apply(a, source, nnz)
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
            "residual",
            data["residual"],
            "saved",
            data["saved"],
        )


if __name__ == "__main__":
    main()
