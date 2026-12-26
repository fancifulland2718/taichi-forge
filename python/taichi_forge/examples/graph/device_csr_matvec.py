"""Merge mutable constraint rows and apply J and its transpose on one device."""

import argparse

import numpy as np
import taichi_forge as ti


@ti.kernel
def inner_products(
    v: ti.types.ndarray(ti.f32, 1),
    y: ti.types.ndarray(ti.f32, 1),
    z: ti.types.ndarray(ti.f32, 1),
    status: ti.types.ndarray(ti.i32, 1),
    dots: ti.types.ndarray(ti.f32, 1),
):
    for writer in range(1):
        vz = ti.f32(0.0)
        yy = ti.f32(0.0)
        if status[0] == 0:
            for i in range(4):
                vz += v[i] * z[i]
            for i in range(3):
                yy += y[i] * y[i]
        dots[0] = vz
        dots[1] = yy


@ti.kernel
def save_if_valid(
    z: ti.types.ndarray(ti.f32, 1),
    status: ti.types.ndarray(ti.i32, 1),
    saved: ti.types.ndarray(ti.f32, 1),
):
    for i in range(4):
        if status[0] == 0:
            saved[i] = z[i]


def _frames():
    v = [1, 2, 4, 8]
    rows = [0, 3, 3, 7]
    cols = [2, 0, 2, 3, 1, 2, 2]
    coeffs = [0.25, -1, 0.75, 1, 1, -0.5, -1.5]
    full = ([7, 0], rows, cols, coeffs, v)
    return (
        ("full", *full),
        ("changed", [4, 0], [0, 1, 4, 4], [1, 2, 0, 2, -1, -1, -1], [-0.5, 1.5, 2, -1, 0, 0, 0], v),
        ("bad_column", [7, 0], rows, [2, 0, 2, 3, -1, 2, 2], coeffs, v),
        ("overflow", [7, 1], rows, cols, coeffs, v),
        ("bad_vector", [7, 0], rows, cols, coeffs, [1, 2, 4, float("inf")]),
        ("recover", *full),
        ("empty", [0, 0], [0] * 4, cols, coeffs, v),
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
        v=4,
        y=3,
        z=4,
        forward_status=1,
        transpose_status=1,
        saved=4,
        dots=2,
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
    # Failed merges publish an overflowing extent. The second product also
    # needs the first product's status, since a bad vector leaves nnz valid.
    matrix = (a["offsets"], a["columns"], a["values"])
    linalg.device_csr_matvec(*matrix, a["v"], a["y"], a["forward_status"], extent=nnz)
    linalg.device_csr_transpose_matvec(
        *matrix,
        a["y"],
        a["z"],
        a["transpose_status"],
        extent=nnz,
        upstream_status=a["forward_status"],
    )
    dot_inputs = (a["v"], a["y"], a["z"], a["transpose_status"], a["dots"])
    if builder is None:
        inner_products(*dot_inputs)
        save_if_valid(a["z"], a["transpose_status"], a["saved"])
    else:
        builder.dispatch(inner_products, *dot_inputs)
        builder.dispatch(save_if_valid, a["z"], a["transpose_status"], a["saved"])


def run(archive=None, *, eager=False):
    if eager and archive:
        raise ValueError("Select graph execution to export the example")
    floats = {"raw_values", "values", "v", "y", "z", "saved", "dots"}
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
            module.add_execution_plan("products", graph, source_bindings=a)
            module.archive(str(archive))
        if graph is not None:
            bound = graph.bind({})
        for name, state, rows, cols, values, v in _frames():
            inputs = dict(input_state=state, raw_offsets=rows, raw_columns=cols, raw_values=values, v=v)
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
            data["forward_status"][0],
            data["transpose_status"][0],
            "Jv",
            data["y"],
            "J^T y",
            data["z"],
            "dots",
            data["dots"],
            "saved",
            data["saved"],
        )


if __name__ == "__main__":
    main()
