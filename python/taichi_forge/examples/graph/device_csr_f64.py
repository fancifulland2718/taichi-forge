"""Assemble a small rectangular system and retain the last accepted box solution."""

import argparse
from contextlib import closing

import numpy as np
import taichi_forge as ti


@ti.kernel
def accept(x: ti.types.ndarray(ti.f64, 1), status: ti.types.ndarray(ti.i32, 1), saved: ti.types.ndarray(ti.f64, 1)):
    for j in range(2):
        if status[0] == 0:
            saved[j] = x[j]


def buffers():
    source, matrix = ti.DeviceExtent(8), ti.DeviceExtent(5)
    indices = dict(
        ids=8, offsets=4, columns=5, rows=4, counts=5, inverse=8, assembly=1, limit=1,
        free_status=1, free_steps=1, status=1, steps=1, fit_status=1, transpose_status=1,
    )
    floats = dict(
        contributions=8, values=5, b=3, weights=3, lower=2, upper=2, free=2, free_gradient=2,
        direction=2, x=2, gradient=2, scale=2, error=1, fitted=3, transpose=2, saved=2,
    )
    a = {k: ti.ndarray(ti.i32, n) for k, n in indices.items()}
    a.update({k: ti.ndarray(ti.f64, n) for k, n in floats.items()})
    a.update(source=source.state, matrix=matrix.state)
    a["saved"].fill(0)
    return a, source, matrix


def apply(a, source, matrix, builder=None):
    algorithms = ti.algorithms if builder is None else builder
    linalg = ti.linalg if builder is None else builder
    algorithms.device_segmented_coalesce(
        a["ids"], a["offsets"], a["contributions"], a["columns"], a["rows"], a["counts"],
        a["values"], a["inverse"], a["assembly"], extent=source, output_extent=matrix,
    )
    csr = a["rows"], a["columns"], a["values"]
    options = dict(extent=matrix, mu=1.0, atol=1e-13)
    linalg.device_csr_transpose_matvec(*csr, a["b"], a["transpose"], a["transpose_status"], extent=matrix)
    linalg.device_csr_least_squares(
        *csr, a["b"], a["weights"], a["free"], a["free_gradient"], a["direction"], a["limit"],
        a["free_status"], a["free_steps"], **options,
    )
    linalg.device_csr_box_least_squares(
        *csr, a["b"], a["weights"], a["lower"], a["upper"], a["x"], a["gradient"], a["scale"],
        a["limit"], a["status"], a["steps"], a["error"], initial=a["saved"], **options,
    )
    # Failed solves propagate through the product. Only successful fits
    # replace the seed read by the next submission.
    linalg.device_csr_matvec(
        *csr, a["x"], a["fitted"], a["fit_status"], extent=matrix, upstream_status=a["status"]
    )
    args = a["x"], a["fit_status"], a["saved"]
    if builder is None:
        accept(*args)
    else:
        builder.dispatch(accept, *args)


def build_graph(a, source, matrix):
    builder = ti.graph.GraphBuilder()
    apply(a, source, matrix, builder)
    return builder.compile()


def export(graph, a, path):
    caps = ["spirv_has_float64", "spirv_has_int64"] if ti.cfg.arch == ti.vulkan else []
    module = ti.aot.Module(caps=caps)
    module.add_execution_plan("constraints", graph, source_bindings=a)
    module.archive(str(path))


def frame(sign):
    # The third row sums to delta. Give it zero weight so the first two
    # rows determine the solution while all three contribute to J^T b.
    delta = 2**-33
    return dict(
        source=[8, 0], offsets=[0, 3, 5, 8], ids=[1, 0, 1, 0, 1, 0, 0, 0],
        contributions=[0.25, 1, 0.75, 1, -1, 1, delta, -1],
        weights=[1, 1, 0], b=[1 + sign * 3 * delta, 1, 2], lower=[0, 0], upper=[2, 2], limit=[96],
    )


def upload(a, data):
    for name, values in data.items():
        a[name].from_numpy(np.asarray(values, np.int32 if a[name].dtype == ti.i32 else np.float64))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--archive")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), default_fp=ti.f32, fast_math=False, enable_fallback=False)
    a, source, matrix = buffers()
    with closing(build_graph(a, source, matrix)) as graph:
        if args.archive:
            export(graph, a, args.archive)
        bound = graph.bind({})
        for sign in (1, -1, 1):
            upload(a, frame(sign))
            graph.submit(bound).wait()
            print("status", a["status"][0], "free", a["free"][1], "box", a["x"][1], "gradient", a["gradient"][1])


if __name__ == "__main__":
    main()
