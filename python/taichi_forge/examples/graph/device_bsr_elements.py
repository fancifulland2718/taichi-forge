"""Assemble edges and tetrahedra, then solve and check the original equations."""

import argparse
from contextlib import ExitStack

import numpy as np
import taichi_forge as ti


# Width, local node count, global nodes, block capacity. Each slot has room
# for three elements. Only two are active and the last record is poisoned.
CASES = ((2, 2, 3, 8), (3, 4, 6, 24))
SHARED = ("nodes", "offsets", "columns", "targets", "built", "source", "unique")


ELEMENTS = 3


@ti.kernel
def publish(request: ti.types.ndarray(ti.i32, 1), state: ti.types.ndarray(ti.i32, 1)):
    ti.device_extent_publish(state, ELEMENTS, request[0])


def buffers(d, m, rows, cap, dtype=ti.f32, slots=2):
    source, unique = ti.DeviceExtent(ELEMENTS), ti.DeviceExtent(cap)
    a = dict(source=source.state, unique=unique.state)
    for key, length in dict(request=1, offsets=rows+1, columns=cap, targets=rows+ELEMENTS*m*m, built=1, assembled=slots,
                           limit=slots, active=slots, prior=slots, status=slots, iterations=slots, checked=slots).items():
        a[key] = ti.ndarray(ti.i32, length)
    a["nodes"] = ti.Vector.ndarray(m, ti.i32, ELEMENTS)
    a["local_blocks"] = ti.Matrix.ndarray(d, d, dtype, slots*ELEMENTS*m*(m+1)//2)
    a["local_loads"] = ti.Vector.ndarray(d, dtype, slots*ELEMENTS*m)
    a["diagonal"] = ti.Matrix.ndarray(d, d, dtype, slots*rows)
    a["blocks"] = ti.Matrix.ndarray(d, d, dtype, slots*cap)
    a["fixed"] = ti.Vector.ndarray(d, ti.i32, slots*rows)
    for key in ("loads", "rhs", "prescribed", "x", "residual", "reaction", "ax"):
        a[key] = ti.Vector.ndarray(d, dtype, slots*rows)
    a["work"] = ti.ndarray(dtype, slots*rows*(2*d + d*(d+1)//2))
    return a, (source, unique)


def ports(a, stage):
    if stage == "build":
        return {k: a[k] for k in ("request", *SHARED)}
    return {k: v for k, v in a.items() if k != "request"}


def record(a, extents, stage, builder=None):
    source, unique = extents
    ops = ti.linalg if builder is None else builder
    table = a["nodes"], a["offsets"], a["columns"], a["targets"], a["built"]
    if stage == "build":
        if builder is None:
            publish(a["request"], a["source"])
        else:
            builder.dispatch(publish, a["request"], a["source"])
        ops.device_bsr_element_pattern(*table, extent=source, pattern_extent=unique)
        return

    ops.device_bsr_batch_assemble(
        *table, a["local_blocks"], a["local_loads"], a["diagonal"], a["loads"],
        a["blocks"], a["rhs"], a["assembled"], extent=source, pattern_extent=unique,
        active=a["active"], upstream_status=a["prior"],
    )
    matrix = a["offsets"], a["columns"], a["blocks"]
    ops.device_bsr_batch_dirichlet(
        *matrix, a["rhs"], a["x"], a["residual"], a["work"], a["limit"],
        a["status"], a["iterations"], extent=unique, active=a["active"],
        fixed=a["fixed"], prescribed=a["prescribed"], reaction=a["reaction"],
        upstream_status=a["assembled"], preconditioner="block_jacobi",
        atol=1e-5 if a["rhs"].dtype == ti.f32 else 1e-12,
    )
    ops.device_bsr_batch_matvec(
        *matrix, a["x"], a["ax"], a["checked"], extent=unique, active=a["active"], upstream_status=a["status"],
    )


def compile_plan(a, extents, stage, stack, module=None):
    builder = ti.graph.GraphBuilder()
    record(a, extents, stage, builder)
    graph = builder.compile()
    stack.callback(graph.close)
    if module is not None:
        name = f"elements{a['blocks'].n}_{stage}"
        module.add_execution_plan(name, graph, source_bindings=ports(a, stage))
    return graph, graph.bind({})


def coordinates(a):
    m = a["nodes"].n
    cells = [[2, 0], [0, 1]] if m == 2 else [[3, 0, 2, 1], [4, 2, 0, 3]]
    a["request"].fill(2)
    a["nodes"].from_numpy(np.array(cells + [[-1]*m], np.int32))


def coefficients(a, second=False):
    d, m = a["blocks"].n, a["nodes"].n
    rows, slots = a["offsets"].shape[0]-1, a["active"].shape[0]
    upper = m*(m+1)//2
    fp = np.float32 if a["rhs"].dtype == ti.f32 else np.float64
    local = np.full((slots, ELEMENTS, upper, d, d), np.nan, fp)
    body = np.full((slots, ELEMENTS, m, d), np.nan, fp)
    diagonal = np.tile(np.eye(d, dtype=fp), (slots, rows, 1, 1))
    loads = np.zeros((slots, rows*d), fp)
    fixed = np.zeros((slots, rows*d), np.int32)
    given = np.zeros_like(loads)
    for slot in range(slots):
        t = (slot + int(second)) % 2
        if d == 2:
            local[slot, :2] = (1+t)*np.array([
                [[[4, 0], [0, 5]], [[1, 2], [-1, 0]], [[5, 1], [1, 6]]],
                [[[3, 0], [0, 4]], [[0, -1], [2, 0]], [[5, 0], [0, 4]]],
            ])
            body[slot, :2] = (1+t)*np.array([[[1, 2], [3, -1]], [[-2, 4], [1, 3]]])
            loads[slot] = np.array([8, 0, -7, 1, 10, -6]) + t
        else:
            diagonal[slot] *= 16+t
            cross = np.array([[1, 2, 0], [0, 1, 0], [0, 0, -1]])
            for e in range(2):
                # Reversed shared face. The second case cancels its cross blocks.
                off = -cross.T if e and t else cross
                local[slot, e] = [6*np.eye(d) if i == j else off for i in range(m) for j in range(i, m)]
                body[slot, e] = np.arange(m*d).reshape(m, d) % 5 - 2 + e + t
            loads[slot] = np.arange(rows*d) % 7 - 3 - t
        fixed[slot, [t, rows*d-1-t]] = 1
        given[slot, [t, rows*d-1-t]] = [1+t, -1-t]
    a["local_blocks"].from_numpy(local.reshape(-1, d, d))
    a["diagonal"].from_numpy(diagonal.reshape(-1, d, d))
    for key, data in (("local_loads", body), ("loads", loads), ("fixed", fixed), ("prescribed", given)):
        a[key].from_numpy(data.reshape(-1, d))
    a["limit"].fill(48)
    a["active"].fill(1)
    a["prior"].fill(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--archive")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, offline_cache=False, fast_math=False)
    module = ti.aot.Module() if args.archive else None
    for d, m, rows, cap in CASES:
        a, extents = buffers(d, m, rows, cap)
        with ExitStack() as stack:
            build, topology = compile_plan(a, extents, "build", stack, module)
            solve, numbers = compile_plan(a, extents, "solve", stack, module)
            coordinates(a)
            build.submit(topology).wait()
            for second in (False, True):
                coefficients(a, second)
                solve.submit(numbers).wait()
                print("ELEMENTS", d, m, second, "blocks", a["unique"][0], "status", a["status"].to_numpy().tolist(),
                      "steps", a["iterations"].to_numpy().tolist(),
                      "b", a["rhs"].to_numpy()[:rows].ravel().tolist(),
                      "x", a["x"].to_numpy()[:rows].ravel().tolist(),
                      "reaction", a["reaction"].to_numpy()[:rows].ravel().tolist())
    if module is not None:
        module.archive(args.archive)


if __name__ == "__main__":
    main()
