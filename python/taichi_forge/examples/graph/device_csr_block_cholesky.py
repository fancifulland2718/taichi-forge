"""Factor small SPD blocks, assemble, solve and check the original CSR equations."""

import argparse
from contextlib import closing, nullcontext

import numpy as np
import taichi_forge as ti


KINDS = ("minres", "cg", "forward", "transpose")


def upload(a, data):
    for k, values in data.items():
        buf = a[k]
        dtype = {ti.i32: np.int32, ti.f32: np.float32, ti.f64: np.float64}[buf.dtype]
        buf.from_numpy(np.asarray(values, dtype=dtype).reshape(buf.shape))


def buffers(dtype=ti.f32, single=False, kind="forward"):
    slots = 1 if single else 2
    indices = dict(rows=5, columns=12, assembled=1, limit=1, status=1, steps=1, verified=1, factor_status=2)
    work = {"minres": 20, "cg": 16}.get(kind, 29)
    vectors = dict(values=12, b=4, seed=4, x=4, residual=4, workspace=work, product=4)
    if kind == "minres":
        capacities = (4, 4, 4, 12)
        names = ("as", "js", "hs", "states")
        for prefix in "ajh":
            indices.update({prefix + "r": 3, prefix + "c": 4, prefix + "prior": 1})
            vectors[prefix + "v"] = 4
        if not single:
            indices["shapes"] = 2
    else:
        capacities = (12, 12)
        names = ("source", "states")
        indices.update(raw_rows=12, raw_cols=12, prior=1)
        vectors["contributions"] = 12
    extents = None
    if not single:
        indices.update(dict.fromkeys(names, 2), orders=1)
    a = {k: ti.ndarray(ti.i32, slots * n) for k, n in indices.items()}
    a.update({k: ti.ndarray(dtype, slots * n) for k, n in vectors.items()})
    if single:
        extents = tuple(ti.DeviceExtent(n) for n in capacities)
        for name, extent in zip(names, extents):
            a[name] = extent.state
    for name in ("blocks", "factor"):
        a[name] = ti.ndarray(dtype, (2 * slots, 2, 2))
    return a, extents


def apply(a, extents=None, kind="forward", builder=None):
    op = ti.linalg if builder is None else builder
    op.device_cholesky_factor(a["blocks"], a["factor"], a["factor_status"])
    csr = a["rows"], a["columns"], a["values"]
    transpose = kind == "transpose"
    if extents is None:
        active = dict(orders=a["orders"], states=a["states"])
        solve = op.device_csr_batch_solve
        multiply = op.device_csr_batch_matvec
        direction = dict(transpose=transpose)
    else:
        active = dict(extent=extents[-1])
        solve = op.device_csr_solve
        multiply = op.device_csr_transpose_matvec if transpose else op.device_csr_matvec
        direction = {}

    if kind == "minres":
        def block(prefix):
            return a[prefix + "r"], a[prefix + "c"], a[prefix + "v"]

        blocks = block("a"), block("j"), block("h"), csr, a["assembled"]
        prior = dict(a_status=a["aprior"], j_status=a["jprior"], h_status=a["hprior"])
        if extents is None:
            op.device_csr_batch_symmetric_block(
                *blocks, **active, **prior, shapes=a["shapes"], a_states=a["as"], j_states=a["js"], h_states=a["hs"],
            )
        else:
            op.device_csr_symmetric_block(
                *blocks, **active, **prior, a_extent=extents[0], j_extent=extents[1], h_extent=extents[2],
            )
        options = dict(method="minres")
    else:
        inputs = a["raw_rows"], a["raw_cols"], a["contributions"]
        if extents is None:
            op.device_coo_batch_to_csr(
                *inputs, *csr, a["assembled"], orders=a["orders"], states=a["source"],
                output_states=a["states"], upstream_status=a["prior"],
            )
        else:
            op.device_coo_to_csr(
                *inputs, *csr, a["assembled"], extent=extents[0], output_extent=extents[1],
                ncols=4, upstream_status=a["prior"],
            )
        options = dict(method="cg") if kind == "cg" else dict(method="gmres", restart=2, transpose=transpose)

    solve(
        *csr, a["b"], a["x"], a["residual"], a["workspace"], a["limit"], a["status"], a["steps"],
        **active, **options, block_cholesky=(a["factor"], a["factor_status"]), initial=a["seed"], upstream_status=a["assembled"],
        atol=1e-5 if a["x"].dtype == ti.f32 else 1e-12,
    )
    multiply(*csr, a["x"], a["product"], a["verified"], **active, **direction, upstream_status=a["status"])


def build_graph(a, extents=None, kind="forward"):
    builder = ti.graph.GraphBuilder()
    apply(a, extents, kind, builder)
    return builder.compile()


def frames(kind="forward"):
    # B = U U^T and D = V V^T. The second slot uses B and ignores a failed tail block.
    b, d, unused = [4, 2, 2, 2], [1, 1, 1, 5], [0] * 4
    common = dict(limit=[2, 1], seed=[0] * 8, blocks=b + d + b + unused)
    rhs = [2, 2, 0, 0] if kind in ("minres", "cg") else [1, 3, 0, 0]
    neighbor = [2, 2, 0, 0]
    if kind == "minres":
        yield dict(
            **common, shapes=[2, 2, 2, 0], b=rhs + neighbor,
            ar=[0, 2, 4] * 2, ac=[0, 1] * 4, av=b * 2,
            jr=[0, 2, 4, 0, -1, -1], jc=[0, 1, 0, 1] + [-1] * 4, jv=[2, 1, 2, 3] + unused, js=[4, 0, 0, 0],
            hr=[0, 0, 0, 0, -1, -1], hc=[-1] * 8, hv=[0] * 8, hs=[0] * 4,
            aprior=[0, 0], jprior=[0, 0], hprior=[0, 0], **{"as": [4, 0, 4, 0]},
        )
    else:
        values = b if kind == "cg" else [2, 1, 0, 4]
        yield dict(
            **common, orders=[2, 2], source=[4, 0] * 2, prior=[0, 0], b=rhs + neighbor,
            raw_rows=([0, 0, 1, 1] + [-1] * 8) * 2, raw_cols=([0, 1, 0, 1] + [-1] * 8) * 2,
            contributions=values + [0] * 8 + b + [0] * 8,
        )
    yield dict(b=[2 * x for x in rhs] + neighbor, blocks=[4 * x for x in b + d] + b + unused)
    if kind == "minres":
        yield dict(shapes=[2, 0, 2, 0], js=[0] * 4, b=neighbor * 2)
    else:
        yield dict(contributions=(b + [0] * 8) * 2, b=neighbor * 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--dtype", choices=("f32", "f64"), default="f32")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--eager", action="store_true")
    mode.add_argument("--archive")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False, default_fp=ti.f32, fast_math=False)
    if args.archive:
        caps = ["spirv_has_float64", "spirv_has_int64"] if ti.cfg.arch == ti.vulkan and args.dtype == "f64" else []
        module = ti.aot.Module(caps=caps)
    retained = []
    for name in KINDS:
        a, extents = buffers(getattr(ti, args.dtype), kind=name)
        retained.append(a)
        with nullcontext() if args.eager else closing(build_graph(a, extents, name)) as graph:
            if graph is not None:
                if args.archive:
                    module.add_execution_plan(name, graph, source_bindings=a)
                bound = graph.bind({})
            for frame in frames(name):
                upload(a, frame)
                if graph is None:
                    apply(a, extents, name)
                    ti.sync()
                else:
                    graph.submit(bound).wait()
                for key in ("assembled", "status", "verified"):
                    codes = a[key].to_numpy()
                    if codes.any():
                        raise RuntimeError(key, codes)
                print(name, "x", *a["x"].to_numpy(), "product", *a["product"].to_numpy(), "steps", *a["steps"].to_numpy())
    if args.archive:
        module.archive(args.archive)


if __name__ == "__main__":
    main()
