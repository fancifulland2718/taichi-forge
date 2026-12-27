"""Apply a caller-supplied positive inverse diagonal to dynamic CSR systems."""

import argparse
from contextlib import closing, nullcontext

import taichi_forge as ti
from taichi_forge.examples.graph import device_csr_gmres
from taichi_forge.examples.graph.device_csr_batch import upload


KINDS = ("minres", "forward", "transpose")


def buffers(dtype=ti.f32, single=False, kind="forward"):
    slots = 1 if single else 2
    if kind == "minres":
        indices = dict(rows=5, columns=8, assembled=1, limit=1, status=1, steps=1, verified=1)
        vectors = dict(values=8, b=4, seed=4, x=4, residual=4, workspace=16, product=4)
        for prefix in "ajh":
            indices.update({prefix + "r": 3, prefix + "c": 4, prefix + "prior": 1})
            vectors[prefix + "v"] = 4
        a = {k: ti.ndarray(ti.i32, slots * size) for k, size in indices.items()}
        a.update({k: ti.ndarray(dtype, slots * size) for k, size in vectors.items()})
        extents = None
        if single:
            extents = tuple(ti.DeviceExtent(n) for n in (4, 4, 4, 8))
            for name, extent in zip(("as", "js", "hs", "states"), extents):
                a[name] = extent.state
        else:
            a.update({k: ti.ndarray(ti.i32, slots * 2) for k in ("as", "js", "hs", "states", "shapes")})
            a["orders"] = ti.ndarray(ti.i32, slots)
    else:
        a, extents = device_csr_gmres.buffers(dtype, single)
    a["p"] = ti.ndarray(dtype, a["b"].shape)
    return a, extents


def apply(a, extents=None, kind="forward", builder=None):
    op = ti.linalg if builder is None else builder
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
                ncols=3, upstream_status=a["prior"],
            )
        options = dict(method="gmres", restart=2, transpose=transpose)

    solve(
        *csr, a["b"], a["x"], a["residual"], a["workspace"], a["limit"], a["status"], a["steps"],
        **active, **options, inverse_diagonal=a["p"], initial=a["seed"], upstream_status=a["assembled"],
        atol=1e-5 if a["x"].dtype == ti.f32 else 1e-12,
    )
    multiply(*csr, a["x"], a["product"], a["verified"], **active, **direction, upstream_status=a["status"])


def build_graph(a, extents=None, kind="forward"):
    builder = ti.graph.GraphBuilder()
    apply(a, extents, kind, builder)
    return builder.compile()


def frames(kind="forward"):
    if kind == "minres":
        yield dict(
            shapes=[2, 2, 1, 0], limit=[2, 1], seed=[0] * 8, b=[2, 8, 0, 0, 8, 0, 0, 0],
            p=[1/4, 1/64, 1, 4, 1/4, 0, 0, 0],
            ar=[0, 1, 2, 0, 1, -1], ac=[0, 1, -1, -1, 0, -1, -1, -1], av=[4, 64, 0, 0, 4, 0, 0, 0],
            jr=[0, 1, 2, 0, -1, -1], jc=[0, 1] + [-1] * 6, jv=[2, 4] + [0] * 6, js=[2, 0, 0, 0],
            hr=[0, 0, 0, 0, -1, -1], hc=[-1] * 8, hv=[0] * 8, hs=[0] * 4,
            aprior=[0, 0], jprior=[0, 0], hprior=[0, 0], **{"as": [2, 0, 1, 0]},
        )
        yield dict(b=[4, 16, 0, 0, 8, 0, 0, 0], p=[1, 1/16, 4, 16, 1/4, 0, 0, 0])
        yield dict(shapes=[2, 0, 1, 0], js=[0] * 4, b=[4, 64, 0, 0, 8, 0, 0, 0])
    else:
        yield dict(
            orders=[2, 1], source=[3, 0, 1, 0], prior=[0, 0], limit=[2, 1], seed=[0] * 6,
            raw_rows=[0, 0, 1] + [-1] * 4 + [0] + [-1] * 6, raw_cols=[0, 1, 1] + [-1] * 4 + [0] + [-1] * 6,
            contributions=[2, 1, 4] + [0] * 4 + [4] + [0] * 6, b=[1, 1, 0, 8, 0, 0], p=[1/2, 1/4, 0, 1/4, 0, 0],
        )
        yield dict(b=[2, 2, 0, 8, 0, 0], p=[1, 1/2, 0, 1/4, 0, 0])
        yield dict(contributions=[2, 0, 4] + [0] * 4 + [4] + [0] * 6, b=[2, 4, 0, 8, 0, 0])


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
