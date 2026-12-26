"""Filter a field into a second texture and feed it back on the same device."""

import argparse

import taichi_forge as ti


def kernels(shape, fmt):
    """Specialize only the rank and format of the two image views."""
    dim = len(shape)
    rgba = fmt == ti.Format.rgba32f
    point = (1, 1, 2)[:dim]
    corner = tuple(n - 1 for n in shape)
    midpoint = tuple((p + 1) / n for p, n in zip(point, shape))
    sampled = ti.types.texture(dim)
    writable = ti.types.rw_texture(dim, fmt=fmt)
    observations = ti.types.ndarray(ti.f32, 1)

    @ti.kernel
    def seed(image: writable, bias: ti.f32):
        # Logical coordinates on both backends. No CPU pixel packing.
        for p in ti.grouped(ti.ndrange(*shape)):
            z = 0
            if ti.static(dim == 3):
                z = p[2]
            s = 100.0 * p[0] + 10.0 * p[1] + z + bias
            if ti.static(rgba):
                image.store(p, ti.Vector([1.0 * p[0], 2.0 * p[1], -1.0 * z, s]))
            else:
                image.store(p, ti.Vector([s, 0.0, 0.0, 1.0]))

    @ti.kernel
    def update(a: writable, out: observations):
        p = ti.Vector(point)
        old = a.load(p)
        for i in ti.static(range(dim)):
            out[24 + i] = a.shape[i]
        for c in ti.static(range(4)):
            out[c] = old[c]
        a.store(p, old + ti.Vector([8.0, -4.0, 2.0, 16.0]))

    @ti.kernel
    def filter_into(a: sampled, b: writable, out: observations):
        updated = a.fetch(ti.Vector(point), 0)
        untouched = a.fetch(ti.Vector(corner), 0)
        filtered = a.sample_lod(ti.Vector(midpoint), 0.0)
        b.store(ti.Vector(point), filtered)
        for c in ti.static(range(4)):
            out[4 + c] = updated[c]
            out[8 + c] = untouched[c]
            out[12 + c] = filtered[c]

    @ti.kernel
    def feedback(b: sampled, a: writable, out: observations):
        value = b.fetch(ti.Vector(point), 0)
        untouched = b.fetch(ti.Vector(corner), 0)
        a.store(ti.Vector(point), value)
        for c in ti.static(range(4)):
            out[16 + c] = value[c]
            out[20 + c] = untouched[c]

    return seed, update, filter_into, feedback


def views(a, b):
    return dict(read_a=a, write_a=a, read_b=b, write_b=b)


def make_graph(ops, dim, fmt):
    _, update, filter_into, feedback = ops
    arg, kind = ti.graph.Arg, ti.graph.ArgKind
    builder = ti.graph.GraphBuilder()
    read_a = arg(kind.TEXTURE, "read_a", ndim=dim)
    read_b = arg(kind.TEXTURE, "read_b", ndim=dim)
    write_a = arg(kind.RWTEXTURE, "write_a", ndim=dim, fmt=fmt)
    write_b = arg(kind.RWTEXTURE, "write_b", ndim=dim, fmt=fmt)
    out = arg(kind.NDARRAY, "out", ti.f32, ndim=1)
    builder.dispatch(update, write_a, out)
    builder.dispatch(filter_into, read_a, write_b, out)
    builder.dispatch(feedback, read_b, write_a, out)
    return builder.compile()


def run(dim=3, *, rgba=True, eager=False, archive=None, frames=3):
    """Start with device-generated values. Only the small observation array returns to Python."""
    if dim not in (2, 3) or (archive and eager):
        raise ValueError("Use 2D or 3D and select graph execution for export")
    shape = (3, 4, 5)[:dim]
    fmt = ti.Format.rgba32f if rgba else ti.Format.r32f
    ops = kernels(shape, fmt)
    seed, update, filter_into, feedback = ops
    a, b = ti.Texture(fmt, shape), ti.Texture(fmt, shape)
    seed(a, 0.0)
    seed(b, 1000.0)
    out = ti.ndarray(ti.f32, 24 + dim)
    graph = None if eager else make_graph(ops, dim, fmt)
    results = []
    try:
        if graph is not None:
            sources = views(a, b)
            if archive:
                module = ti.aot.Module()
                module.add_execution_plan(
                    "step", graph, source_bindings=sources,
                    resource_bindings={a: dict(pixels="pixels_a"), b: dict(pixels="pixels_b")},
                )
                module.add_execution_plan(
                    "public", graph, source_bindings=sources, resource_bindings={a: "a", b: "b"}
                )
                module.archive(str(archive))
            bound = graph.bind(dict(sources, out=out))
        for _ in range(frames):
            if eager:
                update(a, out)
                filter_into(a, b, out)
                feedback(b, a, out)
                ti.sync()
                paths = ("eager",)
            else:
                graph.submit(bound).wait()
                paths = tuple(segment.last_path for segment in graph.execution_stats().segments)
            results.append((out.to_numpy(), paths))
    finally:
        if graph is not None:
            graph.close()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cuda")
    parser.add_argument("--dim", type=int, choices=(2, 3), default=3)
    parser.add_argument("--scalar", action="store_true")
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--archive")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False)
    for values, paths in run(args.dim, rgba=not args.scalar, eager=args.eager, archive=args.archive):
        print(paths, "shape", values[24:], "before", values[:4], "updated", values[4:8])
        print("corner", values[8:12], "filtered", values[12:16], "returned", values[16:20])


if __name__ == "__main__":
    main()
