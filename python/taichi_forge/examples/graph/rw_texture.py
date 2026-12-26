"""Update one texel and sample its neighborhood in the next kernel."""

import argparse

import numpy as np
import taichi_forge as ti


@ti.kernel
def before(image: ti.types.texture(2), output: ti.types.ndarray(ti.f32, 1)):
    output[0] = image.fetch(ti.Vector([1, 3]), 0).x


@ti.kernel
def update(
    image: ti.types.rw_texture(2, fmt=ti.Format.r32f),
    delta: ti.types.ndarray(ti.f32, 1),
    output: ti.types.ndarray(ti.f32, 1),
):
    xy = ti.Vector([1, 3])
    value = image.load(xy)
    output[4], output[5] = image.shape[0], image.shape[1]
    for c in ti.static(range(4)):
        output[6 + c] = value[c]
    image.store(xy, ti.Vector([value.x + delta[0], 0.0, 0.0, 1.0]))


@ti.kernel
def after(image: ti.types.texture(2), output: ti.types.ndarray(ti.f32, 1)):
    output[1] = image.fetch(ti.Vector([1, 3]), 0).x
    output[2] = image.fetch(ti.Vector([2, 1]), 0).x
    # Midpoint between the centers of (1, 2), (2, 2), (1, 3) and (2, 3).
    output[3] = image.sample_lod(ti.Vector([2 / 3, 3 / 5]), 0.0).x


def make_image(offset=0):
    pixels = ti.ndarray(ti.f32, (3, 5))
    data = np.fromfunction(lambda x, y: 10 * y + x + offset, (3, 5), dtype=np.float32)
    # Vulkan uploads raw x-fastest pixels. CPU and CUDA preserve ndarray indexing.
    if ti.cfg.arch == ti.vulkan:
        data = data.T.copy().reshape(3, 5)
    pixels.from_numpy(data)
    image = ti.Texture(ti.Format.r32f, (3, 5))
    image.from_ndarray(pixels)
    return image


def make_graph():
    arg, kind = ti.graph.Arg, ti.graph.ArgKind
    sampled = arg(kind.TEXTURE, "sampled", ndim=2)
    writable = arg(kind.RWTEXTURE, "writable", ndim=2, fmt=ti.Format.r32f)
    delta = arg(kind.NDARRAY, "delta", ti.f32, ndim=1)
    output = arg(kind.NDARRAY, "output", ti.f32, ndim=1)
    builder = ti.graph.GraphBuilder()
    builder.dispatch(before, sampled, output)
    builder.dispatch(update, writable, delta, output)
    builder.dispatch(after, sampled, output)
    return builder.compile()


def run(archive=None, *, eager=False, deltas=(4.0, -1.0, 0.0)):
    """Seed once, then return each increment, the completed observations and execution paths."""
    if eager and archive:
        raise ValueError("Select graph execution to export the update")
    image = make_image()
    delta, output = ti.ndarray(ti.f32, 1), ti.ndarray(ti.f32, 10)
    graph = None if eager else make_graph()
    results = []
    try:
        if graph is not None:
            # Both names refer to one image, accessed in separate dispatches.
            sources = dict(sampled=image, writable=image)
            if archive:
                module = ti.aot.Module()
                module.add_execution_plan(
                    "step", graph, source_bindings=sources, resource_bindings={image: dict(pixels="pixels")}
                )
                module.add_execution_plan(
                    "public", graph, source_bindings=sources, resource_bindings={image: "public_image"}
                )
                module.archive(str(archive))
            bound = graph.bind(dict(sources, delta=delta, output=output))
        for value in deltas:
            delta.fill(value)
            if eager:
                before(image, output)
                update(image, delta, output)
                after(image, output)
                ti.sync()
                paths = ("eager",)
            else:
                graph.submit(bound).wait()
                paths = tuple(segment.last_path for segment in graph.execution_stats().segments)
            results.append((value, output.to_numpy(), paths))
    finally:
        if graph is not None:
            graph.close()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cuda")
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--archive")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False)
    for delta, values, paths in run(args.archive, eager=args.eager):
        print("delta", delta, "paths", paths)
        print("before, after, untouched, filtered", values[:4], "shape", values[4:6], "load", values[6:])


if __name__ == "__main__":
    main()
