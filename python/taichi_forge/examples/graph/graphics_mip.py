"""Draw a changing preview into mip 1, overlay a marker and read three levels in one Vulkan graph."""

import argparse
from contextlib import closing
from pathlib import Path

import numpy as np

import taichi_forge as ti


def target(base):
    image = ti.Texture(ti.Format.rgba8, (16, 8), mip_levels=3)
    for level, value in enumerate((base, 102, 153)):
        pixels = ti.Vector.ndarray(4, ti.u8, image.mip_shape(level))
        pixels.fill(value)
        image.from_ndarray(pixels, mip_level=level)
    return image


@ti.kernel
def sample(image: ti.types.texture(2), output: ti.types.ndarray(ti.f32, 2)):
    # Triangle, background, overlay, untouched base and smallest level.
    for row, x, y, level in ti.static(((0, 0, 1, 1), (1, 4, 1, 1), (2, 5, 1, 1), (3, 8, 4, 0), (4, 2, 1, 2))):
        pixel = image.fetch(ti.Vector([x, y]), level)
        for channel in ti.static(range(4)):
            output[row, channel] = pixel[channel]


def build_graph(pipeline):
    gfx = ti.hardware.graphics
    builder = ti.graph.GraphBuilder()
    for colors, load, viewport in (("colors", "clear", (0, 0, 4, 4)), ("marker", "load", (5, 0, 3, 4))):
        draw = pipeline.pass_draw(gfx.Draw(3), vertex_buffers={0: "positions", 1: colors})
        recording = pipeline.record_pass(
            (draw,), colors=(gfx.ColorAttachment("image", load_op=load, mip_level=1),), viewport=viewport
        )
        builder.append_native(recording, admission="explicit")
    arg, kind = ti.graph.Arg, ti.graph.ArgKind
    builder.dispatch(sample, arg(kind.TEXTURE, "image", ndim=2), arg(kind.NDARRAY, "output", ti.f32, ndim=2))
    return builder.compile()


def run(archive=None):
    gfx = ti.hardware.graphics
    shaders = Path(ti.__file__).resolve().parent / "shaders"
    # Reuse the packaged position + packed RGBA shaders with triangle topology.
    vertex = gfx.SpirvShader((shaders / "Lines_vk_vert.spv").read_bytes(), "vertex")
    fragment = gfx.SpirvShader((shaders / "Lines_vk_frag.spv").read_bytes(), "fragment")
    image = target(51)
    positions = ti.ndarray(ti.f32, 6)
    positions.from_numpy(np.array([0, 0, 1, 0, 0, 1], np.float32))
    colors, marker = ti.ndarray(ti.u32, 3), ti.ndarray(ti.u32, 3)
    marker.fill(0xFF0000)
    output = ti.ndarray(ti.f32, (5, 4))
    args = dict(positions=positions, colors=colors, marker=marker, output=output)

    with (
        gfx.VulkanGraphicsPipeline(
            vertex,
            fragment,
            vertex_bindings=(gfx.VertexBinding(0, 8), gfx.VertexBinding(1, 4)),
            vertex_attributes=(gfx.VertexAttribute(0, 0, ti.Format.rg32f), gfx.VertexAttribute(1, 1, ti.Format.r32u)),
        ) as pipeline,
        closing(build_graph(pipeline)) as graph,
    ):
        if archive:
            module = ti.aot.Module()
            module.add_execution_plan(
                "preview",
                graph,
                source_bindings=dict(image=image),
                resource_bindings={
                    pipeline: dict(shader_0=vertex, shader_1=fragment),
                    image: dict(pixels_0="base", pixels_1="preview_seed", pixels_2="small"),
                },
            )
            module.archive(str(archive))

        def replay(bound, color):
            colors.fill(color)
            graph.submit(bound).wait()
            return output.to_numpy(), tuple(s.last_path for s in graph.execution_stats().segments)

        original = graph.bind(dict(args, image=image))
        first = replay(original, 0xFF)
        edited = replay(original, 0xFF00)
        replacement = graph.bind(dict(args, image=target(204)))
        return first, edited, replay(replacement, 0xFF), replay(original, 0xFF00)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive")
    args = parser.parse_args()
    ti.init(arch=ti.vulkan, enable_fallback=False)
    for name, (pixels, paths) in zip(("Red", "Green", "Replace", "Restore"), run(args.archive)):
        print(name, paths)
        print(pixels)


if __name__ == "__main__":
    main()
