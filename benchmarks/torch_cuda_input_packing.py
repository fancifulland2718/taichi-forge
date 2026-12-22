"""Compare CUDA input layouts after a Torch pooling stage in a Forge pipeline.

The only bytes counted are explicit layout conversions. All paths include
publication, the pooling operation, its output allocation, a weighted sum
and group completion. The planar path changes the consumer kernel. The
aligned path changes the producer to keep RGB adjacent through pooling.
"""

import argparse
from statistics import median
from time import perf_counter_ns

import torch
import torch.nn.functional as functional

import taichi_forge as ti


@ti.kernel
def publish(image: ti.types.ndarray(ti.f32, 3), base: ti.f32):
    for c, i, j in image:
        image[c, i, j] = base + c + j % 2 + (i // 2) % 8 + 2 * ((j // 2) % 8)


@ti.kernel
def publish_rgb(image: ti.types.ndarray(ti.math.vec3, 2), base: ti.f32):
    for i, j in image:
        value = base + j % 2 + (i // 2) % 8 + 2 * ((j // 2) % 8)
        image[i, j] = ti.math.vec3(value, value + 1, value + 2)


@ti.kernel
def interleaved(pixels: ti.types.ndarray(ti.math.vec3, 2), out: ti.types.ndarray(ti.f32, 2)):
    for i, j in out:
        rgb = pixels[i, j]
        out[i, j] = rgb[0] + 2 * rgb[1] + 3 * rgb[2]


@ti.kernel
def planar(pixels: ti.types.ndarray(ti.f32, 3), out: ti.types.ndarray(ti.f32, 2)):
    for i, j in out:
        out[i, j] = pixels[0, i, j] + 2 * pixels[1, i, j] + 3 * pixels[2, i, j]


def pool(image):
    return functional.avg_pool2d(image, kernel_size=2, stride=2)


def pool_and_pack(image):
    return pool(image).permute(1, 2, 0).contiguous()


def pool_rgb(image):
    # Shape NCHW with a channels-last stride. Require the result to retain
    # that layout so a view suffices for the original vec3 consumer.
    # Insert N before moving C. A singleton N with stride 3 can also
    # pass the channels-last check yet produce planar pooling results.
    pooled = pool(image.unsqueeze(0).permute(0, 3, 1, 2))
    return pooled[0].permute(1, 2, 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--width", type=int, default=1920)
    args = parser.parse_args()
    if args.frames < 1 or min(args.width, args.height) < 4 or args.width % 2 or args.height % 2:
        parser.error("use at least one frame and even dimensions of at least four")

    ti.init(arch=ti.cuda, enable_fallback=False)
    default = torch.cuda.default_stream()
    worker = torch.cuda.Stream()
    image = ti.ndarray(ti.f32, (3, args.height, args.width))
    rgb = ti.ndarray(ti.math.vec3, (args.height, args.width))
    outputs = torch.empty((args.frames, args.height // 2, args.width // 2), device="cuda")
    frames = [(i / 16, out) for i, out in enumerate(outputs)]
    rows = torch.arange(args.height // 2, device="cuda")[:, None] % 8
    cols = torch.arange(args.width // 2, device="cuda")[None, :] % 8
    levels = torch.arange(args.frames, device="cuda").view(-1, 1, 1) / 16
    expected = 6 * (levels + rows + 2 * cols) + 11
    frame_bytes = 3 * outputs[0].nbytes

    def run(mode):
        copied = 0
        kernel, source = (publish_rgb, rgb) if mode == "aligned" else (publish, image)
        operation = pool_and_pack if mode == "torch" else pool
        if mode == "aligned":
            operation = pool_rgb
        with ti.interop.torch_cuda_pipeline() as pipe:
            for value, out in frames:
                pipe.launch_batch([(kernel, (source, value))])
                with torch.cuda.stream(worker):
                    pixels = pipe.apply(operation, source)
                if mode == "planar":
                    pipe.launch_batch([(planar, (pixels, out))])
                elif mode in ("aligned", "torch"):
                    pipe.launch_batch([(interleaved, (pixels, out))])
                    if mode == "torch":
                        copied += pixels.nbytes
                else:
                    view = pixels.permute(1, 2, 0)
                    copied += pipe.launch_batch([(interleaved, (view, out))], pack_inputs=True)
        default.synchronize()
        return copied

    modes = ("planar", "torch", "batch")
    rgb.fill(0)
    if pool_rgb(ti.interop.torch_cuda_view(rgb)).is_contiguous():
        modes += ("aligned",)
    else:
        print("aligned skipped because Torch pooling did not preserve channels-last layout")
    layout_bytes = {mode: frame_bytes if mode in ("torch", "batch") else 0 for mode in modes}
    samples = {mode: [] for mode in modes}
    for mode in modes:
        copied = run(mode)
        assert copied == args.frames * layout_bytes[mode]
        torch.testing.assert_close(outputs, expected)
    for i in range(8 * len(modes)):
        start = i % len(modes)
        order = modes[start:] + modes[:start]
        if i // len(modes) % 2:
            order = order[::-1]
        for mode in order:
            outputs.fill_(-1)
            default.synchronize()
            t = perf_counter_ns()
            copied = run(mode)
            samples[mode].append((perf_counter_ns() - t) / 1e6 / args.frames)
            assert copied == args.frames * layout_bytes[mode]
            torch.testing.assert_close(outputs, expected)
    for mode in modes:
        print(f"{mode:8} {median(samples[mode]):.3f} ms/frame, {layout_bytes[mode]} B/frame")


if __name__ == "__main__":
    main()
