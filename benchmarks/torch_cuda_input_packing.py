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


def pool_as_rgb(image):
    return pool(image).permute(1, 2, 0)


def pool_and_pack(image):
    return pool_as_rgb(image).contiguous()


@ti.kernel
def composite(pixels: ti.types.ndarray(ti.math.vec4, 2), out: ti.types.ndarray(ti.f32, 2)):
    for i, j in out:
        rgba = pixels[i, j]
        out[i, j] = (rgba[0] + 2 * rgba[1] + 3 * rgba[2]) * rgba[3]


def run_rgba(mode, frames, image, rgba, worker, writer, default):
    """Write RGB in place on a second stream, preserving preexisting alpha."""
    shared = ti.interop.torch_cuda_view(rgba)
    rgb = shared[:, :, :3]
    direct = mode == "views"
    operation = {"views": pool_as_rgb, "base": pool, "packed": pool_and_pack}[mode]
    copied = 0
    with ti.interop.torch_cuda_pipeline(allow_strided=direct) as pipe:
        for value, out in frames:
            pipe.launch_batch([(publish, (image, value))])
            with torch.cuda.stream(worker):
                pixels = pipe.apply(operation, image)
            # The compact baseline declares both parents. The view path
            # passes only the actual inputs and destination to the writer.
            target = rgb if direct else shared
            with torch.cuda.stream(writer), pipe.access(reads=(pixels,), writes=(target,)):
                if mode == "packed":
                    copied += pixels.nbytes
                source = pixels.permute(1, 2, 0) if mode == "base" else pixels
                torch.mul(source, 2.0, out=rgb)
            pipe.launch_batch([(composite, (rgba, out))])
    default.synchronize()
    return copied


def run_queued(mode, frames, image, rgba, worker, writer, default):
    """Reverse each pair. Alternate which slot goes to Torch or a Forge batch."""
    rgb = ti.interop.torch_cuda_view(rgba)[:, :, :3]
    copied = 0
    with ti.interop.torch_cuda_pipeline(allow_strided=True) as pipe:
        for start in range(0, len(frames), 2):
            queue = []
            for slot, (value, out) in enumerate(frames[start : start + 2]):
                external = slot == (start // 2) % 2
                pipe.launch_batch([(publish, (image, value))])
                with torch.cuda.stream(worker):
                    parent = pipe.apply(pool, image)
                view = parent.permute(1, 2, 0) if external or mode == "packed" else parent
                # Only the manual path needs to deliver both the logical view
                # and a separate reservation on its compact parent.
                guard = None
                if mode == "manual":
                    guard = ti.interop.defer_torch_cuda_read(parent)
                elif mode != "direct":
                    view = ti.interop.defer_torch_cuda_read(view, allow_strided=True)
                queue.append((external, view, guard, out))
            for external, source, guard, out in reversed(queue):
                try:
                    if external:
                        with torch.cuda.stream(writer), pipe.access(reads=(source,), writes=(rgb,)) as tensors:
                            pixels = source if tensors is None else tensors[0]
                            torch.mul(pixels, 2.0, out=rgb)
                        pipe.launch_batch([(composite, (rgba, out))])
                    elif mode == "packed":
                        copied += pipe.launch_batch([(interleaved, (source, out))], pack_inputs=True)
                    else:
                        pipe.launch_batch([(planar, (source, out))])
                finally:
                    if guard is not None:
                        guard.close()
    default.synchronize()
    return copied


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
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument("--queued", action="store_true", help="reverse pairs with alternating Torch and Forge readers")
    layout.add_argument("--rgba", action="store_true", help="write RGB into a shared RGBA destination on another stream")
    args = parser.parse_args()
    if args.queued and args.frames % 2:
        parser.error("use an even frame count for --queued")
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

    def run_layout(mode):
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

    if args.rgba or args.queued:
        modes = ("direct", "manual", "queued", "packed") if args.queued else ("base", "packed", "views")
        run_frames = run_queued if args.queued else run_rgba
        writer = torch.cuda.Stream()
        rgba = ti.ndarray(ti.math.vec4, (args.height // 2, args.width // 2))
        # The writer doubles RGB. Multiplication by alpha restores the
        # same expected result and detects an accidental alpha overwrite.
        rgba.fill(0.5)

        def run(mode):
            return run_frames(mode, frames, image, rgba, worker, writer, default)
    else:
        run = run_layout
        modes = ("planar", "torch", "batch")
        rgb.fill(0)
        if pool_rgb(ti.interop.torch_cuda_view(rgb)).is_contiguous():
            modes += ("aligned",)
        else:
            print("aligned skipped because Torch pooling did not preserve channels-last layout")
    layout_bytes = {mode: frame_bytes if mode in ("torch", "batch", "packed") else 0 for mode in modes}
    if args.queued:
        # Only one frame per pair goes through the interleaved kernel.
        layout_bytes["packed"] = frame_bytes // 2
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
