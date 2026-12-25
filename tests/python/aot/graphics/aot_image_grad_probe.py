"""Replay the archived stripe example without the compiler or NumPy."""

import os
import sys

from taichi_forge_runtime.aot import Runtime
from aot_optix_probe import read, write


def exercise(runtime, module, arch, ratio):
    seeds = {}
    for level in range(5):
        width, height = 64 >> level, 32 >> level
        pixels = runtime.ndarray("f32", (width, height))
        if level == 0:
            # Logical u advances first only in a packed Vulkan upload.
            write(
                pixels,
                [float(31 <= (i // height if arch == "cuda" else i % width) <= 32) for i in range(width * height)],
            )
        else:
            write(pixels, [10.0 * level] * (width * height))
        seeds[f"seed{level}"] = pixels

    stamp = runtime.ndarray("f32", (1,))
    dx, dy = (runtime.ndarray("f32", (2,)) for _ in range(2))
    output = runtime.ndarray("f32", (4,))
    frame = dict(stamp=stamp, duvdx=dx, duvdy=dy, output=output, **seeds)
    with module.execution_plan(f"sample_grad_{ratio}").prepare(module, frame) as call:
        call.initialize()
        assert call.info["execution_kind"] == ("cuda_graph" if arch == "cuda" else "vulkan_commands")
        assert call.info["native_resource_bytes"] == sum(seed.nbytes for seed in seeds.values())
        for seed in seeds.values():
            seed.close()

        def replay(patch):
            with call.submit() as ticket:
                ticket.wait()
            actual = read(output)
            assert actual[1:] == [patch, patch, 10.0], (arch, actual)
            return actual[0]

        # Rotate the output axes relative to the example. Change one input at a time.
        write(stamp, [5.0])
        write(dx, [0, 1 / 32])
        write(dy, [1 / 64, 0])
        assert replay(5) == 1
        if ratio == 1:
            write(dx, [0, 2 / 32])
            assert replay(5) == 5
            write(stamp, [9.0])
            assert replay(9) == 9
            write(dy, [4 / 64, 0])
            assert replay(9) == 20
        else:
            write(dy, [8 / 64, 0])
            across = replay(5)
            write(dy, [1 / 64, 0])
            write(dx, [0, 8 / 32])
            along = replay(5)
            assert 0 <= across < along - 0.25 and abs(along - 1) < 0.1, (across, along)


def main(arch, artifact):
    device = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=device) as runtime:
        module = runtime.load_module(artifact)
        exercise(runtime, module, arch, 1)
        if arch == "cuda":
            exercise(runtime, module, arch, 8)
    assert "taichi_forge" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
