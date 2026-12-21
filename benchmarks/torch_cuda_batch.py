"""Compare two dependent CUDA kernels with identical Torch completion points.

Run with a matching Forge build and CUDA-enabled Torch. Report host wall time
per pair (including one final stream wait per sample), not GPU kernel time.
"""

import argparse
import statistics
import time

import torch
import taichi_forge as ti


@ti.kernel
def shift(x: ti.types.ndarray(ti.f32, 1), y: ti.types.ndarray(ti.f32, 1), amount: ti.f32):
    for i in x:
        y[i] = x[i] + amount


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--steps", type=int, default=100)
    options = parser.parse_args()
    if min(options.size, options.steps) <= 0:
        parser.error("size and steps must be positive")
    ti.init(arch=ti.cuda, enable_fallback=False)
    caller = torch.cuda.Stream()
    default = torch.cuda.default_stream()
    with torch.cuda.stream(caller):
        x, y, z = [torch.zeros(options.size, device="cuda") for _ in range(3)]
        commands = [(shift, (x, y, 2.0)), (shift, (y, z, 3.0))]
        views = [ti.interop.from_dlpack(tensor) for tensor in (x, y, z)]

        def explicit(arrays):
            a, b, c = arrays
            default.wait_stream(caller)
            try:
                with torch.cuda.stream(default):
                    shift(a, b, 2.0)
                    shift(b, c, 3.0)
            finally:
                caller.wait_stream(default)

        launch = ti.interop.launch_torch_batch
        routes = {
            "eager": lambda: explicit((x, y, z)),
            "reused DLPack": lambda: explicit(views),
            "separate borrows": lambda: (launch(commands[:1]), launch(commands[1:])),
            "batch": lambda: launch(commands),
        }

        def step(submit):
            x.add_(1)
            submit()
            return z.sum()

        for name, submit in routes.items():
            for _ in range(10):
                step(submit)
            torch.testing.assert_close(step(submit), (x + 5).sum())
        for order in (routes, reversed(routes)):
            for name in order:
                submit = routes[name]
                samples = []
                x.zero_()
                caller.synchronize()
                for _ in range(7):
                    start = time.perf_counter_ns()
                    for _ in range(options.steps):
                        result = step(submit)
                    caller.synchronize()
                    samples.append((time.perf_counter_ns() - start) / 1000 / options.steps)
                torch.testing.assert_close(result, (x + 5).sum())
                print(f"{name:18} {statistics.median(samples):8.2f} us/pair")
        for view in views:
            view.close()


if __name__ == "__main__":
    main()
