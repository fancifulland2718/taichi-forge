"""Replay the CUDA collection without the compiler or a host-side slot array."""

import json
import sys

from taichi_forge_runtime.aot import ExecutionPlan, Runtime
from aot_optix_probe import raises, read, write


def main(artifact):
    with Runtime("cuda") as runtime:
        module = runtime.load_module(artifact)
        plan = module.execution_plan("materials")
        seeds = {}
        for name, width, height, levels, base in (("large", 16, 8, 3, 1000), ("small", 8, 4, 2, 2000)):
            for level in range(levels):
                w, h = width >> level, height >> level
                pixels = runtime.ndarray("f32", (w, h))
                write(pixels, [base + 200 * level + 10 * x + y for x in range(w) for y in range(h)])
                seeds[f"{name}_{level}"] = pixels
        phase = runtime.ndarray("i32", (1,))
        footprint = runtime.ndarray("f32", (1,))
        output = runtime.ndarray("f32", (6, 3))
        frame = dict(phase=phase, footprint=footprint, output=output, **seeds)

        # Every selectable member needs an upload, even when another slot aliases a seeded member.
        document = json.loads(plan.to_json())
        document["initialization"] = [
            op for op in document["initialization"] if op["bindings"]["pixels_0"] != "small_0"
        ]
        missing = ExecutionPlan.from_json(json.dumps(document))
        raises(lambda: missing.prepare(module, {n: frame[n] for n in missing.argument_names}), "unconditional upload")

        with plan.prepare(module, frame) as call:
            call.initialize()
            assert call.info["execution_kind"] == "cuda_graph"
            assert call.info["native_resource_bytes"] == sum(s.nbytes for s in seeds.values()) + 3 * 32
            for seed in seeds.values():
                seed.close()

            def replay(rotation, large_grad, small_grad):
                with call.submit() as ticket:
                    ticket.wait()
                # At the same UV, mip 1 addresses (4, 2) and (2, 1) respectively.
                large = [1211, 1242, large_grad]
                small = [2211, 2221, small_grad]
                rows = (large, small, large)
                expected = [value for i in range(6) for value in rows[(i + rotation) % 3]]
                actual = read(output)
                assert actual == expected, (actual, expected)

            write(phase, [0], "i")
            write(footprint, [1.0])
            replay(0, 1095, 2042)
            write(phase, [1], "i")
            replay(1, 1095, 2042)
            # The same normalized derivatives span half as many texels on the smaller member.
            write(footprint, [2.0])
            replay(1, 1242, 2042)
            write(footprint, [4.0])
            replay(1, 1421, 2221)
    assert "taichi_forge" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
