"""Replay one exported update using only the standalone Runtime and Python."""

import array
import json
import os
import sys

from taichi_forge_runtime.aot import Runtime


def _seed(runtime, arch, offset):
    pixels = runtime.ndarray("f32", (3, 5))
    if arch == "cuda":
        values = [10 * y + x for x in range(3) for y in range(5)]
    else:
        values = [10 * y + x for y in range(5) for x in range(3)]
    pixels.write(array.array("f", (v + offset for v in values)))
    return pixels


def _reject(action):
    try:
        action()
    except (RuntimeError, ValueError):
        return
    raise AssertionError("Invalid image binding succeeded")


def _read(output):
    values = array.array("f")
    values.frombytes(output.read())
    return values.tolist()


def _replay(call, frame, offset):
    for delta, before, after, filtered in ((4, 31, 35, 27.5), (-1, 35, 34, 27.25), (0, 34, 34, 27.25)):
        frame["delta"].write(array.array("f", [delta]))
        with call.submit() as ticket:
            ticket.wait()
        result = _read(frame["output"])
        assert result[:3] == [before + offset, after + offset, 12 + offset], result
        assert abs(result[3] - (filtered + offset)) < 1e-4, result
        assert result[4:] == [3, 5, before + offset, 0, 0, 1], result
        print("READ", offset, delta, result)


def main(arch, archive):
    device = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=device) as runtime, runtime.load_module(archive) as module:
        plan = module.execution_plan("step")
        doc = json.loads(plan.to_json())
        images = [resource for resource in doc["resources"] if resource.get("provider") == "image"]
        assert len(images) == len(doc["initialization"]) == 1
        definition = images[0]
        assert definition["operation"] == "sampled"
        params = definition["parameters"]
        assert params["shape"] == [3, 5] and params["format"] == "r32f" and params["storage"] is True
        assert params.get("mip_levels", 1) == 1
        assert [op["arguments"][0] for op in doc["operations"]] == [definition["name"]] * 3
        assert doc["initialization"][0]["bindings"] == dict(image=definition["name"], pixels="pixels")

        frame = dict(delta=runtime.ndarray("f32", 1), output=runtime.ndarray("f32", 10))
        expected = "cuda_graph" if arch == "cuda" else "vulkan_commands"
        pixels = _seed(runtime, arch, 0)
        with plan.prepare(module, dict(frame, pixels=pixels)) as private:
            private.initialize()
            pixels.close()
            assert private.info["execution_kind"] == expected
            print("EXECUTION", "step", private.info["execution_kind"])
            _replay(private, frame, 0)

            # The public plan requires a writable owner even though its first use is a sample.
            pixels = _seed(runtime, arch, 100)
            frame["output"].write(array.array("f", [-1] * 10))
            bindings = dict(pixels=pixels)
            with runtime.native_resource("image", "sampled", parameters=params) as uninitialized:
                _reject(lambda: module.prepare_execution("public", dict(frame, public_image=uninitialized)))
                assert _read(frame["output"]) == [-1] * 10
            with runtime.native_resource(
                "image", "sampled", parameters=dict(params, storage=False), bindings=bindings
            ) as readonly:
                _reject(lambda: module.prepare_execution("public", dict(frame, public_image=readonly)))
                assert _read(frame["output"]) == [-1] * 10

            image = runtime.native_resource("image", "sampled", parameters=params, bindings=bindings)
            pixels.close()
            with module.prepare_execution("public", dict(frame, public_image=image)) as public:
                public.initialize()
                assert public.info["execution_kind"] == expected
                print("EXECUTION", "public", public.info["execution_kind"])
                _replay(public, frame, 100)
                image.close()
                _reject(public)

            # A second owner and its retirement must not affect the first one.
            private()
            assert _read(frame["output"])[:3] == [34, 34, 12]
    assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules


if __name__ == "__main__":
    main(*sys.argv[1:])
