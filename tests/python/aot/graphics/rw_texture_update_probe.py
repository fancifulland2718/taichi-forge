"""Replay one exported update using only the standalone Runtime and Python."""

import array
from contextlib import closing
import json
import os
import sys

from taichi_forge_runtime.aot import Runtime


def _seed(runtime, arch, offset):
    pixels = runtime.ndarray("f32", (3, 5))
    if arch != "vulkan":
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


def check_feedback(values, dim, rgba, bias, previous=None):
    """Independent reference at the center of four or eight neighboring texels."""
    n = 4 if rgba else 1
    shape = [3, 4, 5][:dim]
    assert values[24:] == shape
    first = [1, 2, -2, 112 + bias] if dim == 3 else [1, 2, 0, 110 + bias]
    corner = [2, 6, -4, 234 + bias] if dim == 3 else [2, 6, 0, 230 + bias]
    mean = [1.5, 3, -2.5, 167.5 + bias] if dim == 3 else [1.5, 3, 0, 165 + bias]
    if not rgba:
        first, corner, mean = [first[-1]], [corner[-1]], [mean[-1]]
        assert values[1:4] == [0, 0, 1]
    before = first if previous is None else previous
    updated = array.array("f", (x + dx for x, dx in zip(before, [8, -4, 2, 16]))).tolist()
    assert values[:n] == before and values[4:4 + n] == updated, values
    assert values[8:8 + n] == corner, values
    corner[-1] += 1000
    assert values[20:20 + n] == corner, values
    # Only one texel in the neighborhood changed. Use tolerance solely for
    # interpolation. Fetching the stored sample and loading it next frame are exact.
    expected = [m + (v - x) / (2**dim) for m, v, x in zip(mean, updated, first)]
    filtered = values[12:12 + n]
    assert all(abs(x - y) < 1e-4 for x, y in zip(filtered, expected)), values
    assert values[16:16 + n] == filtered, values
    return filtered


def _feedback_pixels(runtime, arch, shape, rgba, bias):
    import itertools

    # Pack exactly once at the consumer boundary, never between dispatches.
    axes = shape if arch != "vulkan" else shape[::-1]
    data = array.array("f")
    for indices in itertools.product(*(range(size) for size in axes)):
        point = indices if arch != "vulkan" else indices[::-1]
        x, y, z = (*point, 0)[:3]
        s = 100 * x + 10 * y + z + bias
        data.extend((x, 2 * y, -z, s) if rgba else (s,))
    pixels = runtime.ndarray("f32", tuple(shape) + ((4,) if rgba else ()))
    pixels.write(data)
    return pixels


def _feedback(runtime, arch, module, plan, doc, images):
    assert len(images) == len(doc["initialization"]) == 2
    a, b = (image["name"] for image in images)
    assert [op["arguments"][:-1] for op in doc["operations"]] == [[a], [a, b], [b, a]]
    params = images[0]["parameters"]
    assert params == images[1]["parameters"] and params["storage"] is True
    shape = params["shape"]
    assert shape in ([3, 4], [3, 4, 5]) and params["format"] in ("r32f", "rgba32f")
    dim, rgba = len(shape), params["format"] == "rgba32f"
    out = runtime.ndarray("f32", 24 + dim)
    expected = {"cpu": "cpu_batch", "cuda": "cuda_graph", "vulkan": "vulkan_commands"}[arch]

    def replay(call, bias, previous=None):
        assert call.info["execution_kind"] == expected
        for _ in range(3):
            with call.submit() as ticket:
                ticket.wait()
            values = _read(out)
            previous = check_feedback(values, dim, rgba, bias, previous)
            print("FEEDBACK", expected, bias, values)
        return previous

    def pixels(bias):
        return _feedback_pixels(runtime, arch, shape, rgba, bias)

    def public_image(bias, storage=True):
        with closing(pixels(bias)) as seed:
            return runtime.native_resource(
                "image", "sampled", parameters=dict(params, storage=storage), bindings=dict(pixels=seed)
            )

    if arch == "cpu":
        for sampler in (dict(min_filter="nearest"), dict(address_mode_w="mirrored_repeat"),
                        dict(lod_bias=1e-50), dict(max_anisotropy=1.00000001)):
            bad = dict(shape=shape, format=params["format"], sampler=sampler)
            _reject(lambda: runtime.native_resource("image", "sampled", parameters=bad))

    seed_a, seed_b = pixels(0), pixels(1000)
    with plan.prepare(module, dict(out=out, pixels_a=seed_a, pixels_b=seed_b)) as private:
        private.initialize()
        seed_a.close()
        seed_b.close()
        last = replay(private, 0)
        with public_image(100) as first, public_image(1100) as second:
            def bind(other):
                return module.prepare_execution("public", dict(out=out, a=first, b=other))

            sentinel = [-1] * (24 + dim)
            out.write(array.array("f", sentinel))
            with public_image(1100, storage=False) as readonly:
                _reject(lambda: bind(readonly))
            wrong_shape = [3, 4] if dim == 3 else [3, 4, 5]
            wrong_params = dict(params, shape=wrong_shape, address_modes=["repeat"] * len(wrong_shape))
            with closing(_feedback_pixels(runtime, arch, wrong_shape, rgba, 0)) as seed:
                with runtime.native_resource(
                    "image", "sampled", parameters=wrong_params, bindings=dict(pixels=seed)
                ) as wrong:
                    _reject(lambda: bind(wrong))
            wrong_params = dict(params, format="r32f" if rgba else "rgba32f")
            with closing(_feedback_pixels(runtime, arch, shape, not rgba, 0)) as seed:
                with runtime.native_resource(
                    "image", "sampled", parameters=wrong_params, bindings=dict(pixels=seed)
                ) as wrong:
                    _reject(lambda: bind(wrong))
            _reject(lambda: bind(first))
            assert _read(out) == sentinel
            with bind(second) as public:
                public.initialize()
                replay(public, 100)
                second.close()
                _reject(public)
        private()
        check_feedback(_read(out), dim, rgba, 0, last)


def main(arch, archive):
    device = int(os.environ.get("TI_TEST_VULKAN_DEVICE_INDEX", "0")) if arch == "vulkan" else 0
    with Runtime(arch, device_index=device) as runtime, runtime.load_module(archive) as module:
        plan = module.execution_plan("step")
        doc = json.loads(plan.to_json())
        images = [resource for resource in doc["resources"] if resource.get("provider") == "image"]
        if len(images) == 2:
            _feedback(runtime, arch, module, plan, doc, images)
            assert "taichi_forge" not in sys.modules and "numpy" not in sys.modules
            return
        assert len(images) == len(doc["initialization"]) == 1
        definition = images[0]
        assert definition["operation"] == "sampled"
        params = definition["parameters"]
        assert params["shape"] == [3, 5] and params["format"] == "r32f" and params["storage"] is True
        assert params.get("mip_levels", 1) == 1
        assert [op["arguments"][0] for op in doc["operations"]] == [definition["name"]] * 3
        assert doc["initialization"][0]["bindings"] == dict(image=definition["name"], pixels="pixels")

        frame = dict(delta=runtime.ndarray("f32", 1), output=runtime.ndarray("f32", 10))
        expected = {"cpu": "cpu_batch", "cuda": "cuda_graph", "vulkan": "vulkan_commands"}[arch]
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
