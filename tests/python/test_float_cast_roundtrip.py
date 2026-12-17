"""Explicit floating-point round trips must retain the narrow value."""

import shutil
import subprocess

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


def _casts(wide, narrow):
    @ti.kernel
    def direct(a: ti.types.ndarray(wide, 1), out: ti.types.ndarray(wide, 2), mid: ti.types.ndarray(narrow, 1)):
        for i in range(a.shape[0]):
            y = ti.cast(a[i], narrow)
            out[i, 0] = ti.cast(y, wide)
            out[i, 1] = ti.cast(y - ti.cast(1.0, narrow), wide)
            mid[i] = y

    @ti.kernel
    def restore(mid: ti.types.ndarray(narrow, 1), out: ti.types.ndarray(wide, 2)):
        for i in range(mid.shape[0]):
            out[i, 2] = ti.cast(mid[i], wide)

    return direct, restore


@pytest.mark.parametrize(
    "wide,narrow,big,small,p", [(ti.f64, ti.f32, np.float64, np.float32, 24), (ti.f32, ti.f16, np.float32, np.float16, 11)]
)
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False, fast_math=False)
def test_float_cast_roundtrip(wide, narrow, big, small, p):
    if ti.cfg.arch == ti.vulkan:
        caps = ti.lang.impl.get_runtime().prog.get_device_caps()
        if wide == ti.f64 and not caps.get("spirv_has_float64"):
            pytest.skip("Vulkan requires f64")
        if narrow == ti.f16 and not (caps.get("spirv_has_float16") and caps.get("spirv_has_int16_storage")):
            pytest.skip("Vulkan requires f16 arithmetic and storage")

    direct, restore = _casts(wide, narrow)
    i = np.arange(1024)
    a = np.ldexp((-1.0) ** i * (1 + (i % 255 + 1) * 2.0 ** (-p - 10)), np.where(i == 0, 0, (i // 2) % 19 - 9))
    a = np.r_[a, 0.0, -0.0, 1.0, -1.0, 4.0].astype(big)
    mid = np.empty(len(a), small)
    out = np.zeros((len(a), 3), big)
    direct(a, out, mid)
    restore(mid, out)
    # The target rounding mode may vary. The direct result must reflect
    # the same intermediate as a store followed by an exact widening.
    np.testing.assert_array_equal(out[:, 0], out[:, 2])
    np.testing.assert_array_equal(out[:, 2], mid.astype(big))
    np.testing.assert_array_equal(out[:, 1], (mid - small(1)).astype(big))
    np.testing.assert_array_equal(np.signbit(out[:, 0]), np.signbit(out[:, 2]))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_vector_component_roundtrip(tmp_path):
    if ti.cfg.arch == ti.vulkan and not ti.lang.impl.get_runtime().prog.get_device_caps().get("spirv_has_float64"):
        pytest.skip("Vulkan requires shaderFloat64")

    @ti.kernel
    def convert(a: ti.types.ndarray(ti.f64, 1), out: ti.types.ndarray(ti.f64, 2), mid: ti.types.ndarray(ti.f32, 2)):
        for i in range(a.shape[0]):
            v = ti.Vector([a[i], ti.f64(0.0)])
            one = ti.Vector([ti.f64(1.0), ti.f64(0.0)])
            narrow = ti.Vector([a[i], 0.0], dt=ti.f32)
            lanes = (narrow[0], ti.math.cconj(v)[0], ti.math.cmul(v, one)[0])
            for j in ti.static(range(3)):
                t = lanes[j]
                mid[i, j] = t
                out[i, j] = ti.cast(t, ti.f64)
                out[i, j + 3] = t
            out[i, 6] = ti.math.cdiv(v, one)[0]

    a = np.array([0.0, 1.0, 1.0 + 2.0**-34, -2.0 - 2.0**-30, 0.5 + 2.0**-40], np.float64)
    out, mid = np.zeros((len(a), 7), np.float64), np.zeros((len(a), 3), np.float32)
    convert(a, out, mid)
    np.testing.assert_array_equal(mid, np.repeat(a.astype(np.float32)[:, None], 3, axis=1))
    np.testing.assert_array_equal(out[:, :3], mid)
    np.testing.assert_array_equal(out[:, 3:6], mid)
    np.testing.assert_array_equal(out[:, 6], a)
    if ti.cfg.arch == ti.vulkan and shutil.which("spirv-dis"):
        directory = tmp_path / "lanes"
        info = ti.tools.export_vulkan_kernel(
            convert, a, out, mid, directory=directory, validate=bool(shutil.which("spirv-val"))
        )
        asm = "\n".join(
            subprocess.check_output(["spirv-dis", str(directory / s["file"])], text=True) for s in info["shaders"]
        )
        assert "NoContraction" in asm


def _check_vulkan_conversions(tmp_path, strict):
    if not ti.lang.impl.get_runtime().prog.get_device_caps().get("spirv_has_float64"):
        pytest.skip("Vulkan requires f64")
    dis = shutil.which("spirv-dis")
    if not dis:
        pytest.skip("requires spirv-dis")
    direct, restore = _casts(ti.f64, ti.f32)
    mid = np.empty(1, np.float32)
    out = np.empty((1, 3), np.float64)
    for name, kernel, args in [
        ("direct", direct, (np.ones(1, np.float64), out, mid)),
        ("restore", restore, (mid, out)),
    ]:
        directory = tmp_path / name
        info = ti.tools.export_vulkan_kernel(kernel, *args, directory=directory, validate=bool(shutil.which("spirv-val")))
        asm = "\n".join(
            subprocess.check_output([dis, str(directory / shader["file"])], text=True) for shader in info["shaders"]
        )
        # A standalone widen and the subtraction path need no protection.
        expected = 2 if strict and name == "direct" else 0
        assert asm.count("NoContraction") == expected
        assert asm.count("OpFNegate") == expected


@test_utils.test(arch=ti.vulkan, fast_math=False, offline_cache=False)
def test_float_cast_roundtrip_strict_codegen(tmp_path):
    _check_vulkan_conversions(tmp_path, True)


@test_utils.test(arch=ti.vulkan, fast_math=True, offline_cache=False)
def test_float_cast_roundtrip_fast_codegen(tmp_path):
    _check_vulkan_conversions(tmp_path, False)
