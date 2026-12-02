import subprocess
import sys
import textwrap

import pytest


@pytest.mark.parametrize("optimized", [False, True])
def test_init_dtype_validation_survives_optimized_python(optimized):
    source = textwrap.dedent(
        """
        import taichi_forge as ti

        for name, invalid, expected in (
            ("default_fp", ti.i32, "ti.f16, ti.f32 or ti.f64"),
            ("default_ip", ti.f32, "ti.i32 or ti.i64"),
        ):
            try:
                ti.init(arch=ti.cpu, _test_mode=True, **{name: invalid})
            except ValueError as exc:
                if name not in str(exc) or expected not in str(exc):
                    raise RuntimeError(f"Unhelpful dtype diagnostic: {exc}")
            else:
                raise RuntimeError(f"Accepted invalid {name}")

        # Keep the existing valid configuration set, including f16. This is
        # configuration validation, not a claim of f16 support on every device.
        for fp, ip in ((ti.f16, ti.i32), (ti.f32, ti.i32), (ti.f64, ti.i64)):
            ti.init(arch=ti.cpu, _test_mode=True, default_fp=fp, default_ip=ip)
            runtime = ti.lang.impl.get_runtime()
            if runtime.default_fp != fp or runtime.default_ip != ip:
                raise RuntimeError("Valid dtype defaults changed")

        ti.init(arch=ti.cpu, offline_cache=False)
        value = ti.field(ti.i32, shape=())
        value[None] = 23
        if value[None] != 23:
            raise RuntimeError("Runtime did not recover after rejected init")
        ti.reset()
        """
    )
    result = subprocess.run(
        [sys.executable, *(["-O"] if optimized else []), "-c", source],
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert result.returncode == 0, result.stdout + result.stderr
