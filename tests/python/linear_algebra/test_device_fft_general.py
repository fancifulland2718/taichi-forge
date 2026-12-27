"""General-length FFT resource, phase and plan identity checks."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_general_fft_storage():
    size = ti.linalg.device_fft_aux_shape
    assert size((2, 15, 21, 2), spatial_rank=2) is None
    assert size((17, 2)) == (128, 2)
    assert size((2, 17, 19, 2), spatial_rank=2) == (39 * 64, 2)
    assert size((34, 2, 3, 2), spatial_rank=3) == (7 * 128, 2)
    for dims in ((1, 2), (2, 0, 2), (-1, 17, 2), (2, 17, 3), (17.5, 2), (True, 2)):
        with pytest.raises(ValueError):
            size(dims)
    with pytest.raises(TypeError):
        size((17, 2), dtype=ti.i32)
    with pytest.raises(ValueError, match="byte range"):
        size((2**80 + 1, 17, 2))
    # Complex pair width, batch multiplication and the extra chirp row
    # all matter. The full workspace alone fits in both precisions.
    batches = 2**21 - 1
    assert size((batches, 17, 2), dtype=ti.f32) == (2**27, 2)
    with pytest.raises(ValueError, match="auxiliary workspace"):
        size((batches, 17, 2), dtype=ti.f64)
    with pytest.raises(ValueError, match="auxiliary workspace"):
        size((2**25 + 1, 2))

    src, dst, work = (ti.ndarray(ti.f64, (17, 2)) for _ in range(3))
    aux = ti.ndarray(ti.f64, size(work.shape, dtype=ti.f64))
    for buf in (src, dst, work, aux):
        buf.fill(42)
    for fft in (ti.linalg.device_fft, ti.graph.GraphBuilder().device_fft):
        for wrong in (None, ti.ndarray(ti.f64, (127, 2)), ti.ndarray(ti.f64, (2, 128))):
            with pytest.raises(ValueError, match="auxiliary workspace"):
                fft(src, dst, work, auxiliary=wrong)
        for wrong in (src, dst, work):
            with pytest.raises(ValueError, match="alias"):
                fft(src, dst, work, auxiliary=wrong)
        with pytest.raises(TypeError, match="same dtype"):
            fft(src, dst, work, auxiliary=ti.ndarray(ti.f32, aux.shape))
        with pytest.raises(ValueError, match="shapes"):
            fft(src, dst, work, transform="r2c", auxiliary=aux)
        with pytest.raises(ValueError, match="auxiliary"):
            fft(src, dst, ti.ndarray(ti.f64, (16, 2)), auxiliary=aux)
    for buf in (src, dst, work, aux):
        assert (buf.to_numpy() == 42).all()


@test_utils.test(arch=ti.cpu, default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_general_fft_plan_identity():
    ids = set()
    for n, dtype, direction, scale in (
        (17, ti.f64, "forward", 1), (19, ti.f64, "forward", 1), (17, ti.f32, "forward", 1),
        (17, ti.f64, "inverse", 1), (17, ti.f64, "forward", 1 + 2**-33),
    ):
        src, dst, work = (ti.ndarray(dtype, (n, 2)) for _ in range(3))
        aux = ti.ndarray(dtype, (128, 2))
        builder = ti.graph.GraphBuilder().device_fft(
            src, dst, work, direction=direction, auxiliary=aux, output_scale=scale,
        )
        with closing(builder.compile()) as graph:
            node = graph._spec.nodes[0].executable
            assert node.debug_info["auxiliary_shape"] == (128, 2)
            ids.add(node.graph_physical_plan_id)
            src.fill(0)
            src[0, 0] = 1
            aux.fill(float("nan"))
            graph.submit(graph.bind({})).wait()
            tol = 2e-5 if dtype == ti.f32 else 1e-12
            np.testing.assert_allclose(dst.to_numpy()[:, 0], scale, rtol=0, atol=tol)
    assert len(ids) == 5


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_general_fft_long_phase():
    # At this index the square does not fit even in u32. The impulse one
    # sample before the origin has a positive unit phase ramp.
    n = 65537
    src, dst, work = (ti.ndarray(ti.f32, (n, 2)) for _ in range(3))
    aux = ti.ndarray(ti.f32, ti.linalg.device_fft_aux_shape(work.shape))
    src.fill(0)
    src[n - 1, 0] = 1
    ti.linalg.device_fft(src, dst, work, auxiliary=aux)
    z = dst.to_numpy()
    ref = np.exp(2j * np.pi * np.arange(n) / n)
    error = np.max(np.abs(z[:, 0] + 1j * z[:, 1] - ref))
    assert error <= 2e-5, error
