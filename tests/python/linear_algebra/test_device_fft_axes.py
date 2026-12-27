"""Storage, identity and frozen-axis checks for compact scalar arrays."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_fft_axis_contract():
    size = ti.linalg.device_fft_aux_shape
    shape = (2, 17, 18, 3, 2)
    assert size(shape, axes=(2, -1)) is None
    assert size(shape, axes=(1, 2)) == size(shape, axes=(-2, -3), spatial_rank=2) == (6976, 2)
    assert size((1, 17, 1, 2), axes=(1,)) == (128, 2)
    with pytest.raises(ValueError, match="at least"):
        size((1, 17, 1, 2), axes=(0,))
    with pytest.raises(ValueError, match="workspace rank"):
        size((2,) * 20, axes=(0,))
    with pytest.raises(ValueError, match="byte range"):
        size((2**26, 2, 2, 2), axes=(1,))
    # Both independent dimensions contribute to the number of convolution rows.
    large = (1024, 17, 1024, 2)
    assert size(large, axes=(1,)) == ((2**20 + 1) * 64, 2)
    with pytest.raises(ValueError, match="auxiliary workspace"):
        size((2048, 17, 1024, 2), axes=(1,), dtype=ti.f64)

    src = ti.ndarray(ti.f32, shape[:-1])
    half = ti.ndarray(ti.f32, (2, 17, 10, 3, 2))
    work = ti.ndarray(ti.f32, shape)
    aux = ti.ndarray(ti.f32, (6976, 2))
    for a in (src, half, work, aux):
        a.fill(42)
    invalid = ((), (1, 1), (2, -2), (4,), (-5,), (1.0,), (True,), (0, 1, 2, 3), 1, {0})
    for fft in (ti.linalg.device_fft, ti.graph.GraphBuilder().device_fft):
        def record(**kw):
            fft(src, half, work, transform="r2c", auxiliary=aux, **kw)

        for axes in invalid:
            with pytest.raises(ValueError, match="axes"):
                size(shape, axes=axes)
            with pytest.raises(ValueError, match="axes"):
                record(axes=axes)
        with pytest.raises(ValueError, match="spatial_rank"):
            record(axes=(1, 2), spatial_rank=1)
        with pytest.raises(ValueError, match="shapes"):
            record(axes=(2, 1))
        with pytest.raises(ValueError, match="alias"):
            fft(src, half, work, axes=(1, 2), transform="r2c", auxiliary=work)
        with pytest.raises(TypeError, match="same dtype"):
            fft(src, half, work, axes=(1, 2), transform="r2c", auxiliary=ti.ndarray(ti.f64, aux.shape))
    for a in (src, half, work, aux):
        assert (a.to_numpy() == 42).all()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_fft_frozen_axes():
    # The two-axis variants have the same array shapes and radix schedules.
    shape = (3, 3, 3, 2)
    src, dst, work = (ti.ndarray(ti.f32, shape) for _ in range(3))
    src.fill(0)
    src[1, 0, 2, 0] = 1
    ids = {}
    for axes in ((0,), (0, 2), (2, 0), (1, 2), (-3, -1)):
        selection = list(axes)
        builder = ti.graph.GraphBuilder().device_fft(src, dst, work, axes=selection)
        selection.clear()
        with closing(builder.compile()) as graph:
            op = graph._spec.nodes[0].executable
            assert op.debug_info["axes"] == tuple(a % 3 for a in axes)
            ids[axes] = op.graph_physical_plan_id
            graph.submit(graph.bind({})).wait()
            expected = np.fft.fftn(src.to_numpy()[..., 0], axes=axes)
            out = dst.to_numpy()
            np.testing.assert_allclose(out[..., 0] + 1j * out[..., 1], expected, atol=2e-6)
    assert len(set(ids.values())) == 4
    assert ids[(0, 2)] == ids[(-3, -1)]
