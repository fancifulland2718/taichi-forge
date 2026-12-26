"""Portable FFT sign, scaling, compact layouts and replay contracts."""

from contextlib import closing

import numpy as np
import pytest
import taichi_forge as ti
from tests import test_utils


def _pair(x, dtype=np.float32):
    return np.stack((x.real, x.imag), axis=-1).astype(dtype)


def _buf(*shape):
    return ti.ndarray(ti.f32, shape)


def _run_cases(cases, workspace_shape, **options):
    double = cases[0][0].dtype == np.float64
    dtype = ti.f64 if double else ti.f32
    tol = 1e-12 if double else 2e-5
    src, dst = (ti.ndarray(dtype, a.shape) for a in cases[0])
    workspace = ti.ndarray(dtype, workspace_shape)
    builder = ti.graph.GraphBuilder()
    builder.device_fft(src, dst, workspace, **options)
    with closing(builder.compile()) as graph:
        bound = graph.bind({})
        for host, expected in cases:
            for eager in (True, False):
                src.from_numpy(host)
                dst.fill(float("nan"))
                workspace.fill(float("nan"))
                if eager:
                    ti.linalg.device_fft(src, dst, workspace, **options)
                    ti.sync()
                else:
                    graph.submit(bound).wait()
                np.testing.assert_array_equal(src.to_numpy(), host)
                result = dst.to_numpy()
                np.testing.assert_allclose(result, expected, rtol=tol, atol=tol, equal_nan=True)
                if options.get("transform") == "r2c":
                    rank = options.get("spatial_rank", 1)
                    boundaries = (0, -1) if workspace_shape[-2] % 2 == 0 else (0,)
                    for j in boundaries:
                        plane = result[..., j, 0] + 1j * result[..., j, 1]
                        partner = plane
                        for axis in range(1 - rank, 0):
                            partner = np.take(partner, -np.arange(plane.shape[axis]), axis=axis)
                        np.testing.assert_array_equal(plane, np.conj(partner))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_fft():
    rng = np.random.default_rng(67)
    for shape in ((2,), (8,), (9,), (1, 16), (2, 30), (3, 512)):
        n = shape[-1]
        work = (*shape, 2)
        x = rng.uniform(-1, 1, shape).astype(np.float32)
        z = x + 1j * rng.uniform(-1, 1, shape).astype(np.float32)
        # Supply an independent complex input to the inverse. A round trip
        # alone would miss paired errors in the sign or permutation.
        _run_cases([(_pair(z), _pair(np.fft.fft(z)))], work)
        _run_cases([(_pair(z), _pair(np.fft.ifft(z)))], work, direction="inverse", output_scale=1 / n)
        _run_cases([(x, _pair(np.fft.rfft(x) / n))], work, transform="r2c", output_scale=1 / n)
        half = _pair(np.fft.rfft(x) / n)
        _run_cases([(half, np.fft.irfft(half[..., 0] + 1j * half[..., 1], n=n) * n)], work, transform="c2r")


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_fft_endpoints():
    # Valid real DC/Nyquist values, complex interior bins and both zero signs.
    bins = np.array([[1, 0], [4, 3], [0, -2], [2, 0], [3, -0.0]], np.float32)
    half = np.stack([bins, 2 * bins])
    expected = np.fft.irfft(half[..., 0] + 1j * half[..., 1])
    cases = [(half, expected)]
    for endpoint in (0, -1):
        bad = half.copy()
        bad[0, endpoint, 1] = -1
        invalid = expected.copy()
        invalid[0] = np.nan
        cases.append((bad, invalid))
    cases.append((half, expected))
    _run_cases(cases, (2, 8, 2), transform="c2r", output_scale=1 / 8)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_device_fft_contract():
    src, dst, work = (_buf(8, 2) for _ in range(3))
    for fft in (ti.linalg.device_fft, ti.graph.GraphBuilder().device_fft):
        for args in ((src, src, work), (src, dst, src), (src, dst, dst)):
            with pytest.raises(ValueError, match="alias"):
                fft(*args)
        for shape in ((1, 2), (11, 2), (2, 4), (16,), (1, 1, 8, 2)):
            with pytest.raises(ValueError, match="workspace|at least|prime factors"):
                fft(src, dst, _buf(*shape))
        for left, right, kind in (
            (_buf(1, 8, 2), dst, "c2c"),
            (src, _buf(2, 4, 2), "c2c"),
            (_buf(8), _buf(4, 2), "r2c"),
            (_buf(8), _buf(8, 2), "r2c"),
            (_buf(5, 2), _buf(7), "c2r"),
            (_buf(5, 2), _buf(9), "c2r"),
            (_buf(9), _buf(5, 2), "r2c"),
            (_buf(2, 5), _buf(8), "c2r"),
        ):
            with pytest.raises(ValueError, match="shapes"):
                fft(left, right, work, transform=kind)
        for args in (
            (ti.ndarray(ti.f64, (8, 2)), dst, work),
            (src, np.zeros((8, 2)), work),
            (src, dst, ti.ndarray(ti.i32, (8, 2))),
        ):
            with pytest.raises(TypeError, match="f32"):
                fft(*args)
        for options in (
            dict(direction="reverse"),
            dict(transform="dct"),
            dict(transform="r2c", direction="inverse"),
            dict(transform="c2r", direction="forward"),
        ):
            with pytest.raises(ValueError, match="direction|transform"):
                fft(src, dst, work, **options)
        for scale in (np.inf, np.nan, 1e40, 1e-50, 1e-40):
            with pytest.raises(ValueError, match="output_scale"):
                fft(src, dst, work, output_scale=scale)
        for scale in (False, "1"):
            with pytest.raises(TypeError, match="output_scale"):
                fft(src, dst, work, output_scale=scale)

    plans = set()
    for shape, options in (
        ((8, 2), {}),
        ((8, 2), dict(direction="inverse")),
        ((8, 2), dict(output_scale=1 / 8)),
        ((1, 8, 2), {}),
        ((2, 8, 2), {}),
        ((16, 2), {}),
        ((8, 2), dict(transform="r2c")),
        ((8, 2), dict(transform="c2r")),
        ((9, 2), dict(transform="r2c")),
        ((9, 2), dict(transform="c2r")),
    ):
        kind = options.get("transform")
        a, b = (_buf(*shape) for _ in range(2))
        if kind == "r2c":
            a, b = _buf(shape[0]), _buf(5, 2)
        if kind == "c2r":
            a, b = _buf(5, 2), _buf(shape[0])
        with closing(ti.graph.GraphBuilder().device_fft(a, b, _buf(*shape), **options).compile()) as graph:
            plans.add(graph._spec.nodes[0].executable.graph_physical_plan_id)
    assert len(plans) == 10
    frozen = ti.graph.GraphBuilder().device_fft(src, dst, work).freeze()
    ti.reset()
    ti.init(arch=ti.cpu, offline_cache=False)
    with pytest.raises(RuntimeError, match="reset|runtime"):
        frozen.compile()
    with pytest.raises(RuntimeError, match="reset|runtime"):
        ti.linalg.device_fft(src, dst, work)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_fft_nd():
    rng = np.random.default_rng(108)
    for shape, rank in (
        ((4, 8), 2),
        ((2, 8, 4), 2),
        ((2, 4, 8), 3),
        ((2, 4, 8, 16), 3),
        ((2, 15, 21), 2),
        ((5, 6), 2),
        ((2, 2, 3, 7), 3),
    ):
        axes = tuple(range(-rank, 0))
        volume = int(np.prod(shape[-rank:]))
        work = (*shape, 2)
        x = rng.uniform(-0.5, 0.5, shape).astype(np.float32)
        z = x + 1j * rng.uniform(-0.5, 0.5, shape).astype(np.float32)
        _run_cases([(_pair(z), _pair(np.fft.fftn(z, axes=axes)))], work, spatial_rank=rank)
        _run_cases(
            [(_pair(z), _pair(np.fft.ifftn(z, axes=axes)))],
            work,
            spatial_rank=rank,
            direction="inverse",
            output_scale=1 / volume,
        )
        spectrum = _pair(np.fft.rfftn(x, axes=axes) / volume)
        _run_cases([(x, spectrum)], work, transform="r2c", spatial_rank=rank, output_scale=1 / volume)
        _run_cases([(spectrum, x)], work, transform="c2r", spatial_rank=rank)

        # Feed this backend's compact output directly to its inverse.
        src, bins, dst, scratch = _buf(*shape), _buf(*spectrum.shape), _buf(*shape), _buf(*work)
        builder = ti.graph.GraphBuilder()
        builder.device_fft(src, bins, scratch, transform="r2c", spatial_rank=rank)
        builder.device_fft(bins, dst, scratch, transform="c2r", spatial_rank=rank, output_scale=1 / volume)
        with closing(builder.compile()) as graph:
            bound = graph.bind({})
            for host in (x, -x):
                src.from_numpy(host)
                graph.submit(bound).wait()
                np.testing.assert_allclose(dst.to_numpy(), host, rtol=1e-5, atol=2e-6)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_fft_nd_boundary():
    # Both outer coordinates must be negated, independently of the batch.
    shape = (2, 4, 8, 4)
    half = np.zeros((2, 4, 8, 3, 2), np.float32)
    for j in (0, 2):
        half[:, 1, 3, j] = [1, 2]
        half[:, 3, 5, j] = [1, -2]
    half[:, 1, 3, 1] = [0.25, 1.5]
    half[1] *= 2

    def inverse(a):
        return np.fft.irfftn(a[..., 0] + 1j * a[..., 1], s=shape[1:], axes=(1, 2, 3))

    valid = inverse(half)
    rounded = half.copy()
    rounded[0, 1, 3, 0, 0] += 5e-6
    cases = [(half, valid), (rounded, inverse(rounded))]
    for pos, value in (
        ((1, 3, 0, 0), 1.01),
        ((3, 5, 2, 1), 2.0),
        ((2, 4, 2, 1), 1e-7),
        ((0, 0, 0, 1), 1),
        ((1, 3, 0, 0), np.inf),
        ((3, 5, 2, 1), np.nan),
    ):
        bad = half.copy()
        bad[(0, *pos)] = value
        expected = valid.copy()
        expected[0] = np.nan
        cases.append((bad, expected))
    cases.append((half, valid))
    _run_cases(cases, (*shape, 2), transform="c2r", spatial_rank=3, output_scale=1 / 128)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_device_fft_rank_contract():
    for fft in (ti.linalg.device_fft, ti.graph.GraphBuilder().device_fft):
        for rank in (0, 4, 1.0, True, None):
            with pytest.raises(ValueError, match="spatial_rank"):
                fft(_buf(4, 8, 2), _buf(4, 8, 2), _buf(4, 8, 2), spatial_rank=rank)
        for shape, rank in (((4, 8, 2), 3), ((1, 4, 8, 2), 3), ((2, 33, 8, 2), 2), ((2, 2, 4, 8, 2), 2)):
            with pytest.raises(ValueError, match="workspace|at least|prime factors"):
                fft(_buf(*shape), _buf(*shape), _buf(*shape), spatial_rank=rank)
        with pytest.raises(ValueError, match="shapes"):
            fft(_buf(4, 8), _buf(3, 8, 2), _buf(4, 8, 2), transform="r2c", spatial_rank=2)
        src = _buf(2, 4, 8, 2)
        with pytest.raises(ValueError, match="alias"):
            fft(src, _buf(*src.shape), src, spatial_rank=3)
    for shape, ranks in (((4, 8, 2), (1, 2)), ((2, 4, 8, 2), (2, 3))):
        identifiers = set()
        for rank in ranks:
            args = [_buf(*shape) for _ in range(3)]
            with closing(ti.graph.GraphBuilder().device_fft(*args, spatial_rank=rank).compile()) as graph:
                identifiers.add(graph._spec.nodes[0].executable.graph_physical_plan_id)
        assert len(identifiers) == 2


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_device_fft_odd_boundary():
    # The two half-spectra have identical shape. Only the even transform
    # treats the last pair as a self-conjugate Nyquist component.
    half = np.zeros((2, 5, 2), np.float32)
    half[0, -1, 1] = 1
    half[1, 0, 0] = 2
    for n in (8, 9):
        expected = np.fft.irfft(half[..., 0] + 1j * half[..., 1], n=n)
        if n == 8:
            expected[0] = np.nan
        _run_cases([(half, expected)], (2, n, 2), transform="c2r", output_scale=1 / n)

    # Odd outer extents still require pairing at zero. On the last
    # stored plane a single arbitrary complex value is legal.
    spectrum = np.zeros((2, 5, 4, 2), np.float32)
    spectrum[:, 1, 0] = [2, 1]
    spectrum[:, 4, 0] = [2, -1]
    spectrum[0, 1, 3] = [1, -3]
    x = np.fft.irfftn(spectrum[..., 0] + 1j * spectrum[..., 1], s=(5, 7), axes=(-2, -1))
    bad = spectrum.copy()
    bad[0, 4, 0, 1] = 0.0
    invalid = x.copy()
    invalid[0] = np.nan
    _run_cases(
        [(spectrum, x), (bad, invalid), (spectrum, x)],
        (2, 5, 7, 2),
        spatial_rank=2,
        transform="c2r",
        output_scale=1 / 35,
    )


def _require_double():
    if ti.cfg.arch == ti.vulkan:
        caps = ti.lang.impl.get_runtime().prog.get_device_caps()
        if not (caps.get("spirv_has_float64") and caps.get("spirv_has_int64")):
            pytest.skip("Vulkan f64 arrays need shaderFloat64 and shaderInt64")


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_device_fft_f64():
    _require_double()
    rng = np.random.default_rng(95)
    for shape, rank in (((8,), 1), ((2, 9), 1), ((5, 6), 2), ((2, 2, 3, 7), 3)):
        axes = tuple(range(-rank, 0))
        work = (*shape, 2)
        x = rng.uniform(-0.5, 0.5, shape)
        z = x + 1j * rng.uniform(-0.5, 0.5, shape)
        scale = 1 / int(np.prod(shape[-rank:]))
        _run_cases([(_pair(z, np.float64), _pair(np.fft.fftn(z, axes=axes), np.float64))], work, spatial_rank=rank)
        _run_cases(
            [(_pair(z, np.float64), _pair(np.fft.ifftn(z, axes=axes), np.float64))],
            work, spatial_rank=rank, direction="inverse", output_scale=scale,
        )
        half = _pair(np.fft.rfftn(x, axes=axes), np.float64)
        _run_cases([(x, half)], work, spatial_rank=rank, transform="r2c")
        _run_cases([(half, x)], work, spatial_rank=rank, transform="c2r", output_scale=scale)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_device_fft_f64_boundaries():
    _require_double()
    # Identical compact layout. Nyquist exists only for the even length.
    for n in (6, 7):
        half = np.zeros((2, 3, 4, 2), dtype=np.float64)
        half[:, 1, 0] = [1, -2]
        half[:, 2, 0] = [1, 2]
        half[0, 0, -1, 1] = -0.0 if n == 6 else 1.5
        half[1] *= 3
        valid = np.fft.irfftn(half[..., 0] + 1j * half[..., 1], s=(3, n), axes=(-2, -1))
        rounded = half.copy()
        rounded[0, 2, 0, 1] += 1.5e-12
        cases = [(half, valid), (rounded, valid)]
        for pos, value in (
            ((1, 0, 0), 1 + 2e-12),
            ((2, 0, 1), 2 + 3e-12),
            ((0, 0, 1), float.fromhex("0x1p-1074")),
            ((1, 0, 0), np.inf),
            ((2, 0, 1), np.nan),
            ((0, -1 if n == 6 else 0, 1), 2**-60),
        ):
            bad, expected = half.copy(), valid.copy()
            bad[(0, *pos)] = value
            expected[0] = np.nan
            cases.append((bad, expected))
        cases.append((half, valid))
        _run_cases(cases, (2, 3, n, 2), spatial_rank=2, transform="c2r", output_scale=1 / (3 * n))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_device_fft_f64_plans():
    _require_double()
    plans = set()
    for dtype, scale in ((ti.f32, 1), (ti.f64, 1), (ti.f64, 1 + 2**-33), (ti.f64, 2**-200), (ti.f64, 2**200)):
        src, dst, work = (ti.ndarray(dtype, (4, 2)) for _ in range(3))
        src.fill(0)
        src[0, 0] = 1
        dst.fill(42)
        work.fill(23)
        with closing(ti.graph.GraphBuilder().device_fft(src, dst, work, output_scale=scale).compile()) as graph:
            bound = graph.bind({})
            node = graph._spec.nodes[0].executable
            assert node.debug_info["dtype"] == str(dtype)
            plans.add(node.graph_physical_plan_id)
            assert np.all(dst.to_numpy() == 42) and np.all(work.to_numpy() == 23)
            graph.submit(bound).wait()
            np.testing.assert_array_equal(dst.to_numpy()[:, 0], float(scale))
    assert len(plans) == 5


@test_utils.test(arch=ti.cpu, default_fp=ti.f32, fast_math=False, offline_cache=False)
def test_device_fft_f64_contract():
    src, dst, work = (ti.ndarray(ti.f64, (4, 2)) for _ in range(3))
    other = _buf(4, 2)
    for buf in (src, dst, work, other):
        buf.fill(23)
    for fft in (ti.linalg.device_fft, ti.graph.GraphBuilder().device_fft):
        for args in ((src, dst, other), (src, other, work), (other, dst, work)):
            with pytest.raises(TypeError, match="same dtype"):
                fft(*args)
        for args in ((src, dst, src), (src, dst, dst), (src, src, work)):
            with pytest.raises(ValueError, match="alias"):
                fft(*args)
        for scale in (np.nan, np.inf, -np.inf, 2**1024, 2**-1023):
            with pytest.raises(ValueError, match="output_scale"):
                fft(src, dst, work, output_scale=scale)
        with pytest.raises(ValueError, match="shapes"):
            fft(src, dst, work, transform="r2c")
        # Simulate the metadata at the byte limit without a 2 GiB allocation.
        original = work.shape
        try:
            work.shape = (2**27, 2)
            with pytest.raises(ValueError, match="byte range"):
                fft(src, dst, work)
        finally:
            work.shape = original
    for buf in (src, dst, work, other):
        assert np.all(buf.to_numpy() == 23)
