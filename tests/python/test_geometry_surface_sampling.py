"""Area sampling, fixed material coordinates and independent corner charts."""

from pathlib import Path
from runpy import run_path

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.geometry._material.triangle_binding import sample_surface
from tests import test_utils

example = run_path(str(Path(ti.__file__).parent / "examples/features/surface_sampling.py"))


def test_area_binding_and_transpose():
    data, u = example["surface"](), example["draws"]()
    binding = sample_surface(data, u)
    np.testing.assert_array_equal(np.bincount(binding.face), [16, 48])
    np.testing.assert_array_equal(binding.rows, data.triangles[binding.face])
    assert binding.covered.all() and not binding.candidates.any()
    assert (binding.weights >= 0).all()
    np.testing.assert_allclose(binding.weights.sum(1), 1, rtol=0, atol=3e-16)
    np.testing.assert_allclose((1 - binding.weights[:, 0]) ** 2, u[:, 1], rtol=0, atol=3e-16)
    np.testing.assert_allclose(binding.weights[:, 2], np.sqrt(u[:, 1]) * u[:, 2], rtol=0, atol=3e-16)

    layout = dict(rest=data.positions, triangles=data.triangles, points=binding.points)
    matrix = np.array([[2, 1, -1], [-1, 4, 2], [3, 0, 1]])
    values = data.positions @ matrix + [5, 1, -2]
    sampled = binding.gather(values, **layout)
    np.testing.assert_allclose(sampled, binding.points @ matrix + [5, 1, -2], rtol=1e-15, atol=2e-15)
    loads = np.random.default_rng(63).normal(size=sampled.shape)
    scattered = binding.transpose(loads, len(values), **layout)
    np.testing.assert_allclose(np.vdot(loads, sampled), np.vdot(scattered, values), rtol=0, atol=1e-13)

    # A new draw uses the new areas. The original rows move with their faces.
    moved = data.positions.copy()
    moved[2:] = [[0, 0, 3], [0, -1, 0]]
    fixed = binding.transport(moved - data.positions, **layout)
    np.testing.assert_allclose(fixed, binding.gather(moved, **layout), atol=1e-15)
    fresh = sample_surface(data, u, positions=moved)
    np.testing.assert_array_equal(np.bincount(fresh.face), [48, 16])
    np.testing.assert_array_equal(np.flatnonzero(binding.face != fresh.face), np.arange(16, 48))
    np.testing.assert_array_equal(fresh.rest, moved)
    moved.fill(0)
    assert fresh.rest[2, 2] == 3 and not fresh.weights.flags.writeable
    np.testing.assert_array_equal(sample_surface(data, example["draws"]()).points, binding.points)


def test_area_endpoints_and_degenerate_faces():
    data = example["surface"]()
    # Leading, internal and trailing zero areas must preserve source IDs.
    t = [[0, 0, 1], [0, 1, 2], [1, 1, 1], [1, 0, 3], [0, 1, 0]]
    soup = ti.geometry.SurfaceData(data.positions, t, data.uv, t, t)
    u = np.zeros((4, 3))
    u[:, 0] = [0, np.nextafter(0.25, 0), 0.25, np.nextafter(1.0, 0)]
    b = sample_surface(soup, u)
    np.testing.assert_array_equal(b.face, [1, 1, 3, 3])
    np.testing.assert_array_equal(b.points, data.positions[[0, 0, 1, 1]])
    assert sample_surface(data, np.empty((0, 3), "f")).points.shape == (0, 3)
    line = np.zeros_like(data.positions)
    line[:, 0] = np.arange(len(line))
    with pytest.raises(ValueError, match="positive total area"):
        sample_surface(data, u, positions=line)
    tiny = data.positions.copy()
    tiny[3, 1] = -(2.0**-60)
    with pytest.raises(ValueError, match="interval lost"):
        sample_surface(data, u, positions=tiny)
    for bad in ([-0.1, 0, 0], [0, 1, 0], [0, 0, np.nan], [0, np.inf, 0], [0, 0]):
        with pytest.raises(ValueError, match="uniform"):
            sample_surface(data, np.array([bad], "f"))
    with pytest.raises(ValueError, match="XYZ"):
        sample_surface(data, u, positions=data.positions[:-1])
    large = data.positions.astype(float) * 1e200
    with pytest.raises(ValueError, match="finite"):
        sample_surface(data, u, positions=large)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_surface_seam_and_live_positions():
    data = example["surface"]()
    b = sample_surface(data, example["draws"]())
    np.testing.assert_array_equal(b.face[[0, 16]], [0, 1])
    update = example["follow"](data, b)
    expected_uv = np.einsum("ij,ijk->ik", b.weights, data.uv[data.uv_indices[b.face]])
    moved = data.positions.copy()
    moved[:, 2] = [1, 2, -1, 4]
    for pose in (data.positions, moved, data.positions):
        xyz, uv = update(pose)
        expected = b.gather(pose, rest=data.positions, triangles=data.triangles, points=b.points)
        np.testing.assert_allclose(xyz, expected, atol=5e-7)
        np.testing.assert_allclose(uv, expected_uv, atol=2e-7)
        np.testing.assert_array_equal(xyz[0], xyz[16])
        np.testing.assert_array_equal(uv[[0, 16]], [[0.5, 0], [0.5, 1]])
