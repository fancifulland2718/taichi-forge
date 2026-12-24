import numpy as np
import pytest
import taichi_forge as ti

from tests import test_utils


def _oracle(xyz):
    keys = np.zeros(len(xyz), np.uint32)
    for bit in range(10):
        for axis in range(3):
            keys |= ((xyz[:, axis].astype(np.uint32) >> bit) & 1) << (3 * bit + axis)
    return keys


def test_morton30_numpy():
    xyz = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 1024, 1023]])
    np.testing.assert_array_equal(ti.geometry.morton30_numpy(xyz[::-1]), _oracle(xyz)[::-1])
    assert ti.geometry.morton30_numpy(xyz[:0]).shape == (0,)
    assert ti.geometry.morton30_numpy(xyz[0]) == 1
    for bad in (xyz[:, :2], xyz.astype(float), 0):
        with pytest.raises(ValueError):
            ti.geometry.morton30_numpy(bad)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan])
def test_morton30_device():
    @ti.kernel
    def encode(x: ti.types.ndarray(ti.i32, 2), keys: ti.types.ndarray(ti.u32, 1)):
        for i in range(keys.shape[0]):
            keys[i] = ti.geometry.morton30(ti.Vector([x[i, 0], x[i, 1], x[i, 2]]))

    i = np.arange(1024, dtype=np.int32)
    xyz = np.stack([i, 1023 - i, (i * 379) % 1024], axis=1)
    xyz = np.concatenate((xyz, xyz + 1024, -xyz))
    keys = np.empty(len(xyz), np.uint32)
    encode(xyz, keys)
    np.testing.assert_array_equal(keys, _oracle(xyz))
    np.testing.assert_array_equal(keys, ti.geometry.morton30_numpy(xyz))


def test_morton_numpy_strides_and_integer_widths():
    rng = np.random.default_rng(136)
    for dtype in (np.uint8, np.int16, np.int32, np.uint64):
        info = np.iinfo(dtype)
        data = rng.integers(info.min, info.max, size=(23, 3, 89), dtype=dtype)
        triples = data[::-1, :, ::2].transpose(0, 2, 1)
        expected = _oracle(triples.reshape(-1, 3)).reshape(triples.shape[:-1])
        keys = ti.geometry.morton30_numpy(triples)
        assert keys.dtype == np.uint32
        np.testing.assert_array_equal(keys, expected)


def test_host_triangle_order_retains_wide_centers():
    from taichi_forge.geometry._index.bvh import _morton_order, _triangle_centers

    rng = np.random.default_rng(15)
    x = rng.normal(size=(513, 3)).astype("f")
    # Widen before adding. f32 addition loses the unit term.
    x[:3, 0] = [2**25, 1, -(2**25)]
    ids = rng.integers(len(x), size=(4097, 3), dtype="i")
    ids[:2] = [0, 1, 2]
    centers = x[ids].mean(axis=1, dtype=np.float64)
    np.testing.assert_array_equal(_triangle_centers(x, ids), centers)
    for data in (centers, centers.astype("f"), np.zeros_like(centers)):
        low = data.min(axis=0)
        span = (data.max(axis=0) - low).max()
        coords = ((data - low) * (1023 / (span or 1))).astype(np.uint32)
        order = np.argsort(_oracle(coords), kind="stable")
        np.testing.assert_array_equal(_morton_order(data), order)
