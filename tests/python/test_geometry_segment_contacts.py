import itertools
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest
import taichi_forge as ti


@pytest.fixture
def api(monkeypatch):
    # Load the example as a standalone script, including its sibling.
    folder = Path(ti.__file__).parent / "examples/features"
    monkeypatch.syspath_prepend(str(folder))
    return run_path(str(folder / "segment_contacts.py"))


def test_endpoint_difference_is_not_a_ray_parameter(api):
    cube = ti.geometry.SurfaceData.box([1, 1, 1])
    outer = cube.positions.copy()
    outer[:, 0] -= 1
    origin = np.flatnonzero((outer == [-2, -1, 1]).all(1))[0]
    t = np.vstack((cube.triangles, cube.triangles + 8))
    for e in (12, 25, 28, 48, 85):
        right = cube.positions.copy()
        right[:, 0] = np.where(right[:, 0] < 0, 2.0**-e, 1.0)
        p = np.vstack((outer, right))
        q = np.array([[z, 0.25, 0.125] for z in (-(2.0 ** (1 - e)), 2.0 ** (1 - e))], np.float32)
        if e >= 25:
            assert np.array_equal(*(q - p[origin]))
        for axes in itertools.permutations(range(3)):
            for faces in (t, t[::-1, ::-1]):
                result = api["segment_contacts"](p[:, axes], faces, [origin] * 2, q[:, axes])
                assert result.tolist() == [api["CLEAR"], api["BLOCKED"]]


def test_contacts_and_uncertain_rows(api):
    p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0.25, 0.25, -1]], np.float32)
    t = np.array([[0, 1, 2]], int)
    q = np.array([[0, 0, 0], [2.0, 0, 0], [0.25, 0.25, 0], [0.25, 0.25, 1], [-1, 0, 0], [1.5, 0, 0]], np.float32)
    rows = np.array([0, 3, 4, 4, 0, 0])
    assert api["segment_contacts"](p, t, rows, q).tolist() == [1, 1, 1, 2, 0, 1]
    with pytest.raises(ValueError, match="degenerate"):
        api["segment_contacts"](p, [[0, 1, 3]], rows, q)
    with pytest.raises(ValueError, match="index"):
        api["segment_contacts"](p, t, rows - 1, q)
    for bits in (1, 0x7F800000, 0x7FC00000):
        q.view(np.uint32)[0, 0] = bits
        with pytest.raises(ValueError, match="finite normal"):
            api["segment_contacts"](p, t, rows, q)


def test_batch_matches_exact_under_rotation_and_repacking(api):
    d = ti.geometry.SurfaceData.washer(0.75, 2, 0.25, segments=13)
    rng = np.random.default_rng(2941)
    rot = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    p = (d.positions @ rot).astype("f")
    sources = rng.integers(0, len(p), size=1105)
    q = rng.uniform(-2, 2, (len(sources), 3)).astype("f")
    q[: len(p)] = p
    truth = np.empty(len(q), np.int8)
    for i in np.unique(sources):
        mask = sources == i
        truth[mask] = api["visibility"](p, d.triangles, i, q[mask])
    storage = rng.permutation(len(p))
    physical = np.empty_like(p)
    physical[storage] = p
    perm = rng.permutation(len(sources))
    result = api["segment_contacts"](physical, storage[d.triangles[::-1]], storage[sources[perm]], q[perm])
    np.testing.assert_array_equal(result, truth[perm])


def test_filter_resolves_mixed_sign_cancellation(api):
    # The target is on the plane x+y+z=1 or one representable step
    # to either side. Endpoints and source are all stored separately.
    p = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0], [0, 0, 0]], "f")
    q = np.tile(np.array([0.25, 0.25, 0.5], "f"), (3, 1))
    q[0, 2] = np.nextafter(q[0, 2], np.float32(0))
    q[2, 2] = np.nextafter(q[2, 2], np.float32(1))
    assert api["segment_contacts"](p, [[0, 1, 2]], [3] * 3, q).tolist() == [0, 1, 2]
    # A binary64 sum can round a nonzero determinant to zero. This row
    # needs an exact test.
    a = np.array([[1.0, 1.0, 0.0]])
    b = np.array([[0.0, 1.0, 1.0]])
    c = np.array([[2.0**-80, 1.0, 1.0]])
    assert api["_sign"](a, b, c)[0] == api["_UNCERTAIN"]
