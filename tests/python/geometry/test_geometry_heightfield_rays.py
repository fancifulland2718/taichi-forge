import numpy as np
import pytest
from taichi_forge.geometry._terrain.heightfield import Heightfield
from taichi_forge.geometry._terrain.heightfield_rays import CROSS, LIMIT, RANGE, UNCERTAIN, first

from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


@test_utils.test(arch=ARCHS, fast_math=False)
def test_two_roots_touch_and_empty():
    field = Heightfield(np.array([[2, -4], [-1, 2]], "f"), (0, 1), (0, 1))
    dz = 2**-54
    z = [0, dz, -dz, -0.25, -0.25, -dz]
    q = np.array([[0, 1, h, 1, -1, 0, 0, 1] for h in z], "f")
    q[4:, :2] = [1, 0]
    q[4:, 3:5] = [-1, 1]
    assert np.all(q[:3, 2].astype(float) + 1 == 1)
    out = first(field, q).check()
    assert list(out["kind"]) == ["touch", "miss", "cross", "cross", "cross", "cross"]
    np.testing.assert_allclose(
        out["t"],
        [1 / 3, np.inf, (1 - 2**-27) / 3, 1 / 6, 1 / 2, 1 - (1 + 2**-27) / 3],
        atol=1e-15,
        rtol=0,
    )
    np.testing.assert_array_equal(
        out["raw"], [UNCERTAIN] * 3 + [CROSS, CROSS, UNCERTAIN]
    )
    np.testing.assert_array_equal(out["reviewed"], [0, 1, 2, 5])
    partial = first(field, q, review=1).check()
    assert list(partial["kind"]) == [
        "touch",
        "unknown",
        "unknown",
        "cross",
        "cross",
        "unknown",
    ]
    assert np.isnan(partial["point"][1:3]).all()
    assert first(field, q, host_budget=0).check()["kind"][0] == "unknown"


@test_utils.test(arch=ARCHS, fast_math=False)
def test_knot_ownership_sides_and_budgets():
    h = np.array([[0, 1, 0], [1, 2, 1], [0, 1, 0]], "f")
    field = Heightfield(h, (-1, 1), (-1, 1))
    q = np.array(
        [
            [-1, -1, 2, 1, 1, 0, 0, 2],  # four distinct incident normals
            [1, 1, 2, -1, -1, 0, 0, 2],
            [0, -0.5, 0, 0, 0, 3, 0, 1],
            [-1, -1, 0, 1, 0, 1, 0, 1],
            [-0.5, -0.5, 0, 0, 0, 1, 1, 1],
            [-0.5, -0.5, 0, 0, 0, 1, 0, 1],
            [-0.5, -0.5, 0, 0, 0, -2, -1, 0],
            [-2, -0.5, 5, 2, 0, 0, 0, 2],
            [-2, -0.5, 5, 0, 0, 1, 0, 1],
            [-0.5, -0.5, 2**-80, 0, 0, 2, 0, 1],
        ],
        "f",
    )
    batch = first(field, q)
    out = batch.check()
    assert list(out["kind"]) == [
        "boundary",
        "boundary",
        "cross",
        "level",
        "endpoint",
        "boundary",
        "cross",
        "miss",
        "miss",
        "cross",
    ]
    np.testing.assert_array_equal(out["start_side"], [1, 1, -1, 0, 0, -1, 1, 1, 0, -1])
    np.testing.assert_array_equal(out["cell"][:3], [[0, 0], [1, 1], [0, 1]])
    np.testing.assert_allclose(
        out["t"], [1, 1, 0.5, 0, 1, 1, -0.5, np.inf, np.inf, 0.5]
    )
    assert out["raw"][-1] == RANGE
    assert np.isnan(out["normal"][:3]).all()
    for k, n in enumerate([4, 4, 2]):
        assert len(out["incident"][k]) == n
        for (j, i), normal in out["incident"][k].items():
            np.testing.assert_allclose(
                normal, np.array([2 * i - 1, 2 * j - 1, 1]) / np.sqrt(3)
            )
    assert out["raw"][7] != LIMIT and out["visits"][7] == 2
    limited = first(field, q[7:8], budget=1, review=0).check()
    assert limited["raw"][0] == LIMIT and limited["kind"][0] == "unknown"
    assert first(field, q[7:8], budget=1).check()["kind"][0] == "miss"
    for bad in (np.zeros((1, 8), "f"), q[:1, ::-1].copy()):
        bad[0, 6:] = [0, 1] if not bad.any() else [1, 0]
        with pytest.raises(ValueError):
            first(field, bad)
    # A short clipped chord still spans enough *physical* distance to
    # separate the two signs, despite almost no change in local uv.
    short = np.array([[-0.5, -0.5, 2, 0, 0, -1, 1 - 2**-23, 1 + 2**-23]], "f")
    narrow = first(field, short, review=0).check()
    assert narrow["raw"][0] == CROSS and narrow["t"][0] == 1
    newer = field.replace(h, (-1, 1), (-1, 1), base=4)
    with pytest.raises(ValueError, match="stale"):
        batch.check()
    with pytest.raises(ValueError, match="stale"):
        first(field, q)
    assert first(newer, q[:1]).check()["kind"][0] == "miss"


@test_utils.test(arch=ARCHS, fast_math=False)
def test_ordered_clipped_chords():
    rng = np.random.default_rng(5491)
    field = Heightfield(
        rng.uniform(-1, 1, (7, 11)).astype("f"), (-0.91, 2.2), (-1.4, 0.56)
    )
    q = rng.uniform(-2, 2, (96, 8)).astype("f")
    q[:, 6:] = [-1, 3]
    q[::2, 4] = 0
    q[::3, 3] = 0
    perm = rng.permutation(len(q))
    out = first(field, q[perm], review=0).check()
    strict = first(field, q, verify_all=True).check()
    assert not len(out["reviewed"])
    assert (out["kind"] == "cross").sum() > 8
    for name in ("cell", "kind", "start_side"):
        np.testing.assert_array_equal(out[name], strict[name][perm])
    for name in ("weights", "point", "normal", "t"):
        np.testing.assert_allclose(out[name], strict[name][perm], rtol=0, atol=1e-10)
