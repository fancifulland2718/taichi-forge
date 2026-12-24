import numpy as np
from taichi_forge.geometry._terrain.heightfield import Heightfield
from taichi_forge.geometry._terrain.heightfield_segment import segments
from taichi_forge.geometry._terrain.heightfield_segment_screen import screen

from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


@test_utils.test(arch=ARCHS, fast_math=False)
def test_screen_must_rule_out_crossing_even_after_a_hit():
    x = np.linspace(-1, 1, 17, dtype="f")
    f = Heightfield(
        np.tile(np.maximum(0, 0.125 - abs(x - 0.25)), (17, 1)), (-1, 1), (-1, 1)
    )
    q = np.array(
        [
            [-0.5, 0, z, 0.5, 0, z, 5 / 64]
            for z in (0.1875, 0.0625, 0.25, 0.20703125, 0.203125)
        ],
        "f",
    )
    r = screen(f, q).check()
    np.testing.assert_array_equal(r.raw, [1, -1, 0, 0, -1])
    np.testing.assert_array_equal(r.state, [1, -1, 0, 0, 1])
    np.testing.assert_array_equal(r.reviewed_ids, [1, 4])
    np.testing.assert_array_equal(screen(f, q, 0.01).check().state, [1, -1, 0, 1, 1])
    short = screen(f, q, cell_budget=1, review_budget=1).check()
    np.testing.assert_array_equal(short.state, [1, -1, -1, -1, -1])
    assert (short.raw == -1).all()


@test_utils.test(arch=ARCHS, fast_math=False)
def test_twisted_batch_and_reverse():
    rng = np.random.default_rng(481)
    h = rng.uniform(-0.11, 0.11, (4, 5)).astype("f")
    f = Heightfield(h, (-1, 1), (-0.5, 0.5))
    q = rng.uniform(
        [-0.95, -0.48, 0.08, -0.95, -0.48, 0.08, 0.02],
        [0.95, 0.48, 0.24, 0.95, 0.48, 0.24, 0.2],
        (24, 7),
    ).astype("f")
    q[0, 3:6] = q[0, :3]
    q[1, 3] = 1.1
    q[2, 2] = -0.25
    for rows in (q, q[::-1][:, [3, 4, 5, 0, 1, 2, 6]]):
        ref = segments(f, rows, tolerance=1.0e-10).check()
        for margin in (0.0, 0.01):
            truth = np.array(
                [-1 if r.active(margin) is None else int(r.active(margin)) for r in ref]
            )
            result = screen(f, rows, margin).check()
            np.testing.assert_array_equal(result.state, truth)
            assert np.all((result.raw < 0) | (result.raw == truth))
            assert np.any(result.raw >= 0)
