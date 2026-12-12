import numpy as np
from benchmarks.geometry_ray_boundary import adjacent, endpoint_families, exact


def test_stored_endpoints():
    for _, (tri, o, d) in endpoint_families(128):
        mask, t = exact(tri, o, d, (1, 1))
        assert mask.all()
        np.testing.assert_array_equal(t, 1)
        assert not exact(tri, adjacent(o, 1), d, (0, 1))[0].any()
        assert not exact(tri, adjacent(o, -1), d, (1, 2))[0].any()
