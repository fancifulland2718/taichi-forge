import unittest
import numpy as np
from runtime_c import init
from g1 import forge, reference
from g1.inputs import make_case
from g1.tree import build


def validate_tree(testcase, tree, points):
    np.testing.assert_array_equal(tree.xyz, points[tree.orig_id])
    np.testing.assert_array_equal(np.sort(tree.orig_id), np.arange(len(points)))
    leaves = tree.leaves
    for i in range(1, 2*leaves):
        start, stop, minimum, axis = tree.meta[i]
        b = tree.bounds[i]
        testcase.assertLess(start, stop)
        np.testing.assert_array_equal(tree.xyz[start:stop].min(axis=0), b[:3])
        np.testing.assert_array_equal(tree.xyz[start:stop].max(axis=0), b[3:6])
        testcase.assertEqual(minimum, tree.orig_id[start:stop].min())
        if i < leaves:
            left, right = tree.meta[i*2:i*2+2]
            testcase.assertEqual((left[0], right[1], left[1]), (start, stop, right[0]))
            testcase.assertLessEqual(tree.xyz[left[0]:left[1], axis].max(), b[6])
            testcase.assertGreaterEqual(tree.xyz[right[0]:right[1], axis].min(), b[6])


class TestTree(unittest.TestCase):
    def test_variable_sizes(self):
        for n in (1, 2, 3, 63, 64, 65, 150, 513):
            pts = np.random.default_rng(n).uniform(size=(n, 3))
            for width in (1, 7, 16, 50):
                validate_tree(self, build(pts, width), pts)

    def test_reject_invalid(self):
        for points in (np.zeros((0, 3)), np.zeros((12, 3), dtype=np.float32),
                       np.zeros((12, 4)), np.full((12, 3), np.inf),
                       np.zeros((12, 3))[::2], np.full((12, 3), 1.e150)):
            with self.assertRaises(ValueError):
                build(points)


class TestForge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = init()

    def test_all_ties(self):
        points = np.ones((257, 3))
        qs = np.arange(90, dtype=np.float64).reshape(-1, 3)
        for k in (1, 16):
            target = reference.brute(points, qs, k)
            for value in (forge.scan(points, qs, k), forge.knn(points, qs, k, 7)):
                np.testing.assert_array_equal(value[0], target[0])
                np.testing.assert_array_equal(value[1], target[1])

    def test_faces(self):
        for n in (64, 127, 513):
            for family in ("regular", "hard"):
                p, qs = make_case(n, family, 43)
                qs = np.vstack([qs[:20], p[:20], np.zeros((1, 3))])
                for k in (1, 16):
                    d, idx = reference.brute(p, qs, k)
                    for width in (3, 23, 128):
                        out = forge.knn(p, qs, k, width)
                        np.testing.assert_allclose(out[0], d, rtol=1e-15)
                        np.testing.assert_array_equal(out[1], idx)

    def test_empty(self):
        p, qs = make_case(64, "hard", 17)
        self.assertEqual(forge.knn(p, qs[:0])[0].shape, (0, 16))
        for k in (0, 65, -1):
            with self.assertRaises(ValueError):
                forge.query(build(p), qs, k)

    def test_exact_similarity(self):
        # Dyadic transform and axis permutation preserve every squared tie.
        p, qs = make_case(257, "hard", 17)
        d, i = forge.knn(p, qs)
        for mult in (1/256, -64):
            for perm in ([0,1,2], [2,0,1]):
                def transform(a):
                    return np.ascontiguousarray(a[:, perm] * mult + [16., -4., 512.])
                e, j = forge.knn(transform(p), transform(qs))
                np.testing.assert_array_equal(j, i)
                np.testing.assert_allclose(e, d*abs(mult), rtol=1e-15)


if __name__ == "__main__":
    unittest.main()
