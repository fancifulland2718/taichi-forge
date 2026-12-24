import unittest
import numpy as np
from runtime_c import init
from g1 import native, reference
from g1.inputs import make_case
from checks.case_knn import validate_tree


class TestNative(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = init()

    def test_adversarial_partition(self):
        for n in (1,2,3,17,64,127,513):
            p = np.arange(n*3,dtype=np.float64).reshape(-1,3)
            r = np.random.default_rng(n)
            for points in (p, p[::-1].copy(), np.zeros_like(p), r.uniform(size=(n,3)), r.integers(-2,3,(n,3)).astype(float)):
                for limit in (0,48):
                    tree = native.build(points,leaf=3,limit=limit)
                    self.assertEqual(bool(tree.meta[0,0]),n>3 and limit==0)
                    validate_tree(self,tree,points)

    def test_query(self):
        for n in (64,127,513,1024):
            for family in ("regular","hard"):
                p,q = make_case(n,family,17)
                q = q[:45]
                expected = reference.brute(p,q,16)
                for width in (1,7,16,32):
                    out = native.knn(p,q,16,width)
                    np.testing.assert_array_equal(out[1],expected[1])
                    np.testing.assert_allclose(out[0],expected[0],rtol=1e-15)
