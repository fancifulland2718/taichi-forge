import unittest
from dataclasses import replace
import numpy as np
from runtools import start
from .forge import Heat
from .inputs import generate
from .reference import Direct
from .check import validate


class HeatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        start()

    def test_reference(self):
        for family in ('regular', 'hard'):
            m = generate(256, family, 43)
            self.assertTrue(validate(m)[0])

    def test_failure_explicit(self):
        m = generate()
        f = m.faces.copy()
        f[0, 0] = f[0, 1]
        with self.assertRaisesRegex(ValueError, 'degenerate'):
            Heat(m.vertices, f, m.source)
        with self.assertRaisesRegex(ValueError, 'isolated'):
            Heat(np.vstack([m.vertices, [1., 2., 3.]]), m.faces, len(m.vertices))
        with self.assertRaisesRegex(ValueError, 'invalid source'):
            Heat(m.vertices, m.faces, -1)
        with self.assertRaisesRegex(ArithmeticError, 'CG failed'):
            Heat(m.vertices, m.faces, m.source, max_steps=1).solve()

    def test_repeated_source(self):
        m = generate(256, 'hard', 43)
        obj = Heat(m.vertices, m.faces, m.source)
        ids = np.where(obj.keep)[0]
        for source in (2, 101, 110, 2):
            d, _ = obj.solve(source)
            r, _ = Direct(replace(m, source=ids[source])).solve()
            np.testing.assert_allclose(d, r, atol=1e-9, rtol=0)

    def test_similarity_permutation_winding(self):
        m = generate(256, 'hard', 89)
        d, _ = Heat(m.vertices, m.faces, m.source).solve()
        rng = np.random.default_rng(12345)
        p = rng.permutation(len(d))
        inv = np.argsort(p)
        f = inv[m.faces[::-1, ::-1]]
        for scale in (.01, 2., 100.):
            x = m.vertices[p, ::-1]*scale + [71., -15., 0.]
            d2, _ = Heat(x, f, inv[m.source]).solve()
            np.testing.assert_allclose(d2[inv]/scale, d, atol=2.e-9, rtol=0)

    def test_long_domain(self):
        # A very cold tail still within the representable range.
        def strip(n):
            v = np.indices((n, 8)).reshape(2, -1).T
            v = np.column_stack((v, np.zeros(len(v))))
            a = np.arange(n*8).reshape(n, 8)[:-1, :-1].ravel()
            f = np.vstack((np.column_stack((a,a+8,a+9)),
                           np.column_stack((a,a+9,a+1))))
            return v, f
        v, f = strip(640)
        obj = Heat(v, f, 4)
        d, u = obj.solve()
        self.assertGreater(obj.stats['heat']['rescales'], 0)
        self.assertLess(obj.stats['heat']['max_row_error'], 1.e-8)
        self.assertTrue(0. < u.min() < 1.e-220)
        self.assertLess(abs(d[-4]/639.-1.), .01)
        v, f = strip(1024)
        with self.assertRaisesRegex(ArithmeticError, 'dynamic range'):
            Heat(v, f, 4).solve()

    def test_remote_tail(self):
        m = generate(4096, 'regular', 43)
        oracle = Direct(m)
        ref, u = oracle.solve()
        naive, un = Heat(m.vertices, m.faces, m.source, tail_tol=0.).solve()
        d, _ = Heat(m.vertices, m.faces, m.source).solve()
        self.assertLess(oracle.residuals(naive, un)['heat_l2'], 1.e-11)
        self.assertGreater(np.max(np.abs(naive - ref)), 1.e-3)
        np.testing.assert_allclose(d, ref, atol=1.e-9, rtol=0)


if __name__ == '__main__':
    unittest.main()
