import unittest
from dataclasses import replace
import numpy as np
from runtools import start
from .inputs import generate
from .forge import Sampler
from .native import NativeSampler
from .reference import NumpySampler
from .check import compare, validate


class SamplingTests(unittest.TestCase):
    def test_guided_control_preserves_draws(self):
        from c5.guided import Guided
        data = generate(1024, "hard")
        out = Sampler(data, "adaptive").solve()
        ref = Guided(data).solve()
        np.testing.assert_array_equal(out.face, ref.face)
        np.testing.assert_array_equal(out.mask, ref.mask)

    @classmethod
    def setUpClass(cls):
        start()

    def test_known_stream(self):
        for fam in ('regular', 'hard'):
            self.assertTrue(validate(generate(1024, fam, 43))[0])

    def test_ties_plateaus_and_zero_faces(self):
        base = generate()
        v = np.array([[0., 0., 0.], [4., 0., 0.], [0., 4., 0.]])
        f = np.array([[0, 1, 1], [0, 1, 2], [0, 2, 2], [0, 1, 2], [1, 1, 2]], np.int32)
        x = np.array([0., .5, 1., 2., 2., 3.])
        a = np.array([0., .25, .5, .1, .51, np.nextafter(1., 0.)])
        u = np.column_stack((a, (x/4.)**2, np.zeros(len(x))))
        m = replace(base, vertices=v, faces=f, uniforms=u, radius=1.)
        for sampler in (Sampler(m, 'hash'), Sampler(m), NativeSampler(m), NumpySampler(m)):
            d = sampler.solve()
            np.testing.assert_array_equal(d.mask, [1, 0, 1, 1, 0, 1])
            np.testing.assert_array_equal(d.face, [1, 1, 3, 1, 3, 3])

    def test_grid_limit(self):
        m = generate(1024, 'hard', 89)
        obj = Sampler(m, dense_limit=0)
        self.assertEqual(obj.route, 'sparse-limit')
        self.assertTrue(compare(obj.solve(), NumpySampler(m).solve())[0])

    def test_similarity(self):
        m = generate(1024, 'hard', 149)
        a = Sampler(m).solve()
        shift = np.array([-17., 2., 6.])
        scale = .125
        p = m.vertices[:, ::-1]*scale + shift
        b = Sampler(replace(m, vertices=p, radius=m.radius*scale)).solve()
        np.testing.assert_array_equal(a.mask, b.mask)
        np.testing.assert_array_equal(a.face, b.face)
        np.testing.assert_allclose(a.points, ((b.points-shift)/scale)[:, ::-1],
                                   atol=1.e-11, rtol=0.)

    def test_invalid(self):
        m = generate()
        for bad in (dict(uniforms=np.ones((1,3))), dict(radius=0.),
                    dict(vertices=np.zeros_like(m.vertices)), dict(faces=-m.faces)):
            with self.assertRaises(ValueError):
                Sampler(replace(m, **bad))


if __name__ == '__main__':
    unittest.main()
