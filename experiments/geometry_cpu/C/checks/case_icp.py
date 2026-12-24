import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from runtime_c import init
from g7.inputs import make_case
from g7.reference import angle,fit
from g7.solver import solve,statistics
from g7.validation import check_rank,assess,differential,probe_match


class TestICP(unittest.TestCase):
    def test_invalid_target_precedes_source_degeneracy(self):
        from checked_icp import solve_checked
        with self.assertRaises(ValueError):
            solve_checked(np.zeros((4, 3)), np.zeros((3, 2)))

    @classmethod
    def setUpClass(cls):
        cls.env = init()

    def test_reference(self):
        for f in ("regular","hard"):
            scan = make_case(512,f,43)
            a = solve(scan.source,scan.target)
            b = solve(scan.source,scan.target,engine="scipy")
            c = solve(scan.source,scan.target,engine="scan")
            self.assertTrue(assess(scan,a)["valid"])
            self.assertTrue(differential(a,b)["valid"])
            self.assertTrue(differential(a,c)["valid"])
            self.assertTrue(probe_match(scan,a,43)["valid"])

    def test_rank(self):
        self.assertTrue(check_rank(make_case(512,"hard",17))["valid"])

    def test_planar(self):
        x = np.random.default_rng(43).uniform(-1.,1.,(513,3))
        x[:,2] = 0.
        R = Rotation.from_rotvec([.012,.01,.007]).as_matrix()
        t = np.array([.003,.002,.005])
        y = x@R.T+t
        result = solve(x,y)
        self.assertEqual(result.reason,"converged")
        self.assertLess(angle(result.rotation.T@R),1.e-12)
        np.testing.assert_allclose(result.translation,t,atol=1.e-12)

    def test_fixed_limit(self):
        scan = make_case(512,"regular",89)
        pose = solve(scan.source,scan.target,limit=1)
        self.assertEqual(pose.reason,"iteration_limit")

    def test_reflection_guard(self):
        x = np.random.default_rng(17).normal(size=(517,3))
        y = x*np.array([-1.,1.,1.])
        data = np.r_[len(x),0.,x.sum(axis=0),y.sum(axis=0),(x.T@y).ravel()]
        (R,t),count,_ = statistics(data[None,:])
        self.assertEqual(count,len(x))
        self.assertAlmostEqual(np.linalg.det(R),1.)
        R0,t0 = fit(x,y)
        np.testing.assert_allclose(R,R0,atol=1.e-13)
        np.testing.assert_allclose(t,t0,atol=1.e-13)

    def test_similarity(self):
        scan = make_case(512,"regular",17)
        x,y = scan.source,scan.target
        expected = solve(x,y)
        placement = expected.apply(x)
        P = Rotation.from_rotvec([.2,-.6,.1]).as_matrix()
        r = np.random.default_rng(43)
        for scale in (1./1024.,256.):
            shift = scale*np.array([1.e6,-1.e6,2.e6])
            transform = lambda v: scale*v@P.T+shift
            a,b = transform(x),transform(y)
            pose = solve(a[r.permutation(len(a))],b[r.permutation(len(b))])
            self.assertEqual(pose.reason,"converged")
            # Translation vectors are frame dependent; compare action on points.
            diff = np.linalg.norm(pose.apply(a)-transform(placement),axis=1)/scale
            self.assertLess(diff.max(),5.e-9)


if __name__=="__main__":
    unittest.main()
