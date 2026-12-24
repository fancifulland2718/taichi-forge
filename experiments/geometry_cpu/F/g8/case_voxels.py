import unittest
from dataclasses import replace
import numpy as np
from runtools import start
from .inputs import Cloud, generate
from .reference import Sorting, exact_keys
from .forge import Voxelizer
from .native import Native
from .check import compare, validate


class VoxelTests(unittest.TestCase):
    def test_large_origin_preserves_candidate_ids(self):
        from anchored import sample
        from anchored_check import fixture
        world, local, step = fixture(52, "flat", 17, n=1024)
        a = sample(world).downsample(step)
        b = sample(local).downsample(step)
        np.testing.assert_array_equal(a.local.keys, b.local.keys)
        np.testing.assert_array_equal(a.local.inverse, b.local.inverse)
        np.testing.assert_array_equal(a.source_ids, b.source_ids)
        ids = np.concatenate([a.candidate_members(k) for k in range(len(a.local.keys))])
        np.testing.assert_array_equal(np.sort(ids), a.source_ids)
        self.assertGreater(len(a.local.keys), 6)

    @classmethod
    def setUpClass(cls):
        start()

    def test_oracle(self):
        for fam in ('regular','hard'):
            self.assertTrue(validate(generate(4096,fam,17))[0])

    def test_subnormal_and_signed_zero(self):
        f = np.array([0,1,2,2**52-1,2**52,2**52+1],dtype=np.uint64)
        bits = np.r_[f, f | np.uint64(1<<63)]
        x = np.tile(bits[:,None],(1,3)).view('f8')
        for o in [np.zeros(3), np.array([-1.,0.,1.]),
                  np.array([1,2**63+1,0],np.uint64).view('f8')]:
            m = Cloud('subnormal',x,o,np.ones(3))
            target,_ = exact_keys(m)
            for algo in (Native,Voxelizer):
                np.testing.assert_array_equal(algo(m).coords,target)

    def test_negative_cells_and_duplicates(self):
        x = np.array([-1.25,-.5,0.,0.,-.5,.75,1.])
        m = Cloud('boundaries',np.column_stack((x,x,x)),np.zeros(3),np.ones(3))
        d = Voxelizer(m).solve()
        np.testing.assert_array_equal(d.keys[:,0],[-2,-1,0,1])
        np.testing.assert_array_equal(d.inverse,[0,1,2,2,1,2,3])
        np.testing.assert_array_equal(d.members,[0,1,4,2,3,5,6])
        np.testing.assert_array_equal(d.offsets,[0,1,3,6,7])

    def test_dynamic_scales(self):
        m = generate(4096,'hard',233)
        for factor in (2.**-300,2.**300):
            shifted = replace(m,points=m.points*factor,origin=m.origin*factor,step=m.step*factor)
            ref = Sorting(shifted)
            obj = Voxelizer(shifted)
            self.assertTrue(compare(obj,obj.solve(),ref.coords,ref.solve(),shifted.step)[0])

    def test_permutation_and_similarity(self):
        rng = np.random.default_rng(1986)
        p = rng.integers(-96,96,(5000,3)).astype(float)/64.
        a = Cloud('A',p,np.zeros(3),np.full(3,.25))
        order = rng.permutation(len(p))
        shift = np.array([32.,-8.,1024.])
        b = Cloud('B',p[order]*8.+shift,shift,np.full(3,2.))
        x,y = Voxelizer(a).solve(),Voxelizer(b).solve()
        np.testing.assert_array_equal(x.keys[x.inverse[order]], y.keys[y.inverse])
        np.testing.assert_allclose(x.centroids[x.inverse[order]],
                                   (y.centroids[y.inverse]-shift)/8.,atol=1.e-12,rtol=0.)

    def test_reject(self):
        m = generate()
        for kw in (dict(points=np.array([[np.nan,0.,1.]])),
                   dict(step=np.zeros(3)),dict(step=np.ones(3)*1.e-30),
                   dict(origin=np.array([np.inf,0.,0.]))):
            with self.assertRaises(ValueError):
                Voxelizer(replace(m,**kw))


if __name__ == '__main__':
    unittest.main()
