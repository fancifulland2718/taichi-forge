import unittest
import numpy as np
from c1.data import make,Faces
from c1.forge import islands
from c1.reference import reference
from c1.validate import verify


class IslandTest(unittest.TestCase):
    def test_families(self):
        for family in ("regular","hard"):
            p=make(1024,family,17)
            r=islands(p.source)
            ev=verify(p,r,reference(p.source),islands(p.source,"sort"))
            self.assertTrue(ev["ok"],ev)

    def test_point_contact(self):
        p=Faces(np.array([[0,1,2],[0,3,4],[4,3,5],[1,2,0]],np.int32),6)
        for fn in (islands,reference):
            r=fn(p)
            np.testing.assert_array_equal(r.labels,[0,1,1,0])
            np.testing.assert_array_equal(r.offsets,[0,2,4])
            np.testing.assert_array_equal(r.members,[0,3,1,2])

    def test_degenerate_and_invalid(self):
        for tri in ([1,1,2],[1,0,5],[-1,0,3]):
            p=Faces(np.array([tri],np.int32),4)
            for fn in (islands,reference):
                with self.assertRaises(ValueError):
                    fn(p)

    def test_empty(self):
        p=Faces(np.empty((0,3),np.int32),0)
        for method in ("hash","sort"):
            r=islands(p,method)
            self.assertEqual(r.digest(),reference(p).digest())
            np.testing.assert_array_equal(r.offsets,[0])

    def test_all_share_one_edge(self):
        n=8192
        f=np.stack((np.zeros(n,np.int32),np.ones(n,np.int32),np.arange(2,n+2,dtype=np.int32)),axis=1)
        p=Faces(f,n+2)
        r=islands(p)
        self.assertEqual(r.max_fan,n)
        self.assertEqual(r.nonmanifold,1)
        self.assertEqual(r.boundary,2*n)
        self.assertEqual(r.digest(),reference(p).digest())

    def test_sparse_ids_and_permutation(self):
        p=make(1024,"hard",43)
        n=len(p.source.f)
        huge=Faces(p.source.f+np.int32(2**31-1-n),2**31-1)
        a=islands(p.source)
        self.assertEqual(a.digest(),islands(huge).digest())
        self.assertEqual(a.digest(),reference(huge).digest())
        order=np.random.default_rng(43).permutation(n)
        b=islands(Faces(p.source.f[order,::-1].copy(),p.source.nv))
        expected=a.labels[order]
        _,idx=np.unique(b.labels,return_index=True)
        np.testing.assert_array_equal(expected[idx][b.labels],expected)


if __name__ == "__main__":
    unittest.main()
