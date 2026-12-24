import unittest
from pathlib import Path
import numpy as np
from c1.data import Faces,make
from c1.reference import reference
from c1.packed import packed
from c1.native import native


class PackedTest(unittest.TestCase):
    def comparable(self,p):
        r=reference(p).digest()
        for method in ("ordered","compact","endpoint","counting"):
            self.assertEqual(packed(p,method).digest(),r,method)
        if (Path(__file__).resolve().parents[1]/"build"/"island.so").exists():
            self.assertEqual(native(p).digest(),r)

    def test_many_isolated_and_empty(self):
        for n in (0,1,10,1024):
            self.comparable(Faces(np.arange(3*n,dtype=np.int32).reshape(n,3),3*n))

    def test_overflow_fans(self):
        # All three edges overfull; payload overflow states reach their bound.
        for repeats in (3,4,55,1024):
            n=64
            f=np.repeat(np.arange(n*3,dtype=np.int32).reshape(n,3),repeats,axis=0)
            self.comparable(Faces(f,n*3))

    def test_unstructured(self):
        rng=np.random.default_rng(89)
        for n in [9,12,19,101,500,960,1021,1023,1024,1025]:
            nv=max(6,n//5)
            f=rng.integers(nv,size=(n,3),dtype=np.int32)
            ok=(f[:,0]!=f[:,1])&(f[:,1]!=f[:,2])&(f[:,0]!=f[:,2])
            self.comparable(Faces(f[ok],nv))

    def test_large_sparse_rejected(self):
        s=make(1024).source
        s.nv=2**31-1
        for method in ("ordered","compact","endpoint","counting"):
            with self.assertRaises(ValueError):
                packed(s,method)


if __name__=="__main__":
    unittest.main()
