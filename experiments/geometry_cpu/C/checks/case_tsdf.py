from dataclasses import replace
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from runtime_c import init
from g10.inputs import make_case,Views
from g10 import reference,forge,cpp


def single(depth,weight,cap=5,mu=.25):
    frames = len(depth)
    d = np.asarray(depth,dtype=float).reshape(frames,1,-1)
    w = np.asarray(weight,dtype=np.int32).reshape(frames,1,-1)
    E = np.repeat(np.eye(3,4,dtype=float)[None,:,:],frames,axis=0)
    E[:,2,3] = 1.
    K = np.tile(np.array([1.,1.,0.,0.]),(frames,1))
    return Views(1,d,w,E,K,mu,cap)


class TestTSDF(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = init()

    def compare(self,v):
        expected = reference.volume(v)
        for out in [forge.run(v,m) for m in ("frame","fused","columns")]+[cpp.run(v,clip=w) for w in (False,True)]:
            np.testing.assert_array_equal(out[1],expected[1])
            np.testing.assert_allclose(out[0],expected[0],atol=1.e-12,rtol=0.)
        return expected

    def test_chronology(self):
        value,weight = self.compare(single([1.125,.9375],[3,4]))
        self.assertEqual(value.item(),.2)
        self.assertEqual(weight.item(),5)
        phi,w = self.compare(single([.9375,1.125],[4,3]))
        self.assertEqual(phi.item(),-.1)
        self.assertEqual(w.item(),5)
        # Cross the behind-surface band by one representable depth unit.
        phi,w = self.compare(single([.75,np.nextafter(.75,0.)],[2,2]))
        self.assertEqual(phi.item(),-1.)
        self.assertEqual(w.item(),2)

    def test_invalid(self):
        d = [np.nan,np.inf,-np.inf,-1.,0.,.03,2.6,1.]
        value,weight = self.compare(single(d,[1]*7+[0]))
        self.assertEqual(weight.item(),0)
        self.assertEqual(value.item(),1.)
        value,weight = self.compare(single([1.5,1.1],[1,2],cap=1))
        self.assertEqual(weight.item(),1)
        self.assertEqual(value.item(),1.)

    def test_pixel_rounding(self):
        v=single([[1.125,.9375]],[[3,4]])
        for cx,expected in ((-.5,.5),(.5,-.25),(1.5,1.)):
            v.intrinsic[0,2]=cx
            phi,_=self.compare(v)
            self.assertEqual(phi.item(),expected)

    def test_odd_volume_oblique(self):
        r=np.random.default_rng(149)
        n=19
        shape=(11,23,31)
        E=np.empty((shape[0],3,4),float)
        E[:,:,:3]=Rotation.random(shape[0],random_state=r).as_matrix()
        E[:,:,3]=r.uniform(-.6,.9,size=(len(E),3))
        K=np.tile([20.,24.,14.25,10.125],(len(E),1))
        d=r.uniform(.3,1.8,shape)
        w=r.integers(0,6,shape,dtype=np.int32)
        v=Views(n,d,w,E,K,3./n,27)
        self.compare(v)

    def test_reject(self):
        v=single([1.],[1])
        for invalid in (replace(v,cap=0),replace(v,n=0),replace(v,weight=-v.weight),
                        replace(v,depth=v.depth.astype(np.float32)),replace(v,mu=np.nan)):
            with self.assertRaises(ValueError):
                forge.run(invalid)

    def test_scene(self):
        for family in ("regular","hard"):
            s=make_case(32,family,89)
            result=self.compare(s.views)
            self.assertTrue(reference.assess(s,result)["valid"])


if __name__=="__main__":
    unittest.main()
