import unittest
import numpy as np
from c1.wide_ids import Names,solve
from c1.wide_native import native
from c1.wide_reference import reference,proof
from c1.wide_data import make


class NameTests(unittest.TestCase):
    def check(self,f):
        s=Names(f)
        a,m=solve(s,"direct")
        b,_=solve(s,"compress")
        c,d=native(s)
        q=reference(s)
        self.assertEqual(1,len({r.digest() for r in (a,b,c,q)}))
        self.assertEqual(m["max_walk"],d)
        proof(s,q)
        return a

    def test_full_range(self):
        f=np.uint64([[0,2**64-1,1],[1,2**64-1,2**63],[0,2,3],[2**63,1,4]])
        a=self.check(f)
        np.testing.assert_array_equal(a.labels,[0,0,1,0])

    def test_all_ones_is_valid(self):
        top=np.uint64(2**64-1)
        one=np.uint64([[top,0,1]])
        out=self.check(one)
        self.assertEqual(out.boundary,3)
        fan=np.tile(one,(113,1))
        fan[:,2]=np.arange(1,len(fan)+1,dtype=np.uint64)<<32
        out=self.check(fan)
        self.assertEqual(out.nonmanifold,1)
        self.assertEqual(out.max_fan,113)

    def test_narrow_false_merge(self):
        s,_,_=make(1024,"hard",43)
        a=self.check(s.f)
        b=reference(Names(s.f&np.uint64(0xffffffff)))
        self.assertLess(len(b.offsets),len(a.offsets))

    def test_invalid(self):
        for f in (np.uint64([[1,1,3]]),np.empty((0,3),np.uint64),np.int64([[0,1,2]])):
            for solve_fn in (solve,native,reference):
                with self.assertRaises(ValueError):
                    solve_fn(Names(f))
