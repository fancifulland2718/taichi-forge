"""Near-flat, genuinely planar, extreme and invalid G2 groups together."""
import numpy as np
from common import start
from g2.fused import FusedHull


def main():
    start()
    x=np.tile(np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[.25,.25,0.]]),(4,1,1))
    x[0,3,2]=2.**-64
    x[2,1,0]=np.finfo(np.float64).max
    x.view(np.uint64)[2,3,2]=1
    x[3,2,1]=np.nan
    engine=FusedHull(x.shape)
    faces,n=engine(x)
    assert n.tolist()==[4,-12,4,-33]
    assert engine.wide.tolist()==[2]
    print('counts or explicit statuses',n)
    print('near-planar tetrahedron',faces[0,:n[0]])


if __name__=='__main__':
    main()
