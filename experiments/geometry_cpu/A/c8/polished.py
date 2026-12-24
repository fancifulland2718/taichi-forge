"""Compensated half-extents and center rounding for the conditioned rod path."""
import taichi_forge as ti
from g2.forge import D3
from .aligned import Aligned,_support


@ti.func
def _adjacent(x,steps):
    y=x
    if ti.abs(x)>1e-240 and steps!=0:
        bits=ti.bit_cast(x,ti.u64)
        if steps>0:
            bits+=ti.cast(steps,ti.u64)
        else:
            bits-=ti.cast(-steps,ti.u64)
        y=ti.bit_cast(bits,ti.f64)
    return y


@ti.func
def _repair_position(anchor,c,u,v,w,mid):
    a,b,d=v.cross(w),w.cross(u),u.cross(v)
    residual=mid-_support(c,anchor,u,v,w)
    return c+(residual[0]*a+residual[1]*b+residual[2]*d)/a.dot(u)


@ti.func
def _margin(r):
    # Each projection is relative to a point of the cloud, so successful
    # compensated dots are bounded by the corresponding width. Include
    # an O(eps^2) allowance at the larger coordinate scale for their tails.
    return r+r*3.552713678800501e-15+1.262177448353619e-29*ti.max(r[0],r[1],r[2])


@ti.kernel
def _polish(x:ti.types.ndarray(dtype=D3,ndim=2),
            flags:ti.types.ndarray(dtype=ti.i32,ndim=1),
            boxes:ti.types.ndarray(dtype=D3,ndim=2),steps:ti.i32):
    for g in range(x.shape[0]):
        if flags[g]>0 and boxes[g,4][0]>=0.:
            u,v,w=boxes[g,1],boxes[g,2],boxes[g,3]
            anchor=x[g,0]
            low,high=D3([0.,0.,0.]),D3([0.,0.,0.])
            for i in range(1,x.shape[1]):
                p=_support(x[g,i],anchor,u,v,w)
                low,high=ti.min(low,p),ti.max(high,p)
            mid=(low+high)*.5
            c=boxes[g,0]
            for it in range(2):
                c=_repair_position(anchor,c,u,v,w,mid)
            z=_support(c,anchor,u,v,w)
            r=_margin(ti.max(high-z,z-low))
            best=r[0]*r[1]*r[2]
            center=c
            if ti.min(r[0],r[1],r[2])<1e-7*ti.max(r[0],r[1],r[2]):
                width=2*steps+1
                for index in range(width*width*width):
                    i=index%width-steps
                    j=(index//width)%width-steps
                    k=index//(width*width)-steps
                    t=D3([_adjacent(c[0],i),_adjacent(c[1],j),_adjacent(c[2],k)])
                    h=_support(t,anchor,u,v,w)
                    candidate=_margin(ti.max(high-h,h-low))
                    volume=candidate[0]*candidate[1]*candidate[2]
                    if volume<best:
                        best=volume
                        r=candidate
                        center=t
            boxes[g,0]=center
            boxes[g,4]=r


class Polished(Aligned):
    """Preserves the ordinary box format. Use compensated projections for thin rods."""
    def __init__(self,shape,threshold=1e-3,all_edges=False,steps=1):
        super().__init__(shape,threshold,all_edges)
        if not 0<=steps<=6:
            raise ValueError('unsupported rounding neighborhood')
        self.steps=int(steps)

    def launch(self,x):
        super().launch(x)
        _polish(x,self.flags,self.out,self.steps)
