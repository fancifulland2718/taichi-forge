"""Sign-only dominance filter for the exact wide-exponent branch."""
import taichi_forge as ti
from .scaled import _decode
from .total import _orient


@ti.func
def _encode_orders(x:ti.template(),order:ti.template(),g,r):
    for i in range(x.shape[1]):
        for k in range(3):
            p=x[g,i][k]
            _,top=_decode(p)
            h=0
            if top!=-2000:
                h=top+52
                if (ti.bit_cast(p,ti.u64)>>63)!=ti.u64(0):
                    h=-h
            order[r,i,k]=h


@ti.func
def _positive(d:ti.template(),bins:ti.template(),order:ti.template(),r,ids,p):
    # Integerized nonzero components have absolute value in
    # [2**(abs(h)-1), 2**abs(h)). For a triple with score s the
    # corresponding interval is [2**(s-3), 2**s). There are at most
    # 23 opposite-sign terms, hence an eight-bit lead is sufficient.
    # Input signs preclude assuming only 12 terms of either sign.
    indices=ti.Vector([ids[0],ids[1],ids[2],p])
    pos,neg=-100,-100
    for term in range(24):
        skip=term//6
        axis,rev=(term//2)%3,term%2
        a=order[r,indices[(skip+1)%4],axis]
        b=order[r,indices[(skip+2)%4],(axis+1+rev)%3]
        c=order[r,indices[(skip+3)%4],(axis+2-rev)%3]
        if a!=0 and b!=0 and c!=0:
            s=ti.abs(a)+ti.abs(b)+ti.abs(c)
            flip=((skip+rev)%2)!=0
            if ((a^b^c)<0)!=flip:
                neg=ti.max(neg,s)
            else:
                pos=ti.max(pos,s)
    positive=pos>=neg+8
    exact=0
    if pos>-100 and ti.abs(pos-neg)<8:
        exact=1
        positive=_orient(d,bins,r,ids,p)>0
    return positive,exact
