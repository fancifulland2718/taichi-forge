"""Exact common power-of-two normalization, including subnormal input bits.

No float operation precedes the shift. Supported clouds use at most 240
binary exponents between nonzero components. All normalized components
then lie on a 2^-292 grid. Nonzero triple products, including expansion
limbs, remain on a 2^-876 grid even under flush-to-zero arithmetic.
"""
import numpy as np
import taichi_forge as ti
from .forge import Hull,D3

MAX_SPAN=240
RANGE_ERROR=-32
NONFINITE=-33


@ti.func
def _decode(v):
    word=ti.bit_cast(v,ti.u64)
    top=ti.cast(word>>52,ti.i32)&2047
    sign=word& (ti.u64(1)<<63)
    bits=word&((ti.u64(1)<<52)-ti.u64(1))
    if top==0:
        if bits!=ti.u64(0):
            high=ti.cast(bits>>32,ti.u32)
            shift=0
            if high!=ti.u32(0):
                shift=ti.cast(ti.math.clz(high),ti.i32)-11
            else:
                shift=ti.cast(ti.math.clz(ti.cast(bits,ti.u32)),ti.i32)+21
            bits=(bits<<shift)&((ti.u64(1)<<52)-ti.u64(1))
            top=1-shift
        else:
            top=-2000
    return sign|bits,top


@ti.kernel
def _normalize(points:ti.types.ndarray(dtype=D3,ndim=2),
               normalized:ti.types.ndarray(dtype=D3,ndim=2),
               exponents:ti.types.ndarray(dtype=ti.i32,ndim=1),
               status:ti.types.ndarray(dtype=ti.i32,ndim=1)):
    for g in range(points.shape[0]):
        high,low=-2000,2047
        for i in range(points.shape[1]):
            for j in ti.static(range(3)):
                _,e=_decode(points[g,i][j])
                if e!=-2000:
                    high=ti.max(high,e)
                    low=ti.min(low,e)
        if high==-2000:
            high=1023
        err=0
        if high==2047:
            err=NONFINITE
        elif high-low>MAX_SPAN:
            err=RANGE_ERROR
        for i in range(points.shape[1]):
            p=D3([0.,0.,0.])
            if err==0:
                for j in ti.static(range(3)):
                    bits,e=_decode(points[g,i][j])
                    if e!=-2000:
                        bits=bits|(ti.cast(1023+e-high,ti.u64)<<52)
                    p[j]=ti.bit_cast(bits,ti.f64)
            normalized[g,i]=p
        status[g]=err
        exponents[g]=high-1023


class ScaledHull(Hull):
    """Same G2 indices. normalized[g] * 2**exponents[g] equals input exactly."""
    def __init__(self,shape):
        super().__init__(shape,'bits')
        self.normalized=np.empty(shape,np.float64)
        self.exponents=np.empty(shape[0],np.int32)
        self.errors=np.empty(shape[0],np.int32)

    def launch(self,x):
        if x.shape!=self.shape or x.dtype!=np.float64 or not x.flags.c_contiguous:
            raise ValueError('contiguous f64 array required')
        _normalize(x,self.normalized,self.exponents,self.errors)
        super().launch(self.normalized)
        # CPU execution is synchronous here, but retain the explicit barrier
        # before using the host to combine status codes.
        ti.sync()
        bad=self.errors!=0
        self.counts[bad]=self.errors[bad]
