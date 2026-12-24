"""Single dispatch for common-scale and near-degenerate binary64 clouds.

Read raw binary64 exponent fields once. Most groups contain only normal
numbers and zeros, so normalization is a direct field replacement. For
nonzero subnormal inputs the existing bit decoder supplies a normalized
mantissa. The threshold-free integer kernel is reserved for wide groups.
"""
import numpy as np
import taichi_forge as ti
from .forge import D3,I3,Hull,_frame,_visible
from .scaled import _decode,MAX_SPAN,RANGE_ERROR,NONFINITE
from .strict import _affine_seed
from .total import _digits,_seed,BINS
from .wide_filter import _encode_orders,_positive


@ti.func
def _scale(src:ti.template(),dst:ti.template(),g):
    # Inspect all exponent fields, preserving signed zero only as zero.
    highest,lowest=-2000,2047
    subnormal=False
    for i in range(src.shape[1]):
        for j in ti.static(range(3)):
            word=ti.bit_cast(src[g,i][j],ti.u64)
            e=ti.cast((word>>52)&ti.u64(2047),ti.i32)
            if e==0:
                if (word<<1)!=ti.u64(0):
                    subnormal=True
                    _,e=_decode(src[g,i][j])
                else:
                    e=-2000
            highest=ti.max(highest,e)
            if e!=-2000:
                lowest=ti.min(lowest,e)
    if highest==-2000:
        highest=1023
    status=0
    if highest==2047:
        status=NONFINITE
    elif highest-lowest>MAX_SPAN:
        status=RANGE_ERROR
    if status!=0:
        for i in range(src.shape[1]):
            dst[g,i]=D3([0.,0.,0.])
    elif subnormal:
        for i in range(src.shape[1]):
            point=D3([0.,0.,0.])
            for j in ti.static(range(3)):
                bits,e=_decode(src[g,i][j])
                if e!=-2000:
                    point[j]=ti.bit_cast(bits|(ti.cast(e+1023-highest,ti.u64)<<52),ti.f64)
            dst[g,i]=point
    else:
        # Signed and unsigned zeros share one canonical representation.
        delta=ti.cast(1023-highest,ti.u64)<<52
        for i in range(src.shape[1]):
            point=D3([0.,0.,0.])
            for j in ti.static(range(3)):
                bits=ti.bit_cast(src[g,i][j],ti.u64)
                if (bits<<1)!=ti.u64(0):
                    point[j]=ti.bit_cast(bits+delta,ti.f64)
            dst[g,i]=point
    return status,highest-1023


@ti.func
def _insert(x:ti.template(),f:ti.template(),flags:ti.template(),scratch:ti.template(),g,m,p,
            wide:ti.template(),r,order:ti.template()):
    exact=0
    kept=0
    touched=ti.u32(0)
    for s in range(m):
        ids=f[g,s]
        visible=False
        if ti.static(wide):
            visible,uncertain=_positive(x,scratch,order,r,ids,p)
            exact+=uncertain
        else:
            visible=_visible(g,x,ids,p,scratch)
        if visible:
            for j in ti.static(range(3)):
                a,b=ids[j],ids[(j+1)%3]
                u,v=ti.u32(1)<<a,ti.u32(1)<<b
                touched=touched|u
                flags[g,a,0]=flags[g,a,0]|v
                flags[g,b,1]=flags[g,b,1]|u
        else:
            if kept!=s:
                f[g,kept]=ids
            kept+=1
    count=kept
    if touched!=ti.u32(0):
        error=0
        while touched!=ti.u32(0):
            a=31-ti.cast(ti.math.clz(touched),ti.i32)
            touched=touched^(ti.u32(1)<<a)
            links=flags[g,a,0]&(~flags[g,a,1])
            flags[g,a,0],flags[g,a,1]=ti.u32(0),ti.u32(0)
            if links!=ti.u32(0):
                if links&(links-ti.u32(1)):
                    error=-20
                b=31-ti.cast(ti.math.clz(links),ti.i32)
                if count>=f.shape[1]:
                    error=-21
                else:
                    f[g,count]=I3([a,b,p])
                    count+=1
        if count-kept<3:
            error=-20
        if error:
            count=error
    return count,exact


@ti.kernel
def _narrow(src:ti.types.ndarray(dtype=D3,ndim=2),
            x:ti.types.ndarray(dtype=D3,ndim=2),
            exponents:ti.types.ndarray(dtype=ti.i32,ndim=1),
            errors:ti.types.ndarray(dtype=ti.i32,ndim=1),
            f:ti.types.ndarray(dtype=I3,ndim=2),
            counts:ti.types.ndarray(dtype=ti.i32,ndim=1),
            flags:ti.types.ndarray(dtype=ti.u32,ndim=3),
            scratch:ti.types.ndarray(dtype=ti.f64,ndim=2),
            owners:ti.types.ndarray(dtype=ti.i32,ndim=1),
            block:ti.template()):
    if ti.static(block>0):
        ti.loop_config(block_dim=block)
    for g in range(src.shape[0]):
        owners[g]=ti.global_thread_idx()
        status,power=_scale(src,x,g)
        exponents[g],errors[g]=power,status
        count=status
        if status==0:
            n=x.shape[1]
            rank,i,j,k=_frame(g,x,n,scratch)
            if rank==1 or rank==2:
                rank,i,j,k=_affine_seed(g,x,scratch)
            count=-10-rank
            if rank==3:
                f[g,0],f[g,1]=I3([0,j,i]),I3([0,i,k])
                f[g,2],f[g,3]=I3([0,k,j]),I3([i,j,k])
                count=4
                for t in range(n):
                    flags[g,t,0],flags[g,t,1]=ti.u32(0),ti.u32(0)
                for t in range(1,n):
                    if count>0 and t!=i and t!=j and t!=k:
                        count,_=_insert(x,f,flags,scratch,g,count,t,False,0,flags)
        counts[g]=count


@ti.kernel
def _broad(src:ti.types.ndarray(dtype=D3,ndim=2),
           active:ti.types.ndarray(dtype=ti.i32,ndim=1),
           digits:ti.types.ndarray(dtype=ti.i32,ndim=4),
           bins:ti.types.ndarray(dtype=ti.i64,ndim=2),
           orders:ti.types.ndarray(dtype=ti.i32,ndim=3),
           f:ti.types.ndarray(dtype=I3,ndim=2),
           counts:ti.types.ndarray(dtype=ti.i32,ndim=1),
           flags:ti.types.ndarray(dtype=ti.u32,ndim=3),
           diagnostics:ti.types.ndarray(dtype=ti.i32,ndim=2)):
    ti.loop_config(block_dim=1)
    for r in range(active.shape[0]):
        g=active[r]
        n=src.shape[1]
        _digits(src,digits,g,r)
        _encode_orders(src,orders,g,r)
        for j in range(BINS):
            bins[r,j]=ti.i64(0)
        rank,i,j,k=_seed(digits,bins,r,n)
        m=-10-rank
        probes,exact=0,0
        if rank==3:
            f[g,0],f[g,1]=I3([0,j,i]),I3([0,i,k])
            f[g,2],f[g,3]=I3([0,k,j]),I3([i,j,k])
            m=4
            for t in range(n):
                flags[g,t,0],flags[g,t,1]=ti.u32(0),ti.u32(0)
            for t in range(1,n):
                if m>0 and t!=i and t!=j and t!=k:
                    probes+=m
                    m,hard=_insert(digits,f,flags,bins,g,m,t,True,r,orders)
                    exact+=hard
        diagnostics[r,0],diagnostics[r,1]=probes,exact
        counts[g]=m


class FusedHull(Hull):
    def __init__(self,shape,block=8):
        super().__init__(shape,'bits')
        if block not in (0,1,4,8,16,32,64):
            raise ValueError('unsupported block dimension')
        self.block=int(block)
        self.normalized=np.empty(shape,np.float64)
        self.exponents=np.empty(shape[0],np.int32)
        self.errors=np.empty(shape[0],np.int32)
        self.owners=np.empty(shape[0],np.int32)
        self.digits=None
        self.bins=None

    def launch(self,x):
        if x.shape!=self.shape or x.dtype!=np.float64 or not x.flags.c_contiguous:
            raise ValueError('matching contiguous binary64 input required')
        _narrow(x,self.normalized,self.exponents,self.errors,self.faces,self.counts,
                self.flags,self.expansion,self.owners,self.block)
        ti.sync()
        self.wide=np.flatnonzero(self.errors==RANGE_ERROR).astype(np.int32)
        b=len(self.wide)
        if b:
            if self.digits is None or len(self.digits)<b:
                self.digits=np.empty((b,self.shape[1],3,6),np.int32)
                self.bins=np.empty((b,BINS),np.int64)
                self.order=np.empty((b,self.shape[1],3),np.int32)
                self.diagnostics=np.empty((b,2),np.int32)
            _broad(x,self.wide,self.digits,self.bins,self.order,self.faces,self.counts,self.flags,self.diagnostics)
