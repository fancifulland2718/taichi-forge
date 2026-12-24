import numpy as np
from c5.inputs import Surface
from dataclasses import replace

def fixture(e,family,seed,n=8192):
    # Dyadic world corners stay exactly representable through e=52.
    if family=='flat':
        a,b = np.array([1.,0.,0.]),np.array([0.,1.,0.])
    elif family=='oblique':
        a,b = np.array([1.,0.,1.]),np.array([0.,2.,1.])
    else:
        raise ValueError(family)
    o = 2.**e*np.array([1.,-1.,1.])
    v = np.array([np.zeros(3),a,a+b,b])
    f = np.array([[0,1,2],[0,2,3]],np.int32)
    rng = np.random.default_rng(seed+412)
    f = f[rng.permutation(2)]
    stream = rng.random((n,3))
    radius = float(1.15*np.sqrt(np.linalg.norm(np.cross(a,b))/n))
    m = Surface(f'F-anchor-{n}-{family}-{e}-{seed}',o+v,f,stream,radius,o,
                np.eye(3),np.ones(2),np.zeros(2,np.int32))
    assert np.array_equal(m.vertices-o,v)
    h = np.array([1.75,2.25,2.5])*radius
    return m,replace(m,vertices=v,origin=np.zeros(3)),h
