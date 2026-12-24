"""Replay the six-point reduction from G2-1024-hard-43, group 205."""
from common import start
from g2.inputs import generate
from c8.flat import FlatAware
from c8.thin import PlateAware
from c8.plate_bound import bound


def main():
    start()
    x=generate(1024,'hard',43)[205,[3,4,5,10,15,18]][None]
    ref=bound(x[0])
    boxes=[method(x.shape)(x)[0] for method in (FlatAware,PlateAware)]
    a,b=[8*q[4].prod() for q in boxes]
    print('numerical interval',ref['lower'],ref['upper'])
    print('excess over feasible upper bound before repair',a/ref['upper']-1)
    print('excess over lower bound after repair',b/ref['lower']-1)
    assert a>1.0001*ref['upper'] and b<1.0001*ref['lower']


if __name__=='__main__':
    main()
