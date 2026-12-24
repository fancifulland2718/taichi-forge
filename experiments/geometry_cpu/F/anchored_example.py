"""Example storing C5 samples and consuming them in G8 without flattening coordinates."""
import numpy as np
from runtools import start
from anchored_check import fixture
from anchored import sample
from c5.balanced import Balanced
from g8.inputs import Cloud
from g8.guarded import Guarded


def example():
    m,_,step = fixture(52,'flat',17)
    d = sample(m)
    out = d.downsample(step)
    print('anchor',out.anchor,'step',out.step)
    print('local samples',len(out.source_ids),'voxels',len(out.local.keys))
    k = int(np.argmax(out.local.counts))
    print('selected cell',out.local.keys[k],'relative center',out.local.centroids[k])
    print('original candidate IDs',out.candidate_members(k))
    single = Balanced(m).solve()
    p = single.points[single.mask]
    cells = Guarded(Cloud('flat',p,m.origin,step)).solve()
    print('one number per world axis',len(p),'voxels',len(cells.keys))


if __name__=='__main__':
    start()
    example()
