import numpy as np
from runtools import start
from .inputs import generate
from .reference import Sorting
from .forge import Voxelizer


def main():
    start()
    for fam in ('regular', 'hard'):
        m = generate(4096, fam)
        ref = Sorting(m)
        d = ref.solve()
        for mode in ('chain','adaptive'):
            solver = Voxelizer(m, mode)
            out = solver.solve()
            print(m.name, mode, solver.route, len(out.keys), ref.stats)
            np.testing.assert_array_equal(solver.coords, ref.coords)
            for key in ('keys','counts','offsets','inverse','members'):
                np.testing.assert_array_equal(getattr(out,key), getattr(d,key))
            np.testing.assert_allclose(out.centroids, d.centroids, atol=1e-12, rtol=1e-15)


if __name__ == '__main__':
    main()
