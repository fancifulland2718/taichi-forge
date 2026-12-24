import numpy as np
from runtools import start
from .inputs import generate
from .reference import NumpySampler, dispersion, separation
from .forge import Sampler


def main():
    start()
    for family in ('regular', 'hard'):
        m = generate(1024, family)
        ref = NumpySampler(m)
        target = ref.solve()
        for mode in ('hash', 'adaptive'):
            sampler = Sampler(m, mode)
            d = sampler.solve()
            print(m.name, mode, sampler.route, separation(d, m.radius))
            print('low power ratio', dispersion(m, d, ref.area)['low_power_ratio'])
            np.testing.assert_array_equal(d.face, target.face)
            np.testing.assert_array_equal(d.mask, target.mask)
            np.testing.assert_allclose(d.points, target.points, atol=1.e-12, rtol=0.)


if __name__ == '__main__':
    main()
