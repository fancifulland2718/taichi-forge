"""Run from queue F with python -m c2.example."""
import numpy as np
from runtools import start
from .inputs import generate
from .reference import Direct, metrics
from .forge import Heat


def main():
    start()
    for family in ('regular', 'hard'):
        m = generate(256, family, 17)
        oracle = Direct(m)
        d0, _ = oracle.solve()
        for method in ('element', 'csr'):
            solver = Heat(m.vertices, m.faces, m.source, mode=method)
            d, heat = solver.solve()
            print(m.name, method, metrics(d, m.exact))
            print(oracle.residuals(d, heat), solver.stats)
            assert np.allclose(d, d0, atol=1e-9, rtol=0)
            assert np.array_equal(np.isposinf(d), np.isposinf(m.exact))


if __name__ == '__main__':
    main()
