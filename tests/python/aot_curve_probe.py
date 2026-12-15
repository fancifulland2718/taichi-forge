"""Consumer for the frozen curve fixture. This file also runs without a frontend."""

import sys

import numpy as np


def check_turn(query):
    for length in (1., 0.05):
        for x, y in ((1., 0.), (1., 5e-7), (1., .25), (-1., 0.), (0., 0.)):
            k = np.float32(length)
            xx, yy = np.float32(x * length), np.float32(y * length)
            result = query(float(k), float(xx), float(yy))
            angle = np.arctan2(float(yy), float(xx)) if x or y else 0.
            # On the upper half circle r = theta (sin(theta/2), -cos(theta/2), 0).
            sn, cs = np.sin(angle/2), np.cos(angle/2)
            derivative = 0.
            if x > 0:
                derivative = (angle * sn / 2 - cs) * xx / (float(xx)**2 + float(yy)**2)
            expected = [angle, angle*sn, -angle*cs, derivative, derivative,
                        float(x != 0), float(y > 1.e-6), float(x > 0)]
            np.testing.assert_allclose(result, expected, rtol=5e-6, atol=2e-7)


if __name__ == "__main__":
    from taichi_forge_runtime.aot import Runtime, load_package

    with Runtime(sys.argv[1]) as runtime, load_package(runtime, sys.argv[2]) as package:
        check_turn(package.module("curve_fixture").turn)
    assert "curve_fixture" not in sys.modules and "taichi_forge" not in sys.modules
