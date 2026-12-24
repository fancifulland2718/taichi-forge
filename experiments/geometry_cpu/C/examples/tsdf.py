import numpy as np
from runtime_c import init
from g10.inputs import make_case
from g10.reference import volume,assess
from g10.forge import run


def main():
    env=init()
    print(env["arch"],env["readback"])
    for family in ("regular","hard"):
        scene = make_case(32,family,17)
        expected = volume(scene.views)
        for method in ("frame","fused","columns"):
            actual = run(scene.views,method)
            report = assess(scene,actual)
            print(family,method,report)
            assert report["valid"]
            np.testing.assert_array_equal(expected[1],actual[1])
            np.testing.assert_allclose(expected[0],actual[0],atol=1.e-12,rtol=0.)


if __name__=="__main__":
    main()
