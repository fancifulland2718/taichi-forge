from taichi_forge.examples.features.pose_trial import run

from tests import test_utils
from tests.python.test_geometry import ARCHS


@test_utils.test(arch=ARCHS, fast_math=False)
def test_trial_pose():
    run()
