from pathlib import Path
from runpy import run_path

import numpy as np
import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_distance_evidence():
    run = run_path(str(Path(ti.__file__).parent / "examples/features/grid_filter.py"))["prefilter"]
    q = np.array([[0, 0, 0], [0.04, 0.02, 0.02], [0.5, 0.5, 0.5], [1.1, 0, 0]], np.float32)
    mask = np.ones((2,) * 3, np.int32)
    values = np.full(mask.shape, 0.46, np.float32)
    out = np.empty(len(q), np.int32)

    def classify(mode):
        run(q, np.zeros(3, "f"), np.ones(3, "f"), values, mask, 1e-6, 0.0, mode, out)
        return out.copy()

    # A slab of half-width .04 cuts the unit cell. All corners are outside.
    assert classify("band")[2] == 1
    for mode in ("intersection", "variance"):
        np.testing.assert_array_equal(classify(mode), [1, 1, 0, 0])

    mask.fill(0)
    assert not classify("intersection").any()
    mask[0, 0, 0] = 1
    values[1, 1, 1] = np.nan
    np.testing.assert_array_equal(classify("intersection"), [1, 1, 0, 0])
    np.testing.assert_array_equal(classify("variance"), [1, 0, 0, 0])
    # A lying producer: the slab moved to x=0 but the old evidence
    # still says outside. Nonempty intersection cannot detect this.
    assert classify("intersection")[0] == 1
    mask[0, 0, 0] = 0
    assert classify("intersection")[0] == 0
    values[0, 0, 0] = -0.04
    mask[0, 0, 0] = 1
    assert classify("intersection")[0] == -1
    # Contradictory intervals must defer even when both imply outside.
    values[0, 0, 0] = 1
    values[1, 0, 0] = 4
    mask[1, 0, 0] = 1
    assert not classify("intersection").any()
