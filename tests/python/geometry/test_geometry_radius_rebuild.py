import numpy as np
import pytest
import taichi_forge as ti

from benchmarks.geometry_radius_direct import PairCapacityError
from benchmarks.geometry_radius_rebuild import Trial, crossing_motion
from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


def test_rebuild_motion_switches_neighbors():
    frames, groups, sources, _, movers = crossing_motion()
    assert len(movers) == 8 and len(frames) == 16
    for t, x in enumerate(frames):
        changed = np.flatnonzero(np.any(np.floor(x) != np.floor(frames[t - 1]), axis=1))
        np.testing.assert_array_equal(changed, movers)
        ticks = np.rint(x * 64).astype(np.int32)
        for i in movers:
            d2 = ((ticks - ticks[i]) ** 2).sum(axis=1)
            hit = (groups == groups[i]) & (sources != sources[i]) & (d2 < 64**2)
            assert sources[hit].tolist() == ([-9] if t % 2 else [13])


@test_utils.test(arch=ARCHS, fast_math=False)
def test_rebuild_control_rejection_and_recovery():
    trial = Trial((4, 4, 4))
    for extra in (False, True):
        trial.cycle(extra, audit=True)
        trial.update(trial.frames[0], extra)
        needed = trial.totals[0]
        trial.ids.fill(-9)
        with pytest.raises(PairCapacityError) as exc:
            trial.consume(0, capacity=needed - 1)
        assert exc.value.required == needed
        assert np.all(trial.ids.to_numpy() == -9)
        for output in trial.outputs[0]:
            assert not np.any(output.to_numpy())
        assert trial.consume(0, audit=True, capacity=needed) == needed
        trial.verify_outputs(0)

        # Change one cell and poison another row. A redundant installation
        # on error would clear the failed snapshot's status.
        bad = trial.frames[1].copy()
        bad[np.flatnonzero(trial.groups == 0)[0], 1] = np.inf
        before = trial.m.installs
        with pytest.raises(ValueError, match="invalid"):
            trial.update(bad, extra)
        assert trial.m.installs == before
        with pytest.raises(ValueError, match="invalid"):
            trial.consume(1)
        trial.update(trial.frames[1], extra)
        assert trial.m.installs == before + 1 + int(extra)
        assert trial.consume(1, audit=True) == trial.totals[1]
        trial.verify_outputs(1)
        trial.update(trial.frames[-1], False)
