import numpy as np
import pytest

import taichi_forge as ti
from benchmarks.geometry_consumers import synthetic
from benchmarks.geometry_replay import boundary_frame, export, load, replay
from tests import test_utils


def test_query_subset_preserves_clipping_and_mapping(tmp_path):
    data = synthetic("rays")
    path = tmp_path / "subset.npz"
    export(path, data, [15, 2, 10])
    frame = load(path)
    for k in ("queries", "query_ids", "limits", "directions", "light", "shadow_limits", "expected"):
        np.testing.assert_array_equal(frame[k], data[k][[15, 2, 10]])
    for k in ("mapping", "source", "faces", "xyz", "attributes"):
        np.testing.assert_array_equal(frame[k], data[k])
    with np.load(path, allow_pickle=False) as archive:
        bad = dict(archive)
    bad["mapping"][[0, 1]] = bad["mapping"][[1, 0]]
    np.savez_compressed(path, **bad)
    with pytest.raises(ValueError, match="mapping digest mismatch"):
        load(path)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_closed_edge_snapshot(tmp_path):
    path = tmp_path / "edge.npz"
    export(path, boundary_frame())
    replay(path)
