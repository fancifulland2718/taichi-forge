"""CUDA arena growth must not keep every superseded allocation alive."""

import pytest
import taichi_forge as ti
from tests import test_utils
from tests.python.cuda.cuda_workspace_retirement_probe import exercise, synchronization_count_deltas


def test_synchronization_count_delta_ignores_lock_sampling():
    before = {"program_syncs": 4, "completion_polls": 0, "completion_waits": 0,
              "backend_waits": 10, "backend_lock_samples": 9}
    after = dict(before, backend_lock_samples=17)
    assert set(synchronization_count_deltas(before, after).values()) == {0}
    after["backend_waits"] += 1
    assert synchronization_count_deltas(before, after)["backend_waits"] == 1
    before["backend_waits"] = after["backend_waits"] = None
    assert synchronization_count_deltas(before, after)["backend_waits"] is None


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_cuda_workspace_retirement_preserves_submissions_and_persistent_graph():
    if not ti.lang.impl.get_runtime().prog.cuda_device_radix_sort_available():
        pytest.skip("CUDA Driver stable sort is unavailable.")
    result = exercise(counts=(4097, 32771, 262147), repeats=5, expect_retirement=True)
    assert result["stable_key_payload_results_exact"]
    assert result["persistent_graph_survived_growth_and_clear"]
    assert result["ordinary_submit_synchronization_delta"] == 0
