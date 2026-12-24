import pytest
import taichi_forge as ti

from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_storage_signature_is_a_live_binding_not_a_content_hash():
    left = ti.ndarray(ti.f32, shape=(3, 4))
    right = ti.ndarray(ti.f32, shape=(3, 4))
    key = left.storage_signature()
    left.fill(2.)
    assert key == left.storage_signature() != right.storage_signature()
    with ti.aot.borrow_runtime() as runtime:
        a = runtime.ndarray("f32", (3, 4))
        b = runtime.ndarray("f32", (3, 4))
        old = a.storage_signature()
        assert old != b.storage_signature()
        assert old == a.storage_signature()
        a.close()
        with pytest.raises(RuntimeError, match="closed"):
            a.storage_signature()
