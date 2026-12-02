"""Retired arrays report their lifetime error before host or native access."""

import numpy as np
import pytest

import taichi_forge as ti


@pytest.mark.parametrize("kind", ["scalar", "vector", "struct"])
@pytest.mark.parametrize("reinitialize", [False, True])
def test_ndarray_host_access_after_reset(kind, reinitialize):
    ti.init(arch=ti.cpu, offline_cache=False)
    try:
        dtype = {
            "scalar": ti.f32,
            "vector": ti.types.vector(2, ti.f32),
            "struct": ti.types.struct(x=ti.f32, index=ti.i32),
        }[kind]
        # A structured payload of 1 MiB also exercises retained member views
        # eligible for native host transfer, not only the small-copy fallback.
        size = 1 << 17 if kind == "struct" else 3
        old = ti.ndarray(dtype, shape=size)
        values = old.to_numpy()
        old.from_numpy(values)
        saved_value = old[0] if kind == "vector" else None
        member = old.field("x") if kind == "struct" else None
        if saved_value is not None:
            assert saved_value[0] == 0  # Populate the host accessor before reset.

        ti.reset()
        if reinitialize:
            ti.init(arch=ti.cpu, offline_cache=False)

        operations = [
            old.to_numpy,
            lambda: old.from_numpy(values),
            lambda: old.fill(0),
            lambda: old.copy_from(old),
        ]
        if kind != "struct":
            operations.append(lambda: old.fill(1))
        if kind == "scalar":
            operations.extend([lambda: old[0], lambda: old.__setitem__(0, 1)])
        if saved_value is not None:
            operations.extend([lambda: saved_value[0], lambda: saved_value.__setitem__(0, 1)])
        if member is not None:
            operations.extend([member.to_numpy, lambda: member.from_numpy(np.zeros(size, np.float32))])
        for operation in operations:
            with pytest.raises(RuntimeError, match=r"Ndarray.*runtime has been reset"):
                operation()

        if reinitialize:
            fresh = ti.ndarray(dtype, shape=size)
            fresh.from_numpy(values)
            for destination, source in ((fresh, old), (old, fresh)):
                with pytest.raises(RuntimeError, match=r"Ndarray.*runtime has been reset"):
                    destination.copy_from(source)
            np.testing.assert_array_equal(fresh.to_numpy(), values)
    finally:
        ti.reset()
