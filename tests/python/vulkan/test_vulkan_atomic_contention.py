"""Check exact tail contributions, cancellation and observable old values."""

import numpy as np
import pytest
import taichi_forge as ti
from tests import test_utils


@pytest.mark.parametrize("shared", [False, True], ids=["storage", "workgroup"])
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_fp32_tail_buckets(shared):
    n, block, buckets = 259, 64, 7
    groups = (n + block - 1) // block
    src = ti.field(ti.f32, shape=n)
    dst = ti.field(ti.f32, shape=(groups, buckets))

    @ti.kernel
    def scatter(count: ti.i32):
        ti.loop_config(block_dim=64)
        for i in range(groups * block):
            if ti.static(shared):
                partial = ti.simt.block.SharedArray((buckets,), ti.f32)
                lane = i % block
                if lane < buckets:
                    partial[lane] = 0.0
                ti.simt.block.sync()
                if i < n:
                    ti.atomic_add(partial[i % count], src[i])
                # Even padded lanes must participate in both barriers.
                ti.simt.block.sync()
                if lane < buckets:
                    dst[i // block, lane] = partial[lane]
            elif i < n:
                ti.atomic_add(dst[0, i % count], src[i])

    exact = (1 + np.arange(n) % 5).astype(np.float32)
    cancellation = np.resize(np.array([1.0, 0.003, -1.0, -0.002], np.float32), n)
    for count in (1, buckets):
        for values in (exact, cancellation):
            src.from_numpy(values)
            dst.fill(0)
            scatter(count)
            result = dst.to_numpy().astype(np.float64)
            reference = np.zeros_like(result)
            scale = np.zeros_like(result)
            i = np.arange(n)
            keys = (i // block if shared else np.zeros_like(i), i % count)
            np.add.at(reference, keys, values)
            np.add.at(scale, keys, abs(values))
            if values is exact:
                np.testing.assert_array_equal(result, reference)
            else:
                # Bound roundoff over the actual number of terms per bucket.
                terms = ((block if shared else n) + count - 1) // count
                assert np.all(
                    abs(result - reference) <= terms * np.finfo(np.float32).eps * scale
                )


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_first_activation_and_equal_max_old_values():
    n = 259
    first = ti.field(ti.i32, shape=n)
    keys = ti.field(ti.i32, shape=7)
    best = ti.field(ti.f32, shape=())
    seen = ti.field(ti.f32, shape=n)

    @ti.kernel
    def update():
        for i in range(n):
            first[i] = ti.atomic_or(keys[i % 7], 1)
            seen[i] = ti.atomic_max(best[None], 2.0)

    best[None] = -1.0
    keys.fill(0)
    update()
    assert best[None] == 2.0
    np.testing.assert_array_equal(keys.to_numpy(), np.ones(7))
    np.testing.assert_array_equal(np.sort(seen.to_numpy()), [-1] + [2] * (n - 1))
    flags = first.to_numpy()
    for k in range(7):
        group = flags[k::7]
        np.testing.assert_array_equal(np.sort(group), [0] + [1] * (len(group) - 1))
