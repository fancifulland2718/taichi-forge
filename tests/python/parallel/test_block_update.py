"""Cross-backend workgroup reductions and reversible point updates."""

from contextlib import closing
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import taichi_forge as ti
import taichi_forge_runtime
from tests import test_utils
from tests.python.parallel.block_update_probe import check, inputs


@ti.kernel
def update(src: ti.types.ndarray(ti.f32, 1), dst: ti.types.ndarray(ti.f32, 2)):
    for i in range(128):
        old = ti.Vector([1., -1.])
        v = old
        carry = ti.Vector([0., 0.])
        for k in range(13):
            v, carry = ti.math.compensated_add(v, ti.Vector([src[i], -src[i]]), carry)
        # Only the second component may fall outside the asymmetric domain.
        if i % 8 == 0:
            v, carry = ti.math.compensated_add(v, -old, carry)
        kept, valid = ti.math.checked_update(old, v, -1.5, 5.)
        for j in ti.static(range(2)):
            dst[i, j] = kept[j]
            dst[i, j + 2] = ti.select(valid, carry[j], 0.)
        dst[i, 4] = ti.cast(valid, ti.f32)


@ti.kernel
def aggregate(dst: ti.types.ndarray(ti.f32, 2)):
    ti.loop_config(block_dim=32)
    for i in range(128):
        active = i < 77
        pair = ti.Vector([ti.cast(i, ti.f32), 1.])
        total = ti.simt.block.reduce_add(pair, 32, active)
        dst[i, 5] = total[0]
        dst[i, 6] = total[1]
        dst[i, 7] = ti.cast(ti.simt.block.reduce_min(i, 32, active), ti.f32)
        dst[i, 8] = ti.simt.block.reduce_max(-ti.cast(i, ti.f32), 32, active)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_block_update(tmp_path):
    src = ti.ndarray(ti.f32, 128)
    dst = ti.ndarray(ti.f32, (128, 9))
    src.from_numpy(np.array(inputs(), np.float32))
    update(src, dst)
    aggregate(dst)
    check(dst.to_numpy().ravel().tolist())
    builder = ti.graph.GraphBuilder()
    arg = ti.graph.ArgKind.NDARRAY
    x = ti.graph.Arg(arg, "src", ti.f32, ndim=1)
    y = ti.graph.Arg(arg, "dst", ti.f32, ndim=2)
    builder.dispatch(update, x, y)
    builder.dispatch(aggregate, y)
    path = tmp_path / "block.tcm"
    with closing(builder.compile()) as graph:
        dst.fill(-77)
        graph.run(dict(src=src, dst=dst))
        check(dst.to_numpy().ravel().tolist())
        module = ti.aot.Module()
        module.add_execution_plan("block", graph)
        module.archive(str(path))
    arch = ti.cfg.arch.name
    ti.reset()
    probe = Path(__file__).with_name("block_update_probe.py")
    result = subprocess.run(
        [sys.executable, "-S", str(probe), arch, str(path)],
        env=dict(os.environ, PYTHONPATH=str(Path(taichi_forge_runtime.__file__).resolve().parent.parent)),
        capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_block_extrema_and_accumulation_width():
    if ti.cfg.arch == ti.vulkan and not ti.lang.impl.get_runtime().prog.get_device_caps().get("spirv_has_float64"):
        pytest.skip("Requires f64")
    dst = ti.ndarray(ti.f64, (256, 4))

    @ti.kernel
    def reduce(out: ti.types.ndarray()):
        ti.loop_config(block_dim=128)
        for i in range(256):
            lane = i % 128
            x = ti.select(lane == 0, 2.**25, 1.)
            out[i, 0] = ti.simt.block.reduce_add(ti.cast(x, ti.f64), 128)
            minimum = ti.simt.block.reduce_min(ti.Vector([i, -i]), 128, lane >= 5)
            out[i, 1] = ti.cast(minimum[0], ti.f64)
            out[i, 2] = ti.cast(minimum[1], ti.f64)
            out[i, 3] = ti.cast(ti.simt.block.reduce_max(i, 128, lane < 8), ti.f64)

    reduce(dst)
    expected = np.array([[2**25 + 127, 5, -127, 7], [2**25 + 127, 133, -255, 135]])
    np.testing.assert_array_equal(dst.to_numpy(), np.repeat(expected, 128, axis=0))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=True, offline_cache=False)
def test_block_add_keeps_pair_order():
    @ti.kernel
    def reduce(x: ti.types.ndarray(), out: ti.types.ndarray(), size: ti.template(), keep: ti.template()):
        ti.loop_config(block_dim=size)
        for i in range(x.shape[0]):
            out[i] = ti.simt.block.reduce_add(x[i], size, i % size < keep)

    data = np.random.default_rng(1234).standard_normal(4096).astype(np.float32)
    x = ti.ndarray(ti.f32, data.shape)
    out = ti.ndarray(ti.f32, data.shape)
    x.from_numpy(data)
    for size in (1, 2, 4, 16, 32, 64, 128):
        keep = max(1, size - 3)
        reduce(x, out, size, keep)
        ref = data.reshape(-1, size).copy()
        ref[:, keep:] = 0
        while ref.shape[1] > 1:
            left, right = np.split(ref, 2, axis=1)
            ref = left + right
        np.testing.assert_array_equal(out.to_numpy(), np.repeat(ref[:, 0], size))


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_block_size_contract():
    @ti.kernel
    def invalid(out: ti.types.ndarray()):
        ti.loop_config(block_dim=32)
        for i in range(32):
            out[i] = ti.simt.block.reduce_add(i, 24)

    with pytest.raises(ti.TaichiCompilationError, match="positive power of two"):
        invalid(ti.ndarray(ti.i32, 32))

    @ti.func
    def nested(i):
        return ti.simt.block.reduce_max(i, 64)

    @ti.kernel
    def mismatch(out: ti.types.ndarray()):
        ti.loop_config(block_dim=32)
        for i in range(64):
            out[i] = nested(i)

    with pytest.raises(ti.TaichiCompilationError, match="match loop_config"):
        mismatch(ti.ndarray(ti.i32, 64))
