"""Consume compiled SIMT instructions after the producer runtime has gone."""

import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
from zipfile import ZipFile

import pytest
import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_aot_simt_exchange_shared_storage_and_downstream_gradient(tmp_path):
    cuda = ti.cfg.arch == ti.cuda
    arch = "cuda" if cuda else "vulkan"
    caps = None
    if not cuda:
        subgroup = ti.simt.subgroup
        if not all(
            subgroup.is_shuffle_supported(name)
            for name in ("shuffle", "shuffle_up", "shuffle_down", "shuffle_xor")
        ):
            pytest.skip("Vulkan device lacks subgroup shuffle instructions")
        if not ti.lang.impl.get_runtime().prog.get_device_caps().get("spirv_has_subgroup_arithmetic"):
            pytest.skip("active-lane reference requires subgroup min")
        caps = [
            "spirv_has_subgroup_basic",
            "spirv_has_subgroup_arithmetic",
            "spirv_has_subgroup_shuffle",
            "spirv_has_subgroup_shuffle_relative",
        ]

    @ti.kernel
    def exchange(out: ti.types.ndarray(ti.i32, 2), delta: ti.u32, scale: ti.i32):
        ti.loop_config(block_dim=64)
        for i in range(137):
            value = (i * 3 - 17) * scale
            if ti.static(cuda):
                lane = i % 32
                out[i, 0] = lane
                out[i, 1] = 32
                out[i, 6] = i - lane
                mask = ti.simt.warp.active_mask()
                shift = ti.cast(delta, ti.i32)
                out[i, 2] = ti.simt.warp.shfl_sync_i32(mask, value, lane ^ shift)
                out[i, 3] = ti.simt.warp.shfl_up_i32(mask, value, shift)
                out[i, 4] = ti.simt.warp.shfl_down_i32(mask, value, shift)
                out[i, 5] = ti.simt.warp.shfl_xor_i32(mask, value, shift)
            else:
                lane = ti.simt.subgroup.invocation_id()
                out[i, 0] = lane
                out[i, 1] = ti.simt.subgroup.group_size()
                out[i, 6] = ti.simt.subgroup.reduce_min(i)
                out[i, 2] = ti.simt.subgroup.shuffle(value, ti.u32(lane) ^ delta)
                out[i, 3] = ti.simt.subgroup.shuffle_up(value, delta)
                out[i, 4] = ti.simt.subgroup.shuffle_down(value, delta)
                out[i, 5] = ti.simt.subgroup.shuffle_xor(value, delta)

    @ti.kernel
    def shared(out: ti.types.ndarray(ti.f32, 1), scale: ti.i32):
        ti.loop_config(block_dim=32)
        for i in range(128):
            total = ti.simt.block.SharedArray((1,), ti.i32)
            if i % 32 == 0:
                total[0] = 0
            ti.simt.block.sync()
            ti.atomic_add(total[0], i * scale)
            ti.simt.block.sync()
            out[i] = ti.cast(total[0], ti.f32) / 32

    @ti.kernel
    def energy(
        values: ti.types.ndarray(ti.f32, 1, needs_grad=True),
        loss: ti.types.ndarray(ti.f32, 1, needs_grad=True),
    ):
        for i in values:
            loss[0] += values[i] * values[i] * 0.5

    start = time.perf_counter()
    module = ti.aot.Module(caps=caps)
    for kernel in (exchange, shared, energy):
        module.add_kernel(kernel)
    module.add_kernel(energy.grad, name="backward")
    module.add_execution_plan(
        "simt",
        ti.aot.ExecutionPlan(
            [
                dict(kind="fill32", destination="gradient", value=0),
                dict(kind="fill32", destination="loss", value=0),
                dict(kind="fill32", destination="seed", value=0x3F800000),
                dict(
                    kind="kernel", entry="exchange", arguments=["out", "delta", "scale"]
                ),
                dict(kind="kernel", entry="shared", arguments=["values", "scale"]),
                dict(kind="kernel", entry="energy", arguments=["values", "loss"]),
                dict(kind="kernel", entry="backward", arguments=["values", "loss"]),
            ],
            resources=[dict(kind="ndarray", name="seed", dtype="f32", shape=[1])],
            gradients={"values": "gradient", "loss": "seed"},
        ),
    )
    artifact = tmp_path / "simt.tcm"
    module.archive(str(artifact))
    export_ms = (time.perf_counter() - start) * 1000
    ti.reset()
    for mode in ("standalone", "borrowed"):
        result = subprocess.run(
            [
                sys.executable,
                *(["-S"] if mode == "standalone" else []),
                str(Path(__file__).with_name("aot_simt_probe.py")),
                arch,
                mode,
                str(artifact),
            ],
            env=os.environ.copy(),
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert not any(
            marker in result.stdout + result.stderr
            for marker in (
                "VUID-",
                "Validation Error",
                "SYNC-HAZARD",
                "Failed to retire",
            )
        )
    (tmp_path / "producer.json").write_text(
        json.dumps(
            dict(
                arch=arch,
                export_ms=export_ms,
                artifact_bytes=artifact.stat().st_size,
            )
        ),
        encoding="utf-8",
    )


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_vulkan_block_sync_storage_buffer_semantics(tmp_path):
    assert ti.simt.block.SPIRV_SYNC_STORAGE_BUFFER

    @ti.kernel
    def exchange(buf: ti.types.ndarray(ti.i32, 1)):
        ti.loop_config(block_dim=64)
        for i in range(64):
            buf[ti.simt.block.thread_idx()] = ti.simt.block.global_thread_idx() + 1
            ti.simt.block.sync()
            buf[64 + i] = buf[63 - i]

    buf = ti.ndarray(ti.i32, shape=128)
    exchange(buf)
    assert buf.to_numpy()[64:].tolist() == list(range(64, 0, -1))

    # A lockstep device can pass the numerical exchange even with a missing
    # storage-buffer fence. Check the generated OpControlBarrier operands.
    module = ti.aot.Module()
    # The workgroup intrinsics take no array pointers and must preserve
    # compiler-proven affine arguments, as required by dense components.
    exemplar = ti.ndarray(ti.i32, shape=256)
    view = ti.experimental.ndarray_view(exemplar, slices=slice(0, 256, 2))
    module.add_kernel(exchange, template_args={"buf": view})
    artifact = tmp_path / "exchange.tcm"
    module.archive(str(artifact))
    barriers = []
    with ZipFile(artifact) as archive:
        kernels = json.loads(archive.read("metadata.json"))["kernels"]
        assert len(kernels) == 1 and kernels[0]["runtime_affine_arrays"] == [[0]]
        for name in archive.namelist():
            if not name.endswith(".spv"):
                continue
            data = archive.read(name)
            words = struct.unpack(f"<{len(data) // 4}I", data)
            constants = {}
            offset = 5
            while offset < len(words):
                size, opcode = words[offset] >> 16, words[offset] & 0xFFFF
                assert size and offset + size <= len(words)
                if opcode == 43 and size == 4:  # OpConstant, 32 bits
                    constants[words[offset + 2]] = words[offset + 3]
                if opcode == 224:  # OpControlBarrier
                    barriers.append(tuple(constants[x] for x in words[offset + 1 : offset + size]))
                offset += size
    # Workgroup scopes, AcquireRelease | UniformMemory | WorkgroupMemory.
    assert (2, 2, 0x8 | 0x40 | 0x100) in barriers, barriers
