"""Sparse/list storage is retired before the same module is loaded again."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time
import shutil
import struct
import zipfile

import pytest
import taichi_forge as ti
from tests import test_utils


@pytest.mark.parametrize("kind", ["bitmasked", "pointer", "hash", "dynamic"])
@test_utils.test(arch=ti.vulkan, offline_cache=False, vulkan_sparse_experimental=True, vulkan_listgen_reuse=True)
def test_aot_vulkan_real_func_sparse_list_invalidation(tmp_path, kind):
    import numpy as np
    from taichi_forge_runtime.aot import Runtime, Scalar

    values = ti.field(ti.i32)
    if kind == "hash":
        blocks = ti.root.hash(ti.i, 8, capacity=4)
    elif kind == "dynamic":
        blocks = ti.root.dynamic(ti.i, 8, chunk_size=4)
    else:
        blocks = getattr(ti.root, kind)(ti.i, 8)
    blocks.place(values)

    @ti.real_func
    def set_cell(i: ti.i32, x: ti.i32):
        if ti.static(kind == "dynamic"):
            if x == 0:
                ti.deactivate(blocks, [])
            else:
                ti.append(blocks, [], x)
        elif x == 0:
            ti.deactivate(blocks, i)
        else:
            ti.activate(blocks, i)
            values[i] = x

    @ti.real_func
    def update(i: ti.i32, x: ti.i32):
        set_cell(i, x)

    @ti.real_func
    def read_cell(i: ti.i32) -> ti.i32:
        if ti.static(kind == "dynamic"):
            if i < ti.length(blocks, []):
                return values[i]
        elif ti.is_active(blocks, i):
            return values[i]
        return -1

    @ti.kernel
    def change(i: ti.i32, x: ti.i32):
        update(i, x)

    @ti.kernel
    def gather(out: ti.types.ndarray(ti.i32, 1)):
        for i in values:
            out[0] += 1
            out[1] += read_cell(i)
        out[2] = read_cell(0 if ti.static(kind == "dynamic") else 3)

    def check(call, read):
        if kind == "dynamic":
            cases = ((3, 5, (1, 5, 5)), (6, 9, (2, 14, 5)), (3, 0, (0, 0, -1)), (3, 2, (1, 2, 2)))
        else:
            cases = ((3, 5, (1, 5, 5)), (6, 9, (2, 14, 5)), (3, 0, (1, 9, -1)), (3, 2, (2, 11, 2)))
        for i, x, result in cases:
            call(i, x)
            assert read() == result
            assert read() == result

    def jit_read():
        out = np.zeros(3, np.int32)
        gather(out)
        return tuple(out)

    check(change, jit_read)
    module = ti.aot.Module(ti.vulkan)
    module.add_kernel(change)
    module.add_kernel(gather)
    artifact = tmp_path / "sparse_functions.tcm"
    module.archive(str(artifact))
    with zipfile.ZipFile(artifact) as archive:
        kernels = json.loads(archive.read("metadata.json"))["kernels"]
        mutations = [t for k in kernels for t in k["tasks_attribs"] if t["may_mutate_sparse_topology"]]
        assert len(mutations) == 1
        assert mutations[0]["sparse_mutation_snode_id"] >= 0
    with Runtime("vulkan") as runtime, runtime.load_module(str(artifact)) as loaded:
        out = runtime.ndarray("i32", 3)

        def read():
            out.write(bytes(12))
            loaded.kernel("gather")(out)
            return struct.unpack("3i", out.read())

        check(lambda i, x: loaded.kernel("change")(Scalar("i32", i), Scalar("i32", x)), read)


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_aot_sparse_list_close_reload(tmp_path):
    _sparse_module(tmp_path, "bc")


@pytest.mark.parametrize("artifact_format", ["ptx", "cubin"])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_aot_sparse_device_artifact_isolation(tmp_path, artifact_format):
    if artifact_format == "cubin" and not (os.environ.get("TI_CUDA_PTXAS_PATH") or shutil.which("ptxas")):
        pytest.skip("External ptxas is required for cubin export")
    _sparse_module(tmp_path, artifact_format)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_aot_sparse_multilevel_fixed(tmp_path):
    _sparse_module(tmp_path, "ptx", multilevel=True)


@pytest.mark.parametrize("pool", ["inline", "independent", "chunked"])
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_aot_vulkan_sparse_resource_reconstruction(tmp_path, pool):
    ti.cfg.vulkan_pointer_independent_pool = pool != "inline"
    ti.cfg.vulkan_pointer_allocator_kind = "chunked" if pool == "chunked" else "bump"
    ti.cfg.vulkan_pointer_max_chunks = 2 if pool == "chunked" else 1
    _sparse_module(tmp_path, None, consumer="aot_sparse_retirement_probe.py")


@pytest.mark.parametrize("pool", ["independent", "chunked"])
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_aot_vulkan_sparse_fixed_execution(tmp_path, pool):
    ti.cfg.vulkan_pointer_independent_pool = True
    ti.cfg.vulkan_pointer_allocator_kind = "chunked" if pool == "chunked" else "bump"
    ti.cfg.vulkan_pointer_max_chunks = 2 if pool == "chunked" else 1
    export_growth = _make_list_growth_export(tmp_path) if pool == "independent" else None
    _sparse_module(tmp_path, None, consumer="aot_sparse_fixed_probe.py", export_extra=export_growth)


@pytest.mark.parametrize("ballot", [False, True], ids=["atomic", "ballot"])
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_aot_vulkan_sparse_listgen_ballot(tmp_path, ballot):
    with ti.aot.borrow_runtime() as runtime:
        if not runtime.device_capabilities().get("spirv_has_subgroup_ballot", 0):
            pytest.skip("Vulkan device lacks subgroup ballot")
    ti.cfg.spirv_listgen_subgroup_ballot = ballot
    ti.cfg.vulkan_pointer_independent_pool = True

    def inspect_artifact(artifact):
        instructions = {339: 0, 342: 0}  # GroupNonUniformBallot / BallotBitCount.
        shaders = 0
        with zipfile.ZipFile(artifact) as archive:
            for name in archive.namelist():
                if not name.endswith(".spv"):
                    continue
                shaders += 1
                data = archive.read(name)
                words = struct.unpack(f"<{len(data) // 4}I", data)
                offset = 5
                while offset < len(words):
                    size, opcode = words[offset] >> 16, words[offset] & 0xFFFF
                    assert size and offset + size <= len(words), name
                    if opcode in instructions:
                        instructions[opcode] += 1
                    offset += size
        assert shaders
        assert all(
            (count > 0) == ballot for count in instructions.values()
        ), instructions
        (tmp_path / "ballot-shaders.json").write_text(
            json.dumps(
                dict(enabled=ballot, shaders=shaders, instructions=instructions)
            ),
            encoding="utf-8",
        )

    _sparse_module(
        tmp_path,
        None,
        consumer="aot_sparse_fixed_probe.py",
        aot_caps=["spirv_has_subgroup_basic", "spirv_has_subgroup_ballot"],
        inspect_artifact=inspect_artifact,
    )


def _make_list_growth_export(tmp_path):
    # A separate module grows the shared list after the consumer has
    # recorded its first module. Only one sparse cell is ever touched.
    extra = ti.field(ti.i32)
    builder = ti.FieldsBuilder()
    builder.pointer(ti.i, 4096).place(extra)
    builder.finalize()

    @ti.kernel
    def touch(out: ti.types.ndarray(ti.f32, 1)):
        extra[4095] = 91
        out[0] = 0
        for i in extra:
            out[0] += extra[i]

    def export_growth(_module):
        growth = ti.aot.Module()
        growth.add_kernel(touch)
        growth.archive(str(tmp_path / "list-growth.tcm"))

    return export_growth


def _sparse_module(
    tmp_path,
    artifact_format,
    multilevel=False,
    *,
    export_extra=None,
    consumer=None,
    aot_caps=None,
    inspect_artifact=None,
):
    # Ensure the producer tree ID differs from the compact artifact ID.
    unrelated = ti.field(ti.i32, shape=1)
    unrelated[0] = 7
    values = ti.field(ti.f32, needs_grad=True)
    blocks = ti.root.pointer(ti.i, 4)
    leaves = blocks.dense(ti.i, 2) if multilevel else blocks
    leaves.bitmasked(ti.i, 2).place(values, values.grad)
    second = 13 if multilevel else 5
    entries = ti.field(ti.f32)
    dynamic = ti.root.dynamic(ti.i, 8, chunk_size=4)
    dynamic.place(entries)

    @ti.kernel
    def activate(scale: ti.f32):
        values[2] = scale
        values[second] = 2 * scale
        values.grad[2] = 0
        values.grad[second] = 0
        ti.append(dynamic, [], scale)
        ti.append(dynamic, [], 3 * scale)

    @ti.kernel
    def gather(out: ti.types.ndarray(ti.f32, 1)):
        for i in values:
            ti.atomic_add(out[0], values[i])
        for i in entries:
            ti.atomic_add(out[1], entries[i])
        out[2] = ti.length(dynamic, [])

    @ti.kernel
    def deactivate():
        for i in range(4):
            ti.deactivate(blocks, i)
        ti.deactivate(dynamic, [])

    @ti.kernel
    def energy(out: ti.types.ndarray(ti.f32, 1, needs_grad=True), loss: ti.types.ndarray(ti.f32, 1, needs_grad=True)):
        for i in range(2):
            loss[0] += 0.5 * out[i] * out[i]

    @ti.kernel
    def sparse_energy(loss: ti.types.ndarray(ti.f32, 1, needs_grad=True)):
        for i in values:
            loss[0] += 0.5 * values[i] * values[i]

    @ti.kernel
    def gather_grad(out: ti.types.ndarray(ti.f32, 1)):
        for i in values:
            out[0] += values.grad[i]

    arch = {ti.cpu: "cpu", ti.cuda: "cuda", ti.vulkan: "vulkan"}[ti.cfg.arch]
    start = time.perf_counter()
    caps = (
        [ti.DeviceCapability.cuda_compute_capability(ti.lang.impl.get_cuda_compute_capability())]
        if artifact_format == "cubin"
        else None
    )
    if aot_caps is not None:
        caps = aot_caps
    module = ti.aot.Module(artifact_format=artifact_format, caps=caps)
    for kernel in (activate, gather, deactivate, energy, sparse_energy, gather_grad):
        module.add_kernel(kernel)
    module.add_kernel(energy.grad, name="backward")
    module.add_kernel(sparse_energy.grad, name="sparse_backward")
    out_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "out", ti.f32, ndim=1)
    loss_arg = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "loss", ti.f32, ndim=1)
    scale_arg = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "scale", ti.f32)
    parent = ti.graph.GraphBuilder()
    child = parent.create_sequential()
    child.dispatch(gather, out_arg)
    parent.dispatch(deactivate)
    parent.dispatch(activate, scale_arg)
    parent.append(child)
    parent.dispatch(sparse_energy, loss_arg)
    parent.dispatch(sparse_energy.grad, loss_arg)
    module.add_graph("sparse_step", parent.compile())
    if export_extra is not None:
        export_extra(module)
    artifact = tmp_path / "sparse.tcm"
    module.archive(str(artifact))
    if inspect_artifact is not None:
        inspect_artifact(artifact)
    with zipfile.ZipFile(artifact) as archive:
        metadata = json.loads(archive.read("metadata.json" if arch == "vulkan" else "aot_metadata.json"))
        if arch == "vulkan":
            # Repeated sparse tasks (e.g. list generation) may share a shader.
            aliases = metadata.get("shader_aliases", [])
            functions = metadata.get("shader_functions", [])
            # Ballot list generation can also share a whole function (v21).
            expected = 19 if aliases else 17
            assert metadata["metadata_version"] == (21 if functions else expected)
            members = set(archive.namelist())
            split = {entry["key"] for entry in functions}
            for entry in functions:
                assert entry["key"] + ".spvroot" in members
                assert entry["value"]
                for ref in entry["value"]:
                    assert f"data/{ref['sha256']}.bin" in members
            for alias in aliases:
                assert alias["key"] + ".spv" not in members
                assert alias["key"] + ".spvroot" not in members
                suffix = ".spvroot" if alias["value"] in split else ".spv"
                assert alias["value"] + suffix in members
    if arch == "vulkan":
        assert len(metadata["snode_tree_resources"]) == len(metadata["root_buffer_sizes"])
        assert any(tree["storage_kind"] == 2 for tree in metadata["snode_tree_resources"])
    else:
        assert metadata["resource_binding"] == ("sparse_v2" if arch == "cuda" else "sparse_v1")
    legacy = None
    if artifact_format == "ptx" and consumer is None:
        # v1 keeps ordinary loading, but cannot promise the new device listgen
        # publication contract. Never silently admit it to fixed replay.
        legacy = tmp_path / "sparse-v1.tcm"
        old_metadata = dict(metadata, resource_binding="sparse_v1")
        with zipfile.ZipFile(artifact) as source, zipfile.ZipFile(legacy, "w") as target:
            for name in source.namelist():
                target.writestr(name, json.dumps(old_metadata) if name == "aot_metadata.json" else source.read(name))
    (tmp_path / "producer.json").write_text(
        json.dumps(
            dict(
                compile_export_ms=(time.perf_counter() - start) * 1000,
                bytes=artifact.stat().st_size,
                format=artifact_format,
            )
        )
    )
    ti.reset()
    for mode in ("standalone", "borrowed"):
        if consumer is not None:
            result = subprocess.run(
                [
                    sys.executable,
                    *(["-S"] if mode == "standalone" else []),
                    str(Path(__file__).with_name(consumer)),
                    arch,
                    mode,
                    str(artifact),
                ],
                env=os.environ.copy(),
                capture_output=True,
                text=True,
                timeout=60,
            )
            (tmp_path / (mode + "-" + consumer + ".log")).write_text(
                result.stdout + result.stderr, encoding="utf-8"
            )
            assert result.returncode == 0, result.stdout + result.stderr
            assert "Failed to retire" not in result.stdout + result.stderr
            assert not any(marker in result.stdout + result.stderr for marker in (
                "VUID-", "Validation Error", "SYNC-HAZARD"
            )), result.stdout + result.stderr
            continue
        result = subprocess.run(
            [
                sys.executable,
                *(["-S"] if mode == "standalone" else []),
                str(Path(__file__).with_name("aot_sparse_retirement_probe.py")),
                arch,
                mode,
                str(artifact),
            ],
            env=os.environ.copy(),
            capture_output=True,
            text=True,
            timeout=90,
        )
        (tmp_path / (mode + "-retirement.log")).write_text(
            result.stdout + result.stderr, encoding="utf-8"
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "Failed to retire" not in result.stdout + result.stderr
        fixed = subprocess.run(
            [
                sys.executable,
                *(["-S"] if mode == "standalone" else []),
                str(Path(__file__).with_name("aot_sparse_fixed_probe.py")),
                arch,
                mode,
                str(artifact),
            ],
            env=os.environ.copy(),
            capture_output=True,
            text=True,
            timeout=60,
        )
        (tmp_path / (mode + "-fixed.log")).write_text(
            fixed.stdout + fixed.stderr, encoding="utf-8"
        )
        assert fixed.returncode == 0, fixed.stdout + fixed.stderr
        if legacy is not None:
            old = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("aot_sparse_fixed_probe.py")),
                    arch,
                    mode,
                    str(legacy),
                    "legacy",
                ],
                env=os.environ.copy(),
                capture_output=True,
                text=True,
                timeout=60,
            )
            assert old.returncode == 0, old.stdout + old.stderr
