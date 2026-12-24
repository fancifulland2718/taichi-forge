import json
import subprocess
import sys
import time
from zipfile import ZipFile

import taichi_forge as ti

from tests import test_utils


@test_utils.test(arch=ti.x64, offline_cache=False)
def test_aot_metadata_is_independent_of_wall_clock(tmp_path):
    (tmp_path / "copyadd.py").write_text(
        "import taichi_forge as ti\n"
        "@ti.kernel\n"
        "def run(x: ti.types.ndarray(ti.i32, ndim=1)):\n"
        "    for i in x:\n"
        "        x[i] += 7\n"
    )
    (tmp_path / "build.py").write_text(
        "import sys, taichi_forge as ti\n"
        "ti.init(arch=ti.x64, offline_cache=False)\n"
        "import copyadd\n"
        "for fmt in ('bc', 'bc-library'):\n"
        "    ti.aot.export_package(copyadd, sys.argv[1]+fmt, arch='x64', artifact_format=fmt, build_cache=False)\n"
    )

    def build(prefix):
        subprocess.run([sys.executable, "build.py", prefix], cwd=tmp_path, check=True)
        output = {}
        for fmt in ("bc", "bc-library"):
            with ZipFile(tmp_path / (prefix + fmt) / "code.tcm") as archive:
                output[fmt] = archive.read("metadata.tcb"), json.loads(archive.read("aot_metadata.json"))
        return output

    before = build("before")
    time.sleep(1.01)
    assert build("after") == before
    src = tmp_path / "copyadd.py"
    src.write_text(src.read_text().replace("ndim=1", "ndim=2").replace("for i in x", "for i in ti.grouped(x)"))
    changed = build("changed")
    for fmt in before:
        assert changed[fmt][1]["array_layout_sha256"] != before[fmt][1]["array_layout_sha256"]


@test_utils.test(arch=[ti.x64, ti.cuda], offline_cache=False)
def test_device_launch_tables_bind_ordered_signatures_and_reject_bad_slots(tmp_path):
    import hashlib
    import struct

    import pytest
    from taichi_forge_runtime.aot import Runtime, Scalar

    @ti.kernel
    def first(x: ti.i32, y: ti.f32) -> ti.i32:
        return x + ti.cast(y * 2, ti.i32)

    @ti.kernel
    def second(x: ti.i32, y: ti.f32) -> ti.i32:
        return x - ti.cast(y * 2, ti.i32)

    @ti.kernel
    def swapped(y: ti.f32, x: ti.i32) -> ti.i32:
        return x - ti.cast(y * 3, ti.i32)

    module = ti.aot.Module()
    for kernel, name in ((first, "ordered_a"), (second, "ordered_b"), (swapped, "reversed")):
        module.add_kernel(kernel, name=name)
    module.save(tmp_path)
    binary = tmp_path / "metadata.tcb"
    manifest = tmp_path / "aot_metadata.json"
    original = binary.read_bytes()
    metadata = json.loads(manifest.read_bytes())
    assert metadata["schema_version"] == 23

    def row(name):
        key = name.encode()
        prefix = struct.pack("<Q", len(key)) + key
        assert original.count(prefix) == 1
        return original.index(prefix) + len(prefix)

    def signature(name):
        return struct.unpack_from("<I", original, row(name))[0]

    assert signature("ordered_a") == signature("ordered_b") != signature("reversed")
    with Runtime("cuda" if ti.cfg.arch == ti.cuda else "x64") as runtime:
        with runtime.load_module(tmp_path) as loaded:
            x, y = Scalar("i32", 12), Scalar("f32", 2.5)
            assert loaded.kernel("ordered_a")(x, y) == 17
            assert loaded.kernel("ordered_b")(x, y) == 7
            assert loaded.kernel("reversed")(y, x) == 5

        # Keep the outer checksum consistent to exercise inner slot admission.
        def checksum(*fields):
            return hashlib.sha256("\n".join(fields).encode()).hexdigest()

        def encode(name):
            return json.dumps(metadata[name], separators=(",", ":"))

        # Even the last unopened entry must pass all reference checks.
        for name in ("ordered_a", "reversed"):
            for offset in (0, 4, 16):  # ABI, graph effects, first task
                damaged = bytearray(original)
                struct.pack_into("<I", damaged, row(name) + offset, 0xffffffff)
                binary.write_bytes(damaged)
                digest = metadata["abi_sha256"] = hashlib.sha256(damaged).hexdigest()
                if metadata["kernel_launch_abis"]:
                    metadata["launch_abi_sha256"] = checksum(digest, encode("kernel_launch_abis"))
                if metadata["kernel_runtime_state"]:
                    fields = [digest, encode("kernel_runtime_state")]
                    if metadata["kernel_sparse_runtime_view_abis"]:
                        fields.extend(["sparse_runtime_view", encode("kernel_sparse_runtime_view_abis")])
                    metadata["runtime_state_sha256"] = checksum(*fields)
                manifest.write_text(json.dumps(metadata))
                with pytest.raises(RuntimeError, match="corrupt or incompatible"):
                    runtime.load_module(tmp_path)
