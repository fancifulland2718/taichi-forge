"""Cross-process cache policy of the standalone unified compiler."""
import csv
import hashlib
import json
import os
import subprocess
import sys
import textwrap
import zipfile
import zlib

import pytest
import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=ti.vulkan, offline_cache=False)
@pytest.mark.parametrize("specialize", [True, False])
def test_standalone_vulkan_reuses_unified_code_by_default(tmp_path, specialize):
    @ti.kernel
    def fill(data: ti.types.ndarray(ti.i32, 1), bias: ti.i32):
        for i in range(data.shape[0]):
            data[i] = bias + i + data.shape[0]

    module = ti.aot.Module(artifact_format="unified-bc-library")
    module.add_kernel(fill)
    archive = tmp_path / "fill.tcm"
    module.archive(str(archive))
    ti.reset()

    consumer = textwrap.dedent("""
        from array import array
        from contextlib import closing
        import sys
        from taichi_forge_runtime.aot import Runtime, Scalar

        path, bias = sys.argv[1], int(sys.argv[2])
        with Runtime("vulkan") as runtime, runtime.load_module(path) as library:
            with closing(runtime.ndarray("i32", (4,))) as data:
                bound = library.kernel("fill").bind(data, Scalar("i32", bias))
                with bound.prepare(specialize=sys.argv[3] == "True") as ready:
                    ready.submit().wait()
                assert array("i", data.read()).tolist() == [bias + i + 4 for i in range(4)]
        assert not {"taichi", "taichi_forge"}.intersection(sys.modules)
    """)
    cache = tmp_path / "runtime cache"

    def consume(bias, enabled=None):
        # Fresh processes exclude in-memory and driver-level code reuse from
        # the compiler invocation count. No ti.init() runs in the consumer.
        trace = tmp_path / f"compile-{bias}"
        env = dict(os.environ, TI_OFFLINE_CACHE_FILE_PATH=str(cache), TI_COMPILE_PROFILE=str(trace))
        if enabled is None:
            env.pop("TI_OFFLINE_CACHE", None)
        else:
            env["TI_OFFLINE_CACHE"] = enabled
        result = subprocess.run([sys.executable, "-c", consumer, str(archive), str(bias), str(specialize)],
                                env=env, capture_output=True, text=True, timeout=90)
        assert result.returncode == 0, result.stdout + result.stderr
        with trace.with_suffix(".csv").open(encoding="utf8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        def count(stage):
            return sum(int(row["calls"]) for row in rows if row["path"].split("/")[-1] == stage)

        assert count("cpp.unified.prepare.inspect_arguments") == 1
        assert count("cpp.unified.prepare.read_kernel") == count("cpp.compile.kernel")
        return count("cpp.compile.kernel")

    assert consume(1) == 1
    artifact, = cache.rglob("*.tic")
    assert consume(2) == 0
    assert consume(3, "0") == 1
    artifact.write_bytes(b"incomplete")
    assert consume(4, "1") == 1
    assert consume(5) == 0


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
@pytest.mark.parametrize("specialize", [True, False])
def test_standalone_llvm_reuses_only_verified_code_in_private_cache(tmp_path, specialize):
    @ti.real_func
    def value(i: ti.i32, bias: ti.i32) -> ti.i32:
        return i + bias

    @ti.kernel
    def fill(data: ti.types.ndarray(ti.i32, 1), bias: ti.i32):
        for i in range(data.shape[0]):
            data[i] = value(i, bias)

    module = ti.aot.Module(artifact_format="unified-bc-library")
    module.add_kernel(fill)
    archive = tmp_path / "fill.tcm"
    module.archive(str(archive))

    @ti.kernel
    def revised(data: ti.types.ndarray(ti.i32, 1), bias: ti.i32):
        for i in range(data.shape[0]):
            data[i] = value(i, bias) + 3

    # Republish the old implementation under a new name and replace the old
    # public name. Identity follows the implementation and its bound facts.
    moved = tmp_path / "next.tcm"
    update = ti.aot.Module(artifact_format="unified-bc-library")
    update.add_kernel(fill, name="retained")
    update.add_kernel(revised, name="fill")
    update.archive(str(moved))
    arch = "cuda" if ti.cfg.arch == ti.cuda else "cpu"
    ti.reset()

    consumer = textwrap.dedent("""
        from array import array
        from contextlib import closing
        import sys
        from taichi_forge_runtime.aot import Runtime, Scalar

        path, bias = sys.argv[1], int(sys.argv[2])
        specialize = sys.argv[3] == "True"
        with Runtime(sys.argv[4]) as runtime, runtime.load_module(path) as library:
            with closing(runtime.ndarray("i32", (4,))) as data:
                bound = library.kernel(sys.argv[5]).bind(data, Scalar("i32", bias))
                with bound.prepare(specialize=specialize, constant_args=(1,) if specialize else ()) as ready:
                    ready.submit().wait()
                assert array("i", data.read()).tolist() == [bias + i + int(sys.argv[6]) for i in range(4)]
        assert not {"taichi", "taichi_forge"}.intersection(sys.modules)
    """)
    cache = tmp_path / "consumer cache"

    def consume(tag, bias, enabled="1", directory=cache, source=archive, name="fill", offset=0):
        trace = tmp_path / tag
        env = dict(os.environ, TI_OFFLINE_CACHE_FILE_PATH=str(directory), TI_COMPILE_PROFILE=str(trace))
        if enabled is None:
            env.pop("TI_OFFLINE_CACHE", None)
        else:
            env["TI_OFFLINE_CACHE"] = enabled
        args = [sys.executable, "-c", consumer, str(source), str(bias), str(specialize), arch, name, str(offset)]
        result = subprocess.run(args, env=env, capture_output=True, text=True, timeout=90)
        assert result.returncode == 0, result.stdout + result.stderr
        with trace.with_suffix(".csv").open(encoding="utf8", newline="") as stream:
            rows = list(csv.DictReader(stream))

        def count(stage):
            return sum(int(row["calls"]) for row in rows if row["path"].split("/")[-1] == stage)

        compiled = count("cpp.compile.kernel")
        active = enabled == "1" and bool(directory)
        stage = "cuda.{}_ptx" if arch == "cuda" else "cpu.{}_object"
        assert count("cpp.unified." + stage.format("capture")) == int(active and compiled)
        assert count("cpp.unified." + stage.format("restore")) == int(active and not compiled)
        return compiled

    assert consume("default", 7, None) == 1
    assert consume("empty-path", 7, directory="") == 1
    assert not list(cache.rglob("*.tic"))
    assert consume("seed", 7) == 1
    original, = cache.rglob("*.tic")
    intact = original.read_bytes()
    assert consume("repeat", 7, source=moved, name="retained") == 0
    assert original.read_bytes() == intact
    assert consume("changed", 13) == int(specialize)
    assert consume("disabled", 7, "0") == 1
    assert consume("isolated", 7, directory=tmp_path / "second") == 1
    if specialize:
        # A well-formed artifact for the wrong bound value must miss too.
        other, = set(cache.rglob("*.tic")) - {original}
        original.write_bytes(other.read_bytes())
        assert consume("swapped", 7) == 1
    # An otherwise well-formed record with an inconsistent expansion size
    # must miss before allocating a large buffer or handing code to the backend.
    assert intact[:1] == b"Z"
    raw = zlib.decompress(intact[5:-64])
    assert len(raw) == int.from_bytes(intact[1:5], sys.byteorder) > len(intact) - 64
    key = original.stem.split("_")[-1].encode()

    def replace_record(data):
        original.write_bytes(data + hashlib.sha256(key + data).hexdigest().encode())

    replace_record(b"Z" + bytes([255]) * 4 + intact[5:-64])
    assert consume("invalid-size", 7) == 1
    # Corrupt the object in a plain TIC. Retain a valid outer binding but
    # leave the original inner checksum, just as on a failed conversion.
    damaged_bytes = bytearray(raw)
    damaged_bytes[-80] ^= 1
    replace_record(damaged_bytes)
    assert consume("damaged-object", 7) == 1
    original.write_bytes(b"incomplete")
    assert consume("repair", 7) == 1
    assert consume("revised", 7, source=moved, offset=3) == 1
    assert consume("repaired", 7) == 0

    # Neither a warm entry nor an intact default implementation can vouch
    # for a different archive. Keep the ZIP CRC and root valid.
    if specialize:
        damaged = tmp_path / "changed.tcm"
        with zipfile.ZipFile(archive) as source, zipfile.ZipFile(damaged, "w") as dest:
            root, = json.loads(source.read("unified_llvm.json"))
            unit = f'code_units/{root["value"]}.bc'
            helper, = (name for name in source.namelist() if name.startswith("code_units/") and name != unit)
            for name in source.namelist():
                dest.writestr(name, source.read(unit if name == helper else name))
        reject = textwrap.dedent("""
            import sys
            from taichi_forge_runtime.aot import AotError, Runtime
            with Runtime(sys.argv[2]) as runtime, runtime.load_module(sys.argv[1]) as library:
                try:
                    library.kernel("fill")
                except AotError as exc:
                    assert exc.code == -2 and "Changed unified LLVM helper" in str(exc)
                else:
                    raise AssertionError("warm compiler accepted a damaged helper")
        """)
        env = dict(os.environ, TI_OFFLINE_CACHE_FILE_PATH=str(cache), TI_OFFLINE_CACHE="1")
        subprocess.run([sys.executable, "-c", reject, str(damaged), arch], env=env, check=True, timeout=90)
