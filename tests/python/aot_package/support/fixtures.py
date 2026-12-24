"""Temporary source packages and isolated consumer processes."""

import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

from taichi_forge._lib import utils

SOURCE = """
import taichi_forge as ti
from .device_helpers import scale
constructors = 0

@ti.data_oriented
class Model:
    def __init__(self, n: int, gain: float):
        global constructors
        constructors += 1
        self.n = n
        self.gain = gain
        self.values = ti.ndarray(ti.f32, shape=n)
        self.initialize(self.values, 0.5)

    @ti.func
    def affine(self, x):
        return scale(x, self.gain)

    @ti.kernel
    def initialize(self, values: ti.types.ndarray(dtype=ti.f32, ndim=1), offset: ti.f32):
        for i in range(self.n):
            values[i] = self.affine(i) + offset

    @ti.kernel
    def add(self, values: ti.types.ndarray(dtype=ti.f32, ndim=1), amount: ti.f32):
        for i in values:
            values[i] += amount

    @ti.kernel
    def subtract(self, values: ti.types.ndarray(dtype=ti.f32, ndim=1), amount: ti.f32):
        for i in values:
            values[i] -= amount

    def step(self, positive, amount):
        if positive:
            self.add(self.values, amount)
        else:
            self.subtract(self.values, amount)

    def description(self):
        # Same name as a numerical method, but this is ordinary local Host code.
        def initialize():
            return f"Model with {self.n} values"
        return initialize()

@ti.kernel
def unused_public_function(x: ti.i32) -> ti.i32:
    return x * 3 + 7
"""


def _source_package(
    tmp_path, monkeypatch, source=SOURCE, *, initializer="from .model import Model\n", extra_modules=None
):
    root = tmp_path / "definition_fixture"
    root.mkdir()
    (root / "__init__.py").write_text(initializer, encoding="utf8")
    (root / "model.py").write_text(textwrap.dedent(source), encoding="utf8")
    (root / "device_helpers.py").write_text(
        textwrap.dedent("""
        from taichi_forge import func as device
        @device
        def scale(x, gain):
            return x * gain
    """),
        encoding="utf8",
    )
    (root / "unimported.py").write_text(
        textwrap.dedent("""
        from taichi_forge import kernel as device, i32 as integer
        @device
        def available_without_a_test(x: integer) -> integer:
            return x * 5
    """),
        encoding="utf8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    for name, content in (extra_modules or {}).items():
        (root / (name + ".py")).write_text(textwrap.dedent(content), encoding="utf8")
        monkeypatch.delitem(sys.modules, "definition_fixture." + name, raising=False)
    for key in (
        "definition_fixture",
        "definition_fixture.model",
        "definition_fixture.unimported",
        "definition_fixture.device_helpers",
    ):
        monkeypatch.delitem(sys.modules, key, raising=False)
    return importlib.import_module("definition_fixture")


def _package_runtime_env(*, resolve, no_bytecode):
    source = Path(__file__)
    if resolve:
        source = source.resolve()
    env = dict(os.environ)
    if no_bytecode:
        env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.update(
        PYTHONPATH=str(source.parents[4] / "packaging/runtime/src"),
        TAICHI_NATIVE_RUNTIME_DIR=str(Path(utils._loaded_native_runtime_path).parent),
        TAICHI_RUNTIME_DIR=utils._runtime_bitcode_dir(),
    )
    return env


def _run_package_probe(probe, *arguments, cwd, env, timeout):
    """Run an isolated consumer against the package selected by the caller."""
    return subprocess.run(
        [sys.executable, "-B", str(probe), *arguments],
        cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout,
    )


def _device_code(archive, suffixes=(".ll", ".bc", ".spv")):
    """Read logical code files, including bytecode packed into device blocks."""
    from taichi_forge.aot._unified_unit_blocks import unpack_units, verify_unit
    from taichi_forge_runtime.aot._native_records import DEVICE_BLOCKS, block_name

    code = {
        name: archive.read(name)
        for name in archive.namelist()
        if name.removesuffix(".b4").endswith(suffixes)
    }
    if ".bc" in suffixes and DEVICE_BLOCKS in archive.NameToInfo:
        for rows in json.loads(archive.read(DEVICE_BLOCKS)):
            group = [(digest, size) for digest, size, _ in rows]
            units = unpack_units(group, archive.read(block_name(group)))
            for digest, _, suffix in rows:
                name = f"definition_{suffix}.bc"
                assert name not in code
                code[name] = verify_unit(digest, units[digest])
    return code
