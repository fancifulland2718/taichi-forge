"""Resource-only static choices share package code on fresh and cached builds."""

import importlib
import json
from collections import Counter

import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge_runtime.aot import load_package
from tests import test_utils


CHOICES = """
import taichi_forge as ti

@ti.data_oriented
class Choice:
    def __init__(self, size: int, flip: bool):
        self.size, self.flip = size, flip
        scope = ti.experimental.ResourceScope(self)
        n = scope.dim("size")
        scope.static("flip", choices=(False, True))
        scope.left = scope.field(ti.i32, shape=n, initialization="zero")
        scope.right = scope.field(ti.i32, shape=n, initialization="zero")
        scope.borrow("active", self.right if self.flip else self.left, source_scope=True)
        scope.out = scope.field(ti.i32, shape=n, initialization="zero")

    @ti.func
    def gain(self):
        value = 2
        if ti.static(self.flip):
            value = 7
        return value

    @ti.kernel
    def update(self, x: ti.i32):
        for i in range(self.size):
            self.active[i] += x+i

    @ti.kernel
    def numerical(self, x: ti.i32):
        for i in range(self.size):
            self.out[i] = self.active[i] + x*self.gain()

    @ti.kernel
    def alias(self, x: ti.i32):
        for i in range(self.size):
            self.out[i] = self.left[i] + self.active[i] + x

    @ti.kernel
    def direct(self, x: ti.i32):
        for i in range(self.size):
            self.active[i] = x
            if ti.static(self.flip):
                self.active[i] += 17
"""


@pytest.mark.parametrize("portable", [False, True])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_package_entry_topology_retains_numerical_and_alias_choices(tmp_path, monkeypatch, portable):
    name = "aot_topology_" + ("unified" if portable else "native")
    (tmp_path / (name + ".py")).write_text(CHOICES, encoding="utf8")
    monkeypatch.syspath_prepend(str(tmp_path))
    module = importlib.import_module(name)
    options = dict(artifact_format="unified-bc-library") if portable else {}
    for tag in ("cold", "warm"):
        sdk = tmp_path / tag
        ti.aot.export_package(module, sdk, arch=ti.cpu, build_cache=tmp_path / "cache", **options)
        doc = json.loads((sdk / "package.json").read_bytes())
        entries = doc.get("base", doc)["entries"]
        assert Counter(row["definition"].split(".")[-1] for row in entries.values()) == {
            "update": 1, "direct": 2, "numerical": 2, "alias": 2,
        }
        with ti.aot.borrow_runtime() as runtime, load_package(runtime, sdk) as package:
            for flag, n in ((True, 3), (False, 5), (True, 12), (False, 19)):
                c = package.host.Choice(n, flag)
                c.update(4)
                expected = np.arange(n) + 4
                np.testing.assert_array_equal(c.active.to_numpy(), expected)
                c.numerical(3)
                np.testing.assert_array_equal(c.out.to_numpy(), expected + 3 * (7 if flag else 2))
                c.alias(4)
                np.testing.assert_array_equal(c.out.to_numpy(), expected * (1 if flag else 2) + 4)
                c.direct(11)
                np.testing.assert_array_equal(c.active.to_numpy(), 11 + (17 if flag else 0))
                np.testing.assert_array_equal((c.left if flag else c.right).to_numpy(), 0)
