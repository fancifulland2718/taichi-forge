"""A lazy source lookup must match the callable registered at import."""

import runpy

import pytest

import taichi_forge as ti
from taichi_forge.lang._definition import CallableDefinition
from tests import test_utils


@pytest.mark.parametrize("cache", [True, False])
@pytest.mark.parametrize(
    "replacement",
    [
        "def diffuse(self, first, stop):",
        "def links(self):",
        "def links(self, stop, first):",
        "def links(self, first, *, stop):",
        "def links(self, first, stop, *extra):",
    ],
)
def test_source_mismatch_is_not_cached(tmp_path, cache, replacement):
    path = tmp_path / "plate.py"
    original = "def links(self, first, stop):\n    return stop - first\n"
    path.write_text(original)
    function = runpy.run_path(str(path))["links"]
    definition = CallableDefinition(function, is_class=True)
    path.write_text(replacement + "\n    pass  # changed after registration\n")
    with pytest.raises(ti.TaichiCompilationError, match="links") as exc:
        definition.acquire(cache=cache)
    assert str(path) in str(exc.value)
    assert definition.cached_template is None
    path.write_text(original)
    tree, _ = definition.acquire(cache=cache)
    assert tree.body[0].name == "links"
    assert (definition.cached_template is not None) == cache


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_shifted_method_fails_before_lowering_and_recovers(tmp_path):
    path = tmp_path / "device.py"
    header = "import taichi_forge as ti\n@ti.data_oriented\nclass Plate:\n"
    body = """    @ti.kernel
    def links(self, first: ti.i32, stop: ti.i32) -> ti.i32:
        return stop - first
"""
    path.write_text(header + body)
    plate = runpy.run_path(str(path))["Plate"]()
    kernel = plate.links._primal
    path.write_text(header + """    @ti.kernel
    def diffuse(self):
        pass

""" + body)
    # Check acquisition first so a regression never launches a mismatched ABI.
    with pytest.raises(ti.TaichiCompilationError, match="diffuse"):
        kernel._definition.acquire(cache=True)
    with pytest.raises(ti.TaichiCompilationError, match="links"):
        plate.links(2, 9)
    assert kernel._definition.cached_template is None
    assert not kernel.compiled_kernels
    path.write_text(header + body)
    assert plate.links(2, 9) == 7


def test_same_signature_at_another_location_cannot_replace_cached_source(tmp_path):
    path = tmp_path / "helper.py"
    path.write_text("\n\ndef offset(x):\n    return x + 1\n")
    helper = runpy.run_path(str(path))["offset"]
    helper.__name__ = "public_alias"
    definition = CallableDefinition(helper, is_class=False)
    _, original = definition.acquire(cache=True)

    # The previous first line now lies inside a different offset(x).
    path.write_text("def offset(x):\n    value = x + 2\n    return value\n")
    with pytest.raises(ti.TaichiCompilationError, match="offset"):
        definition.acquire(cache=False)
    _, current = definition.acquire(cache=True)
    assert current is original
