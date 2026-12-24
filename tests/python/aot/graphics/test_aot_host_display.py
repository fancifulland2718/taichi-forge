"""Host display projection for standalone and borrowed AOT runtimes."""

from types import SimpleNamespace

import pytest

from taichi_forge_runtime.aot._package import _ModuleBinding


def _binding(program):
    runtime = SimpleNamespace(arch="x64", wait=lambda: None, _frontend_program=program)
    return _ModuleBinding(SimpleNamespace(runtime=runtime, storage_scope=lambda: None, dense_storage_snapshot=lambda: None,
                                          _rw_texture_formats={}))


def test_standalone_display_stays_unavailable_with_frontend_installed():
    binding = _binding(None)
    assert binding.host.ui is None
    assert binding.host.__version__ == "unknown"
    with pytest.raises(RuntimeError, match="producer-only"):
        binding.producer_type("ti.ui.Window")()


def test_borrowed_display_supports_retained_host_code():
    import taichi_forge as ti

    binding = _binding(object())
    assert binding.host.ui.EdgeRegion is ti.ui.EdgeRegion
    assert binding.host.__version__ == ti.__version__
    for name in ("Window", "Canvas", "Gui"):
        assert binding.producer_type("ti.ui." + name) is getattr(ti.ui, name)
    with pytest.raises(RuntimeError, match="producer-only"):
        binding.producer_type("ti.aot.Component")()
