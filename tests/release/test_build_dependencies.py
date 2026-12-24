import hashlib
import io
import sys
import types
import zipfile
from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.fixture
def deps(monkeypatch, tmp_path):
    folder = Path(__file__).parents[2] / ".github/workflows/scripts/ti_build"
    # Import without executing the build bootstrap or installing anything.
    package = types.ModuleType("fixture_build")
    package.__path__ = [str(folder)]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setitem(sys.modules, "fixture_build.misc", types.SimpleNamespace(get_cache_home=lambda: tmp_path))
    monkeypatch.setitem(sys.modules, "fixture_build.tinysh", Mock())
    from fixture_build import dep, verified
    yield dep, verified
    for name in ("fixture_build.dep", "fixture_build.verified"):
        sys.modules.pop(name, None)


def test_verified_download_reuse_and_failure(deps, tmp_path, monkeypatch):
    dep, check = deps
    url = "https://example.invalid/tool.zip"
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("tool", b"ok")
    digest = hashlib.sha256(data.getvalue()).hexdigest()
    monkeypatch.setitem(check.PINS, url, digest)
    download = Mock(return_value=io.BytesIO(data.getvalue()))
    monkeypatch.setattr(check, "_open", download)
    output = tmp_path / "installed"
    dep.download_dep(url, output)
    assert (output / "tool").read_bytes() == b"ok"
    dep.download_dep(url, output, force=True)
    download.assert_called_once_with(url)
    cache = tmp_path / "deps" / digest
    cache.write_bytes(b"x" * len(data.getvalue()))
    install = Mock()
    monkeypatch.setattr(dep, "_install", install)
    with pytest.raises(ValueError):
        dep.download_dep(url, output)
    install.assert_not_called()
    assert (output / "tool").read_bytes() == b"ok"


def test_reject_before_install_or_elevation(deps, monkeypatch, tmp_path):
    dep, check = deps
    url = next(u for u in check.PINS if "VulkanSDK-" in u)
    install, publisher = Mock(), Mock(side_effect=RuntimeError("publisher"))
    monkeypatch.setattr(dep, "_install", install)
    monkeypatch.setattr(check, "_publisher", publisher)
    monkeypatch.setattr(check, "_open", lambda _: io.BytesIO(b"fixture"))
    for bad in (url, "http://example.invalid/a.exe", "https://example.invalid/unpinned.exe"):
        with pytest.raises(ValueError):
            dep.download_dep(bad, tmp_path / "tool", args=[], elevate=True)
    publisher.assert_not_called()
    monkeypatch.setitem(check.PINS, url, hashlib.sha256(b"fixture").hexdigest())
    with pytest.raises(RuntimeError, match="publisher"):
        dep.download_dep(url, tmp_path / "tool", args=[], elevate=True)
    with pytest.raises(ValueError):
        check.SecureRedirect().redirect_request(None, None, 302, "", {}, "http://example.invalid")
    install.assert_not_called()
    assert not list((tmp_path / "deps").iterdir())
