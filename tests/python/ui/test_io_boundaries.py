"""Regression tests for local tools and bounded artifact readers."""
from pathlib import Path

import pytest

from taichi_forge.tools import _executables


def test_no_format_service():
    assert not (Path(__file__).resolve().parents[3] / "misc" / "format_server.py").exists()


def test_tool_resolution(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path))
    for name in ("ffmpeg", "nvidia-smi", "lsb_release", "glewinfo", "spirv-val"):
        for ext in ("", ".exe"):
            path = tmp_path / (name + ext)
            path.touch()
            path.chmod(0o755)
        monkeypatch.setattr(_executables, "_roots", lambda: (Path("."), tmp_path))
        try:
            with pytest.raises(FileNotFoundError):
                _executables.executable(name)
        finally:
            _executables._installed.cache_clear()
