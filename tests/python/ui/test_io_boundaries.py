"""Regression tests for local tools and bounded artifact readers."""
import gc
import io
from pathlib import Path
import subprocess
import zipfile
import zlib

import numpy as np
import pytest

from taichi_forge.tools import _executables, _ngp_model, image, video
from taichi_forge_runtime.aot import _archive, _plan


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


def test_media_argv_and_cleanup(tmp_path, monkeypatch):
    from taichi_forge._main import TaichiMain
    from PIL import Image

    monkeypatch.chdir(tmp_path)
    calls = []
    monkeypatch.setattr(video, "get_ffmpeg_path", lambda: "/bin/ffmpeg")

    def run(argv, *, check, shell):
        assert isinstance(argv, list) and check and not shell
        calls.append(argv)
        if "paletteuse" in argv or "libx264" in argv:
            raise subprocess.CalledProcessError(1, argv)

    monkeypatch.setattr(video.subprocess, "run", run)
    name = "-input & file.mp4"
    TaichiMain().video_speed(["--input=" + name, "-s", "2"])
    video.crop_video(name, "-out.mp4", 0, 1, 0, 1)
    video.scale_video(name, "-out.mp4", 1, 1)
    for argv in calls:
        assert argv[argv.index("-i") + 1] == str(tmp_path / name)
        assert Path(argv[-1]).is_absolute()
    with pytest.raises(subprocess.CalledProcessError):
        video.mp4_to_gif(name, "out.gif", 24)
    assert not Path(calls[-2][-1]).parent.exists()
    frame = tmp_path / "frame.png"
    Image.new("RGB", (4, 4)).save(frame)
    with pytest.raises(subprocess.CalledProcessError):
        video.make_video([frame])
    assert not Path(calls[-1][calls[-1].index("-i") + 1]).parent.exists()
    assert frame.exists()


def test_video_checkpoints(tmp_path, monkeypatch):
    manager = video.VideoManager(tmp_path)
    checkpoints = []
    monkeypatch.setattr(manager, "make_video", lambda: checkpoints.append(manager.frame_counter))
    monkeypatch.setattr(video, "imwrite", lambda *args: None)
    manager.write_frames([np.zeros((4, 4, 3), np.uint8)] * 16)
    assert checkpoints == [4, 8, 16]


@pytest.mark.parametrize("source", range(1, 5))
@pytest.mark.parametrize("requested", range(5))
def test_decoded_view(tmp_path, source, requested):
    from PIL import Image

    gray = np.arange(15, dtype=np.uint8).reshape(3, 5)
    pixels = np.repeat(gray[:, :, None], source, axis=2)
    if source in (2, 4):
        pixels[:, :, -1] = 99
    path = str(tmp_path / "channels.png")
    Image.fromarray(pixels if source != 1 else gray).save(path)
    decoded = image.imread(path, requested)
    n = requested or source
    expected = np.repeat(gray[::-1].T[:, :, None], n, axis=2)
    if n in (2, 4):
        expected[:, :, -1] = 99 if source in (2, 4) else 255
    np.testing.assert_array_equal(decoded, expected)
    assert not decoded.base.flags.owndata
    view = decoded[1:, ::2, :]
    del decoded
    gc.collect()
    np.testing.assert_array_equal(view, expected[1:, ::2, :])
    view[:] = 42
    assert np.all(view == 42)
    with pytest.raises(ValueError):
        image.imread(path, 5)


def test_numeric_fixture(tmp_path):
    path = tmp_path / "model.npz"
    _ngp_model.sample(path)
    with _ngp_model.checkpoint(path, 65536, False) as load:
        assert load("poses").shape == (21, 3, 4)
        assert load("model.xyz_encoder.params").dtype == np.float16
    with pytest.raises(ValueError):
        with _ngp_model.checkpoint(path, 1, True):
            pytest.fail()
    with pytest.raises(ValueError):
        with _ngp_model.checkpoint(path.with_suffix(".npy"), 1, False):
            pytest.fail()


@pytest.mark.parametrize("array", [np.zeros((1, 3, 4)), np.zeros((21, 4, 3)), np.zeros((21, 3, 4), object)])
def test_numeric_header_rejection(array):
    stream = io.BytesIO()
    np.lib.format.write_array_header_1_0(stream, np.lib.format.header_data_from_array_1_0(array))
    stream.seek(0)
    stream.remaining = array.nbytes
    with pytest.raises(ValueError):
        _ngp_model._header(stream, "poses", 1)


def test_shared_expansion_budget(tmp_path, monkeypatch):
    data = bytes(4096)
    path = tmp_path / "test.tcm"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("a", data)
        archive.writestr("b", b"ok")
    budget = _archive.Budget(len(data) + 1)
    with _archive.Archive(path, budget=budget) as archive:
        assert archive.read("a") == data
        with pytest.raises(ValueError):
            archive.read("b")
    with _archive.Archive(path) as archive:
        assert archive.read("b") == b"ok"
    with pytest.raises(ValueError):
        _archive.Budget(10).decompress(zlib.compress(data))
    assert _archive.Budget(4096).decompress(zlib.compress(data)) == data
    for name in ("MAX_MEMBER", "MAX_INPUT", "MAX_TOTAL", "MAX_COUNT"):
        with monkeypatch.context() as local:
            local.setattr(_archive, name, 1)
            with pytest.raises(ValueError):
                _archive.Archive(path)


def test_plan_snapshot_and_retry(monkeypatch):
    text = '{"version":1,"operations":[{"kind":"kernel","entry":"k","arguments":["a"]}]}'
    with monkeypatch.context() as local:
        local.setattr(_plan, "_MAX_PLAN_BYTES", len(text) - 1)
        with pytest.raises(ValueError, match="large"):
            _plan.ExecutionPlan.from_json(text)
    with pytest.raises(ValueError, match="nesting"):
        _plan.ExecutionPlan.from_json("[" * 129 + "]" * 129)
    plan = _plan.ExecutionPlan.from_json(text)
    monkeypatch.setattr(_plan.json, "loads", lambda *args: pytest.fail("parsed twice"))

    class Module:
        def kernel(self, name):
            return name

    for _ in range(2):
        assert list(plan._kernel_argument_uses(Module())) == [("k", ("a",))]
