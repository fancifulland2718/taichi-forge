"""A different runtime may serve a new checkout only for known non-native edits."""
from pathlib import Path
import subprocess

import pytest

from scripts.ci_candidate import verify_inputs


@pytest.mark.parametrize("native_path", ["taichi/python/binding.cpp", "python/taichi_forge_build/native.cpp"])
def test_candidate_uses_producer_record_and_native_inputs(tmp_path, monkeypatch, native_path):
    monkeypatch.chdir(tmp_path)
    subprocess.run(["git", "init", "-q"], check=True)

    def commit(path):
        source = Path(path)
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text(path)
        subprocess.run(["git", "add", "."], check=True)
        subprocess.run(["git", "-c", "user.name=CI", "-c", "user.email=ci@example.invalid",
                        "commit", "-qm", "fixture"], check=True)
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()

    native = commit("taichi/program/first.cpp")
    run = {"head_sha": native}
    record = {"schema": 1, "platform": "linux", "run_id": "123", "commit": native}
    verify_inputs(record, run, "123", native)
    shim = commit("python/taichi_forge/frontend.py")
    verify_inputs(record, run, "123", shim)
    verify_inputs(record, run, "123", commit("python/taichi_forge_build/cache.py"))
    with pytest.raises(ValueError, match="producer"):
        verify_inputs(record, run, "456", shim)
    with pytest.raises(ValueError, match="changed inputs"):
        verify_inputs(record, run, "123", commit(native_path))
