"""Reject unrelated runtime artifacts before linking a Linux CPU CI shim."""
import json
import os
from pathlib import Path
import re
import subprocess

from scripts.release_github import checked_run, require_job


def verify_inputs(record, run, run_id, head):
    native = record["commit"]
    if (record["schema"] != 1 or record["platform"] != "linux"
            or record["run_id"] != run_id or native != run["head_sha"]
            or not re.fullmatch(r"[0-9a-f]{40}", native)):
        raise ValueError("Linux runtime build record differs from the selected producer")
    # Native bindings (including taichi/python) affect the runtime export
    # closure. Unknown inputs conservatively require a fresh runtime.
    changed = subprocess.check_output([
        "git", "diff", "--no-renames", "--name-only", "-z", native, head,
    ]).split(b"\0")
    ci_only = {
        b".github/workflows/testing.yml", b".github/workflows/pull_request.yml",
        b".github/workflows/publish_pypi.yml",
        b"scripts/ci_candidate.py", b"packaging/constraints/shim-matrix.json",
    }
    unsafe = [
        os.fsdecode(name) for name in changed if name and name not in ci_only
        and not name.startswith((b"tests/python/", b"tests/release/", b"docs/", b"ci/host-tests/"))
        and not (name.startswith((b"python/taichi_forge/", b"python/taichi_forge_build/")) and name.endswith(b".py"))
    ]
    if unsafe:
        raise ValueError(f"Build a runtime from this checkout; changed inputs: {unsafe[:5]}")
    print(f"Linux runtime {native} (run {run_id}); shim checkout {head}")


if __name__ == "__main__":
    repo = os.environ["GITHUB_REPOSITORY"]
    run_id = os.environ["RUNTIME_RUN"]
    run = checked_run(repo, run_id, "publish_runtime_pypi.yml")
    require_job(repo, run_id, "Linux runtime wheel")
    record = json.loads(Path("runtime-wheel/build-info-linux.json").read_text(encoding="utf-8"))
    verify_inputs(record, run, run_id, os.environ["GITHUB_SHA"])
