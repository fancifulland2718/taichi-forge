"""Execute the actual release step against a local gh fixture."""
import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml


@pytest.mark.parametrize("target", ["linux", "windows"])
def test_release_boundary(target, tmp_path):
    workflow = f"build_llvm20_{target}.yml"
    source = (Path(__file__).parents[2] / ".github/workflows" / workflow).read_text()
    doc = yaml.safe_load(source)
    jobs = doc["jobs"]
    assert not doc["permissions"] and "workflow_dispatch" in doc[True]
    assert "secrets." not in source and "RELEASE_PAT" not in source
    assert re.fullmatch("[0-9a-f]{40}", doc["env"]["LLVM_COMMIT"])
    assert 'test "$(git rev-parse HEAD)" = "$LLVM_COMMIT"' in source
    assert jobs["build"]["permissions"] == {"contents": "read"}
    if target == "linux":
        assert len(re.findall("@sha256:[a-f0-9]{64}", jobs["build"]["container"]["image"])) == 2
    assert jobs["provenance"]["needs"] == "build"
    assert jobs["provenance"]["permissions"]["attestations"] == "write"
    for job in jobs.values():
        for step in job["steps"]:
            if "uses" in step:
                assert re.fullmatch(r"actions/[\w-]+@[a-f0-9]{40}", step["uses"])
    publish = jobs["publish"]
    assert publish["environment"] == "llvm-release" and publish["needs"] == "provenance"
    assert publish["permissions"] == {"actions": "read", "attestations": "read", "contents": "write"}
    step, = publish["steps"]
    script = step["run"]
    assert "vars.LLVM_APPROVED_WORKFLOW_SHA" in step["env"]["APPROVED"]
    fixture = """
gh() {
  case "$1 $2" in
    "run download") printf original > "$ZIP";;
    "attestation verify")
      [[ $3 = "$ZIP" && $* = *"-R $GITHUB_REPOSITORY"* &&
         $* = *"--source-digest $GITHUB_SHA"* &&
         $* = *"--signer-digest $GITHUB_SHA"* &&
         $* = *"--signer-workflow $GITHUB_REPOSITORY/.github/workflows/$WORKFLOW"* &&
         $* = *"--source-ref refs/heads/master"* && "$VALID" = yes ]];;
    "release view") return 0;;
    "release upload") sha256sum -c "$ZIP.sha256.txt" && touch published;;
    *) return 1;;
  esac
}
"""
    bash = "bash" if os.name != "nt" else "C:/Program Files/Git/bin/bash.exe"
    env = dict(PATH=os.environ["PATH"], WORKFLOW=workflow, GITHUB_RUN_ID="7",
               GITHUB_SHA="a"*40, APPROVED="a"*40, GITHUB_REF="refs/heads/master",
               GITHUB_REPOSITORY="fancifulland2718/taichi-forge", ZIP="package.zip", VALID="yes")
    if os.name == "nt":
        env["SystemRoot"] = os.environ["SystemRoot"]
    for change in ({"APPROVED": ""}, {"APPROVED": "b"*40}, {"GITHUB_REPOSITORY": "other/fork"},
                   {"GITHUB_REF": "refs/heads/test"}, {"VALID": "no"}, {"WORKFLOW": "other.yml"}, {}):
        result = subprocess.run([bash, "--noprofile", "--norc", "-c", fixture + script],
                                env={**env, **change}, cwd=tmp_path)
        assert (result.returncode == 0) == (not change)
        assert (tmp_path / "published").exists() == (not change)
