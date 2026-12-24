import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("kind", ["scalar", "vector", "matrix", "struct"])
@pytest.mark.parametrize("reinitialize", [False, True])
def test_field_access_after_reset(kind, reinitialize):
    _run_probe(kind, str(int(reinitialize)))


@pytest.mark.parametrize("kind", ["vector", "matrix", "struct"])
def test_saved_field_element_after_tree_destroy(kind):
    _run_probe(kind, "destroy")


@pytest.mark.parametrize("reinitialize", [False, True])
def test_saved_snode_after_reset(reinitialize):
    _run_probe("snode", str(int(reinitialize)))


def _run_probe(kind, action):
    # Keep a regression to native use-after-free from killing the pytest worker.
    probe = Path(__file__).with_name("field_runtime_error_probe.py")
    result = subprocess.run(
        [sys.executable, str(probe), kind, action],
        env={**os.environ, "TI_WANTED_ARCHS": "cpu"},
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert result.returncode == 0, result.stdout + result.stderr
