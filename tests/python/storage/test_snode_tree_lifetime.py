from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("scenario", ["destroy", "builder_reset", "builder_reinit"])
def test_retired_nodes_and_builders(scenario):
    probe = Path(__file__).with_name("snode_tree_lifetime_probe.py")
    result = subprocess.run([sys.executable, str(probe), scenario], capture_output=True, text=True, timeout=45)
    assert result.returncode == 0, result.stdout + result.stderr
