from pathlib import Path
from runpy import run_path

import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_identity_consumers():
    example = run_path(str(Path(ti.__file__).parent / "examples/features/surface_identity.py"))
    separate, merged = example["layers"]()
    assert separate[1] == 3 and merged[1] == 0
    assert example["seam"]() < 1e-5
