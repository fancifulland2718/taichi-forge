import json
import subprocess
import sys
import time
from zipfile import ZipFile

import taichi_forge as ti

from tests import test_utils


@test_utils.test(arch=ti.x64, offline_cache=False)
def test_aot_metadata_is_independent_of_wall_clock(tmp_path):
    (tmp_path / "copyadd.py").write_text(
        "import taichi_forge as ti\n"
        "@ti.kernel\n"
        "def run(x: ti.types.ndarray(ti.i32, ndim=1)):\n"
        "    for i in x:\n"
        "        x[i] += 7\n"
    )
    (tmp_path / "build.py").write_text(
        "import sys, taichi_forge as ti\n"
        "ti.init(arch=ti.x64, offline_cache=False)\n"
        "import copyadd\n"
        "for fmt in ('bc', 'bc-library'):\n"
        "    ti.aot.export_package(copyadd, sys.argv[1]+fmt, arch='x64', artifact_format=fmt, build_cache=False)\n"
    )

    def build(prefix):
        subprocess.run([sys.executable, "build.py", prefix], cwd=tmp_path, check=True)
        output = {}
        for fmt in ("bc", "bc-library"):
            with ZipFile(tmp_path / (prefix + fmt) / "code.tcm") as archive:
                output[fmt] = archive.read("metadata.tcb"), json.loads(archive.read("aot_metadata.json"))
        return output

    before = build("before")
    time.sleep(1.01)
    assert build("after") == before
    src = tmp_path / "copyadd.py"
    src.write_text(src.read_text().replace("ndim=1", "ndim=2").replace("for i in x", "for i in ti.grouped(x)"))
    changed = build("changed")
    for fmt in before:
        assert changed[fmt][1]["array_layout_sha256"] != before[fmt][1]["array_layout_sha256"]
