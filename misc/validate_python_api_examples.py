"""Run pinned Taichi 1.7.4 numerical examples on CPU without their GUI.

Requires NumPy and the selected package. Fetch upstream v1.7.4 into this
repository first; this script reads that immutable Git object without a network
request. It preserves the numerical kernels and original problem sizes.
"""

import argparse
from pathlib import Path
import runpy
import subprocess
import tempfile


UPSTREAM_COMMIT = "53fd5f9d299b82ad4c6f2382a5a15e4d364b525b"
REPO = Path(__file__).resolve().parents[1]

JACOBIAN_CHECK = """
expected = np.outer(np.sin(np.arange(N_loss) / 16 * np.pi), np.sin(np.arange(N_param) / 16 * np.pi))
np.testing.assert_allclose(jacobian_fwd, expected, atol=2e-6, rtol=2e-6)
np.testing.assert_allclose(jacobian_rev, expected, atol=2e-6, rtol=2e-6)
print({"example": "jacobian", "shape": expected.shape,
       "fwd_max_abs_error": float(np.max(np.abs(jacobian_fwd - expected))),
       "rev_max_abs_error": float(np.max(np.abs(jacobian_rev - expected)))})
"""

MPM_CHECK = """
import numpy as np
initial_x = x.to_numpy()
for step in range(10):
    substep()
    positions, velocities, jacobians, masses = x.to_numpy(), v.to_numpy(), J.to_numpy(), grid_m.to_numpy()
    assert all(np.isfinite(a).all() for a in (positions, velocities, jacobians, masses))
    np.testing.assert_allclose(masses.sum(), n_particles * p_mass, rtol=2e-5)
    assert np.all((positions > 0) & (positions < 1))
    assert np.all(jacobians > 0)
assert np.mean(positions[:, 1] - initial_x[:, 1]) < 0
print({"example": "mpm88", "particles": n_particles, "steps": 10,
       "mass": float(masses.sum()), "expected_mass": n_particles * p_mass,
       "mean_vertical_displacement": float(np.mean(positions[:, 1] - initial_x[:, 1]))})
"""


def run_example(name, package):
    directory = "autodiff" if name == "jacobian" else "simulation"
    source = subprocess.check_output(
        ["git", "show", f"{UPSTREAM_COMMIT}:python/taichi/examples/{directory}/{name}.py"],
        cwd=REPO,
        text=True,
    )
    if name == "jacobian":
        source = source.replace("import matplotlib.pyplot as plt\n", "")
        source = source.split("plt.subplot(121)")[0].replace("ti.init()", "ti.init(arch=ti.cpu)")
        check = JACOBIAN_CHECK
    else:
        source = source.split("gui = ti.GUI(")[0].replace("ti.init(arch=ti.gpu)", "ti.init(arch=ti.cpu)")
        check = MPM_CHECK
    source = source.replace("import taichi as ti", f"import {package} as ti")
    # Kernels must have an on-disk source while Taichi inspects their definitions.
    with tempfile.TemporaryDirectory(prefix="taichi-public-api-") as directory:
        path = Path(directory) / f"{name}.py"
        path.write_text(source + check, encoding="utf-8")
        runpy.run_path(str(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", choices=("taichi", "taichi_forge"), default="taichi_forge")
    parser.add_argument("--example", choices=("jacobian", "mpm88", "all"), default="all")
    args = parser.parse_args()
    print(f"upstream={UPSTREAM_COMMIT} package={args.package}")
    for example in ("jacobian", "mpm88") if args.example == "all" else (args.example,):
        run_example(example, args.package)
