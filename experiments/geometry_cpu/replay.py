"""Run isolated CPU examples and optional focused regressions from this snapshot."""
import argparse
import importlib.metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
# Logical ID -> (local source directory, example, regression modules)
CASES = {
    'G2': ('A', 'examples.fused', ''),
    'C8': ('A', 'examples.plate', ''),
    'C1': ('B', 'examples.c1_min', 'checks.case_c1_solvers checks.case_c1_packed checks.case_wide_ids'),
    'G1': ('C', 'examples.knn', 'checks.case_knn checks.case_g1_native'),
    'G7': ('C', 'examples.icp', 'checks.case_icp'),
    'G10': ('C', 'examples.tsdf', 'checks.case_tsdf'),
    'C2': ('F', 'c2.example', 'c2.case_heat'),
    'C5': ('F', 'c5.example', 'c5.case_sampling'),
    'G8': ('F', 'g8.example', 'g8.case_voxels'),
}
# Libraries needed by the native checks in B. Other queues compile on demand.
NATIVE = {
    'C1': (('island', 'c1/island.cpp'), ('wide_names', 'c1/wide_native.cpp')),
}


def run(key, tests):
    queue, example, suites = CASES[key]
    with tempfile.TemporaryDirectory(prefix="forge-replay-") as folder:
        cwd = Path(folder) / queue
        shutil.copytree(ROOT / queue, cwd, ignore=shutil.ignore_patterns(
            "__pycache__", "*.so", "scratch", "work", "build", ".tmp"))
        env = os.environ.copy()
        for var in ("PYTHONPATH", "PYTHONHOME", "PYTHONOPTIMIZE", "TI_ARCH"):
            env.pop(var, None)
        env.update(HOME=folder, TMPDIR=folder, XDG_CACHE_HOME=folder,
                   PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
                   TI_CPU_MAX_NUM_THREADS="1", TI_OFFLINE_CACHE="0",
                   OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
        def call(*args):
            subprocess.run(args, cwd=cwd, env=env, check=True)
        for target, source in NATIVE.get(key, ()):
            (cwd / "build").mkdir(exist_ok=True)
            call("g++", "-std=c++17", "-O3", "-fPIC", "-shared", "-ffp-contract=off",
                 "-fno-fast-math", source, "-o", "build/" + target + ".so")
        print("Example", key, example, flush=True)
        call(sys.executable, "-m", example)
        if tests and suites:
            print("Checks", key, suites, flush=True)
            call(sys.executable, "-m", "unittest", "-v", *suites.split())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("items", nargs="*", help="IDs to run (default: all). " + ", ".join(CASES))
    parser.add_argument("--tests", action="store_true", help="also run the regression checks")
    args = parser.parse_args()
    for name in ("taichi-forge", "taichi-forge-runtime"):
        if importlib.metadata.version(name) != "0.7.2":
            parser.error(f"expected {name} 0.7.2")
    items = list(dict.fromkeys(k.upper() for k in args.items)) or list(CASES)
    if any(k not in CASES for k in items):
        parser.error("choose from " + ", ".join(CASES))
    for key in items:
        run(key, args.tests)
    print("Passed", len(items), "examples", flush=True)


if __name__ == "__main__":
    main()
