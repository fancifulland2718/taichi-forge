"""Strict Forge CPU runtime for queue C. No backend fallback."""
import importlib.metadata as metadata
import json
import os
import platform
import sys
import time
from pathlib import Path
import numpy as np
import scipy
import taichi_forge as ti


@ti.kernel
def _roundtrip(x: ti.types.ndarray(dtype=ti.f64, ndim=1)):
    for j in range(x.shape[0]):
        x[j] = x[j] * 2. + ti.cast(j, ti.f64)


def init(debug=False):
    threads = int(os.environ.get("TI_CPU_MAX_NUM_THREADS", "1"))
    versions = {p: metadata.version(p) for p in ("taichi-forge","taichi-forge-runtime")}
    if set(versions.values()) != {"0.7.2"}:
        raise RuntimeError(versions)
    t0 = time.perf_counter_ns()
    ti.init(arch=ti.cpu, enable_fallback=False, default_fp=ti.f64,
            fast_math=False, cpu_max_num_threads=threads, debug=debug,
            offline_cache=False)
    t1 = time.perf_counter_ns()
    cfg = ti.lang.impl.current_cfg()
    if cfg.arch != ti.cpu or cfg.cpu_max_num_threads != threads or cfg.fast_math:
        raise RuntimeError(f"unexpected CPU settings {cfg.arch} {cfg.cpu_max_num_threads} {cfg.fast_math}")
    src = np.array([1., 2., -3., 4.], np.float64)
    _roundtrip(src)
    ti.sync()
    t2 = time.perf_counter_ns()
    np.testing.assert_array_equal(src, [2., 5., -4., 11.])
    manifest = ti.runtime_contract_manifest()
    return {**versions, "source_id": manifest["runtime"]["source_id"], "ti_version": list(ti.__version__),
            "ti_path": ti.__file__, "runtime_path": str(metadata.distribution("taichi-forge-runtime").locate_file("taichi_forge_runtime")),
            "arch": str(cfg.arch), "fallback": False, "offline_cache": bool(cfg.offline_cache),
            "threads": int(cfg.cpu_max_num_threads),
            "numpy": np.__version__, "scipy": scipy.__version__, "python": platform.python_version(),
            "executable": sys.executable, "platform": platform.platform(),
            "affinity": sorted(os.sched_getaffinity(0)), "init_ns": t1 - t0, "check_first_call_sync_ns": t2 - t1,
            "blas": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS")},
            "readback": src.tolist(), "fast_math": False}


if __name__ == "__main__":
    print(json.dumps(init(), indent=2))
