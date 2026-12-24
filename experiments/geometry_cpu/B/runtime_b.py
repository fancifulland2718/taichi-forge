"""Strict CPU-only Taichi Forge startup and provenance for queue B."""
from importlib import metadata
import os
import platform
import sys
import numpy as np
import scipy
import taichi_forge as ti

_ready = False


@ti.kernel
def _smoke(out: ti.types.ndarray(dtype=ti.f64, ndim=1)):
    for i in range(out.shape[0]):
        out[i] = ti.cast(i*i-3, ti.f64) * 0.25


def init():
    global _ready
    if _ready:
        if ti.lang.impl.current_cfg().arch != ti.cpu:
            raise RuntimeError("backend changed")
        return
    if metadata.version('taichi-forge') != '0.7.2':
        raise RuntimeError("requires taichi-forge==0.7.2")
    threads = int(os.environ.get("TI_CPU_MAX_NUM_THREADS", "1"))
    ti.init(arch=ti.cpu, default_fp=ti.f64, fast_math=False, enable_fallback=False,
            cpu_max_num_threads=threads, offline_cache=False)
    cfg = ti.lang.impl.current_cfg()
    if cfg.arch != ti.cpu or cfg.cpu_max_num_threads != threads:
        raise RuntimeError("unexpected CPU backend or thread budget")
    data = np.zeros(16, dtype=np.float64)
    _smoke(data)
    ti.sync()
    np.testing.assert_array_equal(data, (np.arange(16)**2-3)*.25)
    _ready = True


def info():
    init()
    cfg = ti.lang.impl.current_cfg()
    return {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "taichi_forge": metadata.version("taichi-forge"),
        "module": ti.__file__,
        "frontend_version": list(ti.__version__),
        "runtime": '.'.join(str(getattr(ti._lib.core, 'get_version_'+k)())
                            for k in ('major','minor','patch')),
        "arch": str(cfg.arch),
        "threads": cfg.cpu_max_num_threads,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "affinity": sorted(os.sched_getaffinity(0)),
        "smoke": "16 exact f64 values (i^2 - 3) / 4 read back"
    }


if __name__ == '__main__':
    import json
    print(json.dumps(info(), ensure_ascii=False))
