"""Bootstrap for isolated CPU checks."""
import datetime
from importlib import metadata
import os
import platform
import sys
import numpy as np
import scipy


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat().replace('+00:00','Z')


def start():
    import taichi_forge as ti
    n = int(os.getenv('TI_CPU_MAX_NUM_THREADS', '1'))
    versions = {k:metadata.version(k) for k in ['taichi-forge','taichi-forge-runtime']}
    if set(versions.values()) != {'0.7.2'}:
        raise RuntimeError(f'Unsupported Forge components {versions}')
    ti.init(arch=ti.cpu, enable_fallback=False, cpu_max_num_threads=n, offline_cache=False,
            fast_math=False, default_fp=ti.f64)
    cfg = ti.lang.impl.current_cfg()
    if cfg.arch != ti.cpu or cfg.fast_math or cfg.cpu_max_num_threads != n or cfg.offline_cache:
        raise RuntimeError('Unexpected CPU backend settings')
    return dict(utc=utc(), versions=versions, module=str(ti.__file__),
                python=platform.python_version(), executable=sys.executable,
                scipy=scipy.__version__, numpy=np.__version__, device=str(cfg.arch),
                cpu_threads=n, affinity=sorted(os.sched_getaffinity(0)), cache=False, fast_math=False,
                platform=platform.platform(), backend='ti.cpu', default_float='f64')
