"""Shared CPU startup and append-only evidence helpers for queue F."""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from functools import lru_cache
import importlib.metadata as md
import json
import os
import platform
import resource
import sys
import numpy as np
import scipy
import taichi_forge as ti

ROOT = Path(__file__).resolve().parent
DEV = (17, 43, 89, 149, 233)
HELD = (379, 613)



def utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def verify_seed(seed):
    if seed not in DEV + HELD:
        raise ValueError('unknown matrix seed')


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def revision(label, *files):
    h = sha256()
    for path in sorted(files):
        data = (ROOT / path).read_bytes()
        h.update(path.encode())
        h.update(data)
    return label + '-' + h.hexdigest()[:12]


@ti.kernel
def _start(x: ti.types.ndarray(dtype=ti.f64, ndim=1)):
    for i in range(x.shape[0]):
        x[i] = 1.5 * x[i] + 2.


@lru_cache(None)
def start():
    nt = int(os.getenv('TI_CPU_MAX_NUM_THREADS', 1))
    assert md.version('taichi-forge') == md.version('taichi-forge-runtime') == '0.7.2'
    ti.init(arch=ti.cpu, enable_fallback=False, cpu_max_num_threads=nt,
            default_fp=ti.f64, offline_cache=False, fast_math=False)
    cfg = ti.lang.impl.current_cfg()
    assert cfg.arch == ti.cpu and cfg.cpu_max_num_threads == nt
    x = np.arange(-4, 4, dtype='f8')
    y = x * 1.5 + 2.
    _start(x)
    ti.sync()
    assert np.array_equal(x, y)
    info = dict(utc=utc(), python=sys.version, executable=sys.executable,
                platform=platform.platform(), backend=str(cfg.arch),
                threads=nt, affinity=sorted(os.sched_getaffinity(0)),
                packages={p: md.version(p) for p in ('taichi-forge', 'taichi-forge-runtime',
                                                    'numpy', 'scipy', 'potpourri3d')},
                module=ti.__file__, runtime=ti._lib.core.__file__,
                frontend=list(ti.__version__), numpy=np.__file__, scipy=scipy.__file__,
                smoke_readback=x.tolist(), offline_cache=False, fast_math=False,
                default_fp='f64')
    print('CPU readback', x.tolist(), cfg.arch, nt, flush=True)
    return info


def append(path, entry):
    assert entry['status'] in ('pass', 'fail', 'partial', 'blocked', 'unrun')
    assert all(k in entry for k in ('case_id', 'backend', 'revision', 'status', 'evidence'))
    line = json.dumps(dict(utc=utc(), **entry), default=json_convert, allow_nan=False)
    with open(ROOT / path, 'a', encoding='utf-8') as f:
        f.write(line + '\n')
        f.flush()
        os.fsync(f.fileno())


def json_convert(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x).__name__)


def records(path):
    path = ROOT / path
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


if __name__ == '__main__':
    info = start()
    with open(ROOT/'environment.json', 'x') as f:
        json.dump(info, f, indent=2)
