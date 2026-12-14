"""Write small synthetic review cases. No application assets are needed."""

import argparse
from pathlib import Path

import numpy as np
from benchmarks.geometry_ray_boundary import endpoint_families
from benchmarks.geometry_replay import export
from benchmarks.geometry_consumers import synthetic


def example(index, shift):
    tri, o, d = dict(endpoint_families())[shift]
    x = tri[index]
    return dict(
        xyz=x,
        faces=np.array([[0, 1, 2]], np.int32),
        mapping=np.arange(3, dtype=np.int32),
        source=np.array([17], np.int32),
        attributes=np.array([[0, 0], [1, 0], [0, 1]], np.float32),
        queries=o[index : index + 1],
        directions=d[index : index + 1],
        limits=np.array([[0, 1]], np.float32),
        light=d[index : index + 1],
        shadow_limits=np.array([[1, 1]], np.float32),
        query_ids=np.array([index], np.int32),
        expected=np.array([[17, 1, 1, 0.25, 0.5, 1]], np.float32),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    dst = p.parse_args().directory
    dst.mkdir(parents=True, exist_ok=True)
    for name, index, shift in (("normal", 0, "shift0"), ("cpu-first", 0, "shift13"), ("gpu-first", 9, "shift13")):
        export(dst / (name + ".npz"), example(index, shift))
    for kind in ("contact", "rays"):
        export(dst / (kind + ".npz"), synthetic(kind))
