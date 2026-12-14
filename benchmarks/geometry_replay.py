"""Portable failing-query snapshots, without Python objects, BVH state or solver assets."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import taichi_forge as ti

from benchmarks.geometry_consumers import check, evaluate, synthetic


def _digest(a):
    return sha256(np.asarray(a, dtype="<i4").tobytes()).hexdigest()


def _arrays(frame):
    per_query = ["query_ids", "queries", "expected"]
    per_query += ["directions", "limits", "light", "shadow_limits"] if "directions" in frame else ["loads"]
    return per_query


def export(path, frame, ids=None):
    """Keep every potential blocker and tie. Only subset the query axis."""
    names = _arrays(frame)
    qids = frame["query_ids"]
    keep = np.arange(len(qids))
    if ids is not None:
        index = {int(i): row for row, i in enumerate(qids)}
        keep = np.array([index[int(i)] for i in ids], np.int64)
    values = {k: frame[k] for k in ("xyz", "mapping", "faces", "source", "attributes")}
    values.update({k: frame[k][keep] for k in names})
    validate(values)
    np.savez_compressed(path, **values, version=np.int32(1), mapping_sha256=_digest(values["mapping"]))


def validate(frame):
    n, m, q = map(lambda name: len(frame[name]), ("xyz", "faces", "queries"))
    if min(n, m, q) == 0:
        raise ValueError("empty snapshot")
    rays = "directions" in frame
    shapes = dict(
        xyz=(n, 3),
        mapping=(n,),
        faces=(m, 3),
        source=(m,),
        attributes=(n, 2 if rays else 3),
        query_ids=(q,),
        queries=(q, 3),
        expected=(q, 6 if rays else 8),
    )
    if rays:
        shapes.update(directions=(q, 3), limits=(q, 2), light=(q, 3), shadow_limits=(q, 2))
    else:
        shapes["loads"] = (q, 3)
    for name, shape in shapes.items():
        a = frame[name]
        dtype = np.int32 if name in ("source", "query_ids", "mapping", "faces") else np.float32
        allowed = (np.float32, np.float64) if name == "expected" else (dtype,)
        if a.dtype not in allowed or a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f"{name}: expected {allowed} {shape}, received {a.dtype} {a.shape}")
    if not np.array_equal(np.sort(frame["mapping"]), np.arange(n)):
        raise ValueError("mapping is not a permutation")
    if frame["faces"].min() < 0 or frame["faces"].max() >= n:
        raise ValueError("logical vertex out of range")
    for name in ("query_ids", "source"):
        a = frame[name]
        if a.min() < 0 or len(np.unique(a)) != len(a):
            raise ValueError(f"invalid {name}")


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        if archive["version"].item() != 1:
            raise ValueError("unsupported snapshot version")
        if _digest(archive["mapping"]) != archive["mapping_sha256"].item():
            raise ValueError("mapping digest mismatch (logical vertex to physical storage)")
        frame = {k: archive[k] for k in (*_arrays(archive), "xyz", "mapping", "faces", "source", "attributes")}
    validate(frame)
    return frame


def replay(path, precision="r4"):
    frame = load(path)
    actual, report = evaluate(frame, precision=precision)
    check(frame, actual, report)
    return report


def boundary_frame():
    """A translated ray in the plane, an offset parallel ray, and closed shared edges."""
    b, c = np.array([[-450, 396, 447], [813, -875, 527]], np.float32) / 1024
    xyz = np.array([np.zeros(3), b, c, -c], np.float32)
    v = b + c
    p = b / 2 + c / 4 - v
    d = np.array([0.25, 0.5, -1.0], np.float32)
    edge = b / 2 - d
    rays = np.array([v, v, d, -2 * d, d], np.float32)
    intervals = np.array(
        [[0, 2], [0, 2], [1, 1], [-0.5, -0.5], [0, np.nextafter(np.float32(1), np.float32(0))]], np.float32
    )
    origins = np.array([p, p + [0, 0, 2**-10], edge, edge, edge], np.float32)
    expected = np.zeros((5, 6), np.float32)
    expected[:, 0] = -1
    front = float(np.cross(b.astype(float), c.astype(float)) @ d < 0)
    expected[2] = [17, 1, front, 0.5, 0, 1]
    expected[3] = [17, -0.5, 1 - front, 0.5, 0, 1]
    return dict(
        xyz=xyz,
        faces=np.array([[0, 1, 2], [1, 0, 3], [0, 0, 1], [2, 1, 0]], np.int32),
        source=np.array([17, 23, 38, 76], np.int32),
        mapping=np.arange(4, dtype=np.int32),
        queries=origins,
        query_ids=np.arange(5, dtype=np.int32),
        directions=rays,
        light=rays,
        limits=intervals,
        shadow_limits=intervals,
        attributes=np.array([[0, 0], [1, 0], [0, 1], [0, -1]], np.float32),
        expected=expected,
    )


def exercise(directory):
    directory.mkdir(exist_ok=True, parents=True)
    paths = []
    for kind in ("rays", "contact"):
        data = synthetic(kind)
        path = directory / (kind + ".npz")
        export(path, data)
        subset = directory / (kind + "-subset.npz")
        selected = [63, 10, 77, 3]
        export(subset, load(path), selected)
        reduced = load(subset)
        for k in _arrays(data):
            np.testing.assert_array_equal(reduced[k], data[k][selected])
        for k in ("source", "mapping", "faces"):
            np.testing.assert_array_equal(reduced[k], data[k])
        paths.extend([path, subset])
    edge = directory / "closed-edge.npz"
    export(edge, boundary_frame())
    paths.append(edge)
    bad = directory / "bad-map.npz"
    with np.load(paths[1], allow_pickle=False) as source:
        invalid = dict(source)
    invalid["mapping"][[0, 1]] = invalid["mapping"][[1, 0]]
    np.savez_compressed(bad, **invalid)
    try:
        load(bad)
    except ValueError as exc:
        assert "mapping digest mismatch" in str(exc)
        print("expected rejection", exc, flush=True)
    else:
        raise AssertionError("corrupt permutation accepted")
    # A bad mapping already present during export has a valid digest.
    # The application reference should still locate the original failed row.
    sem = directory / "wrong-winding.npz"
    export(sem, invalid)
    for backend in ("cpu", "cuda", "vulkan"):
        subprocess.run([sys.executable, __file__, "check", backend, *paths, "--negative", sem], check=True)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="cmd", required=True)
    demo = commands.add_parser("demo")
    demo.add_argument("directory", type=Path)
    pack = commands.add_parser("pack")
    pack.add_argument("input", type=Path)
    pack.add_argument("output", type=Path)
    pack.add_argument("--ids", type=int, nargs="+")
    run = commands.add_parser("check")
    run.add_argument("arch", choices=["cpu", "cuda", "vulkan"])
    run.add_argument("files", type=Path, nargs="+")
    run.add_argument("--negative", type=Path)
    run.add_argument("--strict", action="store_true")
    run.add_argument("--precision", choices=["r4", "mixed", "full", "candidate"], default="r4")
    args = parser.parse_args()
    if args.cmd == "demo":
        exercise(args.directory)
    elif args.cmd == "pack":
        with np.load(args.input, allow_pickle=False) as raw:
            if "version" in raw:
                export(args.output, load(args.input), args.ids)
            else:
                export(args.output, raw, args.ids)
    else:
        arch = getattr(ti, args.arch)
        ti.init(arch=arch, enable_fallback=False, offline_cache=False, fast_math=not args.strict)
        assert ti.cfg.arch == arch
        for path in args.files:
            print(args.arch, path.name, json.dumps(replay(path, args.precision)), flush=True)
        if args.negative:
            try:
                replay(args.negative)
            except AssertionError as exc:
                assert "query 63, column 2" in str(exc), str(exc)
                print("expected winding error", exc, flush=True)
            else:
                raise AssertionError("failed to detect reversed winding")


if __name__ == "__main__":
    main()
