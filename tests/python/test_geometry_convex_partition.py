import numpy as np
from taichi_forge.geometry._core import homogeneous as exact
import pytest
import taichi_forge as ti
from tests import test_utils

pytest.importorskip("scipy")
from scipy.spatial import ConvexHull

from benchmarks.geometry_convex_partition import fixture, host_distance, pin_sweep, sweep, windows
from taichi_forge.geometry._processing.acd import partition
from taichi_forge.examples.features.surface_moments import integrate


def cook(v, t, limit=8, **kw):
    return partition(ti.geometry.SurfaceTopology(len(v), t), v, max_pieces=limit, **kw)


def check(v, t, result, n):
    assert result.status == "accepted", result.reason
    assert len(result.pieces) == n
    assert {i for piece in result.pieces for i in piece.source_faces} == set(range(len(t)))
    volume = 0.0
    for piece in result.pieces:
        x = piece.vertices
        topo = ti.geometry.SurfaceTopology(len(x), piece.triangles)
        assert topo.diagnostics.components[0].volume_applicable
        hull = ConvexHull(x)
        assert hull.volume > 0 and not x.flags.writeable
        assert integrate(topo, x).volume == pytest.approx(hull.volume, rel=1e-12, abs=1e-19)
        for i, sign in piece.cuts:
            a, b, c = v[t[i]]
            assert np.min(sign * ((x - a) @ np.cross(b - a, c - a))) >= -1.0e-17
        volume += hull.volume
    assert volume == pytest.approx(
        integrate(ti.geometry.SurfaceTopology(len(v), t), v).volume, rel=1.0e-12, abs=1.0e-19
    )


@pytest.mark.parametrize("kind,n", [("hole", 4), ("skew", 4), ("slot", 3)])
def test_closed_channels(kind, n):
    v, t = fixture(kind)
    source = v.copy()
    for strategy in ["first", "cost"]:
        result = cook(v, t, n, strategy=strategy, max_error=1e-10)
        check(v, t, result, n)
        assert not result.merged
        for offset in [(0.0, 0.0), (0.32e-3, -0.16e-3)]:
            for radius in (0.00075, 0.0011):
                for margin in (0.0, 0.00005):
                    pin = pin_sweep(kind, result.pieces, offset, radius, margin)
                    assert pin["false_hits"] == pin["misses"] == 0
                    assert pin["radial_m"] == pytest.approx(pin["expected_m"], abs=1.0e-16)
                    if offset == (0.0, 0.0) and margin == 0.0:
                        assert pin["first_um"] == (None if radius < 0.001 else -5000)
        for positions, expected in sweep(kind):
            distances = host_distance(result.pieces, positions)
            np.testing.assert_allclose(distances, expected, rtol=0, atol=2e-16)
            for radius in [0.00075, 0.0011]:
                np.testing.assert_array_equal(distances <= radius, expected <= radius)
    np.testing.assert_array_equal(v, source)
    rng = np.random.default_rng(15)
    order = rng.permutation(len(v))
    x, u = v[order], np.argsort(order)[np.roll(rng.permutation(t), 1, axis=1)]
    check(x, u, cook(x, u, n, max_error=1e-10), n)


def test_three_pieces_and_optimistic_global_budget():
    v, t = fixture()
    a = cook(v, t, 3)
    assert a.status == "inconclusive" and not a.pieces
    b = cook(v, t, 4)
    # Four material witnesses. Any one hull covering a pair would cover
    # a midpoint strictly inside the required clearance cylinder.
    pts = 0.00102 * np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]])
    a1, a2 = np.triu_indices(4, 1)
    assert np.max(np.linalg.norm(0.5 * (pts[a1] + pts[a2]), axis=1)) < 0.00075
    inside = np.stack([host_distance([p], pts) == 0 for p in b.pieces])
    assert np.all(inside.sum(axis=1) == 1) and np.all(inside.sum(axis=0) == 1)
    assert host_distance(b.pieces, np.zeros((1, 3)))[0] == pytest.approx(0.001)
    c = cook(v, t, 1, max_error=0.01)
    assert c.merged and len(c.pieces) == 1
    assert host_distance(c.pieces, np.zeros((1, 3)))[0] == 0
    assert pin_sweep("hole", c.pieces)["false_hits"] == 401
    assert cook(v, t, max_nodes=1).status == "inconclusive"


def test_many_loops_taper_and_convex():
    v, t = windows(4)
    check(v, t, cook(v, t, 7), 7)
    v, t = fixture()
    v[8:, :2] *= 0.5
    check(v, t, cook(v, t, 4, max_error=1e-10), 4)
    d = ti.geometry.SurfaceData.box([1, 2, 3])
    result = cook(d.positions, d.triangles, 1, max_nodes=1)
    assert result.nodes == 1
    check(d.positions, d.triangles, result, 1)


def test_bad_input_and_ambiguous_support():
    v, t = fixture()
    for bad in [t[::-1, ::-1], t[:-1], np.vstack((t, t[0])), np.vstack((t[0, ::-1], t[1:]))]:
        assert cook(v, bad).status == "rejected"
    x = v.copy()
    x[1] = x[0]
    assert cook(x, t).status == "rejected"
    x = v.copy()
    x[4] = (x[0] + x[1]) / 2
    assert "self-intersection" in cook(x, t).reason
    x = v.copy()
    x[8, 2] = np.nextafter(x[8, 2], np.inf)
    ans = cook(x, t)
    if ans.status == "accepted":
        check(x, t, ans, len(ans.pieces))
    else:
        assert ans.status == "inconclusive" and not ans.pieces


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_internal_cut_search_and_reuse():
    from taichi_forge.geometry._processing.acd_search import CutSearch

    search = CutSearch(180, 12, depth=5)
    for kind, n in [("hole", 4), ("slot", 3), ("skew", 4), ("hole", 4)]:
        v, t = fixture(kind)
        result = cook(v, t, n, max_error=1e-10, search=search)
        check(v, t, result, n)
        assert result.planned == n and result.fallback == 0
        assert [p.cuts for p in result.pieces] == [p.cuts for p in cook(v, t, n, max_error=1e-10).pieces]
    # Counts must reset between levels, changes of active sizes and
    # repeated submissions. Exercise more than one strip per candidate.
    v, t = windows(4)
    for args in [(v, t), fixture("slot"), (v, t)]:
        vertices, faces = args
        expected = cook(vertices, faces, 8, max_error=1e-10)
        actual = cook(vertices, faces, 8, max_error=1e-10, search=search)
        assert expected.status == actual.status == "accepted"
        assert [p.cuts for p in actual.pieces] == [p.cuts for p in expected.pieces]
        root = search.scores.to_numpy()[0, : 10 if len(faces) > 32 else 3]
        # left + right - both + coplanar partitions the input.
        assert np.all(root[:, 0] + root[:, 1] - root[:, 2] + root[:, 3] == len(faces))
    r = cook(v, t, 7, search=CutSearch(len(t), 12, depth=1))
    check(v, t, r, 7)
    assert r.planned > 0 and r.fallback > 0
    v, t = fixture()
    short = cook(v, t, 4, search=CutSearch(2, 1))
    assert short.status == "inconclusive" and "capacity" in short.reason and not short.pieces
    from taichi_forge.geometry._processing.acd_search import occupied_distances

    pieces = cook(v, t, 4, search=search).pieces
    v = np.concatenate([p.vertices[p.triangles] for p in pieces]).astype("f")
    ends = np.cumsum([0] + [len(p.triangles) for p in pieces]).astype("i")
    q, ref = next(sweep("hole"))
    q = np.vstack((q, [[0.03, 0.02, 0]])).astype("f")
    out = np.empty(len(q), "f")
    occupied_distances(v, ends, q, out)
    np.testing.assert_allclose(out, np.r_[ref, 0.0], atol=2e-8, rtol=0)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_bounded_occupied_distance_matches_exhaustive():
    from taichi_forge.geometry._processing.acd_search import (
        bounded_occupied_distances,
        occupied_distances,
        prepare_occupied,
    )

    rng = np.random.default_rng(165)
    for kind in ("hole", "slot", "skew"):
        pieces = cook(*fixture(kind), max_error=1e-10).pieces
        tri = np.vstack([p.vertices[p.triangles] for p in pieces]).astype("f")
        offsets = np.cumsum([0] + [len(p.triangles) for p in pieces], dtype=np.int32)
        path, _ = next(sweep(kind))
        q = np.vstack((path, tri[:, 0], tri.mean(axis=1), rng.uniform(-0.05, 0.05, (257, 3)))).astype("f")
        ref, out = np.empty(len(q), "f"), np.empty(len(q), "f")
        occupied_distances(tri, offsets, q, ref)
        packed = prepare_occupied(reversed(pieces))
        bounded_occupied_distances(*packed, q, out)
        np.testing.assert_allclose(out, ref, rtol=0, atol=2e-8)
        np.testing.assert_array_equal(out <= 0.00075, ref <= 0.00075)
    with pytest.raises(ValueError, match="nonempty"):
        prepare_occupied([])


def test_precision_at_shared_section_and_partial_fill():
    v, t = fixture("skew")
    p = cook(v.astype("f"), t, 4, max_error=1.0e-8, output_dtype=np.float32)
    assert p.status == "accepted" and all(piece.vertices.dtype == np.float32 for piece in p.pieces)
    # Both families of inner walls are now oblique. Independently rounded
    # cap corners open a hairline slit reaching far into the part.
    v[:, :2] = v[:, :2] @ np.array([[0.8, 0.6], [-0.6, 0.8]])
    p = cook(v.astype("f"), t, 4, max_error=1.0e-8, output_dtype=np.float32)
    assert p.status == "inconclusive" and "nonplanar f32 section" in p.reason and not p.pieces
    v, t = windows(2)
    v[v[:, 0] == 0.02, 0] = 0.01005
    exact = cook(v, t, 5)
    result = cook(v, t, 4, max_error=0.00011)
    assert len(exact.pieces) == 5 and result.merged == 1 and len(result.pieces) == 4
    probes = np.array([[0.010025, 0, 0], [0.035, 0, 0]])
    np.testing.assert_allclose(host_distance(exact.pieces, probes), [0.000025, 0.005], atol=1.0e-14)
    np.testing.assert_allclose(host_distance(result.pieces, probes), [0.0, 0.005], atol=1.0e-14)


def test_broad_phase_inclusive_chunk_boundary():
    from taichi_forge.geometry._core.closed_surface import _pairs

    # Exercise a dense active interval longer than a chunk and many tied ends.
    rng = np.random.default_rng(77)
    lo = rng.integers(0, 3, (401, 3)).astype(float)
    hi = lo + 2
    lo[::13] += 4
    hi[::13] = lo[::13]
    expected = np.all((lo[:, None] <= hi[None, :]) & (hi[:, None] >= lo[None, :]), axis=2)
    seen = np.zeros_like(expected, dtype=int)
    for a, b in _pairs(lo, hi):
        np.add.at(seen, (a, b), 1)
    np.fill_diagonal(expected, False)
    np.testing.assert_array_equal(seen + seen.T, expected)


def test_shared_features_do_not_hide_extra_intersections():
    from taichi_forge.geometry._processing import acd as ac

    def pair(x, t):
        pts = list(map(exact._lift, x))
        poly = [tuple(pts[i] for i in tri) for tri in t]
        ac._embedded(x, np.array(t), poly, [exact._plane(*q) for q in poly])

    # Shared edge, but an overlapping coplanar fold.
    x = np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0], [1, 1, 0], [1, -1, 0]], float)
    with pytest.raises(ValueError, match="self-intersection"):
        pair(x, [[0, 1, 2], [1, 0, 3]])
    pair(x, [[0, 1, 2], [1, 0, 4]])
    # A shared corner with a second, transverse contact.
    x[3:] = [[1, 1, 1], [1, 1, -1]]
    with pytest.raises(ValueError, match="self-intersection"):
        pair(x, [[0, 1, 2], [0, 3, 4]])
    x[4, 2] = np.nextafter(0.0, 1.0)
    pair(x, [[0, 1, 2], [0, 3, 4]])


def test_large_cost_ranking_against_scalar_oracle(monkeypatch):
    from taichi_forge.geometry._processing import acd as ac

    x, t = windows(6)
    expected = cook(x, t, 9)
    assert expected.status == "accepted"
    monkeypatch.setattr(
        ac, "_choose", lambda choices, patches, reflex: min(choices, key=lambda p: ac._cost(p, patches, reflex))
    )
    ref = cook(x, t, 9)
    assert [p.cuts for p in expected.pieces] == [p.cuts for p in ref.pieces]
    for a, b in zip(expected.pieces, ref.pieces):
        np.testing.assert_array_equal(a.vertices, b.vertices)
        assert a.source_faces == b.source_faces


def test_already_convex_requires_strict_support(monkeypatch):
    from taichi_forge.geometry._processing import acd as ac

    k = np.arange(162)
    z = 1.0 - 2.0 * (k + 0.5) / len(k)
    phi = k * np.pi * (3.0 - np.sqrt(5.0))
    r = np.sqrt(1.0 - z * z)
    x = np.column_stack((r * np.cos(phi), r * np.sin(phi), z)).astype("f")
    hull = ConvexHull(x)
    faces = hull.simplices.copy()
    a, b, c = x[faces].transpose(1, 0, 2)
    reverse = np.sum(a * np.cross(b - a, c - a), axis=1) < 0
    faces[reverse] = faces[reverse, ::-1]
    with monkeypatch.context() as isolated:
        isolated.setattr(ac, "_hull", lambda *_: pytest.fail("unexpected hull rebuild"))
        result = cook(x, faces, 1, output_dtype=np.float32)
    check(x, faces, result, 1)
    np.testing.assert_array_equal(result.pieces[0].triangles, faces)
    assert not np.shares_memory(result.pieces[0].vertices, x)
    # Turn one vertex inward. Matching incidence and positive volume alone
    # cannot establish support.
    x[0] *= 0.1
    assert cook(x, faces, 1, max_nodes=1).status != "accepted"
    v = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0 + 2.0**-26]])
    t = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    assert cook(v, t, 1, output_dtype=np.float32, max_error=0).status == "inconclusive"


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_packaged_cut_search_and_resident_distances(tmp_path, monkeypatch):
    import importlib
    from pathlib import Path
    import sys

    from taichi_forge.geometry._processing import acd_search
    from taichi_forge_runtime.aot import Runtime, load_package

    # Keep the actual topology, exact decomposition and cut search together.
    # The device projection itself belongs to the installed geometry library.
    src = tmp_path / "src"
    root = Path(acd_search.__file__).parents[1]
    name = "packaged_convex_partition"
    package = src / name
    for subdir, units in (
        ("_core", ("topology", "closed_surface", "homogeneous")),
        ("_processing", ("acd", "acd_search", "acd_extrusion", "acd_sections", "acd_cross")),
    ):
        target = package / subdir
        target.mkdir(parents=True)
        (target / "__init__.py").touch()
        for unit in units:
            file = root / subdir / (unit + ".py")
            (target / file.name).write_bytes(file.read_bytes())
    (package / "__init__.py").touch()
    monkeypatch.syspath_prepend(str(src))
    try:
        module = importlib.import_module(name)
        ti.aot.export_package(module, tmp_path / "sdk", arch=ti.cpu, source_root=src,
                              artifact_format="unified-bc-library")
    finally:
        for key in tuple(sys.modules):
            if key == name or key.startswith(name + "."):
                sys.modules.pop(key)

    v, t = fixture("slot")
    search = acd_search.CutSearch(len(t), 4, depth=6)
    result = cook(v, t, strategy="cost", search=search, max_error=1e-10)
    assert result.status == "accepted"
    expected = search.winner.to_numpy()
    points, reference = zip(*sweep("slot"))
    probes = np.array(points, dtype=np.float32)
    ti.reset()

    with Runtime("x64") as runtime, load_package(runtime, tmp_path / "sdk") as code:
        topology = code.module(name + "._core.topology").SurfaceTopology(len(v), t)
        workload = code.module(name + "._processing.acd_search")
        workspace = workload.CutSearch(len(t), 4, depth=6)
        deployed = code.module(name + "._processing.acd").partition(
            topology, v, max_pieces=8, strategy="cost", search=workspace, max_error=1e-10
        )
        np.testing.assert_array_equal(workspace.winner.to_numpy(), expected)
        assert deployed.status == result.status == "accepted"
        assert (deployed.planned, deployed.fallback) == (result.planned, result.fallback)
        assert len(deployed.pieces) == len(result.pieces)
        for actual, original in zip(deployed.pieces, result.pieces):
            np.testing.assert_array_equal(actual.vertices, original.vertices)
            np.testing.assert_array_equal(actual.triangles, original.triangles)
            assert actual.source_faces == original.source_faces and actual.cuts == original.cuts
        query = workload.OccupiedDistanceQuery(deployed.pieces)
        query.submit(probes)
        with pytest.raises(RuntimeError, match="wait"):
            query.submit(probes)
        distances = query.wait()
        np.testing.assert_allclose(distances, reference, atol=2e-8, rtol=0)
        query.submit(probes[1])
        np.testing.assert_array_equal(query.wait(), distances[1])
        with pytest.raises(RuntimeError, match="no submitted"):
            query.wait()
    with pytest.raises(RuntimeError, match="closed|destroyed|released"):
        query.submit(probes[1])


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_resident_occupied_distance_batch():
    from taichi_forge.geometry._processing.acd_search import OccupiedDistanceQuery

    pieces = cook(*fixture("slot"), max_error=1e-10).pieces
    query = OccupiedDistanceQuery(pieces)
    with pytest.raises(RuntimeError, match="no submitted"):
        query.wait()
    for bad in (np.empty((0, 3)), np.zeros((2, 4)), [[np.nan, 0, 1]]):
        with pytest.raises(ValueError):
            query.submit(bad)
    q = np.random.default_rng(420).uniform(-0.05, 0.05, (2, 73, 3)).astype("f")
    reference = host_distance(pieces, q.reshape(-1, 3)).reshape(2, 73)
    buffer = q.copy()
    query.submit(buffer)
    assert (query._pending[1] is not None) == ti.interop._readback_capabilities()["available"]
    buffer[:] = 1
    with pytest.raises(RuntimeError, match="wait"):
        query.submit(q)
    result = query.wait()
    np.testing.assert_allclose(result, reference, rtol=0, atol=2e-8)
    query.submit(q[::-1])
    np.testing.assert_array_equal(query.wait(), result[::-1])
    query.submit(q[0])
    np.testing.assert_array_equal(query.wait(), result[0])
    with pytest.raises(RuntimeError, match="no submitted"):
        query.wait()
    ti.reset()
    with pytest.raises(ti.TaichiRuntimeError, match="reset|another Taichi runtime"):
        query.submit(q)
