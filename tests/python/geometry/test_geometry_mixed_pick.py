import numpy as np
import pytest
import taichi_forge as ti
from taichi_forge.geometry._collision.mixed_pick import TRIANGLE, MixedPick
from taichi_forge.geometry._collision.scene import Assets, Instances, Solid
from taichi_forge.geometry import GridRays

from tests import test_utils
from tests.python.geometry.test_geometry import ARCHS


def plane(depths):
    x = np.array([[x, y, z] for x in (0, 1) for y in (-1, 1) for z in (-1, 1)], "f")
    faces = []
    for a, b, c, d in (
        (0, 1, 3, 2),
        (4, 6, 7, 5),
        (0, 4, 5, 1),
        (2, 3, 7, 6),
        (0, 2, 6, 4),
        (1, 5, 7, 3),
    ):
        faces.extend([[a, b, c], [a, c, d]])
    assets = Assets([Solid(x, np.array(faces, "i"))], [[1, 1] + [0] * 10])
    poses = np.tile(np.eye(3, 4, dtype="f"), (len(depths), 1, 1))
    poses[:, 0, 3] = depths
    return Instances(assets, [17, 5][: len(poses)], [0] * len(poses), poses), poses


@test_utils.test(arch=ARCHS, fast_math=False)
def test_rounded_zero_changes_winner():
    world, _ = plane([0.5])
    field = ti.field(ti.f32, (2,) * 3)
    x, y, z = np.indices(field.shape)
    rays = np.array(
        [[0, 0, 2**-36, 1, 1, 0, 0, 1], [1, 1, 2**-36, -1, -1, 0, 0, 1]], "f"
    )
    for high in (True, False):
        grid = GridRays(field, 0, 1, inside_high=high)
        for s in (-1, 0, 1):
            field.from_numpy(((x - 0.5) * (y - 0.5) + s * 2**-24 * z).astype("f"))
            picker = MixedPick(world, grid, 99)
            for h, ref in zip(picker.first(rays), picker.first(rays, bounded=False)):
                assert h.group == ref.group and h.group
                if s < 0:
                    assert h.group[0].kind == (GridRays.EXIT if high else GridRays.ENTER)
                    assert h.group[0].t == 0.5 - 2**-30
                    tri = picker.next(h)
                    assert tri.group[0].kind == TRIANGLE and tri.group[0].t == 0.5
                    last = picker.next(tri)
                    assert (
                        last.group[0].t == 0.5 + 2**-30 and last.group[0].normal_valid
                    )
                    assert picker.next(last).state == GridRays.MISS
                else:
                    assert [v.kind for v in h.group] == (
                        [TRIANGLE, GridRays.TOUCH] if s == 0 else [TRIANGLE]
                    )
                    assert h.group[0].normal_valid
                    if not s:
                        assert not h.group[1].normal_valid


@test_utils.test(arch=ARCHS, fast_math=False)
def test_shared_edge_exact_ties_and_stale_records():
    world, pose = plane([0.25, 0.25])
    field = ti.field(ti.f32, (2,) * 3)
    field.from_numpy(
        np.array([7, 29, 3, 25], "f")[np.indices(field.shape).sum(0)] / 32 - 0.5
    )
    grid = GridRays(field, 0, 1)
    picker = MixedPick(world, grid, 99)
    q = np.array([[0, 0, 0, 2, 2, 2, 0, 0.5]], "f")
    h = picker.first(q)[0]
    assert [v.object_id for v in h.group] == [5, 5, 17, 17, 99]
    assert h.group[-1].kind == GridRays.ENTER and h.travel == pytest.approx(0.25 * np.sqrt(3))
    assert picker.first(q, capacity=4)[0].state == GridRays.EXHAUSTED
    assert picker.first(q, exact_budget=0)[0].state == GridRays.UNCERTAIN
    exit_hit = picker.next(h)
    assert exit_hit.group[0].kind == GridRays.EXIT
    assert picker.next(exit_hit).group[0].t == 0.375
    assert (
        picker.first(np.array([[0, 0, 0, 1, 1, 1, 0.3, 1]], "f"))[0].group[0].kind
        == GridRays.EXIT
    )
    assert (
        picker.first(np.array([[0, 0, 0, 1, 1, 1, 0, 0.25]], "f"))[0].group[-1].kind
        == GridRays.ENDPOINT
    )
    pose[:, 0, 3] = [0.5, 0.125]
    world.update([17, 5], pose)
    with pytest.raises(ValueError):
        picker.next(h)
    assert picker.first(q)[0].group[0].object_id == 5
    # Distinct depths collapsing to the same displayed f32, in both orders.
    for delta in (2**-29, -(2**-29)):
        pose[1, 0, 3] = 0.25
        pose[1, 0, 1] = delta
        world.update([5], pose[1:])
        a = picker.first(q)[0]
        b = picker.next(a)
        assert (a.group[0].object_id, b.group[0].object_id) == (
            (99, 5) if delta > 0 else (5, 99)
        )
        assert a.group[0].t < b.group[0].t
        assert np.float32(a.group[0].t) == np.float32(b.group[0].t)
    field.fill(1)
    picker.refresh(grid)
    with pytest.raises(ValueError):
        a.check()
    assert picker.first(q)[0].group[0].object_id == 5


@test_utils.test(arch=ARCHS, fast_math=False)
def test_knot_plateau_and_unverified_prefix():
    world, pose = plane([1])
    field = ti.field(ti.f32, (5, 2, 2))
    mask = ti.field(ti.i32, field.shape)
    mask.fill(1)
    grid = GridRays(field, 0, 1, mask=mask)
    field.from_numpy(
        np.broadcast_to(
            np.array([-1, 0, 0, 0, 1], "f")[:, None, None], field.shape
        ).copy()
    )
    picker = MixedPick(world, grid, 99)
    q = np.array([[0, 0.2, 0.3, 1, 0, 0, 0, 4]], "f")
    h = picker.first(q)[0]
    a = h.group[-1]
    assert (a.kind, a.source, a.t, a.end, a.before, a.after) == (
        GridRays.LEVEL,
        (0, 0, 0),
        1,
        3,
        -1,
        1,
    )
    assert picker.first(q, cells=2)[0].state == GridRays.EXHAUSTED
    mask[2, 0, 0] = 0
    picker.refresh(grid)
    assert picker.first(q)[0].state == GridRays.INVALID
    pose[0, 0, 3] = 0.5
    world.update([17], pose)
    early = picker.first(q, cells=1)[0]
    assert early.group[0].t == 0.5 and early.visited == 1
    assert picker.next(early).state == GridRays.INVALID
    assert picker.first(np.array([[0] * 8], "f"))[0].state == GridRays.INVALID


@test_utils.test(arch=ARCHS, fast_math=False)
def test_mesh_inside_root_bracket():
    # A non-dyadic mesh depth and a field perturbation below a binary64 ULP.
    # The sign at the rational mesh depth must break even a displayed f64 tie.
    world, _ = plane([0.5])
    field = ti.field(ti.f32, (2,) * 3)
    x, y, z = np.indices(field.shape)
    q = np.array([[0, 0, 2**-70, 1.5, 1.5, 0, 0, 1]], "f")
    grid = GridRays(field, 0, 1)
    for s in (-1, 0, 1):
        field.from_numpy(((x - 0.5) * (1 + y) + s * 2**-23 * z).astype("f"))
        picker = MixedPick(world, grid, 99)
        first = picker.first(q)[0]
        assert first.group == picker.first(q, bounded=False)[0].group
        if s == 0:
            assert [h.kind for h in first.group] == [TRIANGLE, GridRays.ENTER]
            assert picker.next(first).state == GridRays.MISS
        else:
            a, b = first.group[0], picker.next(first).group[0]
            assert (a.kind, b.kind) == (
                (GridRays.ENTER, TRIANGLE) if s > 0 else (TRIANGLE, GridRays.ENTER)
            )
            assert a.t == b.t
