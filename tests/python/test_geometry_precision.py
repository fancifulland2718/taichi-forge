import numpy as np

import taichi_forge as ti
from taichi_forge.geometry._queries.triangle import _double_rays as _geo_double_rays
from benchmarks.geometry_ray_filter import compare
from tests import test_utils
from benchmarks.geometry_ray_boundary import adjacent, endpoint_families, exact


def test_stored_endpoints():
    for _, (tri, o, d) in endpoint_families(128):
        mask, t = exact(tri, o, d, (1, 1))
        assert mask.all()
        np.testing.assert_array_equal(t, 1)
        assert not exact(tri, adjacent(o, 1), d, (0, 1))[0].any()
        assert not exact(tri, adjacent(o, -1), d, (1, 2))[0].any()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_ambiguous_segment_filter():
    rows = compare(64, orders=((0, 1, 2), (2, 1, 0)))
    for name, row in rows.items():
        assert not any(row[key] for key in ("miss", "extra", "skipped", "orientation")), (name, row)
    assert rows["mixed/shift13/0/11/012"]["integer"] == 0
    assert rows["mixed/k20/0/11/012"]["risk"] == 64


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_mixed_paths():
    from benchmarks.geometry_ray_paths import public

    rows = public(16, sample=3)
    for name, row in rows.items():
        assert all(v == 0 for k, v in row.items() if k not in ("count", "rounded")), (name, row)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_precision_boundaries():
    from benchmarks.geometry_contact_precision import compare as contact
    from benchmarks.geometry_mixed_replay import example
    from benchmarks.geometry_consumers import check, evaluate

    rows = contact(16)
    assert rows["world_wide"]["first_distance"] == 0.0
    assert rows["local_wide"]["first_distance"] == 2.0**-28
    assert rows["edge_wide"]["region"] == 0
    for name in ("winner", "radius", "thin", "segment"):
        assert rows[name + "_wide"]["winner"] == 0
    for index in (0, 9):
        frame = example(index, "shift13")
        check(frame, *evaluate(frame, precision="mixed"))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_closed_payload():
    from benchmarks.geometry_ray_payload import compare as check_depth

    if not _geo_double_rays():
        return
    rows = check_depth()
    for name, row in rows.items():
        assert row["illegal"] == row["reconstruction"] == 0, (name, row)
        if name != "grazing":
            assert row["membership"] == row["source"] == row["facing"] == row["endpoint"] == 0, (name, row)
    assert rows["pair"]["first"] == [[0.0, 0.0], [0.0, 0.0]]


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_contact_selection():
    from benchmarks.geometry_contact_paths import compare as project

    x = ti.Vector.field(3, ti.f32, shape=3)
    surface = ti.Mesh(x, [[0, 1, 2]]).faces
    assert not surface._with_contact_precision(f64=False)._contact64
    assert not surface._contact64
    if not _geo_double_rays():
        return
    for name, row in project(32).items():
        assert row["winner"] == row["region"] == 0, (name, row)
        for key in ("distance", "point", "weight", "attribute", "force", "net", "moment", "work"):
            assert row[key] < 2e-7, (name, key, row)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_contact_shared_feature():
    # The same exterior edge, then the same vertex. Reversed traversal must
    # choose the same source ID with and without the f64 specialization.
    x = ti.Vector.field(3, ti.f32, shape=4)
    x.from_numpy(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32))
    s = ti.Mesh(x, [[0, 1, 2], [1, 0, 3]]).faces
    out = ti.Vector.field(4, ti.f32, shape=2)

    @ti.kernel
    def project(tree: ti.template()):
        for i in range(2):
            hit = tree.closest_point(ti.math.vec3(0.25 - 0.5 * i, -0.5, -0.5), x)
            out[i] = ti.math.vec4(hit.face, hit.point.x, hit.weights.x, hit.distance_squared)

    for enabled in (False, True):
        tree = s._with_contact_precision(f64=enabled).build_bvh(x)
        tree._order.from_numpy(np.array([1, 0], np.int32))
        tree.refit(x)
        project(tree)
        np.testing.assert_array_equal(out.to_numpy(), [[0, 0.25, 0.75, 0.5], [0, 0, 1, 0.5625]])
