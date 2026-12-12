import numpy as np

import taichi_forge as ti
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

    if not ti.geometry._double_rays():
        return
    rows = check_depth()
    for name, row in rows.items():
        assert row["illegal"] == row["reconstruction"] == 0, (name, row)
        if name != "grazing":
            assert row["membership"] == row["source"] == row["facing"] == row["endpoint"] == 0, (name, row)
    assert rows["pair"]["first"] == [[0.0, 0.0], [0.0, 0.0]]
