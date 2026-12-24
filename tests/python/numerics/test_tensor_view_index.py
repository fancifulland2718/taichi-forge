"""Component indexing must preserve lvalues and bounds through temporary views."""

import pytest

import taichi_forge as ti
from tests import test_utils


def _check_chains():
    @ti.kernel
    def pick(i: ti.i32) -> ti.math.ivec4:
        v = ti.math.ivec3(2, 3, 5)
        return ti.math.ivec4(v.zy.x, v[1:3][1], v.zy.yx[i], v.zxy[1:3].y)

    @ti.kernel
    def write(i: ti.i32) -> ti.math.ivec3:
        v = ti.math.ivec3(2, 3, 5)
        v.zy[i] = 11
        v[0:2][0] = 7
        return v

    assert list(pick(0)) == [5, 5, 3, 3]
    assert list(pick(1)) == [5, 5, 5, 3]
    assert list(write(0)) == [7, 3, 11]
    assert list(write(1)) == [7, 11, 5]


@test_utils.test(debug=True)
def test_checked_view():
    _check_chains()


@test_utils.test(default_ip=ti.i64, debug=True, require=ti.extension.data64)
def test_checked_view_wide_literals():
    _check_chains()


@test_utils.test()
def test_unchecked_view():
    _check_chains()


@test_utils.test(debug=True, require=ti.extension.assertion)
def test_view_checks_each_axis_before_mapping():
    @ti.kernel
    def pick(i: ti.i32, j: ti.i32) -> ti.i32:
        m = ti.Matrix([[1, 2, 3], [4, 5, 6]])
        return m[:, 1:3][i, j]

    assert pick(1, 0) == 5
    # Both invalid pairs flatten to legal offsets in the 2x2 view.
    for i, j in [(0, 2), (1, -1)]:
        with pytest.raises(AssertionError, match="Tensor view index out of bounds"):
            pick(i, j)


@test_utils.test()
def test_clamp_on_view_before_source_access():
    @ti.kernel
    def pick(a: ti.types.ndarray(boundary="clamp"), i: ti.i32) -> ti.i32:
        return a[0].zy[i]

    a = ti.Vector.ndarray(3, ti.i32, shape=1)
    a[0] = [2, 3, 5]
    assert pick(a, -1) == 5
    assert pick(a, 2) == 3
