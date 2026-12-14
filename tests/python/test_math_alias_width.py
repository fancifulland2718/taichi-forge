import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=ti.cpu, default_ip=ti.i64, default_fp=ti.f64)
def test_math_aliases_use_current_signature_width():
    for alias, dtype in (
        (ti.math.ivec3, ti.i64),
        (ti.math.uvec3, ti.u64),
        (ti.math.vec3, ti.f64),
        (ti.math.mat2, ti.f64),
        (ti.types.vector(3, ti.i32), ti.i32),
    ):
        assert alias.tensor_type.element_type() == alias.dtype == dtype

    @ti.kernel
    def identity(x: ti.math.ivec3) -> ti.math.ivec3:
        return x

    values = [2**40, -(2**37), 5]
    assert list(identity(ti.math.ivec3(values))) == values
