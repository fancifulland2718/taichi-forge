import pytest

import taichi_forge as ti
from tests import test_utils


@pytest.mark.parametrize("scope", ["python", "kernel"])
@pytest.mark.parametrize(
    "case,message",
    [
        (0, "expected at most 2 arguments, got 3"),
        (1, "Unexpected argument 'typo'"),
        (2, "Multiple values for argument 'x'"),
    ],
)
@test_utils.test(arch=ti.cpu)
def test_struct_constructor_rejects_unused_arguments(scope, case, message):
    record = ti.types.struct(x=ti.i32, y=ti.f32)

    @ti.kernel
    def construct() -> ti.i32:
        result = record()
        if ti.static(case == 0):
            result = record(1, 2, 3)
        elif ti.static(case == 1):
            result = record(x=1, typo=2)
        else:
            result = record(1, x=2)
        return result.x

    with pytest.raises(ti.TaichiSyntaxError, match=message):
        if scope == "kernel":
            construct()
        elif case == 0:
            record(1, 2, 3)
        elif case == 1:
            record(x=1, typo=2)
        else:
            record(1, x=2)


@test_utils.test(arch=ti.cpu)
def test_struct_constructor_defaults_nested_values_and_keyword_order():
    @ti.dataclass
    class Particle:
        index: ti.i32
        position: ti.math.vec2

    record = ti.types.struct(particle=Particle, mass=ti.f32)
    value = record(Particle(3.9, position=ti.Vector([1, 2])), mass=4)
    assert value.particle.index == 3
    assert value.particle.position.to_numpy().tolist() == [1, 2]
    assert value.mass == 4.0
    assert Particle(position=ti.Vector([2, 3])).index == 0
    assert record().particle.position.to_numpy().tolist() == [0, 0]

    @ti.kernel
    def construct() -> ti.f32:
        value = record(mass=4, particle=Particle(position=ti.Vector([1, 2]), index=3.9))
        zero = record()
        return value.mass + value.particle.index + value.particle.position.sum() + zero.mass

    assert construct() == 10.0
