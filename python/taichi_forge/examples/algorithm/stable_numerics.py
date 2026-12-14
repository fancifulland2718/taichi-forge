"""CUDA examples for finite FP32 inputs. No changes to Vector.norm() are needed."""

import numpy as np

import taichi_forge as ti


@ti.kernel
def residual_sum_squares(x: ti.types.ndarray(dtype=ti.f32, ndim=1)) -> ti.f64:
    total = ti.f64(0.0)
    for i in range(x.shape[0]):
        v = ti.f64(x[i])
        total += v * v
    return total


@ti.kernel
def widen_after_square(x: ti.f32) -> ti.f64:
    # An FP64 accumulator cannot recover bits lost in the FP32 multiplication.
    return ti.f64(x * x)


@ti.func
def scaled_length_and_direction(n):
    # For finite vectors. Even fast_math=False cannot guarantee that every
    # subnormal input or intermediate survives on every device.
    s = ti.abs(n).max()
    length = 0.0
    direction = n * 0.0
    valid = s > 0.0
    if valid:
        q = n / s
        r = ti.sqrt(q.dot(q))
        length = s * r
        direction = q / r
    return length, direction, valid


@ti.kernel
def normalize(
    n: ti.types.vector(3, ti.f32),
) -> tuple[ti.f32, ti.types.vector(3, ti.f32), ti.i32]:
    length, direction, valid = scaled_length_and_direction(n)
    return length, direction, ti.i32(valid)


@ti.kernel
def coordinate_differences(a: ti.i32, b: ti.i32) -> ti.types.vector(2, ti.f32):
    # At 2**30, converting both coordinates to FP32 loses a one-unit offset.
    # Widen both operands before subtracting if the difference may overflow i32.
    return ti.Vector([ti.f32(a) - ti.f32(b), ti.f32(ti.i64(a) - ti.i64(b))])


if __name__ == "__main__":
    ti.init(arch=ti.cuda, enable_fallback=False)
    x = np.array([4097], dtype=np.float32)
    print("Widen after multiplying", widen_after_square(x[0]))  # 16785408
    print("Widen before multiplying", residual_sum_squares(x))  # 16785409
    for vector in ((0, 0, 0), (3, 4, 0), (2.6e-21, 0, 0)):
        print(vector, normalize(ti.Vector(vector, dt=ti.f32)))
    print("Coordinate differences", coordinate_differences(2**30 + 1, 2**30))  # [0, 1]
