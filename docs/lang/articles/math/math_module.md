---
sidebar_position: 1
---

# Math Module


Taichi provides a built-in `math` module that supports frequently used mathematical functions and utility functions, including:

- Commonly-used mathematical functions that are analogous to those in Python's built-in `math` module.
- Small vector and matrix types that are analogous to those in the [OpenGL shading language](https://www.khronos.org/opengl/wiki/OpenGL_Shading_Language) (GLSL).
- Some GLSL-standard functions.
- Complex number operations in the form of 2D vectors.

## Mathematical functions

You must call the mathematical functions provided by Taichi's `math` module from within the Taichi scope. For example:

```python
import taichi_forge as ti
import taichi_forge.math as tm
ti.init()

@ti.kernel
def test():
    a = 1.0
    x = tm.sin(a)
    y = tm.floor(a)
    z = tm.degrees(a)
    w = tm.log2(a)
    ...
```


These functions also take vectors and matrices as arguments and operate on them element-wise:

```python
@ti.kernel
def test():
    a = ti.Vector([1.0, 2.0, 3.0])
    x = tm.sin(a)  # [0.841471, 0.909297, 0.141120]
    y = tm.floor(a)  #  [1.000000, 2.000000, 3.000000]
    z = tm.degrees(a)  #  [57.295780, 114.591560, 171.887344]
    b = ti.Vector([2.0, 3.0, 4.0])
    w = tm.atan2(b, a)  # [1.107149, 0.982794, 0.927295]
    ...
```

:::note


Taichi's math module overlaps to a large extent with Python's built-in math module. Ensure that you follow a few extra rules when using Taichi's math module:

- You must call the functions provided by Taichi's math module from within the Taichi scope.
- Functions in Taichi's math module also take vectors or matrices as arguments.
- The precision of a function in Taichi's math module depends on the settings of `default_fp` and `arch` (backend) in `ti.init()`.


:::

### Integer widths in kernels

On CPU, CUDA and Vulkan, `ti.math.popcnt(x)` counts the set bits in
the operand's fixed-width representation. The result has the input integer
type. For example, `ti.math.popcnt(ti.i8(-1))` is 8. Casting the input to
`ti.i32` first extends the sign and gives 32. This rule applies in kernels.
Python integers outside a kernel have no fixed storage width.

For signed 8-bit and 16-bit integers, `ti.abs` keeps the operand width.
The most negative value has no positive counterpart at that width, so
`ti.abs(ti.i8(-128))` gives -128 and `ti.abs(ti.i16(-32768))` gives -32768.
To obtain the positive magnitude, widen **before** taking the absolute
value and keep the result in the wider type, for example
`magnitude = ti.abs(ti.cast(x, ti.i32))`. Unsigned absolute values are
unchanged. For same-type 8-bit operands, `ti.min` and `ti.max` use the
operand signedness, so `ti.u8(255)` compares greater than `ti.u8(7)`.

Vulkan requires arithmetic and storage support for the types used by the
kernel. See [Vulkan integer diagnostics](../../../forge/vulkan_diagnostics.md#integer-bit-operations)
for the portable lowering and an explicit workaround for affected drivers.

### Integer inputs to smoothstep

Use ordered edges with `edge0 < edge1` in each lane. With integer inputs,
`ti.math.smoothstep(edge0, edge1, x)` clamps the input before subtracting
the lower edge. This keeps values below an unsigned interval at 0 and
retains small distances between adjacent large integers. The ratio and
the cubic polynomial use floating-point arithmetic. Scalar edges broadcast
over vector inputs. For example, with u32 inputs, edges 2 and 4 and the
vector [1, 3, 4] give [0, 0.5, 1]. Use matching integer types to avoid
mixed signed/unsigned promotion. Equal or reversed edges are undefined.

## Small vector and matrix types

Matrix products accumulate each output from its own dot product. Overflow
in a different row or column no longer supplies an invalid initial value.
An individual dot product can still overflow at its working precision.


Taichi's math module provides a few small vector and matrix types:


- `vec2/vec3/vec4`: 2D/3D/4D floating-point vector types.
- `ivec2/ivec3/ivec4`: 2D/3D/4D integer vector types.
- `uvec2/uvec3/uvec4`: 2D/3D/4D unsigned integer vector types.
- `mat2/mat3/mat4`: 2D/3D/4D floating-point square matrix types.

To create one of the vector/matrix types above, use template function `ti.types.vector()` or `ti.types.matrix()`. For example, `vec2` is defined as follows:

```python
vec2 = ti.types.vector(2, float)
```


The number of precision bits of such a type is determined by `default_fp` or `default_ip` in the `ti.init()` method call. For example, if `ti.init(default_fp=ti.f64)` is called, then `vec2/vec3/vec4` and `mat2/mat3/mat4` defined in the Taichi scope all have a 64-bit floating-point precision.

You can use these types to instantiate vectors/matrices or annotate data types for function arguments and struct members. See the [Type System](../type_system/type.md) for more information. Here we emphasize that they have very flexible initialization routines:


```python
mat2 = ti.math.mat2
vec3 = ti.math.vec3
vec4 = ti.math.vec4

m = mat2(1)  # [[1., 1.], [1., 1.]]
m = mat2(1, 2, 3, 4)  # [[1., 2.], [3, 4.]]
m = mat2([1, 2], [3, 4])  # [[1., 2.], [3, 4.]]
m = mat2([1, 2, 3, 4])  # [[1., 2.], [3, 4.]]
v = vec3(1, 2, 3)
m = mat2(v, 4)  # [[1., 2.], [3, 4.]]
u = vec4([1, 2], [3, 4])
u = vec4(v, 4.0)
```

Another important feature of vector types created by `ti.types.vector()` is that they support **vector swizzling** just as GLSL vectors do. This means you can use `xyzw`, `rgba`, `stpq` to access their elements with indices &le; four:


```python
v = ti.math.vec4(1, 2, 3, 4)
u = v.xyz  # vec3(1, 2, 3)
u = v.xxx  # vec3(1, 1, 1)
u = v.wzyx  # vec4(4, 3, 2, 1)
u = v.rraa  # vec4(1, 1, 2, 2)
```


### Relations between `ti.Vector`, `ti.types.vector` and `ti.math.vec3`

- `ti.Vector` is a function that accepts a 1D array and returns a matrix instance that has only one column. For example, `ti.Vector([1, 2, 3, 4, 5])`.
- `ti.types.vector` is a function that accepts an integer and a primitive type and returns a vector type. For example: `vec5f = ti.types.vector(5, float)`. `vec5f` can then be used to instantiate 5D vectors or annotate data types of function arguments and struct members:
    ```python
    vec5f = ti.types.vector(5, float)

    @ti.kernel
    def test(v: vec5f):
        print(v.xyz)
    ```

    Unlike `ti.Vector`, whose input data must be a 1D array, vector types created by `ti.types.vector()` have more flexible ways to initialize, as explained above.

- `ti.math.vec3` is created by `vec3 = ti.types.vector(3, float)`.



## GLSL-standard functions


Taichi's math module also supports a few [GLSL standard functions](https://registry.khronos.org/OpenGL-Refpages/gl4/index.php). These functions follow the GLSL standard, except that they accept arbitrary vectors and matrices as arguments and operate on them element-wise. For example:

```python
import taichi_forge as ti
import taichi_forge.math as tm

@ti.kernel
def example():
    v = tm.vec3(0., 1., 2.)
    w = tm.smoothstep(0.0, 1.0, v)
    w = tm.clamp(w, 0.2, 0.8)
    w = tm.reflect(v, tm.normalize(tm.vec3(1)))
```

:::note

Texture support in Taichi is implemented in the `ti.types.texture_types` module.

:::


## Complex number operations


Taichi's math module also supports basic complex arithmetic operations on 2D vectors.

You can use a 2D vector of type `ti.math.vec2` to represent a complex number. In this way, additions and subtractions of complex numbers come in the form of 2D vector additions and subtractions. You can call `ti.math.cmul()` and `ti.math.cdiv()` to conduct multiplication and division of complex numbers:


```python
import taichi_forge as ti
import taichi_forge.math as tm
ti.init()

@ti.kernel
def test():
    x = tm.vec2(1, 1)  # complex number 1+1j
    y = tm.vec2(0, 1)  # complex number 1j
    z = tm.cmul(x, y)  # vec2(-1, 1) = -1+1j
    w = tm.cdiv(x, y)  #  vec2(1, -1) = 1-1j
```

You can also compute the power, logarithm, and exponential of a complex number:


```python
@ti.kernel
def test():
    x = tm.vec2(1, 1)  # complex number 1 + 1j
    y = tm.cpow(x, 2)  # complex number (1 + 1j)**2 = 2j
    z = tm.clog(x)     # complex number (0.346574 + 0.785398j)
    w = tm.cexp(x)     # complex number (1.468694 + 2.287355j)
```

`tm.csqrt(z)` returns the principal square root. Its real part is nonnegative.
On the negative real axis, the sign of the imaginary zero selects the side of
the branch cut. For example, `tm.csqrt(tm.vec2(-4.0, 0.0))` gives `(0, 2)`,
while `tm.csqrt(tm.vec2(-4.0, -0.0))` gives `(0, -2)`. At the origin, the
real part is +0.0 and the imaginary zero retains its input sign.
Away from the origin and the negative real axis, the forward and reverse
derivatives follow the complex derivative `1 / (2 * sqrt(z))`. This includes
the positive real axis and both halves of the imaginary axis.

`tm.cpow(z, n)` accepts a real exponent, including a runtime scalar. The
literal powers `1`, `2`, `0.5` and `-1` use the identity, complex square,
principal square root and scaled reciprocal respectively for nonzero inputs.
General powers use the squared modulus and principal argument. Only scales
where squaring may overflow or lose normal precision use a scaled logarithm.
They require backend support
for the corresponding floating-point logarithm and trigonometric functions.
Integer vectors are converted to the configured floating-point type first.

At the origin the first power keeps its identity derivative and the second
power has zero derivative. For compatibility the value of zero raised to a
nonpositive exponent remains zero. This convention gives no derivative
guarantee at a singularity.
