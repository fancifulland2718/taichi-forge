# Rotation and pose conventions

Use `ti.math.rotation` in kernels or in Python with Taichi vectors and matrices.
A unit quaternion is (w,x,y,z). Its active matrix maps local column vectors
to the parent frame. `rotate(q,v)` changes a direction and `point(q,t,x)`
also adds translation. `compose(q,t,r,s)` applies (r,s) first. Use
`inverse_pose` for the reverse map. For body-frame angular increments
postmultiply by `exp(dt * omega)`. Premultiply for world increments.

`normalize(q, threshold)` returns (value, valid). A finite norm must
exceed the supplied nonnegative threshold. Check validity before using
an identity fallback. Use `inverse` for a general nonzero quaternion and
`conjugate` for the unit case. `matrix`, `log`, `angle` and `slerp`
assume normalized inputs. `from_matrix` requires a proper rotation.
Explicit f64 input keeps double precision in `normalize` and `inverse`,
including kernels with default f32. A zero quaternion or an inverse that
overflows returns the identity placeholder and a false validity flag.
Near the identity, `exp` computes both quaternion factors as polynomials in
the squared rotation angle. This preserves forward and reverse derivatives
of the rotation at zero. The angle magnitude itself has no unique derivative
there. The principal logarithm uses atan2 and a small-angle series. Opposite signs
represent the same rotation. At exactly pi the first nonzero axis component
is positive. The old homogeneous `rot_by_axis` retains the transposed
rotation block for compatibility. The four matrix helpers rot_by_axis,
rot_yaw_pitch_roll, rotation2d and rotation3d are kernel functions. They
share their definitions with the corresponding ti.math entry points.

```python
import taichi_forge as ti

r = ti.math.rotation
q = r.exp(ti.Vector([0., 0., 1e-4]))
p = r.point(q, ti.Vector([1., 0., 0.]), ti.Vector([1., 0., 0.]))
print(p, r.log(q))
```
