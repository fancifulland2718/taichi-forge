# Convergence of field-based iterative solvers

`ti.linalg.MatrixFreeCG` and `ti.linalg.MatrixFreeBICGSTAB` return a boolean.
Their prepared counterparts use the same convergence check. The operator
must be linear and overwrite its output on every call. CG assumes a
symmetric positive-definite operator.

`tol` is an absolute tolerance for the Euclidean norm of `b - A(x)`. With
`maxiter=0`, the solver checks the supplied guess once and leaves it
unchanged. With a positive budget, the iteration uses the recursive residual
estimate. Before reporting success it applies the operator to the stored
iterate and checks the resulting residual. The terminal candidate is also
checked when the budget runs out. The arithmetic uses the solver field
precision, so a small tolerance can be unattainable even for a well-conditioned
system.

If a candidate fails verification, the solver can start a correction with
the remaining iteration budget while the verified norm decreases. BiCGSTAB
uses the new residual as the shadow direction for that correction. A
non-finite coefficient, an unresolved zero denominator or a lack of progress
can return `False`. A failed solve may have updated `x`. Use `quiet=False`
to distinguish estimated residuals from recomputed residuals and see
denominator recovery or breakdown messages.

The solver reuses its existing fields and reductions for the check. It
does not copy the iterate to the host or perform an extra operator evaluation
on every iteration. An additional scaled dot product is used only when a
step denominator vanishes or overflows, or when the squared norm may lose
the tolerance decision at an extreme scale. This does not extend the
range of the operator itself. If the operator already produced non-finite
values or lost significant information, rescale the system and tolerance
together before calling the solver.

```python
operator = ti.linalg.FieldLinearOperator(apply)
with ti.linalg.prepare_matrix_free_cg(operator, b, x, tol=1e-5, maxiter=200) as plan:
    converged = plan.solve()
```

The example assumes that `apply`, `b` and `x` already exist. The plan binds
the fields and accepts new contents on subsequent solves. Keep the fields
alive until the plan is closed.
