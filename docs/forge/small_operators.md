# Small dense operators and stable increments

Use `ti.linalg.small` inside a kernel. For 3×3 matrices, `cofactor(A)`
is the gradient of det in the Frobenius product. `cofactor_jvp(A,H)`
and `det_jvp(A,H)` remain defined at rank loss. `signed_svd(A)` returns
two proper frames and a diagonal matrix with reflection in the last
entry. Repeated singular values do not define individual frame axes.
`proper_rotation` returns the product of the left and transposed right
frames. The existing SVD supplies the numerical decomposition.

For a finite 3×3 step use `inc = ti.linalg.small.det_increment(A, H)`.
`inc.delta` gives det(A + H) − det(A). `inc.remainder` gives the part
beyond the first variation, computed as cof(H) : A + det(H). This avoids
subtracting two rounded determinants and requires no inverse. For example,
at identity a diagonal step (2⁻¹⁴, −2⁻¹⁴, 0) returns −2⁻²⁸ for both fields.

`factor(A, pivot_tol, cholesky)` uses the lower triangle. True selects
scaled Cholesky. False selects symmetric LDLᵀ without pivoting. A negative
pivot is allowed only in the second case. Inspect failure (−1 for success,
otherwise the rejected index) and pivot (value in scaled coordinates).
An indefinite matrix requiring a 2×2 pivot can fail even when invertible.
Reuse the factor with `x, ok = solve(f, b)` for each vector right-hand
side of the same matrix. Integer right-hand sides use floating-point
substitution in the precision of the factor. No regularization or model parameters are inferred.
`gram_residual(A)` evaluates the six independent entries of AᵀA − I
for a 3×3 matrix in local f64 arithmetic, then returns a symmetric f32
matrix. Use it on data64 targets when small deviations from orthogonality
matter. Accumulation is uncompensated. For example, with a column (1, h, 0)
at h = 2⁻²⁷, adding h² to 1 can round to 1 even though the residual fits
in f32. Near a known reference A = I + H, evaluate H + Hᵀ + HᵀH directly
if these second-order terms matter.

For batch scheduling use the existing prepared linear algebra plans.

For 2×2 symmetric eigendecomposition and SVD, a diagonal matrix with distinct
eigenvalues or distinct positive singular values retains the local rotation
response to off-diagonal perturbations. Compare derivatives of the reconstructed
matrix or of a direction projector to avoid dependence on vector signs.
Repeated spectra do not define unique individual directions.

`ti.math.stable.smooth_increment(x, h, epsilon)` computes the change
of the augmented Euclidean norm, its linear term and its remainder.
Use `norm, change = ti.math.stable.smooth_increment_with_norm(x, h, epsilon)`
when the original norm is needed too. Both forms use the same scaled
evaluation and the same increment fields. The difference and remainder
keep one factor of the step in physical units. This avoids squaring a
tiny normalized step before restoring the original scale.
At the nonsmooth origin only the change is defined. Use a nonnegative
epsilon. `positive_square_remainder` uses the active branch at x.
`quadratic` takes coefficients of a t² + 2 b t + c with a > 0 and an
explicit discriminant b² − ac. Analytic rays use a perpendicular-distance
form of this discriminant. Tangencies and interval policy stay with the
query. Explicit f64 coefficients preserve double roots under default f32.
These routines assume finite representable intermediates.

Tests cover f32 CUDA, Vulkan and CPU on 3×3 and 6×6 systems, including
two right-hand sides, reflections, breakdown and orthogonal increments.
