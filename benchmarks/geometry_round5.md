# Round 5 · Precision of finite device queries

Windows, RTX 4060 Laptop (driver 621.47), native runtime 2329fd93. Sweeps
disable fallback, keep default_fp at f32, and checkpoint by backend and
fast_math. Use a fresh output for a new experiment.

## 1. Stored inputs and arithmetic probes

Run `python benchmarks/geometry_ray_precision.py --output baseline.json`.
Each column counts errors out of 4096. The first three are R4 misses on
[0,1]. The following three are arithmetic probes on the known interior
samples only, with no early edge decisions. Last is a false accept on [0,1].

|backend|shift 2^-13|k14|k20|division only, shift|f64 input k20 [1,1]|f64 residual k20 [1,1]|k14 cast back, +ULP|
|---|---:|---:|---:|---:|---:|---:|---:|
|CPU fast|1481|761|829|1503|1231|902|204|
|CPU strict|1503|636|683|1503|1231|902|204|
|CUDA fast|307|499|494|4|366|3987|204|
|CUDA strict|42|278|226|18|366|3988|204|
|Vulkan both|45|274|222|18|366|3988|204|

Shifts 0 and 2^-12 had no R4 [0,1] misses. Starting at the dot product
or at the inputs fixed the shifted family in this probe. Plain f64 does
not settle exact endpoint signs on k20. Retaining the hit payload avoids
the R4 Vulkan boolean lowering failure and left CPU/CUDA counts unchanged.
The reference scales the actual bits into Python integers before Cramer's
rule, including the perturbed origins. Next check compensated predicates.


## 2. Candidate filter

Run `python benchmarks/geometry_ray_filter.py --output filter.json`.
Each backend and fast_math setting checked 1,474,560 rows per policy
(5 inputs × 6 permutations × 3 origin steps × 4 intervals × 4096).
No wrong inclusion, facing or missed promotion compared with forced f64.
The mixed filter chose 442,368 integer, 663,552 double, and 368,640 f32
tests. Wide-interval fast depths differed from rounded reference in
131,304–177,082 rows. Forced f64 had zero rounded-depth differences here.

The sign filter includes shear cancellation, computed zero, grazing and
endpoint risk before the fast decision becomes final. The slow path reloads
the original f32 values into f64. It evaluates the denominator, three
oriented edges and the two endpoint residuals before narrowing t. A near-zero
triple product uses two radix-32768 digits per component when the scaled
operands split losslessly. Each coefficient contains at most 18 products
of three 15-bit integers, below 2^50. Horner prefixes that can still cancel
to zero fit exactly. Integer-valued floor barriers keep those additions
separate under fast math. This reasoning concerns the determinant of the
supplied differences. It requires exact differences and endpoint products
for an exact input predicate. It gives no guarantee for arbitrary exponent
spread, underflow, invalid inputs or the initial risk filter. The original
i64 case retains its precise quotient and remainder. Next check traversal,
competition and capability masking.
