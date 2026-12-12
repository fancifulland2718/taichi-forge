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


## 3. Public traversal and static masks

```sh
python benchmarks/geometry_ray_paths.py --output paths.json
python benchmarks/geometry_ray_boundary.py --mode mixed --output integer.json
python benchmarks/geometry_precision_ir.py --output masks.json
```

Use `s = mesh.faces._with_ray_precision("mixed")` before `s.build_bvh(x)`.
This internal view shares all topology fields. Both s and its tree use
the existing ray_cast and occluded signatures. Changing the policy creates
a new specialization and requires rebuilding the graph. Position bindings
remain vec3f. The default view keeps R4.

A first run had 24 wrong k14 sources in 864 CPU fast rows, with zero
membership errors. Reversed winding changed fast depths. With f64 enabled
the two close finalists recompute plane depths before f32 comparison and
source tie breaking. Six backend/settings combinations then had zero
root/internal box losses, leaf, hit, shadow, source or facing errors on
884,736 shift rows and 864 rows per fine family per combination. Fine
families use 12 public meshes each, with full primitive coverage above.
Additional tests include a near-parallel segment, two unequal real depths
rounding to 1, and 432 public affine cases. Independent affine primitives
(seed 817351, endpoints -0.75 and 1.5, six windings and both adjacent
origins) passed 147,456/147,456 per configuration. R4 integer sweeps passed.

The 4060 Vulkan runtime exposes spirv_has_float64 and spirv_has_int64
independently, despite generic data64=false. CPU and CUDA support both
through data64. No f64 atomics. Static masks on the actual devices simulate
missing features. In the final lowered Taichi IR the f64 operation probe
counts 400 (CPU/CUDA) or 405 (Vulkan) when enabled, zero when masked.
The i64 arithmetic pattern appears 64 times or zero. These are IR checks,
not driver disassembly. The 32-row shifted probe without f64 still runs
and misses 12/1/2 on CPU/CUDA/Vulkan. With f64 only or both there are no
misses. Next test whether promoting local inputs helps contact.


## 4. Contact and application replay

```sh
python benchmarks/geometry_contact_precision.py --n 128 --output nearest.json
python benchmarks/geometry_mixed_replay.py snapshots
python benchmarks/geometry_replay.py check cuda snapshots/normal.npz snapshots/cpu-first.npz snapshots/gpu-first.npz snapshots/rays.npz snapshots/contact.npz --precision mixed
```

The independent projection and closed-segment solve uses Python fractions
over stored bits. Across all six settings the local f64 experiment reduced
wrong near-edge regions from 16/128 to zero. Thin-face maximum normal component
error fell from 0.0083 (CPU) or 0.017 (GPU) to below 3e-8. The f32
comparison missed a nearer second face and accepted an outside radius
neighbor. Keeping the squared gap wide until selection fixed both.
The experiment is isolated in the benchmark. It returns a normal from
the wide residual, which the public rounded-point contract cannot recover.

|storage of a true 2^-28 gap|stored gap|f32 calculation|wide calculation|
|---|---:|---:|---:|
|world x=.25|0|0|0|
|subtract .25 first|2^-28|2^-28|2^-28|

Minimal R4 failure IDs come from the stage-one primitive (CPU 0, GPU 9).
All three devices passed the synthetic and original local frames including
6,144 instance rays, UV error <=2.39e-7, no face, orientation or shadow
mismatches. Fixed reaction force, moment and virtual work residuals remained
below 6e-8, 3e-8 and 1.2e-10 on the original four-particle input. The public
contact solver path remains f32. Mixed solver distance differed by 1.49e-8.
Leave zero-gap normals, nonwinning degeneracy flags and materials to the caller.
Next measure throughput and frame costs before choosing a default.
