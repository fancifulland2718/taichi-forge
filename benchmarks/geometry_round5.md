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


## 5. Cost and default decision

```sh
git show edb8717b7:python/taichi_forge/geometry.py > r4.py
python benchmarks/geometry_precision_cost.py --output cost.json
python benchmarks/geometry_segments.py --baseline r4.py --precision --sizes 256 --arch cuda --output bench5-cuda.json
```

Repeat with cpu and vulkan, changing the output file. The microbenchmark
groups 65,536 consecutive rows in 32s as a proxy for clustering. It uses a
separate counting specialization and 21 shuffled rounds of eight timed launches.
Numbers below are median microseconds per batch, R4 / mixed / forced.
R4 is **incorrect** on some off-lattice endpoints. Mixed and forced passed.

|k20 endpoint rate|CPU|CUDA|Vulkan|
|---|---|---|---|
|0%|888 / 962 / 2922|162 / 154 / 198|103 / 106 / 283|
|1% random|900 / 1043 / 2925|157 / 172 / 220|107 / 196 / 307|
|10% packed|907 / 1424 / 2910|157 / 163 / 198|106 / 142 / 279|
|10% random|882 / 1254 / 2894|190 / 249 / 264|115 / 333 / 342|
|100%|1067 / 3868 / 2935|187 / 249 / 247|202 / 407 / 404|

10% has 6,554 f64 rows in both layouts but 1 vs 1,986 heterogeneous
groups of 32. With 100% *integer-representable* endpoints the mixed
batches instead took 1637 / 158 / 119 us on CPU / CUDA / Vulkan.
Retain the existing i64 path for its coverage and workload-specific cost.

Full frames have 65,536 faces and 4,096 points, single refit, contact,
primary and shadow. Same-device shuffled methods, three rounds of 300 hot
frames per path and result mode. Medians of round p50 and p99 (ms).
Overruns out of 900. Resident Graph, R4 → mixed.

|backend|shape|p50|p99|over 4 ms|
|---|---|---|---|---|
|CPU|light|5.601 → 6.027|15.820 → 13.776|748 → 738|
|CPU|fold|10.386 → 10.385|22.082 → 24.086|900 → 900|
|CUDA|light|.792 → .793|2.093 → 1.885|0 → 0|
|CUDA|fold|3.138 → 3.142|6.756 → 6.776|270 → 300|
|Vulkan|light|1.079 → 1.086|5.162 → 5.070|14 → 15|
|Vulkan|fold|4.128 → 4.265|7.724 → 7.523|445 → 483|

Largest light GPU p50 increase was 2.79% across JIT, Graph and readback.
Resident light JIT p99 rose 9.85% on CUDA and 7.61% on Vulkan. Tail
neutrality is not established. Keep the mixed view opt-in for now.
Cold mixed first JIT / Graph build / first Graph frame in ms were
2281/1241/319 CPU, 1332/817/753 CUDA, 1241/651/547 Vulkan. The common
deform kernel was warm. No new persistent geometry arrays, no extra
runtime live resources on specialization. Vulkan device requested bytes
and driver code residency are not available. Next isolate folded work.


## 6. Folded work and tail latency

```sh
python benchmarks/geometry_traversal.py --output traversal.json
python benchmarks/geometry_segments.py --baseline r4.py --compare-order --sizes 256 --arch cuda --output order5-cuda.json
```

Repeat the latter with vulkan. Counters are independent specializations.
The timed graph contains no visit or precision counters. The two phases use
the same deformation and queries as section 5. The flat and reordered
experiment uses the *same R4 code* throughout, with one device reorder of
the folded configuration outside the loop.

In the precision sweep all 1,800 Graph runs per GPU round replayed
natively. For the R4 folded workload, CUDA had 135/450 overruns in
each phase, Vulkan 220 and 225. Time between return from submission and
completion accounted for 96–98% of overrun wall time. This interval includes
host waiting and scheduling. It does not isolate shader duration.
Across all GPU rays, only 2/13,810 leaves entered f64 in phase 0 of the
mixed fold, zero in phase 1. Contact leaves increased from 29,422–30,322
to 205,813–211,792 with the flat order. Contact visits are the strongest
repeatable change in work. That does not identify a unique cause of jitter.

Reordering reduced phase-0 contact nodes 707,067 → 247,964 and contact
leaves 205,813 → 47,142. Primary plus shadow nodes rose 144,434 → 224,122.
Complete folded resident frames in the independent paired run (ms):

|backend|method|p50 before → after|p99 before → after|over 4 ms / 900|
|---|---|---:|---:|---:|
|CUDA|JIT|1.114 → .810|1.869 → 1.608|0 → 0|
|CUDA|Graph|.777 → .472|1.400 → .956|0 → 0|
|Vulkan|JIT|1.347 → 1.015|3.118 → 2.566|6 → 1|
|Vulkan|Graph|1.061 → .732|2.389 → 2.360|1 → 6|

The unmodified baseline ran much faster in the order trial than in section 5.
Only within-run comparisons support a speed claim. Warm sort p50 was
1.370 ms CUDA and .901 ms Vulkan (first call 95 / 48 ms). At the observed
median Graph savings, amortization needs about 5 / 3 similar frames
after warmup. This does not establish improved deadline reliability.
Retain explicit rebuild and the existing refit schedule.

The counter experiment exposed a CUDA LLVM ICmp assertion. Run
`python benchmarks/geometry_discard_probe.py --distinct` for the working
form. Without the flag this isolated process can abort when the same
underscore receives heterogeneous results. The working counters use
separate names. No compiler change.

Regression on the three configured backends passed 168 tests including
legacy MeshTaichi, API, AOT Mesh, snapshots, thin faces and the precision suite.
