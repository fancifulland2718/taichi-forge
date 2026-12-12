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
