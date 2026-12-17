# Vulkan JIT and pipeline diagnostics / Vulkan JIT 与 pipeline 诊断

```python
import taichi_forge as ti

ti.init(arch=ti.vulkan, offline_cache=False)
# my_kernel and its specialization arguments are application-owned.
manifest = ti.tools.export_vulkan_kernel(
    my_kernel, *args, directory="new-jit-artifacts", validate=True
)
runtime = ti.tools.vulkan_runtime_diagnostics()
```

The export compiles the **resident JIT specialization**, including per-kernel
compile-tier overrides. It writes the exact SPIR-V bytes, SHA-256 hashes, task
and resource-binding metadata, resolved configuration, kernel identity, and
device/driver/cache provenance. It does not submit the kernel or create its
pipeline. Bound `@ti.data_oriented` methods include their owner automatically.
The destination must be new; an existing artifact directory is never overwritten.
`validate=True` uses `spirv-val` from PATH and preserves failed artifacts and
validator output before raising. The SDK tool is optional; pipeline-time
validation below uses the validator bundled into Forge.

Set these variables **before `ti.init()`** for reproducible pipeline diagnosis:

| Variable | Effect |
| --- | --- |
| `TI_VULKAN_VALIDATE_SPIRV=1` | Validate compute SPIR-V before reflection, shader-module creation and pipeline creation; reject invalid modules before calling the driver. Default off. |
| `TI_VULKAN_DIAGNOSTICS_DIR=<directory>` | Capture each compute pipeline's actual shaders, hashes, descriptor bindings, entry point, local size, specialization constants, device identity and flushed construction events. Default off. |
| `TI_VULKAN_PIPELINE_CACHE=0` | Disable both in-memory pipeline-cache attachment and disk load/save for the runtime. Default enabled. |
| `TI_VULKAN_PIPELINE_CACHE_PATH=<file>` | Use an independent pipeline-cache file. Default remains the repository cache directory's `rhi_cache.bin`. |

The pipeline cache is independent of `offline_cache=False`. Its path and enabled
state are captured at runtime initialization; later environment changes cannot
redirect teardown writes. `vulkan_runtime_diagnostics()` reports the load state
and hash of bytes supplied to the backend. `supplied_to_backend` does **not**
prove a cache hit: Vulkan may silently ignore incompatible data. Cache writes
use distinct temporary files and replacement without first deleting the old file.

Each capture has `pipeline.json`, `shader-*.spv`, and `events.jsonl`. Match a JIT
export to a pipeline by shader hash, not by a changing generated task name.
`pipeline_call_started` followed by no return event records an interrupted
construction attempt, **not** a Vulkan return code or proof of a driver defect.
Returned compute-pipeline failures preserve the numeric `VkResult` and operation
name. Driver register allocation and occupancy are not inferred from SPIR-V.
Diagnostic capture is opt-in and incurs file I/O; validation and capture are
not performance-measurement settings. These captures cover compute pipelines,
not graphics or native ray-tracing pipeline construction.

上述导出针对**实际 JIT specialization**，包含 kernel 自身的编译档位覆盖，不以
AOT 产物代替 JIT。输出 shader 原始字节、SHA-256、task/resource binding 元数据、
解析后的配置、kernel 身份及设备、驱动、缓存来源；导出过程不提交 kernel，也不创建
其 pipeline。绑定的 data-oriented 方法会自动带入对象。目录必须尚不存在。
`validate=True` 使用 PATH 中可选的 `spirv-val`；失败时保留产物及验证日志。

表中的环境变量应在 `ti.init()` 前设置。pipeline 前验证使用 Forge 已链接的验证器，
默认关闭；不新增外部运行库依赖。诊断目录记录实际传给驱动的 compute shader、布局和
已刷新到文件的阶段事件。没有返回事件时只说明构建尝试被中断，不能虚构 `VkResult`，
也不能仅凭这一点归责驱动。驱动返回失败时保留数值返回码及操作名。

pipeline cache 与 kernel offline cache 独立：`offline_cache=False` 不会关闭前者。
关闭 pipeline cache 后不加载、不挂接、不写回；自定义路径与启用状态固定在 runtime
初始化时。报告的 `supplied_to_backend` 只表示向 Vulkan 提供过这些字节，不能充当命中率。
独立临时文件及替换写入避免不同进程共用未写完的文件，也不在替换失败前删除旧缓存。
诊断模式有验证和文件 I/O 开销，不用于性能计分；不据 shader 反推寄存器或 occupancy，
也不将 compute pipeline 的覆盖扩展为 graphics/ray-tracing pipeline 覆盖。

## Scalar math in Vulkan kernels / Vulkan 内核的标量数学

Forge 0.7.3 checks the operand type when generating SPIR-V. The Vulkan device
must provide `spirv_has_float64` for double precision. The table describes the
operations Forge can emit through its current GLSL.std.450 path.

Forge 0.7.3 在生成 SPIR-V 时检查操作数类型。双精度要求设备支持
`spirv_has_float64`。下表列出当前 GLSL.std.450 路径可生成的指令。

| Kernel functions / 内核函数 | f32 | f64 |
| --- | --- | --- |
| `ti.sqrt`, `ti.floor` | Supported / 支持 | Supported with device FP64 / 需要设备支持 |
| `ti.sin`, `ti.cos`, `ti.tan`, `ti.asin`, `ti.acos`, `ti.atan2` | Supported / 支持 | Compile error / 编译时报错 |
| `ti.exp`, `ti.log` | Supported / 支持 | Compile error / 编译时报错 |

For example, `Vulkan GLSL.std.450 Atan2 does not support f64 operands`
identifies a code generation limit. Forge keeps the requested precision.
Use CPU or CUDA for the double-precision functions in the last two rows.
An explicit cast to f32 is appropriate only after checking the input range
and error budget. The 3×3 symmetric solver `ti.sym_eig` uses Jacobi rotations
and no longer depends on these trigonometric functions.

若看到 `Vulkan GLSL.std.450 Atan2 does not support f64 operands`，说明当前
代码生成路径不支持该组合。Forge 不会自动降低精度。需要表中后两行函数的
双精度结果时可选择 CPU 或 CUDA。显式转换到 f32 前应核对输入范围与误差预算。
三阶实对称矩阵的 `ti.sym_eig` 使用 Jacobi 旋转，已消除对这些三角函数的依赖。

### Integer bit operations

`ti.math.clz(x)` counts leading zeros in the 32-bit representation of i32
and u32 values. Zero returns 32. Any value with the high bit set returns 0.
Vulkan uses `FindUMsb` for both input types.

`ti.math.clz(x)` 计算 i32 和 u32 的 32 位位串中前导零的数量。零返回 32，
最高位置位的输入返回 0。Vulkan 对两种输入均使用 `FindUMsb`。

Forge uses a 32-bit base for `OpBitCount`. Narrow integers are zero-extended
as bit patterns. For 64-bit integers Forge sums the counts of the two halves.
Extraction from a 64-bit packed field uses shifts, including when returning
the old value of an atomic add. These paths work without enabling
[`maintenance9`](https://docs.vulkan.org/spec/latest/appendices/spirvenv.html#VUID-RuntimeSpirv-None-10824).
Re-export frozen modules containing older SPIR-V. A JIT cache update
cannot replace instructions in an already distributed binary.

Vulkan 的位计数将窄整数按原位串零扩展，64 位整数分为两个 32 位半字后分别计数再相加。
64 位打包字段的读取和原子加返回旧值时的解包使用移位。已发布的旧 SPIR-V 需要重新导出。

Some drivers have returned incorrect negative-input results for signed
16-bit absolute value written back to 16-bit storage. If the issue reproduces,
use an explicit conditional negation in the kernel. The reported issue
also affected widening the input alone and writing the result back to i16.

部分驱动上，有符号 16 位负数取绝对值后写回 i16 可能得到错误结果。
若实机确认受到影响，可在内核中显式选择条件取负。仅在运算前扩宽再写回 i16
也可能触发该问题。下式保持原位宽，最小值 −32768 仍返回 −32768。

```python
# x is an i16 kernel expression
y = ti.select(x < ti.i16(0), -x, x)
```

This keeps the original width, including -32768 at the negative limit.
For a positive result of 32768, use an i32 expression and an i32 output.
Forge does not select this workaround by device name.

### Explicit floating-point round trips

With `fast_math=False`, Forge preserves the intermediate precision of a
direct Vulkan cast to a narrower float followed by a cast back to the
original type, for example `ti.f64(ti.f32(x))` for f64 input. The result
should agree with widening the stored intermediate under the same device
rounding mode. This does not select a rounding mode, change denormal
handling or guarantee NaN payloads. With fast math enabled, a driver may
combine the conversions under the [Vulkan expression evaluation rules](https://docs.vulkan.org/spec/latest/appendices/spirvenv.html#spirvenv-precision-operation).

The strict path covers adjacent casts and widening from local storage,
including a scalar lane of a vector. It negates the narrow value before
exact widening and reverses the sign afterwards.
The two arithmetic instructions carry [NoContraction](https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#_a_id_decoration_a_decoration).
No intermediate buffer or synchronization is needed. Updating Forge changes
the offline cache key for Vulkan kernels with fast math disabled. Regenerate
precompiled shaders if they rely on the intermediate rounding.

关闭 `fast_math` 时，Vulkan 内核保护连续窄化再扩宽以及从局部变量或向量分量
扩宽的中间精度。相同设备和舍入模式下，结果应与先存入窄类型数组再扩宽一致。
此约定不指定设备舍入模式、次正规数处理或 NaN 载荷。默认快速数学配置仍允许
驱动合并转换。升级后，关闭快速数学的 Vulkan 内核会使用新的离线缓存键。
依赖该行为的旧着色器需要重新导出。

### Floating powers on Vulkan / Vulkan 浮点幂

For negative bases, use an integer exponent when its value comes from a
field or a kernel argument. A floating exponent known to be an integer at
code generation time, such as `ti.pow(x, -2.0)`, also works for f32.
Small constant powers use multiplication and reciprocal. Larger f32 powers
use the magnitude and the known parity. A runtime floating exponent still
requires a positive base. A derivative with respect to a real exponent
requires a positive base even at integer values.

负底数的动态幂请用整数指数。对于 f32，代码生成时可识别的整数值浮点常量
（如 `-2.0`）也支持负底数。小整数次幂使用乘法和倒数，较大整数次幂按绝对值
和已知奇偶性求值。运行时浮点指数要求正底数。即使指数恰为整数，对实数指数
求导也要求正底数。
