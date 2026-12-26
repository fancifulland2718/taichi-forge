# Vulkan 原子操作与 AOT 兼容性

两个选项在所有设备上默认关闭。部署方可以在启动同一份 Runtime 前独立设置，无需重编译 Runtime。设备标识和驱动版本仅供诊断。LX PRO 在驱动包 `264.1.0.5153` 与 Forge 0.7.2 上有共享 FP64 原子误算及共享 U64 管线崩溃报告。受影响的部署应显式启用共享原子保护。CAS32 替代策略仍待原机复核。

## 两个独立开关

| 设置 | 默认值 | 生效时机 | 影响 |
| --- | --- | --- | --- |
| `TI_VULKAN_CAS32_ADD_ZERO=1` | 关闭 | 生成 SPIR-V | 对可读写的 StorageBuffer 上由 Forge 合成的 32 位数值 CAS 循环，使用整数原子加零取得初值。常规循环以失败的 CAS 返回值继续重试。 |
| `TI_VULKAN_DISABLE_SHARED_ATOMIC64=1` | 关闭 | 创建设备时读取，在构造计算管线时执行 | 拦截 Workgroup 地址上的 64 位原子指令，包括原生浮点操作和整数 CAS。 |

Python 前端也可用 `ti.init(arch=ti.vulkan, enable_fallback=False, vulkan_cas32_add_zero=True)` 选择 CAS32 策略。显式初始化参数优先。初始化后可查询两个选项的生效值。

```python
print(ti.lang.impl.current_cfg().vulkan_cas32_add_zero)
device = ti.tools.vulkan_runtime_diagnostics()["device"]
print(device["shared_atomic64_disabled"])
print(device["VK_EXT_shader_atomic_float"])
```

### StorageBuffer CAS32

这项实验仅改变原本执行数值 CAS 的目标，保留设备作用域、原有内存语义和成功更新前的返回值。普通只读加载、稀疏节点元数据、原生浮点加、Workgroup、物理地址指针和旧式 Uniform 缓冲区不在改写范围内。原子加零有写事务成本。报告中的 15 与 16 个描述符只区分了一个复现程序中的行为，Forge 不按描述符数量切换策略。

编译配置参与 Vulkan 缓存键。专用 SPIR-V 包在 produce 时确定策略，改变策略需要重新导出。统一 LLVM 定义库在 Vulkan prepare 时生成代码，借用 Runtime 时采用当前 Program 的配置，独立 Runtime 在创建编译器之前读取环境。已准备的调用保持原策略。要恢复原生成方式，在新进程中取消该选项，并使用默认策略导出的专用包或重新准备统一库。

### Workgroup 64 位原子

启用保护后，构造管线时按 SPIR-V 操作数的指针类型识别实际的原子指令。缓存命中和预编译包同样受保护。共享 FP32 原子、共享 FP64 普通读写及缓冲区 FP64 原子仍按各自能力执行。仅有求和结果可观察且允许改变加法顺序时，调用方可选择分层归约。Forge 不会自动改变依赖旧值的操作。取消设置或设为 `0` 后，新建设备按标准能力检查执行。

对于已报告共享原子误算或建管线崩溃的驱动，建议在应用的启动配置中设置
`TI_VULKAN_DISABLE_SHARED_ATOMIC64=1`，并在设备创建后检查
`shared_atomic64_disabled`。开关默认关闭，由部署方按驱动验证结果选择。
开启时，依赖旧值的操作仍需在支持该原子语义的环境执行。只要求最大绝对值或
最大绝对差时，支持 shaderFloat64 的设备可直接使用 `ti.algorithms.max_abs`
和 `max_abs_delta`，双精度路线采用无原子的树形归约。

独立导出时请区分普通存储与共享原子能力。若内核把旧值写到按 u64 位模式访问的
f64 存储缓冲，原生共享浮点原子路线也需要 `spirv_has_float64` 和
`spirv_has_int64`。共享 CAS 另需 `spirv_has_shared_atomic_int64`。
这两种原子路线均受显式共享 64 位原子保护控制。

## 双精度数学函数
下表按显式 f64 输入列出当前 Forge 代码生成能力。设备支持双精度存储与算术，
并不保证每个数学函数都有双精度实现。

| 调用 | CPU x64 | Vulkan |
| --- | --- | --- |
| `sqrt`、`floor` | 支持 | 需 shaderFloat64 |
| `exp`、`log`、`atan2`、`sin`、`cos` | 支持 | 需 shaderFloat64，当前 f64 数组存储另需 shaderInt64 |
| `tan`、`asin`、`acos` | 支持 | 当前 GLSL.std.450 路径最高支持 f32，显式 f64 在编译时报告不支持 |

`default_fp` 和 `fast_math` 均不能开启缺失的双精度实现。需要双精度时可把有关
计算放在 CPU 后端。仅当输入域与误差预算允许时才显式转换为 f32，并在目标驱动上
核对结果。将结果转回 f64 无法恢复中间精度。尤其需单独验证 `asin`、`acos`，
不同驱动的误差可能超过 1e−5。

### 方向角与正余弦

使用 `ti.atan2(gy, gx)`，第一个参数是纵分量，第二个是横分量，返回 [−π, π]
的弧度。即使默认浮点为 f32，显式 f64 输入也按双精度计算。以
`fast_math=False` 为精度基准。默认模式使用同一实现，周围表达式仍可被优化。
`ti.sin(r)` 和 `ti.cos(r)` 独立接受弧度，无需先调用方向角函数。

[示例](../../python/taichi_forge/examples/graph/direction.py)先计算方向角与独立
输入的正余弦，再用 θ 算 φ = 4(θ − α)、系数 1 + cos(φ)/8 和角导数 −sin(φ)/2。
当 (gy, gx) = (3, −4)、α = 0 时，后两项约为 0.8946 和 0.2688。Vulkan 数组
计划同时声明 `spirv_has_float64` 和 `spirv_has_int64`。仅做 f64 标量计算并写
i32 判断结果时无需后者。两者均无需双精度原子加法。

```shell
python -m taichi_forge.examples.graph.direction --arch vulkan --archive direction.tcm
python tests/python/aot/graph/aot_direction_probe.py vulkan direction.tcm
```

第二步只需 Runtime 和标准库。可设置测试进程的 `TI_TEST_VULKAN_DEVICE_INDEX`
重放同一 Vulkan 归档。四象限、负实轴两侧、分量共同缩放 2⁵⁰⁰ 或 2⁻⁵⁰⁰、
π/2 ± 2⁻³³ 和 2⁴⁰ + 0.125 弧度等样例的绝对误差低于 1e−12。

- 方向角取较小与较大分量的绝对值之比，再还原象限。保留符号位时，
  atan2(±0, +0) 为 ±0，atan2(±0, −0) 为 ±π，负实轴两侧按纵分量的符号区分。
  非零纵分量配零横分量得到 ±π/2。单个无穷分量按轴方向取极限，两个无穷
  分量按各自符号取对角方向。任一输入为 NaN 则返回 NaN。
- 正余弦对有限 binary64 输入按指数选取 2/π 的一段做 Payne–Hanek 规约，
  只将有限的局部象限计数转为整数。已检查最大有限值等代表输入。sin(±0)
  保留输入零的符号，cos(±0) 为 1。无穷或 NaN 输入返回 NaN。输入自身已
  舍入的相位无法恢复。该验证不保证全域正确舍入或跨设备逐位一致。
- 两个极小分量会先共同放大，原始位仍在时可处理次正规输入。上游已冲零
  的分量无法恢复，次正规结果也可能受设备冲零影响。复查缩放时可用
  atan2(2⁻⁵⁰⁰, 2⁵¹⁴)，结果约为 5.696189077778436e−306。曾观察到过度缩小
  两个分量会使分子提前归零。复查规约时可用最接近 π 的 binary64 值，
  先将负余角的低位取补再合成，可避免相消损失。

### 指数与自然对数

即使默认浮点为 f32，`ti.exp(x[i])`、`ti.log(j[i])` 仍按数组元素的显式 f64 类型
计算。输入须自始保留所需精度。以 `fast_math=False` 为精度基准。默认模式也用同一
双精度实现，周围表达式仍允许快速数学优化。已有 f32 路径不变。

[示例](../../python/taichi_forge/examples/graph/exp_log.py)用两个内核先计算衰减因子与
对数体积应变，再将它们相乘。Vulkan 导出时为这组数组声明
`caps=["spirv_has_float64", "spirv_has_int64"]`。计算本身拆用两个 32 位字，
若只读 f64 标量并写 i32 判断结果，无需 shaderInt64。归档在加载时核对设备能力。

```shell
python -m taichi_forge.examples.graph.exp_log --arch vulkan --archive exp_log.tcm
python tests/python/aot/graph/aot_exp_log_probe.py vulkan exp_log.tcm
```

第二步只需 Runtime 和标准库。可用 `TI_TEST_VULKAN_DEVICE_INDEX` 给验证脚本指定
设备索引。在两块支持上述能力的设备上重放同一归档，分别对照双精度参考，
`exp(±2⁻³³)` 与 1 有别，`log(1±2⁻³³)` 保留符号和大小，`exp(±500)`、
`log(2^±500)` 均为有限值。样例非零正规结果的相对误差低于 1e−12。
这组验证不保证全域正确舍入或跨设备逐位一致。

- 指数用分拆的 ln(2) 规约参数，在小区间求多项式，再乘两个正规范围内的 2 的幂。
  ±0 返回 1，+∞ 和上溢返回 +∞，−∞ 和完全下溢返回 +0。
  次正规结果依赖设备的渐进下溢行为，可能被冲零。
- 对数分解指数与尾数，在 1 附近用奇次级数避免抵消。±0 返回 −∞，负数含 −∞
  返回 NaN，+∞ 返回 +∞，1 返回 0。保留原始位的正次正规输入按尾数归一化。
  若上游已冲零则按零处理。两项对 NaN 均返回 NaN，不保证载荷。

复查边界时可取 `x = 709.782712893384`。开发时曾观察到单独约束第一次减法仍使
`exp(x)` 提前上溢。对规约乘减和最终缩放分别施加 `NoContraction` 后，
两块显卡均返回约 1.7976931348622732e308，再增大一个浮点间距才上溢。
驱动优化的具体步骤未确认。若改动规约或着色器优化，应同时重查这两个输入。

## 区分加载错误和准备错误

- 专用包能力不足时保留 `TI_ERROR_INCOMPATIBLE_MODULE`。错误中的 `required`、`enabled`、`missing` 可用于选择匹配的包。Vulkan 诊断另列 `VK_EXT_shader_atomic_float` 的枚举和启用状态，以及缓冲区和共享 FP32 AtomicAdd 的物理查询值和逻辑启用值。未查询或无法获知的信息用 `null` 表示。需要原生浮点原子指令的包仍需满足原能力要求。
- 任务布局构造失败时保留首个错误、kernel 名、从零开始的任务编号和任务名。描述符超限信息列出需求量、可用量及相关上限。普通与 update-after-bind 容量按原规则计算。失败的登记会重放首错，修正资源后需重新建立登记。
- Vulkan 共享整数 `atomic_mul` 保留实际指针的符号与位宽。64 位路径要求 `spirv_has_int64` 和 `spirv_has_shared_atomic_int64`，另受设备策略限制。CPU 的共享工作组在既有顺序执行阶段可把乘法降为加载、乘法和存储，保留更新前的值。

## 多设备上的累加计划

`scatter_add` 与 `grouped_reduce` 的原生 f64 原子路线要求**消费端**具备
`spirv_has_float64` 和 `spirv_has_atomic_float64_add`。仅支持 f64 存储或原子
最小值和最大值不能满足加法要求。多设备环境中，前端自动选择的设备可能与独立
Runtime 的默认索引 0 不同。

实测可用 `tests/python/aot/algorithms/test_aot_scatter_add.py` 和
`test_aot_grouped_reduce.py` 中的 `sequence_runtime_only_and_borrowed` 用例复核。
导出端支持 f64 原子加法、独立端缺少该能力时，两条旧路线均在准备阶段拒绝。
将测试进程的 `TI_TEST_VULKAN_DEVICE_INDEX` 指向与导出端能力相符的设备后，两项通过。
该变量由测试脚本读取。应用应核对 `Runtime("vulkan", device_index=...)` 的
`device_capabilities()`。对于连续一维 f64 数组和 i32 键，可在导出前显式选择
[`method="ordered"`](native_algorithms.zh.md)。
在实测的两类消费端上，同一份 Vulkan 归档均能保留 2⁻³³ 残差。归档只要求
shaderInt64 与 shaderFloat64 以及基础 SPIR-V 版本。可分别设置测试进程的
`TI_TEST_VULKAN_DEVICE_INDEX`，用同一个 `ordered.tcm` 运行
`aot_ordered_sum_probe.py vulkan ordered.tcm` 复核。脚本报告实际 f64 原子加法能力。

已有原子计划仍按原能力检查执行。原生分组计划缺少 f64 原子加法时，准备错误
仍可能同时提到类型和数量。应先核对消费端能力，再检查绑定。若将来要在准备前
精确分类此类失败，再复查原生计划的能力声明。`device_scatter_sum` 则在任一有效
下标越界时拒绝整批，且每次覆盖，不能直接替换上述两种逐项跳过非法键的求和。

## 资源布局的验收范围

外部 LX PRO 小场景已验证通用包及 Vulkan 专用包能建立 74 个启用
update-after-bind 的 SSBO 和 1 个普通 UBO 的布局，并读回 FEM 和 MPM 结果。
这项证据未覆盖逐槽读写、258 或 332 个 SSBO 及完整渲染。大布局应等驱动风险解除后
分级验证，分别记录布局创建、管线创建、调度及最终读回。

## 待执行的复核

| 项目 | 检查方式 |
| --- | --- |
| 共享乘法 | `tests/python/parallel/test_shared_atomic_mul.py` 覆盖 16 组各 64 线程，核对逐组乘积及旧值，并检查模型尺寸变化。 |
| 首错 | `GfxAotValidation.StorageLimitPreservesFirstFailureAtThirdTask` 注入第三个任务的容量不足。`tests/python/vulkan/test_vulkan_aot_pipeline_errors.py` 另用不连续布局核对 C API 和 Python。 |
| CAS32 | `tests/python/vulkan/test_vulkan_cas32.py` 读取实际着色器中的存储缓冲区数量、初读和交换指令，交替冷编译与磁盘命中，逐槽检查 15、16、21、24 个缓冲区和旧值。运行测试时若已选择加零策略，常规策略仅作编译与缓存对照。 |
| FP64 | `tests/python/vulkan/test_vulkan_atomic_policy.py`、`test_aot_shared_atomic.py` 检查加、减、乘、最小、最大及可用的原生与 CAS 路径，保留共享 FP32 和缓冲区 FP64 对照。 |
| AOT 能力 | `tests/python/aot/execution/test_aot_device_capabilities.py` 核对缺项和设备报告。另需使用 LX PRO 对照原生包与以 CAS 为目标重新生成的专用包。 |

还需在原机使用原始 8 粒子输入、步序和参考轨迹逐步回放 100 步，检查非有限值、最大速度误差和首次偏离。这里的逐槽计数不能替代该回放。独立 Vulkan 程序的 258 个 SSBO 管线异常仍单独跟踪。
