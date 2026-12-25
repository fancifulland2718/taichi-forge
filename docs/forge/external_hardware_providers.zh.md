# 可选外部硬件 Provider 配置指南

[English version](external_hardware_providers.en.md)

Taichi Forge 的官方 runtime wheel 始终保持 driver-only。可选 CUDA/vendor library 由
应用自行安装和绑定版本，只在显式 probe 或实际使用时加载，并且绝不因此新增
`cu12`/`cu13` Forge wheel 变体。本文说明这一用户管理边界，并为 simulation 与 rendering
中最相关的可选 library 给出推荐配置。

本文是安装与部署指南。安装 library 本身不会选择执行路线；下列有界 operation 已有显式
retained-provider API，而 discovery probe 始终不执行算法。

`ti.hardware.report().compiled_backends` 表示原生构建包含的后端，不表示设备可用性。
被动报告不会初始化 CUDA 或 Vulkan 设备；显式探测一个外部 provider 也不会枚举无关
后端的设备。能否实际执行仍由 runtime 初始化和具体 workload 检查决定。

## 支持状态与调用边界

| Library | Forge 状态 | 安装责任方 | Forge 发现方式 | 调用位置 |
| --- | --- | --- | --- | --- |
| cuBLAS | 已注册 provider | 用户 CUDA 环境 | `ti.hardware.probe("cublas")` | direct Python 或 root Graph；不能在 kernel 内调用 |
| cuSOLVERDn | 显式 device Cholesky | 用户 CUDA 环境 | `ti.hardware.probe("cusolverdn")` | 固定绑定、可选 retained CUDA Graph/root command；无自动选择或内建 solver recipe generator |
| cuSPARSE | 已注册 provider | 用户 CUDA 环境 | `ti.hardware.probe("cusparse")` | 领域级 auto/explicit 或 root Graph；不能在 kernel 内调用 |
| cuFFT | 已注册 provider | 用户 CUDA 环境 | `ti.hardware.probe("cufft")` | 显式 plan 或 root Graph；不能在 kernel 内调用 |
| VkFFT 1.3.4 | 可选 ABI1 Vulkan JIT adapter | 当前 runtime 构建配置包含，旧产物可能没有 | `ti.hardware.probe("vkfft")` 或显式路径 | 固定存储计划/root Graph；匹配扩展支持显式 batch 与完整 Graph secondary recipe |
| cuDSS 0.8.x | 已注册 bundled-adapter ABI | Forge 提供 adapter；用户提供 vendor runtime | `ti.hardware.probe("cudss", library_path=...)` | 领域级 auto/explicit 或 root Graph；不能在 kernel 内调用 |
| OptiX ABI 105 / 118 | 已注册 bundled-adapter ABI | Forge 提供 adapter；用户/driver 提供 vendor runtime | `ti.hardware.probe("optix", library_path=...)` | 显式 scene/launch 或 root Graph；不能在 kernel 内调用 |
| Vulkan driver/ICD | 后端驱动依赖 | OS/GPU driver 安装 | `ti.init(arch=ti.vulkan)` 加 capability query | kernel 与已公开 native Vulkan API |
| cuSPARSELt 0.8.x-0.9.x | 已注册 bundled-adapter ABI | Forge 提供 adapter；用户安装可选包 | `ti.hardware.tensor.CusparseLtProvider` / `ti.linalg.record_sparse_matmul` | retained FP16 2:4 capture 与完整 shared-A matmul recipe；无 kernel intrinsic 或自动 rewrite |
| cuTENSOR 2.0.x-2.7.x | 已注册 bundled-adapter ABI | Forge 提供 adapter；用户安装可选包 | `ti.hardware.tensor.CutensorProvider` / `ti.linalg.record_contraction` | retained root Graph capture 与完整 contraction 数据流；无 kernel intrinsic 或隐式 auto rewrite |
| AmgX stable C API | 已注册 bundled-adapter ABI | Forge 提供 adapter；用户源码构建 | `ti.hardware.probe(...)` 或 `ti.hardware.linalg.AmgxProvider` | host CSR 拓扑，host/device 数值与向量；显式 host 控制的 Graph/AOT 操作 |
| NCCL | 不属于 Forge 当前单 GPU 范围 | 用户安装系统包 | 没有公开 Forge probe 或执行 API | 仅外部 multi-GPU communication |

已注册外部 provider 会出现在 `ti.hardware.providers()` 中。它们的 probe 检查有界版本族和
execution-symbol surface，但不创建 plan，也不资格化 workload。执行只通过已说明的领域 API
或显式 provider/plan API 开始。NCCL 仍未注册。

这些 host library 都不能从 `@ti.kernel` 内调用。当前只有文档明确说明的领域 API 可以自动
选择，例如已资格化的 cuSPARSE SpMV 与 cuDSS solver selection。安装 cuSPARSELt、
cuTENSOR、AmgX 或 NCCL 绝不会触发 compiler rewrite。

### Recording 与完整 recipe 搜索是不同能力

下表描述当前源码 API，不代表所有 vendor release、driver、GPU 或 workload 均已资格化。
库可以执行或录制，不等于其算法已作为 CompileIQ 搜索轴开放。

`ti.hardware.capability(operation_id).to_dict()["recipe_search"]` 提供静态的语义/provider 入口及更窄的
适用范围，与专家执行和 `graph_integration` 分开；它不加载可选库，也不证明当前 workload 可用。
`no_builtin_entry_declared` 只表示该 operation 未声明内建完整 recipe 入口，不禁止应用提供自己的 provider。

| Operation | 语义入口与准备 | Graph 与搜索边界 |
| --- | --- | --- |
| 固定 pattern 稀疏-稠密乘法 | `SparseMatrix.record_spmm(...)`，随后 `operation.prepare(input_array, output_array)` | CUDA f32 CSR / 紧凑 row-major 稠密数组；通过 `GraphBuilder.append_native()` 追加。显式 `ti.hardware.linalg.SparseSpmmRecipeProvider()` 将冻结的 direct/preprocessed 策略加入完整 recipe。 |
| 批量一维、二维或三维复数 FFT | `ti.linalg.record_fft(...)`，随后 `operation.prepare()` | CUDA 紧凑 f32 数组，末轴长度为 2，依次存放实部和虚部。仅二维 C2C 可通过 `ti.hardware.fft.FftRecipeProvider()` 追加逐图像列计划，以及 native 支持时的跨 batch 列计划。 |
| 批量一维、二维或三维实数 FFT | `ti.linalg.record_fft(..., transform="r2c"/"c2r")`，随后 `operation.prepare()` | CUDA 紧凑 f32 实数数组与 Hermitian 半谱数组。Graph 将 C2R 输入声明为可读写。 |
| cuSOLVERDn device Cholesky | `provider.cholesky_plan(...).bind(...)`，随后 `binding.capture(...)` | 固定 factor/solve CUDA Graph 与 root 有序录制；不是内建 solver recipe generator 或 enclosing mixed capture。 |
| CUTLASS matmul addon | `ti.linalg.record_matmul(...)` 加 `CutlassMatmulRecipeProvider(manifest_path)` | 显式 FP32 SIMT 完整 direct/split-K/epilogue region，用户构建 Toolkit addon；不偷偷改 TF32，不搜索裸 kernel 参数或隐式 provider 路由。 |
| FidelityFX Parallel Sort | `ti.hardware.sort.VulkanParallelSortPlan(...)` | 固定 u32 stable key/payload sort、源码 JIT 与 root 有序录制；属于显式执行能力，不是固定 sort CompileIQ 轴。 |
| Toolkit reset-monoid segmented scan | 既有 `GraphBuilder.segmented_scan()` 加 `taichi_forge.hardware.source_providers` 中的 `CubSegmentedScanRecipeProvider(manifest_path)` | 可选 source-provider addon；有界 i32/u32 sum 与不可变 segmented layout。prepared capture、workspace 和 head-bitset 生命周期形成物理 recipe；addon 不在 portable runtime wheel 内。 |
| Driver-native segmented scan | `GraphBuilder.segmented_scan()` 与默认 recipe providers | 固定、互不重叠的 i32/u32 数组和不可变 segment；global correction 使用 retained CUDA recording 与 Graph-bound scratch，不依赖外部 Toolkit 库；仍是 fixed-resource action，不是 binding-frame region。 |
| Vulkan VkFFT | 固定存储计划/root Graph；显式 `VulkanFftRecipeProvider` | batch scratch 复用与 Vulkan 不可变 secondary Graph；不是 CUDA binding frame 或 vendor 路由轴。 |
| 其他 cuSPARSE / cuFFT / cuDSS expert operation | 既有显式 plan 和已说明的 root Graph recording | recording 本身不提供 recipe generator；cuDSS root 有序调用不能描述成 CUDA Graph capture。 |
| 共享 pattern 的 sparse-solve region | `ti.linalg.record_sparse_solve(...)`，然后 `operation.prepare()` | 显式 `ti.hardware.linalg.SparseSolveRecipeProvider()` 搜索完整排序/factor 生命周期及 Graph-owned capture；与旧 cuDSS root 有序录制分开。 |
| cuBLASLt matmul region | `ti.linalg.record_matmul(...)`，随后 `operation.prepare()` | CUDA 紧凑 scalar-f32、固定形状及可选 strided batch。显式 `ti.hardware.linalg.MatmulRecipeProvider()` 组合冻结算法/workspace、真实输入打包、独立/融合 ReLU；通过上述公共 operation/provider API 接入。 |
| cuTENSOR contraction region | `ti.linalg.record_contraction(...)`，然后 `operation.prepare()` | 显式 `ti.hardware.tensor.ContractionRecipeProvider()` 组合真实输入重排与 vendor/separate epilogue，持有 workspace 并支持 immutable binding frames。 |
| cuSPARSELt shared-A region | `ti.linalg.record_sparse_matmul(...)`，然后 `operation.prepare()` | 显式 `ti.hardware.tensor.SparseMatmulRecipeProvider()` 搜索冻结的算法/资源/epilogue 数据流；当前 A 每 invocation 压缩一次，不做跨 replay 值缓存。 |
| AmgX | 下文的显式 provider plan 和 `binding.graph_action()` | host 控制的 Graph 组合及 AOT 重建；无 CUDA capture 或自动 recipe 选择。 |

先准备数学 operation，再 freeze Graph。SpMM/FFT/matmul/contraction 要求显式的 finite-input / f32 tolerance 合同，
Forge 不在每次 replay 扫描数值。默认 FFT 正向、逆向均不归一化，连续应用两者会将输入乘以 `math.prod(dimensions)`。
layout、精度和归一化属于语义要求，不是优化器选择。vendor 不开放的内部信息报告为 unknown，
不能据此虚构内部 kernel 数。

### Matmul 准备与复用

语义为 `D = activation(alpha * op(A) @ op(B) + beta * D)`，activation 支持 `identity` 或 `relu`。
transpose、系数、dtype、形状和调用者确认的 tolerance 都是语义事实，不是搜索轴。输入值可在每次 replay 改变；
输出不能与任一输入重叠，输入之间允许只读别名。tolerance 声明不自动保证任意输入的精度，仍由 evaluator/下游验证。

```python
operation = ti.linalg.record_matmul(
    512, 512, 512, transpose_a=True, activation="relu",
    absolute_tolerance=2e-5, relative_tolerance=2e-5,
)
operation.prepare(workspace_limit_bytes=32 << 20, heuristic_limit=4)
builder = ti.graph.GraphBuilder()
builder.append_native(operation)
definition = builder.freeze()
providers = (*ti.graph.default_recipe_providers(),
             ti.hardware.linalg.MatmulRecipeProvider())
```

把同一 provider set 与常规 workload/evaluation/backend 合同传给 `definition.search_recipes()`；CompileIQ
只调度完整 recipe ID。`definition.compile()` 物化 baseline。此语义描述必须先 **freeze 再执行**，不是可以直接
运行的专家 plan。prepare 只查询元数据、冻结公开算法配置，不序列化 opaque 执行字节、不执行 matmul，也不分配
候选 GPU workspace。物化时只重建所请求的计划和精确 workspace，不重跑 heuristic。
选中输入转置打包时，每次 replay 都刷新 Graph 私有数组，不假设输入恒定、不引入隐式值缓存。仅改变等价描述符
写法不生成布局候选。融合 activation 的中间输出不可见；需要该输出时应建立分开的语义操作。

与 `decision.selection_artifact` 一起保存 `operation.preparation_artifact()`。新进程用相同参数构造
`record_matmul(..., preparation=saved)` 和等价 Graph，再调用 `resolve_recipe(saved_selection, providers=providers)`
与 `materialize(selection)`。导入的准备耗时仍是历史事实；设备/component/配置漂移在冷边界拒绝，不静默替换算法。
operation.close 不破坏存活 Graph 持有的计划。固定绑定检查放在 Graph.bind 发布边界，immutable binding replay
不增加 matmul 数值扫描或 provider 校验。

支持的 native runtime 还可组合不可变参数帧 recipe；仅有 typed matmul capture、尚无 frame 能力的旧 runtime
不会生成这一组合。cuBLASLt 及传递库仍由用户配置（`TI_CUBLASLT_LIBRARY_PATH`），不改变普通 kernel、runtime auto
或 wheel 依赖类别。精确 workspace/私有数组与参数映像单列，vendor/driver 未知存储不伪装为零。融合和打包都不是
通用赢家，host、device 和显存证据分开判断。

JIT matmul 执行与 typed Graph 捕获共用 cuBLASLt 计划 adapter
（`taichi-forge-cublaslt-provider-c-abi2`）。每个执行计划拥有自己的厂商描述符与 handle，
候选发现所需的另一 handle 按需创建。冻结选择恢复不重新搜索，暖 Graph 重放不调用 provider。
`heuristic_limit` 仍需显式指定、默认4，数量受厂商正 int32 参数限制，不再额外限制为32个候选；
workspace 上限必须能由平台 `size_t` 表示。独立 SDK 计划 API、AOT 资源重建以及普通计划/
typed capture recording 导出已提供；恢复要求匹配 cuBLASLt 版本，不重搜算法。
普通 `record_matmul` 与已选 matmul recipe 也可导出实际打包和融合/独立 epilogue，
保留原始公开输入约束与私有存储；条件/parallel 内组合仍需独立资格，参见 [SDK 组件合同](aot_sdk.zh.md)。

共享 CUDA operand-packing helper 对宽轴使用带 padding、warp 连续访存的 tile，对窄轴保留紧凑 tile，
只根据冻结 shape 选择。matmul 与 contraction 复用同一 lowering，不新增 vendor 依赖或公开 block/tile 轴。
实现 identity 属于 preparation provenance，lowering 更新后不会静默复用旧 packing 观测。
较大的 per-block shared storage 不是额外持久 Graph workspace，packing 收益也不代表整体 GEMM 加速。

### FFT 与 SpMM 准备及复用

变换尺寸传入 `(N,)`、`(H, N)` 或 `(D, H, N)`。输入和输出使用不同的数组。C2C 在变换尺寸后追加
实部和虚部所在的轴，仅当 `batch_count > 1` 时在最前面增加批轴。例如两组三维变换的输入和输出形状
均为 `(2, D, H, N, 2)`。JIT 绑定和 AOT 准备都要求精确形状，即使标量总数相同也不能交换轴。

两种二维 C2C 分解都先批量变换所有行，再利用输出数组原地变换列，无额外 dense transpose buffer。
逐图像方案在列阶段调用 batch 数次；跨 batch 方案每列调用一次，单次批量处理独立图像。这改变物理
launch 和访存组织，不改变数学归一化或布局；都不是通用赢家，whole-transform 也可能优于两者。
`prepare()` 记录实际 workspace/准备事实；FFT provider domain 扩展使旧 provider-bound 搜索证据失效，
不与 wheel commit 绑定。旧 native 不生成新增策略；导入的选择若需要它，物化时明确失败，不替换成其他计划。

FFT Graph recording 只持有所用的物理计划，不反向持有搜索 operation 的全部候选计划。`operation.close()`
释放 operation 的准备阶段所有权，并禁止继续调用它的 `prepare()` 或 `compile()`；已构建 Graph 的计划租约
继续有效。未使用计划在最后一个执行拥有者释放后可退休。冻结 recipe 元数据仍可读取，后续物化只重建所请求的
已退休计划，在该冷边界核对 component/workspace 与准备事实是否一致。冻结 definition 持有 FFT 描述，
不再持有 baseline 计划；释放搜索 operation 与 builder 后可仅驻留所选计划，其他仍存活的 Graph 则合法保有
自己的计划。baseline `definition.compile()` 在编译边界重新获取计划，不在 replay 时恢复。
跨进程无计划恢复时，与搜索 selection artifact 一起保存 `operation.preparation_artifact()`。在新进程用
相同参数重建 `record_fft(..., preparation=saved_preparation)`，加入等价 builder 后 freeze，再正常调用
`definition.resolve_recipe(...)` 和 `definition.materialize(...)`。这条路径不要调用 `prepare()`，否则会
显式准备全部导入候选。freeze、catalog discovery、选择解析均不创建 FFT 计划，物化只创建所请求的计划。
此功能需要新的 native capture-description 能力；旧兼容 runtime 仍可运行普通 FFT，但会明确拒绝该恢复路径。

FFT 输出缩放是显式数学合同，不是库路由：

```python
operation = ti.linalg.record_fft(
    (1024, 1024), batch_count=2, direction="inverse",
    output_scale=1 / (1024 * 1024),
    absolute_tolerance=2e-6, relative_tolerance=3e-5,
)
operation.prepare(
    lto_callbacks=True,
    nvrtc_library=nvrtc_path,       # 调用者提供的绝对库路径
    nvjitlink_library=nvjitlink_path,
)
```

默认 `output_scale=1` 保持不归一化行为；其他有限 f32 系数在 FFT 后应用。已有物理计划追加 Forge 缩放 kernel，
可选 whole-transform LTO 候选则融合到 cuFFT store；两者数学目标相同。用现有 `FftRecipeProvider` 搜索完整
recipe，准备候选不会选择它，也不启用 runtime auto。仅二维 C2C 能将缩放融合到 store callback。
不开放任意 callback 代码、通用 load/store 回调或可变 callerInfo 状态。
独立缩放 kernel 使用 32 位有符号索引，因此非单位缩放的输出标量总数最多为 `2**31 - 1`，
计入所有批次和复数分量。新版缩放 kernel 改变了带缩放的基准计划的物理标识。
这些 Graph 可以复用兼容的计划准备信息，需重新选择执行方案。

实数变换使用同一个语义入口：

```python
forward = ti.linalg.record_fft(
    (height, width), transform="r2c", input="signal", output="spectrum",
    absolute_tolerance=1e-4, relative_tolerance=1e-4,
)
inverse = ti.linalg.record_fft(
    (height, width), transform="c2r", input="spectrum", output="reconstructed",
    output_scale=1 / (height * width),
    absolute_tolerance=1e-4, relative_tolerance=1e-4,
)
```

R2C 仅将实数数组的最后一维 `N` 替换为 `(N // 2 + 1, 2)`，C2R 反向转换。其余轴保留，
包括 `batch_count > 1` 时的批轴。`N` 可以为奇数或偶数。C2R 要求合法 Hermitian spectrum，
包括实数 self-conjugate bins。**C2R 即使 out-of-place 也会覆盖输入**，recording 在 freeze 时声明该写依赖。
每次 replay 前应重新生成 spectrum，通常由 Graph 内的上游 FFT/producer 完成；不会隐式复制来保留输入，
也不会每次检查频谱对称性。默认不归一化，上面的 output_scale 显式实现归一化逆变换。

三种维度的实数 FFT 以及一维和三维 C2C 都只使用完整变换计划，支持无计划恢复、外层 Graph
执行策略搜索、immutable binding frames 和显式缩放。`prepare(lto_callbacks=True)` 会在加载编译器前
拒绝这些变换。Graph 对一维复用 `CufftPlan1D`，对二维和三维复用 `CufftPlanND`。输入变更遵循
[cuFFT data-layout 合同](https://docs.nvidia.com/cuda/cufft/index.html#data-layout)。

普通独立缩放不需要 NVRTC/nvJitLink。LTO 候选需要兼容的外部 cuFFT/NVRTC/nvJitLink 和 native callback-plan
能力，不向 portable wheel 增加这些 shared runtime 依赖。Windows 动态 cuFFT 支持 LTO callback，不能与
legacy 静态库回调混淆；版本关系遵循 [NVIDIA callback 合同](https://docs.nvidia.com/cuda/cufft/index.html#lto-load-and-store-callback-routines)，
cuFFT 的传递依赖仍须在进程库搜索路径中可见。显式路径标识所提供的编译器/链接器，不代表已验证所有 CUDA 组合。
缺依赖或准备失败不会静默丢掉缩放，也不会把所请求 callback 换成普通 FFT；已有非 callback 候选仍可使用。

准备 artifact 保存 callback source/LTO 身份及 compiler/linker 事实；freeze/resolve 不反序列化 executable 或
vendor plan。选中 callback 的冷物化重编译受控源码并核对这些事实，replay 没有编译、库探测、callerInfo 更新或
新增同步。无需新增整尺寸缓冲；vendor workspace 按计划报告，opaque driver/module 驻留不因此记为零。
JIT 准备时间属于成本，不作为性能准入门禁。

SpMM 通过 `matrix.record_spmm(..., preparation=saved_preparation)` 使用同样的准备 JSON/选择恢复流程。
native 支持计划租约时，`operation.close()` 只释放搜索拥有的计划；同一 matrix/RHS/algorithm 的计划仍与
存活 Graph 命令和原有专家接口缓存共享。冻结 definition 持有矩阵身份和预期事实，不持有 baseline 计划。
与 FFT 不同，SpMM 创建所选计划需要真实 dense bindings：freeze、resolve、materialize 均不创建计划，
准备参数帧的 bind（普通 executor 则是首次 native preparation）只创建并核对所选计划。导入准备事实不代表
已经测量恢复耗时。workspace 是计划分配量，不是 driver 总驻留或 device peak。旧 runtime 保持原矩阵缓存，
明确拒绝 selected-only artifact 导入。

准备 artifact 仅包含预期 JSON 事实，不含 Python executable 或 vendor 二进制。恢复时核对语义、设备和 component，
物化时再次核对实际所选计划的 component/workspace；库探测只在这个显式冷边界发生。报告标明导入的准备观测属于
历史数据，计划重建的实测另行记录。库名/版本相同不证明二进制身份或生产性能，该 artifact 不是 AOT 或二进制缓存。

这些 provider 需要在 `definition.search_recipes(engine="compileiq", providers=..., ...)` 中，
与 `ti.graph.default_recipe_providers()` 一同显式传入；没有匹配的已准备语义 region 时，不能凭
provider 名称制造 region。维护的魔改 CompileIQ fork 只调度 opaque complete-recipe identity；
Forge 负责组合、冻结物理配置和物化。计划重建失败不能静默改选另一 vendor heuristic。
安装库或选中一个实测 recipe 都不改变普通 runtime auto。

选择报告保留 setup/first/steady 成本、声明的数值合同、component identity 和显存范围。
CompileIQ 的 trial memory 最大观测值不是 driver 实测的 device peak。冷物化、after-evaluator
资源快照、请求 workspace 和 pool reservation 是不同观测；缺测写 unavailable，不能填零。
生产采用由下游 workload 的实际复用次数和精度要求决定。search、resume、选择重解析和生命周期
成本报告见 [Graph API 参考](forge_api_reference.zh.md)。

已准备的 FFT、SpMM region 策略也可与默认 CUDA immutable binding-frame 执行器组合。计算 region
仍独占其语义覆盖；执行器包围装配后的计算，不替换计算本身。只有显式声明兼容的 region provider
参与，一个 recipe 最多选择一个执行器，其他 family 不会自动获得兼容性。物化保留所选固定计划，
`graph.bind(...)` 在排队 replay 前准备不可变参数帧；传入普通 mapping 仍包含准备成本。组合可在
保留所选 device 算法的同时减少 host 重提交，但不保证所有组合更快或显存更少。

### 显式启用的诊断设施

NVTX 3 标注使用随构建引入的 header，不要求 `nvToolsExt` shared library；用于显式 profiling 中
关联 stage/trial/recipe 与 GPU 工作，不是物理策略或自动性能门槛。

`ti.hardware.gpu_environment()` 显式采集 NVIDIA 设备的 driver-provided NVML 信息。
在同一线程以 `ti.hardware.capture_trial_environment()` 包围 `session.run(evaluator)`，可把边界
观测附加到报告。NVML 缺失或字段不支持时返回结构化 unavailable。NVML 显存是全设备值，包含
其他进程，不是 recipe/process peak；clock、power、temperature 快照也不是 trial 均值。
采集没有 replay 轮询线程或额外 device 同步，但 host 采集时间计入外层搜索预算。被动
`report()` / `telemetry()` 不会隐式启用它或探测外部库。

## 打包与版本规则

所有可选 provider 都应遵守以下规则：

1. 正常安装 Forge，随后在应用环境中安装可选 vendor 包；不得把 vendor runtime 复制进
   Forge wheel 或 Forge package 目录。Forge 自有的薄 C-ABI adapter 可以位于现有 runtime
   wheel，但不得链接或携带 vendor runtime。
2. 同一个环境中，同一种 library 只选择一个 CUDA-major package family。`-cu12` 或
   `-cu13` 后缀描述 vendor package，不描述 Forge wheel。
3. 核对 GPU architecture、driver、provider release、CUDA family、OS 与 Forge operation
   合同的交集。Forge CUDA kernel 可运行不能证明可选 provider 兼容。
4. Forge provider 支持显式路径时，优先绑定绝对 `library_path`；否则必须在 Python process
   启动前配置 OS loader。
5. 在应用部署 manifest 中记录选中的 package version 与解析后的 shared-library path；不要
   依赖搜索顺序中偶然出现的第一个看似兼容 DLL/shared object。
6. 先做显式 probe，再用与生产一致的 dtype 和 operation family 跑最小正确性检查。probe
   成功只证明 discovery 和 ABI symbol，不证明数值正确性或性能。

对于 Python wheel 安装的 component，以下命令可以列出真实文件，而不假定 package 布局：

```bash
python -m pip show -f PACKAGE_NAME
```

Linux 应在 process 启动前，把所选 `.so` 所在目录写入 adapter RPATH 或
`LD_LIBRARY_PATH`。Windows 应把所选 `.dll` 所在目录加入当前 process 的 `PATH`；也可以在
native load 之前调用 `os.add_dll_directory()`。transitive dependency 目录必须在同一时间段
保持可见。

不要用 `setx PATH` 验证当前 shell：它只影响未来启动的 process。在 PowerShell 中，临时
测试应使用 `$env:PATH`。

### Vulkan driver、ICD 与 SDK 边界

官方 Forge wheel 的普通 Vulkan 使用需要兼容 GPU driver 与 Vulkan ICD，但不要求用户安装
Vulkan SDK。device extension 与 feature combination 会在 runtime 资格化，不支持的切片
fail closed。安装 validation layer 或更新 SDK 不能增加 driver 没有暴露的 device feature。

Vulkan SDK 是提供 header、tool 与 validation 的源码构建/开发依赖，不是可选执行 provider，
也不能成为创建 Vulkan-versioned Forge wheel 的理由。未来任何 external Vulkan library 都
必须定义自己的 provider ABI 与 lifetime 合同，不能仅因环境中存在 SDK 就被隐式加载。

### 可选 CUDA 编译与 recipe 搜索

普通 Forge CUDA kernel 使用 Driver JIT，不启动外部编译器。部署确需外部 PTX assembler 时，
在初始化前显式配置：

```powershell
$env:TI_CUDA_PTXAS_MODE = "external"
$env:TI_CUDA_PTXAS_PATH = "C:\vendor\cuda\bin\ptxas.exe"
```

编译器由应用提供，需与 GPU 和驱动兼容。编译/缓存准备与稳态执行是不同成本；
显式请求的编译器失败会报错，不会静默换实现。runtime 存活时不要切换编译 provider；
先完成在途工作，再建立新 runtime。

完整 Graph recipe 搜索是独立的公共流程。请在 Forge 所在 Python 环境安装
[维护版 CompileIQ fork](https://github.com/fancifulland2718/CompileIQ) 的兼容 wheel。
普通上游 `pip install compileiq` 不能替代它。fork 支持 Python 3.10–3.14；
兼容性由所需协议/API 能力决定，不与某个 Git commit 绑定。

使用 `definition.search_recipes(engine="compileiq", ...)`，完整用法见
[recipe 接入](graph_recipe_integration.zh.md)。搜索对象是完整执行方案，不是 PTXAS 参数、
库名或单 kernel 参数。可选 Toolkit 源码 addon 的构建/运行要求另见下文。

## 用户环境中的已注册 provider

### cuSOLVERDn device Cholesky

`ti.hardware.linalg.CusolverDnProvider` 显式使用用户安装的稠密 SPD 求解库。Forge 提供延迟加载的公共 provider C-ABI
adapter，不打包 vendor runtime 或其 CUDA 依赖。可以传入库文件/目录、设置 `TI_CUSOLVERDN_LIBRARY_PATH`，
或安装兼容的 NVIDIA cuSOLVER component package；传递依赖也必须可被加载。
`ti.hardware.probe("cusolverdn", library_path=...)` 只检查符号和版本，不代表执行资格化或自动选用。

JIT 与原生消费者通过 provider ABI 2、execution ABI 1 共享 Cholesky 计划实现。
adapter 持有 vendor handle、参数和 host workspace；调用者保留 factor、status 与
device workspace，直至执行退休。存在活计划时拒绝关闭 runtime。可选 SDK 组件
`TaichiSDKProvider_cusolverdn` 安装 adapter 和 `forge_cusolverdn_provider.h`，
构建 adapter 不需要厂商头文件。保留式 recording 也支持 AOT 资源重建和 Graph 自动
导出：solve-only 使用 `snapshot_state=True` 保存实际因子，重新分解路线不保存无用
旧因子。详见 [AOT Cholesky 合同](aot_sdk.zh.md#cusolverdn-保留式-cholesky-recording)，
包括前后 kernel 使用设备状态时的显式映射。执行需要 CUDA；CPU 和 Vulkan 不增加厂商库依赖。

```python
with ti.hardware.linalg.CusolverDnProvider(library_path) as provider:
    with provider.cholesky_plan(n, rhs_count=8, dtype=ti.f32) as plan:
        bound = plan.bind(a, rhs, solution)
        bound.factor_and_solve()
        # GPU producer 可以更新 rhs；仅在 A 不变时复用因子。
        bound.solve()
        # GPU consumer 可读取 plan.info，无须 host readback。
        status = plan.status()  # 可选，显式同步
```

A 是标量 f32/f64、row-major `(n,n)` ndarray，只使用 SPD 矩阵的**下三角**；私有 factor buffer 保留原 A。
单 RHS 使用 `(n,)`，多 RHS 使用 `(rhs_count,n)`，即**每行一个向量**，不做隐式转置。
rhs 与 solution 可以是同一个 ndarray，但此时 RHS 被覆盖，下次求解前需重新写入；A 不得与它们 alias。
每个 plan 只有一个不可变 binding，并持有 device/host workspace。先关闭 plan，再关闭 provider；close/reset
等待在途工作完成，并使已经保存的 bound action 失效。

`factor()` 使上次 solve status 失效，`solve()` 复用因子，`factor_and_solve()` 顺序提交两步。
device `info[0]` 是因子分解结果，`info[1]` 是 solve 的数值状态；`-1` 表示本 binding 尚未提交该步骤。
API 成功返回**不代表**矩阵正定或残差足够小。consumer 需尊重 factor status 与应用自身的残差要求；失败分解后
的 solve 不是有效解。每次调用不增加 SPD 扫描、残差回读、重试或隐式 fallback。f32 误差取决于规模与条件数，
高精度需求应显式使用 f64。

`plan.memory_report()` 区分私有 factor/workspace/status 请求字节与未知 vendor/driver 驻留；
`plan.host_workspace_bytes` 单独报告 host workspace，不计入 caller arrays。执行复用 Forge 既有有序 CUDA
submission/lifetime 边界。目前不支持 kernel 内调用或 CompileIQ recipe axis，也不改变
runtime auto。数值合同参见 NVIDIA [generic Cholesky 文档](https://docs.nvidia.com/cuda/cusolver/index.html#cusolverdnxpotrf)。

固定工作可显式冷录制，减少重复 vendor 提交：

```python
binding.factor()  # 矩阵不变时仅提交一次；状态仍在 device。
captured = binding.capture(mode="solve")
captured.run()    # 后续读取当前 RHS，复用 factor。
builder.append_native(captured.record(a="a", rhs="rhs", solution="solution"))
```

`mode="factor_and_solve"` 则每次执行从当前 A 刷新 factor。capture 本身不执行数学或发布有效 factor，
准备期等待在途工作后建立固定 CUDA Graph；replay 只 launch，不重新调用 vendor、设置 stream 或查询指针。
`record()` 是 root-ordered command，不是与相邻 Forge kernel 融为一个 CUDA Graph，也不新增 solver 搜索轴。
绑定只接受原数组，内容可以变；调用者仍须管理 RHS/output alias 和 factor 有效性。Graph 保留 capture 对象，
显式关闭 capture/plan 或 reset 会使旧执行失效；close 的退休等待不属于 steady replay。
capture 不新增矩阵 scratch，复用 plan 工作区；CUDA Graph/driver 驻留未知，不宣称显存总量不增加。

### cuBLAS、cuSPARSE 与 cuFFT

这些 provider 使用复制的稳定声明与 runtime symbol loading；Forge 不使用 Toolkit header，
也不把 library 链接进官方 wheel。用户可通过兼容 CUDA Toolkit，或与应用 CUDA family
匹配的 NVIDIA component wheel 提供它们。例如，把下面的 `XX` 替换为 `12` 或 `13`，不要
原样执行：

```text
python -m pip install nvidia-cublas-cuXX nvidia-cusparse-cuXX nvidia-cufft-cuXX
```

这三个 provider 的 library path 是 implicit，必须在 Python 启动前配置系统 loader；
`library_path=` 会被有意拒绝。CUDA 12+ cuSPARSE 还可能依赖 `nvJitLink`，因此所选
provider 的 transitive-library 目录也必须可见。

在已初始化 CUDA runtime 上显式验证：

```python
import taichi_forge as ti

ti.init(arch=ti.cuda)
print(ti.hardware.probe("cublas"))
print(ti.hardware.probe("cusparse"))
print(ti.hardware.probe("cufft"))
```

推荐 lifecycle：

- 复用 Program-scoped cuBLAS handle 和 matrix-scoped cuSPARSE
  descriptor/preprocessing，不要在每次调用前后重新创建。
- 复用 fixed-size cuFFT plan。workspace 与 layout 属于 plan 合同；shape、transform kind、
  dtype、device 或 runtime 改变时重建。
- 显式请求必须保持失败可见。显式 provider 不可用或执行失败，不等于允许静默复制到 host
  或选择另一算法。

CSR SpMV 使用共用原生计划，独立拥有 matrix/vector descriptor 和预处理 workspace。
计划借用 CSR 缓冲；准备或退休计划不会复制或释放这些缓冲。资源报告单独计入计划的
matrix descriptor 与源存储 descriptor。JIT 矩阵仍缓存其计划，算法和值更新行为保持。
AOT 通过同一核心重建固定 CSR 资源与 f32 SpMV，支持转置和有序数值更新。索引、寿命
与准备要求见 [AOT SDK 合同](aot_sdk.zh.md)。根级 `CusparseSpmvRecording` 序列可导出
一致的冻结 CSR 快照，源 recording 保持活值行为；其余 cuSPARSE 家族仍需独立接入。

### cuDSS 0.8.x

平台 `taichi-forge-runtime` wheel 携带一份基于官方 cuDSS 0.8 header 构建的 Forge 薄
C-ABI 1 adapter。adapter 不链接 `cudss`、CUDA runtime、cuBLAS 或 Python，也不会创建新的
wheel 变体；用户无需重编 Forge。厂商 cuDSS runtime 及其传递依赖仍由应用环境提供。

Forge 公开切片绑定 cuDSS 0.8.x。安装与应用 CUDA family 匹配的 package：

```bash
# 一个环境中二选一，不要同时安装。
python -m pip install "nvidia-cudss-cu12>=0.8,<0.9"
python -m pip install "nvidia-cudss-cu13>=0.8,<0.9"
```

cuDSS 还需要兼容 cuBLAS library。当前 Forge resolver 的优先级为：

1. `library_path=` 参数；
2. `TI_CUDSS_LIBRARY_PATH`；
3. 与当前 CUDA driver family 匹配的已知 `nvidia` namespace-package 路径。

显式 path 可以是 shared library，也可以是包含它的目录。它是唯一候选：路径错误时 Forge
不会回退到其它位置。Linux 上 NVIDIA cuDSS wheel 可能只包含 `libcudss.so.0` 而没有无版本
symlink；Forge 会直接解析 versioned library。`library_path` 始终指 vendor runtime；wheel
内部 adapter 不属于公开路径合同，也不能被覆盖。

```powershell
# 可选：为当前 Windows process 显式绑定部署库。
$env:TI_CUDSS_LIBRARY_PATH = "C:\vendor\cudss\bin\cudss64_0.dll"
```

```bash
# 可选：Linux 显式部署绑定。
export TI_CUDSS_LIBRARY_PATH=/opt/vendor/cudss/lib/libcudss.so.0
```

创建 solver 前，先验证精确部署候选：

```python
import os
import taichi_forge as ti

ti.init(arch=ti.cuda)
path = os.environ.get("TI_CUDSS_LIBRARY_PATH")
report = ti.hardware.probe("cudss", library_path=path)
print(report)
```

probe 会瞬时加载 adapter 和 vendor runtime、查询其 0.8.x 版本后立即释放；不会创建或保留
solver handle、factor 或 workspace。只有 `CudssPlan` 拥有执行期 adapter/runtime handle，
并随 plan 确定性关闭。

Forge 当前要求 CUDA Driver API 12.0 或更高版本，以及 square scalar f32 CUDA CSR matrix。
`CudssPlan` 把 `analyze()`、`factorize()`/`refactorize()` 与 `solve()` 分开：

- sparsity pattern 不变时复用 analysis；
- pattern 与 values 都不变时复用 factor；只有 values 变化时使用 `refactorize()`；
- 在 direct call 和已提交 root-Graph action 全部 retire 前保持 plan 存活，之后确定性关闭；
- 为不透明的 analysis、factor 与 workspace memory 预留预算；CSR input bytes 不是 provider
  总峰值；
- LLT/LU 的 `provider="auto"` 只在有匹配的 Forge admission evidence 时选择 cuDSS；
  没有 evidence 时保留 cuSOLVERSp，不 probe cuDSS。CUDA LDLT 必须满足算法能力，
  即使没有性能证据也会检查 cuDSS 可用性，因为 cuSOLVERSp 不实现 LDLT；缺库或
  provider 不适用时明确报错。应用也可以用 `provider="cudss"` 显式选择。

推荐的 physics workload 是反复求解的 fixed-pattern sparse system，其中 analysis，通常还有
refactorization，能够被充分摊销。对于一次性、小规模或频繁 remesh 的系统，应测量完整
analysis-factor-solve lifecycle，不能只看 solve 时间。

#### 完整 sparse-solve region

`ti.linalg.record_sparse_solve(pattern, initial_values, ...)` 描述一个 square scalar f32 CSR
矩阵及一个或多个 compact f32 RHS/output 向量对。不可变 `SparsePattern` 提供拓扑；初始数值复制到
operation 自有准备存储。`values=None` 声明固定矩阵，可以复用 factors；具名 `values` binding 声明
每次 invocation 的当前数值，必须先 factor/refactor 再 solve。两者是不同语义合同，不能作为等价搜索
候选互换。所有绑定数组必须互不重叠；输出可以供后续 invocation 读取。

```python
operation = ti.linalg.record_sparse_solve(
    pattern, initial_values,
    values="matrix_values",
    rhs_pairs=(("rhs0", "solution0"), ("rhs1", "solution1")),
    matrix_type="spd", matrix_view="full",
    absolute_tolerance=2e-5, relative_tolerance=2e-5,
    library_path=path,
)
preparation = operation.prepare(max_plans=2)
builder = ti.graph.GraphBuilder()
builder.append_native(operation)
definition = builder.freeze()
providers = (
    *ti.graph.default_recipe_providers(),
    ti.hardware.linalg.SparseSolveRecipeProvider(),
)
catalog = definition.recipe_catalog(providers=providers)
```

搜索、物化及选择恢复使用相同 provider set。preparation 进行有界的私有 analysis/数值 warmup，
不会在调用者输出上运行 benchmark。完整 baseline 已经在多个 RHS 间共享 factor owner；候选冻结
reordering 与 full-factor/refactor 生命周期。RHS 向量顺序求解并共享 workspace，不隐式转换为
dense batched RHS。默认策略仍由 vendor 决定；请求不同 phase 不保证产生不同 kernel 或加速。
魔改 CompileIQ 只接收 opaque complete recipe，不搜索库名或数值策略裸参数，也不改变普通
`SparseSolver` auto 行为。

普通编译及已选 sparse-solve Graph 可通过 `module.add_execution_plan(name, graph)`
导出AOT。它保留实际排序/数值阶段、共享因子的完整RHS组和原始绑定不重叠合同，
从私有seed重建资源，不在消费端重搜策略。固定/变化数值与前后向资格见
[AOT SDK合同](aot_sdk.zh.md)。

物化要求 adapter 的可选 configuration/allocator extension，以及对应 native Graph-owned capture
能力。它建立私有 solver 存储和 retained stream，analysis 不进入 replay。capture 每个 region
只记录一次数值更新及有序 solves，参数按 binding 独立持有。支持参数驻留的 native 在 capture 后
一次性上传冻结参数，replay 使用 DtoD；报告记录此能力，恢复时不能静默换成另一存储合同。
准备阶段允许同步/分配；steady replay 不增加输入扫描、Python/vendor 调用、host 错误回读或报告
采集。workspace 清零与 device copies 仍会执行。已知显存区分共享 plan payload、source 数值快照、
Graph 自有每-binding 参数；vendor estimate 和未知 driver pool/residency 不能当成实测显存峰值。

调用者声明有限、非奇异输入与矩阵类别；evaluator 对每个 RHS 检查
`||Ax-b||inf <= atol + rtol*||b||inf`。这不是每 replay 残差校验，也不保证任意病态输入。
本轮 Windows 合同覆盖 SPD/一般非对称的变化数值、固定 SPD 与交错绑定；不泛化为所有对称不定/
pivot 情形、Linux 部署或生产 workload 资格。

准备观测可包含 `preparation_factor_statistics`：vendor 返回的初始私有快照 factor 非零数、
superpanel 数及 factorization FLOPS。可选 adapter 扩展只在冷准备阶段采集一次，报告读取缓存，
不在 replay 查询。这不是 GPU 计数器，也不代表后续数值变化后的 factor；缺失支持或单项查询失败
明确保留 unavailable，不填零，也不阻止旧 adapter 执行。更少的非零数或 FLOPS 不保证更快。
字段含义见 NVIDIA 的 [cuDSS 数据类型文档](https://docs.nvidia.com/cuda/cudss/types.html)。

preparation/selection 复用只保存 JSON 事实，不保存 CSR 数据或 vendor factors。新进程重新提供
相同 pattern、初始数值及语义，以 `preparation=...` 恢复描述，解析保存的 selection 后只重建选中
数值计划。provider/device/seed/resource 漂移明确报告；不会反序列化 Python executable 或 CUDA Graph。

### OptiX runtime provider

Windows 和 Linux 的新版 runtime 构建均提供两份 Forge C ABI 1 适配器。创建
provider 时优先尝试 OptiX 9.1（ABI 118，R590+），OptiX 9.0（ABI 105，R570+）
可覆盖 R580 等驱动。创建上下文后，后续渲染调用复用所选适配器。显式指定
`provider_path` 时只使用该适配器。

发布构建使用 CUDA Toolkit 12.8.1，为两份适配器生成同一组 `compute_75` PTX 8.7
程序。用户机器上的 NVIDIA 驱动需要同时支持所选 OptiX ABI 和该 PTX，无需安装
Toolkit 或 OptiX SDK。原先发布的 0.7.1 wheel 只有 ABI 118，R580 需使用带 ABI 105
路由的新版 runtime 和前端。

runtime 发现顺序如下：

1. 指向 `nvoptix.dll` 或 `libnvoptix.so.1` 的 `library_path=` 参数；
2. `TAICHI_FORGE_OPTIX_LIBRARY`；
3. OptiX loader 实现的标准 NVIDIA driver 搜索路径。

显式路径是唯一候选，适用于 container 或非标准 driver layout。它始终表示 vendor
runtime。默认使用 runtime wheel 内的 Forge adapter；若显式构建了 Forge adapter，
可通过 `load_optix_provider(library_path=..., provider_path=...)` 单独指定 adapter 路径。
该文件必须实现 Forge provider ABI，不能把 vendor runtime 路径当成 adapter 路径；
省略 `provider_path` 时仍使用原 wheel 发现规则。`probe()`
会瞬时加载 adapter 与 vendor runtime 来核对精确 ABI，但不会创建或保留 CUDA/OptiX
context。

```python
import taichi_forge as ti

ti.init(arch=ti.cuda)
print(ti.hardware.probe("optix"))

with ti.hardware.ray.load_optix_provider() as provider:
    # 创建 scene，在已提交任务完成前保持存活，然后关闭 scene。
    pass
```

如果 vendor runtime 位于非标准路径，可显式绑定：

```python
vendor_runtime = "/opt/nvidia/lib/libnvoptix.so.1"  # Windows 使用 nvoptix.dll
print(ti.hardware.probe("optix", library_path=vendor_runtime))
with ti.hardware.ray.load_optix_provider(vendor_runtime) as provider:
    pass
```

provider 持有 OptiX context，scene 持有 provider，已提交 Graph work 同时持有两者。必须先
关闭 scene，再关闭 provider；`ti.reset()` 后不得复用任何旧对象。`validation=True` 推荐用于
开发阶段，而不是默认性能配置。

可更新 triangle scene 的 `refit()` / `record_refit()` 同时更新 GAS 和其 identity IAS，
覆盖移出原始 scene 范围的包围盒。更新与后续查询在 runtime stream 上有序执行，不逐次等待
host；scene 构建与显式 close 仍是可能同步的冷生命周期边界。可更新 scene 保留 IAS scratch，
`memory_report()` 将其计入 build/update scratch，不在每次 refit 时分配。

scene 构建/refit 与查询可消费 compact program-owned ndarray、dense field 和 view，
支持非零 byte offset。几何为 packed f32/i32 triples，ray 为 f32 `(N,8)`；输出支持 scalar
`(N,4)` 或 AOS vector-4。固定 `graph.bind(...)` 在准备时验证并解析绑定；原位内容更新可直接
消费，替换存储需 bind/update。读写范围不得重叠，不插入 field→ndarray 转换分配。
当前仍是 runtime-ordered native commands，不是 CUDA Graph capture 或 kernel-inline OptiX。

重复网格可使用 `provider.triangle_gas(vertices, indices)` 创建共享 GAS，再通过
`provider.instance_scene(instances)` 将多个 `ti.hardware.ray.OptixRayInstance` 放入固定顺序的 IAS：

```python
with provider.triangle_gas(vertices, indices) as gas:
    instances = (
        ti.hardware.ray.OptixRayInstance(gas, custom_index=12),
        ti.hardware.ray.OptixRayInstance(
            gas, transform=(1, 0, 0, 5, 0, 1, 0, 0, 0, 0, 1, 0), custom_index=34
        ),
    )
    with provider.instance_scene(instances) as scene:
        update = scene.record_refit_transforms(transforms="transforms")
        query = scene.record_typed(N, rays="rays", hits="hits", hit_indices="indices")
        builder = ti.graph.GraphBuilder()
        builder.append_native(update, admission="auto")
        builder.append_native(query, admission="auto")
        graph = builder.compile()
        bindings = graph.bind(dict(transforms=transforms, rays=rays,
                                   hits=hits, indices=hit_indices))
        graph.run(bindings)
        ti.sync()
        graph.close()
```

变换接受紧凑 f32 `(instance_count, 3, 4)` 或 `(instance_count, 12)`，包括合格 dense view 和
AOS matrix-3x4。device producer 可在 recording 前原位更新。每个矩阵须有限且左上 3×3 可逆；
执行时不回读或逐值扫描。实例顺序、GAS 引用、8-bit mask、24-bit custom index 固定，改变它们需重建 scene。
更新几何时先执行 `gas.record_refit()`，再对每个受影响的 IAS 执行 `scene.record_refit()`，最后查询；
变换 refit 也会更新 IAS bounds。

`OptixRayInstance(..., sbt_record_offset=0)` 可声明固定的原生 SBT record offset，单位是记录而非字节。
非零值需要新 adapter，且须满足设备上限；transform/geometry refit 保留此映射。改变映射需创建新 IAS，
不得改写在途实例。可编程 shader 按原生规则将它与 trace record offset/stride 组合；当前 GAS 只有一个
geometry record contribution。既有 fixed batch/typed/alpha/OMM 查询仍可使用同一 AS：首次准备按所需
offset 范围建立等价 hit records，不复制或改写 AS。该一次性准备可能分配/上传 SBT 数据，replay 不重建；
scene 显存报告将额外存储列为 `fixed_query_instance_sbt`。

typed instance index 是 IAS 中的序号，不是 custom index。共享 GAS 显存由 GAS 自己报告，
scene 只报告其 IAS/scratch，不重复计入 GAS。先关闭 Graph/scene，再关闭 GAS/provider；reset 后不得复用。
旧 adapter 仍可运行其支持的 triangle-scene 路径，但会明确拒绝可选的新实例功能。这些是 runtime-ordered
native Graph action，不是 CUDA Graph capture，也不为 CompileIQ 增加硬件裸搜索轴。

`scene.record_typed(N, rays="rays", hits="hits", hit_indices="hit_indices")`
或 `scene.trace_typed(rays, hits, hit_indices)` 写入两个 caller-owned 输出：

| 输出 | dtype | 内容 | miss |
| --- | --- | --- | --- |
| `hits` | f32 | `(t,u,v,0)` | `(-1,0,0,0)` |
| `hit_indices` | i32/u32 | `(primitive,instance,custom,hit)` | `(-1,-1,-1,0)`；u32 缺失索引为 UINT32_MAX |

`t` 是 ray parameter，只有单位方向时才等于距离；三角形权重为 `(1-u-v,u,v)`。
索引保留整数位，i32 将其解释为有符号整数。当前 single-instance scene 的 instance ordinal
与 custom ID 均为零。既有 `record()` / `trace()` float4 输出不变。

typed hit 通过 table size 与 feature bit 协商 ABI-1 可选尾部；旧 Forge adapter 仍可执行 legacy，
typed 准备时明确拒绝，不偷偷将 float ID 转成整数。首次 `record_typed()` 显式准备独立 typed
pipeline，不扩大 legacy 四 payload pipeline。其 SBT 存储进入被动显存报告，driver opaque
pipeline memory 仍为 unknown。typed caller 输出为每 ray 32 bytes，旧布局为 16 bytes。
word-aligned query storage 使用独立 adapter feature bit。没有此能力的旧 adapter 要求
ray/hit 地址按 16 bytes 对齐，不满足时在准备阶段拒绝，不把未对齐指针传给旧 PTX。

OptiX 查询把射线中的 f32 `t_min/t_max` 原样传给内置三角形遍历；typed、compact
occlusion、普通 recording 和 AOT 重建均保留这一区间，不增加 epsilon 或自动扩大端点。
精确位于数学端点的交点可能 miss，不能把 double 精度的闭区间几何参考作为端点必定
命中的保证。Windows RTX 5090 / OptiX ABI118 的小夹具中，无缩放几何及缩放实例在精确
端点均观察到此行为，两侧相邻 f32 输入的结果在上述路径间一致。该观察不规定其他
硬件必须得到相同端点结果。应用应按自己的可见性/自相交语义选择射线区间。
自定义求交的 [`optixReportIntersection`](https://raytracing-docs.nvidia.com/optix8/api/group__optix__device__api.html)
区间检查不能单独证明内置三角形求交与 double 参考的精确端点一致。

#### OptiX 紧凑遮挡查询

阴影或可见性测试只需要是否命中时，triangle/instance scene 可使用
`scene.record_occlusion(N, rays="rays", occluded="occluded", alpha_masks=None)`。
输入沿用 f32 `(N, 8)` 射线；输出为连续 i32/u32 `(N,)` 或 `(N, 1)`，每次执行写入
`1`（射线区间内存在接受的命中）或 `0`（未命中）。

```python
flags = ti.ndarray(ti.u32, N)
query = scene.record_occlusion(N)
builder.append_native(query, admission="explicit")
# 准备完整 Graph 时绑定 "rays" 和 "occluded"。
```

该路径在首个有效命中后结束，不输出距离、重心或 ID；每条射线输出由 typed hit 的 32 字节
减为 4 字节，但不消除射线生成和输入 packing。可选 alpha mask 与导入 OMM 沿用 typed 查询
的接受语义，包括 unknown 状态。prepared command 保留绑定和小型 launch workspace，连续
调用应复用 bound Graph。执行仍为 runtime-ordered，不代表 CUDA Graph capture。旧 adapter
缺少 `occlusion` 能力时在准备阶段拒绝此接口，原 typed 查询保持可用。

<a id="optix-face-rules"></a>

#### 固定查询绑定与提交

`record_typed(..., graph_fixed_query=False)` 与
`record_occlusion(..., graph_fixed_query=False)` 可显式保留旧 JIT Graph 提交路径，
即使 adapter 支持固定查询也不自动启用。默认值为 `True`；该参数只控制 JIT binding
策略，不改变查询语义或 AOT 执行计划的 lowering。

支持 fixed-query revision 1 的 adapter 可在 Graph binding 准备阶段固定 opaque typed
与紧凑遮挡查询的指针和参数，包括候选面规则。JIT prepared query 与原生执行计划消费
同一 provider 扩展；各绑定仍独立拥有参数和借用存储的生命周期。暖态 replay 不重复
上传 launch 参数；带有原生调用 shim 的运行时也不再通过 Python 回调进入 provider。
旧 adapter 保留已有有序查询路径。Alpha-mask、opacity micromap 与 legacy float4
查询继续使用原路径。

固定的是绑定地址与查询配置，ray 内容及 IAS refit 仍是设备输入。更换输入/输出存储
使用 `bindings.update(...)` 重新准备，改变 ray 数量需要重新录制。scene 关闭前会
退休其 prepared query，旧 callable 随后拒绝执行；被动显存报告包含绑定拥有的常驻参数
和面规则描述。直接 `recording.execute(...)` 保留临时参数路径，避免逐次创建/销毁
固定查询导致同步。该机制仍使用有序 `optixLaunch`，**不支持 CUDA stream capture**，
也不代表整个混合 Graph 只有一次 launch；完成帧收益需要在实际应用中测量。

#### OptiX 候选面规则（0.7.0）

`record_typed(..., face_rules=...)` 与 `record_occlusion(..., face_rules=...)`
均接受按 **instance ordinal 顺序**排列的固定 tuple；triangle scene 提供一个元素。
元素为 `"two_sided"`、`"front_only"` 或 `OptixFaceRuleTable("binding_name")`。
设备表为连续 i32/u32 `(triangle_count,)` 或 `(triangle_count, 1)`，按该实例的
**GAS primitive 顺序**排列：`0` 为双面，`1` 为仅正面。共享 GAS 的实例可以使用不同
规则或设备表。primitive/instance/custom ID、重心坐标、每 ray 的 t 区间和输出 ABI 均保持。

```python
ray = ti.hardware.ray
provider = ray.load_optix_provider(required_features=(
    "face_filter_typed", "face_filter_occlusion", "face_filter_per_primitive",
))
# 按原有方式创建 gas/scene；本例 IAS 含两个实例。
rules = ("front_only", ray.OptixFaceRuleTable("faces"))
main = scene.record_typed(N, face_rules=rules)
shadow = scene.record_occlusion(N, face_rules=rules)
# faces 绑定第二个实例 GAS 对应的只读 i32/u32 表。
# 两个 recording 均可直接执行，也可 append 到原生 Graph。
```

过滤发生在**接受候选之前**。最近命中查询拒绝背面后继续遍历；紧凑遮挡只在接受有效
遮挡时终止。`any_hit=True` 仍表示首个已接受交点，不是应用回调。正面按变换后的几何
绕序定义：对变换后的顶点 `a,b,c`，`dot(direction, cross(b-a, c-a)) < 0` 为正面；
不使用插值法线或 normal map。沿用现有有限、可逆 f32 仿射矩阵合同，支持旋转、平移、
非均匀缩放；负行列式变换翻转面朝向。设备变换 refit 使用当前变换，保留规则与 ID。
设备产生的矩阵仍由调用方保证有效，运行时不进行 host 回读校验。

资源分配和录制前可协商 `face_filter_typed`、`face_filter_occlusion`、
`face_filter_per_primitive`、`face_filter_alpha`（面规则与 alpha 按 AND 组合）。
`provider.features` 和 `provider.identity["supported_features"]` 暴露 adapter 的能力声明；
声明不等于所有驱动/设备已经通过执行验证。旧 adapter 在创建 context 前拒绝所要求的
新能力；录制时拒绝未支持的组合，绑定准备时拒绝错误的表 dtype/count。

`opaque=True` 声明不需要 alpha mask，**不会绕过面过滤**；面查询会强制必要的 any-hit。
若同时提供 alpha，只有二者都接受才能报告命中/遮挡；现有 opaque 实例不可绑定 alpha
mask 的约束保留。第一版在录制期明确拒绝面过滤与已导入 opacity micromap 的组合。
省略规则或全 `"two_sided"` tuple 保留原路径；显式设备表即使当前全为零也走过滤路径。

统一规则与设备表的绑定名属于不可变 recording 元数据。prepared command／Graph binding
将借用的规则存储作为只读依赖保留到在途工作完成；绑定使用期间保持表值固定，在冷边界
改绑新存储或录制新策略。改变 ray 数量时重新录制，退休旧 Graph，并按原顺序关闭 scene
和 provider。合格的 bound replay 不重新扫描表、分配存储、探测能力或打包指针。
每个 prepared binding 的查询存储为 64 字节 launch 参数、每实例 16 字节规则描述，
若带 alpha 则另加每实例 32 字节描述和下文的可选 LOD 表。逐 primitive 表另需调用方每 primitive 4 字节，
可共享。被动显存报告记录查询 workspace；驱动不透明 pipeline 显存仍为 unknown。
固定 PTX 由 Forge 构建进 adapter；应用继续自行提供 OptiX runtime，无需编译 PTX。

2026-09-26 本地验证覆盖独立双三角形参考、共享 GAS、变换绕序、alpha 组合及 Graph
生命周期：Windows、RTX 5090（驱动 610.62）、OptiX SDK ABI 118。该范围不包含
GeoPhys 实际资产、Ubuntu 或其他设备。`benchmarks/optix_face_filter.py` 分别测量暖态
typed、compact 与完整 Graph，记录 host 时间、CUDA event stream 窗口及规则存储成本，
不据此声明应用加速。

#### OptiX alpha-mask 查询

`record_typed(..., alpha_masks=..., any_hit=False)` 可在 OptiX 设备程序中过滤三角形命中。
`alpha_masks` 是按 IAS 实例顺序排列的 tuple，单 triangle scene 提供一个元素；元素为
`OptixAlphaMask` 或 `None`（无条件接受）。此接口不执行任意 Taichi/Python 函数。

```python
mask = ti.hardware.ray.OptixAlphaMask(
    uvs="uvs", texture="alpha", cutoff=0.5, channel=3,
)
# 示例 scene 有两个实例：第一个使用 mask，第二个不透明。
query = scene.record_typed(N, alpha_masks=(mask, None))
builder = ti.graph.GraphBuilder()
builder.append_native(query, admission="explicit")
graph = builder.compile()
bindings = graph.bind(dict(rays=rays, hits=hits, hit_indices=hit_indices,
                           uvs=vertex_uvs, alpha=alpha_texture))
graph.run(bindings)
ti.sync()  # 仅在应用需要完成或 host 观察时同步。
graph.close()
```

UV 使用每个 GAS vertex 一对紧凑 f32，支持 scalar `(vertex_count, 2)`、AOS vector-2
以及合格 dense view。三角形沿用 GAS 原 index 数组，其拓扑/indices 必须保持不变。
绑定受管 CUDA 二维 `r8`、`rgba8`、`r32f` 或 `rgba32f`。单通道设 `channel=0`，RGBA
可选 0..3。UNORM 字节按除以 255 的值采样。cutoff 必须有限且在 [0,1]。过滤和寻址沿用原采样器。
UV 为有限 normalized 坐标，轴顺序同 Forge `Texture.sample_lod`，非方形上传也一致；
不能把 Vulkan texture handle 直接用于此路径。

设备插值 vertex UV，采样通道值 `>= cutoff` 时接受，拒绝后继续遍历。默认返回最近的已接受命中；
`any_hit=True` 用于遮挡，返回首个接受命中而不保证最近。typed 距离/重心/整数索引与 miss 布局不变。

多级纹理可用 `required_features=("alpha_mask_lod",)` 选择适配器。旧 alpha 适配器可用
返回浮点数的单级纹理，包括 UNORM。多级纹理即使使用第 0 层也需要新能力。
透明度微图可能在 any-hit 前完成分类，含微图的场景仅允许原有单级浮点遮罩。

```python
mask = ti.hardware.ray.OptixAlphaMask("uvs", "image", channel=3, cutoff=0.5, lod=1.0)
closest = scene.record_typed(1, alpha_masks=(mask,))
shadow = scene.record_occlusion(1, rays="short", alpha_masks=(mask,))
```

录制时为每个遮罩指定有限的 LOD，范围为 [0, mip_levels - 1]，默认 0。
小数层级沿用采样器的层间过滤与钳位。遍历不提供屏幕导数。绑定前用
`texture.from_ndarray(pixels, mip_level=i)` 初始化各层。改变 LOD 须重新录制，
原位修改像素则在下一次有序提交时可见。

运行 `python -m taichi_forge.examples.graph.optix_alpha_lod --archive cutout.tcm`。
4 × 8 图在 UV (0.125, 0.375) 的第 0、1 层分别采到 0.2 和 0.8。
最近命中从距离 2 的图元 1 切到距离 1 的图元 0，终点为 1.5 的短射线随之被挡住。
把第 1 层该像素的 alpha 改为 51，前景重新透空。普通采样和射线查询共用一张图。
导出时用 `pixels_0`、`pixels_1` 分别指定两层初值，由 `image/upload_mips` 一次上传。
独立 CUDA Runtime 要先配置 OptiX 适配器，初始化一次后可重复提交，消费示例见
`tests/python/aot/graphics/aot_optix_alpha_lod_probe.py`。
即使内核段使用 CUDA Graph 重放，OptiX 查询仍按序独立分派。

不透明几何也可直接调用 `record_typed(N, any_hit=True)`，无需 `alpha_masks` 参数。
输出仍为 typed 命中，返回首个已接受候选而不保证最近。兼容旧 adapter 时只在准备期
构造全空 mask 表，调用方无需 UV 或纹理；仅需要可见性时，`record_occlusion` 的输出更小。

Graph 绑定时一次准备材质表、指针与参数缓冲。UV/texel 原位更新遵循既有设备排序；资源替换用
`bindings.update(...)`。无面规则时每个遮罩绑定请求 `48 + 32 * instance_count` 字节。
有非零 LOD 时另加每实例一个 f32，JIT 把此表总长向上对齐到 8 字节，
此外还有调用方资源和共用 pipeline/SBT。recording memory report 表示单 binding 请求量，
不是所有同时保留 binding 的总量，也不是 driver 实际驻留。保持资源/scene/provider 存活，
先关闭 Graph 再关闭 scene；资源退役或 runtime reset 后不能继续使用。

默认实例允许 query 自行提供 mask；此时 `None` 条目仍会进入 any-hit 后接受。若实例始终不透明，
可以在创建 IAS 时声明：

```python
opaque_instance = ti.hardware.ray.OptixRayInstance(gas, opaque=True)
```

即使同一 query 含其他 alpha 实例，硬件也会绕过该实例的 any-hit；其 mask 条目只能为 `None`。
这是不可变的场景语义，不会自动扫描纹理来分类；transform/refit 保留该属性，改变属性需创建新 IAS，
但 GAS 可以继续共用。缺少 instance-opacity 能力的旧 adapter 在场景创建时拒绝该声明。
对于不含 OMM 的 GAS，全 `None` 最近命中查询会规范化到既有 typed opaque 路线，不分配 alpha table/workspace；
`any_hit=True` 仍保留首个接受命中的语义。

无需过滤时保留原 opaque query，评价完整渲染或
阴影窗口而不只看 query 时间。缺少 alpha-mask 能力的旧 adapter 会在准备时拒绝，不偷偷改为 opaque。
wheel 仍只包含 Forge adapter 和嵌入设备程序，NVIDIA runtime 由外部环境提供，不新增用户 Toolkit 要求。

### 导入已烘焙的 OptiX opacity micromap

OMM 导入是 shared triangle GAS 的显式扩展，不是烘焙器，也不会自动改写材质。
应用可用外部工具/库生成数据，再交给 Forge adapter：

```python
omm = ti.hardware.ray.OptixOpacityMicromap(
    baked_bytes,
    descriptors,       # 小端 (u32 byte_offset, u16 level, u16 format)
    triangle_indices,  # 可选 packed int32；None 表示一一线性映射
)
gas = provider.triangle_gas(vertices, indices, opacity_micromap=omm)
scene = provider.instance_scene((ti.hardware.ray.OptixRayInstance(gas),))
query = scene.record_typed(ray_count, alpha_masks=(mask,))
# 按上文绑定 rays/hits/hit_indices，以及 mask 的 UV/texture。
```

`descriptors` 也接受 `(byte_offset, subdivision_level, format)` 三元组序列，
`triangle_indices` 也接受整数序列。使用原生 OptiX 微三角形位序，level 为 0–12；
format `1` 表示二状态，`2` 表示四状态。带 dtype 的索引缓冲必须为小端 int32；
baker 输出 int16/int64 时需先转换。原始 descriptor 每项为 8 字节，不是三个 uint32。
多个三角形可以复用同一个 micromap。原生索引 `-1/-2/-3/-4` 分别表示完全透明、完全不透明、
unknown-transparent、unknown-opaque。若输出全部为这些特殊索引，data/descriptors 可以为空；
其他情况至少提供一个完整 descriptor。

已分类的 opaque/transparent 区域由遍历处理，四状态 unknown 区域调用所提供的 alpha mask。
mask 为 `None` 表示**接受 unknown 命中**，不是禁用 OMM，也不会把已烘焙的透明区域恢复为不透明。
省略 mask 的 `record_typed()` 同样接受 unknown。`any_hit=True` 返回任意一个被接受的命中，
不保证最近。OMM GAS 不支持旧 float-packed `record()` 或 `opaque=True` 实例；应使用 typed query
和普通实例。不含 OMM 的现有 GAS 路线不改变。

Forge 在导入时检查布局、范围和映射，不重新扫描纹理来验证或烘焙分类。
调用者负责数据与 triangle 顺序、UV、texture、filter、cutoff 一致；保持该对应关系时可以 refit
顶点和实例变换。分类改变后应导入新 GAS/IAS 并重新绑定，不能任意修改 alpha/UV 后继续沿用旧分类。
支持原生二状态输入，但不会自动把四状态 unknown 强制转换为二状态。

`OptixOpacityMicromap` 复制为不可变 host 数据；GAS 创建时只上传/构建一次，并持有 array 和映射。
导入临时缓冲在构建返回前释放，IAS 引用在原 GAS owner 关闭后仍保留实际 GAS/OMM 分配。
固定绑定应复用 prepared 路径；仍须按 Graph → scene → provider 的顺序关闭资源。
`gas.memory_report()` 分开报告 OMM array/index 与已不驻留的导入临时空间，driver 私有分配保持 unknown。

当前入口导入的是 **host 烘焙数据**，不是外部 GPU 裸指针或序列化 driver AS。
需要支持 OMM 的 device/driver/Forge adapter；旧 adapter 明确拒绝，不偷偷改成 opaque 路线。
wheel 不新增 baker 或 vendor runtime 依赖。unknown 占比高时 OMM 可能更慢，应比较完整查询/消费窗口，
并计入导入/构建的摊销成本后再决定采用。

### 受管可编程 OptiX program

`ti.hardware.ray.OptixProgram` 接受外部编译的 `ray.PtxModule`，声明命名的 raygen、miss、triangle
hit group，复用现有 `OptixProvider`、GAS 和 instance scene。raygen 可直接读取设备数据、生成射线并写入
应用输出，不要求固定的 rays/hits 中间缓冲。any-hit 是设备 shader，不是 Python 回调；本接口不支持
自定义 intersection、callable 或 motion-blur program。

频繁渲染时，每组固定资源只 prepare/initialize 一次。相机或场景的动态值放在声明的设备 buffer
输入中：原位更新的内容是动态的，scalar launch 参数和 SBT 数据则是准备时的快照。更换 storage、
launch 尺寸或该快照需要重新准备。自定义 raygen 可以直接生成主射线，只写 consumer 所需输出；
Forge 不会自动把现有 Taichi 射线生成或着色函数转换为 OptiX PTX。

已初始化 launch 可与设备变换、AS refit 和消费 kernel 一起加入 root Graph。参数、SBT 与
storage lease 复用，但仍是有序 native launch，不是 CUDA Graph capture。CUDA immutable-frame
recipe 较窄的准入（包括 static SNode 和不支持的 native command 组合）不阻止这类 baseline
Graph 组合。应测量准备输入、trace、消费和发布的完整窗口；少一个中间缓冲或裸 trace 更快
都不能证明整帧更快。自定义 PTX/编译器仍由应用提供，不向 portable wheel 增加编译器或 vendor runtime。

下面假定已经存在 `provider`、`scene` 和 `u32[8]` 的 `output`。PTX 的参数 ABI 是
`{ uint64_t scene; uint32_t *output; uint32_t bias, count; }`，miss 数据是
`{ uint32_t value; }`，hit 数据是 `{ uint32_t value, accept; }`。

```python
from taichi_forge.hardware import ray

F, L = ray.OptixParameterField, ray.OptixParameterLayout
E, R = ray.OptixShaderEntry, ray.OptixSbtRecord
program = provider.program(
    (ray.PtxModule.from_file("material.ptx"),),
    raygen={"render": E(0, "__raygen__render")},
    miss={"miss": E(0, "__miss__value")},
    hit_groups={"surface": ray.OptixHitGroup(
        E(0, "__closesthit__value"), E(0, "__anyhit__mask"))},
    parameters=L(24, (
        F("scene", 0, kind="scene"), F("output", 8, kind="buffer", access="write"),
        F("bias", 16, "u32"), F("count", 20, "u32"),
    )), payload_count=1,
)
miss = R("miss", layout=L(4, (F("value", 0, "u32"),), alignment=4), values={"value": 7})
hit_layout = L(8, (F("value", 0, "u32"), F("accept", 4, "u32")))
recording = program.record(
    8, raygen="render", miss=(miss, miss),
    hit=(R("surface", layout=hit_layout, values={"value": 100, "accept": 1}),
         R("surface", layout=hit_layout, values={"value": 200, "accept": 0})),
    parameters={"scene": "world", "output": "out", "bias": 5, "count": 8},
    scenes={"world": scene},
)
with recording.prepare({"out": output}) as launch:
    launch.initialize()  # 私有参数/SBT 的一次性有序上传
    launch.run()         # 异步；设备数据原位更新后可重复使用
    launch.run()
    ti.sync()            # 只在应用确实需要完成结果时等待
    print(launch.memory_report().to_dict())
program.close()           # 此后按顺序关闭 scene、GAS 和 provider
```

shader 自行决定 `optixTrace` 中的 ray-type offset/stride 和 miss index；SBT 必须覆盖所有可达索引，
包括各实例的 `sbt_record_offset`，它与 `custom_index` 不同。group 名称只选择入口，不隐含材质或射线语义。
payload count 要覆盖同一 module 中全部被编译入口，而不仅是所选 raygen。外部 PTX 必须匹配所用
adapter/driver 接受的 OptiX SDK、PTX 版本。可选工具 `scripts/compile_hardware_shader.py` 要求显式指定
编译器；`PtxModule.from_file()` 只读文件。外部 program 不改变 wheel 内置 PTX，也不新增必需的 vendor runtime。

launch 参数或 SBT 中的设备资源都应使用 `kind="buffer"`、`"texture"` 或 `"scene"` 字段，并以名称引用。
Forge 保留对应 owner，通过现有受管存储解析地址。合格 dense field/view 可直接消费，不引入 ndarray staging；
不支持的布局在准备阶段拒绝。access 必须覆盖 shader 实际读写，Forge 不从任意 PTX 推断 buffer 的范围、dtype
或隐藏指针，不能用普通整数指针绕过资源字段。texture 使用现有 CUDA texture object 及其 sampler，
不模拟尚未支持的纹理能力。

`record()` 固定 scalar 字节和 SBT 内容；`prepare()` 解析绑定、分配存储并打包原生 SBT header，不上传、
不 launch、不修改应用输出。`initialize()` 做一次幂等有序上传；重复 `run()` 不重新打包或上传 Forge 自有参数/SBT。
OptiX 仍可能把设备 launch 参数复制到其内部存储。
更换 buffer/texture 对象时重新 prepare；修改 scalar、尺寸、SBT 或 scene 引用时重新 record。高频变化的值
应放进受管设备 buffer 后原位更新。scene refit 不重编译 program 或重建 SBT；scene 属于 recording owner，
不是 Vulkan AS 参数。

初始化后的 launch 可加入 root Graph，与 producer、refit 和 consumer 顺序组合：

```python
launch = recording.prepare({"out": output}).initialize()
builder = ti.graph.GraphBuilder()
builder.append_native(launch, admission="explicit")
graph = builder.compile()
bound = graph.bind({"out": output})
graph.submit(bound).wait()
graph.close()
launch.close()
```

`launch.graph_recording()` 返回等价的显式 native recording。Graph 发布绑定时检查固定对象身份，不执行初始化。
替换资源要建立新的 prepared launch/recording；设备内容和 scene transform 可以通过有序操作原位修改。
此路径是保留 packet 的 **runtime-ordered native launch**，`replay_mode="rerecord"`，不是 OptiX 的 CUDA Graph
capture。recording 报告 `capture="unavailable"`，原因是 `optix_program_launch_not_capture_supported`。
不要用外部 CUDA stream capture 包裹此 launch：提交成功并不代表程序可被重放。
关闭 Graph 不会关闭仍由调用者拥有、可供 direct 调用复用的 launch；关闭 launch 或其 program 则先关闭引用它的
Graph，完成在途工作后再释放 packet 和 pipeline。

launch 应早于 scene 关闭；`program.close()` 先关闭其 launch。runtime reset/退出按 launch、program、scene、
GAS、context 顺序退休。显式 close 可以等待在途工作，稳态 launch 不等待 host 完成。
`launch.memory_report()` 只计自身精确 device allocation；`preparation_info()` 单列 pinned-host bytes 与 stack
设置；`program.memory_report()` 将 driver-private pipeline 内存保留为 unknown。stack 配置以及借用的
AS/output 不冒充 launch 私有显存。Graph/capture 支持需与直接执行分别判断，原生 launch 不代表 CUDA Graph replay。

## 显式 optional runtime 执行 provider

标准 runtime wheel 随附以下三个 Forge 自有薄 adapter。adapter 不包含也不链接 vendor
code；`probe()` 只瞬时加载用户 runtime，而创建 provider 会保留选中的 runtime 并公开有界
execution ABI。所有路线都是显式 host-side resource，不是 Graph action、kernel intrinsic
或 automatic rewrite。

### cuSPARSELt 推荐配置

cuSPARSELt 加速某一 operand 满足 provider 50% structured-sparsity 合同的 matrix
multiplication。它不是通用 sparse-matrix solver，也不替代普通 CSR SpMV。

安装一个 CUDA family，并查看真实 shared-library 位置：

```bash
# 二选一。
python -m pip install nvidia-cusparselt-cu12
python -m pip install nvidia-cusparselt-cu13
python -m pip show -f nvidia-cusparselt-cu13
```

可以显式传入文件/目录。省略 `library_path` 时，Forge 先读取
`TI_CUSPARSELT_LIBRARY_PATH`，再检查已安装 NVIDIA package 文件，最后交给 OS loader：

```python
report = ti.hardware.probe(
    "cusparselt", library_path=r"C:\absolute\path\cusparseLt64_0.dll"
)
probe = next(
    item for item in report.operations
    if item.descriptor.operation_id == "runtime.probe.cusparselt"
)
assert probe.discovery == "available"
```

使用显式 retained plan 执行。`A` 必须已经严格满足 2:4 sparsity；Forge 不做 pruning，也不
静默修改数值 operator。`B` 使用 row-major `(n, k)` 转置存储：

```python
with ti.hardware.tensor.CusparseLtProvider(runtime_path) as provider:
    with provider.matmul_plan(m, n, k) as plan:
        plan.compress(a).execute(b_transposed, c, d, alpha=1.0, beta=0.0)
        ti.sync()
```

固定 plan 还可捕获到 root CUDA Graph：

```python
provider = ti.hardware.tensor.CusparseLtProvider(runtime_path)
plan = provider.matmul_plan(m, n, k)
plan.compress(a)  # 显式建立已满足 2:4 的权重快照。
recording = plan.record(alpha=0.75, beta=0.25)
builder = ti.graph.GraphBuilder()
builder.append_native(recording)
graph = builder.compile()
frame = graph.bind({"b": b_transposed, "c": output, "d": output})
graph.run(frame)
```

A 每 replay 变化时，使用另一个 plan 的 `plan.record(a="a", ...)`，绑定中增加 `"a": a`。
这个命令捕获“压缩 + matmul”；bind/capture 不执行数学计算，不提前推进 C/D 反馈。
两种模式中 B/C/D 都读取当前值，C/D 可同数组；A/D、B/D alias 在 bind/capture 边界拒绝。
具备对应 native capture capability 的 runtime 支持 immutable binding-frame recipe，
replay 不调用 Python provider。

recording 持有 plan、压缩数据和 scratch。只要 recording/Graph 的 lease 存活，
`plan.compress()` 与 `plan.close()` 都会拒绝。新权重快照需要先退休旧 binding/Graph/recording，
或者建立新 plan/weight epoch；同一 plan 不得混用刷新与快照录制，以免共享 compressed buffer
悄悄改变快照含义。runtime reset 在 device Program 销毁前释放 vendor plan。
不提供 standalone recording 执行、nested sequential/AOT recording、自动 pruning、
数值变化探测或隐式算法搜索。快照复用和每 replay 重压缩的输入变化合同不同，没有共同明确的
weight-lifetime 合同时不能把它们当成可互换的优化候选。

完整的 shared-current-A region 使用语义入口，不搜索裸 plan 参数：

```python
operation = ti.linalg.record_sparse_matmul(
    m, n, k,
    products=(("b0", "c0", "d0"), ("b1", "c1", "d1")),
    alpha=0.75, beta=0.25, activation="relu",
    absolute_tolerance=1e-3, relative_tolerance=3e-3,
)
preparation = operation.prepare(max_algorithms=8)
builder = ti.graph.GraphBuilder()
builder.append_native(operation)
definition = builder.freeze()
providers = (
    *ti.graph.default_recipe_providers(),
    ti.hardware.tensor.SparseMatmulRecipeProvider(),
)
# 将 providers 交给已有 definition.search_recipes(...)，并由调用者给出
# target、budget、workload 和 evaluation contract。
```

每个乘法计算 `D_i = activation(alpha * A @ B_i.T + beta * C_i)`。所有乘法使用相同且为
16 倍数的正整数 M/N/K、compact scalar FP16 数组，每矩阵最多 `2**31-1` 个元素；也允许
单个乘法。A 已满足按行 2:4 稀疏合同，不读取或 prune 数值。每 invocation 读取当前 A/B/C；
只允许每个乘法自己的 C/D alias，输出不能覆盖其他乘法的输入或输出。

prepare 只创建 host descriptor，冻结实际算法属性及压缩区/scratch/workspace 大小，并报告
枚举预算和不可用候选；不测量性能，不在用户数据上运行 vendor autotuning。每个物化 region
拥有一个计划和一套压缩区/workspace，按顺序服务组内乘法。baseline 已采用合法压缩复用和
vendor 默认配置；候选改变冻结算法与融合/分离 ReLU 数据流，不搜索库名。分离 helper 使用
已经明确的语义尺寸。

将 `preparation` 与搜索 selection artifact 一起保存。新进程用 `preparation=...` 重建等价
operation、freeze definition，再调用 `resolve_recipe(selection_artifact, providers=providers)`。
恢复不重新枚举候选，而是重建选中计划，在冷边界核对 component、device、实际配置和资源。
不反序列化 executable，不复用其他算法的 compressed bytes。Forge report 保留数据流与
适用性说明；known memory 不包含 opaque vendor state 或 driver peak。

此路径要求 adapter 的可选 configured-plan 执行表和 native shared-A capture 支持；旧显式
plan ABI 不依赖该扩展。开发验证范围是 Windows、cuSPARSELt0.9.1 和受支持 NVIDIA GPU，
不代表所有 driver/library 组合或生产 workload。没有新增 steady replay probe、校验或同步，
普通 automatic selection 不变。

必须按具体 release 核对支持的 GPU 列表和 driver 要求。cuSPARSELt 0.8 支持 CUDA12.9/13.0，
0.9 已取消 CUDA12.9 支持；vendor runtime 及其 CUDA 依赖仍在 Forge portable wheel 外。
package 可安装不等于运行兼容，见 [cuSPARSELt release notes](https://docs.nvidia.com/cuda/cusparselt/release_notes.html)。

应用 adapter 应持有以下 lifecycle：

1. 创建 handle、dense/structured matrix descriptor、matmul descriptor、algorithm
   selection 与 plan；
2. 根据精确 dtype、layout、transpose mode、alignment 和受支持 architecture，检查或有意
   prune structured operand；
3. 查询 compressed storage 和 workspace size，压缩 structured operand，并保留 compressed
   data 与 plan；
4. 执行多次兼容 matmul。structured operand values 变化时重新压缩；shape、stride、dtype、
   operation、device 或 library ABI 变化时重建 descriptor/plan；
5. 使用这些资源的 stream work 完成后才能销毁资源。

推荐应用策略（这不是 Forge API 参数）：

```yaml
provider: cusparselt
activation: explicit
sparsity_policy: already_valid_2_of_4
automatic_pruning: false
plan_cache_key: [device, library_version, dtype, shape, strides, transpose]
candidate_preparation: descriptors_only
weight_lifetime: explicit_snapshot_or_current_per_invocation
fallback_owner: application
```

不设置固定的最小复用次数或统一加速门槛，应测量真实 compression、乘法和显存代价。
prepare/plan creation 位于 replay 外；变化 A 的压缩必须留在执行数据流中。
Forge 语义 provider 不调用 `cusparseLtMatmulSearch()`。

对于 physics workload，automatic pruning 通常不安全：为满足 2:4 sparsity 而修改 mass、
stiffness、Jacobian、contact 或 constraint matrix，会改变数值 operator。只有模型或 learned
operator 原本就定义了 structured pattern，或应用明确接受 approximation 并配置 residual、
conservation 与 stability 检查时，才能使用 cuSPARSELt。dense-like、反复使用的 local/block
operator，以及 batched constitutive/reduced-order transform，通常比不规则 global CSR
system 更合适。

admission 必须计入完整摊销成本：

```text
plan + prune/check + compression + repeated matmul + extra memory
```

满足应用数值合同后，分别比较真实 workload 上的 device、host 提交、同步和显存。
保留合法物理候选并标记负 scope；意外负项应先做实现/timeline 归因，不整体否定 family。

### cuTENSOR 推荐配置

安装与应用 CUDA family 匹配的 package：

```bash
# 二选一。
python -m pip install cutensor-cu12
python -m pip install cutensor-cu13
```

显式传入路径或设置 `TI_CUTENSOR_LIBRARY_PATH`。两者都没有时，Forge 先检查已安装的
`cutensor-cu13`/`cutensor-cu12` package 文件，再使用 system loader：

```python
report = ti.hardware.probe("cutensor", library_path="/opt/cutensor/lib/libcutensor.so.2")
```

当前执行面是 compact row-major scalar `f32` contraction，compute 支持 `f32` 或 `tf32`；
mode 显式定义 contraction：

```python
with ti.hardware.tensor.CutensorProvider(runtime_path) as provider:
    with provider.contraction_plan(
        (m, k), "ik", (k, n), "kj", (m, n), "ij", (m, n), "ij"
    ) as plan:
        plan.execute(a, b, c, d, alpha=1.0, beta=0.0)
        ti.sync()
```

重复 contraction 可通过 `plan.record(alpha=..., beta=...)` 进入 root CUDA Graph；
`a`、`b`、`c`、`d` 是可在创建 recording 时指定的符号绑定名：

```python
recording = plan.record(alpha=1.0, beta=0.25)
builder = ti.graph.GraphBuilder()
builder.append_native(recording)
graph = builder.compile()
bindings = graph.bind(dict(a=a, b=b, c=c, d=d))
graph.run(bindings)
```

recording 持有已准备的 vendor plan 和精确 workspace。依赖仍存活时，plan/provider 的
close 会明确拒绝；应先释放 Graph、builder、definition 和 recording，再关闭 plan。
runtime reset 会在 CUDA Program finalize 前释放这些资源。capture 不执行数学运算，
不会提前推进 `beta*C` 反馈。C/D 仅在 layout/modes 相同时可以共享存储，D 不得 alias A/B。
shape、dtype 和存储合法性在 bind/capture 边界确定，不在 steady replay 扫描。
此固定 recording 也可组合 immutable binding frames；不提供独立 `recording.execute()`
或任意 nested sequential 组合。固定 recording 与普通编译/已选 `record_contraction`
Graph 支持AOT导出，保留打包、epilogue 和公开绑定约束，见[AOT SDK 合同](aot_sdk.zh.md)。
固定执行入口本身不开放 contraction 策略搜索，也不改变普通自动选择。

完整 contraction 搜索使用语义入口，不把固定 expert plan 当作搜索轴：

```python
operation = ti.linalg.record_contraction(
    (19, 5, 7), "kmi", (3, 19, 11), "jkn", "imjn",
    alpha=0.75, beta=0.25, activation="relu",
    absolute_tolerance=3e-5, relative_tolerance=3e-5,
)
preparation = operation.prepare(workspace_limit_bytes=32 << 20)
builder = ti.graph.GraphBuilder()
builder.append_native(operation)
definition = builder.freeze()
providers = (*ti.graph.default_recipe_providers(),
             ti.hardware.tensor.ContractionRecipeProvider())
session = definition.search_recipes(
    engine="compileiq", providers=providers, target=target, budget=budget,
    workload_context=workload, evaluation_contract=evaluation_contract,
    backend_environment=environment,
)
decision = session.run(evaluator)
```

`target`、`budget`、`workload`、`evaluation_contract`、`environment` 与 `evaluator`
由调用方提供，沿用[完整 recipe 搜索合同](graph_runtime_optimization.zh.md)。默认绑定名为
`a`、`b`、`c`、`output`，C/output shape 从输出 modes 推导。共同输出 mode 表示 batch；
每个被归约 mode 必须在两个输入中出现且 extent 相同。不支持重复 mode、隐式广播或 scalar
输出。数据流辅助 kernel 遵循 Forge 的 12-index 限制，每 tensor 最多 `2**31-1` 元素。
`compute="f32"` 或 `"tf32"` 是固定语义选择，不是搜索轴。

prepare 只建立 descriptor，不分配各候选的 GPU scratch，也不产生性能观测。baseline 保留
输入原布局和 vendor default plan；候选真实重排 A、B 或两者，或将 product 与融合的
alpha/beta/activation epilogue 分离。私有 buffer 每 replay 重写，不缓存输入值。
中性 alpha/beta 和只移动 singleton 轴不会制造伪候选。workspace limit 必须为正：legacy
adapter 的零代表采用估计值，并非零 workspace。

将 preparation 和 `decision.selection_artifact.to_dict()` 保存为 JSON。新进程用相同语义
和 `preparation=preparation` 重建 operation、freeze 后，通过
`definition.resolve_recipe(selection, providers=providers)` 与
`definition.materialize(resolved, providers=providers)` 恢复。此时核对语义、device、组件
合同及选中计划的 workspace，不重新发现整个候选集合。恢复的是 vendor plan request，
**不是序列化的 vendor kernel 二进制，也不保证逐 bit 相同的内部算法实现**。opaque vendor
kernel 与传递库行为不在这个身份声明内；测量环境适用性还需调用方注明相关 driver 与 vendor
依赖版本。报告将声明数据流、导入 preparation 的来源和 evaluator 实测分开保存；synthetic
测试不升级为生产资格。

cuTENSOR vendor runtime 及其 CUDA 依赖仍在 portable wheel 外，Forge 自有 thin adapter
和 capture bridge 可以随 wheel 提供。当前 Forge 执行/recording 只覆盖 contraction，
不代表 vendor 更广的 reduction、permutation 和 elementwise API 都已接入。
Windows capture 已使用 cuTENSOR 2.7/CUDA 13 验证，不代表所有支持的 vendor 版本或平台
均已测试。资源报告区分已知 workspace 字节和未知 vendor state，不宣称观测了 driver
峰值显存。

推荐 adapter 策略：

- 按 operation、dtype/compute type、layout、shape、workspace limit、device、CUDA version
  与 cuTENSOR version 缓存 descriptor/plan；
- 设置显式 workspace budget，并查询 plan 的实际需求；
- 为获得可预测 startup 和 Graph compatibility，默认关闭 JIT；只有经过 profiling、且
  contraction 会反复执行时才启用；
- 持久 plan cache 只对相同 cuTENSOR version、CUDA version，以及匹配的 GPU
  architecture/multiprocessor configuration 有效；cache 不匹配必须拒绝，不能静默复用；
- 对 setup 与通用 layout dispatch 成本无法摊销的小型 fixed-shape elementwise/contraction，
  继续使用手写 kernel；
- 不能根据 library 名称推断使用了 Tensor Core；实际硬件路线由 dtype、compute descriptor、
  selected plan 与 device 共同决定。

### AmgX 推荐配置

AmgX 是完整、可配置的 algebraic-multigrid/Krylov solver，不是 kernel intrinsic。可使用用户安装的兼容库，或从
CUDA 与 architecture 支持匹配部署环境的 NVIDIA release，把它构建为应用依赖：

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="80;86;89;90" \
  -DCMAKE_NO_MPI=ON
cmake --build build --config Release --target amgxsh
```

用部署 GPU 替换 architecture list。近期 AmgX release 使用
`CMAKE_CUDA_ARCHITECTURES`；采用旧 `CUDA_ARCH` 示例前必须核对对应 release notes。
single-GPU adapter 设置 `CMAKE_NO_MPI=ON`；distributed build 还需要兼容 MPI
implementation。把生成的 `amgxsh.dll` 或 `libamgxsh.so` 目录加入 runtime loader path。
upstream 支持 Windows，但其 Windows test coverage 更有限，因此必须放在显式部署资格化之后。

AmgX 不做默认 Python package 搜索。显式传入构建出的 library，或设置
`TI_AMGX_LIBRARY_PATH`；兼容的 CUDA、cuBLAS 与 cuSPARSE 依赖必须同时对 loader 可见：

```python
report = ti.hardware.probe("amgx", library_path="/opt/amgx/lib/libamgxsh.so")
```

执行接口接受连续 host i32 CSR 拓扑；f32/f64 数值可以来自 host array 或 scalar CUDA Taichi ndarray。
AmgX 持有 device upload、
hierarchy 和 solver resource；topology 复用时应保留 solver，并传入应用自有的精确配置：

```python
with ti.hardware.linalg.AmgxProvider(runtime_path) as provider:
    with provider.solver(offsets, columns, values, "PCG_V.json", config_file=True) as solver:
        solution, info = solver.solve(rhs)
        assert info["converged"]
```

GPU producer/consumer 可一次绑定固定 device 数组：

```python
# offsets/columns 是 host i32 数组；下面三个 *_gpu 是 dtype 匹配的
# 固定一维 f32/f64 CUDA Taichi ndarray。
with provider.solver(offsets, columns, values_gpu, config) as solver:
    bound = solver.bind_device(rhs_gpu, solution_gpu, values=values_gpu)
    # GPU producer 更新系数之后显式刷新：
    bound.replace_coefficients()
    solution, info = bound.solve()  # solution 就是 solution_gpu，不是 numpy 副本
```

bind 时检查 dtype、shape 和 runtime owner 并持有数组，后续使用数组当前内容，不重复查找指针。
修改系数不会隐式刷新 solver，须调用 `bound.replace_coefficients()` 或
`solver.replace_coefficients(values_gpu)`。初值策略在 bind 固定；`zero_initial_guess=False`
读取当前 solution buffer 作为初值。`bound.close()`、solver close 和 runtime reset 会使绑定失效。

`bind_device(..., retain_initial_guess=True)` 首次按 `zero_initial_guess` 初始化，之后复用 solver 内部上次的解，
省去再次上传输出。其他对同一 solver 的 solve 会替换该状态；修改调用者 output 不会改变内部初值。
需重新使用调用者初值时创建新 binding。该显式策略需要 adapter 的 retained-guess capability，不需魔改 AmgX。
warm start 相比零初值可能改变迭代数。复用初值可省去该向量拷贝，但不减少 vendor workspace，
也不保证更少同步或更快求解。

AmgX resource 析构会释放进程级内存池及数学库 handle。Forge 立即退役 solver 的矩阵/向量，但将 resource/config
owner 保留到最后一个活跃 solver lease 结束（包括不同 provider 对象），避免关闭一个 solver 破坏另一个。
此处理只在冷生命周期边界进行，没有增加 replay 检查；部分 owner 元数据会延迟到该边界释放。

这是 **device-buffer 互操作，不是异步或 zero-copy solver**。稳定 AmgX API 仍向/从 vendor 自有存储
复制；Forge 保留 vendor 调用前既有的 producer 同步，AmgX 的求解控制和 residual 查询仍由 host 控制。
device 输出复用既有 external-submission 生命周期追踪，不成为 CUDA capture 或 CompileIQ 搜索项。
CSR 拓扑仍在 host，bind 不暗中将 device 拓扑读回。接受 device 数组不等于已有加速或峰值显存下降证据，
需对实际 AmgX build、配置和应用 workload 测量；vendor hierarchy、向量副本和内部 workspace 仍占显存。

`binding.graph_action(update_coefficients=False)` 可通过
`GraphBuilder.append_native(..., admission="explicit")` 将这个 host 操作与 kernel 组合。
设置 `update_coefficients=True` 会先从绑定的 values 刷新系数。普通 Graph 直接调用既有
binding，保留 producer 同步。Graph 丢弃 Python solve report；需要设备诊断输出时仍使用
显式 native AOT solve 描述。

```python
builder.append_native(bound.graph_action(update_coefficients=True), admission="explicit")
graph = builder.compile()
module.add_execution_plan(
    "solve", graph,
    source_bindings={"values": values_gpu, "rhs": rhs_gpu, "solution": solution_gpu},
    resource_bindings={solver: {"values": "initial_values"}},
)
```

每个 AOT 实例创建新的 solver session。配置文本（配置文件在普通创建时读取一次）和复制
的 CSR 拓扑来自生产者实际使用的冻结定义。消费者须显式提供 `initial_values`；导出不猜测
vendor 的当前系数，也不快照其 retained solution。初始化阶段执行一次 setup。每个 device
binding 按原始 zero/upload 政策开始，再按需保留 solver 最近的解；同一 binding 重复出现共享
该状态，不同 binding 即使共享 solver 也各自初始化。v2 `amgx/solve` 在 prepare 时解析这些
身份，暖态不查注册表；需要支持此版本操作的 runtime，私有 ABI 和模块格式不变。消费者
单独配置 AmgX adapter 和 vendor 库，两者不进入 TCM。Windows CUDA f32/f64、系数刷新、
无源码/借用消费者、独立实例和单步 PCG 的 binding 状态语义已验证。

AmgX action 也可以进入宏观 Graph 的 portable 控制区域：

```python
body = builder.create_sequential()
body.append_native(bound.graph_action(update_coefficients=True))
builder.if_then_else(condition, body, predicate=selected, lowering_mode="portable")
```

condition 先写入声明的 selector，再由 host 选择分支。普通执行及 AOT 重建保留前后 kernel
顺序；跳过分支时既不刷新系数也不求解。Windows CUDA f32 分支导出已用无源码、借用消费者
验证。retained guess 的冷阶段有效性在分支汇合处取交集，重新 setup 会使它失效。
这复用现有 host-control 执行器，AmgX 边界仍有 context 同步，整个逻辑 Graph 不承诺一次
CUDA Graph launch。通用 portable JIT WHILE 接受 host action；精确 CUDA portable 循环
也可导出为版本 26 的 host WHILE 计划，在无源码消费者执行。零预算、跳过 body、提前退出及
预算耗尽保持选中的 kernel/provider 次序。AmgX 独立 execution domain 仍不支持。
GPU portable 控制使用 `Graph.run()`；
结构化 `Graph.submit()` 的异步准入合同保持。

系数与 RHS 已一起就绪时，可调用 `bound.update_and_solve()`，在一次资源保留的提交内先刷新绑定的 values，
再求解，省掉中间一次 Forge producer 等待；它不省略 vendor setup 或收敛判断。绑定时需提供 `values=...`，
两步之间不能插入其他 Forge 操作，调用者也不能并发修改这些 buffer。原有分开调用的接口保留；等待更少不保证
每个 workload 都更快。

adapter 默认在求解后额外重算完整残差。不需要该额外观测时，可在创建 solver 时明确固定策略：

```python
solver = provider.solver(offsets, columns, values_gpu, config, compute_residual=False)
bound = solver.bind_device(rhs_gpu, solution_gpu, values=values_gpu)
solution, info = bound.update_and_solve()
assert info["residual_norm"] is None  # 明确缺测，不是0或缓存残差
```

默认仍为 `compute_residual=True`。关闭额外重算不修改 AmgX 配置及其原有收敛判断；仍返回状态与迭代数，
不收敛也不会伪装成成功。这是观测策略，不是算法或 CompileIQ 搜索轴。旧 Forge adapter 的默认路径继续可用；
不支持显式关闭时，创建 solver 根据 adapter capability bit 明确拒绝，不绑定 Forge commit，也不要求魔改 AmgX。

Forge 提供薄 adapter、buffer/生命周期接入与诊断，不要求修改 AmgX。即使输入驻留 GPU，AMG 系数 setup 内部仍可能分配临时空间和
同步。这些 vendor 成本不意味着 Forge 要求魔改外部库，也不会使 Forge 自动修改调用者的 solver 配置。

`replace_coefficients()` 在替换数值后总会刷新 solver setup。vendor 导出可选/已弃用的
`AMGX_solver_resetup` C symbol 时，adapter 使用该 fast path；否则执行完整的
`AMGX_solver_setup`。因此，只保留稳定 setup API、未导出 resetup entry point 的 runtime
仍可执行；fallback 数值语义正确，但可能重建更多状态。

对 CSR topology 固定、coefficient 反复变化的 workload，应在 AMG 或 AMG preconditioner
scope 中显式调整 AmgX 自己的 `structure_reuse_levels`。`0` 重建 hierarchy；正数逐级保留
更多已有 level structure。复用 level 时不会重算 prolongation/restriction operator，但会重算
coarse matrix，因此 Forge 绝不自动提高该设置。部分 AmgX release 还接受 `-1` 以保留所有
level；它只能作为 release-qualified 选择，不能作为可移植默认值。任何非零设置都必须针对
预期 coefficient 变化范围，通过 residual、convergence、iteration count、最差 update time
和 peak memory 门禁。

必须先关闭每个 plan/solver，再关闭 provider；`ti.reset()` 后两者都不得复用。存在 live child
resource 时 provider close 会失败。显式选择后的 load、数值和 lifetime 错误会直接暴露，
不会静默 fallback。

推荐的 physics 起点：

- SPD elliptic/Poisson-like system：从随附 `PCG_V.json` 或
  `PCG_AGGREGATION_JACOBI.json` 开始，并验证 symmetry/positive-definite 合同；
- nonsymmetric system：从 `FGMRES_AGGREGATION.json` 或随附 BiCGSTAB 配置开始；不能只按
  matrix size 选择 PCG；
- sparsity topology 不变时保留 setup 与 hierarchy object。只有所选 AmgX release 明确支持
  `structure_reuse_levels`，且应用实际验证该 lifecycle 时，才允许复用 hierarchy；
- 同时为 residual/convergence、iteration、setup time、solve time 和 peak memory 设门禁；
  AMG hierarchy memory 可能超过原始 CSR storage；
- 随部署保存精确 JSON configuration。AmgX tuning surface 很大，只按 library version
  宣称性能没有意义。

## 故障排查

| 现象 | 检查项 | 必须采取的动作 |
| --- | --- | --- |
| Probe 报 unavailable | active backend、精确 provider ID、shared-library file、transitive library | 修复 discovery；不能凭假设开启 auto selection |
| Windows DLL 存在但不能加载 | 当前 process `PATH`、`os.add_dll_directory()`、architecture、dependent DLL | load 前完成配置，只绑定一个 CUDA-major family |
| Linux `.so` 存在但不能加载 | `LD_LIBRARY_PATH`/RPATH、SONAME、dependent `.so` | package 没有 symlink 时使用 versioned SONAME |
| Provider 可加载但执行失败 | dtype、shape、layout、device、stream、provider ABI/version | 暴露 provider failure；显式选择后不能静默 fallback |
| 正确性不同 | matrix property、pruning/precision、transpose/layout、stale plan 或 values | 此候选不满足该数值合同；先定位正确性问题，再比较性能 |
| 首次调用很慢 | plan creation、JIT、analysis、compression、allocation | 分离 setup 与 steady state，并使用生产复用次数 |
| 内存增长 | live plan/scene/factor、workspace、cache、in-flight Graph lease | 可用时检查 provider memory report，并在 retire 后关闭 owner |
| 性能不稳定 | synchronization、cold cache、clock/power state、algorithm search、topology | 在实际 workload 规模下做平衡 fresh-process 对照；报告波动及 device/host/显存取舍，不设统一正加速门槛 |

若 native Windows adapter 在较深的 provider plan creation 中失败，还应检查 host
thread/executable stack reserve。增大 reserve 只能视为特定 provider version 的部署
workaround，不能写成 Forge runtime requirement。

## 应用接入前的注意事项

在环境配置中记录库版本与实际解析路径，核对操作的 shape、dtype、layout 和数值策略，
包括求解 residual 或精度变化。probe 成功不能验证这些条件。

API 允许时一次准备、重复使用；分别测量准备成本与完整重复执行，计入 packing、拷贝、
同步及保留 workspace。按文档的所有权顺序关闭 plan。
capture/replay、root 有序执行与 whole-recipe 搜索是不同能力。

## 可选 Vulkan FFT 计划

当前 adapter 还提供统一 runtime provider 查询入口，声明 VkFFT/glslang 内嵌于 adapter。
这种声明允许外部厂商符号清单为空，仍校验 ABI、版本及执行表；统一 session 不接受额外
vendor library 路径，也不在探测或创建 session 时创建 GPU 计划。实际 FFT 计划复用同一
原生核心并保留 session 至命令退休。原 ABI1 入口保持兼容。普通 recording 与已选 batch
分块可导出 AOT，保留固定布局和 tile 选择，见 [AOT 消费](aot_sdk.zh.md)。完整有序 compute
binding-frame 方案也可导出已选节点；分段/graphics queue 变体需要单独验证。独立 SDK
可选安装组件为 `TaichiSDKProvider_vkfft`，包含上游许可和依赖清单，无需单独 VkFFT 厂商库。

当前源码提供 `ti.hardware.fft.VulkanFftPlan`，要求包含 FFT 原生桥接的 runtime，以及独立
`taichi_forge_vkfft_provider_abi1_vkfft134` DLL/SO。adapter 使用 VkFFT 1.3.4 和匹配的静态
glslang/SPIRV-Tools 构建；执行需要 Vulkan loader/driver，不需要 CUDA、Vulkan SDK 或共享
glslang runtime。当前标准 runtime 构建启用 `TI_BUILD_VKFFT_PROVIDER`，adapter 安装于
`taichi_forge_runtime/_lib/hardware_providers`，上游声明安装于 `_lib/licenses/vkfft`。旧产物可能没有
该 adapter，应探测实际安装结果，不把当前源码当作已发布 wheel。离线构建可按
`cmake/TaichiVkfftProvider.cmake` 提供 `TI_VKFFT_ROOT` 和匹配的静态库；未给源码路径时仅在构建期
获取固定版本 VkFFT，不在用户创建计划时下载源码或编译 C++。

```python
ti.init(arch=ti.vulkan)
data = ti.ndarray(ti.f32, shape=(2, 16, 8, 2))
# 执行前填充实部/虚部交错的标量数据。
with ti.hardware.fft.VulkanFftPlan(
    data, (16, 8), batch_count=2, direction="inverse",
    normalization="inverse",
) as plan:
    plan.run()  # 原地变换，复用 Forge 有序 compute queue。
    builder = ti.graph.GraphBuilder()
    builder.append_native(plan.record(data="signal"))
    graph = builder.compile()
    bindings = graph.bind({"signal": data})
    graph.run(bindings)
    memory = plan.memory_report()
    build_and_allocation_facts = plan.statistics()
```

显式使用时才从 runtime 包解析 adapter，不在普通 import/replay 中发现或全局启用 provider。
可用 `adapter_path` 或 `TI_VKFFT_LIBRARY_PATH` 覆盖；显式路径无效时直接失败，不静默回落。
旧的 `ti.hardware.fft.is_available()` /
`cache_statistics()` 仍只描述 cuFFT；`ti.hardware.probe("vkfft", library_path=...)` 检查 adapter
ABI，不创建计划、不证明设备或 workload 可执行。被动状态只统计已知的公开未关闭计划。

首版支持原地 compact C2C f32、rank 1--3 与显式 batch；尺寸只能包含 2/3/5/7/11/13 素因子。
更大素因子因上游错误清理路径尚待资格化而暂缓，不是性能淘汰。默认 `normalization="none"`
使正逆变换均不归一化；`"inverse"` 将逆变换除以 transform volume。存储、shape、方向和归一化
在计划中冻结，Graph 必须绑定原 ndarray，不支持运行时替换存储。

创建计划可能 JIT 并同步初始化查找表。重放执行保留的 secondary GPU 命令序列，但每个 FFT action
默认仍有 root-ordered host call；不能称为整个 Graph 的原生 capture，也不等同于 `ti.linalg.record_fft()`
的 CUDA 输入输出分离合同。关闭计划拒绝后续调用，已提交 command buffer
仍保留资源。请求分配统计不含用户存储和不透明驱动对象；close 和初始化请求分配峰值均不能证明
显存已退役或真实 device peak。这里不声明生产加速，也不保证所有驱动组合。

### 显式 Vulkan FFT recipe 搜索

默认 `plan.record()` 要求搜索期间保持原计划和 compact ndarray 未关闭。若希望 recipe 拥有执行计划，
使用 `plan.record(recipe_owned=True)`，freeze 后即可显式关闭原计划。冻结定义只保留预期事实和调用者存储，
不持有原 FFT plan。baseline compile、部分替换和完整 recipe 均在物化时仅创建所选计划；adapter 与 baseline
物理事实在该冷边界核对，不进入 replay。已有 live recording 不会被隐式分离或关闭，普通 `record()` 的生命周期不变。
将 `ti.hardware.fft.VulkanFftRecipeProvider()`
与 `ti.graph.default_recipe_providers()` 一起传给 `definition.search_recipes(...)`。
仍使用已有完整 recipe evaluator、named metrics、report、checkpoint 与 `resolve_recipe()`；
CompileIQ 只调度完整 identity。

provider 组合两类真实物理机制：

- 独立 batches 分块复用 scratch，尾块需要时拥有独立 application。更多 dispatch 可能增加 device 时间；
  小 FFT 可能根本没有 scratch 可节省。tile 选择留在 provider 内部，不成为裸配置轴。
- 直线 buffer Graph 中的 kernel 与 FFT 可录为一个 secondary 序列，嵌入 runtime 有序 primary。
  `Graph.bind()` 为每个已发布版本准备固定参数和命令；replay 不调用 Python FFT action、不重传参数，
  也不为该段单独提交队列。直接传 mapping 的调用则明确包含准备成本。

batch recipe 要求 adapter 的 optional recipe extension；完整录制还要求 optional inline-record symbol
和匹配 native bridge，不能把旧 adapter 静默当作同一物理方案。支持单 workspace lane、已在发布边界确认
稳定的 owned bindings；不覆盖 SNode/texture/host-return kernel 或设备控制 Graph 拓扑。
父提交保留数组、参数和 FFT 资源直至退役，提前关闭已物化 Graph 不会破坏在途工作。

新进程先重建等价 baseline 事实和存储，再解析所选 recipe。获取事实仍需初始计划创建；recipe-owned recording
允许在 freeze 后、搜索/解析前关闭这些原计划。这不是 FFT 二进制序列化、全局 plan cache，也不承诺零成本
baseline 恢复。并存的已物化 Graph 各自拥有独立计划；关闭/释放不用的 Graph owner 才会释放其 plan lease。
调用者 baseline 分配、plan 请求的 scratch、
每绑定参数 bytes 与未知 driver command/pipeline 内存是不同成本。普通 runtime 默认选择不变，实际性能需按应用的环境与规模测量。

## 显式 FidelityFX Parallel Sort（Vulkan）

```python
keys = ti.ndarray(ti.u32, shape=1_048_579)
values = ti.ndarray(ti.u32, shape=1_048_579)
# 执行前填入 keys 和 values。
with ti.hardware.sort.VulkanParallelSortPlan(
    keys, values, compiler_path=r"C:\VulkanSDK\<version>\Bin\dxc.exe"
) as plan:
    plan.run()  # 异步、升序稳定排序，结果回到原数组。
    builder = ti.graph.GraphBuilder()
    builder.append_native(plan.record())
    graph = builder.compile()
    bindings = graph.bind({"keys": keys, "values": values})
    graph.run(bindings)
    facts = plan.statistics()
    memory = plan.memory_report()
```

当前支持非空、固定一维 u32 keys，以及可选、独立、同形状的 u32 payload。不带 payload 时省略 `values`，Graph
只绑定 `keys`。相同 key 的 payload 保持稳定顺序。源代码在预读取位置处理尾部，非 512 倍数也使用精确容量，
不要求调用者 padding。尚不提供 signed/float key、降序、device 动态数量或任意 payload 布局。

Forge 提供 MIT FidelityFX Parallel Sort 源码及自有绑定；调用者显式提供支持 SPIR-V 的 DXC executable，JIT
只发生在 plan 创建时。不打包 FidelityFX framework、CUDA Toolkit、额外 Vulkan runtime 或运行时编译器，
也不在 import/replay 时隐式加载。native bridge 复用 Forge 当前 Vulkan device、queue、buffer 和完成期资源保留。
设备需支持 compute subgroup basic/arithmetic/ballot/shuffle；编译器、native bridge 或能力缺失在显式创建时失败，
不改变普通 sort。`ti.hardware.capability("sort.radix.fidelityfx")` 只是静态合同，不是编译器或设备资格探测。

管线、descriptor、workspace 和 secondary sequence 一次准备，默认仍为 40 dispatch。
显式 `fuse_prefix=True` 使用 Forge 自有 shared-memory histogram prefix，改为 24 dispatch / 25 barrier，
代价是另一份 histogram 大小的 scratch。它改变完整阶段策略，不改上游 sort 或开放 launch 参数。
前缀融合可能减少提交，但大直方图可能损失并行度；需按实际规模与设备选择。
默认计划和普通 sort 都不变；旧 bridge 对该可选策略在创建边界明确拒绝。
Root Graph 每个 sort action 仍有一次
host 调用；这不是 enclosing Graph capture，也不增加 CompileIQ 固定 sort/provider 路由轴。发布绑定要求原数组；
close 拒绝后续调用，已提交命令保留 GPU 资源直到完成。reset 不会让旧 handle 命中新 runtime 的计划。

排序序列没有 host staging、readback 或末尾 device copy。请求的 workspace 为一份 key scratch、可选 payload
scratch 及紧凑 histogram/scan table；报告不包含调用者存储、allocator padding、未知 driver 分配和实际显存峰值。
较低 workspace、保留 host 录制与 device 工作量之间存在取舍：本地 Windows 对照发现 device 负向，因此不替换
默认 `ti.algorithms.sort`。不据此声明生产加速、所有 AMD 设备更快、Linux 资格或完整 recipe 搜索支持。

## CUTLASS C++：可选的完整矩阵区域 addon

`ti.hardware.source_providers.CutlassMatmulRecipeProvider` 从已准备的
`ti.linalg.record_matmul` 发现完整矩阵区域，通过现有 addon C ABI 在冷边界捕获 CUDA Graph。
它不是普通 matmul 的自动路由，也不把 library、tile 或 split 数量作为 CompileIQ 裸轴。
Forge 主编译路径不因此改为 `.cu`；NVCC 只用于调用者显式构建这个独立 addon。

当前支持单矩阵、compact scalar f32 ndarray、两输入各自的转置存储、identity/ReLU，以及
`D := activation(alpha * op(A) @ op(B) + beta * D)`。输入可在 replay 之间更新，输出不得与输入别名。
SIMT f32 不隐式改用 TF32，但 split-K 会重排浮点求和；有限输入和调用者声明的误差容限仍需实际应用验证。
batched/rank 扩展、其他 dtype、任意 epilogue、CuTe Python DSL 不在此接口范围内。

| 完整物理方案 | GPU 阶段 | 当前请求工作区 |
| --- | --- | --- |
| 直接融合 | GEMM + epilogue，1 kernel | 0 |
| 较低工作区的 split-K | 部分积 → 归约 + epilogue，2 kernels | `64 * m * n` bytes |
| 较宽并行度的 split-K | 更多部分积 → 归约 + epilogue，2 kernels | `512 * m * n` bytes |

wide 策略使用 Forge 自有协作 warp 归约与较窄的 SIMT partial tile；其他策略保留原 tile。
addon 源码/二进制 identity 会变化，C ABI 和 workspace 合同不变；重新构建 addon 后生效。
它能减少 long-K 的 device 活跃时间，但 host 提交受限时 Graph period 未必缩短；中规模 wide
仍可能输给低工作区方案或 vendor baseline，不声明全局 winner，也不隐式更改精度。

这些大小描述当前实现，不是稳定的 kernel 配置 API。`workspace_limit_bytes` 是显式候选资源预算，默认
32 MiB；超过预算的方案不生成。更多分区不保证更快，额外的部分积写入/读取和归约可能成为主要成本。

构建需要调用者提供 CUTLASS C++ 源码、兼容的 CUDA Toolkit/NVCC 与 host compiler；以下示例使用
CUTLASS 4.6.2。在配置好 MSVC 的 shell 中执行：

```powershell
python python/taichi_forge/hardware/source_providers/cutlass/build.py `
  --cutlass-root D:/dependencies/cutlass-4.6.2 `
  --nvcc C:/CUDA/bin/nvcc.exe --target-code sm_120 `
  --output D:/addons/cutlass
```

`sm_120` 只是目标示例，应与部署 GPU 匹配。builder 不下载 SDK，不构建 CUTLASS 全量 profiler；输出独立
DLL/共享库、source-provider manifest 与 `CUTLASS-LICENSE.txt`。manifest 记录完整 headers tree、binary、
NVCC/PTXAS、静态 CUDART、SM/PTX 和 driver 适用路径；不绑定 Forge commit HEAD。静态链接不意味着与
Toolkit/driver 无关。该二进制不是 portable wheel 的必要依赖，普通 import 不加载它。

addon 自身的执行不要求用户安装 Toolkit 编译器；仍需要符合 manifest 的 GPU/驱动。当前接入复用已有
cuBLASLt 语义准备和 baseline，所以完整搜索还需要用户配置兼容的 cuBLASLt runtime，不能理解为整个示例仅需驱动。

```python
from taichi_forge.hardware.source_providers import CutlassMatmulRecipeProvider

provider = CutlassMatmulRecipeProvider(
    "D:/addons/cutlass/cutlass_source_provider.json",
    workspace_limit_bytes=32 << 20,
)
operation = ti.linalg.record_matmul(
    m, n, k, activation="relu",
    absolute_tolerance=5e-5, relative_tolerance=5e-5,
)
operation.prepare(heuristic_limit=2)
builder = ti.graph.GraphBuilder()
builder.append_native(operation)
definition = builder.freeze()
providers = (
    *ti.graph.default_recipe_providers(),
    ti.hardware.linalg.MatmulRecipeProvider(),  # 同时保留已有完整物理方案
    provider,
)
session = definition.search_recipes(providers=providers, target=target, budget=budget)
decision = session.run(evaluator)  # 应用负责同输入、正确性、device/host/显存观测
```

报告沿用完整 recipe、物理 identity、资源和 source-build provenance；选择恢复时必须重新提供适用的 provider。
库载入、ABI/shape/alias 检查、工作区申请和 C ABI 调用均在准备/绑定/捕获边界，steady replay 无 Python provider
回调或新增同步。报告中的请求 workspace 不等于总显存：驱动模块开销未知，trial 退役后的 runtime 分配池可能
保留高水位供复用。本地检查发现规模相关的性能/工作区取舍，未证明优于全部 cuBLASLt 策略；默认路线不变。
本接口没有新增 Linux 或发行资格声明，生产收益由应用验证。

## 官方参考

- [cuDSS 文档](https://docs.nvidia.com/cuda/cudss/index.html)
- [cuSPARSELt 入门](https://docs.nvidia.com/cuda/cusparselt/getting_started.html)
- [cuTENSOR 文档](https://docs.nvidia.com/cuda/cutensor/index.html)
- [AmgX 源码与构建指南](https://github.com/NVIDIA/AMGX)
- [NCCL 安装指南](https://docs.nvidia.com/deeplearning/nccl/install-guide/index.html)
- [OptiX SDK 下载与 release 要求](https://developer.nvidia.com/designworks/optix/download)
- [CUDA compiler Advanced Controls](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/nvcc.html)
- [NVIDIA CompileIQ](https://developer.nvidia.com/cuda/compileiq)
- [FidelityFX Parallel Sort 源码与 MIT 许可](https://github.com/GPUOpen-Effects/FidelityFX-ParallelSort)
- [CUTLASS C++ Windows 构建](https://docs.nvidia.com/cutlass/4.6.2/media/docs/cpp/build/building_in_windows_with_visual_studio.html)
- [CUTLASS 4.6.2 源码与 BSD-3-Clause 许可](https://github.com/NVIDIA/cutlass/tree/v4.6.2)
