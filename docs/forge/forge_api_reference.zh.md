# Taichi Forge API 参考

[English](forge_api_reference.en.md) · [文档入口](index.zh.md)

本文以 Taichi Forge 0.7.3 为基础，包含当前源码新增的接口与支持范围。
请核对[安装版本说明](index.zh.md#版本与安装)。初始化和编译配置统一见 [Forge 选项](forge_options.zh.md)。

> **当前源码的名称变化**　下文的[通用算法](native_algorithms.zh.md)和[求解计划](linear_operator.zh.md)使用新名称。
> 安装 0.7.3 时，14 个通用算法仍使用 `ti.algorithms.experimental_*`，求解执行对象使用
> `ti.linalg.experimental`。当前源码也保留这些导入路径。

> 当前源码支持 `ti.ndarray_view` 和 `ti.ResourceScope`。使用 0.7.3 时请写
> `ti.experimental.ndarray_view` 和 `ti.experimental.ResourceScope`。原路径继续可用。
> 视图借用已有存储。定义式 AOT 包的 Host 调用只接受整块存储，不能传入切片参数。

## 导航

| 需求 | 章节/指南 |
| --- | --- |
| 基础 AMD GPU 后端（`ti.amdgpu`） | [ROCm/HIP 配置与限制](rocm_backend.zh.md) |
| hardware、texture、ray、graphics | [顶层 API](#taichi_forge-顶层-api)、[provider 配置](external_hardware_providers.zh.md) |
| runtime 诊断 | [Runtime](#taichi_forgeruntime)、[执行诊断](execution_diagnostics.zh.md) |
| `ti.geometry` | [曲线与向量微分](geometry_integration.md#discrete-curves)、[二面角和主伸长](geometry_integration.md#local-geometry)、[迁移与使用边界](geometry_experimental.zh.md) |
| sort、scan、reduce、prepared plan | [Algorithms](#taichi_forgealgorithms)、[使用指南](native_algorithms.zh.md) |
| Graph 构建、控制与完成 | [Graph 执行指南](graph_runtime_optimization.zh.md) |
| recipe 搜索、报告、续跑与恢复 | [接入指南](graph_recipe_integration.zh.md) |
| 显示与 UI | [DisplayFrame](display_frame.zh.md) |
| operator/solver | [使用指南](linear_operator.zh.md) |
| AOT | [AOT API](#aot-api) |

代码片段依赖正文中说明的应用对象；仅用于展示签名的块标记为 text。
完整可运行示例见[快速开始](quickstart.zh.md)。


## `taichi_forge` 顶层 API

导入方式：

```python
import taichi_forge as ti
```

### `ti.hardware` capability 与显式 probe（0.6.3）

- `ti.hardware.status(operation_id)`、`provider_status(provider_id)`、
  `execution_report()` 是被动查询，不加载、启用、benchmark 或选择可选 provider。
- `operations()`、`capability(operation_id)`、`providers()`、`report()`
  提供更详细的操作、资源、数值和部署合同。
- `probe(provider_id, ...)` 显式检查库发现与受支持符号，不做数值测试、不创建 plan、不自动选择。
- `graph_integration` 与 `recipe_search` 独立；`root_ordered` 表示按 Graph 顺序执行，
  不代表 backend capture。
- cuSPARSELt、cuTENSOR 提供文档列出的 recorded operation 与完整 recipe provider；
  AmgX 仍是显式执行，没有通用 Graph 路径。不能由 probe 成功推断具体操作支持。

库版本、安装方式、操作边界与示例统一见[外部 provider](external_hardware_providers.zh.md)。
安装库本身不会选择算法。

### 核心 kernel 硬件路线（0.6.3）

hardware catalog 也描述现有 CUDA/Vulkan kernel 路线。它们不新增依赖、wheel
变体、Python native executable 或 DSL 语法；调用位置本身就是合同的一部分：

- `@ti.kernel` 内显式调用：`ti.atomic_*`、CUDA `ti.simt.warp`、Vulkan 已实现的
  `ti.simt.subgroup` 子集、`ti.simt.block.SharedArray` 与 `ti.block_local`。这些操作
  inline lowering，不能从 Python 当作 native command 调用；不支持的 dtype、operation
  或 device combination 会在 admission/compile 时失败。
- compiler/runtime 自动选择：识别出的 CUDA block 与 Vulkan subgroup reduction 会先聚合
  lane value，再发布较少的 global atomic；只有显式设置
  `spirv_listgen_subgroup_ballot=True` 且设备合格时，Vulkan list generation 才会使用
  subgroup ballot aggregation。两者都保留普通 atomic fallback，且没有公开调用入口。
- 分层 selection：`ti.block_local` 是显式 cache hint，随后是否对合格的只读 copy 使用
  PTX `cp.async` 才是自动选择。当前 block-local 资格范围只覆盖受支持的 gather/read-cache
  pattern；稀疏 pointer-SNode scatter/write-back 不在支持范围内。

所有这些 catalog entry 都使用 `hardware_acceleration="implementation_defined"`：codegen
可能根据具体 operation/device 选择 native atomic、CAS、subgroup instruction 或 shared
memory。仅凭 API 名称不能证明使用了某条特定指令。

### `ti.hardware.linalg.gemm_f32`（0.6.3）

面向 compact row-major f32 matrix 的显式 cuBLAS provider：

```python
if ti.hardware.linalg.is_available():  # 显式瞬时 provider probe
    ti.hardware.linalg.gemm_f32(a, b, output, alpha=1.0, beta=0.0)

    recording = ti.hardware.linalg.CublasGemmRecording(
        rows, columns, inner, alpha=1.0, beta=0.0
    )
    builder = ti.graph.GraphBuilder()
    builder.append_native(recording, admission="auto")
    builder.compile().run({"a": a, "b": b, "output": output})
```

数值合同为 `output = alpha * a @ b + beta * output`；输入 shape 分别为
`(rows, inner)` 和 `(inner, columns)`，输出为 `(rows, columns)`。所有数组必须是当前
CUDA runtime 上互不 alias 的 compact scalar f32 ndarray。执行时交换 operand，把
column-major cuBLAS SGEMM 映射为文档规定的 row-major 结果，绑定 Program 默认 CUDA
stream，并在每个 Program 内复用一个 handle。

只有真实执行才 lazy-load 兼容 cuBLAS shared library；`cublas_is_available()` 使用显式
瞬时 probe（`is_available()` 是兼容 alias），被动 `report()` 不加载它。Forge 只复制稳定
ABI 声明，不包含 Toolkit header、
link dependency、bundled library、package dependency、新 build switch 或 wheel 变体。
该 API 只支持 direct/root-Graph，不能在 kernel 内调用，也不会改写普通矩阵乘法。

### CUDA sparse provider selection、显式 SpMV 与 cuDSS（0.6.3）

两个已有的 `ti.linalg` 领域 API 会在 CUDA 上自动选择可选 vendor library：

- `SparseMatrix.spmv(ndarray, method="auto")` 会考虑 f32 scalar-CSR cuSPARSE SpMV
  （以及已资格化的 fixed-block BSR 切片）。没有匹配且稳定的 matrix-scoped 成本证据时，
  自动选择 fail closed 到内嵌 CUDA CSR/BSR kernel；`method="provider"` 是显式 provider
  请求。matrix resource 会跨调用缓存 provider handle、dense-vector descriptor、workspace
  与可选 SpMV preprocessing。这条自动领域路线仍为 direct Python。
- `SparseMatrix @ ndarray` 使用同一条自动路线。
- `ti.hardware.load_provider_admission_evidence(path, case="cuda-spmv")` 只接受严格的
  Forge fresh-process qualification artifact。使用 `matrix.set_provider_profile(profile)`
  绑定不可变结果，传入 `None` 可清除。admission-schema-v2 profile 会精确匹配
  sparse-topology fingerprint、device UUID、Python extension、split native runtime 与
  runtime bitcode 的 build identity、Python provider-contract hash、provider ABI/version
  和摊销范围；旧 profile 会 fail closed。用户不能直接填入手写 timing 字段。
  `matrix.set_provider_profile(profile, expected_reuse=N)` 可提供当前 workload 的正整数
  复用次数，并重新计算 provider 和内嵌 baseline 两侧的首次成本；省略时沿用证据中的假设。
- `ti.hardware.linalg.spmv_f32(matrix, input, output)` 把同一 stored-matrix operation
  写入调用方提供的 output；`CusparseSpmvRecording(matrix)` 可把该手动操作作为 root-Graph
  backend command，带显式读写 effect 与 matrix-generation lifetime lease。每次 Graph run
  重录一个 runtime-ordered cuSPARSE command，同时复用 matrix 持有的 handle、descriptor、
  workspace 与 preprocessing。
- `ti.hardware.load_provider_admission_evidence(path, case="cuda-cudss-solve")`
  可为 `ti.linalg.SparseSolver(provider="auto", provider_profile=profile)` 提供对应的
  exact-workload profile。只有 profile 进一步精确匹配 wheel 内 adapter 与实际加载的
  cuDSS vendor runtime 两份二进制、solver 合同
  和预期 solve 复用次数，且摊销成本相对 cuSOLVERSp 达到保守收益
  阈值时，auto 才会考虑用户管理的 cuDSS 0.8.x；两侧首次 analysis/factorization 成本都会
  纳入计算。`SparseSolver(..., expected_reuse=N)` 可为当前 workload 覆盖证据假设并重新计算
  两条路线。没有 profile 时，auto 不探测也不加载 cuDSS，直接保留内嵌 cuSOLVERSp。
  CUDA 11 及更低版本、cuDSS 缺失/不兼容、f64、不合格 layout、scope 或成本不匹配也保留
  cuSOLVERSp；`provider="cudss"` 与 `provider="cusolver_sp"` 是不受性能 gate 限制的显式选择。
- `ti.hardware.linalg.CudssPlan` 暴露显式 `analyze()`、`factorize()`/`refactorize()` 和
  `solve(rhs, solution)` 阶段。`CudssSolveRecording` 对 plan 的 stored matrix 所产生的
  factor 形成 `root_ordered` action；每次 root-Graph run 重发一次 runtime-ordered solve。
  `plan.record_refactor_solve(values="matrix_values", rhs="rhs",
  solution="solution")` 则记录一个 fixed-pattern f32 action：读取当前 CSR values 与 rhs、
  使旧 factor 失效、重新 factorize 并写入 solution，整个过程是一个 provider transaction。
  values、rhs 与 solution 必须为不同数组；同一个 plan 最多只能有一个尚未 retire 的
  refactorize-and-solve transaction，重叠复用会 fail closed。provider 执行失败会使 factor
  失效，并保持 transaction reserved 直到 submission retire；退役后同一 action 可对绑定的
  values 做完整 factorization 来恢复。由显式 Graph values 产生的
  factor 不能交给后续 solve-only recording，必须先用 stored matrix 重新 refactorize。
  两种 recording 都不是 stream capture，不能在 kernel 内调用，也不支持 structured Graph
  或 AOT；显式 cuDSS 同样要求 CUDA Driver API 12.0 或更高版本。

所有路线都只在实际使用相应领域对象或显式 plan 时 lazy-load 用户提供的兼容 library。
显式 cuDSS `library_path` 是唯一候选，probe 和执行都不会回退到环境变量或默认 library。
Forge 不安装 cuDSS，不新增 Python package requirement，不链接或捆绑 vendor library，
也不增加 wheel 变体。现有 runtime wheel 携带 Forge 自有的薄 C-ABI adapter；公开
`library_path` 始终指 vendor runtime，不能覆盖内部 adapter。这属于领域级或显式 plan
选择，不是编译器改写任意 kernel；它们都不能在 kernel 内调用。显式选中 provider 后发生
的 analysis、factorization 或数值失败保持可见，不会静默 fallback。

### `ti.hardware.tensor` 与 `ti.hardware.linalg.AmgxProvider`（0.6.3）

三个用户 runtime adapter 公开显式 retained execution resource：

- `CusparseLtProvider(library_path=None).matmul_plan(m, n, k)` 创建 FP16 row-major
  2:4 plan。先对已满足 sparsity 的 `(m, k)` operand 调用 `compress(a)`，再调用
  `execute(b_transposed, c, d, alpha=..., beta=...)`；`b_transposed` shape 为 `(n, k)`，
  dimensions 必须是 16 的倍数。
- `CutensorProvider(library_path=None).contraction_plan(...)` 根据 A/B/C/D 的显式
  shape/mode pair 创建 compact scalar-f32 contraction；支持 `compute="f32"` 与
  `compute="tf32"`，plan 会报告并持有精确 workspace。
- `AmgxProvider(library_path=None).solver(row_offsets, column_indices, values, config,
  config_file=False)` 创建 scalar f32/f64 host-CSR solver；
  `solve(rhs, solution=None, zero_initial_guess=True)` 返回 host solution 与不可变 convergence
  fact，`replace_coefficients(values)` 在 fixed topology 上复用并刷新 solver setup。adapter
  在 vendor 导出可选的 `AMGX_solver_resetup` 时走 fast path，否则回退到完整
  `AMGX_solver_setup`；hierarchy 是否复用仍由应用自有的 AmgX 配置控制。
  数值也可来自 CUDA scalar ndarray；`bind_device(rhs, solution, values=None,
  zero_initial_guess=True)` 返回 `AmgxDeviceBinding`，其 `solve()` 和显式
  `replace_coefficients()` 复用固定 device buffer。拓扑仍是 host i32 CSR，绑定不代表
  异步、zero-copy、Graph recording 或自动搜索。

三者都要求已初始化 CUDA runtime，只有构造 provider 时才加载用户 library。child
plan/solver 必须先于 provider 关闭；`ti.reset()` 后所有对象失效。AmgX 仍只有 direct Python
调用、没有 Graph 路线；cuSPARSELt/cuTENSOR 另有独立显式 recording 接口，均不会因为安装
vendor runtime 就自动成为默认 provider。
安装、路径、数值和内存门禁见 external-provider 指南。

### `ti.graph.VulkanBufferCommand` 与 `VulkanBufferCommandRecording`（0.6.3）

这两个 API 描述并一次性提交 Vulkan RHI buffer command sequence：`fill_u32()`、
`copy()`、`buffer_barrier()` 与 `memory_barrier()`。可通过
`recording.execute(bindings)` 手动执行，也可通过
`GraphBuilder.append_native(recording, admission="auto")` 加入 root Graph。

当前支持 runtime-owned Vulkan `ti.ndarray`、规范 dense field，以及 program-owned、
紧凑连续的 `ti.ndarray_view`。byte offset 相对于传入 view；同一 allocation
内不相交的区间可以复制，重叠复制与非连续 view 明确拒绝，不隐式 packing 或 field→ndarray
复制。`graph.bind()` 只准备固定 command packet，不执行命令；布局和范围在这里验证，
不进入已资格化的重复执行。Tree 销毁或 runtime reset 使旧绑定失效，原位更新内容不需要重新绑定。

仍要求 4-byte 对齐 range、显式 barrier、
runtime-ordered compute queue 和 `rerecord` replay。它不可从 `@ti.kernel` 内调用，
不支持 structured `Sequential`，也不等于 RasterPass/AS provider。
越界、overlap copy、错误 backend/device、reset 后的旧 Graph
都会失败。0.7.0 移除了此前 4096 条命令的软件上限；命令存储仍受可用内存约束。
该功能完全使用官方 wheel 已包含的 runtime，不增加 wheel 发行矩阵。

0.7.0 的 `Module.add_execution_plan()` 可通过共享的
`vulkan_rhi/buffer_commands@1` 导出该具体 recording，保留显式 barrier 及仅含
barrier 的序列。公开数组由 `source_bindings` 指定，保留的 dense Field/view 状态
遵守已有 `snapshot_state=True` 合同。准备时一次检查有限范围、copy 物理别名和
transfer usage；既有执行 owner 持有操作数直至在途工作退休。
详见 [AOT buffer 命令合同](aot_sdk.zh.md#vulkan-buffer-命令序列)。

### `ti.hardware.image.VulkanImageCopyRecording`（0.6.3）

该 底层命令把一个完整 Vulkan color `ti.Texture` 复制到 format 与 extent 相同的另一个
Texture：

```python
ti.hardware.image.copy(destination, source)

recording = ti.hardware.image.VulkanImageCopyRecording(
    source="input", destination="output"
)
builder = ti.graph.GraphBuilder()
builder.append_native(recording, admission="auto")
graph = builder.compile()
graph.run({"input": source, "output": destination})
```

recording 声明源读取和目标写入，在异步提交期间持有纹理租约，无需主机读回即可与前后
kernel 排序。复制要求当前 Vulkan 运行时内的颜色格式和区域尺寸匹配。实际执行复制的
物理单元由驱动决定，目录中标为 `implementation_defined`。

直接调用 `ti.hardware.image.copy` 或 `blit` 时，若 `VulkanImageRegion` 指定了不同的已分配
mip 层，源和目标可以是同一张纹理。例如格式支持线性缩放时，可用
`ti.hardware.image.blit(tex, tex, destination_region=ti.hardware.image.VulkanImageRegion(mip_level=1), filter="linear")`
将第零层缩放到第一层。recording 管理图像布局，保留其他层内容。同一纹理同层操作、
数组层和深度模板传输仍未支持。独立 AOT 图像传输仍要求源和目标为不同图像。

二维 RGBA8 纹理的 `from_image` 将 PIL 图像转成 RGB，上传时透明度设为完全不透明。
需要保留输入的 alpha 时可用 `from_ndarray`。`to_image` 返回原方向的 PIL RGB 图像。
`ti.tools.imwrite` 将无符号通道按 `value * 255 / dtype_max` 向下取整映射到 8 位，
alpha 采用相同规则。f16 输入先提升到 f32 再限幅、缩放。

### Dense storage 与 Vulkan 图像传输

Vulkan 的 `Texture.from_ndarray` 和 `Texture.from_field` 要求源的空间形状与纹理一致，
按原始字节顺序上传第零层。对形状 `(W, H, D)` 的紧密标量数据，纹理坐标
`(x, y, z)` 读取源中从零计数的第 `x + W * (y + H * z)` 个元素。普通连续数组的
最后一维变化最快，因此方形图像也可能交换坐标。CUDA 的逻辑坐标行为另有约定。

若源数据已经在设备上，并要求每个纹理坐标对应相同数组下标，可以直接按坐标写入。
下例适用于二维 r32f，可将两个维数都改为 3 处理三维网格。

```python
@ti.kernel
def store_grid(grid: ti.types.ndarray(dtype=ti.f32, ndim=2),
               dst: ti.types.rw_texture(num_dimensions=2, fmt=ti.Format.r32f, lod=0)):
    for p in ti.grouped(grid):
        dst.store(p, ti.Vector([grid[p], 0.0, 0.0, 1.0]))
```

对已在主机上的标量 NumPy 网格 `a`，可先用
`np.ascontiguousarray(a.T).reshape(a.shape)` 排好字节，再传给同形的 ndarray 或
紧密根层 dense field。向量数据只反转空间轴，保持通道在最后一维。

`copy_buffer_to_image(image, pixels, ...)` 与 `copy_image_to_buffer(pixels, image, ...)`
接受 Program-owned ndarray 或合格 compact dense field/view。这里是原始字节复制，
不会隐式 packing、转换 dtype、转置轴或分配 staging。texel 的顺序是 x 最快、然后 y、z。
二维 RGBA32F 对应 scalar `(height, width, 4)` 布局，不能把应用中的 `(width, height, 4)`
直接当作等价存储。

```python
pixels = ti.field(ti.f32, shape=(height, width, 4))
image = ti.Texture(ti.Format.rgba32f, (width, height))
upload = ti.hardware.image.VulkanBufferToImageRecording(
    source="pixels", destination="image",
    buffer_layout=ti.hardware.image.VulkanBufferImageLayout(row_length=width),
)
builder = ti.graph.GraphBuilder()
builder.append_native(upload, admission="auto")
graph = builder.compile()
bindings = graph.bind({"pixels": ti.ndarray_view(pixels), "image": image})
graph.run(bindings)  # 读取设备端当前内容，不等待 host。
# pixels 原位更新后可以继续复用 bindings；结束后关闭 graph。
```

反向传输使用 `VulkanImageToBufferRecording`。`byte_offset` 相对传入的 buffer view；
`row_length`、`image_height` 以 texel 为单位，零表示紧密排列。区域必须落在 image 内，
最后访问的字节必须落在 view 内；view/base offset 满足 image texel block 对齐。
非连续、重叠 view 或只读 destination 被拒绝，不会偷偷转换。复制区域之外的字节保持不变。

Graph 绑定发布时准备固定 layout/range。须保持资源 owner 存活；tree 销毁或 runtime reset
使关联绑定失效。这些传输使用 runtime-ordered native **重录**，不是 immutable Vulkan
binding frame。与采样 kernel 组合能保持设备顺序，但不承诺整图采用 immutable backend replay。

### `ti.Texture`：采样与 mip 控制

Vulkan kernel 内显式调用 `ti.Texture` 的 `sample_lod()` / `fetch()` 会由编译器自动
lowering 到 SPIR-V image/sampler 指令，可在 `ti.hardware.capability(
"sampling.texture.vulkan")` 查询合同。当前覆盖 1D/2D/3D sampled texture 和
format-matched `rw_texture` storage image。`ti.hardware.sampling.SamplerConfig` 在创建
texture 时选择不可变的过滤、寻址和 LOD 状态：

```python
sampler = ti.hardware.sampling.SamplerConfig(
    min_filter="nearest",
    mag_filter="nearest",
    address_mode_u="clamp_to_edge",
    address_mode_v="clamp_to_edge",
)
grid = ti.Texture(ti.Format.r32f, (nx, ny), sampler=sampler)
```

Vulkan 的 `SamplerConfig(reduction_mode="min")` 或 `"max"` 对过滤范围内权重非零的 texel 逐通道取极值。使用线性过滤并在两个轴上取相邻 texel 中心的中点，即可计算 2×2 区域的界。创建纹理时核对已启用的设备能力和最优平铺格式能力。深度比较要求默认的 `"weighted_average"`。

filter 可选 `nearest`/`linear`，各轴 address 可选 `repeat`、`mirrored_repeat` 或
`clamp_to_edge`；Vulkan sampler object 按 immutable 配置在 device 内缓存。二维 Vulkan texture
可用 `ti.Texture(fmt, (width, height), mip_levels=N)` 显式分配 mip 链，默认仍为一级。
`mip_shape(level)` 返回该级尺寸，奇数向下取整且最小为一；不会自动填充内容。
采样使用 normalized coordinate。Vulkan 默认 `mip_filter="nearest"`；显式
`mip_filter="linear"` 才在相邻层级之间插值。`min_filter="linear"` 本身仅在单级 texel
之间插值。二维 Vulkan `depth32f` 支持比较采样，见下文阴影深度通路。
`sample_lod()` 使用 sampler，精确整数 coordinate 的 `fetch()` 忽略它；浮点 filtering 不
承诺跨设备 bitwise deterministic。普通 field/ndarray 访问不会自动转换为 texture。

Vulkan 还接受 `lod_bias=0.0`、`min_lod=0.0`、`max_lod=None`（不限定上限）、
`max_anisotropy=1.0`（关闭）。请求超出设备限值或设备不支持的各向异性过滤，会在创建 Texture
时明确失败，不静默降低画质。

支持 mipmapped array 的 NVIDIA 驱动可以在 CUDA 上创建二维多级采样纹理。
下面这张非方形高度图的每一级都保留 ndarray 逻辑轴序，能独立更新。

```python
sampler = ti.hardware.sampling.SamplerConfig(mip_filter="linear")
height = ti.Texture(ti.Format.r32f, (9, 5), mip_levels=4, sampler=sampler)
for level in range(height.mip_levels):
    pixels = ti.ndarray(ti.f32, height.mip_shape(level))
    pixels.fill(float(level))
    height.from_ndarray(pixels, mip_level=level)
```

在内核中，`height.fetch(ti.Vector([3, 1]), 1).x` 精确读出 1，
`height.sample_lod(ti.Vector([0.5, 0.5]), 1.25).x` 读出 1.25。
采样器先将 LOD 限制在设定区间及可用层级内，默认选择最近一级。
整数 fetch 忽略采样器，CUDA 对未分配的层号返回零。坐标应在所选层范围内。
支持 1、2、4 通道的 f16/f32 或归一化 u8/u16，要求 min/mag 过滤方式相同。
单级纹理沿用基础采样器。LOD 偏置、比较和最小值或最大值归约仍要求 Vulkan。
运行 `python -m taichi_forge.examples.graph.cuda_texture_mips` 可观察非零级更新后的原图重放。

CUDA 和 Vulkan 内核可调用 `grid.sample_grad(uv, duvdx, duvdy)` 指定二维采样足迹。
三个参数均为长度为二的 f32 向量。梯度表示每移动一个输出采样点时归一化 UV 的变化，
轴顺序与 `uv` 一致。应用负责提供两个方向的梯度。两个后端的二维 `TextureCollection`
成员同样支持该方法。各向异性足迹使用显式梯度。已有 LOD 时可用 `sample_lod(uv, lod)`。
采样前须填充所有可能访问的 mip。Vulkan 按其
[LOD operation](https://docs.vulkan.org/spec/latest/chapters/textures.html#textures-level-of-detail-operation)
对显式或梯度推导的 LOD 应用 sampler bias 和上下限。过滤/LOD 要求属于画质语义，优化器不得擅自降低。

CUDA 二维多级纹理可通过 `SamplerConfig(max_anisotropy=8)` 开启各向异性过滤。
默认值 1 表示关闭。开启时，CUDA 接受 2 到 16 的整数上限，min/mag 均须使用线性过滤。
若驱动无法通过 `cuTexObjectGetTextureDesc` 原值回读上限和过滤模式，创建纹理会失败。
硬件根据足迹决定实际采样方式，相邻上限可能得到相同结果。单个 LOD 值不携带方向。

运行 `python -m taichi_forge.examples.graph.texture_grad` 体验 CUDA 示例。
支持 8 倍各向异性过滤的 Vulkan 设备可加 `--vulkan`，加 `--isotropic` 可对照默认采样器。
在 64 × 32 的纹理上，两组梯度 `(8/64, 0)` 和 `(0, 1/32)` 让采样区域横跨竖条纹。
改为 `(1/64, 0)` 和 `(0, 8/32)` 后，采样区域沿条纹延伸。示例还在同一绑定图中更新
第一级的局部区域。固定 2 × 2 足迹时，采样值随写入内容变化，区域外相邻纹素的精确读数保持不变。

`ti.hardware.image.VulkanImageRegion(mip_level=N)` 为显式 buffer/image copy 或 blit 选择层级；
省略 extent 时使用该级剩余范围，不是基础层尺寸。不带 region 的 copy 和 `from_ndarray()` /
`from_field()` 默认写第零级。调用 `from_ndarray(..., mip_level=N)` 只更新第 N 级。
Vulkan buffer-image copy 是 x 最快的
原始 texel 搬运，并不把 NumPy `(height, width, channels)` 自动转置为逻辑 `(x, y)` 数组。
mip 便利上传要求匹配的紧密 texel；field 目前限定匹配的 root-dense 存储，其他布局需显式转换。
在 Vulkan 上，`ti.types.rw_texture(num_dimensions=2, fmt=fmt, lod=N)` 将已分配的单级绑定为 storage view，
`.shape` 和迭代范围均使用该级尺寸。LOD 是编译期元数据，不是 replay 参数；sampled 参数使用
整条 mip 链视图。同一 task 可绑定同一 allocation 的不同 storage view，但调用方仍须避免数据竞争。
发布绑定前验证所需层级，沿用 Texture owner，不为每个 view 分配图像。暂不开放 array layer 和
限制 sampled-view 层级范围的接口。生成粗层需要显式调用。
CUDA 也支持基于 Driver API array/texture object 的显式 sampled texture，并支持保留确切
sampler generation 生命周期的 cached Graph capture。固定 `Graph.bind()` 在发布前验证
Texture 类型和维度；原位上传保持 capture，替换 Texture 使用另一有界 executable slot 或
重新 capture。上传仍保留既有显式同步行为，本次没有添加 captured upload command。
支持此能力的 runtime 上，immutable-binding-frame 完整 recipe 也接受 sampled texture 和
dispatch label。每个已发布 frame 保留 sampler 资源，只在准备时上传参数；切换已准备 frame
复用同一 Graph executable，原位内容更新仍可见。frame/executor 退役前，即使原 wrapper
退役，已发布 frame 仍持有其资源。准备新 frame 则要求源资源有效。
AOT Graph 导出采样图像的创建参数。用 `image/upload_mips` 按 `pixels_0` 至
`pixels_N` 提供全部层级，或在同一 Program 的借用 Runtime 中导入已初始化的纹理。
归档不包含 CUDA 句柄。

#### 在 CPU、CUDA 或 Vulkan 上局部更新纹理并采样

三个后端都支持用 `ti.types.rw_texture(rank, fmt=fmt)` 读写受管的单级
二维、三维 `r32f` 和 `rgba32f` 纹理。维数和格式须与纹理一致。CUDA 要求
NVIDIA 驱动支持 surface object，物理尺寸满足设备的 surface 上限，
字节偏移能用有符号 32 位整数表示。CUDA 读写不支持一维、其他格式和多级
纹理。Vulkan 设备需支持对应格式的存储、采样和线性过滤。只读采样、
Vulkan 原有的其他存储格式和 mip 视图仍可使用。

```python
import taichi_forge as ti
from taichi_forge.examples.graph.rw_texture import run

ti.init(arch=ti.cpu, enable_fallback=False)  # 也可使用 ti.cuda 或 ti.vulkan
for delta, values, paths in run(deltas=(4.0, -1.0, 0.0)):
    print(delta, values[:4], paths)
```

示例将 3×5 纹理初始化为 `10*y+x`。CPU 和 CUDA 保留 ndarray 的逻辑 (x, y)
顺序，y 连续。Vulkan 原始上传按 x 连续排列。每帧先采样，再由下一内核
在 (1,3) 加上增量，最后在第三个内核读取新值。首帧依次得到旧值 31、
新值 35、未改动的 (2,1) 值 12 和 (2/3,3/5) 处的线性采样值 27.5。
后两帧的新值为 34、34，采样值均为 27.25。

* 在这个二维标量示例中，`.shape` 给出逻辑宽和高。用范围内的 i32 坐标调用 `.load()` 得到
  (r,0,0,1)，`.store()` 写入四分量 f32 向量中的第一项。局部更新前先
  初始化所有会读取的纹素。一个线程可先读再写自己的位置。
* 同一张图像可在按顺序提交的不同内核间复用。三端均拒绝同一派发中
  单级可写图像与另一参数或采样集合成员重叠。把依赖新值的读取放入后续内核。
  不同线程、并行分支或流之间涉及写入的访问必须互不重叠或显式排序。
  保持资源有效至完成。图像替换须更新相关的全部绑定。
* `run(eager=True)` 使用普通调用。`run("update.tcm")` 为当前后端导出
  `step` 和 `public`。前者用 `pixels` 初始化一次，之后只需更新 `delta`。
  后者接收已初始化的 `image/sampled` 资源，参数含 `storage=True`。
  CUDA 借用的采样图像仍为只读。归档只保存重建描述，不含进程内句柄。

#### 将过滤结果写回体纹理

```python
from taichi_forge.examples.graph import texture_feedback

# 先初始化 ti.cpu、ti.cuda 或 ti.vulkan
for values, paths in texture_feedback.run(3, rgba=True, archive="volume.tcm"):
    print(paths, values[:4], values[4:8], values[12:16], values[24:])
```

同一组内核还可运行三维标量场（`rgba=False`）和二维向量场（`run(2)`）。
普通调用使用 `eager=True`，省略归档路径。设备内核 `seed` 按逻辑索引
初始化两张纹理一次。每帧分三次有序派发，先更新 A 的一个纹素，再对 A
做空间线性采样并写入 B，最后从 B 精确取值写回 A。下一帧读到上帧的
过滤结果。主机只读取小型观测数组。对于 (3,4,5)，首帧在 (1,1,2)
更新后得到 (9,-2,0,128)，在 (2/3,1/2,3/5) 采样得到同一层八个邻点的
平均值 (2.5,2.5,-2.25,169.5)。标量场对应结果为 120 和 168.5。

* `.shape` 和坐标按逻辑 (x,y[,z]) 排列。上传紧密排列的原始像素时，
  CPU 和 CUDA 二维按 y 最快、三维按 z 最快排列。Vulkan 按 x 最快、其次 y、
  最后 z 排列。每个纹素是一个 f32 或四个连续的 RGBA f32，分别占 4 或
  16 字节。标量采样取红色分量。设备内按坐标计算，无需逐帧重排。
* 按目标后端分别导出。独立 Runtime 用 `pixels_a`、`pixels_b` 和
  `out`（24 加维数个 f32）准备 `step`，初始化一次再连续提交。
  也可用两张已初始化且相互独立的可写采样图像绑定 `a`、`b`，连同
  `out` 准备 `public`。完整调用见
  `tests/python/aot/graphics/rw_texture_update_probe.py`。
  CUDA Graph JIT 可捕获后重放，Vulkan JIT 在原设备按序提交内核。
  Runtime 准备后分别重放 CUDA Graph 和 Vulkan 命令缓冲区。

#### CPU 软件采样

用 `ti.init(arch=ti.cpu, enable_fallback=False)` 显式选择 CPU。按逻辑索引写入，
或用形状一致的标量或四分量紧密排列的 f32 数组调用 `image.from_ndarray(pixels)`。
采样参数用 `ti.types.texture(rank)`。编译后的 CPU 内核无需图形上下文和 GPU。
硬件能力报告中的 CUDA、Vulkan 路径仍各自要求对应设备。

* 整数 `load`、`store` 和 `fetch` 按各轴 `[0, extent)` 范围内的 i32 索引
  直接访问，不应用过滤或寻址模式。CPU 越界读取返回四个零，越界写入忽略。
  有效的标量读取返回 (r,0,0,1)，RGBA 保留所有通道。
* `sample_lod(uv, 0.0)` 使用归一化 f32 坐标。单轴长度为 N 时，线性过滤取
  `u*N - 0.5` 两侧的纹素，二维合并四点，三维合并八点。最近点取
  `floor(u*N)`。默认线性过滤、周期寻址。可传入
  `sampler=ti.hardware.sampling.SamplerConfig(address_mode_u="clamp_to_edge")`
  钳制第一轴。最近点要求 `min_filter` 与 `mag_filter` 同为 `"nearest"`。
  各轴独立选择周期或边缘钳制。对于单级 CPU 纹理，
   `fetch` 和 `sample_lod` 请求非零层返回零。
* 对 (3,4,5) 场 `100*x+10*y+z`，在 (-1/8,3/8,1/2) 处周期线性结果为
  187，钳制 x 后为 12，周期最近点为 212。过滤结果需考虑 f32 舍入误差，
  按整数索引读回已写入的 f32 值可精确比对。

运行 `python -m taichi_forge.examples.graph.texture_feedback --arch cpu --archive volume.tcm`。
在仅装配套 Runtime 的环境执行
`python tests/python/aot/graphics/rw_texture_update_probe.py cpu volume.tcm`。
CPU Graph 按序提交内核，独立执行计划使用 `cpu_batch`，每个实例单独保留纹理内容直至释放。

#### 在 CPU、CUDA 或 Vulkan 上生成高度图

CPU 的多级纹理支持二维 `r32f` 采样。含第 0 层在内，可分配 2 到
`max(shape).bit_length()` 层。第 L 层各轴大小为 `max(1, n >> L)`。
`image.from_ndarray(p, mip_level=L)` 只替换指定层。传入按逻辑坐标排列的
标量 f32 ndarray，形状须为 `image.mip_shape(L)`。CPU 的 `rw_texture` 仍限单级。

* `fetch(xy, L)` 按运行时 i32 层号和整数坐标精确取值。CPU 上层号或坐标越界、
  指定层未上传时返回四个零。有效的零高度返回 (0,0,0,1)。
* 对多级纹理，`sample_lod(uv, lod)` 把有限 LOD 钳制到 [0, 层数 − 1]。
  默认就近选层，半整数向上取整。`SamplerConfig(mip_filter="linear")`
  按小数部分在相邻层间插值。各层按自身尺寸做空间过滤和寻址。
  非有限 LOD 或参与插值的层缺失时返回四个零。CPU 不支持 LOD 偏移、
  自定义 LOD 范围或各向异性过滤。

运行 `python -m taichi_forge.examples.graph.texture_mip_generation --arch cpu --filtered --archive edge.tcm`。
5×3 底图仅最后一列为 9，逐层得到 (0,3) 和 1.5。在 (0.75,0.5) 处，LOD 1.25
对 3 和 1.5 插值得到 2.625。同一绑定把最后一列改为 −9 后得到 −2.625。
仅安装 Runtime 时可运行
`python tests/python/aot/graphics/aot_mip_generation_probe.py cpu edge.tcm`。

受管二维 `r32f` 纹理只需一份完整的第 0 层标量 f32 ndarray。三个后端都按
`pixels[x, y]` 读取逻辑坐标，其他层无需占位数据。

```python
image = ti.Texture(ti.Format.r32f, (8, 4), mip_levels=4)
base = ti.ndarray(ti.f32, image.shape)
base.fill(3.0)
image.generate_mips(base)

builder = ti.graph.GraphBuilder()
target = ti.graph.Arg(ti.graph.ArgKind.TEXTURE, "image", ndim=2)
pixels = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "base", ti.f32, ndim=2)
builder.generate_mips(target, pixels, shape=image.shape, mip_levels=image.mip_levels)
# 后续 dispatch 可在 target 上读取任意已分配层。
```

上面两种调用相互独立。Graph 可直接绑定新建纹理和 `base`，也可在图内用私有数组生成底图。
设备内核在私有数组中按 f32 逐级计算，再按序写入原纹理。Vulkan 在设备上转为 x 最快的
纹素排列。原有 `from_ndarray` 仍按原始内存顺序搬运。

每轴缩到 `max(1, n // 2)`。相邻两点一组，奇数轴的**最后三点**合为一组。
例如长度 5 分为 (0, 1) 和 (2, 3, 4)，长度 1 只取自身。对横纵两组构成的矩形取算术平均。
逐级应用此规则，因此奇数尺寸的末级值可能与整张底图的均值不同。生成到实际分配的最后一级为止，
不受采样器过滤设置影响。

如需保留第 0、1 层，只重建第 2 层及之后的内容，省略像素缓冲并调用
`image.generate_mips(source_level=1)` 或
`builder.generate_mips(target, shape=image.shape, mip_levels=4, source_level=1)`。
普通调用或 JIT 绑定前需要完整上传源层及所有更细层，源层后须有已分配的粗层。
Vulkan 也可以先绘制到已初始化的源层，再在同图中生成。单独上传或绘制不会触发生成。

AOT 导出提供 `source_bindings={"image": image}`。传入底图时，生成内核和 `image/upload_mips`
在每次提交的主体中执行。读取已有源层时要求图像已初始化，例如用 `resource_bindings` 一次性
提供各层初值，之后只更新更粗层。运行
`python -m taichi_forge.examples.graph.texture_mip_generation --arch cuda --archive heights.tcm`
或选择 `--arch cpu` 或 `--arch vulkan`。底图左右为 1 和 5 时，2×1 层为 (1, 5)，1×1 层为 3。
同绑定把右半改为 9 后，结果变为 (1, 9) 和 5。

#### 查询高度范围

两种 `generate_mips` 入口都能单独选用 `reduction="min"` 或 `"max"`，沿用上述分组。
省略时仍取 `"mean"`。以形状为 (11, 5) 的标量 f32 ndarray `base` 为例，分别生成两张纹理。

```python
lower, upper = (ti.Texture(ti.Format.r32f, (11, 5), mip_levels=4) for _ in range(2))
lower.generate_mips(base, reduction="min")
upper.generate_mips(base, reduction="max")

@ti.kernel
def check(lo: ti.types.texture(2), hi: ti.types.texture(2)) -> ti.i32:
    a, b, valid = ti.algorithms.height_bounds(
        lo, hi, ti.Vector([11, 5]), 4, ti.Vector([9, 3]), ti.Vector([11, 5]), 2
    )
    return ti.cast(valid and b <= 6.0, ti.i32)
```

图内用 `builder.generate_height_bounds(lo, hi, pixels, shape=(11, 5), mip_levels=4)`
从同一底图生成两条链，随后直接调度消费内核。配对入口要求两个不同的 TEXTURE 符号，
绑定和导出时拒绝别名。符号名为 lo、hi 时，导出指定
`source_bindings={"lo": lower, "hi": upper}`。独立 Runtime 自有两张图像，首次及此后每次
提交都写入两条链，无需提供占位图。也可按上节要求初始化两张图后，省略 pixels 并传
`source_level=1`，从各自第 1 层刷新更粗层。调用方要保证该层仍包围细层数据，生成过程
无法核实这一前提。

传入真实底图形状和分配层数。矩形坐标为 i32，含起点、不含终点。设备函数用整数坐标
逐格精确读取所有相交单元。长度为 n 的轴在第 L 层有 `m = max(1, n >> L)` 格，底图像素
i 映射到 `min(i >> L, m - 1)`。第 j 格从 `j << L` 起，止于 `(j + 1) << L` 之前，
末格延伸至 n。查询范围向外取整至这些边界，工作量随覆盖格数增长。

极值按位序选取有限 f32 原值，−0 排在 +0 之前。遇到 NaN 或无穷值，受影响的粗层下界
记为 −∞，上界记为 +∞，原底图保持不变。缺测、上下界颠倒、空矩形、越界或层号无效时
返回 (−∞, +∞, 0)。只有有效区间才能据以排除。调用方负责正确传入上下界顺序及几何参数。
适用于 CPU、CUDA 和 Vulkan 受管二维 r32f 图像。CPU 执行计划中的
`image/refresh_mip` 要求事先完整初始化。CPU 查询发现缺层时按未知处理。

运行 `python -m taichi_forge.examples.graph.height_bounds --arch cpu --archive bounds.tcm`，
仅用 Runtime 重放可执行 `python tests/python/aot/graphics/aot_height_bounds_probe.py cpu bounds.tcm`。
CUDA 和 Vulkan 需按目标分别导出。除 (0,0) 为 −3、(10,4) 为 9 外，底图全为 2。上例右侧查询在第 2 层实际
覆盖 [4,11) × [0,5)，区间为 [2,9]。将角点改为 −5 后区间变为 [−5,2]，此时可排除
高于 6 的情况。角点改为 NaN 后区间未知，恢复为 9 后同一绑定再次得到 [2,9]。
跨格矩形 [3,5) × [1,2) 在第 2 层会同时读两格，在第 1 层只覆盖
[2,6) × [0,2)，两次都得到 [2,2]。

#### 在两个内核之间更新一个 mip

先一次性初始化**所有层级**。在生成像素的 dispatch 和采样 dispatch 之间，向同一张图加入设备拷贝。
下面以 16×8 的 r32f 纹理为例，更新第 1 层中从 (2, 1) 开始的 3×2 区域。

```python
update = ti.hardware.image.CudaBufferToImageRecording(
    source="pixels", destination="image", mip_level=1, offset=(2, 1), extent=(3, 2)
)
builder.append_native(update, admission="auto")
```

CUDA 使用形状为 `(3, 2)` 的紧密 ndarray。上游写 `pixels[x, y]`，下游用
`image.fetch(ti.Vector([x + 2, y + 1]), 1)` 精确读取。偏移和尺寸均以目标层的纹素为单位。
省略偏移和尺寸时覆盖整级，只指定偏移时覆盖从该点到层末的矩形。源尺寸须与矩形完全匹配。
默认格式为 `ti.Format.r32f`。紧密 RGBA8 需指定 `fmt=ti.Format.rgba8`，每个元素是四通道 u8 向量。
普通上传继续用 `Texture.from_ndarray`。

Vulkan 使用相同绑定名，改用 `VulkanBufferToImageRecording`，传入
`image_region=ti.hardware.image.VulkanImageRegion(mip_level=1, offset=(2, 1), extent=(3, 2))`。
原始搬运要求 x 最快，本例用形状 `(2, 3)` 的紧密数组并写 `pixels[y, x]`。
Vulkan 在两个 dispatch 之间按序录制传输。CUDA 在流捕获中固定拷贝两端。
原位换值可复用原绑定，换源或纹理需要重新绑定，换区域需要新的录制。两端都不做隐式转置或类型转换。
CUDA 普通图可在重新绑定时捕获新端点。若选择了复用同一可执行图的不可变绑定帧，
拷贝两端须保持固定，换端点时应使用独立执行实例。

导出 AOT 时通过 `source_bindings={"image": image}` 提供纹理，使用
`resource_bindings={image: {f"pixels_{i}": f"seed{i}" for i in range(image.mip_levels)}}`
指定各级初值。独立 Runtime 用 `image/upload_mips` 一次性初始化自有图像。重放主体在 CUDA
使用 `image/update_region`，在 Vulkan 使用 `image/buffer_to_image`。局部更新和单级覆盖都不能初始化整链。
CUDA 在这里使用 Runtime 自有的采样图像，导入的纹理仍可用于采样。
运行 `python -m taichi_forge.examples.graph.texture_mip_update` 查看 CUDA 示例。

支持此能力的 Vulkan runtime 中，默认完整 recipe provider 还提供 flat buffer/image Graph 的
immutable secondary-command frame。sampled/storage image 复用 Program owner；`Graph.bind()`
发布时准备参数、descriptor 和命令。录制包含闭合的 image layout 周期；上传、普通 kernel 或
graphics 改变布局后，下次执行补必要入口转换，布局未变时不扫描 image binding 或重新上传参数。
graphics 输出可直接进入已录制的 compute 消费者，无需 host readback；既有 graphics/compute
queue bridge 保留，并不把 draw 合入同一 secondary command。二维纹理组合包括整链采样和固定 storage mip view，
同一 task 内同一 image 的 sampled/storage 双重别名、SNode 和 texture AOT 不属于
此路线。ordinary Vulkan Graph 行为不变；选择此完整 recipe 用 retained command/descriptor 和
device barrier 换取较低 host 准备成本，不保证 device 加速。

### `ti.TextureCollection`：设备索引的采样纹理集合

集合绑定一组固定、非空的受管采样纹理。CUDA 支持二维成员，Vulkan 需要设备支持
sampled-image nonuniform indexing。

```python
table = ti.TextureCollection((albedo_a, albedo_b, albedo_c))

@ti.kernel
def lookup(textures: ti.types.texture_collection(ndim=2, capacity=3),
           indices: ti.types.ndarray(dtype=ti.i32, ndim=1),
           result: ti.types.ndarray(dtype=ti.f32, ndim=1)):
    for i in result:
        result[i] = textures[indices[i]].sample_lod(ti.Vector([0.5, 0.5]), 0.0).x

lookup(table, indices, result)
```

使用满足 `0 <= index < capacity` 的 i32 或 u32 编号。同一次调度中不同线程可选不同成员。
CUDA 对越界编号直接返回零向量，不读取表项。Vulkan 要求调用方保证编号有效。
集合只读，成员须来自同一运行时、仍存活、维数一致，并使用浮点或归一化采样格式。
`fetch`、`sample_lod` 和二维 `sample_grad` 均使用所选成员的尺寸、层数和采样器。
CUDA 首次采样前须上传所有成员的全部层级。

容量是内核专门化参数，取正的 32 位有符号整数。Vulkan 还受设备采样器及图像描述符总数约束。
CUDA 每个槽位需要 32 字节设备内存，实际容量受可用内存限制。
运行 `python -m taichi_forge.examples.graph.texture_collection` 体验 CUDA 示例，
加 `--vulkan` 可在 Vulkan 上运行。上游内核产生交替编号，同图更新一张纹理的单个纹素后，
下游内核在相同 UV 处读取并混合两张图。

Graph 参数使用 `ti.graph.Arg(ti.graph.ArgKind.TEXTURE_COLLECTION, "textures", ndim=2, capacity=3)`。
原位上传保留集合；成员替换需创建新集合并显式 `bindings.update(textures=new_table)`。
`snapshot_id` 是进程内资源实例身份，不是可移植 recipe 或执行方案身份。runtime reset 后不得复用。
此能力支持 Vulkan JIT，以及通过受管 `image/collection` 资源显式绑定的 AOT kernel；
后者需要目标能力声明及 GFX metadata v5，见 [AOT SDK](aot_sdk.zh.md)。普通及已选 Vulkan
整图固定绑定 recipe 可自动重建集合，显式指定成员像素输入或公共资源。CUDA 支持绑定 JIT
重放，独立 Runtime 根据执行计划的 `image/collection` 绑定顺序重建设备表，归档不保存进程句柄。

重复完整图还可使用支持集合的 Vulkan immutable binding-frame recipe。经完整 Graph 搜索选择并物化后，
`graph.bind(...)` 保留 descriptor table 和成员租约，未改变的 frame 复用 secondary commands。
ordinary Graph 保留保守资源路径；仅使用稳定 `GraphBindingSet` 不代表已经选择该物理 recipe，
应以物化报告确认实际执行方式。

### `ti.hardware.image.VulkanSpdPlan`：显式 single-pass downsampling

```python
source = raster.color_texture  # 或受管 RGBA32F 二维 Texture；R32F source 要用 R32F output
levels = min(source.shape).bit_length() - 1
output = ti.Texture(ti.Format.rgba32f, tuple(n // 2 for n in source.shape),
                    mip_levels=levels)
with ti.hardware.image.VulkanSpdPlan(
    source, output, reduction="mean",
    source_path="/path/to/FidelityFX-SPD/ffx-spd",
    compiler_path="/path/to/glslangValidator",
) as plan:
    plan.run()  # 异步，无 readback，不复制 source 基础层
    # builder.append_native(plan.record(source="color", output="pyramid"))
```

应用显式安装 [standalone SPD v2.0](https://github.com/GPUOpen-Effects/FidelityFX-SPD/tree/v2.0)
和 glslangValidator。Forge 只提供 callback、冷 JIT 与 native adapter，不打包 vendor SDK/runtime
或编译器。statistics 保存实际 source/compiler/shader hash；被动能力报告与 replay 不查找或编译依赖。

支持二维 R32F、RGBA8 UNORM、RGBA32F 输入。独立的输出纹理使用通道数相同的 R32F 或 RGBA32F。
默认 `boundary="crop"` 要求两条边都在 2..4096 之间，每级除二向下取整，裁去奇数末行或末列。
最多生成 `floor(log2(min(width,height)))` 级。`mean`、`min`、`max` 对有限输入按分量执行 FP32 归约。

需要保守极值时，给 `min` 或 `max` 指定 `boundary="clamp"`。每级逻辑宽高除二向上取整，可一直归约至
1×1。输入的每条边可以是 1..4096，至少一条边须大于 1。以下示例为 R32F 深度分配完整输出链。

```python
SPD = ti.hardware.image.VulkanSpdPlan
size, levels = SPD.output_layout(source.shape, boundary="clamp")
output = ti.Texture(ti.Format.r32f, size, mip_levels=levels)
with SPD(source, output, reduction="max", boundary="clamp",
         source_path=spd_dir, compiler_path=glslang) as plan:
    plan.run()
    logical_sizes = plan.level_shapes  # 各输出 LOD 的逻辑宽高
```

着色器直接读取原图，用边缘值填充宽高为二次幂的输出纹理。后续计算按每级逻辑矩形寻址。
例如 2049×1537 输入的第一级逻辑宽高为 1025×769，物理 mip 为 2048×1024。显存预算应计入这部分填充。

消费者需注意独立输出的 LOD 映射：`output` 的第 `k` 级对应原图的第 `k + 1` 级。
需要原图第零级时另外绑定 `source`；该 plan 不会直接写入原 Texture 的一段 mip 子资源。
复用 plan 要求 source/output 对象不变，允许原位更新内容；替换任一 Texture 需要重新创建
plan 和 Graph 绑定，不能只修改现有 recording 的同名参数。

color mip 应由应用提供线性光空间数值并确定 alpha 约定，RGBA8 UNORM 不意味着自动解码 sRGB。
显存比较要包含输出 Texture：RGBA8 输入生成 RGBA32F 输出，不能套用同格式 mip 链的显存比例。
多 pass 对照必须具有相同格式、层数、边界和 alpha 语义，并计入真实 mip 消费者。
深度/Hi-Z 流程另行确定 forward/reverse-Z 与保守 min/max 约定；`reduction="mean"`
不是通用的深度金字塔策略。

一次 dispatch 写入全部分配的 output levels。四字节 counter 仅创建时设备清零、执行后由 shader
复位；依赖与 image layout transition 仍为 device command。workspace 报告不含调用方 Texture、driver
对象或对齐字节。close 禁止新的 plan 调用，排队命令继续保留资源，调用方输出 Texture 仍可使用。

`record()` 是可 auto admission 的固定绑定 root native node；whole-Graph binding-frame recipe 可将
它与合格 kernel 一起内联录制，并在 bind 边界闭合 image layout cycle。普通 root 执行仍可用，但分段
native 路径与整图重放的提交边界不同。固定图像的 SPD Graph 可以导出，由独立或借用的 Vulkan AOT runtime
重放。包内保存着色器和边界约定，部署时无需生产端的着色器编译器或 SPD 头文件。

### `ti.hardware.graphics.VulkanGraphicsPipeline`（0.6.3）

这是 renderer-neutral 的底层 Vulkan 光栅接口。调用方提供 SPIR-V shader binary、精确
vertex layout、runtime-owned `ti.ndarray` vertex/index buffer，以及 runtime-owned
`ti.Texture` color/depth attachment：

```python
with ti.hardware.graphics.VulkanGraphicsPipeline(
    vertex_spirv,
    fragment_spirv,
    vertex_bindings=(ti.hardware.graphics.VertexBinding(0, 20),),
    vertex_attributes=(
        ti.hardware.graphics.VertexAttribute(0, 0, ti.Format.rg32f, 0),
        ti.hardware.graphics.VertexAttribute(1, 0, ti.Format.rgb32f, 8),
    ),
) as pipeline:
    pipeline.draw(
        color_target,
        {0: vertices},
        draw=ti.hardware.graphics.Draw(3),
    )
```

`record()` 生成可自动加入 root Graph 的 backend-command node；vertex/index buffer 是
精确 READ effect，attachment 是 WRITE effect。产生几何的 kernel、graphics submission
和后续读取 kernel 之间由 runtime 排序，不隐式等待 host。接口只公开 pipeline state 与
draw recording，不拥有 camera、material、light、scene、mesh、shader compiler、
presentation 或 renderer policy。它只支持 Vulkan、不能在 `@ti.kernel` 内调用，以预编译
SPIR-V 避免新增 shader-toolchain 依赖，也不增加官方 wheel 变体。driver 持有的 pipeline
与 shader-module 内存按 opaque memory 报告，不做虚假估算。

固定 storage-buffer 描述符数组使用 `ShaderBufferArrayBinding`，单数组容量取设备的
`bindless_buffer_capabilities()["max_fixed_count"]`；0.7.0 移除原有 64 元素 provider 上限。
该值不保证多个数组合并后仍可容纳：准备阶段检查跨 shader 的共享 binding 类型/数量一致性，
以及普通和 update-after-bind set 的 storage 描述符合计。pass 至少包含一个 draw，
不再设置固定软件 draw 数量上限；各条命令仍保留设备及整数范围检查。
AOT 光栅描述符数组使用 `pass_direct` v3，见 [SDK 合同](aot_sdk.zh.md)。

AOT 直接 mesh/task 导出使用 graphics `pipeline` v2 与 `pass_direct` v4，复用
同一准备和录制核心，覆盖普通/已选整图 graphics-queue Graph。传统 `IndirectDraw`
使用 `pass_indirect` v1 导出，支持混合 direct/indirect pass 和有限 command/count
view；mesh indirect 与分段/fork-join 保持原边界。绑定方式与设备资格见
[SDK 合同](aot_sdk.zh.md)。

设备支持 indirect count 时，`IndirectDraw(..., count_offset=0)` 的 count buffer 可直接绑定
`ti.DeviceExtent` 的 `extent.state`。Vulkan 读取首个非负 32 位计数，并保留第二个字的粘性溢出标记。
命令记录使用 `u32`。即时执行与 AOT 重放都受声明的最大 draw 数限制。

vertex/fragment storage 写入要求对应 Vulkan 设备特性，Forge 在设备支持时启用，
未启用时在准备阶段拒绝可写 shader 接口。JIT/AOT 共用 pass 边界依赖，涵盖周围
compute 对 shader buffer、vertex/index 输入的访问。存在 buffer 读写依赖的 draw
应放在不同 pass：边界依赖不会建立单个 pass 内 draw 之间的依赖。图形 shader
本身不参与 AD，下游数值 kernel 梯度继续使用显式绑定。

shader 输入也接受 `graphics.SpirvShader(code, stage, entry_point="main",
build=graphics.ShaderBuildInfo(...))`。光栅接口要求匹配 vertex/fragment/task/mesh stage
的 `main` 入口。`SpirvShader.from_file(path, stage=...)` 只读取预编译产物，不调用编译器。
可选来源字段包括 target、compiler/version、有序编译选项和源文件 SHA256；未知字段保持 `None`。
`pipeline.shader_artifacts()` 返回独立的来源事实。相同字节和 pipeline 状态不会因来源标签、
文件路径或资源分配变化而改变执行身份。

需要固定变体时显式调用 `variant = shader.specialize({0: 32, 1: True})`，键是 shader
标量的 `SpecId`。值接受 Python bool、int、有限 float；实际类型和位宽取自 shader 声明。
未知 ID、类型不符或越界值明确报错。内置 SPIRV-Tools 将传入值和其余默认值冻结到新的
不可变 shader 中，折叠已支持的常量表达式，并按 Vulkan 1.3 验证输入和结果；不需要 GPU
或外部 shader 编译器。请保留原始 shader 来生成其他变体：结果中已冻结的 ID 不再可调。
原有编译来源保留，`to_dict()` 另记录直接源字节哈希和传入值。

将结果交给现有管线构造器即可。reflection、线程尺寸检查、执行身份和 AOT 都消费有效
字节，包含特化后的 descriptor 数组长度。AOT 直接装载这些字节，不重复特化，也不携带
另一份数值覆盖。普通创建和重放不会自动调用此变换；逐帧动态数据仍使用 buffer/descriptor。
设备 feature/资源限制另行检查；特化不证明 shader 访问安全或两个变体图像等价。

`graphics.VulkanMeshPipeline(mesh_spirv, fragment_spirv, task_spirv=None, ...)`
使用可选的 `VK_EXT_mesh_shader`，Vulkan 1.3 core 本身不保证此能力。选择路线前查询
`graphics.mesh_shader_capabilities()`。`max_mesh_group_size_x/y/z` 和
`max_task_group_size_x/y/z` 是每组线程尺寸；`max_*_group_count_x/y/z` 是绘制的组数
（`MeshDraw`），两者不同。管线创建时对已知的线程尺寸、线程总数、声明的 mesh 顶点/图元
数量进行设备限制检查，JIT 和 AOT 重建共用此路径。WorkgroupSize 常量优先于
LocalSize/LocalSizeId；检查覆盖可直接确定的 32 位常量和特化默认值。无法求值的常量
表达式、共享/payload/输出内存总量及动态访问仍需 shader 验证。本次准入不改写 shader，
不增加 draw/replay 检查，不要求 Vulkan 1.3 之后的 core 功能；mesh/task feature 仍须单独满足。

源码仓库提供可选工具 `scripts/compile_hardware_shader.py`，例如：

```text
python scripts/compile_hardware_shader.py --kind spirv --compiler /path/to/glslc --source shader.frag --output shader.spv --target vulkan1.2 --stage fragment --option=-O
```

工具输出二进制和 `.json` 编译记录。应用自己的 OptiX 源码可用 `--kind optix-ptx`、显式
`--compiler /path/to/nvcc --target compute_75 --include /path/to/OptiX/include`，不传 `--stage`；
必要时用 `--option=--compiler-bindir=/path/to/compiler` 选择 CUDA 支持的 host compiler。
编译器及 SDK 均由应用提供，不进入 runtime wheel。编译成功、头部检查和 descriptor reflection
不证明 shader 正确性、访问范围或驱动兼容性；这些合同仍由调用者负责。记录不哈希 include
依赖，因此不是 build cache。

调用方 SPIR-V 需要采样图像时，在 pipeline 中声明
`shader_image_bindings=(ti.hardware.graphics.ShaderImageBinding(set_index=0, binding=0),)`，
再通过 pass draw 绑定相应的 scalar **combined image sampler**：

```python
draw = pipeline.pass_draw(
    ti.hardware.graphics.Draw(3), vertex_buffers={0: "vertices"},
    shader_images={(0, 0): "source"},
)
recording = pipeline.record_pass((draw,), color="target")
builder = ti.graph.GraphBuilder()
builder.append_native(recording, admission="auto")
graph = builder.compile()
bindings = graph.bind(dict(vertices=vertices, source=source_texture,
                           target=color_target))
graph.run(bindings)
ti.sync()
graph.close()
```

sampler 由 Texture 提供，SPIR-V image 类型和 descriptor 布局须与声明一致；buffer/image 不能占用
同一 set/binding。source 是受管浮点/归一化或深度 Texture，不能与本 pass attachment 别名。
深度图可以在写入 pass 结束后供后续 pass 采样；本接口不包括 storage-image 写入或 graphics descriptor array。
kernel 生产纹理、draw 消费、后续 kernel 消费可按设备依赖顺序执行，无 host readback。

`Graph.bind()` 一次准备 layout/range/descriptor 元数据，数据原位变化继续复用；资源替换需显式更新绑定。
准备阶段拒绝缺失/多余的 descriptor set 或绑定、类型/数组数量不匹配，以及越界或违反设备 usage、
对齐和 range 限值的 buffer。顶点/索引 draw 范围按声明的逻辑视图校验，不把分配器填充当作可访问容量，
也不读回索引值。
pipeline/runtime 生命周期仍受约束。执行是 native **rerecord** action，不承诺 immutable draw-command replay，
既有 graphics/compute queue bridge 保留。准备好的 host packet 不会让已关闭 pipeline 继续可执行，
也不会把 GPU pipeline 生命周期延长到 `ti.reset()` 之后。

#### graphics shader 中的加速结构

在支持 ray query 的 Vulkan 设备上，调用方 shader 可以读取与 compute query 相同的受管
`ti.hardware.ray.InstanceTLAS`。创建 pipeline 时声明
`shader_acceleration_structure_bindings=(graphics.ShaderAccelerationStructureBinding(0, 2),)`，
再在 `pipeline.pass_draw()` 中设置 `shader_acceleration_structures={(0, 2): "scene"}`，
和图像、buffer 一起传入 `scene=tlas` 绑定。SPIR-V 必须在该 set/binding 声明 scalar AS descriptor；
AS、buffer、image 的位置不能重叠。不接受 raw handle、BLAS 或 AS descriptor array。

重复直接执行使用 `recording.prepare_graph_execute(bindings)`；也可把 recording 加入 Graph 后固定绑定。
设备 refit 不改变绑定；替换 TLAS 使用 `bound.update(scene=replacement)`。既有有序 refit 命令仍保留其执行边界，
只有支持相应组合的完整 recipe 才能改变它。关闭 TLAS 会使相关 prepared draw 和录制 Graph 失效；
已提交命令保留原生资源直到完成。graphics 绑定本身不需要额外 rays/hits 中间缓冲，shader 和阴影策略仍归应用所有。
该功能复用 Vulkan runtime，不需要安装外部光追库。

#### 深度状态与多颜色附件

构造 pipeline 可设置 `depth_test`、`depth_write`、`depth_compare`、`depth_bias_constant`
和 `depth_bias_slope`。比较可选 `never`、`less`、`equal`、`less_equal`、`greater`、
`not_equal`、`greater_equal`、`always`；原默认仍是 `greater_equal`、零 bias、reverse-Z
清除值 `0.0`。常规深度可用 `depth_compare="less"`，同时在 `record_pass(...)` 设置
`clear_depth=1.0`。比较、清除、投影与写入策略须一致；等深面不承诺与软件渲染器选择同一 primitive。
bias 是固定 pipeline state，暂不开放 bias clamp。

多颜色附件按连续 fragment output location（从零开始）排列，数量和数值类型必须对应：

```python
gfx = ti.hardware.graphics
# pipeline 的 fragment shader 在 location 0 写 vec4，在 location 1 写 uint。
recording = pipeline.record_pass(
    (pipeline.pass_draw(gfx.Draw(3), vertex_buffers={0: "vertices"}),),
    colors=(
        gfx.ColorAttachment("hdr", clear_value=(0.0, 0.0, 0.0, 1.0)),
        gfx.ColorAttachment("object_id", clear_value=(0xFFFFFFFF, 0, 0, 0)),
    ),
    depth="depth", clear_depth=0.0,
)
# 绑定同尺寸的 RGBA32F hdr、R32U object_id 和 D32F depth Texture。
```

`colors=` 替代旧单 `color=` 及其 clear 参数。每个 `ColorAttachment` 可设置
`load_op="clear"|"load"`、`store_op="store"` 和四分量 `clear_value`。整数格式必须使用
格式范围内的整数，不经过 float 转换；即使单通道附件也提供四分量 clear tuple。
pipeline 的 `color_targets=(ColorTarget(...), ...)` 可分别设置 `blending`、`write_mask`
（RGBA 对应位 1/2/4/8，默认 15）。默认不混合、写所有通道；整数混合被拒绝，不同附件状态要求
设备支持 independent blend。旧 `blending=` 与 `color_targets=` 不要同时使用。

RGB 和 alpha 混合公式分别由 `src_color_factor`、`dst_color_factor`、`color_op`，以及
`src_alpha_factor`、`dst_alpha_factor`、`alpha_op` 设置。因子为 `zero`、`one`、`src_color`、
`dst_color`、`src_alpha`、`dst_alpha` 及后四者的 `one_minus_...`；运算为 `add`、`subtract`、
`reverse_subtract`、`min`、`max`。`min/max` 忽略因子；未开放 blend constant 或 dual-source blending。
旧默认对 RGB 和 alpha 都是 `src_alpha` / `one_minus_src_alpha` + `add`，不会自动改为预乘公式。

```python
# 预乘 alpha：应用的 fragment 输出必须已经预乘 RGB。
premultiplied = gfx.ColorTarget(
    blending=True, src_color_factor="one", dst_color_factor="one_minus_src_alpha",
    src_alpha_factor="one", dst_alpha_factor="one_minus_src_alpha",
)
# 独立累积附件可用 one/one；整数 ID 附件仍必须禁用混合。
```

向受管二维彩色纹理的某一层绘制前，先用 `image.from_ndarray(pixels, mip_level=i)`
完整上传**每一层**。多级纹理必须显式选层，包括选择第 0 层。省略层号时仍要求单级纹理。

```python
pipeline.draw(image, buffers, draw=gfx.Draw(3), mip_level=1)
overlay = pipeline.record_pass(
    (draw,), colors=(gfx.ColorAttachment("image", mip_level=1, load_op="load"),)
)
```

`pipeline.record(..., mip_level=1)` 也可在录制时指定层号。清除、加载、存储和视口只作用于
所选层，其他层保持不变，后续内核可直接读取同一纹理的各层。各附件必须是互不相同、具备
attachment usage 的存活二维单采样纹理。多个彩色附件可分别选层，所选层的**实际尺寸**必须一致。
深度附件须为同尺寸的单级 `depth32f`。依赖与排他借用仍以整张纹理为单位。

运行 `python -m taichi_forge.examples.graph.graphics_mip --archive preview.tcm` 可在
16×8 纹理上绘制 8×4 预览。示例的 AOT 计划为 `image/upload_mips` 逐层绑定初始化输入
（`pixels_0`、`pixels_1`、`pixels_2`），请使用支持新选层字段的配套 Runtime。
默认执行和显式 graphics 执行域均可使用该计划的实例私有纹理。

准备阶段检查实际图像和视图，以及设备的 framebuffer 和 viewport 限值。
每个 pass 中每种格式的能力只查询一次，混合校验复用结果。不开放采样输入与附件别名、
MSAA resolve、稀疏 output location 和数组层附件视图。准备阶段检查限值，不逐 draw 重验。
多附件 prepared 调用返回按 location 排列的 Texture tuple；旧单附件调用仍返回单 Texture。
后续 kernel 可用 `Texture.fetch` 消费浮点目标，用匹配格式的 `rw_texture.load` 读取整数 ID
（如 `fmt=ti.Format.r32u`），无需 readback 或 ID 打包。比较多 pass 时计入所有附件显存及完整
生产/draw/消费成本；MRT 不会自动改写普通 draw。

#### 阴影深度通路（Vulkan）

`record_pass(colors=(), depth="shadow", ...)` 明确创建无颜色附件的 pass；必须提供深度绑定。
pipeline 的 fragment SPIR-V 不得声明颜色输出（可以提供空 `main` 的 fragment shader），并显式开启
`depth_test=True, depth_write=True`。沿用相同 prepared/Graph 入口，不创建颜色占位图。

```python
shadow = ti.Texture(
    ti.Format.depth32f, (width, height),
    sampler=ti.hardware.sampling.SamplerConfig(
        compare_op="less_equal", min_filter="linear", mag_filter="linear",
        address_mode_u="clamp_to_edge", address_mode_v="clamp_to_edge",
    ),
)
write_shadow = depth_pipeline.record_pass(
    (depth_pipeline.pass_draw(gfx.Draw(vertex_count), vertex_buffers={0: "vertices"}),),
    colors=(), depth="shadow", clear_depth=1.0,
)
# depth_pipeline 在创建时使用 depth_compare="less"；Graph 中先 append_native(write_shadow)，
# 再追加读取 shadow 的 graphics pass 或 kernel。无需中间 ti.sync()。

@ti.kernel
def read_shadow(image: ti.types.texture(2), out: ti.types.ndarray()):
    out[0] = image.sample_compare(ti.Vector([0.5, 0.5]), 0.7)
```

`sample_compare(uv, reference)` 返回单个 f32；先按 `compare_op` 比较 **reference 与存储深度**，
再过滤比较结果。它使用显式 LOD 0，sampler LOD 配置仍生效；linear 过滤提供硬件比较过滤，
不是“先平均深度再比较”。当前仅支持单个二维 Vulkan `depth32f` Texture，不支持 CUDA 或 texture collection。
精确读原始深度可用 `fetch(...).x`；比较 sampler 不得用于 `sample_lod/sample_grad`。

graphics 消费端使用匹配的 SPIR-V shadow sampler（例如 GLSL `sampler2DShadow`），通过既有
`ShaderImageBinding` 绑定同一 Texture。普通深度采样则用 `compare_op=None` 与普通 sampler。
采样比较与光栅 `depth_compare` 独立配置；投影、reverse-Z、receiver bias、阴影图边界与透明裁剪规则由应用决定。
不要假设 clamp-to-edge 会自动把投影范围外的点判为受光。

无颜色附件的 prepared 调用返回 depth Texture。固定绑定可重复执行，数据原位更新不重新准备；
替换纹理需更新绑定。不同 pass 可先写后读，同一个 pass 仍禁止附件与采样输入别名。
Forge 保留设备侧布局转换和生命周期约束，不承诺将多个 graphics pass 合成一次提交。

### `ti.hardware.raster.RasterPass`（0.6.3）

现有 GGUI renderer 之上的兼容与资格验证 adapter：

```python
with ti.hardware.raster.RasterPass((1280, 720)) as raster:
    raster.set_camera(camera).ambient_light((0.2, 0.2, 0.2))
    raster.mesh(vertices, indices=indices, normals=normals, two_sided=True)

    recording = raster.record()  # 固定 draw topology 与 resource binding
    recording.execute()          # 无 host readback 的 graphics submission
    color = raster.color_texture # 受管 RGBA8，可直接被 kernel 采样
    depth = raster.depth_texture # 受管 D32F，reverse-Z，清屏值为 0
    rgba = raster.color_numpy()  # 单独、显式的同步 readback

    builder = ti.graph.GraphBuilder()
    builder.append_native(recording, admission="explicit")
    graph = builder.compile()     # 显式分段 root-Graph execution
```

还支持 `mesh_instance()`、`particles()`、`lines()`、`point_light()` 与 `clear()`。
recording 绑定同一 resource object，但 replay 会读取其最新内容。当前只支持 Vulkan，
沿用 GGUI 内建 shader，输出为 Program-owned、单 mip 的二维 RGBA8/D32F Texture。
可用 `color_target=` / `depth_target=` 传入同一 runtime、相同分辨率和格式的存活 Texture。
附件在构造时固定；更换附件需新建 pass，不保留第二套隐藏 framebuffer。

输出 Texture 可提前绑定，执行后内容有效，后续 Graph kernel 或低层 graphics 可直接消费，
不经 readback。`destroy()` 后持有的 Texture 引用仍有效，直到 runtime reset。
depth 为 reverse-Z，清屏值 **0**，不是世界空间距离。Texture 沿用 Vulkan 坐标约定；
显式 `color_numpy()` / `depth_numpy()` 保持原有 width-first host 布局，相对原始 Texture
fetch 翻转 y 轴。每次执行后，两个方法可按任一顺序各调用一次。在下一次执行前
读取的颜色和深度来自同一帧。
不包含 HDR、picking ID 或自动生成 mip。显存报告统计两张图像的逻辑分配字节；GGUI draw
buffer、驱动对齐与 pipeline 字节仍为 unknown。该对象是 Python native executable，不能在
kernel 内调用。显式 root `GraphBuilder.append_native(..., admission="explicit")` 会把它记录为
opaque segmented node，保持顺序与 lifetime，但不会把 GGUI helper dispatch 融入 enclosing
backend Graph。recording 的 effects 已声明 color/depth 写入，但 `admission="auto"`、
structured Graph region 与 AOT 仍拒绝这条分段 GGUI 路径；受管输出不等于 helper dispatch
已支持 backend capture。该 API 不新增依赖或 wheel 变体。

`record()` 在准备阶段分配可复用的 device VBO/index/transform staging 并编译 packing helper。
replay 在设备端读取 field/ndarray 的原位更新，不再让几何数据经 NumPy 往返；缺少 mesh normals
时在设备端沿用等权面法线算法生成。recording 的显存报告另外统计这些准备缓冲。
host NumPy 几何只支持直接执行；用于 Graph 时请先上传到 device storage。
显式 execute 换绑定会新建准备缓冲；反复提交应保留固定绑定的 recording。

### `ti.hardware.ray` BLAS/TLAS 与 batch query（0.6.3）

`ti.hardware.ray.triangle_scene(vertices, indices, backend="auto")` 在当前 Vulkan/CUDA
后端选择已有原生 batch 路线，不切换设备、不回退软件。工厂所有权、自定义 SPIR-V/PTX、SBT、
direct/Graph 执行与完整示例见[原生光栅与射线程序](native_ray_programs.zh.md)。

底层 Vulkan 硬件 Ray Query API 将 fixed-topology triangle BLAS 与 fixed-order
instance TLAS 分离：

```python
with ti.hardware.ray.TriangleBLAS(vertices, indices) as blas:
    instances = (
        ti.hardware.ray.RayInstance(blas, transform=transform_a, mask=0xFF),
        ti.hardware.ray.RayInstance(blas, transform=transform_b, custom_index=1),
    )
    with ti.hardware.ray.InstanceTLAS(instances) as tlas:
        tlas.trace(rays, hits)
        tlas.refit(updated_instances)  # BLAS 数量与顺序不变

        builder = ti.graph.GraphBuilder()
        builder.append_native(tlas.record(ray_count), admission="auto")
        graph = builder.compile()
        graph.run({"rays": rays, "hits": hits})
```

`TriangleBLAS.record_build()`/`record_refit()` 与
`InstanceTLAS.record_build()`/`record_refit()` 都是 `root_ordered` native action。
`RayInstance` 包含一个 BLAS 引用、有限的 row-major 3x4 transform、8-bit mask 和 24-bit
custom index。TLAS build/refit 保持所引用 BLAS 的数量与顺序；BLAS refit 只更新 vertex，
保持 vertex count 与 index topology。batch query 读取 TLAS、写入调用方持有的 hit，且不做
host readback。

`RayInstance(..., sbt_record_offset=0)` 可指定 24-bit hit record 偏移，单位是记录，
不是字节，也不是 custom index。`tlas.sbt_record_offsets` 返回创建时冻结的映射；
host/device refit 都保留它，改变映射需要新建 TLAS。inline/batch query 不读取 SBT，
全零偏移保持原有行为。独立 BLAS/TLAS 创建只要求 acceleration structure 与 buffer
device address；batch/inline query 仍单独要求 ray-query 能力，不因 RT pipeline 可用而自动成立。

固定拓扑但变换由设备产生时，使用 `tlas.refit_transforms(transforms)` 或
`tlas.record_refit_transforms()`：

```python
# transforms: compact f32 scalar (N,3,4)/(N,12)，或 AOS matrix-3x4 (N,)。
builder = ti.graph.GraphBuilder()
builder.append_native(tlas.record_refit_transforms(), admission="auto")
builder.append_native(tlas.record_typed(ray_count), admission="auto")
graph = builder.compile()
bindings = graph.bind(dict(transforms=transforms, rays=rays,
                           hits=hits, hit_indices=hit_indices))
graph.run(bindings)
```

producer 应保证 row-major 变换为有限值且上部 3×3 可逆；Forge 不回读验证这些数值。
支持 ndarray 和 compact dense field/view，count/layout 改变需要重新绑定。
GPU 原位更新已有 instance buffer 的 transform，再 refit TLAS；mask、custom index、
BLAS 顺序与拓扑不变，修改这些元数据仍用 host `RayInstance` 路线。
该 recording 复用已有 instance/scratch 分配，增加一次 packing dispatch，采用 runtime-ordered
native 重录，不是 immutable Graph replay。保持 TLAS 和输入 owner 存活；关闭 TLAS、销毁输入
tree 或 runtime reset 后原准备执行不可再用。这是 Vulkan API，不意味着 OptiX 自动具备同一接口。

`TriangleScene` 保留为单 identity instance 的兼容 wrapper：

```python
with ti.hardware.ray.TriangleScene(vertices, indices) as scene:
    scene.trace(rays, hits)

    # 只更新 vertex；vertex 数量与 index topology 保持不变。
    scene.refit(updated_vertices)

    recording = scene.record(ray_count)
    builder = ti.graph.GraphBuilder()
    builder.append_native(recording, admission="auto")
    graph = builder.compile()
    graph.run({"rays": rays, "hits": hits})

    refit = scene.record_refit(vertices="positions")
    builder = ti.graph.GraphBuilder()
    builder.append_native(refit, admission="auto")
    builder.compile().run({"positions": updated_vertices})
```

vertex 为 f32、index 为 i32，可使用 scalar `(N, 3)` 或 AOS vector-3 layout。
ray 为 f32 `(N, 8)`：`[ox, oy, oz, tmin, dx, dy, dz, tmax]`；hit 为 f32
`(N, 4)`：`[t, primitive_id, instance_custom_index, hit_flag]`，miss 编码为
`[-1, -1, -1, 0]`。index 必须非负且在 vertex 范围内；provider 不会为验证 mesh
topology 而把 index 回读到 host。

`TriangleScene` 和 `InstanceTLAS` 另提供 `trace_typed(rays, hits, hit_indices)`
与 `record_typed(ray_count)`。调用者提供互不重叠的 device 区间：f32 `hits`
`(N, 4)` 写入 `[t, u, v, 0]`，i32/u32 `hit_indices` `(N, 4)` 写入
`[primitive_index, instance_index, instance_custom_index, hit_flag]`；也接受
AOS vector-4 数组。`instance_index` 是从零开始的 TLAS 实例序号，不是调用者的
custom index；单实例 wrapper 的两者均为零。三角形顶点权重为 `[1-u-v, u, v]`；
`t` 是射线参数，方向归一化时才等于距离。miss 分别写入 `[-1, 0, 0, 0]` 和
`[-1, -1, -1, 0]`。完整无符号索引范围使用 u32（缺失索引为 `UINT32_MAX`）；i32 将
相同的位模式解释为有符号整数。typed 输出由 ray shader 直接产生，每条射线增加 16 字节调用者
输出存储，不分配中间转换缓冲。`scene.record_typed(count)` 可作为 root native
Graph 节点，绑定 `rays`、`hits`、`hit_indices` 后由后续 kernel 直接消费。
这仍是 runtime-ordered native rerecording，不是 Vulkan command-buffer replay。
原有 `trace` / `record` 的 float4 合同不变。
查询输入、输出还接受规范 dense field 与 program-owned compact `ndarray_view` 子区间，
包括同一 SNodeTree 内不相交的区间。shape/dtype 合同不变，不隐式 packing。数据只需
4-byte 对齐；准备时按设备要求对齐 descriptor，子区间 shader 处理剩余偏移。未对齐输出使用
2 KiB（typed 为 4 KiB）workgroup memory 合并写出，不增加全局转换缓冲。Tree 销毁使旧查询绑定失效。
geometry construction、BLAS build/refit 与 `TriangleScene.refit` 也接受这些 compact 存储类型：
f32 vertices、i32 indices，scalar `(N, 3)` 或 packed vector-3 `(N,)` 布局，保留子区间字节偏移。
几何数据仍以 device copy 写入 provider 持有的构建缓冲，但 field 输入不需要中转 ndarray 或 host readback。
固定 shape/count 在 native packet 准备阶段校验，不在绑定后的执行中重复扫描。
`TriangleScene.refit` 同时刷新其 BLAS 和单实例 TLAS 的包围范围；独立 owner 则需显式按
BLAS build/refit → TLAS build/refit → query 排序，Forge 不隐式搜寻外部 TLAS 使用者。
`graph.bind(...)` 准备不可变 native packet，不执行射线查询或 AS 构建；复用该绑定不重复验证
shape、dtype 或 non-aliasing，`binding.update(...)` 则准备替代 packet。
provider 的 close/reset 和在途资源保留仍由 native owner 管理。

该 provider 要求 Vulkan 1.2、buffer device address、
`VK_KHR_acceleration_structure` 与 `VK_KHR_ray_query`。其 SPIR-V shader 在构建时
嵌入 runtime，因此不新增 Vulkan SDK runtime 依赖或官方 wheel 变体。这些 batch 方法
不能在 `@ti.kernel` 内调用；inline 查询使用 `ti.ray_query` 与 `InstanceTLAS`。
两条路径均不会自动替换普通 kernel 或 collision detection。改变 topology 的更新与
procedural geometry 不属于此合同。

inline query kernel 可声明 `scene: ti.types.acceleration_structure()`，并通过 JIT Graph
参数接收 `InstanceTLAS`：

```python
scene_arg = ti.graph.Arg(ti.graph.ArgKind.ACCELERATION_STRUCTURE, "scene")
# dispatch() 中与 kernel 的 acceleration-structure 参数对应。
# 运行时在 "scene" 下绑定实际 InstanceTLAS，同时提供其他参数。
```

已有 `GraphBindingFrameRecipeProvider` 可为包含这种绑定的平坦 kernel Graph 生成 Vulkan
immutable secondary-command recipe。`Graph.bind()` 一次准备 descriptor，并保留实际 TLAS、
引用的 BLAS 及 backing resource，直到 frame/command retirement。显式关闭所绑定的 AS
会退役依赖它的 frame：已经提交的工作仍持有资源直至完成，但继续 replay 和新准备均被拒绝。
建议先关闭 Graph，再关闭 AS owner；runtime reset 退役所有 frame。同一资源的 refit/build
通过既有有序 AS command 与 device barrier 对后续执行可见，无需重新绑定。AS build 不嵌入
只读 frame；改变 topology 时应创建新资源及 binding。immutable replay 不增加 Python AS
descriptor 检查或 host readback。ordinary Graph 仍可用，不隐式切换到此 recipe。AOT 明确
拒绝 AS 参数，不序列化进程内句柄；typed hit 保持整数 index 与 f32 距离/重心坐标，不把 ID
打包为浮点数。

#### Vulkan inline 候选过滤

kernel 内 `scene.trace_closest_filtered(origin, direction, accept, args=(), t_min=0.0,
t_max=1e30, cull_mask=0xff, respect_opacity=False)` 返回最近的**已接受**三角形命中；`trace_any_filtered(...)`
用于遮挡，返回首个接受的命中，不保证最近。它们不改变 batch `record_typed` 或不透明
`trace_closest` 的语义。

predicate 必须是内联 `@ti.func`，不是 Python callback 或 `@ti.real_func`。例如一个共用 BLAS，
每个 primitive 有三个 f32-vector2 UV：

```python
@ti.func
def accept_alpha(candidate: ti.template(), uvs: ti.template(), alpha: ti.template()):
    base = 3 * ti.cast(candidate.primitive_index, ti.i32)
    u, v = candidate.barycentric_u, candidate.barycentric_v
    uv = (1.0 - u - v) * uvs[base] + u * uvs[base + 1] + v * uvs[base + 2]
    return alpha.sample_lod(uv, 0.0).x >= 0.5

# 在含 acceleration_structure、UV array、Texture 参数的 kernel 内：
# hit = scene.trace_closest_filtered(origin, direction, accept_alpha,
#                                    args=(uvs, alpha))
# 先判断 hit.hit，再消费 hit.t 和整数索引字段。
```

candidate 公开 `primitive_index`、`instance_id`（TLAS 序号）、`instance_custom_index`、
`geometry_index`、`t`、重心坐标和 `front_face`。多个不同 mesh 时由应用据此选择 UV/材质区域。
允许资源读取与私有局部计算；外部/共享写、随机状态、同步、嵌套 query 在编译期拒绝。
candidate/query 状态不能逃逸 predicate 作用域，不能假定遍历顺序；拒绝继续，接受后仍可能找到更近命中。

AS、UV/材质数组和纹理沿普通 Graph 参数绑定。原位设备更新遵循既有排序，替换资源需显式 rebind。
默认不使用 micromap 时，过滤查询将所有三角形交给 predicate，包括 AS 中声明 opaque 的三角形；即使全部接受，也可能比原有
不透明 fast path 更慢。这是 alpha-mask/遮挡能力，不是多层透明算法或自动材质系统。
OptiX 使用独立的受限 mask API，见[外部 provider 文档](external_hardware_providers.zh.md#optix-alpha-mask-查询)。

#### Vulkan 不透明声明与已烘焙 micromap

在两种 filtered query 上传 `respect_opacity=True`，可让硬件判定为 opaque 的命中跳过 predicate。
非 OMM 几何中，完全不透明表面使用默认 `TriangleBLAS(vertices, indices)`；需要执行 alpha predicate
的表面使用 `opaque=False`。这些声明在创建 BLAS 时固定，refit 只改变位置；普通不带 predicate
的查询不能代替 alpha 过滤。

导入已烘焙的 opacity micromap（OMM）前，初始化 Vulkan 并检查
`ti.hardware.ray.is_opacity_micromap_available()`。它要求当前 device 已启用
`VK_EXT_opacity_micromap` 及其依赖，仅支持普通 ray query 不够；查询 capability 不加载外部 baker。

```python
# baked_data、descriptors 和可选 triangle_indices 由应用/外部 baker 提供。
# 此接口导入 host baked 数据，不接收 borrowed GPU handle。
asset = ti.hardware.ray.VulkanOpacityMicromap(
    baked_data, descriptors, triangle_indices
)
blas = ti.hardware.ray.TriangleBLAS(vertices, indices, opacity_micromap=asset)
scene = ti.hardware.ray.InstanceTLAS([ti.hardware.ray.RayInstance(blas)])

# kernel 内沿用已有内联 alpha predicate，只处理 unknown cell：
# hit = scene.trace_closest_filtered(origin, direction, accept_alpha,
#     args=(uvs, alpha), respect_opacity=True)
# ... 绑定/执行 Graph，消费结果，随后关闭 Graph、scene 和 BLAS。
```

输入使用 [Vulkan 原生 micromap 编码](https://docs.vulkan.org/refpages/latest/refpages/source/VkMicromapBuildInfoEXT.html)：
`data` 是按 Vulkan 微三角形顺序排列的 bytes-like 位流；descriptor 是
`(byte_offset, subdivision_level, format)` 三元组，或 little-endian `u32/u16/u16` packed bytes。
format `1` 表示二状态、`2` 表示四状态。不提供 `triangle_indices` 时，每个几何三角形对应一个
micromap；否则传 signed int32 索引，可重复使用 entry。原生特殊索引 `-1/-2/-3/-4` 分别表示
整三角形 transparent、opaque、unknown-transparent、unknown-opaque；全特殊索引映射可以使用空
data/descriptors。Forge 一次性复制 host 输入，构建后的 device 资源归原 BLAS owner 管理。

`respect_opacity=True` 时，transparent 直接不命中、opaque 直接接受、unknown 才调用 predicate。
同一 TLAS 的普通 opaque 几何也会跳过回调，因此未烘焙的 alpha 几何应声明 `opaque=False`。
`respect_opacity=False` 强制剩余候选进入 predicate，**不是关闭 OMM**，不会恢复已被判为 transparent
的 cell。四状态 unknown 不会被隐式压成二状态。`opaque=True` 与 OMM 不能同时指定。

应用/baker 负责分类与 topology、UV、alpha、采样规则及 cutoff 对应。只改位置的 BLAS/TLAS refit
可复用 OMM；分类变化需重建 BLAS/TLAS 并重新绑定，不能修改 alpha 纹理后继续沿用失效的分类。
导入检查格式和范围，不扫描纹理证明分类。关闭原 BLAS 不销毁已有 TLAS 持有的几何；关闭 TLAS
或 reset runtime 会使该 TLAS 的旧 Graph 绑定失效。
显存报告区分常驻 OMM/index 与已释放的导入临时空间，driver 私有驻留量仍为未知。

wheel 只增加 Forge 的 driver-backed 导入代码，不打入 baker、vendor runtime 或 Vulkan SDK。
应用提供 baked 数据和所需外部 baker。构建成本与额外显存需摊销，unknown 比例高可能变慢；应测完整
渲染/查询消费窗口，不预设一定加速。

### 实对称特征分解与模态投影

小型实稠密标准问题 A Q = Q Λ 与广义问题 K Q = M Q Λ 使用同一入口。
按升序输出带符号的特征值和完整列基 Q，保留负值和零模态。下例依次演示标准和广义分解，
第二次会覆盖第一次的结果。也可调用 GraphBuilder 的同名方法。

```python
modes = values, q, dual, eig_status
ti.linalg.device_eigh(a, *modes)  # M = I
ti.linalg.device_cholesky_factor(m, L, metric_status)
ti.linalg.device_eigh(k, *modes, metric_factor=L, metric_status=metric_status)
ti.linalg.device_modal_project(*modes, x, y, status, lower=1.5)
```

- 使用互不重叠的紧凑标量 ndarray。矩阵、L、Q 和 dual 均为 (N,N)，values 为 (N,)，
  X 与 Y 为 (N,R)，均可统一加批前缀 (P,)。各维为正，单数组字节数不超过 2³¹−1。
  每份状态为 i32 (1,) 或批量 (P,)。其余数组统一为 f32 或 f64。
  支持 CPU、CUDA 和 Vulkan，Vulkan 双精度还需 shaderFloat64 与 shaderInt64，导出时声明两项能力。
  不支持自动微分。提交完成前保持绑定存活，不并发改写。
- A、K、M 只读下三角并按对称解释。M 必须正定，K 可以不定或奇异。M 改变时重新计算
  M = L Lᵀ。只换 K 时复用 L 及其状态。两次三角求解得到 C = L⁻¹ K L⁻ᵀ，
  对 C 求正交基 U，再解 Lᵀ Q = U。dual 为 M Q = L U，标准问题为 Q。
- 每组一个设备工作项，循环 Jacobi 扫描，最多 `max_sweeps` 轮（正 i32，默认 32）。
  非对角元绝对值超过初始 C 最大绝对元素的 2ε 倍时旋转，标准问题取 C = A，ε 是工作精度的机器精度。
  整轮无旋转即停，末轮后仍超阈值则报未收敛。还检查 Qᵀ dual 与单位阵的逐项误差不超过 min(0.01, 64Nε)。
  每组输出 2N²+N 个浮点数，dual 兼作工作区，另存的度量因子占 N²。投影直接写 Y。
- 仅换 X 时只读四份配套分解结果和 X，计算 Y = Qᵣ dualᵣᵀ X。
  选取有符号区间 `[lower, upper)`，端点默认 None 表示无界，指定时须为工作精度有限正规数或零，
  舍入后下界严格小于上界。端点和迭代上限是各自计划的固定参数。请在谱间隙放置端点。
  重根的列方向与符号可变，比较整个子空间。
- 按组检查状态。特征分解 0 成功，1 未收敛，−1 数值失败，−2 度量因子不可用，失败清空该组谱和两组基。
  投影 0 成功，−1 数值失败，−2 模态不可用，失败清零该组 Y。仅当相关状态全部为 0 时消费结果。
  避免混用不同来源的因子、谱、基和状态。数值检查无法判断来源。病态度量和极端尺度仍可导致精度损失或溢出，
  不保证次正规数或极小谱间隙的精度。

[示例](../../python/taichi_forge/examples/graph/device_eigh.py)中 `refresh` 同图分解 M、求谱、投影，
`stiffness` 只更新谱并投影，`project` 仅投影。
运行 `python -m taichi_forge.examples.graph.device_eigh --arch cpu --archive eigh.tcm` 导出三份计划，
将 `--archive eigh.tcm` 换为 `--eager` 可试普通调用。

### 批量 SVD 与最小范数最小二乘

在 CPU、CUDA 和具备相应能力的 Vulkan 上，对实稠密小矩阵（高、方、宽均可）计算
A = U diag(s) Vᵀ。分解和求解可直接调用，也可用 GraphBuilder 同名方法。

```python
svd = u, s, v, factor_status
ti.linalg.device_svd_factor(a, *svd)
ti.linalg.device_svd_solve(*svd, b, x, rank, status)
# Reuse the same read-only factors with a different cutoff.
ti.linalg.device_svd_solve(*svd, b, x, rank, status, rcond=1e-3)
```

设 K = min(M,N)、L = max(M,N)。A 为 (M,N)，U 为 (M,K)，s 为 (K,)，V 为 (N,K)，
左右方向均按列存储。B 为 (M,R)，X 为 (N,R)，单列用 R = 1。批量时以上形状统一加前导维 P。
各状态及 rank 是 i32 数组，单组形状 (1,)，批量为 (P,)。其他数组统一使用 f32 或 f64。
Vulkan f64 需 Float64 和 Int64，导出时显式声明两项。各维为正，单数组最多 2³¹−1 字节。
各端口用独立紧凑标量 ndarray，保持存活且在途不外改。A 或 B 均保留。A 改变后重新分解。

单边 Jacobi 旋转 A 或 Aᵀ 的列，不形成法方程。奇异值非负、降序。正奇异值对应的列分别正交归一。
零奇异值对应的 U、V 列均填零，不补零空间基。重根的基和方向符号可变。
每对列按归一化内积判断是否旋转，停止阈值为 min(0.001, 2Lε)，ε 为当前精度的机器精度。
每次扫描遍历所有列对，整轮无旋转则提前停止。关键字 `max_sweeps` 默认 32，可用正 i32 整数。
最终检查两侧方向的正交性。每组一个设备工作项，原地使用分解输出，共 (M+N+1)K 个浮点数。
求解直接写 X，无额外数组工作区。

求解只保留 sⱼ > rcond × s₀，rank 返回保留个数。关键字 `rcond` 默认为 min(1, Lε)，
可取 [0,1] 中的实数，非零时至少为当前精度的最小正规数。两项关键字均为各自计划的固定参数。
直接累加 Vᵣ Σᵣ⁻¹ Uᵣᵀ B，不生成伪逆或加阻尼。主动舍去正奇异值时得到截断模型的最小范数解。
零矩阵成功且秩和解均为零。极端尺度仍可能发生下溢、消去或中间值溢出，次正规奇异值不受支持。
[数值边界](sparse_runtime_and_linear_algebra.zh.md#相关列与数值秩)说明了旋转中的舍入和截断的区别。

逐系统检查状态。分解 0 成功，1 未通过最终正交检查，−1 数值失败，失败清空该组因子。
求解 0 成功，−1 数值失败，−2 因子不可用，失败清零该组解并置 rank 为 −1。
求解检查谱和方向，但调用方仍须保证同一次分解的输出配套。只有两状态均为 0 才消费解及其拟合值。

[示例](../../python/taichi_forge/examples/graph/device_svd.py)的 `refresh` 同图分解、求解并计算 AX，
`solve` 仅换 B。运行 `python -m taichi_forge.examples.graph.device_svd --arch cpu --archive svd.tcm`
导出两份计划，将 `--archive svd.tcm` 换为 `--eager` 可试普通调用。

### 批量 QR 分解与无阻尼最小二乘

对实满列秩矩阵 A（M ≥ N），用紧凑 Householder 分解最小化 ‖AX − B‖²_F。
在 CPU、CUDA 和具备相应能力的 Vulkan 上可使用以下普通入口或 GraphBuilder 同名方法。

```python
qr = factor, tau, factor_status
ti.linalg.device_qr_factor(a, *qr)
ti.linalg.device_qr_solve(*qr, b, x, work, status)
ti.linalg.device_qr_apply(*qr, b, qt_b, qt_status, transpose=True)
ti.linalg.device_qr_apply(*qr, qt_b, restored, q_status)
```

每个端口使用独立的紧凑标量 ndarray。单系统的形状如下。批量时给除状态外的每个形状加上
相同的前导维 P，状态由长度 1 变为长度 P。所有维度为正，单数组至多 2³¹−1 字节。
浮点数组统一用 f32 或 f64，Vulkan f64 需要 Float64 和 Int64，导出时也须声明这两项能力。

| 数组 | 形状 | 用途 |
| --- | --- | --- |
| `a`, `factor` | (M,N) | 原矩阵和独立分解输出 |
| `tau` | (N,) | 每列反射系数 |
| `b`, `qt_b`, `restored`, `work` | (M,R) | 右端、变换输出、求解工作区，单列取 R = 1 |
| `x` | (N,R) | 最小二乘解 |
| 各状态 | (1,) | i32，按系统检查 |

A = Q [R; 0]。上三角存 R，第 k 列对角线下存 vₖ 的尾部，前 k 项为零，第 k 项隐含为 1（从 0 起）。
Hₖ = I − τₖvₖvₖᵀ，零尾部取 τₖ = 0。Q = H₀ … H_{N−1}。
左乘 Qᵀ 时从第 0 列开始，左乘 Q 时反序。求解先对 B 应用 Qᵀ，再用前 N 行回代。
不形成完整 Q、法方程或逆矩阵。保留 A 和 B。保持因子、系数和分解状态配套，A 变动后重新分解。
在途保持端口存活且不外改。

逐系统状态 0 表示成功，−1 表示数值失败。分解正值是首个退化列的序号（从 1 起）。
当 |Rₖₖ| ≤ min(0.5, M ε) max(i ≤ k) |Rᵢₖ| 时判退化，ε 为当前精度的机器精度。
求解和变换遇分解失败或不可用因子返回 −2。检查有限值、对角、反射尾项和系数的一致性，
无法确认外部因子来自给定 A。失败清空该系统本次写入的浮点数组，坏右端不修改因子。
只有相关状态均成功时才消费串接结果。无列选主元，不保证识别所有秩亏或保证病态问题精度。
不支持次正规对角，极端动态范围仍可能损失小分量。

一个设备工作项负责一个小系统，分解 O(MN²)，应用或求解 O(MNR)。除输出外求解需 MR 个浮点数，
变换无需额外工作区。[示例](../../python/taichi_forge/examples/graph/device_qr.py)中
`refresh` 同图分解、求解和计算 AX，`solve` 只换右端，`transform` 做正交往返。
运行 `python -m taichi_forge.examples.graph.device_qr --arch cpu --archive qr.tcm` 导出三份计划，
将 `--archive qr.tcm` 改为 `--eager` 即使用普通入口。

### 批量 LU 分解与转置求解

在 CPU、CUDA 或具备相应能力的 Vulkan 上，对一般实非奇异方阵做部分行选主元分解。
下面用同一份设备因子解 AX = B 和 AᵀY = C。各变量使用独立的紧凑标量 ndarray。

```python
lu = factor, perm, factor_status
ti.linalg.device_lu_factor(a, *lu)
ti.linalg.device_lu_solve(*lu, b, x, status)
ti.linalg.device_lu_solve(*lu, c, y, t_status, transpose=True)
```

- `a`、`factor` 为 (N,N) 或 (P,N,N)。`perm` 为 i32 的 (N,) 或 (P,N)。
  右端和解同形。单向量可用 (N,) 或 (P,N)，多列用 (N,R) 或 (P,N,R)，含 R = 1。状态各为长度 P 的 i32，单系统取 1。
  所有维度为正，单数组最多 2³¹−1 字节。浮点数组统一用 f32 或 f64。
  Vulkan f64 需要 Float64 和 Int64，AOT 导出时也须声明这两项能力。
- `a` 保持不变。按当前列剩余元素绝对值最大者选主元，并列取当前行号最小者。
  `perm[i]` 是分解后第 i 行对应的原始行号，从 0 起。按这个顺序取 A 得到 PA = LU。
  严格下三角存 L 的非对角项，L 对角隐含为 1。上三角含对角存 U。
- 逐系统检查状态。分解成功为 0，正值是首个零主元的步号（从 1 起），−1 为数值失败。
  失败将因子清零、置换置 −1。求解成功为 0，−2 表示分解失败或因子、置换不可用，
  −1 表示右端或运算数值失败。失败只清空该系统本次求解的全部列。另一组求解仍可复用因子。
- 不加正则项，不使用固定绝对阈值。非有限值、检测到的非零输入冲零和次正规主元不受支持。
  极小中间值仍可能下溢。零状态不保证病态系统的精度。外部因子检查数值、U 对角和置换的范围与唯一性，
  调用方保证因子、置换、状态属于同一次分解且与当前 A 对应。A 改变后须显式重新分解。

GraphBuilder 提供同名方法。在途期间保持所有资源存活且不外改。可在求解计划中只读因子、
置换与分解状态，仅更新右端。[示例](../../python/taichi_forge/examples/graph/device_lu.py)
在首次提交中再计算 XᵀY，该乘积只在两个求解状态均为 0 时有效。
运行 `python -m taichi_forge.examples.graph.device_lu --arch cpu --archive lu.tcm` 导出
`refresh` 和 `solve` 两个计划。将 `--archive lu.tcm` 换成 `--eager` 使用普通入口。

每个系统由一个设备工作项处理，适用于许多小型方阵。每份因子需 N² 个浮点数及 N 个置换索引，
分解代价 O(N³)，含置换检查的求解代价 O(N²R)。代入阶段直接使用输出空间，不需要额外工作区。

### 批量 Cholesky 分解与多右端求解

在 CPU、CUDA 或支持相应精度的 Vulkan 上，`ti.linalg.device_cholesky_factor(a, factor, factor_status)`
只读 A 的下三角，把对称正定系统 A = LLᵀ 的 L 写入 `factor`，上三角清零。
`ti.linalg.device_cholesky_solve(factor, factor_status, rhs, out, status)` 先解 LY = B，
再解 LᵀX = Y，将 X 写入 `out`。不求逆，不检查上下三角是否一致，不自动加正则项。

```python
import taichi_forge as ti

ti.init(arch=ti.cpu, enable_fallback=False, fast_math=False)
a, l = (ti.ndarray(ti.f64, (3, 3)) for _ in range(2))
b, x = (ti.ndarray(ti.f64, (3, 2)) for _ in range(2))
fs, status = (ti.ndarray(ti.i32, (1,)) for _ in range(2))
a.fill(0)
for i in range(3):
    a[i, i] = 4
ti.linalg.device_cholesky_factor(a, l, fs)
for value in (8, 12):
    b.fill(value)
    ti.linalg.device_cholesky_solve(l, fs, b, x, status)
    ti.sync()
    assert status[0] == 0 and abs(x[0, 0] - value / 4) < 1e-12
```

| 数据 | 单系统 | 独立批次 |
| --- | --- | --- |
| A 和 L | (N,N) | (P,N,N) |
| B 和 X（同形） | (N,) 或 (N,R) | (P,N) 或 (P,N,R) |
| 两个独立的 i32 状态数组 | (1,) | (P,) |

维度均为正。每列一个右端，单向量也可保留 R=1。各参数使用分离的紧凑标量 ndarray。
矩阵、右端、结果和中间运算统一为 f32 或 f64。Vulkan f64 需要 `shaderFloat64` 和 `shaderInt64`。
每个数组最多 2³¹−1 字节，还须满足设备资源限制。每个系统由一个线程顺序处理，
分解 O(PN³)，求解 O(PN²R)。前代复用输出存储，无额外工作区。适合小系统，
大阶数或很多列可能超过设备执行时限。未支持自动微分。

- 每个系统单独检查状态。0 表示成功。分解要求计算出的每个主元为正的有限正规数。
  非正或次正规主元返回从 1 开始的首个失败位置，遇非有限值返回 −1。失败时整个 L 清零。
- 求解只读 L、分解状态和 B。分解状态非零、L 下三角含非有限值或对角不是正的有限正规数时返回 −2，
  右端或求解运算出现非有限值时返回 −1。任一列失败会清零该系统的所有解，其他系统独立。
- 使用尺度适当、条件良好的正定矩阵，保证中间量可表示，避免依赖次正规数。
  舍入可能改变临界主元判定。状态不保证条件数或精度，必要时检查残差。

`GraphBuilder` 的同名方法参数相同。L 与分解状态作为一对，对应最近一次分解读取的 A。
保持二者不变即可更换 B 单独求解。修改 A 不会自动更新因子，必须重新分解才能求解新系统。
结构检查无法识别数值合法但过期的因子。数组须存活至提交完成，交替提交时按序等待，
导出用 `source_bindings` 显式命名所有使用的数组。

运行 `python -m taichi_forge.examples.graph.device_cholesky --arch cpu --archive fit.tcm`。
示例把正则系数 0.5 显式放入权重，在设备装配两批 JWJᵀ + 0.5I。
`refresh` 计划完成装配、分解和求解，`solve` 计划仅绑定 L、分解状态、B、X 和求解状态。
两条计划共用设备因子。更换后端须分别导出。用 `--eager` 替代归档选项可运行普通调用。

### 可移植稠密矩阵乘法

`ti.linalg.device_matmul(a, b, out, *, transpose_a=False, transpose_b=False, alpha=1.0, beta=0.0)`
和 `GraphBuilder.device_matmul` 都计算 D ← α op(A) op(B) + β D，D 为 `out`。
两侧布尔开关独立决定是否交换最后两维的索引。转置后矩阵须为 (M,K) 与 (K,N)。
两个二维输入产生 (M,N)。任一输入为三维时，输出为 (P,M,N)，所有三维输入的首维必须等于 P。
二维输入由 P 批共用，首维为 1 的三维输入仍表示一批。

```python
import taichi_forge as ti
from taichi_forge.examples.graph import device_matmul as gram

ti.init(arch=ti.cpu, enable_fallback=False, fast_math=False)
a = gram.buffers(ti.f64)
a["j"].fill(1)
a["weight"].fill(1)
a["out"].fill(2)
ti.linalg.device_matmul(a["j"], a["weight"], a["tmp"])
ti.linalg.device_matmul(a["tmp"], a["j"], a["out"], transpose_b=True, beta=0.5)
ti.sync()
assert a["out"][0, 0, 0] == 26
```

示例用两张 3×5 的 J 共用一张 5×5 的 W。中间量 T = JW 与输出 D 分别为 (2,3,5) 和 (2,3,3)。
运行 `python -m taichi_forge.examples.graph.device_matmul --arch cpu --archive gram.tcm`
可用非对角权重连续计算两帧，导出计划 `gram`。换用 `cuda` 或 `vulkan` 时分别导出。
用 `--eager` 替换归档选项可直接运行，加 `--dtype f32` 切到单精度。

* 使用同精度的紧凑实数标量 ndarray。每维为正，各数组实际字节数至多 2³¹−1。
  只读输入可为同一数组，输出须与两者分离。每次乘法无需外部工作区，按输出元素并行，工作量 O(PMNK)。
* 支持 CPU、CUDA 和 Vulkan。输入、系数、点积累加和写回均按 f32 或均按 f64。
  Vulkan 双精度需 shaderFloat64 和 shaderInt64。系数在准备时按数组精度舍入，须为零或舍入为有限正规数。
  β 为零时完全忽略旧输出，即使其为 NaN。否则每个元素读取一次原值并累加一次。
  调用方保证参与运算的数据有限且中间量可表示，执行时不扫描。设备可使用融合乘加，
  误差随数据尺度、内积长度和消去程度变化。核对双精度时建议 `fast_math=False`。
* 图固定形状、精度、转置和系数，绑定不变时可以更新内容。导出时在 `source_bindings` 中命名全部数组，
  包括中间量。保留数组直至提交完成。复用输出时按顺序提交，等待完成再由主机更新或读取。
  本入口不提供自动微分。`ti.hardware.linalg.gemm_f32` 与 `ti.linalg.record_matmul` 保留各自的厂商路径。

### 一维批量 FFT 与实信号周期滤波

`ti.linalg.device_fft(src, dst, workspace, *, transform="c2c", direction=None, output_scale=1.0, spatial_rank=..., auxiliary=None, axes=None)`
和 `ti.graph.GraphBuilder.device_fft` 使用相同参数。在当前 CPU、CUDA 或 Vulkan
设备上执行快速傅里叶变换，不需要 cuFFT 或 VkFFT。原有 `record_fft`、
`CufftPlan1D` 和 `VulkanFftPlan` 仍按各自的约定工作。

```python
import numpy as np
import taichi_forge as ti

ti.init(arch=ti.cpu, enable_fallback=False)
samples = np.array([0, 1, 0, 0, 0, 0, 0, 0, 0], np.float32)
n = len(samples)
x, y = (ti.ndarray(ti.f32, n) for _ in range(2))
bins = ti.ndarray(ti.f32, (n // 2 + 1, 2))
work = ti.ndarray(ti.f32, (n, 2))
x.from_numpy(samples)
ti.linalg.device_fft(x, bins, work, transform="r2c")
ti.linalg.device_fft(bins, y, work, transform="c2r", output_scale=1 / n)
ti.sync()
print(bins.to_numpy()[-1], y.to_numpy())
```

长度 9 的最后一个频点 k = 4 约为 [−0.93969, −0.34202]。将 samples 改成
长度 8 的同位置脉冲，该频点为 [−1, 0]。两种半谱均有 5 个复数，原长由
全尺寸工作区和实数信号的形状确定。逆变换均还原位置 1 的单位脉冲。
正变换用负号，逆变换用正号，默认均不归一化。输出乘 `output_scale`，
该值须为零或能按数组精度舍入到有限正规数。往返时在任一方向乘一次 1/N。

| transform | direction | src | dst |
|---|---|---|---|
| `c2c` | 默认 `forward`，可选 `inverse` | (N, 2) | (N, 2) |
| `r2c` | 仅 `forward` | (N,) | (N//2+1, 2) |
| `c2r` | 仅 `inverse` | (N//2+1, 2) | (N,) |

* N 须不小于 2。若含 2、3、5、7 以外的质因子，按下节说明提供辅助数组。
  workspace 为 (N, 2)。批量处理时三个数组都加上
  相同的正批次维 B，例如实数输入 (B, N)，全谱工作区 (B, N, 2)。各批独立。
  使用互不重叠的紧凑标量 ndarray，三者均用 f32 或均用 f64。复数对先实部后虚部。
  工作区占 8BN（f32）或 16BN（f64）字节，限制在有符号 32 位字节范围内。
  外部变换保持原周期。
* 输入须有限。实信号的负频率由正频率共轭得到。DC 自共轭。
  只有偶数 N 才有自共轭的 Nyquist 频点 N/2。这些点的虚部须为零，否则
  C2R 对应批次的输出全为 NaN。奇数长度最后一个频点可以有非零虚部。
  所有变换均保留输入。
* 每次调用都先重写工作区，然后按级执行蝶形运算，工作量为 O(BN log N)。
  形状、方向和缩放在录制时确定。按依赖顺序复用工作区，并发执行须另备工作区。
  在提交完成前保留缓冲区，等完成后再从主机读取、修改或释放。运行时重置后
  重新创建数组和图。AOT 导出用 `source_bindings` 命名所有数组，包含工作区。
  精度、空间维数和缩放随计划固定。未提供自动微分。

运行 `python -m taichi_forge.examples.graph.device_fft --arch cpu --archive filter.tcm`
可查看两批信号的周期滤波与残差。将 `cpu` 换成 `cuda` 或 `vulkan` 时分别导出，
用 `--eager` 替换归档选项可走普通调用。示例在设备上生成滤波核，将两个半谱
逐点相乘再还原信号。位置 7 的脉冲经 [1, 2] 滤波后，位置 0 得到 2。

在该示例中，FFT 节点之间的用户内核各自形成单次派发的段。
Vulkan 的执行统计可能显示 `ordinary_fallback`，此时用户内核仍在 Vulkan 上
执行。若改变分段或单次派发录制策略，可用上面的示例重新检查 paths。
本接口无需改变全局录制策略。

### 含大质因子轴长的周期 FFT

一至三维的 C2C、R2C 和 C2R 可在存储上限内使用任意不小于 2 的整数轴长。
先把全尺寸复数工作区的形状传给 `ti.linalg.device_fft_aux_shape`，包括批次轴（若有）和末尾的 2。
只含质因子 2、3、5、7 的空间轴继续用混合基算法。全部轴都适用时返回 `None`，原调用无需改动。
否则按返回形状额外分配同精度、独立的 `auxiliary`。普通调用与 GraphBuilder 的参数相同。

```python
shape = (2, 17, 19, 2)
work = ti.ndarray(ti.f64, shape)
extra = ti.linalg.device_fft_aux_shape(shape, spatial_rank=2, dtype=ti.f64)
aux = ti.ndarray(ti.f64, extra)  # (2496, 2)
x, y = (ti.ndarray(ti.f64, shape[:-1]) for _ in range(2))
bins = ti.ndarray(ti.f64, (2, 17, 10, 2))
options = dict(workspace=work, auxiliary=aux, spatial_rank=2)
ti.linalg.device_fft(x, bins, transform="r2c", **options)
ti.linalg.device_fft(bins, y, transform="c2r", output_scale=1 / 323, **options)
```

含其他质因子的轴使用 Bluestein 算法。对长度 N 的这种轴，令 M 为不小于 2N−1 的最小二次幂，
L 为包含批次在内的总点数除以 N。每轴用 (L+1)M 个复数，含一行共享的卷积核。
多个轴顺序复用最大容量，辅助数组形状为 (max((L+1)M), 2)，每个复数占 8 或 16 字节。
形状查询的 dtype 默认 f32，请传入实际精度。每个数组分别受 2³¹−1 字节和设备资源限制。
准备阶段拒绝缺失、多余、错形、混用精度或重叠的存储。导出时也要在 `source_bindings` 中命名辅助数组。
按依赖顺序复用工作区，并发执行时各备一套。

每个这样的轴在设备上构造相位并做 O((L+1)M log M) 的蝶形运算，按级生成 O(log M) 个并行循环。
内部卷积独立归一化，频点和半谱边界仍按 N 定义。两批 17×19 实数信号往返仅乘一次 1/323。
运行 `python -m taichi_forge.examples.graph.device_fft_general --arch vulkan --archive periodic.tcm`
可导出并执行计划 `periodic`。示例将 (16,18) 的脉冲沿两轴各平移一格后加回原信号，
原点的值等于增益。默认 f64，可加 `--dtype f32` 或用 `--eager` 替换归档选项。

### 按指定轴执行多通道 FFT

`ti.linalg.device_fft`、`GraphBuilder.device_fft` 与 `device_fft_aux_shape` 接受同一个
`axes` 元组或列表，按顺序选一至三个逻辑轴。去掉末尾复数分量对后从 0 编号，−1 指最后一个逻辑轴。
负索引换算后不可重复。选中轴的长度至少为 2，未选轴可长为 1。所有轴保留原位置，
每组未选坐标独立运算。省略 `axes` 时沿用末尾连续空间轴和至多一个前置批轴，
`spatial_rank` 默认为 1。提供 `axes` 时自动推断维数，若同时给出 `spatial_rank`，须等于 `len(axes)`。

```python
axes = (1, 2)
shape = (2, 17, 18, 3)
x, y = (ti.ndarray(ti.f64, shape) for _ in range(2))
work = ti.ndarray(ti.f64, (*shape, 2))
extra = ti.linalg.device_fft_aux_shape(work.shape, axes=axes, dtype=ti.f64)
aux = ti.ndarray(ti.f64, extra) if extra else None
bins = ti.ndarray(ti.f64, (2, 17, 10, 3, 2))
options = dict(workspace=work, axes=axes, auxiliary=aux)
ti.linalg.device_fft(x, bins, transform="r2c", **options)
ti.linalg.device_fft(bins, y, transform="c2r", output_scale=1 / 306, **options)
```

这里按批次和通道独立处理六张平面。只有最后一个选中轴压缩成半谱，工作区保留原长。
改用 `axes=(2, 1)` 时，`bins` 改为 (2, 9, 18, 3, 2)，两种顺序的归一化均为 1/(17×18)。
在零频面及偶长 Nyquist 面上，共轭配对只反转其余选中轴的频率坐标。
坏边界仅使所属批次的对应通道输出全 NaN，下一次提交可恢复。

工作区秩含分量对，受 ndarray 索引维数上限约束。只对选中轴计算辅助容量，
总点数仍含所有维度。这里两种顺序都需 (6976, 2) 的辅助区。
图录制时固定轴序、布局和精度。AOT 绑定需要相同形状，并按上述约定提供独立存储。
运行 `python -m taichi_forge.examples.graph.device_fft_axes --arch cpu --archive channels.tcm`
可导出逐通道周期滤波链。示例原地保留各维的顺序，改变增益后再次提交同一绑定。

### 平面与体网格的多维 FFT

`ti.linalg.device_fft` 和 `GraphBuilder.device_fft` 都接受 `spatial_rank`。
默认 1 沿用上述一维布局。对同一个 (4, 8) 实数数组，默认执行四次长度为 8
的变换，指定 2 才执行一次二维变换。用 3 选择三维变换。各空间轴独立分解，
每轴长度均须不小于 2。可在输入、输出和全谱工作区前加一个批次轴，辅助容量按整批计算。

```python
import numpy as np
import taichi_forge as ti

ti.init(arch=ti.cpu, enable_fallback=False)
x = ti.ndarray(ti.f32, (4, 8))
y = ti.ndarray(ti.f32, (4, 8))
bins = ti.ndarray(ti.f32, (4, 5, 2))
work = ti.ndarray(ti.f32, (4, 8, 2))
pulse = np.zeros((4, 8), np.float32)
pulse[1, 7] = 1
x.from_numpy(pulse)
ti.linalg.device_fft(x, bins, work, transform="r2c", spatial_rank=2)
ti.linalg.device_fft(bins, y, work, transform="c2r", spatial_rank=2, output_scale=1 / 32)
ti.sync()
print(bins.to_numpy()[[1, 3, 1], [0, 0, 4]], y[1, 7])
```

移位脉冲在 (1, 0)、(3, 0)、(1, 4) 的频谱依次为 −i、+i、+i，逆变换在
(1, 7) 还原 1。若把末轴两端整面虚部清零，会丢失跨轴相位。

| spatial_rank | 实数信号 | 全复数信号及工作区 | 实数半谱 |
|---|---|---|---|
| 2 | (H, W) | (H, W, 2) | (H, W//2+1, 2) |
| 3 | (D, H, W) | (D, H, W, 2) | (D, H, W//2+1, 2) |

* 只压缩末空间轴。C2C 正逆均用全复数形状。设 P 为每个网格的空间点数，
  往返只乘一次 1/P，批次不计入。工作区占 8BP（f32）或 16BP（f64）字节，
  仍限有符号 32 位字节范围。绑定、寿命及数组隔离约定与一维相同。
* 输入须有限。C2R 在工作区补齐负频率时对全部空间坐标同时取负并按各轴
  长度取模，然后取复共轭。在末轴零频面以及偶数 W 的 W/2 面上，
  镜像点也在已存储范围。R2C 在这些面上输出精确共轭对。
* 所有轴都处于 0 或各自半长（仅偶数轴）的点必须为实数，虚部允许正负零。其他共轭对
  按分量比较实部和实部、虚部和对方虚部的相反数。允许的绝对差为
  `tol * max(1, abs(a), abs(b))`，f32 的 `tol` 为 1e−5，f64 为 1e−12。
  容差内保留输入并取逆变换的实部。
  边界非有限、配对超差或自共轭点虚部非零会使该批次输出全为 NaN。
  内部频点不做有限性预检。

运行 `python -m taichi_forge.examples.graph.device_fft_nd --arch cpu --archive volume.tcm`
查看两个 2×4×8 体网格的周期滤波。设备内核更换频响，将沿每轴平移一格的信号
加权叠加到原信号，再对单位脉冲目标求残差。第一批三帧原点残差依次为
−1、1、−1.5。可将归档选项换成 `--eager`，或分别为 `cuda` 和 `vulkan` 导出。

运行 `python -m taichi_forge.examples.graph.device_fft_nd --plane --arch cpu --archive plane.tcm`
切换到两个 15×21 平面。半谱形状为 (2, 15, 11, 2)，逆变换乘 1/315。
设备频响将 (14, 20) 的单位脉冲沿两轴平移一格，增益从 2 改为 −0.5 时，
原点的回绕项随之从 2 变为 −0.5。补到 16×32 再截断会改变周期。

### 双精度周期滤波

把上例中的数组改用 `ti.f64`，上传数据改用 `np.float64`。即使
`default_fp=ti.f32`，变换也按 f64 计算。精度检验用 `fast_math=False`。
Vulkan 设备须具备 shaderFloat64 和 shaderInt64，导出时用
`ti.aot.Module(caps=["spirv_has_float64", "spirv_has_int64"])`。

运行 `python -m taichi_forge.examples.graph.device_fft_f64 --arch cpu --archive filter64.tcm`。
图在设备上依次执行 R2C、频域乘法和 C2R，复用工作区，只在逆变换乘 1/315。
输入为 (1, 2) 处幅度 A 的脉冲，输出在 (1, 2) 和 (2, 3) 分别得到 A 和 gA。
第二帧取 A = 1 + 2⁻³³、g = −1 + 2⁻³³，乘积谱直流项为 A·2⁻³³。
本例的误差目标限于这两帧，其他尺度、长度或快速数学模式须单独检查。

### `ti.hardware.fft.CufftPlan1D` / `CufftPlanND`（0.6.3）

面向 C2C、R2C 与 C2R transform 的显式 single-GPU cuFFT provider：

```python
if ti.hardware.fft.is_available():  # 显式瞬时 provider probe
    with ti.hardware.fft.CufftPlan1D(length, batch_count=batch) as plan:
        plan.execute(source, spectrum, direction="forward")

        recording = plan.record(
            direction="inverse", input="spectrum", output="signal"
        )
        builder = ti.graph.GraphBuilder()
        builder.append_native(recording, admission="auto")
```

complex value 的最后一个 scalar-f32 pair axis 为 `[real, imag]`；R2C/C2R 使用
Hermitian `length // 2 + 1` extent。`CufftPlan1D` 覆盖 compact 1D transform，
`CufftPlanND` 覆盖带显式 embed、element stride 和 batch distance 的 batched rank-2/rank-3
transform。inverse C2C 与 C2R 结果不自动归一化。固定尺寸 plan 拥有 cuFFT 内部
workspace、绑定 runtime 默认 CUDA stream，并可在 root Graph 中 replay；关闭 plan 后
recording 立即失效。

`is_available()` 属于显式瞬时 probe，只有创建 plan 才真正 enable provider；库缺失或
ABI 不兼容只让该 plan 失败，不会禁用 CUDA backend。Forge 不捆绑、不链接 cuFFT，
不新增 mandatory package 或官方 wheel 变体；用户需自行安装并暴露兼容 shared library。
in-place、逐轴独立任意 stride、callback、LTO、multi-GPU、kernel 调用与 AOT
serialization 仍不支持。

### `ti.ResourceScope(owner, *, builder=None, initialization="consumer_explicit")`

在已有对象上声明字段和配置。通过作用域赋值会把字段写回同一个对象。
例如，在构造函数中先给 `self.n` 赋值，再写 `scope = ti.ResourceScope(self)`
和 `scope.x = scope.field(ti.f32, shape=scope.dim("n"))`。
Host 支持的语法和绑定限制见 [AOT 资源声明](package_aot.zh.md#资源声明与存储视图)。

### `ti.ndarray_view(obj, *, slices=None, access="readwrite")`

为经过资格验证的 Forge `Ndarray`、`DenseNdarrayView` 或 root-dense field 创建显式、
non-owning、zero-copy 的 dense storage view。`slices` 可选地为每个 logical index axis
提供一个正 step 的 Python `slice`，并保持 rank 不变。组合 view 时只合并 byte offset 与
per-axis stride，不分配也不复制。

返回对象可在 CPU、CUDA、Vulkan 上传给 `ti.types.ndarray(...)` kernel 参数。compact
internal storage 可使用 CUDA Graph capture/replay；positive affine view 在 CUDA Graph
中使用 ordinary execution，在 Vulkan 中使用 command record/replay。不支持的 layout 会
在 submission 前失败，不存在 staging fallback。当前合同仅支持 read-write，不绑定
gradient owner，也不支持 ArgPack 嵌套、负或 broadcast stride、overlap、axis
permutation、integer indexing 与 external ownership。
普通 compact ndarray call 与 positive-affine view 使用不同 compiled specialization：compact
call 在生成 kernel 中保持 canonical addressing；affine view 读取已经验证的 runtime
offset/stride metadata。symbolic Graph ndarray 使用 runtime-affine specialization，因此同一
compiled Graph 可安全绑定两种合格 layout。

完整 layout matrix、生命周期、Graph 路径与示例见
[Dense Storage 零拷贝视图](storage_views.zh.md)。

### `ti.interop.from_dlpack(source, *, element_shape=(), access="readwrite", copy=False)`

把合格的 DLPack producer 导入为受管、严格 zero-copy 的 `ExternalDenseView`。CPU runtime 接受 CPU/CUDA-host storage；CUDA runtime 接受 CUDA/CUDA-managed storage。Vulkan、跨设备导入、noncompact external affine layout、`copy=True` 与不支持的 access mode 会明确失败，不会 materialize copy。

返回 view 可作为兼容 ndarray kernel argument，支持 `close()` 与 context-manager 协议。它会让 DLPack capsule owner 在 in-flight work 完成前保持存活，runtime reset 后调用 `close()` 仍然安全。

### `ti.interop.launch_torch_batch(commands)`

按顺序提交一组 `(kernel, args)`。无返回值的普通 CUDA 内核借用当前设备上由 Torch 分配的连续张量。每批在调用流与 Forge 默认流间建立双向依赖。调用方负责打包、自动微分和保存反向所需状态。不支持的布局和图捕获会报错。

Forge 指针写入不会更新 Torch 版本计数。反向所需的字节在最后一次使用前须保持只读，包括无梯度输入与其别名。详见[何时可以复用存储](zero_copy_interop.zh.md#什么时候能再次写入视图)。

### `ti.interop.torch_cuda_saved_values(*, snapshot=())`

用在 Torch 前向操作周围，保护反向所需的 CUDA 存储。默认借用，只有命中显式指定缓冲区的保存值才会复制。用返回对象的 `consume()` 或 `consume(pipeline=pipe)` 交接反向读取。用 `reads=(late,)` 在同一阶段借用后到的标签或上游梯度。额外输入只在该阶段读取，不会加入保存值快照。Python JIT Graph 提交会检查当前绑定中的潜在写入。等待执行票据不会解除保存值保护。见[保存值和流依赖](zero_copy_interop.zh.md#自动保护反向所需的值)。

### `ti.interop.torch_cuda_view(array)`

为合格的 Forge CUDA ndarray 创建固定的 Torch 别名，绑定原分配，不复制数据。准备视图不安排流等待。非默认流请配合交接作用域，存储替换后重新准备。见[生命周期和支持范围](zero_copy_interop.zh.md#用-torch-处理-forge-自有数组)。

### `ti.interop.torch_cuda_access(*tensors)`

在普通 Forge CUDA 提交之间使用 Torch 消费结果。可传入 Torch 张量、已准备的 Forge 视图或合格的原生数组。若包含原生数组，进入时按参数顺序返回 Torch 张量元组。把全部外部工作提交到当前 Torch 流。退出作用域时，后续 Forge 工作等待该流，包括异常退出前已提交的工作。

### `ti.interop.torch_cuda_pipeline()`

在一个作用域内按张量字节范围安排跨流等待。使用 `pipe.launch_batch(commands)` 提交严格借用的内核，`pipe.apply(operation, *inputs)` 接收只读 Torch 算子新分配的单个张量，`pipe.access(reads=(), writes=())` 声明已有缓冲区的访问。退出时将完成依赖交给 Forge 和调用流。见[分阶段提交示例与限制](zero_copy_interop.zh.md#只在数据冲突时等待外部阶段)。

### `ti.interop.from_external(source, *, provider=None, element_shape=(), access="readwrite", copy=False)`

Provider-neutral managed-tensor 入口。当前 `provider=None` 与
`provider="dlpack"` 都委托给和 `from_dlpack()` 相同的严格实现。传入已有且仍打开的
`ExternalDenseView` 会返回原 view；不允许同时要求 reinterpretation。

### `ti.interop.import_external_allocation(provider, memory_handle, **options)`

通过合格 provider 导入 raw external allocation。当前 `"vulkan_cuda"` provider 要求
`arch=ti.cuda`、Vulkan 导出的 dedicated buffer allocation、byte size、16-byte
physical-device UUID，以及一对 binary-semaphore handle。Windows 接受
`opaque_win32`，Linux 接受 `opaque_fd`。可以通过 `allow_unsynchronized=True`
显式选择 caller-synchronized import；不存在 copy fallback。

返回的 `VulkanCudaExternalAllocation` 通过
`allocation.view(dtype=..., shape=..., element_shape=(), offset_bytes=0)` 创建
compact AOS typed-offset view。多个 view 共享一次 Graph access epoch。
`import_vulkan_cuda_allocation()` 保留为 provider-specific 兼容名称；
`current_cuda_device_uuid()` 返回当前 CUDA device 的 16-byte UUID。

### `ti.interop.prepare_readback(sources, *, slots=3, delivery="latest")`

为 CPU、CUDA 或 Vulkan 创建有界读回流。`slots` 为 1 至 256 的整数，默认值为 3。接受紧凑 ndarray、标量、向量、矩阵 Field，
也可用 `(source, rows)` 固定选择一维来源的部分位置。建议用 `with` 管理生命周期。
`submit(before_capture=None)` 仅在允许采集时才调用可选的无参回调。默认模式可以跳过采样，
`poll()` 取走最新完成的 `ReadbackSnapshot(index, values)` 或返回 `None`。
用 `delivery="ordered"` 逐包取回时，`poll()` 只检查队首，`wait_next()` 等待队首或在空队列返回 `None`。
满槽会抛出 `BufferError`，须先取走一个包再重试同一步。关闭前取完全部结果或显式 `close(discard=True)`。
用 `stats()` 查看交付情况。
详见[允许延迟的批量读回](zero_copy_interop.zh.md#允许延迟的批量读回)。

同类型、长度接近的 3 至 8 列标量或短向量 Field 可以合并采集。
支持固定步长切片（含逆序）或各列共享的索引序列，保留原顺序和重复行。依赖每一步结果的求解决策应独立执行，避免因观测跳帧而漏判。

### `ti.interop.readback_batch(sources)`

在当前 Vulkan 计算队列上为一组紧密排列的 ndarray 创建快照，返回 `ReadbackTicket`。
`done()` 查询 GPU 完成状态。`wait()` 按输入顺序返回 NumPy 数组元组。应用可以在后续工作提交后再消费快照。
通过 `capabilities()["providers"]["vulkan_readback"]["available"]` 查询能力。

### `ti.interop.TorchVulkanBuffer(dtype, shape, *, device=None, graphics=False)`

创建由 Vulkan 持有的专用共享分配。Vulkan kernel 接收 `buffer.ndarray`，
Torch 在 `with buffer.torch_access(stream) as tensor` 内使用同一份显存。
可用上下文管理器或 `close()` 释放。硬件预检使用
`capabilities()["providers"]["torch_vulkan"]["candidate"]`，创建时还会校验外部句柄、设备 UUID 和 CUDA context。

分配共享顶点、索引、uniform、shader storage、间接命令或绘制计数缓冲时，指定 `graphics=True`。
Forge 图形 pass 及其绑定的 Graph 可直接接收 `buffer.ndarray`。Torch 访问域会让所选 CUDA 流等待先前的
图形写入，并让后续 Forge 绘制等待该 CUDA 流的写入。同一组可混用图形和计算缓冲。
设备预检使用 `capabilities()["providers"]["torch_vulkan"]["graphics_buffers"]`。参与工作的其他 Torch
流须在退出访问域前汇合到所选流。独立 AOT 包保存图形 pass，回放时由 runtime 提供绑定，Torch 访问域由应用管理。

### `ti.interop.torch_access(buffers, stream=None)`

把同一 Vulkan Program、同一 CUDA 设备上的多个 `TorchVulkanBuffer` 交给一条 eager CUDA 流。每个缓冲区须处于打开状态且只出现一次。上下文按输入顺序返回张量元组，每个缓冲区分别记录所有权屏障，整组在每个方向共用一次发信号和一次等待。已被其他访问域占用的缓冲区会报错。退出前须让所选流等待其他参与计算的 CUDA 流。`torch_vulkan` 的 `grouped_access` 字段报告当前绑定是否提供此接口。

### `ti.interop.capabilities()`

保留 schema-v1 顶层 DLPack 字段，同时新增 `interop_schema_version=2` 和
`providers` map。各 provider record 会报告 availability、可接受的 handle/layout、
synchronization mode、Graph access epoch 与严格 copy-fallback policy。

既有 NumPy、PyTorch、Paddle kernel 参数签名保持支持。显式 interop API 是严格合同；历史 adapter 保留已有 fallback 行为。完整支持矩阵与同步合同见 [Dense Storage 零拷贝与互操作](zero_copy_interop.zh.md)。

### `ti.compile_kernels(kernels)`

位置：`taichi_forge.lang.misc`，导出为 `ti.compile_kernels`。

在热循环之前 materialize 并提交一组 kernel specialization。

```python
ti.compile_kernels([
    init_kernel,
    (step_kernel, (positions, velocities, dt)),
    (render_kernel, (frame,), {"exposure": 1.0}),
])
```

参数：

| 参数 | 含义 |
| --- | --- |
| `kernels` | 由 `kernel`、`(kernel, args)` 或 `(kernel, args, kwargs)` 组成的 iterable。`args` 必须是 tuple/list，`kwargs` 必须是 dict。 |

返回：提交的 kernel specialization 数量。

局限：

- Python frontend 仍在调用线程上 materialize specialization，因为 AST
  transform 会修改 frontend runtime 状态。
- 参数决定 specialization 和 cache key。
- 复用范围受当前 runtime、arch、编译选项、源码 hash 和后端 cache 分区约束。

别名：`ti.parallel_compile(kernels)`。

### 扩展的 `ti.ad.FwdMode` field seed

Taichi Forge 0.6.0 允许把一个 dense `ScalarField`、`VectorField` 或
`MatrixField` 作为 `param` 参数组；该 field 必须具有 dual storage。`seed` 可以是：

- shape 为 `param.shape + element_shape` 的 array；scalar、vector、matrix field 的
  `element_shape` 分别是 `()`、`(n,)`、`(n, m)`；或
- 元素总数相同的一维 sequence，按 C row-major 顺序解释，field index 位于 element
  index 之前。

这一 host 合同对 AoS/SoA placement 相同，并覆盖 0D 与 ND field。只有整个参数组恰好包含
一个 scalar value 时才提供默认 seed。每个 `FwdMode` context 仍只接受一个参数组；多个
参数组应分别运行多个 context。loss entry 仍须为 scalar field。

kernel 可以读取 NumPy／`ti.ndarray` 的标量、向量、矩阵系数；这些输入相对于
`param` field 的切向量为零，field 的导数链照常传播。数组的 reverse `.grad` 不充当
forward dual。实数外部数组的可写中间量仍不支持前向 AD，应使用带 dual 的 field；
整数外部索引和输出无需 dual。外部系数修复共用于 CPU／CUDA／Vulkan，当前新增
执行证据为 CPU，见[迁移说明](python_array_migration.zh.md)。

### 自动微分阶数边界

一阶前向和反向微分对 `floor`、`ceil`、原生 `round` 采用零导数，
对 `fract(x) = x - floor(x)` 采用单位导数。跳变点也使用这一计算约定，
该处不存在普通导数。比较、逻辑掩码和用于读取符号位的整数位视图不传递切向量，
选中分支的数值仍可求导。
除法导数复用原商，`atan2` 按输入最大绝对值缩放后求导。分母为零及
`atan2(0, 0)` 没有定义。

Forge 当前支持通过 `ti.ad.Tape()` 或手工 `kernel.grad()` 执行一阶 reverse AD，并支持
通过 `ti.ad.FwdMode()` 执行一阶 forward AD；CPU、CUDA、Vulkan 上的一阶 forward/reverse
结果均通过有限差分回归验证。

任意高阶 AD 不属于当前合同。嵌套或并发的 Tape/FwdMode context、Tape 内调用
`kernel.grad()`，以及 FwdMode 内调用 `kernel.grad()` 所构成的 forward-on-reverse，都会在
编译或提交不受支持的操作前抛出 `TaichiRuntimeError`。Tape 正文若抛出异常，只清理状态，
不会对不完整 primal trace 执行 adjoint。非静态 `if` 或 loop 内的动态 `return` 仍是前端
错误；编译期 `ti.static` 特化不代表提供通用高阶控制流保证。显式 gradient Graph 仍属于
手工管理的一阶操作，必须在 automatic AD context 外运行。

### <code>ti.types.rw_texture</code> 的整数值类型

Vulkan storage image 的 load/store 现在按声明格式的 shader-visible sampled type 工作：

| 格式族 | <code>load()</code> 元素类型 | <code>store()</code> 要求的元素类型 |
| --- | --- | --- |
| r16u、rg16u、rgba16u、r32u、rg32u、rgba32u | <code>ti.u32</code> | <code>ti.u32</code> |
| r16i、rg16i、rgba16i、r32i、rg32i、rgba32i | <code>ti.i32</code> | <code>ti.i32</code> |
| 已支持的 normalized 与 floating-point 格式 | <code>ti.f32</code> | <code>ti.f32</code> |

这里的 32-bit 类型是 shader ABI，不会改变 image 的物理通道宽度；写入 16-bit image 的值
仍须落在对应格式可表示的范围内。三通道 RGB storage image 不属于本合同。

### 参数与量化类型边界

- ndarray tensor element 只支持 scalar、rank-1 vector 和 rank-2 matrix。任意 rank tensor
  element 会在普通 kernel annotation、Graph 和低层 Graph Arg 入口统一拒绝，不会进入 backend
  编译。StructNdarray 受普通 kernel 支持，但当前序列化 Graph schema 尚不支持。
- quant integer/fixed-point width 范围为 `[1, 32]`。quant float exponent width 范围为
  `[1, 8]`；significand field 在 signed 时最多 24 bits、unsigned 时最多 23 bits，compute type
  必须是 `ti.f32`。不支持 `ti.f64` quant-float/shared-exponent 合同。
- 外部 NumPy/Torch array 必须 contiguous。C-contiguous value 直接使用；Fortran-contiguous
  NumPy array 走显式 copy/copy-back adapter；任意 stride view 会在进入 backend
  `TI_NOT_IMPLEMENTED` 路径之前明确拒绝。
- Graph sampled texture 会校验 dimension；Graph RWTexture 会在编译前同时校验 dimension 与
  format 是否匹配 kernel annotation。

### `ti.compile_profile(clear_on_enter=True)`

位置：`taichi_forge.tools.compile_profile`，导出为 `ti.compile_profile`。返回类型也导出为
`ti.CompileProfile`。

用于编译耗时分析的 context manager。

```python
with ti.compile_profile() as prof:
    ti.compile_kernels([(step_kernel, (x, y))])

prof.dump_csv("compile.csv")
prof.dump_chrome_trace("compile.json")
```

参数：

| 参数 | 含义 |
| --- | --- |
| `clear_on_enter` | 进入 context 时清空已有编译计时记录。 |

常用方法：

| 方法 | 含义 |
| --- | --- |
| `dump_csv(path)` | 导出 C++ 编译计时 CSV。 |
| `dump_chrome_trace(path)` | 导出 Chrome trace JSON。 |
| `python_events()` | 返回 Python 侧编译事件。 |
| `dump_python_csv(path)` | 导出 Python 侧编译事件 CSV。 |
| `records(include_cpp=True, include_python=True)` | 返回合并后的计时记录。 |
| `top_n(n=10, include_python=True)` | 返回耗时最大的记录。 |

局限：

- 这是开发和诊断 API，不适合保留在热循环中。
- C++ pass 级计时的可见性依赖当前 runtime 构建。
- profiling 开启时，SNode tree add/destroy 会记录粗粒度 lifecycle-lock、backend
  materialization/synchronization/resource-release、executable retirement 与 kernel-definition
  retirement scope。它们是诊断阶段边界，不是稳定的 per-pass ABI 名称。

### 核内补偿更新与受检写回

`x, carry = ti.math.compensated_add(x, dx, carry)` 更新 f32 标量或向量。
余量初值为零，与主值一同保存、恢复和重置。先加 `x` 和 `dx`，再合入余量，
使正反两步抵消后仍能保留微小增量。例如从 `1` 开始，加 `2**-26` 再减 `1`，
结果为 `2**-26`。输入和中间结果应为有限值，次正规数行为遵循设备设置。

`ti.math.isfinite(x)` 逐分量检查浮点指数位。
`value, ok = ti.math.checked_update(previous, candidate, lower, upper)`
在所有分量均有限且位于闭区间内时接受整个标量或向量。拒绝时返回原值。
关联余量只在接受时更新。

可选第五个参数 `rejected` 为零维 i32 ndarray，用于汇总各行的拒绝原因。
每次试算前将 `rejected[None]` 清零。失败的行以原子按位或累积状态，越界置 1，非有限置 2。
单独的 NaN 置 2，越界的无穷值同时置两位。在并行循环结束后检查状态。调用方负责快照与整步回滚。

行间独立时可参考[受检更新基准](../../benchmarks/graph_checked_update.py)中的 `guarded`，
逐行备份并更新，成功时恢复循环长度为零。若行间有读写依赖，应在写入前完成整份快照。
块内求和与极值见[协作计算](cooperative.md)。

## `taichi_forge.runtime`

可通过 `ti.runtime` 使用运行时可观测性 API。startup 归因在 `ti.init()` 前即可使用；
Program statistics 与 capability 则要求 active Program。这些接口不改变 kernel、Graph 或
submission 语义。

### `ti.runtime.configure_startup_profile()` 与 `startup_profile()`

startup profiling 默认关闭。在 import 前设置 `TI_STARTUP_PROFILE=1`，可覆盖 Python import、
split-runtime 搜索/加载、pybind import 与 runtime-bitcode 配置。也可调用
`ti.runtime.configure_startup_profile(True, clear=True)` 或传入
`ti.init(startup_profile=True)`，归因后续 init phase。不可变 schema-v1 snapshot 包含有序
timestamp event，以及 reset、configuration、backend selection、Program creation、runtime
materialization 与 primitive-capability registration 的配对 phase duration。

关闭路径不读取时钟。该 profiler 是低频诊断工具，不是 steady-state kernel/Graph tracer；package
import 后才启用时无法重建 import 或 native-loader 时间。`startup_profile()` 不要求 CUDA driver
或 active Program。

### `ti.runtime.fault_snapshot()`

返回当前 Program 的不可变首次故障状态：`state`、`first_fatal_faults`、
`rejected_submissions` 和可选的 `first_fault`（`backend`、`backend_code`、
`sequence`、`operation`、`message`）。记录支持 `dataclasses.asdict`。
查询只读取已有的 Host 故障域，不调用设备、不等待，也不要求新工作准入。
关闭阶段判断致命故障后是否可以同步时使用此查询；完整 `stats()` 可能访问已拒绝
故障 Program 的资源。该查询不会恢复后端，也不会允许继续提交。

### `ti.runtime.submit_pending()`

一组普通 kernel 录制结束、CPU 接下来要做独立工作时，可以从主机调用这个接口。
Vulkan 会将待提交的计算命令列表连同原有屏障和队列依赖一起发出，实际提交时返回 `True`。
CPU、CUDA、空列表或正在执行的提交批次返回 `False`。其他线程占用提交边界或正在重置运行时时，
也可以放弃本次提示。调用前需要 `ti.init()`。结果完成和缓冲所有权继续由原有凭据、流间移交或
`ti.sync()` 确认。

```python
transform(src, tmp)
ti.runtime.submit_pending()
gain = prepare_gain_on_cpu(host_inputs)
finish(tmp, dst, gain)
```

Forge 在复用既有定义失败、即将编译新的 JIT 特化时也会尝试提前提交。热启动和 AOT 导出沿用原有批处理。
相邻的小 kernel 适合留在同一批次中。GPU 尚有足够的计算量、主机又有独立准备工作时，前移提交才有明显收益。

在 RTX 5090、Python 3.14 上，以 262,144 个元素的 GPU 变换、CPU 频谱计算和第二个 GPU kernel
组成一个完整步骤。每个元素迭代 32,768 次时，步骤耗时从 3.765 ms 降至 2.484 ms。
迭代 144 次时，同一对照为 1.478 和 1.547 ms。每项取正反序两个独立进程的步骤中位数均值。
可用 `python benchmarks/runtime_early_submit_bench.py early --rounds 32768` 复测，再以 `deferred`
启动新进程取得对照。

### `ti.runtime.stats()`

返回不可变的 `RuntimeStatistics` snapshot：

```python
snapshot = ti.runtime.stats()
print(snapshot.backend, snapshot.program_domain)
print(snapshot.submission.kernel_submissions)
print(snapshot.memory.device_raw_bytes)
```

statistics schema v2 按 submission、synchronization、memory、transfer、Graph、
display、first-fault 和 trace 分组。counter 在一个 Program generation 内累计；
之后执行 `ti.reset()` 不会改变已经取得的 snapshot。新 Program 使用不同的
`program_domain` 和全新的 Program-owned counter。

当 active backend 或当前构建无法观测某项可选 measurement 时，该字段为 `None`；
零表示该测量可用，但没有观察到活动。尤其不要把不可用的 device-memory 或 backend
wait 数据转换成“实测为零”。读取 snapshot 不会有意等待 GPU 完成。

`snapshot.memory.host_allocator` 是 process-owned host pool snapshot：

| 字段 | 含义 |
| --- | --- |
| `requested_live_bytes`、`peak_requested_live_bytes` | 尚未通过 pool release 的请求字节及其 lifetime peak；不是 RSS。 |
| `reserved_bytes`、`committed_bytes` | 当前 OS mapping 大小；Windows reserve+commit 下两者相等。Linux anonymous mapping 的 residency 需要 OS RSS/page 查询，因此 committed 返回 `None`。 |
| `capacity_bytes`、`used_bytes`、`available_bytes` | allocator 拥有的容量、包含 alignment 的 bump-cursor 消耗，以及仍可分配的尾部。 |
| `alignment_waste_bytes`、`unreclaimed_released_bytes`、`wasted_bytes` | 对齐损耗、当前策略无法复用的已释放 slab 字节及两者之和。 |
| `*_chunk_count` | 当前总数、adaptive slab、请求大于下一 slab 的 large mapping 和 exclusive mapping 数。 |
| `peak_reserved_bytes`、`peak_used_bytes`、`peak_wasted_bytes`、`peak_chunk_count` | 所属 host pool 的 lifetime peak；LLVM 执行器退休后，下一执行器重新计数。 |

旧的 flat `host_requested_live_bytes`、`host_raw_bytes` 与
`host_capacity_bytes` 保留为兼容 alias；新测量代码应优先使用
`host_allocator`。`ti.tools.memory_pool_stats()` 在旧 dictionary 中公开相同
host 值；它仍是诊断 snapshot，不是 reset 或 allocator-control API。
LLVM host 统计仅覆盖当前执行器，不包含独立 AOT runtime；非 LLVM 路径继续使用
legacy host pool 的统计范围。跨 reset 比较时，应区分 owner 与 pool 的生命周期。

默认 host policy 按实际请求和对齐选择首个可复用 slab，从一页起按需翻倍，保留原
16 MiB 初始 slab 边界；后续 slab 按几何级数增长到既有 1 GiB 单 slab 边界。大于
下一 slab 的单次请求使用按请求大小并包含必要对齐空间的 large mapping，且不推进后续
小请求的增长序列。


#### 内存增长与所有权边界

当前 runtime 对其持有的长期状态执行以下有界合同：

- non-exclusive host allocator chunk 的有效请求全部 release 后，OS mapping 会被解除；
  部分仍存活的 chunk 不会为了降低 RSS 而使指针失效。
- Python kernel specialization 默认每个 Program generation 最多驻留 1024 个，可通过
  `ti.init(kernel_specialization_limit=...)` 设置正整数预算。达到预算后，已编译路径继续
  可用；只拒绝新的 specialization。`ti.reset()` 建立新的 Program generation 和预算。
  销毁 SNodeTree 并完成 runtime/backend owner 退役后，未被 pin 的 generation binding
  会返还该预算。CPU/CUDA/Vulkan 上，同一个 Python kernel 的直接 root-dense Field
  template 在 layout、dtype、runtime-local place、编译策略和 native 依赖集合全部匹配时，
  可跨 serial tree generation 复用 executable；新代只创建已验证的 binding。
  pointer/bitmasked/dynamic/hash SNode、隐藏 field capture、grad/dual、data-oriented
  template 以及不匹配 layout 继续 fail closed 并按 generation 编译。stale Graph lease
  在释放前 pin 住旧 executable，但绝不自动 retarget 到新 generation。
- 临时源码 LRU、compile/timeline trace 与 kernel-profiler raw history 都有固定容量；容量
  用尽时采用淘汰、drop 计数或明确错误，不进行无界扩容。需要长期 profiler 时应定期调用
  `ti.profiler.clear_kernel_profiler_info()`。
- 已销毁 SNodeTree 的执行状态在安全同步边界回收，Python runtime object registry 不强持有
  已死亡 wrapper；每周版本检查线程每个 Python 进程最多启动一次。

SNodeTree lifecycle churn 和真正产生 executable 的 kernel churn 是两个独立合同。
反复 create/destroy 且 peak live topology 有界时，tree slot 会复用，tree metadata 保持有界。
上述 root-dense 交集还会把编译基数收缩到 unique kernel/layout，而不是历史 generation 数；
unsupported 交集仍会重复 frontend/backend 编译。
生命周期 telemetry 会区分历史 materialization、resident specialization、template hit、
binding create、reclaim、retired/pinned handle 和 budget rejection。

普通 `ti.init()`、kernel、Graph 和 UI runtime 使用进程内 worker thread，不启动持久 helper
subprocess。`ti` CLI、诊断工具、source builder 或应用显式创建的子进程属于调用方可见的
独立操作；应用仍须管理自己创建的 multiprocessing worker。

“有界”不等于 RSS 恒定。活跃 field/ndarray/Graph、仍有 live allocation 的 chunk、driver
context/pool 高水位和用户选择的 specialization 数量仍占用内存；磁盘 offline cache 也不是
host RSS。判断泄漏时应同时观察 `requested_live_bytes`、当前/峰值 chunk 统计、OS RSS 及应用
对象生命周期，而不是只看进程曾达到的峰值。

### `ti.runtime.capabilities()`

返回 active Program 的不可变 `RuntimeCapabilities`。它说明当前实现是否提供有界
trace、Chrome trace 导出、backend wait/lock telemetry、device-memory telemetry 和
CUDA mempool telemetry。它不是硬件 feature query，也不预测某个算法或 kernel 是否受支持。

### `ti.runtime.trace(path, *, max_threads=16, events_per_thread=4096)`

创建一次性 context manager，记录有界的 host-side runtime event，并导出
Chrome/Perfetto 兼容 JSON：

```python
with ti.runtime.trace("runtime.json") as trace:
    graph.run(arguments)
    render_kernel(frame)

print(trace.summary.recorded_events, trace.summary.dropped_events)
```

trace 默认关闭。启用的 session 一次分配固定的
`max_threads * events_per_thread` event buffer；容量耗尽时不会扩容或阻塞。
最多允许 64 个 thread shard 和 1,048,576 个总 event。无法取得 shard 的线程和超出
容量的 event 都累计到 `dropped_events`。

事件覆盖主机准备、Kernel 和 Graph 调用、受跟踪的原生方法、ndarray 生命周期、
完成凭证创建、同步与批量传输。区分区间 `X` 和时点 `i`。可以用
`ti.runtime.trace_tag(text)` 在本地核对 32 位标记。建议限制跟踪窗口以控制扰动。

一个 Python 进程同一时间只允许一个 runtime trace context；nested/concurrent context
会被拒绝。context 会优先保留 workload exception，同时仍尝试 stop/export。若 context
内执行 `ti.reset()`，最终导出的仍是进入时的 Program generation；之后新初始化
Program 上的工作不会混入该 session。

旧有 `ti.compile_profile()` 和 C++ timeline 拥有不同 owner、schema 与用途：
compile profiling 测量编译，`ti.runtime.trace()` 测量有界 runtime host event。
Program 上以 `_runtime_` 开头的 private method 是实现细节，不属于公开 API。

### `ti.runtime.diagnostic_report(*, tasks=(), ticket=None, error=None, collect_profiler=False, include_sensitive=False)`

返回可写成 JSON 的当前 Program 报告。可选的 `ticket` 提供 JIT 提交域和序号，不轮询或等待。可传入事先获取的任务清单。文件散列按需计算，
默认隐藏应用文本并跳过分析器查询。独立 Runtime 用户可以调用
`rt.diagnostic_report(artifact=path, error=exc)`。

### `ti.profiler.kernel_profiler_summary(*, include_names=False, include_records=False)`

按名称汇总已记录的区间并返回覆盖情况。`include_records` 另附各区间。空记录的 `sum_ms` 为 `None`，检查 `window_state`。收集可能等待。解读未经放大的累计时间前，
请核对时间域和缺失原因。详见[执行诊断与计时](execution_diagnostics.zh.md)。

### CPU scheduler telemetry

`ti.profiler.set_cpu_scheduler_telemetry(True, reset=True)` 会为 CPU ThreadPool
开启一个显式诊断窗口；使用 `ti.profiler.query_cpu_scheduler_telemetry()` 查询，设置为
`False` 即关闭。schema-v1 mapping 报告 submitted/completed/queued job、请求与完成的 chunk、
requested/joined worker、underfilled 与 nested-serial job、异常、最大 queue/thread occupancy，
以及累计的 queue、execution 和 submitter-wait 纳秒数。

telemetry 默认关闭。关闭时 scheduler 热路径每次 ThreadPool invocation 只执行一次 relaxed
flag load，不读取时钟，也不更新逐 chunk counter。开启后的开销是有意且可观测的，因此只适合
有限的 CPU 诊断窗口，不应作为持续生产监控。reset 返回此前的 counter window；若与 active
job 并发发生，它只是诊断边界，不保证 transaction 式事件切分。该接口不会改变 thread
admission，也不会推断 NUMA/CCD topology。

### `ti.real_func(fn)`

位置：`taichi_forge.lang.kernel_impl`，导出为 `ti.real_func`。

将 Taichi function 编译为真实可调用函数，而不是像 `@ti.func` 一样总是内联。

```python
@ti.real_func
def bsdf_eval(normal: ti.types.vector(3, ti.f32), wi: ti.types.vector(3, ti.f32)):
    return max(0.0, normal.dot(wi))
```

参数：一个使用 Taichi function 语法的 Python 函数。

局限：

- 主要用于降低大型重复函数造成的编译压力，不是通用运行时加速开关。
- 当前支持偏 LLVM 路径，且不支持 autodiff。
- `ti.experimental.real_func` 仍作为 deprecated alias 存在。新代码应使用
  `ti.real_func`。

## `taichi_forge.algorithms`

调用方式：

```python
import taichi_forge as ti

ti.algorithms.reduce(...)
```

这些 API 是 Python scope 的 native primitive，不能在 `@ti.kernel` 或
`@ti.func` 内直接调用。当当前后端和输入布局支持 native path 时，它们直接调用
CUDA device API、native Vulkan 代码 / shader 或 native CPU/C++ 实现；否则，
已支持的路线会回退到 Taichi helper kernel。

### CompileIQ 边界（0.6.3）

算法模块不提供独立 CompileIQ 搜索 API。通过 `definition.search_recipes(...)`
搜索完整 Graph recipe；普通 primitive 保留显式 method 与 `auto` 合同。
完整流程见[搜索、报告与复用](graph_recipe_integration.zh.md)。

### Primitive capability 查询

| API | 返回 | 合同 |
| --- | --- | --- |
| `primitive_capability(name)` | `PrimitiveCapability` | 单个 family 的静态不可变 schema-v1 合同；可在 `ti.init()` 前调用。 |
| `primitive_capabilities()` | `PrimitiveCapability` tuple | 按稳定 catalog 顺序返回当前全部 family。 |
| `resolve_primitive_capability(name)` | `ResolvedPrimitiveCapability` | 当前 Program/backend 的 provider 解析；要求已调用 `ti.init()`。 |

`PrimitiveCapability` 公开 `schema_version`、`name`、`entry_points`、
聚合 `dtypes/ranks/layouts/storages`、按 role 划分的 `operands`、`methods`、
`stability`、`determinism`、`atomic_order_dependent`、`ad`、
`graph_replay`、`aot`、`workspace` 与 `fallback`。
`PrimitiveOperandCapability` 公开 name、access mode、dtype/rank/layout/storage
tuple 以及机器可读 constraint；`PrimitiveMethodCapability` 公开 method 名、后端集合、
provider probe、实现类型，以及最终支持是否依赖具体输入。

每个 `ResolvedPrimitiveMethod` 都提供 `program_available`。它只表示 provider
层是否可用，不代替具体请求校验；真实操作仍会在写入前检查 dtype、shape、layout、
storage、device feature 和 workspace capacity。返回的 dataclass 都是 frozen snapshot。

automatic AD 行为也属于 descriptor。Tape 保持既有“完整 primal + adjoint”门控；
FwdMode 对 transform、reduce-sum、gather、scatter、scatter-add 使用已验证的 helper
kernel fallback，scan 与 grouped-reduce 明确拒绝；离散/不可微 family 会在写入前
拒绝 automatic AD。完整矩阵见 [Native 算法](native_algorithms.zh.md)。

### Sort

#### `ti.algorithms.sort(keys, values=None, *, stable=True, descending=False, method="auto", precision="exact", workspace=None)`

用于 1D key 数组的稳定排序调度器，可选携带 value payload。

参数：

| 参数 | 含义 |
| --- | --- |
| `keys` | 1D ndarray、dense field 或已支持的 member view。 |
| `values` | 可选 payload 数组，长度需匹配。 |
| `stable` | 要求稳定排序。 |
| `descending` | 在选定 method 支持时按降序排序。 |
| `method` | `"auto"`，或显式后端路线，例如 legacy、CPU native、CUDA native、Vulkan native 等。 |
| `precision` | 排序精度策略。`"exact"` 是可移植默认值。 |
| `workspace` | 可选 `SortWorkspace`，用于重复调用复用。 |

局限：

- method 支持取决于 arch、dtype 和输入布局。
- 某些显式 native method 可能拒绝不支持的 dtype、降序或非连续输入。
- vanilla 兼容的 `parallel_sort()` 入口仍然保留。

#### `ti.algorithms.sort_by_key(key_parts, values=None, *, stable=True, order="lexicographic", method="auto", workspace=None)`

按一个或多个 key 数组排序。

局限：

- 当前只支持 `order="lexicographic"`。
- key part 必须是长度匹配的 1D scalar 数组。
- 整个 StructNdarray 不作为 sort key；已支持 native path 可接受 member view。

#### `ti.algorithms.prepare_sort(keys, values=None, *, nan_policy="last")`

返回 `PreparedSortPlan`，提供 `run()`、`record()`、`report()`、幂等 `close()` 及上下文管理。
固定紧凑、自然对齐的一维 CPU/CUDA/Vulkan 标量存储在不执行排序的情况下完成验证，随后可原位更新内容。
工作区按需分配，分别由 CPU plan 或 GPU Program arena 持有。recording 是 runtime-ordered Graph action，不是可 capture 的 CUDA
sort。dtype、对齐、NaN 策略和生命周期边界见 [prepared sort](native_algorithms.zh.md#prepared-sort063)。

#### `ti.algorithms.prepare_compact(values, flags, output, count)`
#### `ti.algorithms.prepare_compact_columns(columns, flags, count)`

多列版本（0.7.0）冻结非空 `(values, output)` 配对序列，共用一次 flag 扫描与设备 count。
列可使用不同的记录类型，各输入容量与 flags 一致；输出尾部未定义。直接执行、根 Graph
recording 和 AOT 导出共用已有描述，workspace 所有权和 capture 限制保持不变。

返回 `PreparedCompactPlan`，对固定 CUDA/Vulkan dense 绑定按非零 i32 flags 稳定筛选；支持 32/64 位分量的
标量、向量、矩阵 record，计数留在设备。准备不执行数学操作。

#### `ti.algorithms.prepare_unique(values, output, count, *, size=None)`
#### `ti.algorithms.prepare_unique_by_key(keys, values, unique_keys, unique_values, count, *, size=None)`

返回 `PreparedUniquePlan`，保留连续整数 key 段的首项/首 payload，不排序。`size` 在准备时固定；key/payload
共用一次 native 前缀计算。plan 拥有私有 flags，在 root Graph 展开为执行 action，不承诺整操作 capture，也不
支持结构化控制节点。两类 plan 均提供上述 prepared 生命周期；完整存储、输出前缀、显存与 recording 边界见
[prepared compact/unique](native_algorithms.zh.md#prepared-compact-与连续-unique063)。

### Prefix Sum

#### `ti.algorithms.PrefixSumExecutor(length).run(input_arr)`

对 `input_arr` 做 inclusive in-place prefix sum。

参数：

| 参数 | 含义 |
| --- | --- |
| `length` | executor 处理的元素数量，构造时固定。 |
| `input_arr` | 1D numeric input/output 数组、dense field 或已支持的 member view。 |

局限：

- native scan path 在 CPU、CUDA、Vulkan 上按 runtime primitive 可用性启用。
- native numeric 输入支持常见 scalar integer / float 类型。
- field helper fallback 的 dtype 覆盖更窄。

### 设备端有效前缀组合

#### `ti.algorithms.device_prefix(values, extent, *, workspace=None)`

`DevicePrefix` 将固定容量的一维 scalar ndarray 与 `ti.DeviceExtent` 配对。它的
`compact()`、`scan()`、`reduce()`、`sort()`、`unique()`、
`run_length_encode()`、`grouped_reduce()` 和 `stable_bucket_indices()` 可以把前一操作写在
设备上的有效数量直接交给下一操作，无需在 Python 中读取。

```python
workspace = ti.algorithms.DevicePrefixWorkspace(capacity)
source = ti.algorithms.device_prefix(values, source_extent, workspace=workspace)
active = source.compact(flags, compacted, compacted_extent)
active.sort()
active.scan(scanned)
```

数组的物理容量保持固定，只有 paired extent count 以下的元素具有语义；provider 可以用
neutral value 或 sort sentinel 覆盖 inactive suffix。wrapper 复用已有 CPU/CUDA/Vulkan
primitive provider 与 workspace，并不宣称每个 provider 都只执行 active count。
支持的 scalar dtype 是 `i32/u32/i64/u64/f32/f64`；各操作仍遵守底层 primitive 更窄的
dtype 与语义约束。workspace 可以复用但不可并发共享；`clear()` 释放它持有的 staging
与 child workspace。

`ti.algorithms.DevicePrefixSequence(capacity)` 可把同一组操作记录成一个逻辑 fixed-topology
native Graph node。先用 `sequence.input(values_arg, extent_arg)` 声明 symbolic input，继续
调用返回 prefix 的方法，最后通过 `builder.append_native(sequence)` 追加。每个已记录操作之间
count 都留在 device；runtime 参数仍使用普通 Graph ndarray 名称。sequence 一旦追加并编译就
不可修改，其 workspace 也不能由多个并发 sequence 共享。native node materialization 时会
固定 provider、workspace topology 与 operation routing，因此 steady-state replay 不再重复
operation-kind/provider 判断。`memory_report()` 报告当前/峰值 workspace byte，并确认 replay
allocation 为 0。当前核心 Prefix provider 尚未提供完整的外层 backend command recipe，
因此 `append_native(..., admission="auto")` 会拒绝 fragmented plan；默认显式 admission 保留
诊断用 segmented 路线，其 manifest 与 `physical_plan()` 如实报告 loose helper 和 queue
topology。这一合同不表示 backend Graph recording 或跨 operation kernel fusion。

### 稳定分桶与原下标

下面的例子使用四组、七个 i32 键和长度为 1 的 i32 数组 `total`，直接对有效原下标求和。
后续内核可以遍历 `range(offsets[g], offsets[g + 1])`，按同一张下标表读取多列属性。
每组内都保持本次输入的顺序。

```python
source, target = ti.DeviceExtent(7), ti.DeviceExtent(7)
source.set(7)
offsets, indices = ti.ndarray(ti.i32, 5), ti.ndarray(ti.i32, 7)
result = ti.algorithms.stable_bucket_indices(keys, offsets, indices, target, extent=source)
result.reduce(total)
```

省略 `extent` 时使用全部容量。已有键前缀可调用
`ti.algorithms.device_prefix(keys, source).stable_bucket_indices(offsets, indices, target)`。
`DevicePrefixSequence` 的输入支持同名方法，传入符号参数。JIT 与 AOT 可用
`builder.stable_bucket_indices(keys, offsets, indices, target, extent=source)`。
导出执行计划时通过 `source_bindings` 为固定数组和用到的状态数组命名。

使用存储互不重叠的一维 i32 数组。输入与输出各用独立的 DeviceExtent，两者与键、下标数组容量相同且为正。
G 组需要 G+1 个边界，容量和数组长度须在 i32 正数范围内。首边界为 0，末边界等于实际入桶数，
空组两端边界相同。非法键和未激活的输入尾部不参与，重复键和重复属性保留。输出继承上游溢出信号，
仅丢弃非法键不会触发溢出。下标表尾部保持原样，后续只能消费有效前缀。
CPU、CUDA、Vulkan 上使用单个设备写入者，复用边界数组作游标。不支持自动微分。

原有 `DevicePrefix.bucket_builder` 和录制式同名方法沿用输入长度，跨后端不保证组内顺序。
仅当所有有效输入的键均合法时，才能直接串接返回的前缀。否则按边界消费或使用上面的稳定分桶入口。

运行 `python -m taichi_forge.examples.graph.stable_bucket_indices --arch cpu --archive groups.tcm`，
也可选 `cuda` 或 `vulkan`。第二帧有四个活跃键，实际入桶三个，原下标 [3, 0, 2]，
点 ID [502, 101, 208]，逐组权重和 [0, 0, −2, 3]。

### 按设备下标处理整条向量和矩阵

`device_scatter_sum` 和 `device_gather` 直接接受一维紧凑的标量、向量和矩阵 ndarray。
可以只传一个数组，或用元组混合多列。每列的输入与输出须有相同标量类型和元素维度，矩阵行列顺序也须一致。
例如四项 mat2 仍是四条记录。不要把它当成十六个标量或四项 vec4。
下标与状态仍是标量数组。每个算子内部的绑定须相互分离，数组由当前程序持有。

```python
ops = ti.algorithms  # 录入图时改用 builder
ops.device_scatter_sum(
    (mass, momentum, matrix), indices, (total_mass, total_momentum, total_matrix),
    summed, status, contribution_extent=records, target_extent=targets,
)
ops.device_gather(
    total_matrix, indices, matrices, sampled, gather_status,
    source_extent=summed, index_extent=records,
)
```

上游发布长度后，整批先校验索引。求和按贡献顺序逐分量进行。无效帧清空每一列并发布 [0,1]。
下一次发布有效输入即可恢复。准备时的类型、容量或存储冲突直接报错，不写设备状态。

[混合列示例](../../python/taichi_forge/examples/graph/device_indexed_tensors.py)在两步之间计算速度，
一并取回质量、速度和矩阵。运行 `python -m taichi_forge.examples.graph.device_indexed_tensors --arch cuda --archive records.tcm`。
把对应后端归档交给仅安装配套 Runtime 的环境，运行
[验证脚本](../../tests/python/aot/algorithms/aot_device_indexed_tensors_probe.py)，参数为 `cuda records.tcm`。
独立端用 `runtime.ndarray("i32", 4, element_shape=(2, 2))` 分配四条矩阵记录。

### 按设备端变长下标收集属性

`ti.algorithms.device_gather` 和 `builder.device_gather` 参数相同。可传单个源数组和
输出数组，也可传等长的非空元组或列表。下例声明两列，运行前由上游写入源数据、
下标表以及两份输入长度。

```python
source = ti.DeviceExtent(7)
selected, packed = ti.DeviceExtent(4), ti.DeviceExtent(4)
ids, weights = ti.ndarray(ti.i32, 7), ti.ndarray(ti.f32, 7)
order = ti.ndarray(ti.i32, 4)
out_ids, out_weights = ti.ndarray(ti.i32, 4), ti.ndarray(ti.f32, 4)
status = ti.ndarray(ti.i32, 1)

builder = ti.graph.GraphBuilder()
builder.device_gather(
    (ids, weights), order, (out_ids, out_weights), packed, status,
    source_extent=source, index_extent=selected,
)
```

源和下标各自具有固定正容量和当前有效长度 n、m。每个源列长度等于源容量，
i32 下标表、各输出列长度及输出容量都等于下标容量。所有数组均为存储互不重叠的
一维紧凑 ndarray，包括三份独立的长度状态和长度为 1 的 i32 状态码。
每对输入输出列的元素形状相同，标量类型同为 i32、u32、f32、i64、u64 或 f64。
CPU、CUDA 和 Vulkan 均支持。Vulkan 的 64 位整数需要 shaderInt64，f64 数组还需要
shaderFloat64，导出时通过 `ti.aot.Module(caps=...)` 声明对应能力。

只校验下标表前 m 项，每项都须满足 `0 <= order[j] < n`。允许乱序、重复及 m 大于 n。
校验通过后按列收集，`out[j] = src[order[j]]`，各列尾部补零。
CUDA 和 Vulkan 可并行校验下标。CPU 可根据输出列大小调整收集线程数。
输入保持原样，直至执行完成前不得改写或释放绑定。

| `status[0]` | 含义 | 输出长度状态 | 输出列 |
| --- | --- | --- | --- |
| 0 | 成功，含合法空批 | [m, 0] | 有效前缀和零尾部 |
| 1 | 任一长度非法或上游溢出 | [0, 1] | 全零 |
| 2 | 有效区存在非法下标 | [0, 1] | 全零 |

例如 n 为 4，下标表为 [3, 0, 3, 4]。m 为 3 时取源槽位 3、0、3，末项忽略。
仅把 m 改为 4 就会拒绝整帧，即使源数组物理上存在槽位 4。下一帧由生产者重新发布
合法长度和溢出标志即可恢复。下游应使用输出 `packed`，以区分失败与空批。

[设备分桶示例](../../python/taichi_forge/examples/graph/device_gather.py)同时收集 ID 和权重，
再按原边界归约并用获选槽位取回 ID。通过 `source_bindings` 命名固定数组及三份
`.state`。运行 `python -m taichi_forge.examples.graph.device_gather --arch cpu --archive gather.tcm`，
再将 `cpu gather.tcm` 传给[独立 Runtime 脚本](../../tests/python/aot/algorithms/aot_device_gather_probe.py)。
其他后端分别导出对应归档。固定长度的 `gather` 保持原有语义。

### 按设备端变长下标散射求和

`ti.algorithms.device_scatter_sum` 和 `builder.device_scatter_sum` 参数相同。单列传数组，
多列传等长的非空元组或列表。上游每帧写入贡献、共享的 i32 下标表、贡献数 m 和目标数 n。
下游用独立的 `summed` 作为有效范围。

```python
records, targets, summed = ti.DeviceExtent(4), ti.DeviceExtent(7), ti.DeviceExtent(7)
indices, status = ti.ndarray(ti.i32, 4), ti.ndarray(ti.i32, 1)
mass, momentum = ti.ndarray(ti.f32, 4), ti.ndarray(ti.f32, 4)
total_mass, total_momentum = ti.ndarray(ti.f32, 7), ti.ndarray(ti.f32, 7)

builder = ti.graph.GraphBuilder()
builder.device_scatter_sum(
    (mass, momentum), indices, (total_mass, total_momentum), summed, status,
    contribution_extent=records, target_extent=targets,
)
```

每个贡献列与下标表的正容量均为 M，每个输出列与结果长度的正容量均为 N。
M 和 N 可以不同。各数组都是存储互不重叠的一维紧凑 ndarray，包括三个长度状态和单元素
i32 状态码。提交完成前保持绑定和输入内容稳定。每次提交先校验整批，再按列从零累加。
仅前 m 项参与，允许乱序、重复及 m 大于 n。未命中目标与输出尾部都补零。原有
`scatter_add` 的累加语义保持不变。

| `status[0]` | 判定 | `summed.state` | 结果 |
| --- | --- | --- | --- |
| 0 | 成功，含 m 为零 | [n, 0] | 每个目标收到的各列之和 |
| 1 | 长度不在各自容量内或任一上游溢出 | [0, 1] | 所有列全零 |
| 2 | 前 m 项中有下标不满足 `0 <= indices[j] < n` | [0, 1] | 所有列全零 |

当 n 为零时只有 m 也为零才合法。失败保留上游状态，重新发布合法输入即可恢复。
每对列的元素形状相同，标量类型同为 i32、u32、i64、u64、f32 或 f64。每列由一个设备线程
按记录顺序累加，无需原子加法。所有整数中间和都必须在对应类型范围内，状态码不检测数值溢出。
CUDA 和 Vulkan 可并行校验下标和初始化输出。每列的累加顺序保持不变。
浮点使用原列精度，长序列或相消时应按累计绝对值与项数评估误差。Vulkan 的 64 位
存储要求 shaderInt64，f64 还要求 shaderFloat64，导出时声明相应能力。

[速度示例](../../python/taichi_forge/examples/graph/device_scatter_sum.py)在图内产生下标和贡献，
先按目标汇总质量与动量，再计算速度并用 `device_gather` 取回。下标 [3, 0, 3, 4]，
m=3、n=4 时取回约 [1.8, −2, 1.8]，示例按相对误差 1e−6 核对，零值精确匹配。
m 改为 4 时整批拒绝，n 增至 5 后第四条速度为 −3。
用 `source_bindings` 命名所有固定数组及各长度的 `.state`。
运行 `python -m taichi_forge.examples.graph.device_scatter_sum --arch cpu --archive transfer.tcm`，
再将 `cpu transfer.tcm` 传给[独立 Runtime 脚本](../../tests/python/aot/algorithms/aot_device_scatter_sum_probe.py)。
CUDA 和 Vulkan 分别用对应后端导出与重放。

普通调用 `ti.algorithms.device_scatter_min` 和 `device_scatter_max` 使用与
`device_scatter_sum` 相同的参数，支持单列或多列标量。空目标的浮点结果为 NaN，
整数最小值归约取类型上界，最大值归约取下界。有数值时忽略 NaN，负零小于正零。
非活动尾部和失败帧全部清零。同一目标容量可复用校验内核处理不同长度的索引数组。
更改目标容量仍可能触发编译。

### 用设备端可变边界归约并定位极值

普通入口 `ti.algorithms.device_segmented_reduce` 与
`builder.device_segmented_reduce` 共享标量 sum、min、max。CPU、CUDA 和 Vulkan 都能直接
使用上游写入的长度和分段边界。每次调用读取当前数据，组数由输出长度固定。
普通调用可在同一运行时更换容量和组数。CPU 根据工作量选择串行或并行执行，
切换执行方式时可能首次编译另一份内核。

```python
# values 有 7 项，offsets 有 5 项，extent 是上游发布的 ti.DeviceExtent(7)。
sums, peaks = ti.ndarray(ti.f32, 4), ti.ndarray(ti.f32, 4)
slots = ti.ndarray(ti.i32, 4)
sum_status, max_status = ti.ndarray(ti.i32, 1), ti.ndarray(ti.i32, 1)
ti.algorithms.device_segmented_reduce(values, offsets, sums, sum_status, extent=extent)
ti.algorithms.device_segmented_reduce(
    values, offsets, peaks, max_status, extent=extent, op="max", indices=slots
)
```

普通调用还支持 `op="mean"`（f32/f64，按顺序求和后除以段长）和 `op="sum_sq"`
（在输入精度下逐项平方并累加，整数按位宽回绕）。空段和失败帧的均值为 NaN，
平方和为零。这两项不接收 `indices`。`op="sum"` 还接受元素类型和形状相同的向量或
矩阵记录，逐分量相加，空段和失败帧清零。各段可独立执行，段内保持输入顺序。

标量 `sum`、`min`、`max` 可并行处理独立的段。每段仍由一个线程按输入顺序归约，
无需额外工作区。调度依据后端、段数与容量选择，调用时无需将有效长度读回主机。
复用同一组缓冲区时，可在设备上更新偏移和有效长度。跨越串行与并行调度范围时，
首次使用另一种内核可能产生编译成本。

标量归约使用互不重叠的一维标量数组。输入长度与正容量一致，输入与输出同为
i32、u32、i64、u64、f32 或 f64。容量、组数加一均须能用 i32 表示。
Vulkan 的 64 位整数需要 shaderInt64，f64 数组还需要 shaderFloat64。
导出 f64 图时在 `ti.aot.Module(caps=["spirv_has_int64", "spirv_has_float64"])`
中声明两项能力。固定数组通过 `source_bindings` 命名，包含 `extent.state`。
目标端应保留各数组直到完成票据返回。

偏移为 i32，长度是组数加一，从零开始，单调不减，末项等于有效长度。
相邻边界相同表示空段。只用一组时发布 `[0, n]`。每个段内按输入顺序相加，
整数按位宽回绕，浮点不保证跨设备逐位相同。极值支持 `op="min"` 或 `"max"`，
优先选数值，负零小于正零，并列时取最小的全局输入下标。可选的 i32 数组
`indices` 与输出等长。全 NaN 浮点段的极值为 NaN，下标为 −1。

先检查设备上的 `status[0]`。0 为成功，1 为长度非法或上游溢出，2 为边界非法。
检查整帧通过后才按偏移读取输入。失败时所有组都写入空段结果。空段和为 0，
浮点极值为 NaN，整数取最小值时写类型上界、取最大值时写类型下界，下标为 −1。
归约不会修改输入或清除上游溢出，生产者须为新帧重新发布有效长度和状态。

[分桶和归约示例](../../python/taichi_forge/examples/graph/device_segmented_reduce.py)
将请求从 7 改为 4，第二帧组和为 [0, 0, −2, 3]，获选槽位为 [−1, −1, 0, 1]。
下游仅在成功且槽位非负时通过 `points[order[slot]]` 读取点 ID，得到
[−1, −1, 502, 101]。两项同权时保留靠前的槽位。
运行 `python -m taichi_forge.examples.graph.device_segmented_reduce --arch cpu --archive buckets.tcm`，
再用[独立消费脚本](../../tests/python/aot/algorithms/aot_device_segmented_reduce_probe.py)
传入 `cpu buckets.tcm`。其他后端分别导出对应归档。当前实现由一个设备线程完成每次归约，未针对大规模吞吐调优。

### 根据设备端可变边界计算段内前缀和

普通调用 `ti.algorithms.device_segmented_scan` 和
`builder.device_segmented_scan` 使用相同参数。CPU、CUDA、Vulkan 在每次调用时
读取当前边界和有效长度。默认计算不含当前项的前缀和，传 `inclusive=True` 可包含当前项。
两种形式都会把各段总和写入独立数组。

```python
import numpy as np
import taichi_forge as ti

ti.init(arch=ti.cpu)
values, offsets, starts, totals, status = (ti.ndarray(ti.i32, n) for n in (7, 5, 7, 4, 1))
values.from_numpy(np.array([1, 2, 2, 3, 4, 99, 99], np.int32))
offsets.from_numpy(np.array([0, 2, 4, 5, 5], np.int32))
extent = ti.DeviceExtent(7)
extent.set(5)
ti.algorithms.device_segmented_scan(
    values, offsets, starts, totals, status, extent=extent, segment_capacity=5
)
```

有效起点为 [0, 1, 0, 2, 0]，段总量为 [3, 5, 4, 0]。同一绑定可由设备每帧生成新边界、
数值和有效长度。使用独立的一维数组，数值、前缀和、总量同为 i32 或同为 u32。
输入与前缀和数组长度等于正容量。G 段对应 G 个总量和 G+1 个 i32 边界。
边界从零开始、非降，末边界等于有效长度。允许连续空段。

使用结果前，在设备上检查长度为 1 的 i32 数组 `status[0]`。

| 状态码 | 含义 |
|---|---|
| 0 | 成功。尾部和空段总量为零。 |
| 1 | 长度超出容量范围或上游报告溢出。 |
| 2 | 边界不合法。 |
| 3 | 累加过程将超出整数类型范围。 |
| 4 | 分配模式中记录数为负或段总量超出空间。 |

任何错误都会清零全部前缀和及段总量，保留输入状态。每次提交重新写入状态码，恢复合法数据后
可复用同一绑定。普通有符号求和省略 `segment_capacity`。按组分配时，将它设为每组槽数，
使用不含当前项的前缀和，分配 G 倍槽数的空间。总槽数必须能用 i32 表示。每次相加前检查剩余空间，
只有状态码为零才可按起点写入。

导出 AOT 时用 `source_bindings` 命名固定数组及 `extent.state`。整条链使用独立缓冲区。
既有不可变 `SegmentedLayout` 的方法保持不变。可变边界路径先校验全部边界。不同段可以并行扫描，每段仍按输入顺序累加。不支持自动微分。

运行 `python -m taichi_forge.examples.graph.device_segmented_scan --arch cpu --archive allocate.tcm`，
也可选 `cuda` 或 `vulkan`。示例分桶后取回记录数，按起点写点 ID，再按组对写出的 ID 求和。
某一组空间不足时整帧拒绝分配，后续合法输入可以直接重放。

### 按设备计数稳定展开记录

CPU、CUDA、Vulkan 上的 `ti.algorithms.expand_counts` 和 `builder.expand_counts`
使用相同参数。每次调用读取当帧有效项的需求，按输入顺序共用一段输出空间，可独立于分桶使用。

```python
import numpy as np
import taichi_forge as ti

ti.init(arch=ti.cpu, enable_fallback=False)
items = ti.DeviceExtent(3).set(3)
records = ti.DeviceExtent(5)
counts = ti.ndarray(ti.i32, 3)
counts.from_numpy(np.array([2, 0, 3], np.int32))
offsets, status = ti.ndarray(ti.i32, 4), ti.ndarray(ti.i32, 1)
sources, ordinals = ti.ndarray(ti.i32, 5), ti.ndarray(ti.i32, 5)
ti.algorithms.expand_counts(
    counts, offsets, records, status, extent=items,
    sources=sources, ordinals=ordinals,
)
```

这里 `offsets` 为 `[0, 2, 2, 5]`，`sources` 为 `[0, 0, 2, 2, 2]`，
`ordinals` 为 `[0, 1, 0, 1, 2]`。第 1 项的区间为空。

* 所有数组均为一维标量 i32 ndarray，包括两个长度状态，各自独占存储。输入容量 N 为正，
  N+1 可用 i32 表示。提供 `counts[N]`、`offsets[N+1]`、`status[1]` 和容量为 M 的独立输出
  DeviceExtent。两个反查数组的长度均为 M。只需区间时可同时省略。
* 第 i 项的区间是 `[offsets[i], offsets[i+1])`。忽略无效尾部需求，剩余偏移填记录总数，
  两个反查数组的尾部填 −1。`sources[j]` 是展开前的输入位置。若已分桶，则用
  `order[sources[j]]` 找回原始下标。每一项的序号从零开始。
* 状态 0 表示成功，包括合法空帧。1 表示输入长度非法或上游溢出。逐项检查时，
  首个错误若为负需求则返回 2，若超过剩余总容量则返回 3，在相加前判断。
  失败时保留输入，输出状态为 `[0, 1]`，全部偏移清零，反查数组全填 −1。合法重放会清除错误。
* 下游只消费 `ti.device_extent_count(records.state)` 指定的前缀。保持绑定存活，
  等待提交完成后再从主机读取或复用缓冲区。导出 AOT 时用 `source_bindings`
  命名固定数组和两个长度状态。该路径使用单个设备写入者，不支持自动微分。

运行 `python -m taichi_forge.examples.graph.expand_counts --arch cpu --archive expand.tcm`，
可查看四组共用 13 个槽的例子。示例用逐项偏移转换稳定分桶的组边界，再按组累加原始点 ID。
若需要固定的逐组限额，继续使用 `device_segmented_scan(..., segment_capacity=...)`。

### 按设备端变长分组稳定选取前 k 条

在 CPU、CUDA、Vulkan 上，`ti.algorithms.device_segmented_topk` 和
`builder.device_segmented_topk` 使用相同参数。每次读取当帧分数、分段偏移和有效输入长度，
紧凑返回入选记录在本次分数数组中的零基下标，可直接按下标读取其他属性。

```python
import numpy as np
import taichi_forge as ti

ti.init(arch=ti.cpu, enable_fallback=False)
records, selected = ti.DeviceExtent(6).set(6), ti.DeviceExtent(3)
scores = ti.ndarray(ti.f32, 6)
scores.from_numpy(np.array([3, 1, 1, np.nan, 5, np.nan], np.float32))
offsets, indices, groups, status = (ti.ndarray(ti.i32, n) for n in (4, 3, 4, 1))
offsets.from_numpy(np.array([0, 3, 3, 6], np.int32))
ti.algorithms.device_segmented_topk(
    scores, offsets, indices, groups, selected, status, extent=records, k=2
)
```

结果下标为 `[1, 2, 4]`，新边界为 `[0, 2, 2, 3]`。中间段为空，末段只有一条有效记录。

* 默认由小到大，`largest=True` 时由大到小。跳过 NaN，无穷正常参与，−0 小于 +0。
  两个方向同分时都优先取较小输入下标，包括第 k 名并列的情形。每条记录最多入选一次，
  同一来源的不同记录可同时入选。
* 所有数组均为一维标量 ndarray，包括两个长度状态，各自独占存储。分数支持 f32、i32、u32、
  f64、i64 和 u64，按原精度比较。其余数组均为 i32。输入和输出容量为正，分别对应分数和下标数组的长度。段数 G 为正，
  两个偏移数组均长 G+1，长度须能用 i32 表示。输入边界从 0 开始，单调不减，
  末端等于本次有效输入长度。重复边界表示空段。
* 构图时固定方向和 Python 整数 `k`，允许范围为 [0, 2³¹−1]。每段取 k 和有效候选数的较小值，
  实际入选数之和决定输出长度。空段和全 NaN 段保留重复边界。k 为零时仍检查输入。
  未用的下标位置填 −1。
* 长度为 1 的状态数组返回 0 表示成功，包括合法空结果。1 表示输入长度异常或上游溢出，
  2 表示边界非法，3 表示实际入选数超过输出容量。失败时保留输入，输出状态为 `[0, 1]`，
  输出偏移全零，下标全为 −1。合法重放可恢复。
* 只读取 `ti.device_extent_count(selected.state)` 指定的有效前缀。保持缓冲区存活，
  提交完成后再从主机读取或复用。导出 AOT 时用 `source_bindings` 命名各固定数组和两个长度状态。
  该实现由一个设备写入者直接在输出区间中插入下标。长度为 L 的段最坏需要
  O(L × min(k, L)) 次比较，建议优先用于小 k。不支持自动微分。

运行 `python -m taichi_forge.examples.graph.device_segmented_topk --arch cpu --archive select.tcm`，
可查看稳定分桶、展开、选取、回查标签及按段求和的完整示例。加 `--largest` 可反向选取。

### 按组和记录 ID 跨帧匹配

CPU、CUDA、Vulkan 上的 `ti.algorithms.device_segmented_match` 和
`builder.device_segmented_match` 参数相同。两份列表按组序号和调用方提供的稳定记录 ID
匹配，无需组内排序。组序保持一致，每帧组内 ID 唯一，跨组可重复。重排会改变下标或排名。
若一个点在同组内产生多条记录，须为每条记录提供可跨帧识别的独立 ID。

```python
import numpy as np
import taichi_forge as ti

ti.init(arch=ti.cpu, enable_fallback=False)

def put(values):
    buf = ti.ndarray(ti.i32, len(values))
    buf.from_numpy(np.array(values, np.int32))
    return buf

prev, curr = ti.DeviceExtent(5).set(5), ti.DeviceExtent(5).set(5)
old_ids, old_bounds = put([40, 10, 20, 40, 70]), put([0, 2, 4, 4, 5])
new_ids, new_bounds = put([10, 50, 40, 40, 70]), put([0, 3, 4, 5, 5])
to_old, to_new, status = (ti.ndarray(ti.i32, n) for n in (5, 5, 1))
ti.algorithms.device_segmented_match(
    old_ids, old_bounds, new_ids, new_bounds, to_old, to_new, status,
    previous_extent=prev, current_extent=curr,
)
```

按当前顺序查询前帧，`to_old` 为 `[1, -1, 0, 3, -1]`。按前帧顺序查询当前帧，
`to_new` 为 `[2, 0, -1, 3, -1]`。两者给出对侧完整列表的零基下标。
两个 40 分别取本组历史。70 迁组，旧组视为退出，新组视为新增。

* 所有数组均为独占存储的一维标量 ndarray。两侧 ID 同用 i32、i64 或 u64，
  其余数组均为 i32。前帧与当前容量 P 和 C
  独立且为正。前帧 ID 与 `to_new` 长 P，当前 ID 与 `to_old` 长 C。组数 G 为正，
  两个偏移数组均长 G+1，长度须能用 i32 表示。各侧边界从 0 开始，单调不减，
  末端等于本侧有效长度。重复边界表示空组。
* 保留两侧输入，忽略无效尾部。ID 允许全部位模式，包括全 1。映射中的 −1 表示未命中或无效尾部。
  先读取长度为 1 的状态数组，再判断新增或退出。0 为成功，包括单侧或两侧为空。
  1 为任一侧长度异常或上游溢出，2 为边界非法，3 为前帧组内重复，4 为当前帧组内重复。
  失败时两张映射全部填 −1，合法重放可恢复。
* 历史由调用方独立保存。成功后仅在当前有效前缀内使用非负下标查历史，新增项取初值。
  完成全部旧历史读取后再保存新帧，失败时保留上次有效历史。导出 AOT 时用
  `source_bindings` 命名固定数组及两个长度状态。保持缓冲区存活，提交完成后再从主机复用。
* 该实现由一个设备写入者逐组比较。若某组两侧有效条数为 p 和 c，组内校验与匹配耗时
  O(p² + c² + pc)，另有线性边界检查和映射初始化，适合小组。两张映射共占 O(P+C) 空间，
  与 ID 范围无关，无需额外工作区。不支持自动微分。

运行 `python -m taichi_forge.examples.graph.device_segmented_match --arch cpu --archive history.tcm`
可查看稳定分桶、状态迁移、退出处理及下一帧消费更新结果的完整示例。也可选 `cuda` 或 `vulkan`。

#### 按组内稀疏 ID 合并贡献

CPU、CUDA 和 Vulkan 上的 `ti.algorithms.device_segmented_coalesce` 与
`builder.device_segmented_coalesce` 使用相同参数。组内同一 ID 的多行贡献可以不连续。
不同物理记录即使来自同一来源，也要分配不同的稳定 ID。若重复本身代表错误，
直接用 `device_segmented_match` 检查唯一性。

```python
import numpy as np
import taichi_forge as ti

ti.init(arch=ti.cpu, enable_fallback=False)
src, dst = ti.DeviceExtent(8).set(8), ti.DeviceExtent(6)
def vector(n):
    return ti.ndarray(ti.i32, n)

ids, offsets, values = vector(8), vector(5), vector(8)
ids.from_numpy(np.array([40, -1, 40, 10, 40, 7, 40, -1], np.int32))
offsets.from_numpy(np.array([0, 4, 4, 7, 8], np.int32))
values.from_numpy(np.array([2, 3, 5, 7, 11, 13, 17, 19], np.int32))
unique, ends, counts, sums = vector(6), vector(5), vector(6), vector(6)
inverse, status = vector(8), vector(1)
ti.algorithms.device_segmented_coalesce(
    ids, offsets, values, unique, ends, counts, sums, inverse, status,
    extent=src, output_extent=dst,
)
assert dst.check() == 6 and status[0] == 0
print(ends.to_numpy(), sums.to_numpy(), inverse.to_numpy())
```

四组输出边界为 `[0, 3, 3, 5, 6]`，ID 为 `[40, -1, 10, 40, 7, -1]`，
次数为 `[2, 1, 1, 2, 1, 1]`，和为 `[7, 3, 7, 28, 13, 19]`。
反查表 `[0, 1, 0, 2, 3, 4, 3, 5]` 给出每笔输入在全部输出中的零基下标。

* 使用互不重叠的一维标量 ndarray，包括两个长度状态。输入 ID、贡献和反查表
  容量为 N，唯一 ID、次数与和的容量为 M。两者均为正，可独立设置。
  G ≥ 1 组的两份边界长度均为 G+1，从零开始，单调不降，终点为各自有效长度。
  空组的两端相等。
* 输入和唯一 ID 同用 i32、i64 或 u64。贡献和求和输出独立选择同一类型 i32、f32 或 f64。
  其余数组均为 i32。整数求和按 32 位回绕。
  浮点从零开始，按输入次序以所选精度逐笔相加，允许舍入误差和设备对次正规数的处理差异。
  有效贡献或中间和非有限时整帧失败。忽略输入尾部。ID 的全部位模式均有效。
* 保持组顺序，组内按第一次出现分配槽位，只有新记录消耗容量。
  读取 `output_extent` 给出的有效前缀。唯一 ID、次数、和的尾部清零，反查表尾部填 −1。
* 检查长度为 1 的 i32 状态。0 成功，1 长度非法或上游溢出，2 边界非法，
  3 唯一项容量不足，4 贡献或中间和非有限。失败时清零全部输出边界和记录，
  反查表全部填 −1，有效数为零且置溢出位。合法空帧的有效数为零，溢出位为零。
* 单写入者在本组已生成的唯一项中查找，适合小组。组内输入数为 nᵍ，唯一数为 uᵍ，
  工作量为 O(N + M + G + Σ nᵍuᵍ)。存储随容量和组数线性增长，与 ID 范围无关。
  无额外工作区，不支持自动微分。

把 `unique`、`ends` 和 `dst` 直接传给 `device_segmented_match` 作为本帧列表。
匹配会拒绝带溢出标记的长度。成功后，取回旧值或从零开始，每条记录只加一次和，
再用 `updated[inverse[i]]` 回填每笔有效输入。旧状态全部读完再保存新历史。
示例在合法空帧清空历史，失败时保留快照。所有缓冲区含调用方历史和临时数组均应独立，
保活至执行完成，主机读取或复用前须等待。AOT 导出时用 `source_bindings`
为数组及长度状态命名，消费端只准备一次计划。

运行 `python -m taichi_forge.examples.graph.device_segmented_coalesce --arch cpu --archive contributions.tcm`
可体验完整流程。可将后端改为 `cuda` 或 `vulkan`，将归档选项换成 `--eager` 可测试普通调用。

#### 按完整 ID 迁移入选记录的历史

运行 `python -m taichi_forge.examples.graph.device_segmented_records --arch cpu --archive records.tcm`。
换用 `--eager` 代替归档选项可执行普通调用。也可为 `cuda` 或 `vulkan` 单独导出。
示例先按组累加 f64 贡献，取每组最高两项，再用 `device_gather` 同时取回 u64 ID 和分数，
与上一成功帧匹配。先按映射读取全部旧值，再写回新历史。上游错误沿长度溢出位传播，
匹配失败时保留快照，合法空帧清空快照。

第一组中，5 和 2³²+5 的低 32 位相同。它们的合并分数均为 1+2⁻³³，超过先出现的
2⁶⁴−1 的分数 1，入选下标为 [1, 2]。下一帧两项换序，两张映射的前两项均为 [1, 0]。
第二组的 5 单独保留历史。

合并、筛选、匹配的每个数组按实际元素宽度计算，字节数上限为 2³¹−1。
偏移、长度、计数、状态、映射和 CSR 列下标仍为 i32。Vulkan 的 i64、u64 路径要求
`shaderInt64`，f64 路径还要求 `shaderFloat64`。导出时在 `ti.aot.Module(caps=...)`
中分别声明 `spirv_has_int64` 和所需的 `spirv_has_float64`。保留独立的历史和输出缓冲区，
用 `source_bindings` 命名全部数组，消费端对同一组绑定准备一次 `records` 计划后逐帧提交。
浮点累加示例使用 `fast_math=False`。

### Device worklist

#### `ti.algorithms.DeviceWorklist(capacity, dtype=ti.i32, *, workspace=None, telemetry=True, transition_mode="staged", unique_key_capacity=None)`

持有固定容量 front/back scalar storage、成对 `DeviceExtent`、mandatory publication state、
可选 counter 与可复用 primitive workspace。value dtype 支持 `i32/u32/i64/u64/f32/f64`；capacity 必须是
`[1, 2^31-1]` 内的 Python integer。对象绑定当前 runtime generation，`ti.reset()` 后使用会
明确拒绝。

direct atomic producer 的生命周期为：

1. `prepare_next()` 在 device 上重置 back extent 与 counter；
2. kernel 使用 `*worklist.append_arguments()` 调用 `device_worklist_append()`；
3. `commit_next(dispatch_state=None)` 不同步地完成 count/counter 发布并交换 front/back。

`telemetry=False` 不分配、不绑定、也不写 accepted/rejected/conflict/winner counter。staged 模式
保留 generated/overflow/generation，共 12 bytes。`transition_mode="direct"` 要求
`telemetry=False`，只保留 overflow 与 generation（8 bytes），并使用
`device_worklist_append_direct()` 让 producer 在 reservation 时发布 extent；它只支持 atomic
append transition，且 `finalize_next()` 在该模式下无效。

`unique_key_capacity` 是有界 dense integer key domain 的显式 direct-mode 合同。它为每个 key
分配一个持久 i32 generation tag，并增加一个 scalar epoch。producer 调用
`device_worklist_append_unique_direct(*worklist.unique_append_arguments(), key, value)`，保证
同一 transition 内每个输出 key 至多 append 一次；transition 之间不清空 tag。非法 key、ABI
不匹配、capacity overflow、source overflow 或 epoch 耗尽都通过 sticky overflow fail closed。
输出顺序仍不保证。

`graph_args()` 保留同一 ABI。`transition_arguments(step)` 为静态 multi-stage Graph 返回交替的
source/target pair；每个 bounded producer 前的
`DeviceWorklistSequence(args).prepare(target=...)` 推进 epoch。完成后调用
`commit_direct_transitions(steps)` 只改变 Python front ownership。该能力可表达增量 frontier/halo
生成，但不会自动删除应用自身的 full-domain copy/select；调用方应在 active-domain kernel 内处理
retired/default state。一个 worklist 只有一条 completion-ordered lane，不能被并发 submission 写入。

Vulkan 会把相邻的 recordable `prepare()` 与 bounded consumer 降低为同一个 backend Graph
region。prepare kernel 在同一次 dispatch 中 reset target 并发布 source extent 的 indirect packet；
steady-state pair 因而只有两个 physical dispatch，且没有 loose/helper launch。

如果已有全局有序的 boundary kernel 在前一个 producer 完成之后、消费旧 front 之后恰好调用一次
`device_worklist_recycle_direct(*worklist.recycle_arguments())`，direct worklist 可删除下一次独立的
`prepare_next()`。boundary dispatch 完成后调用 `commit_recycled_next()` 交换 host 侧 front identity。
这是底层顺序合同：它不会在 producer 内插入 device-wide barrier，不能与 staged transition 混用；
lean shared overflow statistic 会被重置，而已发布的 `next_extent` 仍保留本次 transition 的 overflow。
显式 `statistics()` 会合并当前已发布 extent，因此 latest overflow 仍可观察，submission 不增加工作。

unique direct worklist 应改用
`device_worklist_recycle_unique_direct(*worklist.unique_recycle_arguments())`，以同时推进 generation 与
dense-tag epoch；任一计数耗尽都会 fail closed。普通 recycle accessor 会拒绝 unique worklist。

`fixed_graph_args(builder, name)` 是 `graph_args(name)` 的 provider-owned 形式：它把地址稳定的
worklist 资源私有绑定到该 builder，并从公开 runtime argument dict 中移除这些资源。编译结果受
generation/front parity 约束，只允许一个 workspace lane；异步复用遵循 runtime 提交顺序，并在
后端暴露 pending work 时使用 completion fence。提交并 commit 奇数次 transition 后，应使用为另一
front parity 编译的 Graph。该形式表达所有权，不会
跳过 native 资源保活，也不承诺加速。

`device_worklist_append(values, extent_state, generated, overflow, capacity,
value)` 是 `@ti.func`，返回已保留 slot；overflow 时返回 `-1`。无 overflow 路径每个 item
只执行一次 reservation atomic。append 顺序不保证；需要顺序的 consumer 必须使用 stable
`select()` 或 deterministic `resolve_conflicts()`。每次 transition 只有一个 producer owner；
worklist 不会自动串行化写入它的独立 Graph submission。capacity scalar 必须等于 values 的
物理容量；Graph binding 不匹配时会在任何 value write 前 fail closed，并设置 sticky overflow。

`select(flags, *, method="auto", dispatch_state=None)` stable filter 当前 front 到 back 并
commit。`resolve_conflicts(keys, *, priorities=None, ordinals=None, policy="first",
method="auto", strategy="auto", sort_method=None, key_capacity=None,
dispatch_state=None, output_shape="compact_winner_list")` 接受 integer key，每个 key 选择一个
winner。policy 可为
`first`、`claim`、`min_priority`、`max_priority`；priority policy 要求 i32 priority ndarray。
tie 依次按 ordinal、source index 决定。返回的 `DeviceConflictResult` 暴露 device-owned keys、
values、priorities、ordinals、extent、counter arrays，以及实际选择的 `strategy`、sort
provider 与 key capacity。

conflict algorithm 与 sort provider 是两层独立选择。`strategy="radix_grouped"` 使用
`sort_method` 选择的 CPU/CUDA/Vulkan native stable-sort provider；旧 `method` 参数继续作为
它的向后兼容别名。`strategy="dense_atomic"` 要求有界 integer `key_capacity`，使用确定性的
多阶段 arbitration 加 key-domain scan；越界 key 会被 rejected 并设置 overflow，不会访问
scratch 越界。`strategy="auto"` 只在声明的 key domain 足够紧凑时采用 dense，并为小规模
CPU 保留保守 crossover，其余情况使用 radix。dense 路径目前自行发布 extent，因此拒绝
`dispatch_state`。两条路线都不会静默回退到 host round trip。radix winner reduction 为每个
sorted key run 分配一次 scan；少量特别长的 run 会降低并行度，应作为独立 workload shape
测量。

`output_shape="dense_winner_table"` 要求显式 `dense_atomic`、有界 `key_capacity` 与
`telemetry=False`。它只返回 dense source-index table，空 key 为 `0x7fffffff`；不会替换
worklist front，也不会生成 compact extent、scan、compact 或 winner-list materialization。

`resolve_conflicts_from_mask(keys, active_flags, *, priorities=None,
ordinals=None, policy="first", key_capacity=...)` 是这一合同的 fixed-domain 形式。
`keys`、`active_flags` 和可选 attribute 的长度均为 worklist capacity；inactive slot 会被
忽略，winner value 是原始 source index。它跳过 candidate compact 与 attribute gather。
省略 `ordinals` 时，source index 是最后的确定性 tie break，同时删除 ordinal arbitration
pass 和 buffer。该显式底层路径要求 `telemetry=False`，只返回 `dense_winner_sources`；active
越界 key 会通过 overflow 报告。它不承诺通用 dense claim 一定快于工作负载专用的 fused
atomic kernel。
对未提供 custom ordinal 的 `min_priority`/`max_priority`/`claim`，CPU/CUDA 使用 packed 64-bit
priority/source arbitration，并精确保留 signed priority 顺序与 source-index tie break；Vulkan 使用
portable 32-bit multi-pass。`DeviceConflictResult.arbitration_route` 报告
`packed_priority_source_u64` 或 `portable_multi_pass`。packed route 少一个 arbitration dispatch，
但每个 key 增加 4 bytes scratch；route 不改变结果合同。

#### `ti.algorithms.DenseConflictClaimTable(key_capacity, source_capacity, *, priority_range=None, policy="min_priority")`

为已经持有 reset、producer 与 materialization kernel 的调用方提供 packed dense claim table，
避免强制使用自包含 multi-pass resolver。`policy` 可为 `min_priority` 或 `max_priority`，source
index 始终是最终的确定性 tie break。声明 signed-i32 `priority_range` 后，只要完整的
priority/source domain 可表示，就会选择 CPU/CUDA/Vulkan 通用的 u32 encoding；更宽或完整
i32 domain 在 CPU/CUDA 上使用 u64。Vulkan 对无法压入 u32 的合同明确拒绝，调用方可继续使用
`resolve_conflicts_from_mask()` 作为 portable fallback。

底层函数是 fusion point，不会暗中产生 dispatch：

- 在已有且全局有序的 dense reset kernel 中，对每个 key 调用
  `device_dense_conflict_reset_slot(claims, key)`；
- 在同一 reset kernel 中恰好一次调用
  `device_dense_conflict_begin(overflow, generation)`；
- 在 candidate producer 内直接调用
  `device_dense_conflict_claim(*table.claim_arguments, key, priority, source)`；
- 在 consumer/materializer 中调用
  `device_dense_conflict_winner_source(*table.winner_arguments, key)`；空 key 返回 `-1`。

单个 kernel 内 reset 和 claim 之间没有 device-wide barrier，因此它们必须保持为两个全局有序
dispatch，但两侧都可与调用方已有工作融合。越界 key/source/priority 或伪造 capacity 会设置
sticky overflow，不会访问 table。`reset()` 是独立 convenience path；`statistics()` 是显式同步
的 overflow/generation snapshot。`graph_args(name)` 和 `runtime_arguments(name)` 提供无 replay
allocation 的稳定 symbolic Graph ABI。该对象只持有每个 key 一个 packed value 和两个 i32
scalar，不物化 decoded i32 winner table。

`statistics()` 与 `snapshot()` 是显式同步 observation。`execution_report(dispatch=None,
target="current")` 还会与 bounded-dispatch snapshot 合并，报告 useful、executed、skipped、
encoded、overflow 与 exact-grid state。`memory_report()` 报告 front/back、extent、counter 和
可复用 workspace bytes。

#### `ti.algorithms.DeviceWorklistSequence(args, *, workspace=None)`

在 `worklist.graph_args(name)` 返回的 symbolic bundle 上恰好记录一次 transition：
`prepare_next()`、`finalize_next()`、`select()`、`resolve_conflicts()` 或
`resolve_conflict_winner_table()`。direct 模式可记录 `prepare_next()`，但会明确拒绝
`finalize_next()`。再通过
`GraphBuilder.append_native()` 追加。staging 在 submission 前分配；编译后的 action replay
steady-state 期间不分配，也不读取 host count；首次执行仍可能编译 kernel 并准备 native
provider workspace。sequence 在 materialization 时固定 conflict strategy、sort provider 与
workspace；编译后不可修改，workspace 可串行复用但不可并发共享。

runtime binding 使用 `worklist.runtime_arguments(name)`。atomic producer Graph 还需传
`include_capacity=True`，因为 `append_arguments()` 包含 scalar capacity argument。完整 telemetry
下，`DeviceWorklistGraphArgs.observe(builder, name=...)` 把 counter 附加到 Graph terminal
observation；lean arguments 会拒绝 observation，而不物化隐藏状态。ticket completion 后可由
`decode_observation(mapping)` 返回
`DeviceWorklistStatistics`。Vulkan 上相邻的 recorded `finalize_next()` 与匹配 bounded
consumer 会自动共享 Graph-owned packet，并删除 consumer preparation dispatch。把匹配的
producer-owned `DeviceDispatchState` 同时交给两端，仍可用于显式 finalize/select/claim packet
publication。CUDA 上的 `launch_state` 只作为 capacity、extent identity 与 block geometry 的
兼容适配；Driver API 12.4 exact route 通过 Graph-owned control 读取 extent，不消费
外部 packet。实际物理 route 应查询 `dynamic_work_capabilities()`。

### Primitive 算法

#### `ti.algorithms.DeterministicScatterReducePlan(indices, num_groups)`

从 host-visible integer destination index 构造显式可复用 reduction topology。有效 source 按
destination 稳定分组，并在每组内保留 source ordinal；负数与越界 index 会被忽略。
`plan.bind(values, output)` 接受 dtype 一致的一维 scalar 或 vector ndarray/root-dense Field，
component dtype 支持 `i32/u32/i64/u64/f32/f64`，并在 CPU、CUDA、Vulkan 上用一个 indexed
dispatch 逐组从左到右 reduce。`binding.run()` 执行该路线，`binding.graph_action()` 返回 native
Graph action。

这是一条 opt-in 的可复现与资格路线，不会自动替换 atomic scatter-add，也不支持 AD。独立并发
执行需要独立 binding。相同 backend/build 合同内 reduction 顺序可重复，但 API 不承诺跨 backend/
compiler mode bit 一致，也不表示精度更高。`report()` 公开稳定 topology bytes、component shape、
实现 route，以及为零的 ordered-value/workspace bytes。atomic assembly 保持默认性能路线；只有需要
可复现时才显式使用 stable serial。

这些函数在需要 replay 或复用 workspace 时会返回 workspace。重复调用时显式传入
workspace 可以复用 scratch buffer 和 native plan。

| API | 用途 |
| --- | --- |
| `compact(values, flags, output, count, *, method="auto", workspace=None)` | 稳定 compact。把 `flags[i] != 0` 的元素写到 `output`，并把数量写入 device scalar。 |
| `run_length_encode(keys, unique_keys, run_lengths, run_count, *, size=None, method="auto", workspace=None)` | 把连续相等的整数 key run 编码为 unique key 与 i32 length。 |
| `unique(values, output, count, *, mode="consecutive", size=None, method="auto", workspace=None)` | 选择每个连续相等 value run 的首项。 |
| `unique_by_key(keys, values, unique_keys, unique_values, count, *, mode="consecutive", size=None, method="auto", workspace=None)` | 选择每个连续 key run 的 key 与第一个 payload。 |
| `segmented_reduce(values, layout, output, *, op="sum", indices=None, method="auto", workspace=None)` | 按不可变布局逐段求和，ndarray 还可求 min/max 并选择输出原下标。 |
| `argmin(values, output, indices, *, count=None)`, `argmax(...)` | 同时返回有效前缀中的极值和首个原下标。 |
| `segmented_scan(values, layout, output, *, inclusive=True, op="sum", method="auto", workspace=None)` | 在每个 segment 内执行 inclusive/exclusive sum scan。 |
| `reduce(values, output, *, op="sum", method="auto", workspace=None)` | 将 1D `values` reduce 到 scalar `output[0]`。选定后端支持时 `op` 可为 `"sum"`、`"min"`、`"max"`。 |
| `histogram(values, bins, *, method="auto", workspace=None)` | 将整数 values 统计到固定 bins。 |
| `transform(src, dst, *, scale=1, bias=0, method="auto", workspace=None)` | 计算 `dst = src * scale + bias`。 |
| `gather(src, indices, dst, *, method="auto", workspace=None)` | Indexed read：`dst[i] = src[indices[i]]`。 |
| `scatter(src, indices, dst, *, method="auto", workspace=None)` | Indexed write：`dst[indices[i]] = src[i]`。 |
| `scatter_add(src, indices, dst, *, method="auto", workspace=None)` | Indexed add：`dst[indices[i]] += src[i]`。 |
| `bucket_builder(keys, values, offsets, output, *, method="auto", workspace=None)` | 按整数 bucket key 构建 grouped output。 |
| `grouped_reduce(keys, values, output, *, op="sum", method="auto", workspace=None, indices=None, extent=None)` | 按整数键求和或选择每组极值及其原下标。 |

共同局限：

- native path 要求输入 dense、连续且 shape 兼容。稀疏和复杂 SNode tree 不被视为
  native-compatible。
- StructNdarray 支持以 member view 为主；whole tensor/member 语义比 ndarray
  scalar path 更窄。
- `scatter_add()` 对 duplicate floating target 的结果可能随后端变化，
  因为 atomic 不保证完全相同的累加顺序。

#### Consecutive RLE 与 Unique

RLE/Unique 刻意采用明确的 consecutive 语义，不会隐式排序或构造 hash。任意输入保持
run 顺序；因此已排序输入自然得到全局 sorted unique key。`unique_by_key` 选择每个
run 的第一个 payload。unique-by-key 接受 StructNdarray raw payload；dense
MatrixField payload 当前要求输入输出同形且元素为 `ti.i32`。

当前 RLE/Unique 合同的 key 支持 `i32/u32/i64/u64`。`size` 是可选 Python integer，选择固定容量
storage 的 active prefix `[0, size)`；默认使用完整输入容量。`size=0` 表示逻辑
空输入，因为 Taichi dense array 本身不能具有物理 shape 0。输出容量仍必须至少等于
物理输入容量。

`size` 只改变逻辑结果，不改变物理 scratch capacity 或 compact dispatch extent：
boundary kernel 会清零 inactive tail，compact provider 仍处理固定容量数组。这样可避免
Graph 重建和重新分配；若 active size 长期远小于 capacity，应按容量分桶，或使用更小
storage/workspace。

`run_count` / `count` 留在 device：ndarray 模式使用 one-element i32 ndarray，
field 模式使用 scalar i32 field。只有 count 以下的输出有效；Python 读取 count 时
才同步该 scalar。input/output alias 会在提交前拒绝；这些离散操作也会在写入前拒绝
Tape/FwdMode。

`method="auto"` 把 boundary kernel 与既有 CPU native、CUDA driver-only 或 Vulkan native
compact provider 组合；dense-field fallback 使用 `field_scan`。
`RunLengthWorkspace(max_items=None)` 复用 flags，并在 RLE 时复用 start buffer。
Unique 的最低 scratch 为 4 bytes/item，RLE 为 12 bytes/item，此外还需选定 compact
provider 的临时空间。同一个 workspace 不可被并发调用；每个并发 producer 或 Graph
应持有独立 workspace。

#### Segmented Reduce 与 Scan

`SegmentedLayout` 在 host 校验可复用 topology，再规范化为 device-resident i32
offset 与 segment ID：

```python
layout = ti.algorithms.SegmentedLayout.from_offsets(
    np.array([0, 4, 4, 11], np.int32),
    capacity=16,
)
workspace = ti.algorithms.SegmentedWorkspace(
    max_items=16, max_segments=3
)
ti.algorithms.segmented_scan(
    values, layout, scanned, workspace=workspace
)
```

`from_offsets()` 至少需要 `[0, end]`，必须从零开始并保持 nondecreasing；
重复 offset 表示空 segment，最后一个 offset 是 `num_items`。
`from_segment_ids(ids, num_segments, size=None, capacity=None)` 接受
`[0, num_segments)` 范围内、nondecreasing 的 active prefix；缺失 ID 表示空
segment，固定容量 inactive tail 会规范化为 `-1`。若 topology 来源是 Taichi
array/field，构造会读回 host 并同步；构造应放在热循环外，后续复用不会读回 topology。

公开属性为 `encoding`、`num_items`、`capacity`、`num_segments`、
`max_segment_length` 与 `topology_bytes`。两个操作都要求 dtype/shape 匹配的
scalar 1D plain ndarray，或 root-dense field；元素可为
`i32/u32/i64/u64/f32/f64`。Reduce output 必须恰有每 segment 一个元素，并与输入
disjoint；scan output 必须恰为 `capacity`，可 exact in-place 或 disjoint。
只有 `num_items` 以下的 scan prefix 有定义；padded tail 只是容量 storage，不是额外
segment。当前合同不支持 matrix field、StructNdarray view/raw payload 与 sparse SNode。
ndarray 的 min/max 在 auto 和 serial 下沿用 Graph 分段归约的有序设备内核。
省略 `indices` 可只取极值。grouped 归约和 field 归约仅支持求和。

求和时 Reduce 的 `method="auto"` 在可用时让 ndarray 走 grouped provider，dense field
走保持 segment 内顺序的 `serial`。整数结果 exact；grouped 浮点 sum 可受后端 atomic
顺序影响，显式 `serial` 则按 segment 内 left-to-right 稳定执行。Reverse AD 只支持
grouped ndarray sum；FwdMode 和 serial/dense-field AD 都会在写入前拒绝。

Scan 支持 `auto`、`serial` 与仅限 integer 的 `global_scan`。浮点始终使用稳定
left-to-right 累加。Integer auto 在 CPU/Vulkan 及普通短 CUDA segment 上使用
zero-scratch serial；只有 CUDA layout 同时具有至少 65,536 个 active item，且最长
segment 至少 4,096 item 时才选 global scan。粗粒度选择可从
`SegmentedWorkspace.last_scan_method` 观察；受控调优仍可显式指定 `method=`。
Scan 的 automatic AD 会在写入前拒绝。

`SegmentedWorkspace` 复用内部 scan/reduce plan 与 scratch。
`workspace_bytes_current` / `workspace_bytes_peak` 不包含不可变
`layout.topology_bytes`。短分段 serial scan 不需要 workspace allocation；
global scan 可能分配 provider scratch 与每 segment 一个 value。同一 workspace
不可并发共享；可以共享不可变 layout，但每个 producer 或 Graph 应使用独立 workspace。

### Device-side 数值检查

这些 API 在 Python scope 发起 device-side check，并返回 result 对象；读取 result
时只同步一个 scalar。

| API | 返回 | 用途 |
| --- | --- | --- |
| `count_if(flags, *, method="auto", workspace=None)` | `DeviceCheckResult` | 统计非零 predicate 数。 |
| `any_if(flags, *, method="auto", workspace=None)` | `DeviceCheckResult` | 检查是否存在 true predicate。 |
| `all_if(flags, *, method="auto", workspace=None)` | `DeviceCheckResult` | 检查 predicate 是否全为 true。 |
| `nan_count(values, *, method="auto", workspace=None)` | `DeviceCheckResult` | 统计 NaN。 |
| `inf_count(values, *, method="auto", workspace=None)` | `DeviceCheckResult` | 统计 inf。 |
| `all_finite(values, *, method="auto", workspace=None)` | `DeviceCheckResult` | 检查所有值是否 finite。 |
| `index_bounds_check(indices, upper, *, lower=0, method="auto", workspace=None)` | `DeviceCheckResult` | 统计落在 `[lower, upper)` 外的整数索引。有限小数端点分别向上取整，保持半开区间的比较结果。取整后的边界须在有符号 i32 范围内。 |
| `max_abs(values, *, method="auto", workspace=None)` | `DeviceMetricResult` | 计算最大绝对值。 |
| `max_abs_delta(values, reference, *, method="auto", workspace=None)` | `DeviceMetricResult` | 计算最大绝对差。 |

Result 对象：

| 类型 | 方法 / 字段 |
| --- | --- |
| `DeviceCheckResult` | `device_scalar`、`kind`、`to_int()`、`to_bool()`、`ok()` |
| `DeviceMetricResult` | `device_scalar`、`kind`、`to_float()` |

局限：

- 这些调用是 Python scope native method，不是 kernel scope DSL 函数。
- `to_int()`、`to_bool()`、`ok()` 和 `to_float()` 会把一个 scalar 读回 host，
  因而会同步这个 scalar。
- Check 使用 i32 device scalar，负值标记不可表示的计数：`to_int()` 抛出
  `OverflowError`，`to_bool()` 与 `ok()` 仍能做零/非零判断；不限制总输入规模。
- native route 覆盖 dense ndarray、dense field 和已支持的 StructNdarray member
  view。非 dense / sparse SNode tree 不是 native check 目标。
- Vulkan 的 `max_abs` 和 `max_abs_delta` 支持 `f32`，启用 shaderFloat64 时也支持
  `f64`。双精度路线无需 64 位原子操作。

同一组检查函数也可从 `ti.algorithms.check` 访问。

`PrimitiveSequence` 与结果对象的 Graph 节点可导出到 AOT，使用统一的
`builtin/check_count` / `builtin/metric_reduce` v1 路线。当前导出限定 packed
scalar，保留设备计数而不转成 Boolean。三端 metric 均支持 f32/f64，Vulkan
的 f64 要求 shaderFloat64。输出可私有重建或显式命名，准备不执行诊断。详见
[原生算法的 AOT 合同](native_algorithms.zh.md)。

### Workspaces

可复用 workspace 类：

```python
workspace = ti.algorithms.ReduceWorkspace(max_items=n)
ti.algorithms.reduce(values, out, workspace=workspace)
```

| Workspace | 对应 API |
| --- | --- |
| `SortWorkspace(max_items=None, device=None)` | `sort()`、`sort_by_key()` |
| `CompactWorkspace(max_items=None)` | `compact()` |
| `RunLengthWorkspace(max_items=None)` | `run_length_encode()`、`unique()`、`unique_by_key()` |
| `SegmentedWorkspace(max_items=None, max_segments=None)` | `segmented_reduce()`、`segmented_scan()` |
| `ReduceWorkspace(max_items=None, cache_native_plans=True)` | `reduce()` |
| `HistogramWorkspace(max_items=None, max_bins=None)` | `histogram()` |
| `TransformWorkspace(max_items=None, cache_native_plans=True)` | `transform()` |
| `IndexedCopyWorkspace(max_items=None, cache_native_plans=True)` | `gather()`、`scatter()` |
| `ScatterAddWorkspace(max_items=None, max_groups=None)` | `scatter_add()` |
| `BucketBuilderWorkspace(max_items=None, max_bins=None)` | `bucket_builder()` |
| `GroupedReduceWorkspace(max_items=None, max_groups=None)` | `grouped_reduce()` |
| `CheckWorkspace(max_items=None)` | 返回 `DeviceCheckResult` 的 device-side check |
| `MetricWorkspace(max_items=None)` | 返回 `DeviceMetricResult` 的 device-side metric |

共同字段和方法：

- `workspace_bytes_current`
- `workspace_bytes_peak`
- `clear()`

### Primitive Sequences

#### `ti.algorithms.primitive_sequence()`

创建可 replay 的 Forge-defined native primitive sequence。

```python
seq = ti.algorithms.primitive_sequence()
err = seq.max_abs_delta(values, reference)
seq.prewarm()
seq.run()
print(err.to_float())
```

常用方法：

| 方法 | 用途 |
| --- | --- |
| `prewarm(repeat=1)` | 构建并预热 native plan，不把该次运行当成热 replay。 |
| `run(repeat=1)` | replay 已记录的 native sequence。 |
| `scan(input_arr, *, executor=None)` | 添加 in-place prefix-sum primitive。 |
| `count_if(...)`、`any_if(...)`、`all_if(...)`、`nan_count(...)`、`inf_count(...)`、`all_finite(...)`、`index_bounds_check(...)` | 添加 device check primitive。 |
| `max_abs(...)`、`max_abs_delta(...)` | 添加 metric primitive。 |
| `sort(...)`、`sort_by_key(...)` | 添加已支持的 sort primitive。 |
| `reduce(values, output, *, op="sum", method="auto", workspace=None)` | 添加 reduce primitive。 |
| `histogram(values, bins, *, method="auto", workspace=None)` | 添加 histogram primitive。 |
| `transform(src, dst, *, scale=1, bias=0, method="auto", workspace=None)` | 添加 affine transform / copy primitive。 |
| `gather(src, indices, dst, *, method="auto", workspace=None)` | 添加 indexed read primitive。 |
| `scatter(src, indices, dst, *, method="auto", workspace=None)` | 添加 indexed write primitive。 |
| `scatter_add(src, indices, dst, *, method="auto", workspace=None)` | 添加 indexed add primitive。 |
| `compact(values, flags, output, count, *, method="auto", workspace=None)` | 添加 compact primitive。 |
| `run_length_encode(keys, unique_keys, run_lengths, run_count, *, size=None, method="auto", workspace=None)` | 添加 consecutive RLE primitive。 |
| `unique(values, output, count, *, mode="consecutive", size=None, method="auto", workspace=None)` | 添加 consecutive unique primitive。 |
| `unique_by_key(keys, values, unique_keys, unique_values, count, *, mode="consecutive", size=None, method="auto", workspace=None)` | 添加采用 first-payload 语义的 consecutive unique-by-key。 |
| `segmented_reduce(values, layout, output, *, op="sum", method="auto", workspace=None)` | 添加固定 topology 的 segmented sum。 |
| `segmented_scan(values, layout, output, *, inclusive=True, op="sum", method="auto", workspace=None)` | 添加 inclusive/exclusive segmented sum scan。 |
| `bucket_builder(keys, values, offsets, output, *, method="auto", workspace=None)` | 添加 bucket-builder primitive。 |
| `grouped_reduce(keys, values, output, *, op="sum", method="auto", workspace=None)` | 添加 grouped-reduce primitive。 |
| `clear()` | 清理持有的 workspace 和已捕获 native plan。 |

常用属性包括 `call_count`、`direct_plan_count`、`fused_plan_count`、
`fused_plan_method`、`workspace_bytes_peak` 和 `workspaces`。

局限：

- Primitive sequence 只面向 Forge-defined native primitive。
- 它不是任意用户 native callback 机制。
- replay 期间需要保持底层数组 / workspace 存活。

### 诊断和缓存辅助

| API | 用途 |
| --- | --- |
| `clear_default_workspaces()` | 在 submission 静止后清空按 Program/Python thread 隔离的默认 workspace cache。 |
| `legacy_helper_auto_fallback_enabled()` | 查询 legacy helper fallback 是否启用。 |
| `set_legacy_helper_auto_fallback_enabled(enabled)` | 启用或关闭自动 legacy helper fallback。 |
| `reset_legacy_helper_auto_fallback_policy()` | 恢复默认 fallback 策略。 |
| `legacy_helper_fallback_counting_enabled()` | 查询 fallback 计数状态。 |
| `set_legacy_helper_fallback_counting_enabled(enabled, clear=False)` | 启用 fallback 计数，可选清空旧计数。 |
| `clear_legacy_helper_fallback_counts()` | 清空 fallback 计数。 |
| `get_legacy_helper_fallback_counts(reset=False)` | 读取 fallback 计数。 |
| `clear_primitive_diagnostics()` | 清空 primitive diagnostics。 |
| `set_primitive_diagnostics_enabled(enabled, clear=False)` | 启用 primitive diagnostics，可选清空旧记录。 |
| `get_primitive_diagnostics(reset=False)` | 读取 primitive diagnostics。 |
| `get_primitive_runtime_diagnostics(reset=False)` | 返回 schema-v1 provider/dependency/fallback/counter/workspace snapshot；不等待 device。 |
| `get_primitive_workspace_statistics()` | 返回 schema-v1 Program provider bytes、alias/error 与 per-thread 默认 cache 逻辑统计；不等待 device。 |

这些辅助 API 主要用于验证和部署诊断，不是性能关键热循环 API。runtime diagnostics
只有在 `set_primitive_diagnostics_enabled(True)` 的区间内才保证 provider 调用计数完整。
`get_primitive_workspace_statistics()` 的 `program_provider_bytes*` 与
`default_cache.logical_workspace_bytes_*` 是不同所有权视图，可能引用同一资源，不能相加。
`clear_default_workspaces()` 不支持与正在使用同一 workspace 的提交并发；应先停止 producer
并建立静止边界。

参考：[Native 算法](native_algorithms.zh.md)。

## AOT API

### `ti.aot.Module(arch=None, caps=None, *, compile_options=None, artifact_format=None)`

当前 Forge AOT 只支持 same-target 编译。省略 `arch` 时使用 active runtime arch；显式值
必须与 `ti.init()` 选择的 arch 相同。不匹配时会在创建 backend builder 前抛出
`TaichiRuntimeError`。Forge 不会静默替换请求的 target，当前也不声明支持 cross-arch
编译。

格式采用目标限定名称：`x64-bitcode`、`arm64-bitcode`、`cuda-bitcode`、
`x64-bitcode-library`、`cuda-bitcode-library`、`cuda-ptx`、`cuda-cubin` 与
`vulkan-spirv`。可移植 IR 使用 `unified-bitcode-library`。旧名继续有效，归档与缓存
身份不变；架构与支持范围见[产物格式说明](aot_deployment_profiles.zh.md)。

CUDA AOT 使用显式 artifact target，不把构建机 GPU 当作发行合同。默认 target 为 compute
capability 80、PTX 70，面向 Ampere 及更新设备；可通过例如
`caps=[ti.DeviceCapability.cuda_compute_capability(86)]` 选择更高的精确 target。target 必须
不低于 60，并且必须是 Forge 内置 LLVM NVPTX backend 精确支持的值。Forge 会把 compute
capability 与 PTX 写入 `aot_metadata.json`；LLVM AOT loader 在注册任何 kernel 前验证 active
device 及其选定 PTX target。更高 target 可以开放 target-specific codegen，但会有意缩小可
加载 GPU 范围。该机制只使用 CUDA Driver API，不增加 CUDART 或 CUDA Toolkit runtime 依赖。
此 metadata 合同建立前生成的 CUDA LLVM AOT artifact 必须重新构建；loader 会拒绝缺失
sidecar 的产物，而不会根据构建机猜测能力要求。

`artifact_format="cuda-ptx"` 在导出端完成 CUDA 用户 kernel 的 LLVM 优化和 PTX 生成；
消费端直接加载 PTX，驱动编译与 runtime 初始化仍会发生。CPU/CUDA 默认表示仍为 LLVM
bitcode。`compile_options` 提供固定的导出专用编译覆盖，部署、完整性校验和支持边界见
[独立 AOT SDK](aot_sdk.zh.md)。

LLVM AOT schema 2 另外保存 Graph storage image 的精确格式，例如 RGBA8 UNORM 与 RGBA8 UINT。
schema-1 的二进制 Graph artifact 需要重新生成；已有 metadata 检查会在解码前明确拒绝旧格式。
这是 artifact schema，不是 wheel 与 commit 的绑定。

GFX AOT artifact 现在显式保存稠密 SNodeTree layout identity。metadata.json 会记录每个
artifact-local root buffer 的大小、每个 field 所属的 tree id，以及每个 kernel 已排序的 tree
依赖。C API loader 会分配全部已序列化 root，并把记录的 tree 数传给 kernel 注册，不再假定
只有一个 root。builder 保留导出 kernel、Graph 和显式命名 field 的资源闭包，并将生产端
tree ID（包括 destroy 后的空洞）压紧为连续的 artifact-local ID。loader 将这些 ID 绑定到
每个模块独立拥有的 root；artifact ID 不编码进程内 tree generation。旧 C++
get_root_size() 视图仍返回第一棵 root；多 tree loader 必须使用 get_root_sizes()。
该合同仍只支持稠密 AOT field，不包含稀疏 SNode AOT。

AOT kernel template 实例化现在在 CPU、CUDA、Vulkan 上接受 ndarray exemplar。支持普通
scalar/vector/matrix Taichi ndarray、C-contiguous NumPy array 与 contiguous Torch tensor。
specialization key 会记录 element dtype/shape、logical ndim、AOS contiguous byte stride、
gradient presence 与 boundary mode；runtime capacity 不进入 key，因此不同长度但 ABI 相同的
array 会复用一个 artifact。SOA 或结构化 ndarray view、非连续 host array、texture 与任意
Python 对象会在编译前明确拒绝。key 使用文件系统安全的 __tmpl__ 约定；UTF-8 signature
超过 180 bytes 时使用确定性 SHA-256 key，避免 Windows path length 失败。

### 加载 GFX 产物

GFX C API loader 在创建模块时读取元数据并检查设备能力，在
`ti_get_aot_module_kernel()` 或 `ti_get_aot_module_compute_graph()` 时才读取并注册
相应 shader。对延迟敏感的循环应提前准备这些句柄；重放不读取产物文件。未使用 shader
损坏不会阻止独立有效 kernel 的加载。读取失败会缓存到模块重建，报告
`TI_ERROR_CORRUPTED_DATA`；导出名称不存在报告 `TI_ERROR_NAME_NOT_FOUND`。

目录文件须在模块销毁前保持可访问且不变；相对路径在打开数据源时解析。ZIP 数据源持有
压缩数据，按需展开条目；`ti_create_aot_module()` 返回后即可释放输入缓冲。根缓冲仍在
模块创建时分配。模块/kernel 句柄的寿命和同步要求不变，不新增并发首次查找保证。
旧 C++ 借用式 `AotModuleParams.dir` 路径仍在构造时读取 shader。

### 显式反向 kernel

`module.add_kernel(evaluate.grad, name="evaluate_backward")` 导出反向 kernel。
省略 `name` 时使用 `evaluate_grad`，正向仍使用 `evaluate`。kernel 模板和绑定的
data-oriented 方法也支持显式 `.grad`；导出时冻结绑定对象。同名导出不同
specialization 会报错，重复导出相同 specialization 不增加产物。

dense field 的正向与反向 kernel 可通过 CPU、CUDA、Vulkan C API 直接执行，或放入
显式 AOT Graph。应用需要导出并按顺序调用初始化、梯度清零/播种、正向、反向和读回。
LLVM 产物自动携带导出 kernel 实际引用的 SNodeTree 布局，包括梯度存储；C API 按
序列化的树 ID 分配，即使编号不连续也能使用。`add_field()` 仍可显式发布 field。

这复用后端现有反向实现，不序列化 Python `Tape`，不恢复已覆盖的正向历史，也不新增
Vulkan 自动微分栈支持。独立部署回归覆盖稠密多项式 field、正向/梯度存储、重复播种和
普通 AOT Graph 重放。C API 是单独的原生构建；本次不改变 wheel SDK 打包方式。

### 显式 ndarray 梯度绑定（0.7.0）

用 `ti.types.ndarray(..., needs_grad=True)` 声明并导出内核及其显式 `.grad`。
独立部署使用新增 C API 扩展：

- `ti_launch_kernel_with_gradients_ext()` 接收按参数位置指定的
  `TiNdArrayGradientBinding`。
- `ti_launch_compute_graph_with_gradients_ext()` 接收按参数名指定的
  `TiNamedNdArrayGradientBinding`。

每个描述符将正向参数与单独的 `TiNdArray` 梯度关联，原 `TiNdArray`、`TiArgument`
结构布局不变。凡特化为 `needs_grad=True` 的参数，包括正向内核，都必须绑定梯度。
元素类型、元素形状和逻辑形状须与正向数组及导出 ABI 相符。缺失、重复、未知或
布局不匹配的梯度在提交设备工作前报错；Graph 在首个 dispatch 前检查全部梯度绑定。
旧 launch 入口遇到需要梯度但未绑定的特化也会明确拒绝。

C++ 包装提供 `Kernel::launch_with_gradients()` 和
`ComputeGraph::launch_with_gradients()`，使用已有正向参数：

```cpp
forward.push_arg(x);
forward.push_arg(y);
backward.push_arg(x);
backward.push_arg(y);
std::vector<TiNdArrayGradientBinding> grads{{0, dx.ndarray()}, {1, dy.ndarray()}};
forward.launch_with_gradients(grads);
backward.launch_with_gradients(grads);
runtime.wait();
// Graph 的正向参数名为 x、y 时：
// graph.launch_with_gradients({{"x", dx.ndarray()}, {"y", dy.ndarray()}});
```

调用前按计算语义初始化正向存储、清零输入梯度并播种输出梯度；launch 不自动执行
清零或播种。描述符数组只需存活到调用返回，但正向/梯度内存、module 和 runtime
须保持有效直至设备执行完成。在同步后重新绑定或释放内存。

Windows CPU、CUDA、Vulkan 的独立原生部署测试覆盖 f32 标量/vector/matrix 元素、
显式正反向、普通 AOT Graph 重放、零/负种子、重绑定和释放。本次不新增 Python
`Tape` 序列化、任意 ndarray view 或 JIT Graph 梯度绑定入口。JIT Graph 在准备阶段
拒绝 ndarray 梯度特化，Python 直接内核自动微分仍可用；Vulkan 自动微分栈边界不变。

## Kernel 与 Graph API

Dense Field 专属 layout、生命周期、并发、AD 与后端行为见
[Dense Field Graph](dense_field_graph.zh.md)。

### `GraphBuilder.reduce(values, output, *, count, capacity=None, op="sum", indices=None, absolute_tolerance=None, relative_tolerance=None, label=None)`

将 `values` 的前 `count` 项归约到 `output[0]`。每次重放都会覆盖这一项，后续 dispatch 可以直接在设备上读取结果。

```python
values = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "values", ti.u32, ndim=1)
peak = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "peak", ti.u32, ndim=1)
builder = ti.graph.GraphBuilder()
builder.reduce(values, peak, count=67, op="max")
graph = builder.compile()
```

- CPU、CUDA 和 Vulkan 支持 `sum`、`min`、`max`。输入与输出须为存储不重叠的一维标量数组，使用相同的 `i32`、`u32`、`f32`、`i64`、`u64` 或 `f64` 类型。固定数量须在 `[1, 2**31 - 1]` 内。Vulkan 的 64 位运算需要对应的着色器能力，f64 极值还需要 shaderInt64 做位比较。
- 整数求和按元素位宽回绕。浮点求和允许改变加法顺序，需要显式给出非负且有限的绝对和相对容差，至少一项为正。其他操作的容差须省略或为零。
- 浮点极值优先选择数值，全部为 NaN 时返回 NaN，负零排在正零之前。固定数量下 CUDA 保留 i32 和 f32 求和专用方案。通用路径按步长分组，数量超过 32 时用 Graph 私有工作区保存各组结果。

#### 归约变长前缀

沿用上例的两个数组符号，加一个公开的 i32 标量就能直接归约，也可先在图内计算输入。
输入数组长度至少为 `capacity`，每个输出至少有一个元素。计数和各个数组须使用不同的名称。

```python
n = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "n", ti.i32)
winner = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "winner", ti.i32, ndim=1)
builder = ti.graph.GraphBuilder()
builder.reduce(values, peak, count=n, capacity=65, op="max", indices=winner)
graph = builder.compile()
```

容量须为 i32 范围内的正整数。每次提交将 i32 计数钳制到 `[0, capacity]`，
同名的归约、`dispatch_bounded` 和普通派发共用这一个值。容量冲突会被拒绝。
缩短后无需清理尾部。极值并列时选最小原下标，下游读取属性前应先检查下标。
空批求和写 0，浮点极值写 NaN，整数最小值归约写类型上界，最大值归约写类型下界。
空批或全部为 NaN 的极值下标为 −1。

CPU 顺序折叠。CUDA 和 Vulkan 每次归约使用一个 64 线程工作组，按步长分组后只合并有效组。
空批也执行内核，无需跨次保留临时数组。Vulkan 的 f64 数组同时需要 shaderFloat64 和
shaderInt64。这里不承诺吞吐率。

使用公开数组的平坦图可通过 `Module.add_execution_plan` 导出。执行计划沿用版本 30 的
`bounded_count` 约束，`add_graph` 无法保留约束，会拒绝导出。
[构图示例](../../python/taichi_forge/examples/graph/prefix_reduction.py)先变换前缀，
再求和、定位两个极值并在设备上读取获选对象的属性。
[独立 Runtime 示例](../../tests/python/aot/graph/aot_prefix_reduction_probe.py)
同时演示固定准备和用 `mutable_parameters=("n", "gain")` 更新长度与系数。

#### 定位极值并读取属性

下例的普通调用与 Graph 录制相互独立。求最大值时选 `ti.algorithms.argmax` 和
`op="max"`。普通 argmin 或 argmax 省略 `count` 时处理整个非空输入。

```python
import numpy as np

layout = ti.algorithms.SegmentedLayout.from_offsets(np.array([0, 3, 3, 6], np.int32))
values = ti.ndarray(ti.f32, 6)
values.from_numpy(np.array([4, 1, 1, 7, -2, 5], np.float32))
best, index = ti.ndarray(ti.f32, 1), ti.ndarray(ti.i32, 1)
spans, indices = ti.ndarray(ti.f32, 3), ti.ndarray(ti.i32, 3)

ti.algorithms.argmin(values, best, index, count=6)
ti.algorithms.segmented_reduce(values, layout, spans, op="min", indices=indices)

builder = ti.graph.GraphBuilder()
builder.reduce(values, best, count=6, op="min", indices=index)
builder.segmented_reduce(values, layout, spans, op="min", indices=indices)
```

全局最小值 −2 位于下标 4。分段最小值为 [1, NaN, −2]，对应下标 [1, −1, 4]。
并列时始终选取**原输入**中较小的零基下标，分条带合并也遵守该规则。无穷值正常参与比较，
负零排在正零之前。全 NaN 或空浮点段返回 (NaN, −1)。空整数段对 min 返回类型上限，
对 max 返回类型下限，下标均为 −1。真实输入恰好等于该边界时仍有有效下标。
读取属性前先检查 `index >= 0`。

使用存储互不重叠的一维标量 ndarray。极值与输入同类型，下标使用 i32。
全局归约仅覆盖两个输出的第 0 项。分段归约忽略末边界之外的填充，每段覆盖两个输出各一项，
无命中时也会更新。带下标的全局 Graph 支持符号或固定数组。分段 Graph 保留固定数组和
已在主机发布的不可变布局。AOT 导出用 `source_bindings` 为固定数组命名，段边界由归档重建。
带下标的入口不支持求和或自动微分。

运行 `python -m taichi_forge.examples.graph.extremum_location --arch cpu --archive points.tcm`，
也可选 `cuda` 或 `vulkan`。示例在同一图内生成间隙并读取业务点 ID。重放时将第一个并列点
的间隙改为 6、末段改为全 NaN，全局与首段都选下标 2（ID 208），末段 ID 清为 −1。

### 按无序键为每组选择一个点

以下三种入口任选一个。键为 i32，值和输出同类型，每组一个输出。可选的 i32 下标指向本次输入，
若上游已经压实，请用同样压实的属性表。先检查 `index >= 0` 再取属性。

```python
extent = ti.DeviceExtent(7)
extent.set(7)
ti.algorithms.grouped_reduce(keys, gaps, output, op="min", indices=indices, extent=extent)
ti.algorithms.DevicePrefix(gaps, extent).grouped_reduce(keys, output, op="min", indices=indices)
builder.keyed_reduce(keys, gaps, output, op="min", indices=indices, extent=extent)
```

min 和 max 使用互不重叠的一维标量 ndarray 和默认方法。CPU、CUDA 和具备对应能力的 Vulkan
支持 f32、i32、u32、f64、i64、u64。Vulkan 的 64 位极值需要 shaderInt64，f64 还需要 shaderFloat64。
忽略 `[0, output.shape[0])` 之外的键。并列取最小原下标，负零低于正零，含无穷的数值优先于 NaN。
重放时覆盖所有组。空组或全 NaN 组下标为 −1，浮点值为 NaN，整数值为相应的归约单位元。

省略 `extent` 时读取全部容量。生产内核可接收 `extent.state`，调用
`ti.device_extent_publish(state, capacity, n)`。键、值与有效长度状态的容量必须相同且为正。
归约只读取有效前缀，保留溢出标志。带下标或有效长度的极值由设备上的单个写入者顺序处理，
仅支持前向计算。原生求和与录制式 DevicePrefix 序列的适用范围保持不变。

运行 `python -m taichi_forge.examples.graph.keyed_extrema --arch cuda --archive keyed.tcm`，
也可选 `cpu` 或 `vulkan`。Graph 保留固定数组，AOT 导出时用 `source_bindings` 为它们和用到的
状态数组命名。有效长度从 7 缩到 4 时，下标 4 的点 ID 409 被排除，第 0 组改选 ID 305。

### `GraphBuilder.dispatch(kernel, *args, template_args=None, label=None)`

`Sequential.dispatch()` 提供相同的 keyword-only `template_args` 与 `label` 参数。`template_args` 在构图/编译期
绑定 data-oriented `self`、Field 或其他 `ti.template()` 参数；这些对象不会成为
`Graph.run()` 的 runtime 参数。

```python
builder.dispatch(
    solver.step_kernel,
    slot_arg,
    template_args={"self": solver, "state": solver.state},
)
graph = builder.compile()
graph.run({"slot": 3})
```

合同：

- `ti.template()` 参数必须按 kernel 参数名提供；未知、缺失或绑定到普通 scalar/matrix
  参数的名称会在构图期抛出 `TaichiCompilationError`；
- 闭包引用或通过 `template_args` 绑定的 Field 是 definition-time binding。其内容可在
  不同 `run()` 之间变化，但该静态 Field 不出现在 runtime 参数字典中；
- JIT Graph 的 `ArgKind.NDARRAY` runtime slot 接受兼容 `ti.ndarray`、canonical compact
  dense scalar/vector/matrix Field 或显式 `ti.ndarray_view()`。Graph 自动生成
  runtime storage argument；dtype、ndim、element shape 与 layout 不匹配会明确失败，不复制
  或隐式 staging。AOT Graph 当前仍要求 owning Ndarray；
- dense Field dependency 以 SNodeTree id + generation 跟踪；销毁被引用 tree 会使 Graph
  失效，之后复用相同数值 id 的新 tree 也不会让旧 Graph 恢复；
- ndarray/texture 可在 `template_args` 中提供 compile exemplar，但仍须有对应的
  `ti.graph.Arg`，并在每次 `run()` 中传入真实 runtime resource；
- ndarray exemplar 必须与 symbolic Arg 的 dtype、ndim 和 element shape 一致；
- CUDA memory/offload recipe 的延迟生成源保留 `template_args` 浅快照（包括 `self`），
  用于候选编译，不复制或序列化对象及 Field 存储。搜索期间保持 definition-time 属性不变；
  候选语义改变时会与冻结 baseline 比较并拒绝。Field 内容可以原位更新。
- CUDA complete-recipe 搜索支持模板专门化后的 ndarray stencil，以及包含 `self.field` 的
  dense Field 严格逐点 range-phase fusion。Field staging、sparse template traversal、跨 lane
  融合及缺少别名证明的 captured Field/runtime ndarray 混合融合暂不在该子集内，baseline
  执行不受影响。模板参数不是新的 CompileIQ 搜索轴，provider 使用专门化后的 IR。
- `kernel` 通常是 decorated primal kernel；也可传入显式 `kernel.grad` 来构造手工管理的
  gradient Graph，但必须在 `ti.ad.Tape()` / `ti.ad.FwdMode()` 之外运行。
- `label` 是可选调用标签，例如 `"sweep=3/color=red"`。标签保存在 Graph dispatch 上，
  不会写回共享 compiled kernel。带标签 dispatch 不参与 dispatch composition，但不会禁用
  CUDA/Vulkan backend replay。标签作为稳定 task metadata 保留；需要逐 replay timing/event
  证据时，应显式请求 telemetry/profiling，而不是切换到 ordinary launch。

### Task manifest 与 dispatch label

`kernel.task_manifest(*args, **kwargs)` 返回不可变 tuple，每个已编译 backend task 对应一个
`OffloadedTaskManifest`。只含单个 JIT CGraph segment 的 Graph 可通过
`Graph.task_manifest()` 获得对应的 `GraphTaskManifest` tuple；含 native、observation 或
structured-control node 的 Graph 尚无统一可序列化 task list，因此会明确拒绝查询。

manifest 分开报告 compiler-requested、backend-selected 与可以证明的 actual grid/block
geometry。CPU 不伪造 GPU grid，selected/actual 留空，并报告
`actual_geometry_kind="cpu_runtime_scheduler"`。Vulkan device-indirect dispatch 报告静态
selected capacity，但 actual grid/block 留空并标记 `"runtime_indirect"`，因为每次调用由
device packet 决定且不做 host readback。静态与动态 shared-memory bytes 分开报告。
CUDA/Vulkan 可由 host 参数确定工作量的普通 range task 报告
`actual_geometry_kind="host_argument_bound"`：selected grid 是编译时上界，actual grid
留空，因为实际值取决于调用或准备时的参数；block 大小保持 selected 值。
`range_mapping` 字段取 `cpu_scheduler`、`grid_stride`、`device_bounded_grid_stride`、
`one_to_one` 或 `not_applicable`。CUDA device-bounded mapping 使用 device-loaded logical end，
同时保留 saturation-capped grid-stride worker envelope。其中 `one_to_one` 是编译器保证：缩小 indirect grid 会同时减少该 task
实际访问的逻辑 range index；普通 GPU range kernel 仍采用 grid-stride。

`range_bounds` 来自最终物理 task，非 range task 为 `None`。其 `begin/end`
分别报告 `constant_i32`（有符号常量）、`global_tmp_i32`（读取 i32 的字节偏移）或
`unknown`（`value=None`，例如尚未描述的参数/shape 表达式）。它不表示该 task 可以
安全缩小 grid；CPU 调度器降级后的范围也不一定等于用户源码范围。两端为常量时，
`constant_range_size` 用 64 位差值计算，反向或空区间为零。描述不增加设备读回或运行时同步。
host 边界选择也覆盖受支持 scalar/shape 边界与常量的加、减、乘。
常见仿射路径使用编译时归一化的变换和输入区间。组合边界还支持 `min/max`、
加减和正编译期整数除法；冻结的 DAG 逐步检查原有 i32 运算，包括负数向下取整，
后续钳制不能掩盖之前的溢出。不支持或发生溢出的边界沿用原 grid，描述求值不读取
设备内存。CPU 保留现有调度；CUDA/Vulkan 还可消除不可变起止表达式的串行传递。
prepared 参数可变且与任一边界输入重叠时，保留编译时的启动容量。

CUDA 的 `empty_group_elision="cuda_block_collective"` 表示局部共享内存及已验证的
block/warp 同步、shuffle、ballot/all 投票仍保持原参与线程。只有不可变 Host 边界
为非负、有序且两端按 block 大小对齐时，才删除完整的空 block；block 大小和
有效 block 内的计算顺序不变。空范围保留一个 block，超过饱和容量的工作仍由
grid-stride 覆盖。未知调用、物理线程查询、BLS、辅助区域和与 TLS 的组合保持保守。
此证明不授予设备范围控制器资格，也不放宽 Vulkan 或可变边界 capture 的限制。

当前 task 布局与入口策略使用的 LLVM/GFX metadata、JIT cache 和原生 ABI 版本见
[0.7.3 升级说明](release_notes.zh.md#073)。旧候选产物需要重新导出并使用配对的前端和 Runtime。

CUDA 选中的设备范围 task 策略现可进入普通平直 `Graph.run()` 录制与借用域的
`Graph.prepare()`。它复用编译产物，每个选中 task 增加一个设备控制器和 48 B 控制
存储。控制器读取该 task 已冻结的范围快照，保留逻辑循环边界，物理 grid 不超过
原编译值和设备限制。普通录制借用 runtime 临时区，独立实例保持私有临时区。
这仍是内部 task-plan 的显式策略，默认不变。`Module.add_execution_plan()` 可导出
选定策略；普通入口和有效代码相同的选中入口共用代码，各实例保留自己的控制存储。
原生 WHILE 的前段、循环体和后段也可共同录制，支持 JIT、AOT 及独立实例；重复条件
按物理录制位置分别持有控制存储。masked、分支、parallel 和 binding-frame 组合尚未
接纳。无法录制时明确报错，不静默改用其他范围策略；此支持声明不代表一般应用必然提速。

`task_id` 在相同 specialization cache identity、task ordinal/kind、compile config、device
capabilities 与 backend 下稳定；不承诺跨 backend、跨配置或跨版本稳定。manifest 只读：冷查询
可能触发编译，但不会 launch、分配 device telemetry、复制内存、同步或覆盖 launch geometry。

同一 compiled kernel 表示不同 sweep、color 或 phase 时，可在
`GraphBuilder.dispatch()` / `Sequential.dispatch()` 使用 `label=`。普通直接调用可使用可嵌套、
thread-local 的 `ti.profiler.dispatch_label("phase=...")`。带标签的 kernel-profiler 与可选
NVTX 名称保留原 task name，并追加 `tf.task=<task_id> label=<label>`。标签不能包含 NUL
或换行，不设固定字节长度上限。
`AOT Module.add_graph()` 仍明确拒绝带标签 Graph。
[`Module.add_execution_plan()`](aot_sdk.zh.md) 路径可在持久化操作和准备上下文中保留
kernel 标签，但不会自动开启固定重放中的逐 kernel 计时。

### Direct kernel 的 `TaskLaunchPolicy`

实际 JIT shader 导出、pipeline 前 SPIR-V 验证和独立 pipeline-cache 控制见
[Vulkan 诊断](vulkan_diagnostics.md)。

`kernel.with_launch_policy(policy)` 为 direct JIT kernel 创建可复用视图，不改变该 kernel
的普通调用。CUDA/Vulkan 可对一个或多个合格的顶层 parallel range task 请求统一
block 大小：

```python
tuned = update.with_launch_policy(
    ti.TaskLaunchPolicy.block(256, mode="require")
)
report = tuned.report(x, y)  # 可能编译，但绝不提交工作
assert report.status == "applied"
tuned(x, y)
```

`TaskLaunchPolicy.auto()` 保留 compiler/backend 选择。`hint` 请求 block，但源码中的显式
`ti.loop_config(block_dim=...)` 优先；此时 report 使用
`status="hint_not_applied"`。`require` 必须解析为请求值，否则在 device enqueue 前失败。
`block_dim` 接受 1 到 1024 中 2 的幂或 32 的倍数，与 Taichi 既有 loop configuration
合同一致；device 或 kernel 资源限制仍可能拒绝 specialization。
report 提供不可变 policy、backend、status/reason，以及包含 requested、selected、actual
geometry 的 task manifest。
`report.resources` 为每个 task 增加不可变 `TaskLaunchResourceReport`，报告编译期
shared-memory 用量、已公开 backend block 上限的值与来源、代表性的几何合法 block，以及
请求候选未被采用时的结构化原因。这些 block 只是探测候选，不是调优推荐。CUDA 的
register/local-memory 分配需要已 materialize 的 native function，SPIR-V register 分配由
driver 拥有；无提交 report 会把这些字段保留为 `None` 并说明原因，而不会为了填数启动
profiler 查询。

该合同有意窄于原始 CUDA/Vulkan launch API：不开放可能截断语义工作量的 grid。primal
direct-JIT kernel 可包含多个普通 range、ndarray 或可降为 range 的 dense Field 循环；
同一请求应用到各个循环，串行前段、任务间依赖及收尾保持原顺序。`hint` 逐循环保留源码
显式 block，`require` 检查每个循环；混合结果及冲突原因在各 task 的 report 中分别报告。
直接 policy wrapper 的 Graph/AOT/自动微分接入，以及 sparse/mesh 遍历不在此合同内。
如果 policy 实际改变 block，含 `SharedArray`、block barrier 或其他 block-sensitive intrinsic
的 kernel 会 fail closed；源码本来就声明相同 block 的 `require` 不改变 geometry，因此仍然
有效。

编译期 `[block-advice]` 只对可证明的独立短循环给出建议，例如所有工作最多占一个子组、
但显式 block 预留了更多闲置线程。提示包含 kernel/task 和建议值，仍使用用户配置；
它不是实测加速结论，也不因 multi-task 或启发式偏好不同就报警。建议不在暖态重复输出，
缓存命中不保证重新生成。CPU 不使用这类 GPU block 建议。可用既有日志级别控制输出。

CPU 的 `hint` 报告 `fallback_auto` 并使用正常 worker scheduler；`require` 会失败，不伪造
GPU geometry。冷 CUDA/Vulkan policy specialization 必须在 Python 主线程准备；从 worker
并发调用前先执行 `tuned.report(...)`。验证只发生一次且不提交工作；warm 调用复用普通
launch 路径，不分配 telemetry buffer。每个不同 policy 都是普通 compiled specialization，
计入 runtime specialization budget 和 offline-cache identity，并且在 `ti.reset()` 后需要重新
准备。block 调优取决于 backend 和 workload，应始终用执行末端同步的 `auto` 对照测量。

内部由资格工具绑定的 workload profile 路径也支持 Vulkan。记录精确绑定设备/驱动 UUID、
驱动版本、subgroup 能力、物理工作组限制、实际 JIT shader 哈希，以及 workload、IR、oracle、
replay 身份。Vulkan profile 使用 `spirv_identity`；既有 CUDA `ptx_identity` 记录的身份不变。
Vulkan 从 32/64/128/256/512 中按已编译 shader 语义和设备上限筛选候选，共享内存及同步约束
仍生效。资格记录需要正确性证据、至少五个独立 AB/BA block、最差 candidate/baseline 比值
小于一，并明确使用等待完成的 `completion_time` 证据；仅 enqueue 时间或 occupancy 不予准入。
这些由资格工具提供，普通 kernel 调用不自动重复执行物理负载来测量。记录缺失或被拒绝时
保留编译器默认值；不同缓存目录隔离，提交前 specialization 失败原因会保留在 report 中。
该扩展不授予 Graph/AOT 的启动策略调优资格。


### 使用魔改 CompileIQ 搜索完整 Graph execution recipe

新代码应从 `GraphBuilder.freeze()` 开始，使用完整 Graph 公共对象
`GraphOptimizationTarget`、`GraphSearchBudget`、`GraphRecipeHandle`、
`GraphRecipeManifest`、`GraphRecipeSearchStrategy`、`GraphWorkloadContext`、
`GraphEvaluationContract`、`GraphBackendEnvironment`、`GraphOptimizationDecision`
与 `GraphOptimizationReport`：

```python
definition = builder.freeze()
target = ti.graph.GraphOptimizationTarget(
    objectives=(("device_time_ns", "min"), ("materialized_memory_bytes", "min")),
)
workload = ti.graph.GraphWorkloadContext({"case": "representative-a", "size": n})
evaluation = ti.graph.GraphEvaluationContract(
    {"timing": "steady-replay", "synchronize": "after-sample"}
)
environment = ti.graph.GraphBackendEnvironment(
    {"backend": "cuda", "device": device_identity, "driver": driver_identity}
)
session = definition.search_recipes(
    engine="compileiq",
    target=target,
    budget=ti.graph.GraphSearchBudget(evaluation_limit=32, repeat_count=3),
    strategy=ti.graph.GraphRecipeSearchStrategy(mode="staged"),
    workload_context=workload,
    evaluation_contract=evaluation,
    backend_environment=environment,
)
decision = session.run(evaluator)
json_facts = decision.report.to_json()
human_summary = decision.report.to_markdown()

if decision.status == "selected":
    materialized = definition.materialize(decision.selection)
    portable_selection = decision.selection_artifact.to_dict()
```

`evaluator(graph, recipe_handle)` 返回命名有限数值指标；请求保留指标
`materialized_memory_bytes` 时，Forge 会从实际 physical manifest 自动填入。独立且兼容的
fragment 会在 evaluation budget 内组合成完整候选。公共 recipe 摘要不公开 provider、block、
tile、padding、lane、workgroup 或 PTXAS 裸参数。多目标结果保留 Pareto frontier，声明顺序只
作为确定性的最终偏好；runtime `auto` 和普通 compile 均不改变。

`decision.status` 为 `selected`、`resumable`、`no_feasible_candidate` 或 `failed`；
`decision.next_action` 会区分应用选择、从 `decision.checkpoint` 恢复，以及审阅不完整或失败证据。
恢复时必须重建相同的 definition、provider set、target、workload、evaluation 与
backend-environment 合同。report 会嵌入原始 CompileIQ 事实摘要、Pareto trade-off、
recipe/physical 注释、结构化失败、终止原因、provenance 和 checkpoint；JSON 是规范事实源，
Markdown 由它确定性生成。

跨进程应持久化 `decision.selection_artifact`，而不是 Python materializer。新进程重建等价冻结
definition/provider catalog，使用当前 workload/evaluation/environment 调用
`check_recipe_applicability(...)` 判断历史测量是否仍适用，再调用
`resolve_recipe(artifact, providers=...)` 重建结构相同的 recipe。合同漂移会明确返回，Forge
不会反序列化 executable 对象；这里提供的是 report/search/selection 复用，不是 AOT binary 复用。

`ti.graph.compileiq_recipe_search(graph)` 是供调用者直接管理 batch、checkpoint 与
materialization context 的低层完整 recipe API。Graph 必须由冻结的 `GraphDefinition` 支撑；
该入口使用 definition 的 whole-Graph catalog，不再回退到历史 family executable-space adapter。
缺少 definition 的 Graph 会被拒绝，而不是向 CompileIQ 暴露 map width、control route、provider、
block、workgroup 或 backend 参数。精确 fusion partition、memory staging、structured control、
recording topology 等底层决策继续供 Forge materializer 内部使用，并可在 fragment 兼容时组合。
魔改 CompileIQ 边界只接收完整 opaque recipe token，所有物化仍经过 definition-owned 的事务 context。

CompileIQ 评价完整 recipe，不接收 workgroup、register 或 PTXAS 裸参数。

魔改 CompileIQ wheel 按 V2 protocol/capability 合同接受，不绑定精确 fork commit 或 wheel hash。
已安装 Python source identity 仍会记录并绑定 checkpoint，因此代码漂移会使 resume 失效，而不是
静默复用测量。

### 使用 `DeviceExtent` 表达设备端有界工作量

`ti.DeviceExtent(capacity)` 在一个稳定的两元素 `i32` device state 中保存有界 count 与
sticky overflow。capacity、runtime generation 和 allocation identity 在 binding 生命周期内
不可变，因此同一 state 可以传给普通 kernel、JIT Graph ndarray 参数，以及写入单元素
count ndarray 的现有 Forge primitive：

```python
extent = ti.DeviceExtent(capacity)

@ti.kernel
def publish(requested: ti.i32, state: ti.types.ndarray()):
    ti.device_extent_publish(state, capacity, requested)

@ti.kernel
def consume(state: ti.types.ndarray(), out: ti.types.ndarray()):
    for i in range(capacity):
        if i < ti.device_extent_count(state):
            out[i] = i

publish(requested_count, extent.state)
consume(extent.state, output)
```

`device_extent_publish()` 是 Taichi scope 的 single-writer 操作：它写入
`min(max(requested, 0), capacity)`，需要钳制时设置 overflow，且不做 host observation。
`device_extent_overflowed()` 在 Taichi scope 读取状态；`extent.reset()` 在设备上清零两项。
已有 producer 若直接写 element zero（包括把 `extent.count` 传给兼容 primitive），可调用
`extent.normalize()`，它会排入一个小型 clamp/status kernel，不回读 host。热路径更应把
`device_extent_publish()` 融入 producer，以免增加一次 launch。

`extent.runtime_arguments("extent")` 为 Graph ndarray 参数返回零拷贝 runtime mapping。
count 变化不改变 binding，因此无需重建 Graph 或重新分配 workspace。`snapshot()` 与
`check()` 是显式 host observation 边界，后者在 overflow 时抛错。`ti.reset()` 或 owner
replacement 后旧 binding 会 fail closed。

`DeviceExtent` 本身不会改变 kernel grid，也不会自动跳过 command。当前 consumer 可在
fixed-capacity kernel 中使用有界 count；backend 的 exact-indirect 或 masked-capacity dispatch
仍是独立 capability，不能从该 state 对象推断。

`extent.dispatch_state(block_dim)` 会为 producer 与一个 bounded consumer 创建 16-byte
`DeviceDispatchState`。把它同时传给 `DevicePrefix.compact(..., dispatch_state=...)` 和
`GraphBuilder.dispatch_bounded(..., launch_state=...)` 后，Vulkan compact scatter 会在写入
count 时一起发布 indirect grid，从而删除 consumer-side packet preparation dispatch。
CPU/CUDA 不消费该 packet；CUDA 独立使用 exact logical range，并可选择 12.4+ adaptive
physical control。state、extent、
capacity 与 block dimension 必须匹配；runtime generation 过期会
fail closed。

新的 recorded worklist pipeline 通常不需要该适配器。相邻的
`DeviceWorklistSequence.finalize_next()` 发布同一 extent 时，Graph lowering 会把
Graph-instance-owned 的四 u32 packet 交给 producer，不再记录 preparation dispatch，并让后续
具有相同 capacity/block dimension 的连续 consumer 复用该 packet。

默认 Vulkan JIT 策略允许在 finalize 和首个 consumer 之间插入普通标量和 ndarray dispatch。
编译器检查读写关系，Graph 在回放前核对本次写入与 extent 的存储是否重叠。
可跨越已证明只读计数的操作。访问关系不明、改写 extent、存储重叠、跨越控制边界或 producer 不符合条件时，
均保留准备调度。所有业务操作顺序不变。handle 与逻辑调度数描述保守录制，
`graph.execution_stats().compiled_task_count` 反映上次执行的已编译任务数。
启用提交遥测时沿用保守录制。构图时设置
`TI_GRAPH_VULKAN_BOUNDED_PACKET_POLICY=reuse_consecutive` 可对照仅相邻复用策略。
两种录制都用过后，可能各自保留参数存储。
`DeviceDispatchState` 继续用于显式 packet producer 与向后兼容。

### Graph-owned 私有 ndarray 存储

`GraphBuilder.private_ndarray(name, dtype, shape)` 声明由每个 compiled Graph
instance 独立拥有、地址稳定的存储。返回的 symbolic ndarray 可以传给普通 dispatch，但其名称
会从公开 run schema 中移除，调用方不能再绑定它：

```python
builder = ti.graph.GraphBuilder()
scratch = builder.private_ndarray("scratch", ti.f32, count)
builder.dispatch(stage, input_arg, scratch)
builder.dispatch(consume, scratch, output_arg)
graph = builder.compile(workspace_lanes=2)
graph.run({"input": values, "output": result})
```

recorded provider region 可使用相同合同的 `Sequential.private_ndarray()`；直接构造
`RecordableGraphAction` 的 provider 则可在 `fixed_bindings` 中放入
`ti.graph.GraphOwnedNdarray(dtype, shape)`。存储按 Graph instance materialize；组合 region
复用同一个 declaration object 时会共享同一份存储；内存计入
`execution_stats().memory.persistent_internal_storage_bytes`。

可变私有存储默认要求 exclusive submission。异步 replay 会一直持有对应 lane，直到 completion
fence 退休；`workspace_lanes=N` 会为真正并发 materialize 相互独立的副本。只有当内容在所有重叠
submission 中均不可变时，才应设置 `exclusive_submission=False`。runtime reset、重复 binding、
public argument 注入与过期 instance 复用都会 fail closed。

### 有界与有序分段 Graph dispatch

`GraphBuilder.dispatch_bounded()` 必须且只能接收一种动态 count 来源：运行时由匹配
`DeviceExtent` 支持的 symbolic `extent=`，或 host-known symbolic i32 `count=`。
`capacity` 在构图时固定。payload 必须包含选定的 count 参数，并且编译器必须能证明它只有
一个 scalar range task。device-known payload 的语义主体必须用
`ti.device_extent_count(extent)` mask：

```python
handle = builder.dispatch_bounded(
    consume,
    extent_arg,
    input_arg,
    output_arg,
    extent=extent_arg,
    capacity=capacity,
    block_dim=128,
    physical_grid="extent",
)
graph = builder.compile()
graph.run({"extent": extent, "input": values, "output": output})
```

`physical_grid` 是逐 dispatch 的策略：`"auto"` 保留后端的保守默认选择，
`"extent"` 要求物理工作量在不经过 host readback 的前提下随钳制后的 device extent 缩放，
`"capacity"` 则显式记录固定 capacity 基线。构图前可用
`ti.graph.bounded_dispatch_capabilities(policy)` 查询同一策略的实际 route；显式请求的
`"extent"` 路线不可用时会 fail closed，不会静默退化成 capacity launch。

主机计数使用同一个符号 i32 作为内核实参和唯一的循环上界。图中所有引用该名称的派发，
包括普通派发，都读到 `min(max(raw, 0), capacity)`。共享计数的有界内核须约定同一个
正 i32 容量。需要原值时，另用一个标量名。布尔值、浮点数及超出有符号 i32 范围的整数
会在发射前被拒绝。JIT 的 `handle.snapshot(raw)` 报告有效数量，负数和超容量请求都标记
为越界。逻辑范围恰为 `[0, n)`，零条时循环体不执行。CPU 仍可能调度任务，GPU 也可能
执行准备命令、按块取整或跨步遍历。数组须能容纳各内核在满容量时的访问。

```python
n = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "n", ti.i32)
builder.dispatch_bounded(transform, n, x, y, count=n, capacity=65)
builder.dispatch_bounded(reduce_prefix, n, y, state, count=n, capacity=65)
module.add_execution_plan("batch", builder.compile())
```

在独立 Runtime 进程中，用加载模块的运行时分配数组。下例逐帧等待完成，确保参数可复用。

```python
plan = loaded.execution_plan("batch")
args = dict(n=70, x=x, y=y, state=state)
with plan.prepare(loaded, args) as fixed:
    fixed()
with plan.prepare(loaded, args, mutable_parameters=("n",)) as call:
    call.initialize()
    for raw in (33, 0, -1, 70, 1, 33):
        with call.submit(values={"n": raw}) as ticket:
            ticket.wait()
```

CPU、CUDA、Vulkan 普通队列支持由公开标量和 ndarray 绑定组成的扁平内核图。
主机计数导出为执行计划版本 30 的 `bounded_count` 约束。旧读取器会拒绝该版本，
未用此功能的计划沿用原最低版本。完成前保持绑定数组存活。参数帧忙时 `submit`
可能返回 `None`，等待前一次提交完成后可重试。错误更新不会改写上一次输出。
本路径不涵盖独立执行域、嵌套控制、间接发射或梯度配方。
参见[变长批次示例](../../python/taichi_forge/examples/graph/host_bounded.py)和
[独立消费示例](../../tests/python/aot/graph/aot_host_bounded_probe.py)。

**普通队列逐次更新浮点系数**

[步进示例](../../python/taichi_forge/examples/graph/step_parameters.py)在一次提交中更新
计数和 f32 系数，按有效前缀写入 `y[i] = gain * x[i] + bias`。只有计数按容量钳制，
固定偏置始终为 0.25。[独立消费代码](../../tests/python/aot/graph/aot_step_parameters_probe.py)
复用同一组数组，逐次等待票据完成再复用参数帧。

```python
from taichi_forge_runtime.aot import Scalar

plan = loaded.execution_plan("batch")
args = dict(x=x, y=y, state=state, n=0, gain=Scalar("f32", 0), bias=0.25)
with plan.prepare(loaded, args, mutable_parameters=("n", "gain")) as call:
    call.initialize()
    for raw, gain in ((33, 0.5), (0, -0.25), (70, -0.25), (1, 2.0)):
        with call.submit(values={"n": raw, "gain": gain}) as ticket:
            ticket.wait()
```

仅重放阶段使用的标量可以逐次改变。准备时 Python 浮点数绑定为 f32，双精度请用
`Scalar("f64", initial)`。每次提交须恰好提供全部可变名称和数值，按绑定精度编码，
同名参数的所有使用点共享一份快照。允许传入负零、无穷和 NaN，内核运算可能改变
其表示。布尔、文本等非法更新在发射前拒绝。普通内核图也可以只更新浮点系数。

从当前 CPU、CUDA 或 Vulkan 的 `runtime.execution_control_capabilities()` 查询
`ordinary_parameters_f32` 或 `ordinary_parameters_f64`。独立执行域的 manifest
标记不能证明普通队列支持。旧版可能没有这两个名称，部分旧版 CUDA 已可执行，
可用实际准备结果核实或使用明确报告能力的配套版本。单独更新浮点量不提高计划版本。
Vulkan 的 f64 标量运算需要 `spirv_has_float64`，当前 f64 ndarray 存储还需要
`spirv_has_int64`。单独导出 f32 模块，即可在缺少双精度的设备上使用该模块。

lowering 合同会如实区分后端：

- host-known count 在 enqueue 前钳制到 `[0, capacity]`，并在 CPU、CUDA、Vulkan 上使用
  实际 scalar range，不涉及 device readback；
- standalone Vulkan device-known dispatch 在 device 上写入三个 u32 的 packet，并使用 exact
  `dispatchIndirect` grid；通过资格的相邻 recordable producer 则可直接发布共享的
  Graph-owned 四 u32 packet。两者的 payload specialization 都采用 `one_to_one` range
  mapping，因而缩小 grid 会真正减少访问的逻辑 index，count=0 会跳过 payload command；
- CUDA 在所有受支持 driver 上默认使用 exact logical-range specialization：device 端读取并钳制
  `DeviceExtent`，再沿用普通的 saturation-capped grid-stride scheduler，不需要 host readback
  或 12.4 symbol。物理 thread envelope 不是 exact grid，但只有 `[0, count)` 会进入 range body。
  Driver API 12.4 或更高版本可通过 `physical_grid="extent"` 进一步把物理
  node grid 缩到 `min(ceil(count / block_dim), saturation_grid)`，并在 count=0 时禁用 payload；
  正确性不依赖该更新。`physical_grid="capacity"` 保留为 A/B 与诊断基线；
  `TI_CUDA_BOUNDED_DISPATCH_MODE` 仅作为 `"auto"` 调用方的进程级诊断覆盖。这些路线都不宣称 CUDA
  indirect dispatch 或 conditional termination；
- CPU 默认使用 exact scheduler route。它只读取并钳制一次 device extent；零 range 直接跳过，
  正数 workload 则提交为自适应的连续 JIT loop。CPU chunk 与 GPU `block_dim` 解耦，因此
  LLVM 仍有机会进行 loop vectorization。仅在需要保守的固定容量
  fallback 或 A/B 诊断时，才使用 `physical_grid="capacity"`；
  `TI_CPU_BOUNDED_DISPATCH_MODE` 仅作为 `"auto"` 的进程级诊断覆盖。CPU ordered segmented
  dispatch 尚无 exact lowering：`auto` 会针对该操作回退到保持全局顺序的 masked route，
  强制 `exact_scheduler` 则 fail closed。

`ti.graph.bounded_dispatch_capabilities()` 可在构图前报告所选 route。返回的 handle 提供
不可变 capability 与稳定 workspace accounting。`handle.snapshot(extent)` 是显式同步点，
报告 useful、executed、skipped、encoded 与 overflow count；host-known handle 可无同步地
报告相同信息。Vulkan 的 `forge_producer_fusion_supported` 表示框架支持 provider-qualified
publication specialization；每个 handle 的 `preparation_dispatches` 才表示该处 producer/
consumer 布局是否实际采用。

CUDA 12.4+ adaptive Graph 的 `TI_GRAPH_CUDA_BOUNDED_UPDATE_POLICY` 接受 `auto`、
`grouped_stateful` 或 `per_node`。`auto` 选择内部 grouped/stateful 策略：两个或更多连续且
extent、capacity、block dimension 完全相同的 payload 共享一个 updater；grid/enabled 未变化时
在遍历 node array 或调用持久 node-update API 之前直接返回。单个 payload 保持逐节点 updater，任何不同或中间 dispatch 都会
结束分组。`per_node` 保留为保守 A/B 路线。逐 segment execution report 会暴露实际 updater
group、grouped payload、control bytes 与 last-driver-error。显式 submission telemetry 可以
采集 stateful replay counter：`bounded_update_replays`、
`bounded_update_state_changes`、`bounded_update_cache_hits` 与
`bounded_node_api_calls`；`bounded_max_group_size` 是静态元数据。公开
`Graph.execution_stats()` 是无副作用 snapshot，绝不启用该路径；普通 replay 不做 telemetry
readback。rebind 会开始新的 control epoch，不混合不同 extent allocation 的已测量计数。以上
均不改变公共资源所有权。

CUDA 12.4+ qualification probe 是仅在 setup 执行的安全门。新上传 Graph 在没有 driver error
时若返回瞬时 device-node status，probe 最多执行两次有界重试，并在每次尝试前恢复 probe
counter；`probe_transient_retries` 会如实暴露该事件。持续 status 或 driver failure 仍会拒绝
adaptive route；普通 replay 不会继承 probe retry、时钟读取或 host synchronization。

`ti.graph.dynamic_work_capabilities()` 返回 schema-v5 report，把 count owner、bounded
launch、structured iteration termination、worklist 与 ticket observation 分成独立维度。
worklist 部分报告 append ordering、single-writer ownership、stable/deterministic transform、
replay allocation/readback policy、counter 与当前 physical launch route；尤其不会把 CUDA
conditional termination 报成 exact indirect grid launch。bounded 部分还报告 backend
publication/reuse 合同、静态 route admission 及其原因，以及是否能在显式观测边界取得真实
physical blocks/threads。

`GraphBuilder.dispatch_ordered_segments()` 消费 i32 offsets ndarray 与同一
`DeviceExtent`，按 segment position 追加同一个可复用 payload specialization，并在 segment
之间建立显式全局顺序；它不会为每个 color 编译专用 kernel。builder 在 payload 最后注入
内部五元素 i32 state；Taichi scope 用
`ti.graph.segmented_dispatch_begin/end/index/count()` 读取，并按 segment count mask local
index。offset 会先钳制以保证执行安全；显式 snapshot 通过总 `overflow` 和逐 segment
`invalid_offsets` 报告非法 topology。固定 segment count 必须在 `[1, 4096]`。

旧入口 `Module.add_graph` 无法重建有界绑定。主机计数和已支持的设备 extent 配方
可用 `Module.add_execution_plan` 导出。无法重建的发射和存储组合会在导出时被拒绝。
extent、capacity、block dimension 完全
相同的连续 standalone Vulkan consumer 会共享一个 12-byte Graph-instance packet 和一次
preparation dispatch；中间出现任何 action 都会保守地重新创建 packet。自动 specialized
worklist publication 持有一个共享的 16-byte packet。需要按绑定判断时，保留一次准备调度供回退。
Vulkan ordered dispatch 为 32 bytes；CPU/CUDA bounded 不使用 Python-owned workspace，
ordered 使用 20 bytes。默认 CUDA exact route 每个 payload 使用私有的 16-byte argument
prefix；12.4+ adaptive 的逐节点 route 每个 payload 使用 32-byte persistent control，
grouped route 使用一个 80-byte control 加每个 grouped payload 一个 8-byte node handle。显式的
producer-owned Vulkan launch state 仍是 external 16-byte 兼容 state，并报告 internal packet
为 0 byte。exact 物理工作量减少不等于无条件提速：轻量、standalone Vulkan payload 可能因
packet preparation 与依赖成本而慢于 fixed Graph。应以完整 workload 同时对比 fixed Graph
和 direct execution。

### `GraphBuilder.dispatch_indirect(kernel, *args, dispatch_packet, template_args=None, label=None)`

`Sequential.dispatch_indirect()` 提供相同 API。`dispatch_packet` 必须是
一维 scalar `u32` Graph ndarray 参数；前三个值是设备端写入的
`{group_x, group_y, group_z}`，直接控制目标 kernel 的 workgroup 数。目标 kernel
必须恰好编译为一个 offloaded task。

当前原生路径是 Vulkan Graph replay：它不经 host readback 记录
`vkCmdDispatchIndirect`，支持用零 group 跳过执行，并在 packet allocation 改变时
安全重录。packet 必须是至少含三个值的 owning Taichi ndarray；Field、external
storage 和 AOT Graph packet 会明确失败。CPU/CUDA 也会失败关闭，不会偷偷替换成
固定 dispatch。选择此路径前可查询
`structured_control_capabilities()["device_control"]["parallel_indirect_dispatch"]`。

### 结构化控制

| API | 合同 |
| --- | --- |
| `GraphBuilder.while_loop(condition, body, *, predicate, max_iterations, control_inputs=(), carried_state=(), counter=None, status=None, chunk_size=None, vulkan_first_chunk_strategy="auto", masked_execution=False, lowering_mode="auto", name="while")` | 追加 fixed-schema 有界循环。`condition` 与 `body` 必须是非空 `Sequential`；`predicate`、可选 `counter` 和可选且独立的 `status` 都是单元素 device ndarray。 |
| `GraphBuilder.if_then_else(condition, then_region, *, predicate, control_inputs=(), else_region=None, lowering_mode="auto", name="if")` | 追加固定双分支，只执行被选中的 branch。 |
| `GraphBuilder.switch(condition, branches, *, selector, control_inputs=(), default_region=None, lowering_mode="auto", name="switch")` | 追加零基固定 branch table，可指定 default。 |
| `Sequential.while_loop(...)`、`.if_then_else(...)`、`.switch(...)` | 向 condition、body 或 branch `Sequential` 追加一个结构化 child。定义必须形成 single-owner tree。公开结构化控制的最大深度为 2；更深定义、cycle 或跨多个 call site 复用都会在执行前的 region 构造或 Graph 编译阶段失败。 |
| `Graph.control_flow_stats()` | 返回最近一次 run 的 immutable `GraphWhileReport` / `GraphBranchReport`。重复 nested 调用时，每个静态 definition 只保留最近一次 invocation。报告包含 `region_path`、`structured_depth` 与 encoded/masked 工作量；满足资格的 Vulkan nested-while outer report 还会提供 `nested_region_path`、`nested_logical_iterations` 与 `nested_encoded_iterations`。原生 CUDA branch report 延迟物化，因此请求该报告是显式同步点。 |
| `ti.graph.structured_control_capabilities()` | 返回当前 backend 的 schema-v8 portable 与 device-control 合同，分别报告 depth=2 portable 合同、native leaf/nested 资格、structured submit、有界 chunk/replay、终态观测、queue-submit 合并与 exact dynamic termination。CUDA 显式嵌套展开使用 int64 预算及实际资源/表示检查，固定 action 上限为 `None`；flat masked 的 `max_encoded_dispatches` 也为 `None`。默认成本偏好与资格分开。 |

condition region 在普通 Taichi kernel 中组合多个 device 值；结构化控制不会调用 Python
callback。Graph 将 `status` 视为用户定义整数，并与 continue predicate 独立报告。即使
condition 已检查迭代预算，仍必须提供 `max_iterations`。

CPU 在 cached dispatch plan 上使用精确 host control。满足资格的 CUDA
`while`/`if`/`switch` 在编译时选择一条 device-control 路径：Driver API 12.8 或更高版本
使用原生 conditional Graph；较旧驱动在普通 CUDA Graph capture 可用时使用 Forge 内部
bounded masked Graph。后者在 device 上 latch selector，一次提交全部有界工作，并使非
active Taichi task 在 payload side effect 前返回；不做逐轮 host readback，但仍会 issue
已编码 task node，因此不声明 exact dynamic command termination。没有固定的 dispatch 数量上限，
但必须满足计数表示、溢出检查及实际资源要求；大预算会增加物化和重放成本。
capability report 会明确区分 `cuda_conditional_graph` 与
`cuda_masked_bounded_graph`。

`Sequential` 提供相同的 `while`/`if`/`switch` API，因此任一 region kind 都可再包含
一层结构化控制。depth=2 语义保持精确：CPU 对完整 tree 使用精确 host control；parent
通常使用 exact portable control，满足资格的 `auto` leaf 可保留已有 flat native route：
CUDA `while`/`if`/`switch` 或 Vulkan `while`。CUDA 与 Vulkan 还支持下述有序
`while -> while[1..8]` 单 ticket 结构；其它 depth=2 形态使用 portable parent control，
并拒绝异步 `submit()`。

Vulkan 提供两种不同的 `while` 路径。`portable` 保留由 host 观测的精确 replay。满足资格
的 `native_required` region 使用有界 device-controlled masking：每个 region 最多八个
replay chunk，最大预算为 512 轮。显式正数 `chunk_size` 会按 region 生效，并封顶为
64；省略时 compound 路径使用 64。若组合需要超过八个 chunk，Graph 构造阶段会
明确失败。首 chunk 自动策略使用 compact per-iteration masking；也可通过
`vulkan_first_chunk_strategy` 为单个 region 显式选择 `compact` 或
`coarse_conditional`，后者仅在 `VK_EXT_conditional_rendering` 资格满足时可用并会
fail closed。`auto` 下，资格满足时后续 chunk 由一个 conditional command 包围。在
active chunk 内收敛后，剩余轮次仍由 mask 关闭；之后的 inactive chunk 则在
conditional-command 层跳过 shader dispatch。该路径保持精确逻辑结果，但不提供 exact
dynamic command termination，因为 active chunk 的命令已经编码。

对于下述共享的有序 depth=2 结构，Vulkan 可在 trace 关闭且 outer mode 为 `auto` 或
`native_required` 时，通过普通 `Graph.run()` 或 `Graph.submit()` 使用一次有界 replay。
outer condition、body gap 与每个 inner condition/body 只能包含普通 dispatch 或已满足
资格的 recordable action。outer 与每个 inner 都必须提供 counter；所有 predicate、
counter 与可选 status control 必须全部互不别名，并且是同一 Program 所有的单元素
`i32` device ndarray。
`VK_EXT_conditional_rendering`、nested runtime binding 和普通 Vulkan replay mode 必须
满足资格，kernel profiler 与 Vulkan dispatch cache 必须关闭。每个 loop budget 都必须
在 1 到 64 之间；每个 inner chunk size 必须为正且不得超过 64 或对应 inner budget；
完整程序按加法计算后最多编码 4096 个 action。不满足该严格资格的形态使用
exact portable-parent control；
满足资格的 leaf `while` 仍可使用上述 flat Vulkan route。
该优化仍不提供原生 Vulkan `if`/`switch`，也不提供 exact dynamic command-stream
termination。

一次 Vulkan `Graph.submit()` 可以包含多个满足资格的 `native_required` `while` region。
Forge 在一个 runtime transaction 中按程序顺序入队，合并它们的 Vulkan queue submission，
并只发布一个最终 `SubmissionTicket` 观测边界。固定八槽 replay ring 仍是 invocation
之间的 backpressure 边界。首次物化资源时，compound batch 前可能先清空已有 command
list；稳态执行使用一次 transaction batch 加一次 completion-fence submission。Vulkan
`if` 与 `switch` 仍只支持 portable 路径。

满足资格的 depth=2 outer `while` 还可以顺序包含 1 到 8 个 leaf inner `while`，inner
之间允许普通 dispatch gap。CUDA 记录一次 bounded conditional 或兼容 masked Graph
launch；Vulkan 记录一次 bounded conditional/compact replay。每个 inner 保留独立的
predicate、counter、可选 status、迭代预算以及 Vulkan chunk size。所有 control 必须互不
别名，inner 必须是 leaf，完整程序按加法计算后仍最多编码 4096 个 action。该合同用于在
一次 ticket 内表达 outer 非线性迭代中的多个顺序内层求解/搜索，并不表示 parallel branch。

满足资格的 Vulkan compound replay 按 region 只准备一次 binding、依赖、资源保留与
submission guard。其 structured command buffer 根据 allocation 级 effect 插入
RAW/WAR/WAW barrier，并保留保守的 controller/global 边界。能力字段
`compound_single_preparation` 与 `structured_barrier_policy` 会报告当前策略。


`portable` 强制 portable 路径；`native_required` 在当前 backend 无法履行原生合同时
fail closed。portable 结构化 Graph 使用 `run()` 并明确拒绝 `submit()`。满足资格的 CUDA
和 Vulkan while/if/switch 支持 `submit()`。在 JIT 中，普通内核组成的单层分支
可在 `auto` 或 `native_required` 下取得资格，详见[后端限制](graph_runtime_optimization.zh.md)。
有序 device setter 或 Vulkan predicate gate 无需逐 region host 回读即可消费控制状态。
ticket 可返回显式 `GraphBuilder.observe()` 终态；该次异步 submission 不提供同步
`control_flow_stats()`。满足上述资格的 depth=2 `while` sequence 使用原生单-ticket
路径；其它 depth=2 形态仍明确拒绝异步 submission。

`GraphBuilder.observe()` 接收符号化标量 `NDARRAY` 参数（`ndim=0`），可绑定 ndarray、
规范 dense scalar field 或其 program-owned view。固定绑定在 bind/update 时验证存储；
动态 frame 在 payload 提交前验证。快照保持各标量原 dtype，每个 task 最多打包四个值，
整数 ID 不经浮点转换。独立物化的 recipe 拥有独立的 packing execution cache。
一般 affine、sparse 和高维存储不属于标量 observation。

终态 observation 默认附着在 submission completion 上。CPU/Vulkan 使用 host-visible
snapshot slot；CUDA 保持 snapshot 为 device-local，并在记录 ticket completion 前追加一次
到持久 pinned host slot 的异步拷贝。因此 `ticket.observations()` 只需等待该 completion 后读取
host memory，不会再入队第二次 device readback。observation slot 数量受
`TI_GRAPH_OBSERVATION_SLOTS` 限制（默认 4）。诊断时可设置
`TI_GRAPH_COMPLETION_ATTACHED_OBSERVATION=0` 恢复 deferred readback；
`Graph.execution_stats().memory.observation_readback_mode` 会报告实际 route。

每次提交可选择观测方式。默认 `observations=True` 为每张保留的票保存独立结果。
槽位耗尽时可能等待最早一票完成，并把未读结果转存到主机。长期保留所有票会增加
主机内存占用。`observations=False` 跳过快照打包，计算与输入绑定要求保持不变。

显示和监控若允许漏采，可用 `graph.submit(args, observations="latest")`。
Graph 持有样本。`graph.poll_observations()` 取出当前保留的最新已完成样本，
暂无可读样本时返回 `None`。返回的 `GraphObservationSnapshot.values` 与
`ticket.observations()` 具有相同结构。`index` 从 1 开始计算 latest 和 requested 成功提交的总次数，
包含未请求与槽位不足而跳过的步骤。`sequence` 和 `workspace_lane` 对应后端提交及工作区。
混用策略时可把业务步号一起写入观测标量。

显示端可能长时间停读时，求解循环可一直使用 `observations="requested"`。
显示端调用 `graph.request_observation()` 发起一次请求，新请求返回 `True`，
重复请求合并并返回 `False`。槽位不足或绑定校验失败时请求保持有效。下一次
requested 或 latest 成功采样后请求解除。逐票精确与关闭模式均不消耗请求。
新样本仍在执行时，轮询可能取到此前已完成的样本。必须取得指定步或末步时使用精确票据。

```python
# 显示端需要新数据时
graph.request_observation()

# 求解端持续按同一种方式提交
ticket = graph.submit(binding, observations="requested")

# 后续显示事件中
sample = graph.poll_observations()
if sample is not None:
    display(sample.values)
```

未请求时省去槽位申请、快照打包与回读。
CUDA、Vulkan 上仅含普通标量与 ndarray 调度的直线图可把计算和快照按原顺序
录成一次回放，跳过采样时选择仅含计算的回放。每条工作区通道按实际使用的槽位
延迟创建采样回放缓存，最多支持 4 个独立的采样回放缓存。
更大的队列通常分段执行。若可省去私有结果的生产，且已有独占工作区保证采样依次执行，
同一通道可把一份采样回放缓存重新绑定到不同槽位。各槽仍独立保留结果。
结构化控制、原生操作和专用配方保留分段执行。

在合并回放路径上，跳过采样时还可以省去一串只产生 `private_ndarray` 私有标量的计算。
例如，先归约网格质量和竖直动量，再用另一个核函数计算平均竖直速度。若这些结果只供
后续快照使用，无采样时可省去两个核函数，网格清理仍然执行。若求解器要用当步质量，
则保留归约。若求解器要用当步平均速度，则两步都保留。

运行时按逆序检查消费者，确认所有输出都没有其他用途后才能省去生产者。每个输出必须
在读取自身或进入控制流前无条件初始化。计算派生量时可以先读取其他标量输入。
对该输出的较早观测、跨步累加、第二个写入者、公开输出或未知副作用都会阻止省略。
公开输入仍须在保留的命令上接受校验。若为此保留某项计算，也要保留它依赖的私有值生产者。

CUDA 和 Vulkan 的非嵌套原生控制图在普通 `submit()` 时，也对控制区外的每个调度
应用相同检查。例如，每步写入历史、归约出仅供显示的私有标量、原地清理可以放在同一段。
无采样时只省去归约，写入和清理仍按原顺序执行。采样时归约仍读取清理前的数据。
任何条件、循环体或分支引用归约结果，都会保留该归约，即使当步没有进入该分支。
原生操作、专用配方、同步 `run()` 和带遥测的提交保留原有计算。

混合段可能多保留一份录制和参数存储。CUDA 合并条件区分别缓存两种命令序列，
采样时仍可完整提交原条件区。在 `execution_stats().segments` 中，整段省略时报告
`snapshot_skipped` 和 0 个编译任务。部分省略时保留逻辑调度数并报告实际执行路径。
一次录制覆盖多段时，可能无法单独给出每段的任务数。

若剩余命令完全不用私有工作区，默认自动分配的单通道可在该步省去申请。
下次采样仍须尊重上次占用的完成事件。显式指定通道、`workspace_saturation="raise"`、
遥测或仍有其他工作区使用者时，保留原有准入检查。

latest 和 requested 都要求完成时可读的快照。可回收已完成的旧样本，槽位均不可用时跳过本次采样，
照常执行计算。逐票保留的结果不会被覆盖。`graph.latest_observation_stats()` 给出
提交数 `submitted`、跳过数 `skipped`、被替代数 `superseded`、待处理数 `pending`
与已交付数 `delivered`。`idle` 单独记录未请求步数，`request_pending` 表示是否还有请求待满足。
关闭观测、latest 和 requested 模式下 `ticket.observations()` 均为空。
工作区或提交限流仍可能造成等待。当步决策应保留图内依赖或读取对应票的精确结果。

显式 `submit(telemetry="summary")` 会在 device 上记录每个 while region 的进入
counter/status 与终态 counter/predicate/status。
对于 bounded dispatch，它还会为每个 distinct device extent 追加一个双字 tail snapshot，
并把结果与已编译 task manifest、dispatch label、launch geometry 和 useful/capacity accounting
关联起来。host-known count 从本次提交的 immutable 参数取得，不分配 device snapshot
storage。ordered segmented dispatch 只报告 aggregate extent；除非显式观察 offsets，否则
逐 segment useful work 保持 unavailable。`ticket.telemetry()` 仅在完成后读取
一次 packed snapshot，
并报告真实停止轮次、encoded/masked 工作、active/skipped chunk、host enqueue 时间与
queue counter 窗口。由于外部 graphics/interop producer 可能在同一窗口提交，device-wide
queue delta 会标为 non-exact。summary 模式的 GPU duration 明确报告
`disabled_by_mode`。需要 whole-ticket/region GPU timestamp 时使用
`telemetry="timestamps"`；`telemetry=True` 是兼容别名。timestamp 模式会标为
measurement-path changed，不能当作正常执行 wall time 发布。
对于 nested sequence，每个 inner definition 都有自己的停止 snapshot；
`logical_invocations` 表示它被多少次 outer iteration 调用，`logical_iterations` 则仍表示
最后一次调用的停止位置。

### `GraphBuilder.compile()`、`Graph.bind(arguments)`、`Graph.run(args, *, trace=False)` 与 `Graph.submit(args)`

`compile()` 冻结调用时的 dispatch/sequential 定义并返回 runtime-bound `Graph`。
CUDA JIT 在这一步注册选定执行图的内核，包括内置算子保留的子图。
只枚举候选或调用 `freeze()` 不触发这一步。静态排除的候选和零次循环的
循环体可跳过。运行时才能决定的分支会准备全部可达分支，含默认分支。
若同一图可能使用普通入口和掩码入口，则两种入口都要注册。
注册复用内核句柄，不执行用户计算，也不读取设备上的判断值。
这会增加编译时间和可能用到的入口所占的内存。依赖实际地址的 CUDA Graph
捕获、工作区租用及按需诊断仍可能在绑定或首次使用时产生开销。
比较端到端耗时时，应计入构建、编译、绑定、提交、等待和资源释放。

`run(args)` 提交一次完整 graph invocation，并保持既有的提交后继续执行返回合同；
`submit(args)` 使用同一执行路径并返回完成票据。`run()` 与 `submit()` 都接受精确参数字典，
或由同一个 Graph 的 `bind()` 发布的 `GraphBindingSet`。

| API | 合同 |
| --- | --- |
| `GraphBuilder.compile(*, workspace_lanes=1, workspace_saturation='wait')` | 后续修改 builder/`Sequential` 不改变已编译 graph。JIT Graph 对合格独占 Graph-owned 存储（例如已记录的 SolvePlan）惰性物化额外 lane；provider-fixed worklist 只允许一个 lane。加载的 package CUDA 平坦 kernel Graph 若无 initialization，可在首次使用时准备全部请求的活标量参数帧，共享相容特化代码；这些帧不提供共享输出租约或独立设备流，其他绑定保持不可变快照。`workspace_saturation='raise'` 在所有合格 lane 都忙时直接失败。package 范围见 [AOT 提交](aot_sdk.zh.md)。 |
| `Graph.bind(arguments)` | 从 key 与声明完全一致的字典发布一个 `GraphBindingSet`。发布会快照 Python scalar/matrix 值并资格化当前 device resource identity；失败不会产生可见版本。应通过该工厂构造 BindingSet，而不是直接调用其构造器。 |
| `Graph.run(args, *, trace=False)` | `args` 必须是 key 与声明参数完全一致的字典，或属于同一个 Graph 的 `GraphBindingSet`；missing/extra key、跨 Graph BindingSet 会抛 `TaichiRuntimeError`。默认返回 `None`，也不分配 dynamic control-flow trace。满足资格的 depth=2 CUDA/Vulkan structured Graph 与 `submit()` 共用 native 单提交路径，并只在 terminal completion 等待一次；它不保留同步 control-flow report。 |
| `Graph.run(args, *, trace=True)` | 同步运行并返回 immutable `GraphControlFlowTrace`。其中有序 invocation 包含 `sequence`、静态 `definition_path`、动态 `invocation_path`、可选 `parent_iteration` 和本次调用的 while/branch report。与 `control_flow_stats()` 不同，它会保留每一次重复 nested invocation。trace 会绕过严格 Vulkan nested replay，改用精确 portable-parent 执行，使每次 invocation 都可观测。 |
| `Graph.submit(args, *, pacer=None, lane=None, on_saturation='wait', telemetry=False, workspace_lane=None, wait_mode='default', observations=True)` | 与 `run()` 使用相同的精确参数、生命周期、并发和 AD 合同，返回一个 `SubmissionTicket`，并可选择加入共享准入节奏。`lane` 仍表示 pacer lane；`workspace_lane` 可把提交固定到一个 Graph-owned execution/workspace lane。`telemetry="summary"` 增加 while/bounded snapshot、queue/submission accounting 与 lazy pipeline definition，但不插入 backend timestamp marker；`telemetry="timestamps"` 追加 whole-ticket/region GPU timestamp，`True` 是其兼容别名。默认不增加 telemetry buffer/report。结构化提交接受满足资格的 CUDA 和 Vulkan while/if/switch，以及满足资格的 depth=2 multi-inner sequence。portable 控制与不支持的原生组合会明确失败。 |
| `Graph.prepare_telemetry(mode, *, slots=1)` | 在不执行 Graph、也不读取用户资源的前提下，显式分配一个到配置上限数量的有界 telemetry slot，并编译所需 packed snapshot kernel。`mode="timestamps"` 还会执行一次空 instrumented transaction，把 backend event/query 初始化移出首次测量提交。准备覆盖当前已物化 workspace lane；后续 lane 复用 compiled kernel，但自行物化有界 storage。`False` 不执行操作。 |
| `SubmissionTicket.telemetry()` | 必要时等待，并在请求遥测时返回 immutable schema-v5 `GraphSubmissionTelemetry`；否则返回 `None`。region 报告包含 terminal counter、停止位置和 nested invocation count，`pipeline` 是 ticket-owned `GraphPipelineReport`。nullable GPU duration 不会从 host wall time 推测。 |
| `SubmissionTicket.pipeline_report()` | 返回与 `ticket.telemetry().pipeline` 相同的 immutable pipeline 对象，必要时等待；未请求 telemetry 时返回 `None`。 |

#### `GraphBindingSet`

位置：`taichi_forge.graph`；这是由 `Graph.bind()` 构造的稳定公开 API。它把一次资格化成功的
runtime 参数发布为不可变版本，适合一个绑定集合被重复 replay 的生产路径：

```python
bindings_a = graph.bind({"source": source_a, "output": output_a})
bindings_b = graph.bind({"source": source_b, "output": output_b})

graph.run(bindings_a)
graph.run(bindings_b)
graph.run(bindings_a)
```

上面的 A→B→A 不需要在每次 replay 重建 Python storage descriptor、owner、layout 或 alias
证明。原生 CGraph 仍会执行 generation-qualified resource identity 查找，并在每次提交重新取得
异步 owner/lease；`fast_path_qualified` 因此是性能诊断，不是“完全没有原生安全边界”的承诺。
对于有界的重复资源集合，应像上例一样预发布一个 BindingSet/集合；`update()` 是显式发布
边界，不承诺与 replay 相同的成本。

| API | 合同 |
| --- | --- |
| `bindings.revision` | 当前已发布版本的单调 revision。失败的更新不会改变它。 |
| `bindings.fast_path_qualified` | 当前版本能否复用预扁平化 frame 的诊断值。`False` 仍保持正确执行，并通过保守 slow path 处理动态 provider、temporary 或其他逐提交状态。 |
| `bindings.snapshot()` | 返回当前公开参数的 immutable mapping。Python scalar/matrix 按值快照；ndarray/texture 等 device resource 保留对象 identity，因此其设备内容仍可在 invocation 之间变化。 |
| `bindings.update(values=None, /, **changes)` | 原子发布 partial copy-on-write 更新。更新先完整资格化 candidate；dtype/layout/alias/owner 等检查失败时旧版本继续可用。 |
| `bindings.replace(arguments)` | 用完整精确参数 mapping 原子替换当前版本，采用与 `Graph.bind()` 相同的发布检查。 |
| `bindings.statistics()` | 返回当前资格与生命周期诊断。字段可增加；应用不应根据 blocker 字符串改变 correctness 路线。 |

同一个 BindingSet 可被并发读取和更新；一次 invocation 只观察一个完整版本。paced
`Graph.submit()` 在 admission 等待结束后才取得版本，因此等待期间成功发布的更新可成为该次
提交所用版本。已经进入异步提交的旧版本及其资源会保留到 completion，之后自动回收。
`ti.reset()` 或 runtime reinitialization 会使旧 Graph 及其 BindingSet 一并失效。

同一个 graph 的并发 host 调用以完整 invocation 为单位排队；不同 graph 不共享该锁。
该边界不隐含 `ti.sync()`。单 workspace lane 保留旧的 completion-fence 复用规则；多 lane
可让相互独立的 submission 不再等待上一 lane 的 device completion，但不会使同一
workspace 可重入，也不承诺在不同 backend stream 上同时执行。调用 `ti.reset()` 后必须
重新编译 graph。
销毁任一被引用的 SNodeTree 也会使 Graph stale；构造替代 Field layout 后必须重建 Graph。

`Graph.run()` 与 `Graph.submit()` 都是 primal-only。active `ti.ad.Tape()` 或
`ti.ad.FwdMode()` 内调用会抛出
`TaichiRuntimeError`，因为 backend Graph invocation 对自动 AD 不透明，否则会静默漏掉
gradient 或 dual propagation。用户可显式构建 `kernel.grad` Graph 并在上述上下文外手工
运行；Forge 当前不声明自动 primal/adjoint Graph pair。
同一规则覆盖跨线程：Graph host submission 活跃时 automatic AD 不得进入，AD setup
期间 Graph 不得启动，runtime-global AD context 不得重叠。这些检查不等待 device 完成。

运行参数 key 来自已编译的 graph 定义。旧引擎模板适配器若直接写入 durable AOT plan，
Forge 仍会恢复其中实际的 `ti.graph.Arg` 名称以保持兼容；新代码应使用上面的
`template_args=` 公共入口。该兼容路径不放宽合同，未声明的 extra key 仍会报错。直接
访问下划线 AOT/native builder 对象不是公开用户 API。

### `SubmissionTicket`

位置：`taichi_forge.graph`；由 `Graph.submit(args)` 返回。

```python
ticket = graph.submit(args)
if not ticket.done():
    do_independent_host_work()
ticket.wait()
```

| API | 合同 |
| --- | --- |
| `ticket.done()` | 非阻塞轮询本次 invocation，不做 device-wide synchronization。成功完成后返回 `True`；可重复调用。延迟出现的后端错误会在观察到时抛出。 |
| `ticket.wait()` | 只等待排序到本次 invocation 的工作；不等价于全局 `ti.sync()`。可重复调用并返回 `None`。 |
| `ticket.telemetry()` | 完成后返回 opt-in immutable submission telemetry；默认提交返回 `None`。 |
| `ticket.pipeline_report()` | 返回 opt-in immutable `GraphPipelineReport`；默认提交返回 `None`。 |
| `ticket.backend` | 只读后端名称，仅用于诊断。 |
| `ticket.sequence` | Program 内单调递增的只读完成序号，仅用于诊断；它不是可持久化或跨 runtime 的排序 key。 |
| `ticket.workspace_lane` | 本次 invocation 选中的只读 Graph-owned workspace lane；与可选的 SubmissionPacer lane 相互独立。 |

CPU 票据返回时已经完成。CUDA/Vulkan 票据可能仍在执行，但极短工作也可能在
`submit()` 返回前完成。即使应用丢弃票据，runtime 参数 allocation 与 Forge native-node
owner 仍会保留到后端完成；`ti.sync()` 和 `ti.reset()` 也会安全退役待处理票据。票据只是
完成句柄，不是 `asyncio` future、callback scheduler、跨 Graph dependency 对象或跨
Program 同步原语。

### `SubmissionPacer`

位置：`taichi_forge.graph`。该对象为共享它的 `Graph.submit()` 与 CUDA/Vulkan
`BatchedSolvePlan.submit()` 提供有界、协作式的异步准入：

~~~python
pacer = ti.graph.SubmissionPacer(
    2,
    max_in_flight_per_lane=1,
    max_queued=8,
)
physics = solve_plan.submit(
    rhs, out=x, pacer=pacer, lane='physics'
)
render = render_graph.submit(
    render_args, pacer=pacer, lane='render'
)
physics.wait()
render.wait()
~~~

| API / 参数 | 合同 |
| --- | --- |
| `SubmissionPacer(max_in_flight, *, max_in_flight_per_lane=None, max_queued=64)` | `max_in_flight` 限制已进入 backend 的未完成 invocation；可选单 lane 上限避免一个 producer 占满全部容量；`max_queued` 限制等待准入的调用数。 |
| `lane` | 非空字符串。不同对象使用相同名称时属于同一调度 lane；未指定时每个 Graph 使用独立默认 lane，而同一 batch plan 的 workspace clone 共享默认 lane。 |
| `on_saturation='wait'` | 等待容量，并在 lane 间按 work-conserving round-robin、lane 内按 FIFO 获得完整 host launch turn。 |
| `on_saturation='raise'` | 若不能立即获得 launch turn，则在提交任何 backend work 前抛出 `TaichiRuntimeError`。 |
| `pacer.statistics()` | 返回 schema v2 snapshot，包含当前/峰值 in-flight 与 queued 数、grant/rejection/completion/failure 计数、准入等待时间、逐 lane 统计和 `contract`。统计调用会非阻塞回收已经完成的票据。 |

一个 invocation 的 host launch turn 不与另一个 paced invocation 交错；launch 完成后，最多
`max_in_flight` 个 invocation 仍可在 backend 异步执行。准入需要等待时，一个已经阻塞的调用
会作为协作式 progress steward，以有界自适应退避轮询全部 in-flight completion；存在单 lane
上限时先检查受限 lane，但较晚完成的快任务仍可在更早提交的慢任务结束前释放全局容量。轮询
只在存在等待调用期间运行，pacer 不创建后台 worker thread。

Pacer 的容量单位是完整 invocation 的数量，不是显存字节、kernel 数或预计 GPU 时间。
`max_in_flight > 1` 只表示多个票据可以同时处于未完成状态；API 不创建或承诺独立的 CUDA
stream、Vulkan queue、kernel 并发或设备抢占。每个在途 invocation 还可能保留参数 allocation、
Graph replay state、operator numeric generation 和调用方资源。Pacer 不统计持久 solver workspace，
也不限制未共享该 pacer 的提交。`statistics()["contract"]` 以机器可读形式报告这些边界。

对于单 GPU 上的大型 solve 或 Graph，建议从 `max_in_flight=1` 开始；只有 trace 同时证明存在
可隐藏的宿主等待、设备利用率改善且显存/尾延迟可接受时，才提升到 2。实时循环应使用较小的
`max_queued`，并优先用 `on_saturation='raise'` 在入队前执行跳帧或降级。大量小任务应先在一个
Graph 或 batch 中合并，不应通过增加 ticket 数量代替批处理。

该合同是显式协作边界：未使用同一 pacer 的提交不受其控制；它不会重新排序已经进入
CUDA stream 或 Vulkan queue 的命令，也不是 priority scheduler、dependency graph 或
`asyncio` executor。一个 pacer 只属于首次绑定的 runtime generation；`ti.reset()` 后必须重建。
若 backend completion 报错，pacer 会 fail closed，拒绝后续准入并保留第一次完成错误。

### 致命后端错误与 runtime reset

Forge 会为当前 Program 保留第一次 context/device 级致命后端错误，例如
`VK_ERROR_DEVICE_LOST`，以及 CUDA illegal address、device assertion、launch
failure 等执行错误。由于 GPU 异步执行，错误可能最先从 kernel/Graph 调用、
`SubmissionTicket.done()` / `wait()`、`ti.sync()` 或 GGUI 提交边界出现。

第一次致命错误之后，后续 kernel、Graph、completion recording、同步和 Vulkan
显示提交都会快速拒绝，并引用同一个 first fault。Forge 不会重试失败 invocation，
也不会让 teardown 的次生错误覆盖根因。swapchain out-of-date/suboptimal、
not-ready poll、非法参数、不支持的 capability 与 stale handle 仍属于单次操作错误，
不会仅凭这些结果 poison Program。

失败或仍在途工作涉及的输出应视为未定义。清理前应先停止应用 producer thread，
丢弃这些输出，并调用 `ti.reset()` 退役旧 Program。fault-aware teardown 会跳过不安全
的 queue/event/fence/device wait，同时继续释放 host-owned 状态和可安全析构的后端
handle。这不是原地恢复：真实 CUDA context loss 或 Vulkan device loss 之后，不保证
同一进程还能创建可用的后端工作，必要时必须重启进程。旧 Program 的 Graph 和 ticket
不会重新有效。

### `Graph.execution_stats()`

返回冻结的 schema v7 `GraphExecutionReport` snapshot。这是稳定公开诊断 API；应用代码
不应直接读取 `_graph_stats`。

顶层 report 包含：

- architecture 与 lifecycle state；
- node、CGraph、native node、dispatch 和 compiled task 数；
- runtime argument 与带 generation 的 static dependency 数；
- 不包含 pointer 的 static layout fingerprint；
- 最近一次聚合 execution path 与 fallback reason；
- backend Graph、backend replay、ordinary fallback segment 数；
- temporary、observation、telemetry、internal storage、workspace lane 与 Graph
  持有的 provider generation memory/ownership counter；
- immutable per-segment report 与 counter completeness 状态。

per-segment 数据可区分 CPU `ordinary`、CUDA capture/exact replay/patched
replay/recapture、Vulkan record/replay、native dispatch 和 ordinary fallback；同时报告
有界 persistent argument bytes、replay eligibility、fallback 分类、retry 状态与详细计数。
CUDA conditional replay 还会报告异步 control upload、因两个 deferred batch 上限产生的等待，
以及 deferred batch 峰值。

schema v7 保留 v6 的逐 segment `replay_attribution` 结构，并增加去重后的
`provider_memory` tuple。`memory.provider_generation_*` 只汇总 Graph 实际持有的 provider
generation requested bytes，不会混入 Graph-owned `persistent_bytes`。厂商库或 driver ABI
无法给出字节数时，使用 `None`、false completeness bit 与 `opaque_component_count` 保留未知，
不会伪报为零；raw、committed 与 cached device memory 仍以 runtime allocator statistics 为准。

生产 CGraph replay 固定关闭 `replay_attribution`，
不读取时钟，也不更新累计归因 counter。`execution_stats()` 是无副作用 snapshot：重复调用
不能改变 replay 资格、启用 backend instrumentation 或让后续执行增加 readback。未采集的详细
counter 保持为零，并明确报告 `counters_complete=False`。需要测量某次执行时，应使用
`Graph.submit(..., telemetry="summary")` 或 `"timestamps"`；普通 Graph replay 不读取
telemetry。

### 硬件 provider 内存报告

`ti.hardware.ray.TriangleScene`/`TriangleBLAS`/`InstanceTLAS`、
`ti.hardware.fft.CufftPlan1D`、
`ti.hardware.linalg.CudssPlan`、`ti.hardware.raster.RasterPass` 和已存储 cuSPARSE
recording 等可复用硬件资源提供 `memory_report()`。冻结的 `HardwareMemoryReport` 使用
schema v1，区分可知的 requested
bytes 与不透明 driver/provider component，不把未知字节数当成零。provider 关闭后 resident
requested bytes 变为零，但保留已知 capacity 供规划；属于旧 runtime generation 时报告
`runtime_invalid`。

### `GraphBuilder.append_native(node, *, prewarm=False, admission="explicit")`

在 `ti.graph.GraphBuilder` 上可用。

向 graph 追加 Forge DSL-defined native node。

```python
builder = ti.graph.GraphBuilder()

seq = ti.algorithms.primitive_sequence()
seq.max_abs_delta(values, reference)
builder.append_native(seq, prewarm=True, admission="auto")

graph = builder.compile()
graph.run({})
```

参数：

| 参数 | 含义 |
| --- | --- |
| `node` | Forge-defined native node，例如 `PrimitiveSequence`、`DeviceCheckResult` 或 `DeviceMetricResult`。 |
| `prewarm` | 在存入 graph 前编译 / 预热 native node。 |
| `admission` | `"auto"` 只接受 backend-integrated action；`"explicit"` 还允许诊断用 segmented provider。 |

recordable native node 可进入 mixed dispatch region 和结构化控制。provider 可声明私有
workspace requirement；Graph 为每个 invocation 分配有界 arena storage，并且不把这些
绑定暴露到公开 runtime 参数字典。并发 ticket 使用独立 arena slot。不能记录 action、
不能绑定当前 slot 或尚未资格化当前 backend 的 provider 会在提交前明确失败。
连续的 ordinary CGraph 与兼容 recordable-provider segment 会编译为一个 backend region；
fixed/private binding 冲突会在提交 backend work 前明确失败。

`BackendCommandRecording` action 是明确例外：每次 append 都会 flush ordinary CGraph
segment，并保留为独立 native-command node。root Graph 维持这些 node 之间的顺序与
lifetime，但不声称 CUDA-Graph/Vulkan-command-buffer fusion。CUDA cuBLAS/cuSPARSE 组合
以及 Vulkan AS-refit/query 组合已按这种分段形式通过正确性资格；backend command 仍不支持
放入 structured `Sequential`。

默认 `admission="explicit"` 为 provider-local native node 保持向后兼容，但不会把 segmented
provider 变成同一个 backend Graph 的一部分。生产自动选择应使用 `admission="auto"`；
fragmented plan 会在 materialization 阶段以稳定 reason code 失败。immutable manifest 与
`Graph.physical_plan()` 会区分 recordable action、backend Graph launch、physical queue
submission 与 loose helper。

请求 submission telemetry 时，每个已编译 native action 还会拥有 immutable
`NativeActionManifest`。它包含符号化 public runtime binding、provider-derived private
runtime binding、resource effect、temporary requirement、fixed/private binding 名、
lifetime lease 数、recordability、合格 backend、
update policy 与 synchronization domain；绝不包含 provider-owned storage 对象、allocation
handle 或 host/device 地址。opaque action 与已经合并进 CGraph stage 的 recordable action
仍会被明确区分。

`GraphPipelineReport` 描述优化后的 execution-root stage，因此 stage 边界可能不同于源码的
append 边界。`dispatch_count` 与 `physical_dispatch_count` 是静态编译定义计数，不是本次
invocation 的动态迭代数。`declared_temporary_bytes` 是 provider 声明之和，不是实测 peak
allocation。已有 structured-region timestamp 会映射到对应 stage；普通 CGraph/native
stage 会报告 `gpu_duration_ns=None`，不会把 whole-ticket duration 伪装成该 stage 的耗时。
backend 可提供时，pipeline report 仍会保留 whole-ticket GPU timing。

pipeline schema v2 还会在每个 stage 中暴露 immutable `tasks`、
`bounded_dispatches`，以及 `task_mapping_status` 和 `bounded_mapping_status`。
普通编译 CGraph stage 报告 `available`；task 与 profiler/NVTX label 使用同一个
`GraphTaskManifest` identity，
并在 backend 能证明时携带 requested、selected 与 invocation-resolved geometry。bounded
report 包含 logical dispatch index、可无歧义映射时的 physical dispatch index、label、count
source/name、capacity、block size、selected route、physical launch kind、source/useful/
executed/skipped/encoded count、overflow 与 snapshot status。`None` 是刻意的诚实边界：例如
ordered segment 不会用单个 aggregate extent 伪造逐 segment useful count。device snapshot
属于 ticket slot，因此提交后复用或修改 `DeviceExtent` 不会改变更早的 report。
structured while/if/switch stage 报告 `structured_runtime_dependent` 并把两个 tuple
留空：其实际分支、迭代次数和物理 lowering 都在运行时决定，Forge 不会把内部
CGraph 的局部索引拼接成虚构的物理序列。已有 stage 字段仍会提供 structured
region timing。

该可观测性是 opt-in 采样工具。默认路径不查询 task manifest、不物化 telemetry arena、
不追加 snapshot kernel，也不执行 readback。启用后，每个 distinct device extent 在每个活跃
telemetry slot 中占 8 bytes，并增加一个很小的 tail snapshot dispatch；完整 report
materialization 会等待 ticket 并读取该 slot。

局限：

- 只支持 Forge-defined DSL native node。任意用户 native callback capture 不是公开 API。
- native graph replay 目前面向 JIT/runtime。AOT native-node serialization 不是当前公开能力。
- 不隐含跨后端 graph 执行。node 必须匹配它编译时所在 runtime 和资源。

参考：[Dense Field Graph](dense_field_graph.zh.md)与
[Graph 兼容性与迁移指南](graph_migration_guide.zh.md)。

## `taichi_forge.ui`

### `ti.ui.DisplayFrame`

位置：`taichi_forge.ui.display_frame`，导出为 `ti.ui.DisplayFrame`。

GGUI `set_image` 提交链路使用的 display-ready frame 对象。当调用方已经持有可显示
表示，并希望跳过通用输入识别和 repack 时使用。普通图像仍优先使用
`canvas.set_image`；Taichi field 与 ndarray 输入会自动选择合格的 CUDA-Vulkan
shared storage 或经过优化的 device-side staging 路径。

构造函数：

| API | 输入 | 参数 / 局限 |
| --- | --- | --- |
| `DisplayFrame.from_numpy_rgba8(image, *, copy=False, transpose=True)` | host RGBA 图像 | `uint8`，默认 shape `(W, H, 4)`；`(H, W, 4)` 使用 `transpose=False`。除非 `copy=True`，否则须 C-contiguous；不自动上下翻转。 |
| `DisplayFrame.from_texture(texture, *, transpose=False)` | `ti.Texture` | texture 必须属于兼容 graphics 后端。 |
| `DisplayFrame.from_packed_u32_ndarray(image, *, transpose=True)` | 2D `ti.ndarray(ti.u32)` | 每个元素是 packed RGBA8。构造函数会缓存 field metadata 以便重复提交。 |

### `Canvas.acquire_frame(width, height)` / `Canvas.repeat_frame()`

`acquire_frame` 在同 GPU 的 CUDA-Vulkan sharing 路径，或已选 Vulkan 域的冷准备显示池中，
借用 Canvas 管理的 `WritableDisplayFrame`。Vulkan 仅接受该域的 prepared Graph/AOT writer，
且已写帧必须传入其精确 `source_completion`，见[执行域显示合同](cuda_execution_domains.zh.md#vulkan-prepared-writable-显示槽)。
向 `frame.pixels` 写入 packed RGBA8 后提交或取消；context manager 退出会取消未提交写入。
共享能力不支持时抛异常，可见窗口背压时返回 `None`。这不是任意外部图像导入 API。

`repeat_frame` 重显上一次实际提交的 borrowed image，返回 `DisplayCompletion`；背压或没有
缓存图像时返回 `None`。它不复用可写 view，也不缓存 GUI/geometry 命令。

布局、resize、所有权及 source/display 完成边界示例见[显示帧提交](display_frame.zh.md)。

### `Canvas.submit_frame(frame, *, track_source=False, track_completion=False)`

位置：`taichi_forge.ui.canvas.Canvas`。

提交 `DisplayFrame`，或结束从此 Canvas 借用的 `WritableDisplayFrame` 写入。
`track_source=True` 仅适用于后者，通过 `frame.source_completion.done()/wait()` 表示此前
CUDA producer 工作完成。`frame.completion.done()/wait()` 则表示渲染提交后 GGUI GPU reader
完成，不代表显示器上屏。`track_completion=True` 也能为普通 DisplayFrame 返回这一消费者完成对象；
未开启时，普通提交不创建完成对象。

```python
frame = ti.ui.DisplayFrame.from_packed_u32_ndarray(color_buffer)
canvas.submit_frame(frame)
```

返回：默认接受为 `True`、丢弃为 `False`；`track_completion=True` 时分别为 `DisplayCompletion`、`None`。
已接受但尚未渲染的帧被替换／丢弃时，完成对象变为 cancelled。通过 `Window.show()` 实际提交，
复用输入存储前检查／等待消费者完成，详见[显示生命周期说明](display_frame.zh.md)。

说明：

- `canvas.set_image(frame)` 会转发到 `canvas.submit_frame(frame)`。
- 普通 `canvas.set_image(...)` 输入仍然保留。CUDA Taichi field/ndarray 图像在
  device identity 与 external memory/semaphore capability 合格时，会直接 pack 到
  Vulkan-exportable shared buffer。其它 CUDA/Vulkan 输入保留既有 device staging；
  两种路径都不需要逐帧 device-to-host 往返。
- C-contiguous host `uint8` RGBA NumPy 输入会直接走 host RGBA8 提交路径。只有当
  producer 已经把 packed RGBA8 写入 2D `ti.u32` ndarray 时，才需要直接使用
  `DisplayFrame.from_packed_u32_ndarray(...)`。
- CUDA-Vulkan sharing 会自动资格验证并 fail closed。资格验证失败时，`set_image()`
  通过既有 staging path 保持相同结果合同；`window.get_display_stats()` 可报告实际
  提交路径。

### Display Statistics

位置：`taichi_forge.ui.window.Window`。

| API | 用途 |
| --- | --- |
| `window.is_headless_display()` | 返回窗口是否使用 offscreen display sink。 |
| `window.get_display_stats()` | 返回 `set_image` / `show` 的显示提交统计。 |
| `window.reset_display_stats()` | 重置显示提交统计。 |

引擎循环可以用这些 API 统计 accepted、submitted、dropped、reused，以及 `zero_copy_render_submissions` 和 `last_render_zero_copy`。

参考：[显示帧提交](display_frame.zh.md)。

### Window 四边根布局

位置：`taichi_forge.ui.window.Window`。

`window.configure_layout()` 可以在中央 render viewport 周围按用户选择启用 top、
bottom、left、right 任意组合；尺寸使用逻辑像素：

```python
layout = window.configure_layout(
    top=ti.ui.EdgeRegion(size=44, resizable=False),
    bottom=ti.ui.EdgeRegion(size=28, minimum_size=20),
    left=ti.ui.EdgeRegion(size=260, minimum_size=160),
    right=ti.ui.EdgeRegion(size=320, minimum_size=180),
    minimum_render_size=(320, 240),
)

with layout.region("top") as bar:
    bar.text("Simulation")
with layout.region("left") as panel:
    panel.text("Scene")
with layout.region("right") as panel:
    panel.text("Solver")
```

传入 `None` 会停用对应边。每条启用的边都可独立调整和折叠：拖动内侧分隔线改变
尺寸，双击折叠，点击窗口边缘的小 handle 恢复。`layout.set_collapsed()`、
`toggle()` 与 `disable()` 可单独修改一条边；`layout.state` 同时报告 logical 与
framebuffer 矩形。

中央矩形会统一驱动 Vulkan/Metal viewport 与 scissor、camera aspect、scene/circle/
line 尺寸以及全屏 image。swapchain、完整窗口 clear、截图和 depth-buffer shape
保持不变，因此不增加中间 render target 或像素 copy。render 交互应使用
`window.get_render_cursor_pos()`、`is_cursor_in_render_viewport()` 与
`is_render_input_available()`；原有 `get_cursor_pos()` 继续保持完整窗口语义。

### GGUI 响应式面板与字体

位置：`taichi_forge.ui.imgui.Gui`，由 `window.get_gui()` 返回。

| API | 用途 |
| --- | --- |
| `gui.set_font_scale(scale)` | 使用固定的正数字体倍率，并停止自动跟随窗口高度。 |
| `gui.set_font_scale_from_window_height(reference_height, reference_scale=1.0)` | 根据窗口逻辑高度连续计算字体倍率。 |
| `gui.get_font_scale()` | 返回为当前帧准备的有效字体倍率。 |
| `gui.set_font_size(size)` | 使用以逻辑像素计量的固定字体大小。 |
| `gui.set_font_size_from_window_height(reference_height, reference_size=16, minimum_size=12, maximum_size=24)` | 根据窗口逻辑高度连续计算有上下限、保持可读的字体大小。 |
| `gui.get_font_size()` | 返回有效的逻辑像素字体大小。 |
| `gui.set_font_zoom(zoom)` / `gui.get_font_zoom()` | 在固定或响应式基础策略上设置/读取用户缩放。 |
| `gui.adjust_font_zoom(delta)` / `gui.reset_font_zoom()` | 调整用户缩放，或在不删除基础策略的前提下恢复到 1。 |
| `gui.enable_font_shortcuts(enabled=True)` | 开启或关闭 edge-region 字体快捷键。 |
| `gui.sub_window(name, x, y, width, height=None)` | 创建固定宽度、随可见内容自动调整高度的面板；传入数值高度时保留原有固定尺寸行为。 |
| `gui.collapsible_section(name, default_open=True)` | 在当前面板中创建可独立展开、收缩的分区。 |

高度跟随模式会在每个 GGUI frame boundary 应用
`reference_scale * logical_height / reference_height`。这里使用 ImGui 报告的
逻辑显示高度，而不是 framebuffer 像素高度，因此 HiDPI 像素密度不会被重复乘入。
窗口最小化导致逻辑高度为 0 时，会保留上一个有效倍率。
逻辑字体大小模式使用相同的线性计算，再限制到
`[minimum_size, maximum_size]`；默认在参考高度使用 16 像素，并保持在
12 至 24 逻辑像素的可读区间。倍率由字体图集内默认字体的真实基准大小推导，
不会假定特定字体一定是 13 像素。用户缩放会乘在任一种基础策略上。cursor 位于
edge region 时，`Ctrl+wheel` 和 `Ctrl++/-` 以 0.1 步长调整，`Ctrl+0` 恢复；
render viewport 内的 wheel 不会被消费，以免影响 camera。快捷调整限制在
0.5 至 3.0。

```python
window = ti.ui.Window("simulation", (1280, 720))
gui = window.get_gui()
gui.set_font_size_from_window_height(
    reference_height=720,
    reference_size=16,
)

with gui.sub_window("Controls", 0.02, 0.02, 0.3) as panel:
    with panel.collapsible_section("Solver") as section:
        if section:
            section.text("PCG")
            iterations = section.slider_int(
                "Iterations", iterations, 1, 100
            )
    with panel.collapsible_section(
        "Rendering", default_open=False
    ) as section:
        if section:
            section.checkbox("Enabled", True)
```

所有字体大小和倍率参数都必须是大于 0 的有限值，并满足
`minimum_size <= reference_size <= maximum_size`。自动高度面板每帧使用
Dear ImGui 的内容测量结果；任意数量的分区展开、收缩后，面板高度会在下一个
UI frame boundary 随可见内容变化，应用层无需计算高度。每个展开分区还拥有独立的
widget ID scope。字体策略只改变渲染，不重建 font atlas；Vulkan 与 Metal 共用
相同的计算和面板行为，不发生 GPU 回读，也不增加 GPU submission。

## `taichi_forge.linalg` 稀疏线性代数

该模块提供 fixed CSR/BSR pattern、value-only update、scale-aware iterative convergence、
provider-neutral MINRES、BiCGSTAB、restarted GMRES、variable-linear FGMRES，以及经过验证的 symbolic
factorization 复用合同。
完整用法与后端矩阵见
[稀疏 runtime 与线性代数](sparse_runtime_and_linear_algebra.zh.md)。绑定 runtime 的
operator API 另见[LinearOperator 与 SolvePlan](linear_operator.zh.md)。

| API | 用途 | 支持边界 |
| --- | --- | --- |
| `ti.linalg.SparsePattern.csr(rows, cols, row_offsets, column_indices)` | 从当前 runtime 的 `i32` ndarray 创建 immutable scalar CSR pattern。 | CPU values 支持 `f32/f64`；CUDA/Vulkan 支持 `f32`。每行 index 必须有序、唯一且在范围内。 |
| `ti.linalg.SparsePattern.bsr(block_rows, block_cols, block_size, row_offsets, column_indices)` | 创建 immutable BSR pattern。 | block size 为 2 至 12；solver 支持面窄于 SpMV。 |
| `pattern.matrix(values)` / `SparseMatrix.from_pattern(pattern, values)` | 为共享 immutable indices 绑定独立 numeric values。 | `values` 是当前 runtime 的一维 scalar Taichi ndarray。 |
| `matrix.update_values(values)` | 不重建 indices，只替换 compressed values。 | stored scalar 数量和 compressed order 必须不变。 |
| `ti.linalg.SparseCG(A, b, ..., atol, preconditioner, rtol)` | 求解 SPD 系统并返回 `(x, converged)`。 | CPU mutable/fixed CSR/BSR；CUDA scalar CSR/fixed BSR；Vulkan 无公开 stored CG。 |
| `ti.linalg.SparseMINRES(A, b, ..., atol, rtol)` | 求解显式存储的对称不定系统。 | CPU mutable/fixed CSR/BSR、`f32/f64`；identity preconditioner。 |
| `ti.linalg.SparseBiCGSTAB(A, b, ..., atol, rtol)` | 求解显式存储的非对称系统。 | CPU mutable/fixed CSR/BSR、`f32/f64`。 |
| `ti.linalg.SparseSolver` | 直接 LLT/LDLT/LU 分解和求解。 | CPU mutable Eigen provider 与文档列出的 CUDA scalar-CSR 路径；Vulkan 不支持。 |
| `ti.linalg.OperatorTraits(...)` / `.spd()` | 不通过 sampling 或 inference，显式声明数学性质。 | CG/PCG 要求可信的 self-adjoint 与 positive-definite trait；MINRES 要求可信 self-adjoint，并拒绝声明为 singular 的 operator。 |
| `ti.linalg.LinearOperator.from_sparse_matrix(A, traits=...)` | 把 fixed CSR/BSR 绑定为 runtime-owned linear map。 | CPU `f32/f64`；CUDA/Vulkan `f32`；不复制、不 fallback。 |
| `LinearOperator.from_kernel(..., adjoint=...)` / `.from_graph(..., adjoint=..., state=...)` | 绑定精确 f32 ndarray kernel ABI 或按 role 分类的 compiled Graph；整数 size 是方阵简写，tuple 表示 `(range, domain)`。 | CPU、CUDA、Vulkan；显式 adjoint；topology/numeric/workspace 为 operator-owned snapshot。`state` 为每个 distinct dependent pure-dense SNodeTree 至少提供一个代表性的 root-dense scalar/Vector/Matrix Field，并 zero-copy 保留该 tree。依赖 tree 漏报或多报、dependent tree 含任一 sparse/dynamic node、storage 已销毁或跨 runtime 都会 fail closed；key 只是诊断标签，匹配粒度是 tree。 |
| `operator.graph_action(input_arg, output_arg, *, adjoint=False)` | 把一次 compiled-kernel 或只含 direct dispatch 的 compiled-Graph operator apply 录入 Graph root 或结构化 `Sequential` body。 | CPU/CUDA/Vulkan f32。通用和 legacy compiled Graph 都保持有序 multi-dispatch forward action；通用形式可录制显式登记的 adjoint。兼容的 values-only generation 在 launch 时 rebind，并由每次 submission pin，不需要重建外层 Graph。topology/schema/SNode/runtime 变化会 fail closed。单个 action 不保证性能提升，预期收益来自 multi-action composition。 |
| `operator.prepare_apply(input, out, *, adjoint=False)` | 返回固定 dense 绑定和 recordable generation 的 `PreparedOperatorPlan`（0.6.3）。 | f32 qualified action；准备不运行数学、不做 field staging。新 numeric/coefficient 需重新 prepare，输入/live field 原位更新可见。`record()` 仅 root，独立保留快照。见 [prepared apply](linear_operator.zh.md#prepared-apply063)。 |
| `ti.linalg.FieldLinearOperator(matvec_kernel)` | 包装 `MatrixFreeCG` 与 `MatrixFreeBICGSTAB` 使用的 callback-only `(x, y)` field ABI。 | field-shaped legacy 合同；不提供 provider capability、resource generation、storage view、composition 或 SolvePlan 适配。 |
| `ti.linalg.prepare_matrix_free_cg(A, b, x, ...)`、`prepare_matrix_free_bicgstab(...)` | 为 Python 驱动的重复求解绑定 field 算子、右端项、初值与收敛参数。原位更新字段后，用 `plan.solve()` 求解并取得收敛状态。 | 回调须覆写输出。CG 持有四个临时字段，BiCGSTAB 持有九个。用上下文管理器或 `close()` 释放。 |
| `ti.linalg.vector_view(field, *, indices=None, offset=None, length=None, stride=1)` | 把 canonical root-dense scalar/Vector/Matrix field 声明为 runtime-bound scalar-flat vector；可选显式 indexed subset/permutation 或 immutable range。 | 1D/2D/3D、`f32/f64`，并服从 operator/provider/backend 的 dtype 支持。indices 为非空、范围内、唯一的 `i32` 值，并在构造时冻结。range 是 host-known、positive-stride、完成 bounds check 的参数，且与 indices 互斥；compact `stride=1` range 保留 qualified direct storage，strided/indexed view 使用 device staging。sparse SNode 与 noncanonical layout 明确失败。 |
| `ti.linalg.vector_io_capabilities()` / storage-view metadata | 查询版本化 storage、layout、execution mode、zero-copy 资格与 indexed topology 合同。 | compiled kernel 在 CPU/CUDA/Vulkan 上直接绑定 compact 与一维 scalar affine runtime storage。compiled Graph 直接绑定 compact storage，并通过 backend-qualified dispatch 保持 affine zero-copy 执行。native CSR/BSR 在 CPU/CUDA 上接受 compact direct storage；Vulkan dense field 与 solve boundary 使用可复用 device staging。 |
| `operator.apply(x, out=None, *, alpha=1, beta=0, addend=None)` / `operator @ x` | 同步执行 `out = alpha * A(x) + beta * addend`。 | 一维 scalar ndarray、可 scalar-linearize 的 dense field/view 或经过资格验证的 `DenseNdarrayView`；CPU 与 CUDA/Vulkan f32 ndarray 支持通用系数；`beta=0` 不读取 addend；禁止 input/output alias。GPU addend/output alias 使用一个持久 scratch。 |
| `operator.parameterized_affine(other=None, *, alpha, beta, alpha_range, beta_range)` / `.update_parameters(...)` | 构造 `alpha*A + beta*B`；省略 `other` 时为 identity shift，并原子发布系数 generation。 | CPU `f32/f64`；CUDA/Vulkan Program-bound `f32`。必须声明闭区间，trait 证明以整个区间为边界。更新需要精确当前 version；缓存 Graph action 无需重建即可 rebind，并 pin in-flight generation。 |
| `operator.scaled(...)`、`.shifted(...)`、`operator + other`、`.compose(...)`、`.adjoint()`、`block_diagonal(...)`、`identity(...)` | 构造最小线性算子代数。 | CPU `f32/f64`；CUDA/Vulkan 支持 Program-bound f32 scale/shift/sum/compose。GPU fixed-layout block diagonal 要求 direct-affine f32 leaf，以连续 zero-staging subview 执行。leaf 可录制时，container 本身也是 Graph/SolvePlan action，使用 private derived subview 且没有 block-sized temporary。recordable shift 只增加一个 in-place `axpby`，不分配 identity-sized temporary。adjoint 需要显式 capability。 |
| `ti.linalg.inverse_block_diagonal(inverse_blocks, block_size, *, assume_spd=False, assume_nonsingular=False)` | 从调用方提供的 row-major f32 inverse block 构造 recordable fixed-linear scalar/small-block preconditioner。 | CPU/CUDA/Vulkan，1 至 12 阶。PCG 要求明确声明 SPD。GMRES 固定右预条件可只声明可逆，用 `update_numeric()` 更新系数。 |
| `ti.linalg.SmallBlockInverseBuilder(block_size, block_count, regularization=0, pivot_tolerance=...)` | 通过 `build()` 或单 dispatch `graph_action()` 在 device 上构造 row-major f32 inverse block。 | CPU/CUDA/Vulkan，size 1–12。pivot tolerance 相对于 regularized block 的最大绝对系数；f32 无法表示的控制值会失败。逐 block device status：0 成功、1 非有限、2 奇异/病态；失败输出为零。不隐式读回 status 或推断 SPD。 |
| `ti.linalg.qualify_operator(operator, reference=..., ...)` | 生成版本化、JSON 可序列化的 provider-neutral 协议证据。 | 记录 oracle/adjoint/generalized apply、同步计时、resource stamp 与 native counter；unsupported 不 fallback。 |
| `summarize_operator_qualifications(reports)` | 从 detached report 生成确定性的 backend/provider 支持矩阵。 | schema-v1 JSON 字典；保留每项 check 的 passed/failed/unsupported 状态。 |
| `ti.linalg.qualify_solve_plan(plan_or_factory, rhs, reference=..., ...)` | 为单系统或独立 batch plan 生成版本化 correctness/lifecycle/execution 证据。 | 区分 build/first/warm wall time 与合格异步 submit；记录真实残差、A/M 身份、iteration/work/resource/pacer telemetry；不推测 device time。 |
| `summarize_solve_qualifications(reports)` | 从 detached report 构造确定性的 solver/backend/provider/policy 矩阵。 | schema-v1 JSON 字典；保留 check、计时 availability、归一化 work metric 和原始 telemetry。 |
| `ti.linalg.PreconditionerPlan(target, action, method=..., behavior=..., selection=...).setup()` | 建立 fixed-linear 近似逆或有界 variable-linear action table 的 provenance/compatibility 生命周期。 | `fixed_linear` 的 `action` 是一个 operator；`variable_linear` 接受 1-32 个 operator sequence，并通过 `selection="cyclic"` 供 FGMRES 使用。CPU/CUDA/Vulkan；target 更新默认 stale；recordable fixed-linear action 可由 Graph PCG 消费，每张 ticket 会 pin 精确 approved target/action pair；variable table 在发布任何 generation 前会先验证全部 action。 |
| `preconditioner.pin()` / `.apply(r, out=None, iteration=0)` / `.metadata` / `.statistics()` | pin 精确 target/action generation 并应用 native action。 | 无 Python hot-path callback；`iteration` 选择 variable-linear action。报告 build/accepted stamp、schedule update counter、generation publish/retire/release，以及 refresh operation/transfer/resource counter；solver telemetry 另行报告 action selection/wrap。 |
| `ti.linalg.SolvePlan(operator, method=..., preconditioner=..., execution_policy=..., check_interval=..., restart=..., submission_workspace_lanes=1, submission_workspace_saturation="wait")` | 构造 persistent CG、PCG、MINRES、BiCGSTAB、restarted GMRES 或 FGMRES plan。 | CPU GMRES/FGMRES 支持兼容的 `f32/f64` host action；CUDA/Vulkan `f32` 支持 fixed stored 或 compiled provider。FGMRES 消费有限 variable-linear action table，持有 `restart` 个预条件 basis vector，并使用 direct native submission。submission workspace 选项只作用于缓存的 f32 CG/PCG `submit()` Graph。restart 可取 1 至 32 的整数；完整 provider/policy 矩阵见详细指南。 |
| `plan.graph_action(rhs_arg, output_arg, initial_guess=..., name=...)` | 将完整 f32 CG/PCG 求解内联为 structured Graph action，并开放 device terminal resource。 | 要求可录制的 A 与可选 fixed-linear M；`action.allocate_terminal()` 提供显式 runtime packet；每个 compiled Graph instance 持有一个由 completion fence 保护的 workspace lane。 |
| `action.statistics()` / `plan.graph_action_statistics()` | 把外层 Graph submission、已观察 ticket completion 与显式 terminal snapshot 归属到单个 action 或 plan 创建的全部 action。 | 不增加 device dispatch，也不隐式读回 terminal。只有 `terminal.snapshot()` 物化 packet 时才累计 iteration；nested packet 描述其最后一次 action invocation。 |
| `plan.submit(rhs, initial_guess=None, out=None, pacer=None, lane=None, on_saturation="wait", telemetry=False, workspace_lane=None)` | 提交一次完整 solve 并返回 `SolvePlanSubmission`；GPU 接受与 `Graph.submit()` 相同的 `False`/`"summary"`/`"timestamps"`，`True` 兼容 timestamps。 | CUDA/Vulkan 要求 recordable f32 CG/PCG device-convergent plan，复用一个缓存 Graph/ticket，并只在 `result()` 物化 terminal；CPU 同步执行精确 native `solve()`，返回无 Graph telemetry 的 completed lane-0 submission。 |
| `plan.prepare_telemetry(mode, with_initial_guess=False)` | 构建并预热所选 cached GPU submission variant，不提交 solve，也不分配 caller output/terminal state。 | 仅 CUDA/Vulkan device-convergent plan；无 initial 与显式 initial 是独立 variant。 |
| `plan.submission_statistics()` | 查询缓存 submission variant、lane、bytes、调用、失败、telemetry request 与 terminal materialization。 | 无 initial 与显式 initial variant 是独立 Graph，因此有独立 lane pool。 |
| `plan.solve(rhs, initial_guess=None, out=None)` | 返回 immutable `SolveResult`，包含 solution、真实 residual terminal state 与结构化 `breakdown_reason`。 | 一维 scalar ndarray 或受支持 dense field/view。满足资格的 recordable Graph Krylov 在 preamble/epilogue 直接绑定 compact/连续 Field operand，不产生独立 pack/unpack submission；其它 Field layout 使用可复用的 device pack/gather 与 unpack/scatter。迭代内部不转换；禁止 RHS/output alias。 |
| `plan.execution_capabilities()` | 返回 backend/provider 执行策略矩阵、选定的默认 policy、自动 replay primitive 与结构化 unsupported reason。 | CUDA stored f32 CSR/BSR CG/PCG 默认自动升级 `bounded_convergent`。CUDA compiled-kernel f32 CG/PCG 与 compiled-Graph CG 把 `device_convergent` 报告为 `explicit_only`；recordable compiled-Graph PCG 自动选中。Vulkan recordable compiled-kernel CG/PCG 与 compiled-Graph PCG 自动选中，compiled-Graph CG 保持 explicit-only。直接请求不可用时失败且不做 fallback。 |
| `ti.linalg.BatchedSolvePlan(operator, batch_size, independent_systems=True, ..., active_system_compaction=False)` | 在连续扁平分区上构造同构、相互独立的 f32 CG/PCG plan。 | CPU/CUDA/Vulkan；逐系统 tolerance、status 与 iteration count。recordable A/M 可显式选择 `device_convergent`；默认仍为 host-check 执行。active compaction 是显式 CUDA device-convergent recurrence-only 能力，不压缩 A/M provider apply。 |
| `batch_plan.solve(rhs_flat, initial_guess=None, out=None)` | 返回扁平 solution 与逐系统 immutable `BatchedSolveResult` tuple。 | 只表示 independent direct-sum system；不是 multi-RHS 或 block Krylov。 |
| `batch_plan.submit(rhs_flat, initial_guess=None, out=None, pacer=None, lane=None, on_saturation='wait', telemetry=False)` | 提交一次 solve 并返回 `SolveSubmission`；GPU device-convergent 提交接受 `False`、`"summary"`、`"timestamps"` 或兼容 `True`。 | CUDA/Vulkan 的 `fixed_budget_masked` 或满足 recordable A/M 资格的 `device_convergent`；一个 plan-owned slot；可加入共享 `SubmissionPacer`；精确 generation 与 array 保留到 completion。device-convergent 使用一个 Graph ticket，并在 terminal materialization 时公开精确 stop counter。 |
| `batch_plan.prepare_telemetry(mode)` | 为 cached batched Graph replay 物化并预热 telemetry，不执行 solve。 | 仅 CUDA/Vulkan `execution_policy="device_convergent"`；fixed-budget host-orchestrated submission 没有 Graph telemetry arena。 |
| `SolveSubmission.done()` / `.wait()` / `.result()` / `.telemetry()` / `.workspace_lane` | 观察 completion，物化一次 packed terminal state，并返回结果或 opt-in telemetry。 | `done()` 不释放 slot；`wait()`/`result()` 抛出 backend error 并释放 slot；未请求时 `telemetry()` 返回 `None`，且不会推测缺失的 device counter。 |
| `batch_plan.clone_workspace()` | 创建具有独立 Krylov state 的等价 plan。 | 并发 submission 必须使用；每个 clone 拥有另一套完整 workspace，应在构造 pool 前检查 `clone_workspace_payload_bytes`。 |
| `batch_plan.workspace_pool(lanes, workspace_saturation='wait')` | 创建惰性 round-robin 的独立 workspace/Graph lane。 | 每个已物化 lane 拥有完整 payload 与 Graph instance；submit 可固定 `workspace_lane`，饱和时明确等待或失败。pool statistics 报告 materialized/capacity bytes，不承诺物理 GPU 重叠。 |
| `operator.statistics()` / `plan.statistics()` | 返回 provider/plan execution 与 workspace 诊断。 | 单系统 GPU plan 在可用时报告 A/M、dot product、vector update work、logical/executed/masked iteration、workspace bytes、action counter、preconditioning side 与 chunk activity。recordable Graph Krylov 还报告两级 reduction 策略、block size、每线程 item 数、partial 数量、fixed scratch bytes 与 encoded window size；batch schema v5 区分 host-check recurrence replay 与完整 solve 的 `device_convergent_replay`，报告 terminal packet/compaction resource 和精确 logical stop counter；backend 无法公开的 encoded/masked count 不做推测。diagnostic snapshot 不属于数值结果。 |

迭代收敛条件为
`||b - A x||_2 <= max(atol, rtol * ||b||_2)`。Taichi 不会自动推断
symmetry 或 positive definiteness；不支持的 format/backend 会明确失败，不做 host
fallback。

对 batch size `B`、每个系统大小 `N` 的 f32 plan，单个 host-check CG workspace 的逻辑
ndarray payload 为 `12 * B * N + 92 * B + 24` 字节，PCG 为
`16 * B * N + 92 * B + 24` 字节；device-convergent 增加 12 字节，CUDA active-system
compaction 再增加 `4 * B + 8`。每个 clone 或已物化 pool lane 都增加对应 payload。这些
数字已包含 packed terminal packet，但不包含 allocator 对齐/保留、后端
driver 对象、RHS/output/initial guess 以及 operator/preconditioner 资源；这些排除项也由
`statistics()["resources"]` 报告。

只有完整 compressed index pattern 相同，`SparseSolver.analyze_pattern(A)`
才能跨 `factorize(B)` 复用。factorization 后更新 values 会使分解 stale，
必须重新执行 `factorize()`。pattern、matrix、ndarray 和 solver 都属于
Program generation，执行 `ti.reset()` 后全部失效。

### 可变拓扑的块稀疏矩阵向量乘

CPU、CUDA、Vulkan 的 `ti.linalg.device_bsr_matvec` 和 `device_bsr_transpose_matvec`
读取相同的块行指针、列号和矩阵数组，分别计算 Ax 和 Aᵀx。`GraphBuilder` 的同名方法参数相同。
例如，用 [2×3 块示例](../../python/taichi_forge/examples/graph/device_bsr_matvec.py) 的数组计算 AᵀAx。

```python
import taichi_forge as ti
from taichi_forge.examples.graph.device_bsr_matvec import buffers, load_frame

ti.init(arch=ti.cpu, enable_fallback=False)
a, extent = buffers()
load_frame(a, "base")
extent.set(5)
matrix = (a["rows"], a["cols"], a["blocks"])
ti.linalg.device_bsr_matvec(*matrix, a["x"], a["y"], a["forward"], extent=extent)
ti.linalg.device_bsr_transpose_matvec(
    *matrix, a["y"], a["z"], a["normal"], extent=extent, upstream_status=a["forward"]
)
ti.sync()
assert a["normal"][0] == 0
print(a["z"].to_numpy())
```

* 正向乘法接受关键字 `alpha` 和 `beta`，计算 `out = alpha * (A x) + beta * out`。
  默认值为 1 和 0。系数为零或舍入到矩阵精度后为有限正规数。`beta=0` 时忽略旧输出，
  即使 `alpha=0` 仍检查参与乘法的输入和中间值。
* `ti.linalg.device_bsr_residual(*matrix, x, rhs, out, status, extent=extent)` 直接写入 `rhs - A x`。
  只读的 `rhs` 和 `out` 规格相同且存储独立。空行的乘积为零，残差等于该行的右端项。
  两个正向接口均可用 `GraphBuilder` 的同名方法录制并导出。图固定系数，数组内容和有效块数可以变化。
* 每个 p×q 块占 `values` 中一条矩阵记录。M 个块行、N 个块列时，正向从 N 条 q 维向量得到 M 条 p 维向量，
  转置方向交换输入输出规格。三个数组同为 f32 或同为 f64。Vulkan 的 f64 需要 shaderFloat64 和 shaderInt64。
* 行指针为 M+1 个 i32，从零开始、非递减，以当前有效块数结束。列号为零基 i32，允许空行、无序列和重复列。
  `column_indices` 和 `values` 的长度等于 `extent` 的正容量。设备上按块发布有效长度。
  每行乘积从零开始，按存储顺序加入各块的贡献。块内先按输入分量递增次序完成每个点积。尾部与未引用的输入向量不参与运算。
* 查看长度为 1 的 i32 `status`。0 表示成功。非零 `upstream_status` 优先返回 5，
  然后依次检查长度或溢出标志 (1)、行界 (2)、列号 (3)，最后检查参与运算的非有限值及乘加溢出 (4)。
  失败清零整个输出。有效块数为零且行指针全零时按空行处理。恢复合法数据即可再次执行。
* 一次调用内使用互不重叠、程序持有的紧凑一维数组。含元素分量的每个缓冲区须在有符号 32 位字节范围内。
  保持绑定和输入有效直至执行完成，重置后重新绑定。不支持自动微分。固定拓扑的 `SparsePattern.bsr` 用法不变。

运行 `python -m taichi_forge.examples.graph.device_bsr_matvec --arch cuda --archive blocks.tcm`，
可在一张图内发布长度、改变连接并检查两侧内积。用仅安装匹配 Runtime 的独立环境执行
[重放脚本](../../tests/python/aot/solvers/aot_device_bsr_matvec_probe.py)，参数为 `cuda blocks.tcm`。
改用 cpu 或 vulkan 时请按端重新导出，使用 `source_bindings` 为全部保留数组及长度状态命名。

### 动态稀疏行的正向与转置乘法

CPU、CUDA 和 Vulkan 上用 `ti.linalg.device_csr_matvec` 计算 Jv，
用 `ti.linalg.device_csr_transpose_matvec` 计算 Jᵀλ。
`ti.graph.GraphBuilder` 提供同名的基本乘法，每次调用或重放读取设备上的当前内容。

正向乘法依据后端、行数和容量选择调度，无需把有效长度读回宿主。
较大的矩阵可并行检查行偏移和有效列号。全部检查通过后再按行计算，每行仍按存储顺序累加。
同一调度可复用并行内核，首次切换调度时可能需要额外编译。

以下扩展用于普通调用。正向 `device_csr_matvec` 还接受 `alpha=1.0, beta=0.0`，
计算 `out = alpha * (J @ x) + beta * out`。系数须为零或可舍入到输入类型的有限正规数。
beta 为零时不读旧输出。alpha 为零仍检查乘积。`device_csr_residual(*csr, x, rhs, out, status, extent=nnz)`
直接计算 `rhs - J @ x`，保留独立的 rhs，不写中间乘积数组。

`csr` 为行偏移、列号和值。以下普通入口使用相同的状态码和可选 `upstream_status`，
输出与输入分离，失败时全输出清零。变换后的值复用原行偏移和列号，非活动尾部清零。
这三种变换在调用时读取矩阵尺寸。同一数据类型、参数组合与执行方式下，
更换行数、列数或存储容量可以复用已编译的内核。

- `device_csr_diagonal(*csr, out, status, extent=nnz)` 提取方阵对角。缺项为零，重复项按存储顺序相加。
- `device_csr_add_diagonal(*csr, delta, out, status, extent=nnz)` 将每行增量加到第一个对角槽。
  非零增量缺少对应槽时返回 6，不插入新列。
- `device_csr_scale(*csr, out, status, extent=nnz, row_scale=u, column_scale=v)` 先乘行系数，再乘列系数。
  至少传一侧。列数默认取列系数长度，只有行系数时默认方阵，矩形需传 `cols`。

拓扑固定、行内列号有序且唯一时仍可用 `SparsePattern.csr`。

```python
import numpy as np
import taichi_forge as ti

ti.init(arch=ti.cpu, enable_fallback=False)
def put(data, dtype):
    buf = ti.ndarray(dtype, len(data))
    buf.from_numpy(np.array(data, np.int32 if dtype == ti.i32 else np.float32))
    return buf

offsets = put([0, 2, 2, 5], ti.i32)
columns = put([2, 0, 3, 1, 2], ti.i32)
values = put([1, -1, 1, 1, -2], ti.f32)
v = put([1, 2, 4, 8], ti.f32)
nnz = ti.DeviceExtent(5).set(5)
y, z = ti.ndarray(ti.f32, 3), ti.ndarray(ti.f32, 4)
sy, sz = ti.ndarray(ti.i32, 1), ti.ndarray(ti.i32, 1)
ti.linalg.device_csr_matvec(offsets, columns, values, v, y, sy, extent=nnz)
ti.linalg.device_csr_transpose_matvec(
    offsets, columns, values, y, z, sz, extent=nnz, upstream_status=sy,
)
ti.sync()
assert sz[0] == 0
print(y.to_numpy(), z.to_numpy())
```

结果为 y = [3, 0, 2]、z = [−3, 2, −1, 2]。转置入口也能直接读取独立的行向量 λ，
独立调用可省略 `upstream_status`。若先用 `device_segmented_coalesce` 合并贡献，
可将新边界、唯一 ID、和及输出长度直接用作 offsets、columns、values 和 nnz。
这里的 ID 必须是合法列号。

* 所有数组含长度状态均为互不重叠的一维标量 ndarray。行数 R、列数 C、条目容量 N
  固定且为正。正向读 C 个元素、写 R 个元素，转置读 R 个元素、写 C 个元素。
  向量和系数统一使用 f32 或 f64，列号为 i32。列号和系数长度均为 N，仅读有效前缀。
* 行边界含终点，共 R+1 个 i32，从零开始，单调不降，终点等于设备有效数。
  相邻边界相等表示空行。有效列号必须在 [0, C) 内，系数为零也不能越界。
  列无需排序，行内重复和跨行共享都逐项贡献。每次覆盖全部输出，空行或未访问列写零。
* 单个设备写入者按行序和行内存储顺序以数组精度累加，先合并重复项可能改变舍入。
  考虑设备乘加融合及次正规数处理差异。f32 小样本测试采用绝对容差 1e-6、相对容差 1e-5，
  实际应用按输入尺度选取。工作量随行列数和有效条目数线性增长，适合小规模。
  无需稠密化、存储转置或额外工作区。
* 检查长度为 1 的 i32 状态。0 成功，含合法空矩阵。失败清零全部输出。
  1 表示长度非法或上游长度溢出，2 边界错误，3 列号越界，
  4 有效系数、引用的向量元素、乘积或中间和非有限。
  可选的上游状态非零时优先返回 5。串联时传入前一步状态，用户更新须检查成功。
* AOT 导出时用 `source_bindings` 为全部保留数组和长度状态命名。
  缓冲区保活到执行结束，主机读取或复用前等待。运行时重置后绑定失效。不支持自动微分。

运行 `python -m taichi_forge.examples.graph.device_csr_matvec --arch cpu --archive products.tcm`
查看合并、两次乘法、内积和条件写回的七帧示例。可选 `cuda` 或 `vulkan`，
将归档选项换为 `--eager` 可走普通调用。

### 稀疏网格的物理梯度

给 `ti.geometry.device_grid_interpolation` 或 GraphBuilder 同名方法传入
`gradient_spacing`，同时生成值与空间导数。省略时沿用下节仅求值的布局。
[示例](../../python/taichi_forge/examples/graph/sparse_grid_gradient.py)
可用 `python -m taichi_forge.examples.graph.sparse_grid_gradient --arch cpu`
运行。加 `--eager` 直接调用，或加 `--archive grid.tcm` 导出线性计划。

```python
builder.device_grid_interpolation(
    cells, fractions, nodes, offsets, columns, weights, status, workspace,
    point_extent=points, node_extent=active_nodes, extent=edges,
    gradient_spacing=spacing, basis="linear", upstream_status=prior,
)
```

间距使用独立的 (D,) f32 数组，按空间列顺序给出各轴的有限正正规数，
可在两次提交间改值。点容量 N 对应 R = N(D+1) 行，需 R+1 个偏移。
点 i 的第 i(D+1) 行为值 J，接下来 D 行为梯度 G，轴序为 x、y、z，
导数系数的单位为物理长度的倒数。逐行按支撑顺序仅存非零项，
按组和完整坐标共享节点。每轴宽度 S 为 2 或 3，NSᴰ 个节点和 RSᴰ 个条目
足以容纳完整支撑。节点共享或存在零项时，实际所需容量可以更小。

对第 d 轴只求该轴基函数的导数，再除以 spacing[d]，其余轴保留值因子。
线性两项导数为 −1、+1，整数处取正向单侧导数。二次样条沿用下节中心约定，
从左至右的导数为 t−0.5、−2t、t+0.5。解析零按行独立省略。
**每个发布节点都需要有定义的场值**，包括仅参与导数的节点。
这是给定节点场的空间导数，未对离散拓扑求导。

用 `device_csr_matmul` 将 (V,K) 节点场映射为 (R,K) 采样。
求 Gᵀb 时把 (R,K) 载荷中的值行置零，导数行填 b，原表设
`transpose=True`。示例取 b = −体积 × 通量，得到散度弱形式的内部项，
同时处理原点附近的仿射场、常量场和末轴平面指示场。
符号、体积因子和边界项由调用方决定。

下节的保护也适用于有符号导数。间距无效或为次正规数时返回 6，
合法空前缀也检查间距。导数乘积单独处理二进制指数。必要非零系数超出
f32 正规数范围或必要邻点越出 i32 时整表返回 2。浮点运算仍有舍入，
大场值相消时应留意误差。独立端口跨算子也须使用互不重叠的存储。

### 稀疏网格插值

普通调用使用 `ti.geometry.device_grid_interpolation`，图中使用 GraphBuilder 同名方法。
[示例](../../python/taichi_forge/examples/graph/sparse_grid_transfer.py)用同一张表 J，
先用 Jᵀ 散射点质量和动量，再用 J 采回节点速度和独立场。
运行 `python -m taichi_forge.examples.graph.sparse_grid_transfer --arch cpu`，
加 `--eager` 直接调用，或加 `--archive grid.tcm` 导出 linear 计划。
两次提交之间可改写输入和设备上的点数。

```python
builder.device_grid_interpolation(
    cells, fractions, nodes, offsets, columns, weights, status, workspace,
    point_extent=points, node_extent=active_nodes, extent=edges,
    basis="quadratic", upstream_status=prior,
)
```

| 参数 | 紧密标量数组与设备计数 |
| --- | --- |
| cells, fractions | i32 (N,D+1) 存组号及下格点，f32 (N,D) 存格内分数。D 取 2 或 3 |
| point_extent, node_extent, extent | 容量 N、V、C 的 DeviceExtent。读入活动点数，发布唯一节点数和条目数 |
| nodes | i32 (V,D+1) 存组号和整数节点坐标 |
| offsets, columns, weights | i32 (N+1,)、i32 (C,)、f32 (C,)。第 i 行范围为 [offsets[i], offsets[i+1]) |
| workspace | i32 (3V,) 存查找目录 |
| status, 可选 upstream_status | 独立的 i32 (1,) 数组 |

容量为正，每个数组最多 2³¹−1 字节。整次提交中独立端口使用互不重叠的存储，
保持存活至执行结束，期间避免外部写入。在 CPU、CUDA、Vulkan 上验证时使用 f32
并关闭 fast math。无需 64 位坐标转换或世界坐标量化。

各轴分数 f 属于 [0,1)。默认 `linear` 在偏移 0、1 处的权重为 1−f、f。
`quadratic` 在 f 小于 0.5 时取 h = 0，其余取 h = 1。令 t = f−h，
以整数节点为中心的二次 B 样条在 h−1、h、h+1 处的权重分别是
(0.5−t)²/2、0.75−t²、(0.5+t)²/2。各轴取张量积，第一轴变化最快，
跳过数学上为零的项。按点的输入顺序遍历，同组完整键首次出现时从 0 起编号，
重排后按键比较。每行至多 2ᴰ 或 3ᴰ 项。保留全部正权重，无截断和再归一化。
单位分解和一阶矩受 f32 舍入影响，建议相对下格点计算一阶矩。
下游乘积与累加也须在各自可表示的范围内。

状态 0 含空集成功。非法分数或次正规分数返回 1。必要节点越出 i32，
或正权重算成零、次正规数或非有限值返回 2。节点或条目容量不足返回 3，
点计数或标志无效返回 4，上游非零优先返回 5。失败时两个输出计数均为 [0,1]。
失活行为空，未用键和权重为零，未用列号为 −1。两次矩阵乘法都需串接状态。
仅在节点质量为正时计算速度。守恒针对总质量和总动量，点速度往返后可以改变。

### 稀疏格点的整数偏移查找

普通调用用 `ti.geometry.device_grid_lookup`。GraphBuilder 接受相同参数。
[双向传值示例](../../python/taichi_forge/examples/graph/grid_lookup.py) 直接使用
`device_group_rows` 生成的唯一源键和组计数。两个表分别更新内容及活动前缀，可复用同一绑定。

```python
builder.device_grid_lookup(
    sources, queries, shifts, offsets, columns, slots, status, workspace,
    source_extent=occupied, query_extent=active_queries, extent=edges,
    upstream_status=prior,
)
```

对每个活动查询行 i，依次取偏移行 k，只把它加到空间坐标，保留组号。
完整键若在活动源表中，则写入当前源表行号和 k，两者均从零开始。
查询可重复，重复偏移各自保留。使用全零偏移即可查原格。
数学和超出 i32 或同组无匹配时跳过该槽。空行和失活行有相同的起止偏移。

| 绑定 | 紧凑 i32 标量 ndarray 或 DeviceExtent |
| --- | --- |
| sources、queries | (N,D+1)、(M,D+1)，首列为组号，余下为 2 或 3 列格坐标。活动源键须唯一 |
| shifts | (K,D)，按给定顺序使用全部 K 行 |
| source_extent、query_extent、extent | 容量 N、M、C，前两者只读，后者发布实际命中条目数 |
| offsets、columns、slots | (M+1,)、(C,)、(C,)。第 i 行占 [offsets[i],offsets[i+1]) |
| status、可选 upstream_status | 各 (1,)，分别为查找状态和上游状态 |
| workspace | (3N,)，源表哈希目录 |

固定正容量 N、M、K、C，单数组不超过 2³¹−1 字节。各独立槽分开分配，提交期间保持存活且不外改。
CPU、CUDA、Vulkan 的查找只用 32 位整数。键使用完整有符号范围，哈希命中后逐列比较，无浮点量化。

状态 0 发布 [命中数,0]。源键重复为 1，条目容量不足为 3，计数越界或带溢出标志为 4，
上游失败为 5。失败发布 [0,1] 并清零全部偏移。无效列号与槽号均填 −1。修复后可直接重放。
仅对命中条目按 `factors[slots[e]]` 赋权，再用同一张 CSR 和 edges 计算 JX 和独立载荷的 Jᵀy，
逐级传入状态。权重可随提交改变，无需预读计数。详见[代价与边界](../../benchmarks/geometry_radius.md#integer-offset-lookup)。

### 在 Graph 中重绑向量与矩阵数组

程序持有的连续紧凑 ndarray 可以直接保留向量或矩阵元素。以两粒子计算为例，v、mid、dst 是
一维 vec2 端口，C 是一维 mat2 端口，d 是已录入的两项 vec2 实数组。示例中两个 kernel
都只处理前两项。下列代码省略了独立的帧计数器。

```python
builder.dispatch(affine, v, C, d, mid)
builder.dispatch(consume, mid, dst)
for arg in (v, C, mid, dst):
    builder.require_shape(arg, minimum=(2,))
builder.require_disjoint(v, mid).require_disjoint(mid, dst).require_disjoint(d, mid)
graph = builder.compile()
module.add_execution_plan("particles", graph, source_bindings={"offsets": d})
```

`minimum` 和 `exact` 只约束外层索引。元素的标量类型、向量长度和矩阵行列顺序必须匹配。
独立 Runtime 用 `runtime.ndarray("f32", 5, element_shape=(2, 2))` 分配五项矩阵。
同样大小的 vec4 无法替代 mat2。紧凑 vec3<i32> 每项占 12 字节，按 4 字节标量对齐。
消费方用导出名 `offsets` 传入恰好两项的数组。mid 须与它分离。读完 v 才写 dst，两者可以共用。
重绑用 `bound.update(args)`，独立端用同一计划再次 `prepare`，保留原调用即可切回。

运行 `python -m taichi_forge.examples.graph.tensor_arrays --arch cuda --archive tensors.tcm`。
其中二维网格读取左上角 2×3 个向量。行宽从 3 改为 4 时，第二行从第 5 项开始。

### 在 Graph 中声明数组形状

在顶层 `GraphBuilder` 冻结前用 `require_shape` 指定普通派发所用 ndarray 符号参数的索引形状。
每次在 `exact` 和 `minimum` 中选一个。以下端口均为图中已使用的一维 ndarray Arg。

```python
builder.require_shape(x, minimum=(65,))
builder.require_shape(y, minimum=(65,))
builder.require_shape(state, exact=(4,))
graph = builder.compile()
```

x 可用 65 项，y 可用 80 项。state 只能有 4 项。二维下界 `minimum=(2, 3)` 接受 (2, 4)，
拒绝 (3, 2) 和 (1, 6)。按每个逻辑索引轴分别比较，元素类型和秩也必须匹配。使用非空元组或列表，
各轴为非负 i32 整数，字节跨度须能表示。多次声明的下界逐轴取最大值，精确形状必须满足全部要求。
未知端口、冲突要求和不支持的声明会失败。

使用程序持有的连续紧凑 ndarray。直接运行、绑定、更新及独立 Runtime 准备会在整图写前拒绝不合格的尺寸。
失败的更新保留原绑定。容量不改变工作量，也不保护未被 kernel 排除的尾部。例如计数上限 65 的图
在计数为零时也要求完整容量，清理派发仍可写整个 y。需要分离存储时另用 `require_disjoint`。
具名实数组和算子的原有要求仍生效。没有新声明的旧图保持原行为。

按后端用 `Module.add_execution_plan` 重导一次，配套 Runtime 可用同一份计划准备多组合格数组。
旧式 `add_graph` 无法承载声明。参见 `python -m taichi_forge.examples.graph.array_shape --arch cuda --archive shapes.tcm`。
其中反力汇总只写 18 项，换用 23 项输出后多出的 5 项保持原值。

### 逐对要求 Graph 数组存储分离

在顶层 `GraphBuilder` 上用 `require_disjoint(left, right)` 声明一对端口。端口可为普通派发中的
`ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, dtype, ndim=1)`，或传给派发和保留式 kernel 算子的
实际标量、向量或矩阵 ndarray。可以跨节点声明。以下代码接在同一图的求解与汇总派发之后，两个符号参数或实数组
分别指向反力与汇总结果。

```python
builder.require_disjoint(reaction, injections)
graph = builder.compile()
```

在 freeze 前声明。未记录的端口、同一端口与自身配对、不支持的参数会失败。重复与倒置声明等价。
仅约束指定的对和已有算子必需的对。A 和 B、B 和 C 分别互斥时，若读取 A 后才写 C，且没有其他
限制，A 和 C 仍可共享。读写顺序由调用者保证。无声明时保持原行为。

对连续紧凑数组检查实际存储范围，JIT 还支持程序所拥有的连续标量数组切片。绑定、更新或直接运行时
无法证明两端存储分离就拒绝整图。计划替换须保留声明。用 `Module.add_execution_plan` 导出，
将实数组列入 `source_bindings={公开名: 数组}`。Runtime 的 `plan.prepare` 按导出后的名字检查，
不需要消费方重写规则。按后端重导新计划，使用配套 Runtime。旧式 `add_graph` 不能表达该要求。
不包括任意外部视图、纹理和跨设备存储。

运行 `python -m taichi_forge.examples.graph.array_disjoint --arch cuda --archive pairs.tcm`。
`rotate` 展示重排和安全复用，`reactions` 把反力命名为 `support`，用独立 `injections` 汇总。
第一个和第三个槽的和分别约为 −5、−1，原反力保留。

### 设备端独立小图批量求解

`op` 可取 `ti.linalg` 或 GraphBuilder 实例。每槽一个标量右端。下两节的物理边界、无锚、
容差和实存势检查逐槽逐正权分量生效。图之间不共享连通性、载荷尺度、步数或失败清理。
`project=True` 对整批选用同一策略，只有浮动组减去本组平均载荷。

```python
op.device_laplacian_batch_solve(
    src, dst, weights, b, x, removed, residual, labels, forest, workspace, limit, status, info,
    counts=counts, upstream_status=prior, project=False, flux=flux, balance=balance,
    boundary=(fixed, prescribed, conductance, external, exchange, reaction),
)
```

所有参数数组均为当前 Runtime 的互不重叠的一维标量 ndarray，按槽连续排布。
S=len(limit)，N=len(b)/S，M=len(weights)/S，三者均须为正整数。每槽的布局如下。

| 数组 | 元素数 | 类型及语义 |
| --- | ---: | --- |
| counts | 2 | i32，活动顶点数 n、有效边数 m。只读各自前缀 |
| src、dst、weights、可选 flux | 各 M | 前两项为 i32 局部端点 [0,n)，其余为浮点 |
| b、x、removed、residual、可选 balance | 各 N | 浮点，分别为载荷、势、扣除量、残差、净边流出 |
| labels、forest | 各 N | i32，局部最小顶点号及私有工作区 |
| 可选 boundary 六项 | 各 N | fixed 为 i32，其余为浮点，含义见下节 |
| limit、status、可选 upstream_status | 各 1 | i32，步数上限、结果码、上游状态 |
| info | 2 | i32，尝试步数、首个不相容分量的局部标签（否则 −1） |

另备浮点 workspace，布局为十段各 S×N，段内按槽排列。两类工作区内容不作结果。
统一使用 f32 或原生 f64，Vulkan 双精度须同时具备 shaderFloat64 和 shaderInt64。
CPU、CUDA、Vulkan 均需关闭设备回退并选用支持的精度。所有完整数组及工作区的字节数分别不得超过
2³¹−1。先验整批类型、形状、资源寿命和别名，再派发。提交完成前保持输入与绑定稳定，禁止并用同一工作区。

(0,0) 停用并返回 7。其他槽先检查上游，非零返回 5，再检查 1≤n≤N、0≤m≤M，越界返回 4。
(n,0) 会解 n 个孤点。负步数和非法有效数据返回 2，数值失败为 3，浮动组不相容为 6，步数耗尽为 1。
只有 status[s]=0 才能使用该图结果。所有失败槽、停用槽和成功槽尾部的浮点结果清零，标签置 −1。
跨图汇总须以 (s,label) 为键，例如用 s×N+label 寻址。图内重复边各自计入，零权边和自环不传递通量。
计数、拓扑、边界和预算可原位变化。单图入口仍使用 DeviceExtent，CSR 批量的停用码仍为 6。

一个并行循环按槽分工，槽内串行。求解派发一次，成对传入 flux 和 balance 时再派发一次。
每个有效槽以按大小合并的森林分组，工作量上界 O((n+m)log(n+1)+(k+1)(n+m)+N)，k 为尝试步数。
可选通量再用 O(N+M)，无稠密矩阵。长尾迭代可能拖慢同批提交，不承诺吞吐。
示例 `python -m taichi_forge.examples.graph.device_laplacian_batch --arch cuda` 先在设备上产生计数，
再求解并按槽汇总反力。加 `--project` 改用直接计数与显式投影，`--eager` 走普通调用，
`--archive batch.tcm` 导出当前设备和策略的独立计划。新增计划请用本版重新导出并配对 Runtime。

### 设备端图拉普拉斯混合边界

`ti.linalg.device_laplacian_solve` 和 GraphBuilder 的同名方法接受可选关键字 `boundary`。
不传时沿用下节的无锚接口。仍按正权边每帧分组，零权和自环不传递通量。

```python
op.device_laplacian_solve(
    src, dst, weights, b, x, removed, residual, labels, forest, workspace, limit, status, info,
    extent=edges, upstream_status=produced, project=False, flux=flux, balance=balance,
    boundary=(fixed, prescribed, conductance, external, exchange, reaction),
)
```

元组内六个一维数组各有 N 个元素。前四项只读，后两项每帧覆盖。fixed 是 i32 的 0/1 掩码，
其余与 b 同为 f32 或原生 f64。即使某项边界未启用也传有限值。给定点直接取 x=g=prescribed。
非负系数 d=conductance 和外界势 u=external 产生向外流量 e=d(x−u)，写入 exchange。
d=0 关闭交换。不给小正权或小正系数设阈值。给定点的 reaction 为另需注入的
r=Lx+e−b，计入该点自己的载荷、交换和全部边，自由点 r 恒为零。
flux 和 balance 仍仅描述边通量及其净流出。可直接按 labels 对 reaction 作 device_scatter_sum。

含给定点或正 d 的分量保持绝对势和载荷，即使 project=True 也不做投影。
初始势在给定点取 g，自由点取零。仅自由点参加更新，方向向量在给定点为零，
算子为 L+diag(d)。孤立交换点满足 x=u+b/d，全给定组无需迭代。
没有上述两种约束的分量才使用下节的相容性检查、可选投影和零均值规则。
数值参考点仍为自由点。掩码、给定值、交换参数和有效边均可在原绑定上换帧。

令 t=b−removed。用写回的 x 检查规定值及所有自由行，residual 自由行写 t−Lx−e，
给定行写零。有约束组用自由行上 |t| 和初值绝对残差的最大值作尺度，浮动组用组内 max|t|。
每组另核 |Σ(t+r)−Σe|，尺度为 max(max|t|, max|r|, max|e|, |Σe|)。
两项各以 atol + rtol·尺度为界，使用存储精度按顶点顺序求和。
掩码非法、负系数或非有限输入报 2，算术或最终收支失败报 3。
只消费 status=0 的结果。失败也清空 exchange、reaction，原有状态码与清理规则不变。

边界数组和其余数组各自独立，不得别名，每个数组总字节数不超过 2³¹−1。
保持绑定存活和输入稳定到提交完成，重绑保持类型、形状及互斥约束。
沿用下节的工作区与派发次数。每步仅增加 O(N) 工作量，组收支复用迭代后的临时区。
三端支持要求同下节，Vulkan f64 需要 shaderFloat64 和 shaderInt64。

`python -m taichi_forge.examples.graph.device_laplacian_boundary --arch cuda` 演示设备选边、
求解、通量及分组反力。加 `--project` 演示直接输入和显式投影，`--eager` 用普通调用，
`--archive boundary.tcm` 导出当前模式。独立消费脚本为
`tests/python/aot/solvers/aot_device_laplacian_boundary_probe.py`。

### 设备端无锚图拉普拉斯求解

`ti.linalg.device_laplacian_solve` 和 GraphBuilder 同名方法求逐帧变化的非负加权无向图。
边容量 M、顶点数 N 固定且为正，`extent` 给出本帧有效边数 m。每条记录各计一次，
向两端累加 `q = w*(x[src]-x[dst])` 和 `-q`。反向和重复记录叠加。零权和自环不传递通量。
所有正的正规权重均连接端点。与结构 CSR 分组不同，显式零不能跨组传递载荷。允许零边。

```python
op = ti.linalg  # 记录时改用 GraphBuilder 实例
op.device_laplacian_solve(
    src, dst, weights, b, x, removed, residual, labels, forest, workspace, limit, status, info,
    extent=edges, project=False, upstream_status=produced, atol=0.0, rtol=1e-5,
    flux=flux, balance=balance,
)
```

全部使用互不重叠的一维标量 ndarray。i32 输入为 src[M]、dst[M]、limit[1]（非负步数）和可选
upstream_status[1]，另有 DeviceExtent(M) 的两项状态。i32 输出为 labels[N]、status[1]、info[2]，
另需 forest[N] 作临时区。其余统一为 f32 或原生 f64。输入 weights[M] 和 b[N]，
输出 x[N]、removed[N] 和 residual[N]，临时区 workspace[10N]。可选 flux[M]、balance[N]
须同时提供，第二个设备核只读取成功的势，写有向边通量和逐点净流出量，尾部清零。
每个数组的字节数不超过 2³¹−1（包括 10N 乘元素宽度）。绑定保留到完成，执行中不改输入，
并发提交使用独立写区。重绑时维持类型、形状、互斥和寿命。CPU、CUDA、Vulkan 同设备执行，
Vulkan f64 需要 shaderFloat64 和 shaderInt64。不可自动微分。

分量以最小顶点为标签。默认逐组要求 `abs(sum(b)) <= atol + rtol*max(abs(b))`。
`project=True` 才将各组算术均值写到组内每个顶点的 removed，否则全零。保持 b 不变。
目标 t=b−removed。孤点势为零，孤点载荷按同一规则处理。每组临时固定最小号点，
在正定主子矩阵上独立做无矩阵 CG，随后减去势的组均值。没有物理支承或额外正则项。
每步和初值都用已写回的 x 重算所有行 residual=t−Lx，含参考点。各组要求
`max(abs(residual)) <= atol + rtol*max(abs(t))` 且 `abs(mean(x)) <= 32*eps*max(abs(x))`。
原问题残差可用 residual+removed 还原到舍入精度。计算和有序求和使用存储精度，
大数相消可能掩盖同组的小失衡。绝对和相对容差均须为零或正的有限正规数。
建议关闭 fast_math。拒绝次正规输入，检测到的溢出、下溢、非法除法或非正曲率均按数值失败处理。

仅 status[0]=0 可消费。1 为用尽步数，2 为非法端点、负权、非有限输入或负步数，
3 为数值或零均值检查失败，4 为边计数越界或溢出，5 为上游失败，6 为载荷不相容。
info 为尝试步数和首个不相容的最小顶点号（其他情况 −1）。失败时 labels 全 −1，
x、removed、residual 和可选通量结果清零，修复后可复用原绑定。临时区内容无约定。
单工作项按大小合并并查集，最多 K 步的工作量为 O((N+m) log(N+1) + (K+1)(N+m))，
可选通量核再用 O(M+N)。无需逐轮宿主同步，适合小图。

运行 `python -m taichi_forge.examples.graph.device_laplacian_solve --arch vulkan`
可从设备 gather 连到求解和通量。加 `--project` 演示直接输入并投影，`--eager` 走普通调用，
`--archive laplacian.tcm` 导出当前模式。独立重放见
`tests/python/aot/solvers/aot_device_laplacian_solve_probe.py`。

### 设备端 CSR 无向连通分量

用 `ti.algorithms.device_csr_components` 或 GraphBuilder 同名方法在每帧重新分组。
输入为方形 CSR 的结构。每条边双向连通，列出一个方向即可。重复边、反向边和自环不影响分区。
只要位置存在就算边，包括显式零和重复项相消的位置。孤点单独成组。

下例中 op 为 ti.algorithms 或 GraphBuilder。可将 device_coo_to_csr 的行偏移、列号、
输出 extent 和装配状态直接作为 rows、cols、edges、assembled。

```python
op.device_csr_components(
    rows, cols, labels, ids, leaders, status, extent=edges,
    component_extent=groups, vertex_extent=vertices, upstream_status=assembled,
)
op.device_scatter_sum(
    (ones, loads), ids, (sizes, sums), totals, reduced,
    contribution_extent=vertices, target_extent=groups,
)
op.device_gather(
    (sizes, sums), ids, (counts, samples), result, gathered,
    source_extent=totals, index_extent=vertices,
)
```

* 使用互不重叠的一维 i32 数组和独立 DeviceExtent。N=vertices.capacity 固定且为正，
  顶点为 0 到 N−1。rows 有 N+1 项，首项 0，非降，末项为 edges 中的有效边数 M。
  cols 长度为 edges.capacity，仅前 M 项有效。边和组表的容量须为正。M=0 合法。
  每个数组至多 2³¹−1 字节。
* labels 与 ids 各 N 项。labels[i] 为同分量最小顶点，ids[i] 为该组紧凑编号。
  groups 发布分量数，leaders 长度等于 groups.capacity，按升序存放各组最小顶点，
  其余置 −1。成功时 labels[i] = leaders[ids[i]]，vertices 发布 N。每次提交均从头分组，
  紧凑编号不保证跨帧稳定。
* 输入只读，写 labels、ids、leaders、groups、vertices 和单项 status。所有绑定须存活到提交完成，
  外部在此期间不得改写。status 为 0 表示成功，1 边数非法或溢出，2 偏移非法，
  3 端点越界，4 组容量不足，5 可选上游状态非零。失败时三个输出数组全为 −1，
  两个输出 extent 都为 [0,1]，下游两步报错并清零。修复后可重用原绑定。
* ones 为 N 个 i32 的 1，loads 为 N 个 f32 或原生 f64。sizes、sums、totals 使用组容量，
  counts、samples、result 使用顶点容量。按顶点号递增以列类型相加，人数精确，
  实数须保持各部分和可表示，保留该精度的舍入误差。Vulkan 上此 f32 路径无需
  64 位能力，f64 需 shaderFloat64 和 shaderInt64。若另接其他生产者，还须满足其要求。
* 分组只用一个设备工作项，按大小合并集合，重用输出作森林与编号表。
  组容量 G 时工作量上界 O((N+M) log(N+1)+G)，无额外数组或宿主逐轮同步。
  [完整示例](../../python/taichi_forge/examples/graph/device_csr_components.py)
  在设备上将每个顶点取回的和除以人数。用
  `python -m taichi_forge.examples.graph.device_csr_components --arch cpu --archive components.tcm`
  导出，再用[独立 Runtime 脚本](../../tests/python/aot/algorithms/aot_device_csr_components_probe.py)
  重放，参数为 `cpu components.tcm`。

### 设备端多列整数键分组

普通调用用 `ti.algorithms.device_group_rows`，图中用同参数的 `GraphBuilder.device_group_rows`。
[占用体素示例](../../python/taichi_forge/examples/graph/voxel_pool.py) 在设备上发布活动点数、生成键、
按组汇总两列特征并用转置乘法把均值写回原行。已有整数键的调用者可直接从分组开始。

```python
builder.device_voxel_keys(
    positions, groups, sources, keys, encoded, workspace, extent=rows, radius=0.75,
)
builder.device_group_rows(
    keys, unique, offsets, members, inverse, grouped,
    extent=rows, group_extent=occupied, member_extent=entries, upstream_status=encoded,
)
```

`rows`、`occupied`、`entries` 分别为容量 N、G、C 的独立 DeviceExtent，输入计数只读。
固定正容量，逐次更新活动行数及内容即可。除坐标外均为紧凑 i32 标量 ndarray。

| 绑定 | 形状和语义 |
| --- | --- |
| keys、unique | (N,W)、(G,W)，W 为 3 或 4。按完整有符号整数行判等，按首次出现顺序编号，从 0 开始 |
| offsets、members | (G+1,)、(C,)。第 j 组的输入行号在 [offsets[j], offsets[j+1]) 内递增 |
| inverse | (N,)，每个活动输入行所属的组号 |
| encoded、grouped、可选 upstream_status | 各 (1,)，前两个分别为键生成与分组状态 |
| positions、groups、sources、workspace | 仅生成体素键时需要。f32 (N,D)、i32 (N,)、i32 (N,)、i32 (3N,)，D 为 2 或 3 |

`ti.geometry.device_voxel_keys` 与同名图方法生成 (组号, 格坐标…) 键，W=D+1。
半径范围 [2⁻³⁰,2³⁰]，先存成 f32，再向上取到二次幂作为格宽。按 f64 做除法并向下取整，
各格坐标绝对值须小于 2²⁹。活动坐标为有限正规 f32 或零，源 ID 在活动组内唯一。
CPU、CUDA、Vulkan 的整数分组仅用 32 位整数，体素键需要 f64，Vulkan AOT 为后者声明 `spirv_has_float64`。

成功时状态为 0，两个输出计数分别表示有效组数和成员数。失活行不参与，剩余唯一键填零，
剩余偏移重复成员数，成员和逆映射尾部填 −1。合法空输出两个 [0,0]。
键生成遇到非法坐标或重复身份返回 1 并清零全部键。组或成员不足返回 3，计数越界或带溢出标志返回 4，
上游失败返回 5。传入前一步状态后，分组遇到失败会清空全部结果，两个输出状态均为 [0,1]。
修复后直接重放。用 `member_extent` 和分组状态串联 CSR 乘法，勿用组数充当边数。

每个数组最多 2³¹−1 字节。各独立绑定应分开分配，包括不同节点的状态与临时输出。
算子只约束自身端口间的别名。等待提交完成后再读写或释放资源。
分组借用输出作目录，无需额外工作区。详见[代价和边界](../../benchmarks/geometry_radius.md#stable-integer-rows)。

### 设备端分组 k 近邻

普通调用用 `ti.geometry.device_knn`，图内用同参数的 `GraphBuilder.device_knn`。
[完整示例](../../python/taichi_forge/examples/graph/device_knn.py) 从设备发布的两组点数开始，
选邻后按 1/(1+d²) 赋权，复用同一张 CSR 计算 JX 和 Jᵀ(JX)。等待最后一次消费完成再读结果。

```python
builder.device_knn(
    positions, groups, sources, offsets, neighbors, squared_distances, status, workspace,
    extent=edges, k=2, source_extent=active_sources,
    query=(points, labels, ids), query_extent=active_queries, upstream_status=prior,
)
```

关键字中只有 `extent` 和 `k` 必填。固定正容量 N、M、C 分别表示源点、查询点、输出边的槽数，整数 k 满足 1 ≤ k < 2³⁰。
省略 `query` 时 M=N，两侧共用源活动前缀，去自身但保留重合异点。
独立双集允许跨集同 ID 和同坐标。每帧只从当前同组活动源点中选邻，允许移动、重排、换组和清空。

| 绑定 | 紧凑标量 ndarray 或 extent |
| --- | --- |
| positions、groups、sources | 坐标 f32 (N,D)，组和有符号源 ID 各 i32 (N,) |
| query | 可选三元组，布局同源点，行数为 M |
| source_extent、query_extent | 只读 DeviceExtent(N) 和 DeviceExtent(M)，省略某侧即使用该侧全部行。仅双集传 query_extent |
| offsets、neighbors、squared_distances | i32 (M+1,)、i32 (C,)、f64 (C,) |
| extent、status、upstream_status | 输出 DeviceExtent(C)、i32 (1,) 输出状态、可选 i32 (1,) 上游状态 |
| workspace | i32，长度 `ti.geometry.device_knn_workspace_size(N, D, query_capacity=M)` 为 3×max(N,M)。同集省略 query_capacity |

D 为 2 或 3。活动坐标为有限正规 f32 或零，两个集合分别要求组内 ID 唯一。
各数组不重叠，单个缓冲区最多 2³¹−1 字节。提交期间保持资源存活，外部不改写。
CPU、CUDA 和 Vulkan 要求 f64 与 i64。Vulkan AOT 须声明 `spirv_has_float64` 和 `spirv_has_int64`。

第 i 行占用 [offsets[i], offsets[i+1])，按计算得到的 f64 平方距离升序输出原源行号和平方距离。
没有半径截断。计算距离相等时按有符号源 ID 升序，包括第 k 位的并列。
跨后端对照建议设 `fast_math=False`。候选不足时只写实际数量，失活查询行为空。有效边数以外的槽位填 −1 和 +∞，不得用于寻址或赋权。

成功时状态为 0，边状态为 [边数, 0]，允许合法空表。输入非法为 1，边容量不足为 3，点数越界或溢出标志非零为 4，上游失败为 5。
失败时边状态为 [0, 1]，偏移全部归零，所有边槽恢复填充值。修复后可直接重放。详见[代价和精度](../../benchmarks/geometry_radius.md#moving-point-prefixes)。

### 设备端分组半径查邻

`ti.geometry.device_radius` 和 `GraphBuilder.device_radius` 均可传 `squared_distances`，使用独立的 f64 一维数组，
长度为邻居容量。每条边按原邻接顺序写入中心距平方。未用槽位及失败帧填正无穷。
容量合适时，计数阶段可在距离输出中暂存邻居编号，较长的行仍完整复查。
执行完成后才能读取距离。半径判定和排序保持不变。普通入口与 `GraphBuilder.device_radius` 的共用参数为
`(positions, groups, sources, offsets, neighbors, status, workspace, *, extent, radius, radii=None, closed=True, unordered=False, squared_distances=None)`。
导出执行计划时须绑定距离输出。输入保持不变时，多个算子可以复用同一批邻接行和距离。
每次执行都从当前数据重建非周期 CSR。计划固定点数 N > 0、维度 D 为 2 或 3、正边容量 C、截断半径与筛选选项。
使用互不重叠的紧凑标量 ndarray，单个数组字节数须在有符号 32 位范围内。执行期间保持资源存活，外部不得改写。

| 绑定 | 布局与含义 |
| --- | --- |
| positions | f32 (N,D)，坐标为有限正规数或零 |
| groups、sources | 各 i32 (N,)，有符号源 ID 在组内唯一，跨组可复用 |
| radii | 可选 f32 (N,)，在 [0, radius/2] 内的正规数或零 |
| workspace | i32，长度为 `ti.geometry.device_radius_workspace_size(N, D)`，即 (3+D)N |
| offsets、neighbors | i32 (N+1,) 和 (C,)，使用原输入行号 |
| extent、status | `ti.DeviceExtent(C)` 和 i32 (1,) |

f32 截断半径在 [2⁻³⁰, 2³⁰] 内。格宽 W 取不小于截断半径的最小二次幂，逐轴要求 |floor(x/W)| < 2²⁹。
默认同组、有向、闭界、去自身，重合异点仍可相邻。传入 radii 后改用两球当前半径之和。
`closed=False` 排除等距端点，`unordered=True` 只保留较小有符号源 ID 指向较大 ID 的边。
每行按邻格偏移 −1 至 +1 遍历，x 轴变化最快，同格按输入行号升序。
第 i 行只读 `neighbors[offsets[i]:offsets[i+1]]`。

CPU、CUDA、Vulkan 均要求 f64 和 i64。平方距离在阈值平方的 10⁻¹³ 相对临界带内时，改用 W/2²⁹ 格点上的整数平方比较。
此时若不同的坐标分量或阈值不在格点上，或两半径求和不精确，整次查询失败。
成功时状态为 0，extent 为 [边数, 0]，允许 [0, 0]。输入非法为 1，临界值无法判定为 2，容量不足为 3。
失败时 extent 为 [0, 1]，偏移全部归零。无效邻居槽统一置 −1。修复后可复用绑定。

```python
import taichi_forge as ti
from taichi_forge.examples.graph.device_radius import buffers, build_graph

ti.init(arch=ti.cpu, enable_fallback=False, fast_math=False)
a, extent = buffers()
a["weights"].fill(1)
graph = build_graph(a, extent)
bound = graph.bind({})
```

每帧更新坐标、组、源 ID、半径和两列特征后，执行 `graph.submit(bound).wait()`。
[示例](../../python/taichi_forge/examples/graph/device_radius.py) 将同一 extent 和上游状态直接交给
`device_csr_matmul`。先查 `a["consumer"][0]` 再读 `a["sums"]`，上游失败时消费状态为 5，两列清零。
最后一次等待结束后关闭图。AOT 用 `source_bindings=a`，其中 `state` 对应 `extent.state`。
Vulkan 导出须声明 `spirv_has_float64` 和 `spirv_has_int64`。建表和前缀在设备端串行执行，
密集或哈希冲突时工作量最坏为 O(N²)，详见[空间索引开销](../../benchmarks/geometry_radius.md#rebuild-and-consume-on-device)。

#### 活动前缀和矩形邻接

可选关键字 `source_extent`、`query`、`query_extent`、`query_radii` 和 `upstream_status` 均默认为 `None`。
同集查邻时只需传 `source_extent=ti.DeviceExtent(N)`，即可将两侧限制在同一活动前缀。
存储布局、去自身和唯一对规则不变。

独立查询集的容量为 M > 0，源容量为 N。通过 `query` 元组传入查询坐标 f32 (M,D)、组和源 ID 各 i32 (M,)。
两个集合分别检查活动点的组内 ID 唯一性。跨集允许相同 ID 和相同坐标，同组且满足距离条件的源点都计入该查询行。
此模式禁止 `unordered=True`。球半径求和时同时传 `radii` (N,) 和 `query_radii` (M,)，沿用上述截断、端点、格点和行内顺序规则。

```python
builder.device_radius(
    positions, groups, sources, offsets, columns, status, workspace,
    extent=edges, radius=0.5, source_extent=active_sources,
    query=(points, labels, ids), query_extent=active_queries, upstream_status=prior,
)
csr = offsets, columns, weights
builder.device_csr_matmul(*csr, x, y, forward, extent=edges, upstream_status=status)
builder.device_csr_matmul(*csr, y, z, adjoint, extent=edges, transpose=True, upstream_status=forward)
```

两个输入 extent 相互独立、只读，容量分别为 N 和 M。省略某侧的 extent 就使用该侧全部槽位。
查邻前在设备端发布有效数，两侧都允许为零。查邻忽略失活尾部。
工作区长度用 `device_radius_workspace_size(N, D, query_capacity=M)`，即 3×max(N,M) + D×(N+M) 个 i32。
输出偏移共 M+1 项，失活查询行为空，列号是活动源点的原行号。
另用容量 C 的输出边 extent、C 个单位权重、(N,2) 的 x 和 z、(M,2) 的 y，各状态分别使用 i32 (1,)。
无贡献的输出行清零。

点数越界或溢出标志非零时查邻状态为 4。`upstream_status[0]` 非零优先返回 5。
两者均在访问点之前拒绝并按上述规则清空邻接，两次乘法随之返回 5 且清零。
所有缓冲区保持独立，等待完成后检查末级状态。[完整示例](../../python/taichi_forge/examples/graph/device_radius_transfer.py)
在设备端发布两组数量，同一张表连续计算 JX 和 Jᵀ(JX)，导出时把三个 extent 的状态数组都纳入绑定。

### 动态 CSR 线性组合与给定值消元

普通调用用 `ti.linalg`，GraphBuilder 有同名方法。以下两步也可独立使用。
每张表是 (行偏移, 列号, 值) 三元组，各自使用一个 DeviceExtent。

```python
builder.device_csr_combine(
    A, B, coefficients, C, combined, left_extent=sa, right_extent=sb,
    extent=sc, cols=n, left_status=prior_a, right_status=prior_b,
)
builder.device_csr_eliminate(
    C, rhs, fixed, prescribed, E, corrected, eliminated,
    source_extent=sc, extent=se, upstream_status=combined,
)
```

组合适用于同形矩形表，列数为 n。设备数组 `coefficients` 长度为 2，
每次提交时读取 α 和 β，得到 C = αA + βB。各行先按 A 的存储顺序、
再按 B 的存储顺序逐项缩放并累加。输出容量按坐标并集计算。
未排序、重复列、显式零、空行与空表均可用。零系数和抵消零不删除结构。
两个系数和两表的有效值都须合法，即使系数为零。

消元单独接受方阵，阶数由行偏移长度减一得到。掩码 `fixed` 的 1 表示固定，
0 表示自由。掩码、给定值、原右端和新右端都与阶数等长。令 P 投影到自由分量，
g 在固定处取 `prescribed`，其余为零。新矩阵 E = PCP + (I − P)，
新右端为 P(rhs − Cg) + g。固定行各占一个单位对角，即使原来缺该项。
自由行只保留自由列的不同结构位置，固定列贡献按原存储顺序逐项从右端减去。
无约束时得到合并重复项后的原矩阵和原右端。全约束时得到单位阵和给定值。
检查整个有效矩阵，但不使用固定行的原右端或自由位置的给定值。
输入不变，原方程中自由行的残差衡量求解误差，固定行的 Cx − rhs 是反力。
消元保持对称性，调用方应确认求解器要求的正定性。

两步均逐行严格递增输出列号，保留结构零。重排可能改变舍入。
存储、精度、上游状态、独立端口和在途寿命沿用下节稀疏乘积的约定。
同精度 f32 或 f64，Vulkan f64 要求 Float64 和 Int64。索引、掩码和状态为 i32。
单数组不超过 2³¹−1 字节。有效前缀以外的输入不读取。状态 0 为成功，
1 至 6 依次为计数、偏移、列号、数值、上游、容量失败，7 为非法掩码。
非有限、次正规和非零运算结果丢失成零都按数值失败处理。
失败清空输出，偏移和值置零，列号置 −1，计数为 [0,1]，消元还将新右端清零。
成功空表的计数为 [0,0]。向下游同时传递计数与状态。

两步均直接在输出行内有序插入，无额外工作区。长行逆序插入可能产生二次移动成本。
[示例](../../python/taichi_forge/examples/graph/sparse_system.py)将加权装配、组合、消元与 CG 接成一次提交。
运行 `python -m taichi_forge.examples.graph.sparse_system --arch cpu`，
可加 `--eager` 普通调用或 `--archive system.tcm` 导出。

### 两张动态 CSR 的稀疏乘积

用 `ti.linalg.device_csr_product` 或 GraphBuilder 同名方法。三元组依次为
行偏移、列号和值。列数按**转置前的存储形状**填写，行数由偏移长度减一得到。
设 `transpose_left=True` 计算 AᵀB，设 `transpose_right=True` 计算 ABᵀ。
转置后内维必须一致。

```python
builder.device_csr_product(
    (ar, aj, av), (br, bj, bv), (cr, cj, cv), status,
    left_extent=sa, right_extent=sb, extent=sc, left_cols=k, right_cols=n,
    left_status=prior_a, right_status=prior_b,
)
```

同一张表参与两侧运算时，用 `device_csr_gram((ar, aj, av), diagonal,
(cr, cj, cv), status, source_extent=sa, extent=sc, cols=k, upstream_status=prior_a)`
将源表只绑定一次，得到 Aᵀ diag(diagonal) A。每个源行一个权重，空行不使用该权重。
一般乘积的两个输入必须分开。整次提交的独立数组、状态和计数互不重叠，
执行结束前保持存活且不外改。

使用紧密一维标量数组。索引和单元素状态为 i32，所有值和对角权统一用 f32 或 f64。
Vulkan 上 f64 需要 Float64 和 Int64，f32 路径只用 32 位算术。
各矩阵维度与 DeviceExtent 容量固定且为正，单数组最多 2³¹−1 字节。
每张表的偏移长度为行数加一，列号和值长度均为容量。
两次提交之间可更新数组内容和输入计数。每个计数状态为有效条目数及溢出标志。
两路上游状态都可省略。

允许空行、乱序、重复列和显式零。输出每行列号严格递增，按不同结构位置占位，
即使对角权为零或所有贡献抵消也保留该位置。每个输出行内，依次按左表存储顺序、
匹配的右表存储顺序累加，使用所选精度。加权装配先乘两项再乘权重，
含零因子的路径直接记零。重排可能改变浮点舍入。

| 状态 | 含义 |
| --- | --- |
| 0 | 成功，含合法空表 |
| 1 / 2 / 3 | 计数或标志无效 / 行偏移错误 / 列号越界 |
| 4 | 有效操作数或中间值非有限、次正规，或应为非零的积或和丢失成零 |
| 5 | 任一路上游失败，优先检查 |
| 6 | 输出容量不足 |

失败时偏移清零、列号全 −1、值清零，输出计数为 [0,1]。
成功时未用列号和值也分别填 −1 和零。下游同时接收输出计数和状态。
设备单写者直接在输出行内有序累加，无额外工作区或路径清单。
转置需要重扫前缀，插入可能移动整行。适合需要显式装配的有界场景。
正规矩阵可能增加填充并恶化条件数。

运行[示例](../../python/taichi_forge/examples/graph/sparse_product.py)
`python -m taichi_forge.examples.graph.sparse_product --arch cpu`。
加 `--eager` 直接调用，或加 `--archive product.tcm` 导出。
示例对两种权重都计算矩阵作用，只在加入锚点后对已知正定的系统请求 CG。
正定性由调用方保证。

### 可变 CSR 的多列正向与转置乘法

`ti.linalg.device_csr_matmul` 计算 Y = JX，设置 `transpose=True` 则计算 JᵀX。
矩形 J 有 M 行 N 列，稠密输入和输出分别用 (N,K) 与 (M,K)，转置时交换。
单列仍保留 K=1。使用分离的紧凑标量 ndarray，按行存储。所有列共用 CSR。
每次提交重新读取设备上的系数、列号、偏移、载荷和有效计数。

```python
import numpy as np
import taichi_forge as ti

ti.init(arch=ti.cpu, enable_fallback=False, fast_math=False)

def put(data, dtype):
    host = np.array(data, np.int32 if dtype == ti.i32 else np.float64)
    buf = ti.ndarray(dtype, host.shape)
    buf.from_numpy(host)
    return buf

csr = (put([0, 2, 2, 4, 4], ti.i32), put([0, 2, 1, 2], ti.i32),
       put([2, -1, 3, 1], ti.f64))
nnz = ti.DeviceExtent(4)
nnz.set(4)
x = put([[1, 2], [-2, 1], [3, -1]], ti.f64)
y, z = ti.ndarray(ti.f64, (4, 2)), ti.ndarray(ti.f64, (3, 2))
sy, sz = ti.ndarray(ti.i32, 1), ti.ndarray(ti.i32, 1)
ti.linalg.device_csr_matmul(*csr, x, y, sy, extent=nnz)
ti.linalg.device_csr_matmul(*csr, y, z, sz, extent=nnz, transpose=True, upstream_status=sy)
ti.sync()
assert sz[0] == 0
np.testing.assert_array_equal(z.to_numpy(), [[-2, 10], [-9, 6], [-2, -3]])
```

单矩阵沿用 `device_csr_matvec` 的检查。传入 i32 行偏移 (M+1 个)、同容量的 i32 列号和实数值、
长度 1 的 i32 状态以及容量匹配的 `DeviceExtent`。只读有效前缀和实际参与乘法的载荷。
状态 0 成功，1 表示计数或溢出标志异常，2 表示行偏移错误，3 表示列号越界，
4 表示操作数、乘积或累加出现非有限值，5 表示上游状态非零。

`ti.linalg.device_csr_batch_matmul(*csr, x, out, status, shapes=shapes, states=states,
transpose=False, upstream_status=None)` 使用 `device_csr_batch_matvec` 的分槽协议。
P 个槽各有本地行偏移 (M+1 个) 和等容量的列号与值，按槽平铺。稠密块为 (P,N,K) 和
(P,M,K)，转置时交换。每槽存一对 i32 有效行列数和一对 i32 计数与溢出标志。
方阵也可改传 `orders`，每槽一个阶数。状态及可选上游状态各为 P 个 i32。

- (0,0) 或阶数 0 停用该槽，返回 6。活动槽先检查上游状态，非零返回 5。
  计数或溢出标志错误返回 4，维度、偏移、列号错误或活动输入非有限返回 2。
  分槽模式检查全部活动稠密输入，包括没有关联条目的坐标。次正规输入或乘加异常返回 3。
- 两个入口都先验证索引再间接寻址。行偏移从 0 单调非降至有效计数，列号从 0 开始。
  每项都贡献一次，含重复项和显式零。转置时按 CSR 行及存储顺序累加指向同一列的贡献。
  允许有效计数为零。空行、转置中的空列以及所有输出尾部写零。输入尾部忽略。
  非零状态清零所在系统的全部输出列。修复输入后可沿用绑定。
- `GraphBuilder` 提供同名方法。用 `upstream_status` 串联装配及两次乘法。
  导出时在 `source_bindings` 中命名使用的数组，包括单矩阵的 `extent.state`。
  保持数组存活直到提交完成，依赖同一存储的更新按序执行。

CPU、CUDA 和 Vulkan 使用一致的 f32 或 f64 数据和运算精度。Vulkan f64 需要
`shaderFloat64` 和 `shaderInt64`。每个数组最多 2³¹−1 字节，还须满足设备限制。
固定维度上界、列数和每槽容量均为正。每次乘法一次派发，每槽一个线程，无额外外部工作区。
每槽工作量上界为 O((M+N+nnz)K)，适合有界的小系统。无自动微分。
运行 `python -m taichi_forge.examples.graph.device_csr_matmul --arch cpu --archive observe.tcm`
可导出从 COO 装配及稠密投影到两次乘法的计算链。按后端分别导出。用 `--eager` 替换归档选项可直接调用。

### 从单元连接装配共享 BSR 和载荷

`ti.linalg` 和 `GraphBuilder` 都提供 `device_bsr_element_pattern` 和 `device_bsr_batch_assemble`。下面用两条边 (2,0)、(0,1) 一次建表。示例的 solve 阶段依次装配、按分量施加给定值并求解、用原矩阵复乘。两槽共用一张表，第二帧更换系数、载荷和支承。

```python
import taichi_forge as ti
from taichi_forge.examples.graph import device_bsr_elements as ex

ti.init(arch=ti.cpu, enable_fallback=False, fast_math=False)
a, extents = ex.buffers(*ex.CASES[0])
ex.coordinates(a)
ex.record(a, extents, "build")
assert a["built"][0] == 0
for second in (False, True):
    ex.coefficients(a, second)
    ex.record(a, extents, "solve")
    assert a["checked"].to_numpy().tolist() == [0, 0]
    print(a["rhs"].to_numpy()[:3], a["x"].to_numpy()[:3], a["reaction"].to_numpy()[:3])
```

首帧首槽有 7 个块。右端为 (9,3,−6,4,11,−4)，固定第 0、5 分量后解约为 (1,0,−1,1,2,−1)，反力约为 (2,0,0,0,0,−3)。按下列顺序传参可接入自己的数据。

```python
table = connectivity, row_offsets, columns, targets, pattern_status
ops.device_bsr_element_pattern(*table, extent=source, pattern_extent=unique)
ops.device_bsr_batch_assemble(
    *table, local_blocks, local_loads, diagonal, loads, values, rhs, status,
    extent=source, pattern_extent=unique, active=active, upstream_status=prior,
)
```

- 令 `ops` 为 ti.linalg 或图构造器。R = len(row_offsets)−1 为节点数，两个 DeviceExtent 的正容量 E、U 分别限制单元数和输出块数，S = len(active) 为正槽数。所有数组均为一维连续记录，索引和状态为 i32，含记录宽度的字节数不超过有符号 i32 上限。各数组和长度状态须互不重叠，执行完成前保持存活，输入不可改写。
- `connectivity` 是 E 个宽 m（2 或 4）的 i32 向量，仅访问有效前缀。每个单元局部顺序任意，节点编号从零开始，单元内不允许重复。共享 offsets、columns、targets、pattern_status 分别有 R+1、U、R+E×m²、1 项。建表按行输出有序唯一列号和有效块数。映射前 R 项指向节点对角，随后是逐单元局部行优先的全部有向位置。未用列和映射为 −1。空前缀及孤立节点均保留对角。连接、局部顺序或有效个数改变要重新建表。仅改变数值、激活位或边界时沿用表和绑定。
- 数值按槽连续排布，按容量分隔，统一为 f32 或受支持的 f64。每槽 `local_blocks` 有 E×m(m+1)/2 个 d×d 块（d 为 2 或 3），每单元按局部行存 i≤j 的上块三角。非对角块可不对称，另一侧取转置。所有对角块必须完整且精确对称。`local_loads` 有 E×m 个宽 d 的向量。每槽先写入 R 个节点块 `diagonal` 与 R 个节点向量 `loads`，再按单元输入顺序累加，每个局部载荷只加一次。输出为 U 个块 `values` 和 R 个向量 `rhs`。抵消为零的块仍保留。建表借用列数组，装配借用本槽输出检查映射，无额外工作区。
- 状态 0 成功，1 建表块容量不足，2 连接、表、映射或活动位错误，3 数值故障（含非对称对角、非有限值、次正规数和溢出），4 长度错误，5 上游失败，6 停用。可选 upstream_status 在建表时长 1，装配时与 active、status 同为 S 项。建表失败清表并置输出长度异常，阻断活动槽。装配失败或停用清该槽全部块和右端。将装配状态传给下节求解的 upstream_status，再把求解状态传给复乘。调用方保证约束后正定。

运行 `python -m taichi_forge.examples.graph.device_bsr_elements --arch cuda --archive elements.tcm` 导出二维边和三维四节点例。用同版 Runtime 运行 `python tests/python/aot/solvers/aot_device_bsr_elements_probe.py cuda elements.tcm`。也可在两端同时改用 cpu 或 vulkan，按后端分别导出。示例采用 f32，Vulkan 的 f64 路径还需 Float64 和 Int64。

### 共享 BSR 的逐分量 Dirichlet 条件

`ti.linalg.device_bsr_batch_dirichlet` 和同名 `GraphBuilder` 方法沿用下节批量求解的参数，额外要求三个关键字数组。用 `fixed`（i32 向量）逐分量选择固定值 `prescribed`（1）或自由初值 `initial`（0，省略初值时从零开始）。`reaction` 输出支承反力。三者均为一维、每项 d 个分量、共 S×R 项，与 `x` 同序。给定值和反力与矩阵同精度。下例用示例模块分配三个槽，建表一次。第二帧改变首槽的固定方向、位移、刚度及载荷，末槽从全固定变为自由。

```python
import taichi_forge as ti
from taichi_forge.examples.graph import device_bsr_dirichlet as ex

ti.init(arch=ti.cpu, enable_fallback=False, fast_math=False)
a, (src, nnzb) = ex.buffers(2, 3)
ex.coordinates(a)
ex.record(a, (src, nnzb), "build")
matrix = a["offsets"], a["columns"], a["blocks"]
for second in (False, True):
    ex.coefficients(a, second)
    ti.linalg.device_bsr_batch_update(
        a["values"], a["offsets"], a["columns"], a["targets"], a["built"],
        a["blocks"], a["updated"], extent=src, pattern_extent=nnzb, ncols=2,
        active=a["active"], upstream_status=a["prior"],
    )
    ti.linalg.device_bsr_batch_dirichlet(
        *matrix, a["rhs"], a["x"], a["residual"], a["work"], a["limit"],
        a["status"], a["iterations"], extent=nnzb, active=a["active"],
        initial=a["initial"], fixed=a["fixed"], prescribed=a["prescribed"], reaction=a["reaction"],
        upstream_status=a["updated"], preconditioner="block_jacobi",
    )
    ti.linalg.device_bsr_batch_matvec(
        *matrix, a["x"], a["ax"], a["checked"], extent=nnzb,
        active=a["active"], upstream_status=a["status"],
    )
    assert a["checked"].to_numpy().tolist() == [0, 0, 0]
    print(a["x"].to_numpy()[:2], a["reaction"].to_numpy()[:2])
```

第一帧首槽的原矩阵有平移零模。固定第 0、3 分量后得到 `x ≈ (1,2,-1,-1)`，反力约为 `(11,0,0,-14)`。设 C 为固定集，F 为自由集。调用方须完整对称存储、包含对角块且保证 A_FF 正定。仅在 F 上运行 CG，或每次按当前自由对角主子块做 Cholesky 分解的块 Jacobi PCG。固定分量取本帧给定值 g。按实际存储的 x 重算，`residual` 只在 F 上写 b−Ax，`reaction` 只在 C 上写 Ax−b，其他位置清零。因此原方程满足 `Ax ≈ b - residual + reaction`。相对容差使用有效右端 h = b_F − A_FC g，初值和每步按 `||residual||₂ ≤ max(atol, rtol·||h||₂)` 判定。

全固定的有效槽零步返回真实反力。无固定分量时可直接沿用下节求解器。状态 1 保留触限候选、自由残差和反力，传给乘法时该槽阻断。步数记录已完成的更新次数。状态 2–6 清这三项，含非法标记（2）、算术故障（3）、长度或容量错误（4）、上游失败（5）和停用（6）。工作区大小与下节相同，内容不保证保留。所有数组须连续且互不重叠，执行完成前保持存活且不得改写输入。只读共享表、矩阵、右端、初值和边界可在两次已完成的执行之间更新内容，改变坐标关系则须重新建表。

`python -m taichi_forge.examples.graph.device_bsr_dirichlet --arch cuda --archive support.tcm` 重放同一绑定并导出 2×2 和 3×3 计划。用同源 Runtime 和同后端运行 `python tests/python/aot/solvers/aot_device_bsr_dirichlet_probe.py cuda support.tcm`。也可将两处后端同时改成 cpu 或 vulkan。示例采用 f32。f64 需要设备和导出目标支持相应精度，Vulkan 还要求 Int64 和 Float64 能力。

### 共享拓扑的批量 BSR 求解

多个小系统具有相同的块坐标、贡献次序和有效长度时，可共享一次
`device_coo_pattern` 的结果。每槽的刚度、右端、初值及步数预算可以不同。
下面对三槽连续换值两次。仅示例断言读回结果。CPU、CUDA、Vulkan 上
`GraphBuilder` 有同名方法，每项操作一次派发处理整批。

```python
import taichi_forge as ti
from taichi_forge.examples.graph import device_bsr_batch as ex

ti.init(arch=ti.cpu, enable_fallback=False, fast_math=False)
a, (src, nnzb) = ex.buffers(2, 3)
ex.coordinates(a)
ex.record(a, (src, nnzb), "build")
matrix = a["offsets"], a["columns"], a["blocks"]
for second in (False, True):
    ex.coefficients(a, second)
    ti.linalg.device_bsr_batch_update(
        a["values"], a["offsets"], a["columns"], a["targets"], a["built"],
        a["blocks"], a["updated"], extent=src, pattern_extent=nnzb, ncols=2,
        active=a["active"], upstream_status=a["prior"],
    )
    ti.linalg.device_bsr_batch_solve(
        *matrix, a["rhs"], a["x"], a["residual"], a["work"], a["limit"],
        a["status"], a["iterations"], extent=nnzb, active=a["active"],
        upstream_status=a["updated"], preconditioner="block_jacobi",
    )
    ti.linalg.device_bsr_batch_matvec(
        *matrix, a["x"], a["ax"], a["checked"], extent=nnzb,
        active=a["active"], upstream_status=a["status"],
    )
    assert a["checked"].to_numpy().tolist() == [0, 0, 0]
    assert a["iterations"].to_numpy().tolist() == [1, 1, 1]
```

设 S 为槽数，R 为块行数，d 为 2 或 3，C、U 分别为贡献和压缩块的容量。
这些维度均为正。使用紧凑、互不重叠的一维记录数组，每个数组的总字节数
（含所有槽和分量）不超过有符号 i32 上界。数值统一为 f32 或支持的 f64。
Vulkan 双精度要求 shaderFloat64 及 shaderInt64。按槽连续存放，槽 s 从
s 乘以下表中的步幅处开始。

| 存储 | 长度或每槽步幅 |
|---|---|
| 只存一份的 i32 结构 | R+1 个行指针、U 个列、C 个目标、两个 DeviceExtent 共 4 个整数、建表状态 1 个整数 |
| 输入贡献与压缩块 | 每槽 C 与 U 个 d×d 矩阵 |
| 右端、初值、解、残差、复乘结果 | 每项每槽 R 个 d 维向量 |
| 求解工作区 | 每槽 2Rd 个标量，块 Jacobi 另用 R·d(d+1)/2 个 |
| 掩码、上游状态、预算、各步状态和完成步数 | 每项每槽 1 个 i32 |

- 使用全存储方阵，ncols=R。行内块列严格递增。只用有效数值前缀，
  贡献按原序逐分量累加，抵消为零仍保留位置。映射保留建表写入的边界标记
  （未满时首个空位为 −1）。坐标、贡献顺序或数量变化必须重建。
  执行完成前保持绑定存活、结构和输入不变、写区独占。
- CG 和可选的 `block_jacobi` PCG 都要求调用方保证全局 SPD。每槽独立计算
  步长与方向，不复制结构或展开标量 CSR。每次 PCG 按槽重新分解当前完整对角块。
  与单系统一样，默认零初值，可另传 `initial`，换系统或重排时由调用方清零或重映射。
  仅当实存解的真残差二范数不超过 max(atol, rtol·‖b‖₂) 时收敛，默认 1e-5、0。
- `active[s]` 为 0 时优先停用，返回 6。改回 1 即可恢复。零预算仍检查初值，
  零右端也要检查预条件。0 成功，1 触限保留解、真残差和步数，
  2 输入或结构错误，3 数值失效，4 长度或溢出标记错误，5 上游失败。
  失败与停用清零该槽对应输出，工作区内容未定义。共享结构错误阻断所有依赖它的
  活动槽。传给复乘的非零求解状态会阻断相应槽，其他槽可继续。

运行 `python -m taichi_forge.examples.graph.device_bsr_batch --arch cuda --archive batch.tcm`。
在仅装同版 Runtime 的环境运行[独立脚本](../../tests/python/aot/solvers/aot_device_bsr_batch_probe.py)
`python aot_device_bsr_batch_probe.py cuda batch.tcm`。各后端单独导出。
先提交 `batch{d}_{S}_build`，保留结构，反复提交 `batch{d}_{S}_solve`。
三槽与五槽二维块示例都额外记录普通 CG 和复乘作对照。限同拓扑小系统，不支持自动微分。

### 设备端 BSR 原格式求解

在 CPU、CUDA、Vulkan 上，`ti.linalg.device_bsr_solve` 和同名的
`GraphBuilder` 方法直接读取全存储的实对称正定块矩阵。默认从零开始做 CG。
示例只建一次 COO 映射，两次在原地址换值，每次先用当前完整对角块做 Cholesky
分解，再用固定的块 Jacobi 预条件做 PCG。最后一个断言只用来展示结果。

```python
import taichi_forge as ti
from taichi_forge.examples.graph import device_bsr_solve as ex

ti.init(arch=ti.cpu, fast_math=False, enable_fallback=False)
a, (src, nnzb) = ex.buffers(2)
ex.coordinates(a)
ex.record(a, (src, nnzb), "build")
matrix = a["offsets"], a["columns"], a["blocks"]
for second in (False, True):
    ex.coefficients(a, second)
    ti.linalg.device_coo_update(
        a["values"], a["offsets"], a["columns"], a["targets"], a["built"],
        a["blocks"], a["updated"], extent=src, pattern_extent=nnzb, ncols=2,
    )
    ti.linalg.device_bsr_solve(
        *matrix, a["rhs"], a["x"], a["residual"], a["work"], a["limit"],
        a["status"], a["iterations"], extent=nnzb, upstream_status=a["updated"],
        preconditioner="block_jacobi",
    )
    ti.linalg.device_bsr_matvec(
        *matrix, a["x"], a["ax"], a["checked"], extent=nnzb, upstream_status=a["status"],
    )
    assert a["checked"][0] == 0 and a["iterations"][0] == 1
```

- 设块行数为 R，方块边长 d 为 2 或 3。容量 U 与 R 均为正。
  `extent` 是容量 U 的 DeviceExtent，按块计数。i32 行指针长 R+1，从 0 单调不减到有效块数。
  i32 块列和 d×d 矩阵数组均长 U，只读有效前缀。行内列号从 0 计，须小于 R 且严格递增，
  每行含对角块。装配时先合并重复项。空前缀可表示空装配，但无法求解正阶 SPD 系统。
- b、x、residual 和可选的独立 `initial` 都是长 R 的 d 维向量数组。
  矩阵、向量和一维标量 workspace 使用同一种 f32 或 f64，Vulkan 双精度要求
  shaderFloat64 及 shaderInt64。普通 CG 用 2Rd 个标量，块 Jacobi 另用 R·d(d+1)/2 个
  标量保存下三角因子。无标量 CSR 或完整算子副本。所有参数用独立、紧凑的一维数组，
  各数组字节数不超过有符号 i32 上界。保持绑定存活，执行完成前不可更改输入或复用写区。
- limit、status、iterations 和可选的 upstream_status 各为 i32[1]。设备端迭代次数至多
  limit[0]，每步遍历有效块，按实际存储的 x 重算 r=b−Ax，初值也检查。
  仅当 ‖r‖₂ ≤ max(atol, rtol·‖b‖₂) 时返回 0，默认容差分别为 1e-5 与 0。
  触限返回 1，保留 x 和真残差。2 表示输入、结构或对角块非法，3 表示数值崩溃
  （含次正规数、溢出、非正曲率和停滞），4 表示长度非法或溢出，5 表示上游失败。
  2 至 5 清零 x 和残差。iterations 记录已完成步数。将 status 传给下游可阻断所有非零结果。
- 全局 SPD 由调用方保证。块 Jacobi 即使在精确初值下也要求当前对角块有限、逐项对称、
  分解主元为正。失败时不加正则项，也不改用 CG。仅支持单系统，未提供自动微分。

运行 `python -m taichi_forge.examples.graph.device_bsr_solve --arch cuda --archive bsr.tcm`。
在仅装同版 Runtime 的环境中运行[独立脚本](../../tests/python/aot/solvers/aot_device_bsr_solve_probe.py)
`python aot_device_bsr_solve_probe.py cuda bsr.tcm`。按目标后端分别导出。
对每个 d，先提交一次 `bsr{d}_build`，再共用结构反复提交 `bsr{d}_solve`。
2×2 还对照一步普通 CG，3×3 使用非零初值。

### 固定拓扑的设备端 COO 装配

在 CPU、CUDA 和 Vulkan 上，连接不变时可使用 `ti.linalg.device_coo_pattern` 建表，
然后用 `device_coo_update` 直接按原贡献顺序反复更新数值。两个入口也可在
`ti.graph.GraphBuilder` 上调用。标量得到 CSR，p×q 矩阵记录得到 BSR。
只装配一次或经常更换连接时可直接用 `device_coo_to_csr` 或 `device_coo_to_bsr`。

```python
import taichi_forge as ti
from taichi_forge.examples.graph.device_coo_pattern import buffers, coefficients, coordinates, publish

ti.init(arch=ti.cpu, enable_fallback=False, fast_math=False)
a, (source, unique) = buffers("block")
coordinates(a, "block")
publish(a["request"], a["source"])
pattern = a["offsets"], a["columns"], a["targets"], a["built"]
ti.linalg.device_coo_pattern(
    a["rows"], a["cols"], *pattern, extent=source, output_extent=unique, ncols=3,
)
for second in (False, True):
    coefficients(a, "block", second)
    ti.linalg.device_coo_update(
        a["values"], *pattern, a["compressed"], a["updated"],
        extent=source, pattern_extent=unique, ncols=3,
    )
    ti.linalg.device_bsr_matvec(
        a["offsets"], a["columns"], a["compressed"], a["x"], a["y"], a["checked"],
        extent=unique, upstream_status=a["updated"],
    )
    assert a["checked"][0] == 0
    assert a["y"].to_numpy().ravel().tolist() == ([3, 5, 0, 0, 5, 8] if second else [5, 7, 0, 0, 5, 8])
```

- 结构阶段只读坐标有效前缀。行数 R 为 `len(row_offsets)-1`，`ncols` 是列数，块格式按块计。
  坐标从零起，输出按行列有序且唯一，空行重复前一个偏移。`extent` 和 `output_extent`
  分别计贡献和唯一位置，具有独立正容量 C、U。C 个 i32 的 `targets` 将原贡献序号映射到
  压缩位置，恰满仍可归并。结构存储为 R+1 个行偏移、U 个列号、C 个目标及两组长度和状态。
  建表复用输出数组按行分组。每行按输入次序处理，递增列直接追加，乱序插入只搬移本行的列。
  单个长行内逆序插入的搬移量仍可能随该行唯一列数呈平方增长。更新只线性检查和按目标累加，无坐标查找。
- 更新传入原 `extent`，以 `pattern_extent` 传入建表输出长度。建表状态 `pattern_status`
  必传，两阶段均可另接 `upstream_status`。更新每次覆盖输出，按输入次序逐分量求和，
  抵消为零仍占位。下游用 `pattern_extent` 和本次数值状态。另备独立的压缩值、状态和
  消费输出即可保留两组结果。重建后旧值需重新计算。
- 保持结构、映射、两组长度与建表状态不变。更新检查行指针、行内严格递增列、目标范围、
  位置覆盖和长度边界。仅传值时，调用方必须保证贡献顺序正确。无法识别未传入的坐标变化或
  仍然合法的映射篡改。坐标、顺序或数量变化必须显式重建，不能靠地址和形状判断。
- 成功为 0，合法空批为 `[0,0]`。1 为唯一容量不足，2 为结构或映射错误，3 为非有限、
  非零次正规或不可表示的累加，4 为长度错误或溢出，5 为上游失败。建表失败将行指针清零、
  列与目标置 −1，发布 `[0,1]`。更新失败仅清零本次数值并写状态，下一次可复用合法结构。
  成功尾列和尾目标为 −1，尾值为零。
- 同一调用中用互不重叠、紧凑、同程序的一维数组。索引与状态为 i32，数值同型 f32 或 f64，
  Vulkan 双精度要求 shaderFloat64 和 shaderInt64。每个数组含分量在内须能用有符号 i32
  字节索引。绑定保持到完成，重置后重新创建。导出时命名各计划保留的数组和长度状态。
  不支持自动微分。

运行 `python -m taichi_forge.examples.graph.device_coo_pattern --arch cuda --archive pattern.tcm`。
仅装同版 Runtime 的环境用[独立脚本](../../tests/python/aot/solvers/aot_device_coo_pattern_probe.py)
和参数 `cuda pattern.tcm` 消费。cpu、vulkan 分别导出。两份计划在同一设备实例上共享结构数组，
跨进程重新建表。

### 设备端块稀疏装配与标量展开

在 CPU、CUDA、Vulkan 上，`ti.linalg.device_coo_to_bsr` 将零基块坐标和 p×q 矩阵记录装配为有序块行。
可直接传给块乘及转置乘。需要标量算子时才调用 `device_bsr_to_csr`。
`GraphBuilder` 提供同名方法。[完整示例](../../python/taichi_forge/examples/graph/device_bsr_assembly.py)
在图中发布贡献数，并演示如何把另一组 2×2 块交给现有 CG 求解。

```python
import taichi_forge as ti
from taichi_forge.examples.graph.device_bsr_assembly import buffers, load_frame

ti.init(arch=ti.cpu, enable_fallback=False, fast_math=False)
a, (src, unique, scalar) = buffers()
load_frame(a, "base")
src.set(5)
bsr = a["offsets"], a["columns"], a["blocks"]
csr = a["ptr"], a["indices"], a["entries"]
ti.linalg.device_coo_to_bsr(
    a["rows"], a["cols"], a["values"], *bsr, a["assembly"],
    extent=src, output_extent=unique, ncols=3,
)
ti.linalg.device_bsr_matvec(*bsr, a["x"], a["y"], a["forward"], extent=unique, upstream_status=a["assembly"])
ti.linalg.device_bsr_to_csr(
    *bsr, *csr, a["expansion"], extent=unique, output_extent=scalar, ncols=3, upstream_status=a["assembly"],
)
ti.linalg.device_csr_matvec(
    *csr, a["flat_x"], a["flat_y"], a["checked"], extent=scalar, upstream_status=a["expansion"],
)
ti.sync()
assert a["forward"][0] == a["checked"][0] == 0
assert a["flat_y"].to_numpy().tolist() == [5, 7, 0, 0, 5, 8]
```

* 块行数为块行指针长度减一，`ncols` 始终以块为单位。三份独立的 `DeviceExtent` 分别计贡献、唯一块和标量条目。
  正容量分别与相应存储一致。重复坐标按输入顺序逐分量相加，抵消仍占位。满容量仍能合并已有坐标。
* 展开也接受未归并的块行。块 (i,j) 的 (a,b) 分量写到 (p·i+a,q·j+b)。每条标量行依次访问原存储顺序的块，
  再按块内列递增写入，保留显式零、重复和无序列。每个有效块写 p·q 项。行指针须由零开始、非递减且以有效块数结束。
  归并先加系数再乘，直接块乘先做块内点积再累加，标量乘逐项累加。浮点舍入可能不同。
* 状态为单个 i32。0 成功，包括合法空批。1 输出容量不足，2 坐标、行界或列号错误，3 数值错误，
  4 输入计数或溢出标志异常，5 上游非零。只读取有效前缀，拒绝非有限、非零次正规值和不可表示的归并部分和。
  失败把该级输出状态置为 [0,1] 并清零全部行指针、值，列号置为 −1。成功时尾部也填 −1 和零。
  将本级状态作为下游的 `upstream_status`。展开失败不改变独立的块乘结果。
* 同一次调用的程序自有一维紧凑数组须互不重叠。索引和状态为 i32，系数同为 f32 或同为 f64。
  Vulkan f64 要求 shaderFloat64 和 shaderInt64。各缓冲区含分量须满足有符号 32 位字节范围。
  命名导出全部保留数组及长度状态。完成前保活，重置后重新绑定。不支持自动微分。

运行 `python -m taichi_forge.examples.graph.device_bsr_assembly --arch cuda --archive assembly.tcm`。
仅装同版 Runtime 的环境使用[重放脚本](../../tests/python/aot/solvers/aot_device_bsr_assembly_probe.py)
和参数 `cuda assembly.tcm`。换用 cpu 或 vulkan 时分别重新导出。

### 将乱序 COO 贡献装配为动态 CSR

CPU、CUDA 和 Vulkan 支持从设备上的行号、列号和数值直接装配。输入无需排序或提供
行边界。普通调用和 GraphBuilder 使用同名入口。各操作的参数均须保活到提交完成。
小型方阵批量装配后可直接交给下一节的求解、回代和按成功槽保存。

```python
# Each tuple holds three flat buffers.
raw = row_indices, column_indices, values
csr = row_offsets, csr_columns, csr_values
ti.linalg.device_coo_batch_to_csr(
    *raw, *csr, assembly, orders=orders, states=source, output_states=matrix,
    upstream_status=prior,
)
ti.linalg.device_csr_batch_solve(
    *csr, b, x, residual, work, limit, status, steps, orders=orders, states=matrix,
    upstream_status=assembly, preconditioner="jacobi", initial=saved,
)
```

单个固定行列数的矩形矩阵用两个独立的 DeviceExtent，行数由输出行边界长度减一确定，
列数由正 i32 参数 `ncols` 给出。以下示例取四列，省略各向量的分配。

```python
source, matrix = ti.DeviceExtent(len_in), ti.DeviceExtent(len_out)
# The producer writes source.state and the active prefix of raw.
ti.linalg.device_coo_to_csr(*raw, *csr, assembly, extent=source, output_extent=matrix, ncols=4)
ti.linalg.device_csr_matvec(*csr, v, jv, forward, extent=matrix, upstream_status=assembly)
ti.linalg.device_csr_transpose_matvec(*csr, jv, normal, transpose, extent=matrix, upstream_status=forward)
```

* 数组为相互独立的一维标量 ndarray，每个最多 2³¹−1 字节。输入、输出系数统一为
  f32 或 f64，其余装配参数数组均为 i32。每槽输入三列各长 K，输出列号、系数各长 M，
  行边界长 R+1。K、M、R 独立且为正。每槽一个装配状态和可选的一个上游状态。
* 批量入口按 `len(orders)` 等分各数组为连续槽。每槽实际阶数 n 可从 1 变到 R，
  行列号均为局部零基索引，必须小于 n。输入 states 和输出 output_states 各按槽存放
  (计数, 上溢位)。矩形入口也采用这一对数值，存放在对应的 extent.state，容量须分别匹配
  K、M。每帧仅处理计数内的贡献，零系数也校验坐标。未用输入尾部不检查。
* 每行按列严格递增。相同坐标按原输入顺序逐项相加，每次加法使用所选精度。
  输入换序可能改变舍入结果。相消为零仍占一项，已满时仍能合并重复项。
  非有限或次正规输入和中间和、可检测的非零和冲零均返回数值失败。
  上传前已丢失的信息无法检出，调用方须保留原始精度或先缩放。
* 成功发布 (唯一位置数, 0)。相邻相等的行边界表示空行。行边界尾部重复最终计数。
  未用列号为 −1，系数为零。失败或停用清空整槽，行边界全零，发布 (0, 1)，
  与合法空输入的 (0, 0) 区分。即使下游仅检查长度状态，也能拒绝失效矩阵。

| 装配状态 | 含义 |
| --- | --- |
| 0 | 成功，包括空输入 |
| 1 | 唯一位置数超过输出容量 |
| 2 | 阶数或局部行列越界 |
| 3 | 输入或累加数值失效 |
| 4 | 输入计数非法或已上溢 |
| 5 | 上游状态非零 |
| 6 | 批量槽阶数为零，优先停用 |

每次装配仅一次设备派发，槽间可并行。每槽用输出列号暂存已验证的源位置，
二分查找并顺序插入，最后生成行边界并替换为局部列号。有效贡献 k、已插入的
唯一位置 u，每槽最坏工作量为 O(k log(u+2) + u² + R + M)，额外标量空间 O(1)。
适合有界小系统。无需浮点原子或稠密矩阵，不支持自动微分。整批形状、存储重叠、
能力或精度不匹配时在使用前拒绝。Vulkan f64 需 shaderFloat64 和 shaderInt64。

运行 `python -m taichi_forge.examples.graph.device_coo_to_csr --arch vulkan --archive coo.tcm`。
归档含 `batch` 和 `rectangular` 两个计划。可用 `--dtype f32`，或把归档选项换成
`--eager` 执行普通调用。AOT 以 `source_bindings` 命名所有数组，准备一次后更新内容。

### 批量求解不同阶数的动态 CSR 方程

CPU、CUDA 和 Vulkan 可一次提交多个独立的小型方阵系统。示例有三个槽，首帧阶数
分别为 3、1、2。一次提交包含求解、回代和按槽保存三次派发，槽数增加时不复制图节点。
每槽一个设备迭代循环，各自计算步长、范数和终止条件。槽间可以并行。

```python
from taichi_forge.examples.graph.device_csr_batch import buffers, build_graph, frames, upload

# After ti.init(..., enable_fallback=False)
a = buffers(ti.f64)
graph = build_graph(a, method="pcg")
try:
    bound = graph.bind({})
    for frame in frames("pcg"):
        upload(a, frame)
        graph.submit(bound).wait()
        print(a["status"].to_numpy(), a["saved"].to_numpy())
finally:
    graph.close()
```

普通调用与 GraphBuilder 同名方法使用相同的参数。下面只展示前两个操作。

```python
csr = rows, columns, values
ti.linalg.device_csr_batch_solve(
    *csr, b, x, residual, work, limit, status, steps, orders=orders, states=states,
    method="cg", preconditioner="jacobi", initial=saved, upstream_status=upstream,
)
ti.linalg.device_csr_batch_matvec(
    *csr, x, product, verified, orders=orders, states=states, upstream_status=status,
)
```

* 各数组均为存储互不重叠的一维标量 ndarray，每个数组至多 2³¹−1 字节。
  固定槽数 S = len(orders)，最大阶数 N = len(x)/S，每槽条目容量 M = len(values)/S，
  三者均为正整数。下表长度按单槽给出，总长度乘 S。每槽连续存储。
* 每次从设备读取实际阶数 n、条目数 k 和上溢位。n = 0 停用，状态 6。
  活动槽要求 1 ≤ n ≤ N，0 ≤ k ≤ M，上溢位为零。局部行边界从 0 单调到 k，
  仅前 n+1 个有效。前 k 个列号在 [0,n) 内。完整存储，允许无序和重复列。
  只读取有效输入。工作区内容未定义，其余向量输出尾部清零。

| 类型 | 参数 | 每槽长度 |
| --- | --- | --- |
| i32 | orders、limit、status、iterations、可选 upstream_status、回代状态 | 各 1 |
| i32 | states | 2，按条目数和上溢位排列 |
| i32 | row_offsets、column_indices | N+1、M |
| 同一种 f32 或 f64 | values、workspace | M、4N（GMRES、块 MINRES 见下文） |
| 同一种 f32 或 f64 | b、x、residual、可选 initial、回代结果 | 各 N |

每份计划固定方法、精度、布局、可选端口和容差。沿用下节单系统的方法前提、容差、
真实残差和计步规则。对称正定用 CG 或按帧累加对角的 Jacobi PCG，非对称可用无预条件
BiCGSTAB。实对称非奇异系统可用无预条件 MINRES。每槽用自己的右端项和实存解核对二范数，包括零步和最后一步。
状态 0 收敛，1 限步，两者保留解和残差。2 输入非法，3 数值失效，4 计数或上溢错误，
5 上游失败，6 停用，7 为 MINRES 或 GMRES 无法继续（单组为 6），均清零该槽的解和残差。停用优先，其次检查上游。
回代另做局部检查，仅状态 0 输出乘积。将求解状态作为回代上游时，活动槽求解未通过则
回代状态为 5。整份绑定的形状、类型、存储或能力错误在使用前拒绝。

从零开始或传入独立初值。示例将历史初始化为零，只在回代成功时连同零尾保存整个槽。
降阶成功后再升阶，新增分量从零开始。失败或停用保留上一次成功的完整历史。
调用方在槽位换系统、分量重排或不再允许沿用历史时，须先清零或重映射初值。
提交完成前保持绑定有效，不修改在用缓冲区。不做自动压紧或自动微分。

运行 `python -m taichi_forge.examples.graph.device_csr_batch --arch vulkan --archive batch.tcm`。
默认导出 f64 Jacobi PCG，Vulkan 要求 shaderFloat64 和 shaderInt64。f32 无此要求。
可选 `--method cg`、`--method bicgstab`、`--dtype f32`。用 `--eager` 替换归档选项
执行普通调用。AOT 用 `source_bindings` 命名全部数组，在 Runtime 中准备一次并更新原绑定。

**舍入与步数**。用 f32 CG、零初值、257 个一阶单位方程和右端项 1 到 257，
令 `atol=1e-5, rtol=0`。一次 CUDA 和 Vulkan 对照中，两端首步均有 17 槽超限，
预算为 3 时均收敛。切换 `fast_math` 未改变这组结果。具体数量不属于接口保证。
这与浮点舍入相符，尚未定位到单条指令。真实残差能判别这些情况，因此保留统一判据。
修改除法或范数实现时，可用 `test_one_dispatch_per_operation` 复查。

### 动态 CSR 的多右端求解

同一矩阵的多个载荷可以直接排成列。下例用 CG，op 可为 `ti.linalg` 或 GraphBuilder。
装配结果按槽传给求解器，求解状态按列传给乘法。完整示例见
`python -m taichi_forge.examples.graph.device_csr_multi_solve --arch cpu`。

```python
active = dict(orders=orders, states=states)
op.device_csr_multi_solve(
    rows, cols, values, b, x, residual, work, limit, status, steps,
    **active, initial=seed, upstream_status=assembled, atol=0, rtol=1e-5,
)
op.device_csr_batch_matmul(
    rows, cols, values, x, product, verified, **active,
    column_status=True, upstream_status=status,
)
```

* 单组用 `extent=extent` 替换 orders 和 states，乘回改用 `device_csr_matmul`。
  单组 S=1、固定阶数 N。批量每槽最大阶数 N，orders 为 S 项，states 为 S 对
  (count, overflow)。共享 S 份完整方阵 CSR，每槽有 N+1 项本地行偏移、C 项本地列号与 C 项值。
  允许未排序的重复项，按存储顺序累加。可选 assembled 长度 S。
* K≥1 在建计划时固定。b、可选 seed、x、residual、product 是紧凑标量数组，
  单组形状 (N,K)，批量 (S,N,K)。limit、status、steps、verified 各有 S·K 项，
  下标 s·K+j。每列从零或对应 seed 开始，零预算也先检查初值。仅使用前 n 行。
* 默认 CG 要求实对称正定。一般非奇异方阵用 `method="gmres"`，可取
  `restart=1..32`（默认 16）。解转置系统时求解和乘回均传 `transpose=True`。
  每周期最多 min(n,restart) 个 Arnoldi 步，预算和计数跨周期。两种方法都无预条件，
  每列独立迭代，每个求解节点一次设备调度，不复制 CSR 或显式转置。
* 一维 work 共 S·K·W 项。CG 的 W=4N。GMRES 取 r=min(N,restart)，
  W=(r+2)N+r²+4r+1。索引、状态、步数和预算用 i32，其余统一用 f32 或原生 f64。
  每个数组总字节数不超过 2³¹−1。Vulkan f64 同时需要 shaderFloat64 和 shaderInt64。
  绑定的数组须互不重叠，每次提交至完成保持有效、不由外部改写。
  求解器只写 x、residual、work、status 和 steps，乘法只写 product 和 verified。
  工作区内容无输出约定。换帧可改系数、有效前缀、右端、初值与预算，身份改变时重置初值。
* 每列用实际存回的 x 重算 residual=b−op(A)x。仅当其二范数 ≤ max(atol,rtol·‖b‖₂)
  才返回 0。1 保留限步候选与真实残差。2 输入非法，3 算术失败，4 范围或溢出状态无效，
  5 上游失败。单组 GMRES 无法继续为 6，批量为 7，批量 6 表示零阶停用。
  2 及以上清零该列解和残差，steps 记录已完成步数。输出尾部清零。
  `column_status=True` 下，活动列上游非零时乘回状态为 5、输出清零，停用槽为 6。
  不传该选项时沿用整块验收。

### 动态 CSR 的有界正定二次规划

用 `device_csr_box_qp` 在 lower ≤ x ≤ upper 下最小化 ½xᵀHx − bᵀx。
直接传完整存储的实对称正定 H。调用方保证对称、正定和可分辨的数值尺度。
下例中 op 为 `ti.linalg` 或 GraphBuilder，assembled 为设备装配状态。

```python
active = dict(orders=orders, states=states)
op.device_csr_box_qp(
    rows, cols, values, b, lower, upper, x, gradient, limit, status, steps, error,
    **active, initial=seed, upstream_status=assembled, atol=1e-5,
)
op.device_csr_batch_matvec(
    rows, cols, values, x, product, verified, **active, upstream_status=status,
)
```

* 单组传 `extent=extent`，乘回用 `device_csr_matvec`。批量传 orders 和 states。
  沿用方阵求解的槽布局，S 槽，每槽最大阶数 N、容量 C，单组 S=1 且 n=N。
  每槽行偏移 N+1，列号和系数各 C，均用槽内下标，只读 n 行的有效前缀。
  允许乱序和重复项，重复项累加。orders 每槽一个 n，0 停用。states 每槽为计数、溢出标志。
* b、lower、upper、x、gradient、可选 initial 每槽各 N 项。下界缺省填 −∞，
  上界缺省填 +∞，两侧都缺省为自由分量。有限且相等时锁定。逐槽给出 limit、status、
  steps、error 和可选 upstream_status，各一项。索引、计数、状态用 i32，其余含 error
  统一用 f32 或 f64。所有端口均为独占的一维标量数组，每个最多 2³¹−1 字节，无额外工作区。
  Vulkan f64 需要 shaderFloat64 和 shaderInt64，f32 无新增 64 位要求。
* 从 initial 或零向量投影到边界内，先检验再看预算。每槽一个设备线程按行循环，
  每次固定其他分量，使用最新值精确最小化该坐标的一维二次型再投影。每轮都允许离开边界。
  steps 计完整扫描轮数，单轮工作量 O(n+nnz)。只检查对角和为正，不验证全局正定性。
* 每次以实际存回解重算完整 gradient=Hx−b，含锁定分量。自由或内点违例 |gᵢ|，
  仅在下界取 max(−gᵢ,0)，仅在上界取 max(gᵢ,0)，锁定取零。error 为最大违例。
  只有可行且 error ≤ atol 才报 0，atol 默认为 1e−5，允许零或本精度有限正正规数。
  限步 1 保留可行解、梯度和误差。只向下游传成功槽，乘回后再核 verified。
* 输入错误 2 包括边界冲突、错误方向的无穷和非正对角和。检测到次正规数、运算溢出或
  未达标且整轮无变化报 3。计数错误 4，上游失败 5，停用 6。以上 2 到 6 清零解与梯度，
  error 置 −1。输出向量尾部始终清零。所有数组保活到执行结束，迭代期间保持输入不变。
  同一绑定可逐帧更新值、结构前缀、边界、种子和预算。仅从成功槽复制热启，换槽应清除或重映射。
  改容量、精度、端口组合或容差须重建计划。
* 导出批量示例 `python -m taichi_forge.examples.graph.device_csr_box_qp --arch cuda --archive qp.tcm`，
  用同版 Runtime 执行 `python tests/python/aot/solvers/aot_device_csr_box_qp_probe.py cuda qp.tcm`。

### 动态 CSR 的块 Cholesky 预条件

`device_csr_solve` 和 `device_csr_batch_solve` 接受 `block_cholesky=(factor, factor_status)`。
下例的 op 为 `ti.linalg` 或 GraphBuilder，装配操作已写入 CSR 和 assembled。

```python
op.device_cholesky_factor(blocks, factor, factor_status)
active = dict(orders=orders, states=states)
op.device_csr_batch_solve(
    rows, cols, values, b, x, residual, work, limit, status, steps,
    **active, method="minres", block_cholesky=(factor, factor_status),
    initial=seed, upstream_status=assembled,
)
op.device_csr_batch_matvec(
    rows, cols, values, x, product, verified, **active, upstream_status=status,
)
```

* 调用方按未知量顺序给定实正定块。S 槽、每槽最大阶数 N、块宽 d，d 为 N 的正因子。
  单组传 `extent`，S=1，活动阶数 n=N。blocks 和 factor 均为同精度 f32 或 f64
  标量数组，形状 `(S*(N//d), d, d)`，factor_status 为 `i32[S*(N//d)]`。
  槽 s 的第 k 块下标为 `s*(N//d)+k`，覆盖本槽从 kd 开始的 d 个分量。
  只读前 n/d 块的状态与下三角，禁用槽和尾块即使分解失败也不参与。
  分解操作本身仍处理全部输入块，应初始化所有块。
* 数组独占且保活至执行结束，单数组最多 2³¹−1 字节。一次求解期间固定因子。
  仅换右端可在图外分解一次，替换块必须成对刷新因子与状态，调用方负责版本一致。
  换槽要重映射或清除初值。帧间可改内容与活动长度。改变容量、块宽、类型或方法须重新建计划。
  不能与 Jacobi 或 `inverse_diagonal` 叠加。省略时原接口不变。
* 令 L 为块下三角因子的直和，P=L⁻ᵀL⁻¹，逐块前代、回代。CG 要求完整存储 SPD 方程，使用 P 作用于残差。
  完整实对称非奇异 K 用 MINRES 解 (L⁻¹ K L⁻ᵀ)y=L⁻¹(b−Kx₀)，交付 x₀+L⁻ᵀy。
  非奇异 GMRES 每周期用 AP 或 AᵀP，增量经 P 还原，预算跨周期。转置乘回要用同一方向。
  每槽工作区依次为 4N、5N、`(r+2)*N + r*r + 4*r + 1` 个浮点元素，r=min(restart,N)。
* 先查活动块，初值正确和零预算也不例外。活动阶数不整除 d、非有限或次正规下三角、非正对角均报 2。
  上游或活动分解状态非零报 5，检测到三角运算溢出等数值失效报 3。失败清零解和残差，修复后可复用。
  状态 0 要求存回解满足 ‖b−op(A)x‖₂ ≤ max(atol,rtol‖b‖₂)。限步 1 保留近似和原残差。
  仅状态 0 交给下游。Vulkan f64 要求 shaderFloat64 和 shaderInt64，f32 无新增 64 位能力要求。
* 导出批量示例 `python -m taichi_forge.examples.graph.device_csr_block_cholesky --arch cuda --archive blocks.tcm`。
  用同版 Runtime 执行 `python tests/python/aot/solvers/aot_device_csr_block_cholesky_probe.py cuda blocks.tcm`。

### 动态 CSR 的正对角预条件

单组 `device_csr_solve` 和变长 `device_csr_batch_solve` 的 MINRES、GMRES
可传 `inverse_diagonal=p`。普通调用与 GraphBuilder 共用接口。下例将转置解交给同方向乘法。

```python
active = dict(orders=orders, states=states)
op.device_csr_batch_solve(
    rows, cols, values, b, x, residual, work, limit, status, steps,
    **active, method="gmres", restart=2, transpose=True,
    inverse_diagonal=p, initial=seed, upstream_status=assembled,
)
op.device_csr_batch_matvec(
    rows, cols, values, x, product, verified, **active, transpose=True, upstream_status=status,
)
```

* p 直接存 P 的对角元素，单位为对应未知量单位除以对应方程右端单位。调用方提供正的近似逆，
  无需矩阵本身具有正对角。每槽连续存放最大阶数 N 个同精度 f32 或 f64 元素，
  只读前 n 个活动项。单组用 `extent`，n=N。p 为独立一维标量数组，不得与其他端口重叠。
  绑定从提交到完成保持有效。可在同图前序操作生成 p，求解期间固定，帧间可更新。
  换槽应清零或重映射初值。省略 p 沿用原行为。CG 自带的 Jacobi 仍用 `preconditioner="jacobi"`。
* 对完整存储的实对称非奇异 K，取 S=√P。MINRES 解 (S K S)y=S(b−Kx₀)，
  返回 x=x₀+Sy。GMRES 的 Arnoldi 算子为 AP 或 AᵀP，周期增量左乘 P 后加到周期初值。
  预算跨重启累计。初值、每步存回解和重启都按原方程核 ‖b−op(A)x‖₂ ≤ max(atol,rtol‖b‖₂)。
* 额外输入仅 p。每槽工作区仍为 MINRES 的 4N 或 GMRES 的
  `(r+2)*N + r*r + 4*r + 1` 个元素，r=min(restart,N)。每数组最多 2³¹−1 字节。
  启用预条件会改变计划身份。活动项必须为有限正正规数，即使零预算或初值正确也先检查。
  非法项返回 2，检测到运算上溢、下溢等数值失效返回 3，均清零解和残差。
  限步 1 保留近似解和真实残差。只在 verified 为 0 时使用乘积。
* 运行 `python -m taichi_forge.examples.graph.device_csr_diagonal --arch cuda --archive diagonal.tcm`。
  在仅装配套 Runtime 的环境运行 `python tests/python/aot/solvers/aot_device_csr_diagonal_probe.py cuda diagonal.tcm`。

### 动态 CSR 的重启 GMRES

实非奇异方阵可用 GMRES，默认无预条件。下例中 `op` 为 `ti.linalg` 或 GraphBuilder。
单组保留 `extent`，批量改用 `device_csr_batch_solve` 和 `orders=orders, states=states`。

```python
op.device_csr_solve(
    rows, cols, values, b, x, residual, work, limit, status, steps,
    extent=extent, method="gmres", restart=2, transpose=True,
    initial=seed, upstream_status=assembled,
)
op.device_csr_transpose_matvec(
    rows, cols, values, x, product, verified, extent=extent, upstream_status=status,
)
```

* 默认解 Ax=b。`transpose=True` 直接按原 CSR 行向目标列累加，解 Aᵀx=b。
  批量乘法给 `device_csr_batch_matvec` 传同一方向。乘积仅在 verified 为 0 时可用。
  每次换槽或更换系统身份都应清零或重映射独立初值。绑定保活到提交完成。
* 方向和请求的 restart 固定在计划中。restart 取 1 至 32 的整数，默认 16。
  设 N 为固定阶数或每槽最大阶数，r=min(restart,N)，每槽工作区精确为
  `(r+2)*N + r*r + 4*r + 1` 个同精度元素，按槽连续排列，每个数组至多 2³¹−1 字节。
  周期最多 min(r,活动阶数) 步。每槽一名设备工作者，第 j 步从 1 计，两遍修正 Gram-Schmidt、
  Givens 旋转、回代及两次稀疏作用共需 O(nnz + n·j + j²) 工作量，n 为活动阶数。
* limit 是跨周期的 Arnoldi 总步数。初值和每步存回解都用原方向核对
  ‖b−op(A)x‖₂ ≤ max(atol, rtol ‖b‖₂)，包括重启前和周期中途。零更新可以继续。
  限步返回 1 并保留解与真实残差。尚有预算且递推耗尽或整周期解未变时，单组返回 6、
  批量返回 7 并清零解与残差。数值失效仍为 3。重启可能停滞，不保证收敛。
* 运行 `python -m taichi_forge.examples.graph.device_csr_gmres --arch cuda --archive gmres.tcm`。
  仅安装配套 Runtime 的环境可用 `python tests/python/aot/solvers/aot_device_csr_gmres_probe.py cuda gmres.tcm`
  重放两个方向的装配、求解和乘法。两端精度须相同。

### 变长批量对称分块装配与 MINRES

用 `ti.linalg` 或 GraphBuilder 作为 op。已有完整对称 CSR 时可直接从求解开始，独立调用可省略上游状态。

```python
op.device_csr_batch_symmetric_block(
    A, J, H, K, assembled, shapes=shapes, a_states=sa, j_states=sj, h_states=sh,
    states=states, orders=orders, a_status=prior_a, j_status=prior_j, h_status=prior_h,
)
op.device_csr_batch_solve(
    *K, rhs, x, residual, work, limit, solved, steps, orders=orders, states=states,
    method="minres", initial=seed, upstream_status=assembled, atol=2e-5,
)
op.device_csr_batch_matvec(*K, x, action, applied, orders=orders, states=states, upstream_status=solved)
```

每槽给 A、J、H、K 各一组局部 CSR，行容量分别为 N、M、M、N+M，N 和 M 为正。
同类数组按槽连续拼接，互不重叠。偏移长度为行容量加一，各表列号和值的容量相同且为正。
每个 states 数组每槽两个 i32，依次为有效计数和溢出标记。每个状态和输出 orders 每槽一个 i32。
shapes 每槽两个 i32，依次为有效原变量数 n 和约束数 m。

* 在 1 ≤ n ≤ N、0 ≤ m ≤ M 时，用有效前缀装配 K = [[A, Jᵀ], [J, H]]，阶数为 n+m。
  调用方保证 A 和 H 完整对称、K 对称非奇异。H 可空。m=0 时只读 A 及其上游状态。
  右端、初值和解在第 n 个原变量后紧接乘子部分。槽位换系统、增减约束或重排时，先清零或重映射初值。
* 每行按列排序，重复坐标按存储顺序求和。输出容量至少为不同坐标数 z(A)+2z(J)+z(H)，包括抵消零。
  偏移尾部重复总数。装配状态 0 成功，1 容量不足，2 形状或索引非法，3 数值错误，4 计数或溢出错误，
  5 上游失败，6 为 (0,0) 禁用。失败和禁用发布 (0,1) 并清空结构。禁用阶数为 0，非法形状为 −1。
* 沿用上节批量求解规则。每步在存回的 x 上检查 ‖b−Kx‖₂ ≤ max(atol, rtol ‖b‖₂)。
  即使首次更新为零，MINRES 仍可继续。限步状态 1 保留当前解和真实残差。只在 applied 为 0 时消费乘积。
  同一图可改约束、前缀和右端，提交完成前保持绑定存活且不外改。
* 每槽一个工作项。装配无额外数组，扫描 J 及定位源行最多 O(n(nnz(J)+m))，另有逐行有序插入与清尾成本。
  求解每槽工作区为 4(N+M) 个浮点数，每步 O(n+m+nnz(K))。使用同精度 f32 或 f64，Vulkan f64 要求 Float64 和 Int64。

[示例](../../python/taichi_forge/examples/graph/device_csr_batch_block.py)可用
`python -m taichi_forge.examples.graph.device_csr_batch_block --arch cuda --archive block.tcm`
导出，改用 `--eager` 可直接调用。

### 动态 CSR 对称分块装配

用 `ti.linalg.device_csr_symmetric_block` 或 GraphBuilder 同名方法，
从独立的 n 阶 A、m×n 的 J、m 阶 H 生成完整矩阵 S = [[A, Jᵀ], [J, H]]。
各表均为 (行偏移, 列号, 值) 三元组，分别绑定 DeviceExtent。调用方提供完整对称的
A 和 H。硬约束可给 H 正容量和空前缀。装配和求解可单用，也可以与下游乘法串接。

```python
builder.device_csr_symmetric_block(
    A, J, H, S, assembled, a_extent=sa, j_extent=sj, h_extent=sh, extent=ss,
    a_status=prior_a, j_status=prior_j, h_status=prior_h,
)
builder.device_csr_solve(
    *S, rhs, x, residual, work, limit, solved, steps, extent=ss,
    method="minres", initial=seed, upstream_status=assembled, atol=2e-5,
)
builder.device_csr_matvec(*S, x, action, applied, extent=ss, upstream_status=solved)
```

阶数由偏移长度减一推得，须为正。行偏移长度为行数加一，列号和值长度均为各自的正容量。
只读取有效前缀。按每行列号严格递增输出，重复项按输入存储顺序相加，J 与 Jᵀ 次序相同。
设 z 表示不同结构坐标数，至少需要 z(A)+2z(J)+z(H) 个输出位，含显式零与抵消零。
索引、状态为 i32，所有值统一用 f32 或 f64。Vulkan f64 要求 Float64 和 Int64。
单数组不超过 2³¹−1 字节，含拼接后的 n+m+1 个偏移。
独立端口、计数和状态须分开分配，在途保持存活且不外改。

三个单元素上游状态均可省略。装配状态 0 为成功，1 至 6 分别表示计数、偏移、
列号、数值、上游、容量失败。失败清空偏移和值、列号置 −1，输出计数 [0,1]，
成功空表为 [0,0]。每次提交可改变前缀、结构和值。单写者在输出行内有序插入，
无需额外装配工作区，转置每个上块行会重扫 J。长行插入最坏移动成本为二次。
[示例](../../python/taichi_forge/examples/graph/sparse_block.py)还在同图中先组合 A。
运行 `python -m taichi_forge.examples.graph.sparse_block --arch cpu`，
可加 `--eager` 普通调用或 `--archive block.tcm` 导出。

### 逐帧求解动态 CSR 方程

在 CPU、CUDA 或 Vulkan 上，用 `ti.linalg.device_csr_solve` 或 GraphBuilder 的同名方法
求解小型方阵系统 Ax = b。固定阶数 n 和条目容量。每次读取设备上的有效前缀、行边界、
列号、系数、右端项、可选初值和步数预算。可直接接收按行合并的输出，也可逐项读取
无序、含重复列的原始 CSR。完整存储矩阵，逐行按存储次序求和。

```python
# Allocate once. Use separate buffers for the seed, solution and workspace.
x, residual, work = (ti.ndarray(ti.f64, m) for m in (n, n, 4 * n))
status, steps = ti.ndarray(ti.i32, 1), ti.ndarray(ti.i32, 1)
ti.linalg.device_csr_solve(
    rows, columns, values, b, x, residual, work, limit, status, steps,
    extent=matrix, method="cg", preconditioner="jacobi", initial=saved,
    upstream_status=assembly, atol=1e-13, rtol=0.0,
)
ti.linalg.device_csr_matvec(rows, columns, values, x, product, verified,
                            extent=matrix, upstream_status=status)
```

* 默认 `method="cg"`、`preconditioner=None`。CG 和 Jacobi PCG 均要求调用方保证
  整个算子对称正定。Jacobi 每帧累加各行全部对角贡献并要求结果为正。
  正对角不能证明正定，遇到非正曲率会停止。非对称系统可选
  `method="bicgstab"`，保持无预条件，允许零对角。各方法均直接求原方程。
* 单系统还可选 `method="minres"`，默认无预条件。由调用方保证实对称、非奇异，
  允许不定和零对角。使用 Lanczos 递推及正交变换，工作区长 4n，块 MINRES 为 5n。
  暂时零更新计一步并继续核对真实残差。若尚未达标且仍有预算，
  遇到零旋转分母或无法继续生成方向时返回 6 并清零解和残差。
  数值异常仍返回 3。未提供奇异系统最小范数解。
* 除块因子外，均为独占存储的一维标量 ndarray。行边界长 n+1，列号和系数长度
  等于正容量。索引、DeviceExtent 状态和长度为 1 的 `limit`、`status`、
  `iterations`、可选 `upstream_status` 使用 i32。每个数组最多 2³¹−1 字节。
  浮点数组统一为 f32 或 f64。向量长 n，除上述 GMRES 和块 MINRES 外工作区长 4n，内容可覆盖。
  `initial=None` 表示从零开始。步数预算非负。
* 每次用实际写入的 x 重算 `residual = b - op(A)x`。成功要求二范数
  `||residual|| ≤ max(atol, rtol * ||b||)`。默认绝对容差 1e−5、相对容差 0。
  两者均可为零，非零时须舍入为当前精度的有限正正规数。初值、最后允许的一步和
  BiCGSTAB 的中间解都检查。一次完整更新计一步，中间解达标也计一步。
  未完成的失效更新不计，完成后发现 x 停滞的更新计入。
* 状态 0 表示收敛，1 表示用尽预算，均保留解和真实残差。2 表示行列、预算或
  有效输入数据非法，3 表示对角或曲率失效、迭代中断、停滞或数值异常，
  4 表示长度非法或上溢，5 表示显式上游状态非零，优先检查。状态 2–5 清零解和残差。
  后接乘法时将状态传给 `upstream_status`，只在回代成功时保存下一帧初值。
* 使用缩放二范数。次正规输入或中间量、检测到的非零乘积或商下溢以及非有限
  运算会保守拒绝。极端尺度下可能需要先缩放问题。舍入和融合乘加可能影响步数。
  一个设备写入者执行迭代，除上述 GMRES 外每步工作量与 n 加有效条目数成正比。无自动微分。
* AOT 用 `source_bindings` 命名全部数组和长度状态，准备一次后更新内容并提交。
  绑定保活到完成，主机读取或复用前等待。Vulkan f64 声明 `spirv_has_float64` 和
  `spirv_has_int64`，f32 无需这两项。

运行 `python -m taichi_forge.examples.graph.device_csr_solve --arch vulkan --archive solve.tcm`，
默认演示 f64 Jacobi PCG。可用 `--method cg`、`--method bicgstab` 或 `--dtype f32`，
将归档选项换为 `--eager` 可执行普通调用。

### 批量求解带逐列上下界的稀疏最小二乘

在下节的动态矩形批量目标上施加 lower ≤ x ≤ upper。每帧可独立修改约束、局部 CSR 和预算。可直接使用已有 CSR，或从 `device_coo_batch_to_csr` 接收 `states` 和装配状态。独立调用可省略 `upstream_status`。

```python
op = ti.linalg  # or a GraphBuilder
op.device_csr_batch_box_least_squares(
    offsets, columns, values, b, weights, lower, upper, x, gradient, scale,
    limit, status, iterations, error, shapes=shapes, states=states,
    mu=1.0, atol=1e-5, initial=saved, upstream_status=assembled,
)
op.device_csr_batch_matvec(
    offsets, columns, values, x, fit, verified,
    shapes=shapes, states=states, upstream_status=status,
)
```

沿用下节的行列容量、局部索引和精度。S 个槽、列上界 C 时，`lower, upper, x, gradient, scale` 及可选 `initial` 各有 S×C 项，`error` 有 S 项，全部与系数同为 f32 或 f64。所有数组使用独立的一维标量存储，每个数组不超过 2³¹−1 字节。每个槽只核验有效前缀，零权行也要合法。上下界和初值必须有限。下界超过上界为输入错误，相等则锁定该列。初值默认零，先投影到本帧区间。有效项数为零时始终投影零，全零权重且有结构项时仍从投影初值开始。

`gradient` 返回实存解的 g = JᵀW(Jx−b)+μx。对自由列取 gⱼ，触下界取 min(gⱼ,0)，触上界取 max(gⱼ,0)，锁定取零。`error` 为这些分量绝对值的最大值。每步核实可行性与 error ≤ atol，包括投影初值与最后允许一步。以示例首槽为例，直接截断得到 (1/2,11/8)，违反量仍为 3/8。继续优化得到 (1/2,3/2)，原始梯度 (−1,0)，违反量为零。

- 0 成功，1 用尽预算，两者均保留 x、g 和 error。仅回代状态 `verified` 为 0 才整段覆盖 `saved`。成功缩短时清尾，失败保留历史，更换槽身份前由调用方重置或重映射。
- 2 输入非法，3 数值故障或舍入停滞，4 计数或上溢异常，5 上游失败，6 停用。此时 x 和 g 清零，error 为 −1。x 和 g 尾部始终为零。`iterations` 记录尝试的更新次数。

适用于有界、尺度适中的小系统。一次派发覆盖整批，槽间并行。每槽用 C 项 `scale` 作为临时工作区，以对角上界缩放投影梯度，每步 O(m+n+有效项数)，不显式构造正规矩阵。仅支持固定正阻尼、正绝对容差和有限区间。沿用下节的数值保护、换绑及后端限制。

运行 `python -m taichi_forge.examples.graph.device_csr_batch_box_least_squares --arch vulkan --archive box_fit.tcm` 导出计划 `box_fit` 并连续执行限幅、锁定和解锁。

### 动态 CSR 无阻尼加权最小范数拟合

对实矩形 J、非负行权重 W 和右端 b，最小化 ‖√W (Jx−b)‖₂。
使用 `ti.linalg` 或 GraphBuilder 的同名方法。单组取槽数 P = 1。

```python
ti.linalg.device_csr_min_norm(
    offsets, columns, values, b, weights, x, scratch, metrics, limit, status, iterations,
    shapes=shapes, states=states, upstream_status=assembled,
)
ti.linalg.device_csr_batch_matvec(
    offsets, columns, values, x, fit, verified,
    shapes=shapes, states=states, upstream_status=status,
)
```

每槽容量为 R 行、C 列、E 个条目，均为正。所有槽的同类数组首尾相接，
传入互不重叠的一维紧凑标量 ndarray，单数组最多 2³¹−1 字节。提交完成前保持绑定存活且不并发改写。

| 每槽输入或输出 | 类型 | 每槽长度与含义 |
|---|---|---|
| shapes、states | i32 | 各 2，依次为 (m,n) 和 (有效条目数,溢出标记) |
| offsets、columns、values | i32、i32、浮点 | R+1、E、E，局部零基 CSR，允许乱序和重复列 |
| b、weights | 浮点 | 各 R，零权行不参与拟合 |
| x、scratch、metrics | 浮点 | C、3C、2，解、工作区及诊断 |
| limit、status、iterations、可选 upstream_status | i32 | 各 1，非负步数上限、结果状态、已走步数、上游状态 |

只读有效前缀。有效维度均为正，(0,0) 禁用。尾部解清零，工作区无保留语义。
浮点统一为 f32 或 f64，支持 CPU、CUDA、Vulkan。Vulkan f64 需 Float64、Int64，
导出须声明两项能力。不支持自动微分。改变输入数据、有效形状或步数上限可复用同一计划。
[示例](../../python/taichi_forge/examples/graph/device_csr_min_norm.py)在同图中装配 COO、求解并计算 Jx，
以 `verified == 0` 为消费条件。运行
`python -m taichi_forge.examples.graph.device_csr_min_norm --arch cpu --archive fit.tcm`，
将导出参数换成 `--eager` 可直接执行。

每槽一个工作项。零初值 CGLS 每次通过 J 和 Jᵀ 计算，单步 O(m+n+有效条目数)，
不存稠密矩阵或正规矩阵。按二的幂分别归一化 J、b、W，用标量恢复 x 的单位。
实际存储的 x 每步重新计算加权残差和 g = Jᵀ W (Jx−b)。
metrics 依次给出加权残差的二范数和 ‖g‖∞/‖g₀‖∞。初始梯度为零时比值为零。
比值不超过固定关键字 `rtol` 即停止。默认 f32 为 1e−5，f64 为 1e−12。
显式值须为零或能舍入到小于 1 的正正规数。非零残差也可能最优。

精确算术下方向均在有效行空间内，迭代解与零空间正交，收敛时得到欧氏最小范数解。
有限精度下仅适用于可分辨问题。相对梯度小不能保证病态问题的解精度或可靠判秩。
次正规值、极端相对尺度、抵消与迭代漂移可能导致精度损失或失败。见[缩放与停止](sparse_runtime_and_linear_algebra.zh.md#无阻尼稀疏拟合的缩放与停止)。

状态 0 才发布解。1 表示耗尽步数，保留最后一次检查的诊断并清空解。
2 输入非法、3 数值失败或迭代停滞、4 有效计数或溢出错误、5 上游失败、6 禁用，均清空解和诊断。
需要正阻尼或盒约束时，继续使用各自的专用入口。

### 批量求解行列数可变的加权阻尼最小二乘

在同一批内拟合多个独立小系统。槽数和存储上界固定，设备每帧可修改行列数、连接、贡献数、权重和预算。已有 CSR 可跳过装配，直接使用两个乘法或求解，独立调用可省略 `upstream_status`。原方阵入口仍传 `orders`，与 `shapes` 二选一。

```python
op = ti.linalg  # or a GraphBuilder
csr = offsets, columns, values
op.device_coo_batch_to_csr(
    raw_rows, raw_cols, contributions, *csr, assembled,
    shapes=shapes, ncols=C, states=source, output_states=states,
)
active = dict(shapes=shapes, states=states, upstream_status=assembled)
op.device_csr_batch_matvec(*csr, v, jv, forward, **active)
op.device_csr_batch_matvec(*csr, u, jtu, adjoint, transpose=True, **active)
op.device_csr_batch_least_squares(
    *csr, b, weights, x, gradient, direction, limit, status, iterations,
    mu=1.0, atol=1e-5, **active,
)
op.device_csr_batch_matvec(
    *csr, x, fit, verified, shapes=shapes, states=states, upstream_status=status,
)
```

每个参数使用互不重叠的一维标量 ndarray。S 个槽按下表连续存放，整块数组的长度为 S 乘以每槽长度，每块最多 2³¹−1 字节。索引、计数、形状、预算、状态和步数用 i32，浮点数组统一用 f32 或 f64。

| 每槽长度 | 数组与有效范围 |
| --- | --- |
| 2 | `shapes` 为 (m,n)，1 ≤ m ≤ R，1 ≤ n ≤ C，仅 (0,0) 停用。端口 `source` 和 `states` 分别为 COO 与 CSR 的 (有效数, 上溢标志) |
| K 或 M | K 个输入三元组，M 个输出列号及值。坐标从零起且相对本槽。重复位置按输入顺序累加，和为零仍占一项 |
| R+1 | 局部行偏移，前 m+1 项从 0 单调不减至 CSR 有效数。装配将末值延续到尾部 |
| R | `b, weights, u, jv, fit` 各一段，前 m 项有效 |
| C | `v, jtu, x, gradient, direction` 各一段，前 n 项有效。求解只另需一段方向工作区 `direction`，内容勿复用 |
| 1 | 每个状态数组、非负迭代上限 `limit` 和实际步数 `iterations` |

逐槽从零最小化 Σᵢ wᵢ((Jx)ᵢ−bᵢ)² + μ‖x‖²。权重非负，零权行仍核验所有有效输入。固定 `mu` 与 `atol`（默认 1e-5）按工作精度舍入后必须为正的有限正规数。每次用实存 x 重算 `gradient` 即 g = JᵀW(Jx−b)+μx，包含零步和最后一步。仅 ‖g‖∞ ≤ atol 时返回 0。空贡献和全零权重可在零步成功，数据残差允许非零。

求解状态 1 表示预算用尽，保留 x 与 g 供诊断。2 输入非法、3 数值故障或停滞、4 计数或上溢异常、5 上游失败、6 停用均清零二者。乘法遇非零状态清零输出。向量输出尾部总是清零，输入尾部忽略。装配沿用自身状态码，失败时写入 (0,1)，请传递装配状态。仅当 `verified` 为 0 时才覆盖整个历史列段，包括缩短后清零的尾部。槽的身份变更由调用方重映射或重置。

每个算子整批一次派发，槽间可并行，槽内串行。求解用共轭梯度按因子计算，每步 O(m+n+有效项数)，不构造正规矩阵。适合尺度适中、预算有界的小系统，次正规数、非有限运算和乘积下溢可能触发数值保护。支持 CPU、CUDA 和具备所需能力的 Vulkan。Vulkan f64 归档须声明 `spirv_has_float64` 和 `spirv_has_int64`。换绑保持布局、精度和独立存储，修改固定参数需重建计划。不支持自动微分。

运行 `python -m taichi_forge.examples.graph.device_csr_batch_least_squares --arch vulkan --archive fit.tcm` 可导出并运行计划 `fit`。用 `--eager` 替换归档选项可直接执行。

### 动态稀疏行的加权阻尼最小二乘

CPU、CUDA 和 Vulkan 上使用 `ti.linalg.device_csr_least_squares` 或
`ti.graph.GraphBuilder` 的同名同参数方法，最小化
`sum_i weights[i] * ((J x)[i] - b[i])**2 + mu * dot(x, x)`。
`mu` 直接传正则项系数。每次执行读取设备上当前帧的数据。

```python
import numpy as np
import taichi_forge as ti

ti.init(arch=ti.cpu, enable_fallback=False)


def put(data, dtype):
    buf = ti.ndarray(dtype, len(data))
    buf.from_numpy(np.array(data, np.int32 if dtype == ti.i32 else np.float32))
    return buf


offsets = put([0, 2, 2, 5], ti.i32)
columns = put([2, 0, 3, 1, 2], ti.i32)
values = put([1, -1, 1, 1, -2], ti.f32)
b = put([3, 5.25, 3], ti.f32)
weights = put([2, 1, 1], ti.f32)
nnz = ti.DeviceExtent(5).set(5)
limit = put([16], ti.i32)
x, g, p = (ti.ndarray(ti.f32, 4) for _ in range(3))
status, steps = (ti.ndarray(ti.i32, 1) for _ in range(2))
ti.linalg.device_csr_least_squares(
    offsets, columns, values, b, weights, x, g, p, limit, status, steps,
    extent=nnz, mu=1.0, atol=1e-5,
)
ti.sync()
assert status[0] == 0
print(x.to_numpy(), steps[0], g.to_numpy())
```

结果为 [−2, 1, 0, 1]。第二行为空，数据残差仍有 −5.25。
以 W 表示权重对角阵，最优性残差为 `g = JᵀW(Jx − b) + mu x`，本例中 g 为零。

* 沿用上述动态 CSR 约定，行数、列数、条目容量固定且为正。
  有效前缀按存储顺序累加，包含重复列。也可直接传入
  `device_segmented_coalesce` 的新边界、唯一列号、和及输出长度。
  零权行仍检查所有有效列号和系数。
* 所有数组均为互不重叠的一维标量 ndarray。行边界、列号、limit、status、
  iterations 和长度状态为 i32，其余统一使用 f32 或 f64。每行各有一个目标值 b 和一个非负权重，
  二者及有效系数均须有限。候选解 x、复算的梯度 g 和方向工作数组 p
  按列各分配一个元素。调用结束后 p 的内容不作为结果使用。
* 长度为 1 的设备数组 limit 给出非负迭代预算。从零开始，初始和每次更新后
  都用当前解复算 g，含最后允许的一步。收敛条件为 `max(abs(g)) <= atol`。
  固定参数 mu 和 atol 按数组精度舍入后须为有限正数，atol 默认 1e-5。
  iterations 和 status 长度均为 1，分别记录更新次数和求解状态。

| 状态 | 含义 | x 和 g |
| --- | --- | --- |
| 0 | 已收敛，含合法空矩阵和全零权重 | 可接收的候选解及梯度 |
| 1 | 预算用尽，未收敛 | 保留最后候选解和梯度供检查 |
| 2 | 边界、列号、系数、目标、权重或预算非法 | 清零 |
| 3 | 数值失效，如算术非有限或曲率不再为正 | 清零 |
| 4 | 有效长度非法或上游溢出 | 清零 |

仅状态 0 时接收解。后接 CSR 乘法时将状态传给 `upstream_status`，后续写回检查成功。
一次求解期间输入保持稳定，主机读取、复用或释放前须等待完成。AOT 导出时用
`source_bindings` 命名所有缓冲区及长度状态。运行时重置后原绑定失效。

单个设备写入者对正规方程执行无预条件共轭梯度迭代，以 Jp 的加权平方范数加上
mu 乘 p 的平方范数计算曲率。每步工作量随维数和有效条目数线性增长，不存储稠密矩阵、
正规矩阵或转置副本。适合尺度适中的小问题。病态、舍入或下溢可能限制精度，
应按梯度尺度设绝对容差。求解器不会自动改变阻尼或权重。不支持零阻尼或自动微分。

运行 `python -m taichi_forge.examples.graph.device_csr_least_squares --arch cpu --archive corrections.tcm`
查看换结构、关闭一行、条件写回及恢复。可换 `cuda` 或 `vulkan`，
把归档选项换为 `--eager` 可走普通调用。

### 动态稀疏最小二乘的限幅与锁定

在 CPU、CUDA 或 Vulkan 上，使用 `ti.linalg.device_csr_box_least_squares`
或 `ti.graph.GraphBuilder` 的同名同参数方法，给上述加权阻尼目标加上
`lower <= x <= upper`。一行 [1, 1]，目标为 3，权重与阻尼均为 1 时，
两个通道原本各出力 1。第一通道上限降为 0.5 后，第二通道补偿至 1.25，
目标值为 3.375。直接裁剪旧解得到 [0.5, 1]，目标值为 3.5。

```python
import numpy as np
import taichi_forge as ti

ti.init(arch=ti.cpu, enable_fallback=False)


def put(data, dtype):
    buf = ti.ndarray(dtype, len(data))
    buf.from_numpy(np.array(data, np.int32 if dtype == ti.i32 else np.float32))
    return buf


offsets = put([0, 2], ti.i32)
columns = put([0, 1], ti.i32)
values = put([1, 1], ti.f32)
b, weights = put([3], ti.f32), put([1], ti.f32)
lower, upper = put([0, 0], ti.f32), put([0.5, 2], ti.f32)
nnz = ti.DeviceExtent(2).set(2)
limit = put([32], ti.i32)
x, g, scale = (ti.ndarray(ti.f32, 2) for _ in range(3))
status, steps = (ti.ndarray(ti.i32, 1) for _ in range(2))
error = ti.ndarray(ti.f32, 1)
ti.linalg.device_csr_box_least_squares(
    offsets, columns, values, b, weights, lower, upper, x, g, scale,
    limit, status, steps, error, extent=nnz, mu=1.0, atol=1e-6,
)
ti.sync()
assert status[0] == 0
print(x.to_numpy(), g.to_numpy(), steps[0], error[0])
```

* 沿用上文 CSR、类型与寿命约定。有限上下界、可选的有限初值 `initial`、
  x、梯度及工作数组 `scale` 按列各分配一个元素，另给 `error` 分配一个元素。
  这些数组均与系数同精度。所有数组均为互不重叠的一维标量数组。两界相等即锁定，
  可锁在非零值。每次完成后可原地更新数据、边界和预算。
* 每次调用先将初值（默认零）投影到当前区间。有效前缀为空时直接取零向量
  的投影。预算为零时仍检查首个候选解。仅在状态为 0 时把 x 复制到独立的
  初值缓冲区。后接 CSR 乘法时把求解状态传给 `upstream_status`，成功后再写回。
* 用实际存储的 x 复算 `g = JᵀW(Jx − b) + mu x`。内点取 g，只触及下界取
  min(g, 0)，只触及上界取 max(g, 0)，锁定分量取零。各分量绝对值的最大值
  为误差。成功要求解可行且 `error[0] <= atol`，默认绝对容差为 1e-5。
  最优解的原始梯度可以非零，本例为 [−0.75, 0]。
* 预算用尽（1）保留最后检查的候选解、梯度与误差。非法数据或上下界颠倒（2）、
  数值失效（3，含舍入导致更新停滞且误差超限）、长度非法或上游溢出（4）
  将 x、梯度清零并置误差为 −1。所有失败帧均不可接收。
* 单个设备写入者执行投影梯度迭代。每列的对角缩放量从 mu 开始，每个条目
  贡献其绝对值乘行权重与该行条目绝对值之和。即使列号重复，仍可界定二次项
  的曲率。每步工作量随行数、列数和有效条目数线性增长，无需组装正规矩阵。
  适用于尺度适中的小型系统。病态问题可能收敛缓慢，舍入和下溢可能
  限制精度。应按梯度尺度选择绝对容差。

运行 `python -m taichi_forge.examples.graph.device_csr_box_least_squares --arch cpu --archive channels.tcm`
查看收紧、锁定、释放和失败恢复。可换 `cuda` 或 `vulkan`，
把归档选项换为 `--eager` 可走普通调用。

### 双精度稀疏装配与约束求解

从按行合并到 CSR 正向、转置乘法和两种求解，所有浮点输入、输出与工作区均可用
`ti.f64`。从双精度源上传数据。显式精度与 `default_fp` 无关。每个数组的字节数
须在有符号 32 位范围内。精度、维度、容量和求解标量随计划固定。Vulkan 需要
shaderFloat64 和 shaderInt64，导出时声明这两项能力，无需双精度原子加。

运行 `python -m taichi_forge.examples.graph.device_csr_f64 --arch cpu --archive constraints.tcm`，
或分别指定 `cuda`、`vulkan`。示例用 `fast_math=False`，取 μ = 1、atol = 1e−13。
前两行分别为 (1, 1) 和 (1, −1)，等权。第三行的 1、δ、−1 按序合成 δ = 2⁻³³，
该行参与乘法，求解权重为零。当目标首项从 1 + 3δ 切到 1 − 3δ 时，无约束解的
第二分量由 +δ 变为 −δ，非负约束下则落在零，真梯度为 +3δ。切回后该分量离开下界。
求解状态传给回代乘法，仅当回代成功才在设备上保存下帧初值。

## 稀疏布局 API

按workload选择布局及功能状态见
[稀疏布局选择指南](sparse_layout_selection.zh.md)。
物理operator与solver选择见
[物理稀疏算子与求解器选择指南](physics_sparse_solver_selection.zh.md)。
构造、求解、生命周期和后端表见
[稀疏 runtime 与线性代数](sparse_runtime_and_linear_algebra.zh.md)。

### `SNode.hash(...)` 和 `FieldsBuilder.hash(...)`

位置：SNode 和 FieldsBuilder API。

固定容量 hash SNode 布局。

```python
x = ti.field(dtype=ti.f32)
root = ti.root.hash(ti.i, dimensions=1024, expected_active=128)
root.place(x)
```

签名：

```text
hash(axes, dimensions, *, max_active=None, expected_active=None,
     capacity=None, hash_load_factor=None)
```

参数：

| 参数 | 含义 |
| --- | --- |
| `axes` | 此 SNode 覆盖的 axis。 |
| `dimensions` | 逻辑尺寸。 |
| `expected_active` | 预期活跃元素数；capacity 从 load factor 推导。 |
| `max_active` | `expected_active` 的兼容别名；它是调尺输入，不是活跃 entry 的硬上限。 |
| `capacity` | 显式物理 capacity。 |
| `hash_load_factor` | per-node load factor 覆盖。 |

局限：

- `expected_active`、`max_active`、`capacity` 必须且只能提供一个。
- `expected_active` 与 `max_active` 用于推导 table slots；只有最终物理 table
  capacity 是硬边界。
- 公开支持后端为 CPU、CUDA、Vulkan。
- capacity 在 JIT 前固定；没有自动 grow / rehash 路径。
- `hash` 不支持挂在 `quant_array` 或 `bit_struct` 等 quantized layout 下。
- 稀疏或复杂 child layout 进入生产前应在目标后端单独验证。

参考：[Hash SNode](hash_snode.zh.md)。

## CLI

### `ti cache warmup script.py [-- script-args...]`

位置：Forge CLI。

用 offline cache warmup 模式运行一次 Python 脚本，使后续相同 arch、driver、编译选项
和源码 hash 的运行可以复用编译产物。

局限：

- warmup 不会让后端产物跨 arch 兼容。
- 只有可安全复用的 frontend/source cache 状态会共享；backend artifact 仍按后端和
  编译配置隔离。

参考：[编译与缓存说明](cache_compile.zh.md)。
