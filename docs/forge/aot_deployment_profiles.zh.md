# 选择 AOT 部署产物

[English](aot_deployment_profiles.en.md) · [SDK API 与资源合同](aot_sdk.zh.md)

在生产应用包时选择产物格式，它决定后端编译在哪一端发生。数值优化设置、Graph
结构、provider 支持范围和资源所有权是另外的选择。

## 选择目标配置

| 目标 | 公开 `artifact_format` | 既有编码／兼容旧名 |
| --- | --- | --- |
| x64 CPU（x86-64） | `x64-bitcode` | `bc` |
| arm64 CPU（AArch64） | `arm64-bitcode` | `bc` |
| CUDA | `cuda-bitcode` | `bc` |
| x64 CPU／CUDA，共享 helper 单元 | `x64-bitcode-library`／`cuda-bitcode-library` | `bc-library` |
| CUDA PTX／机器码 | `cuda-ptx`／`cuda-cubin` | `ptx`／`cubin` |
| Vulkan SPIR-V | `vulkan-spirv` | Vulkan 上省略格式参数 |
| 可移植数值库 | `unified-bitcode-library` | `unified-bc-library` |

`ti.aot.Module` 与 `ti.aot.export_package` 均接受这些名称。设备限定名称必须与导出
目标一致，不会自动切换后端或启用跨架构编译。旧名继续有效，归档标记、缓存身份和默认
编译选项保持不变；切换别名可以复用同一包缓存。直接检查归档时，仍读取既有编码和目标
元数据。

CPU bitcode 使用本机目标的数据布局和已降低的 runtime ABI。`x64` 指 x86-64，不是
32 位 x86；目前没有 x86 后端。`arm64-bitcode` 对应既有本机 arm64 路径，不表示可以
从 x64 交叉编译。共享 bitcode 库目前仅支持 x64 和 CUDA，因此暂不提供
`arm64-bitcode-library`。架构名不能替代归档中的平台、ABI、能力及 runtime 兼容约束。

设备 bitcode 仍需消费端执行 LLVM 编译；PTX 将这部分工作移到导出端，但仍需驱动
编译；cubin 进一步将汇编移到生产端。Vulkan 导出 SPIR-V，驱动负责创建 pipeline。
Unified bitcode 在目标降低前捕获逻辑 IR，消费端恢复它并按允许的后端编译。当前统一
捕获及消费目标集合为 x64／CUDA／Vulkan，这个名称不承诺所有操作都支持任意设备。
详见 [IR 生命周期调查](aot_format_ir_lifecycle.md)。

通用 CPU/CUDA 默认仍为 bitcode。固定 CUDA 部署已验证目标设备时，可以用 cubin
将应用编译移到生产端；部署需求更适合 PTX 的目标合同时，仍可选择 PTX。显式声明
部署目标，不把生产机器上的 GPU 当成包的目标规范。目标兼容性及加载检查详见
[SDK 格式合同](aot_sdk.zh.md)。

cubin 消费端不需要汇编器。生产端需要支持所选目标及生成 PTX 的外部 NVIDIA
`ptxas`，通过 `TI_CUDA_PTXAS_PATH` 或 `PATH` 配置。包没有隐式 PTX fallback。
标准 CUDA runtime 仍需初始化自己的执行模块，并使用 LLVM 完成 bootstrap，
因此应用改为 cubin 不会消除全部初始化和驱动成本。

## 保持一个应用模块

属于同一 TCM 的应用入口使用同一个生产端 `Module`。例如，在 CUDA Program 中
已经构建好 `solve_graph` 与 `render_graph` 后：

```python
# 应用自己的配置；120 表示本次部署的 GPU 目标。
deployment = {"artifact_format": "cuda-cubin", "cuda_compute_capability": 120}

module = ti.aot.Module(
    artifact_format=deployment["artifact_format"],
    caps=[f"cuda_compute_capability={deployment['cuda_compute_capability']}"],
)
module.add_execution_plan("solve", solve_graph, snapshot_state=True)
module.add_execution_plan("render", render_graph, snapshot_state=True)
module.archive("geophys.tcm")
```

各 Graph 仍须满足普通 execution-plan 导出合同；适用时通过命名绑定接收外部数组，
只快照归属于导出模块的状态。多个入口不会自动耦合其仿真状态或合并提交。

组合导出期间，保持各入口的源 Graph、Field 根及其应用 owner 存活，直到最终
`archive()`／`save()` 完成。不要在导出一个入口后立即关闭其 renderer／solver，
再创建另一个入口：关闭操作可能销毁 Field 根，后续对象复用同一 tree ID 时已是
不同代次与布局，不能成为同一模块的旧根状态。使用应用自己的 `ExitStack` 或
`try/finally` 在归档后统一退休，失败时也清理；保持共享根的初始快照一致。

上述 deployment 字典是应用数据，不是新的 Forge 解析器或 runtime API。应用清单
可以记录后端、格式、所需目标、产物哈希、入口参数和依赖配置；Forge 校验 TCM 中
权威的目标与 launch metadata。依赖解析和调用准备放在重复执行循环之前。

保持包归属清楚：

- `taichi-forge-runtime` 持有原生核心及其 runtime 支持文件。
- 应用持有宿主接口、文档、资产及应用 TCM，不复制 Forge 原生核心，也不另造
  一份 runtime TCM。
- 厂商库和 Python 依赖按应用的依赖配置独立安装；`ptxas` 等仅生产端需要的
  工具不属于消费端包内容。
- 通用 SDK 对未见过的场景仍需特化时，使用独立安装的 `taichi-forge` 前端。
  固定 TCM 覆盖其声明的入口和静态配置。

## 分别验证成本与行为

### 新场景与执行实例的复用边界

把场景输入和静态特化分开：同一容量、布局、类型和算法配置内，应用可以导出
输入上传入口，更新初值、系数和 active counts，然后重放已有 solve 计划。复用
`ExecutionPlan` 只复用描述；`prepare_execution()` 仍为该实例建立私有计划资源。
Field 根属于加载的 `Module`，同一模块中准备两份计划不会复制其 Field 状态。
需要独立 Field 场景时，分别加载模块；计划描述可复用，资源 owner 必须独立。

```python
first = runtime.load_module("engine.tcm")
plan = first.execution_plan("solve")  # 冷阶段读取一次
second = runtime.load_module("engine.tcm")
solve_a = first.prepare_execution(plan, arguments_a)
solve_b = second.prepare_execution(plan, arguments_b)
# 应用通过各模块导出的上传入口设置数据，然后重复调用 solve_a / solve_b。
```

容量、类型、静态材料或 preconditioner 改变时，由 SDK 验证是否仍符合该部署
入口；不能只因参数名字相同就复用旧计划或旧地址。超出布局应在上传前拒绝，并
选择另一份合资格产物或进入已有 JIT 特化路径。输入上传入口及其完整性校验由
应用定义，Forge 不从初始快照推断任意场景导入协议。

Windows CUDA 的补充资格使用已安装的 compiled-host SAP 接口：同容量两个/一个
接触、不同初值与系数复用同一 Graph，未重新编译 kernel；改变 preconditioner
建立新的特化，容量不匹配的 image 在上传前拒绝。runtime-only 消费者禁止导入
DSL、NumPy 和 GeoPhys 私有模块，使用同一 TCM 的两份独立模块、显式上传入口
及同一计划描述，验证状态隔离、数据更新和关闭一个模块后另一个继续执行。
这项是前向 SAP 资格，不新增 SAP 自动微分、跨实例代码注册共享或其他平台声明。

### 测量项目

比较格式时保持场景、数值设置、目标和 Graph 结构一致，分开测量：

1. Graph 构建、导出、归档生成。原生格式将部分工作移到归档阶段，这些仍是
   生产端编译成本，需要如实计入。
2. runtime 初始化、模块加载、各入口准备。冷对照使用各自独立的空驱动缓存；
   同进程第二模块的结果单列。
3. 应用正常调用次序下的 host 提交及提交到完成时间。调用次序、电源或调度状态
   不同会影响短时测量；两种时间都不能直接当成 GPU kernel 执行时间。
4. TCM、wheel、安装字节及进程/设备内存。TCM 条目压缩后，即使 TCM 变小，外层
   wheel 也可能变大；代码变小不意味着运行内存按同样比例减少。

验证输出、参数更新、独立模块状态和退休。可微入口需导出并实际测试其反向 kernel
及梯度绑定；产物格式不会为缺少伴随的操作生成导数。外部 provider 依赖另行验证。

Windows RTX 5090 资格包含同模块中的固定四接触 SAP solve 与两箱 compute-render
入口，分别使用 BC、PTX 和 sm120 cubin；同一安装批次也验证了独立/借用 runtime
中的小型普通与可微混合计划。这些结果覆盖上述路线，不代表所有 solver/material/
renderer 组合或其他部署设备均已通过。

格式选择不修改全局 JIT 默认。如果同时调整 `compile_options`，需在目标后端
独立验证这项变化；省略的导出选项沿用现有 Program/kernel 设置。
对于 `unified-bc-library`，独立 Runtime 在 prepare 时默认使用 `balanced` 档位。
在 `ti.init`、Kernel 或导出时显式指定档位可以覆盖该默认值。包按入口保存解析后的
档位和简化迭代预算，包括显式指定只迭代一次的情况。

### CUDA 上的实验性精确乘积

在 CUDA 上加载 `unified-bc-library` 前设置
`TI_AOT_EXPERIMENTAL_EXACT_PRODUCTS=1` 即可试用，默认关闭。
每个已加载模块及其存储实例沿用加载时的设置。对照时可取消该变量或设为
`0`，再加载同一份产物。

当两个整数来源的操作数合计只需 24 位或更少有效位时，Prepare 可用 FP32
精确计算原 FP64 乘积。输入类型本身就可以提供依据，Prepare 已固定的形状也可
用于缩小范围。首版覆盖直接写入字段或数组、返回或比较的乘积。
使用 `fast_math=False` 时，如果私有 FP64 累加器的初值取自字面常量或标量参数，
之后逐项加入的都是可精确表示的整数乘积，Prepare 也可缩窄这些乘法。混合表达式保留原有的
融合乘加选择。两个从 FP16 扩宽的操作数相乘时，若结果只用于浮点比较，
比较无法观察 NaN 的载荷，也可使用 FP32。乘积随后扩回 FP64，后续累加仍按
原精度执行。建议在实际规模下测量准备耗时和暖态完整步耗时。这项实验适用于
统一产物的 CUDA 消费路径。

## CPU 和 CUDA 专用包

设备 bitcode、PTX 和 cubin 包的 `aot_metadata.json` 采用 schema 23。旧版 LLVM
专用包需要使用配套的生产端重新导出。通用 bitcode 库沿用自己的格式。

每个 `code.tcm` 内的 `metadata.tcb` 分别保存有序签名、Graph 访问效果和任务模板。
入口独立引用三张表，保留各自的任务符号、顺序、树依赖和寄存器限制。打开包时
校验二进制摘要、全部表内引用和资源依赖。按入口查询时才组装完整的调用记录，
范围调度检查只需要任务信息。共享 ABI 不会合并可执行代码，也不会绑定模型资源。

## Vulkan 专用包

独立的 `vulkan-spirv` 包在自身的 `code.tcm` 内保存入口、资源契约和着色器代码。
部署时复制完整包目录。Produce 生成 SPIR-V，Prepare 仍可根据实例绑定折叠参数、
复用已特化的代码，并由设备驱动创建管线。

下表说明 `ti.aot.export_package` 的使用边界。

| 路径 | 可以使用 | 仍需满足的条件 |
| --- | --- | --- |
| 公开 kernel | 标量、向量、矩阵、结构体、ndarray | 数组须声明元素类型与秩。组件捕获尚不支持自动微分和带梯度的数组参数 |
| 图形资源 | 采样纹理、存储图像、加速结构 | 按目标声明相应设备能力。光线查询要求设备支持 |
| 公共函数 | 显式 `@ti.real_func` 和可保留的类型化 helper | 可传数值、完整 ndarray、采样纹理、存储图像和加速结构。纹理集合仍在入口绑定 |
| Graph 与实例 | 记录和回放已导出入口、更新活参数，同一包构造多个模型 | 资源绑定和生存期须匹配各自的实例。静态选择须在导出时可确定范围 |
| 增量导出 | 整包复用，以及启用离线缓存时的合格入口对象复用 | 源码、资源契约、目标和编译配置参与判定。包内共享着色器片段不保证修改函数体后所有调用者都能复用 |

Vulkan JIT 和专用包的 `@ti.real_func` 可以转发 `ti.types.texture`、
`ti.types.rw_texture` 和 `ti.types.acceleration_structure`。嵌套函数使用入口
传入的实际绑定。存储图像的维度、格式和 mip 层必须匹配。对同一个绑定做深度
比较与普通过滤采样会报错。设备仍需具备所用图形能力。

同时启用 `build_cache` 和离线缓存时，一个入口可以直接或通过未改动的中间函数
调用多个纯标量 `@ti.real_func`。Produce 按模块和限定名区分函数，即使两份实现
最初完全相同，也可以分别修改。只改独立计算表达式时，每个改动的函数按编译
配置编译一次。每个缓存入口只链接自己需要的替换，连续修改时会保留上次的替换。
只改注释时可复用已有对象，缺失的函数对象可以单独补编。
当目标着色器已导入 `GLSL.std.450` 时，链接器可复用该指令集处理
`ti.sqrt`、`ti.abs`、`ti.sin`、`ti.cos` 等受支持的标量计算。

链接前检查签名、资源契约和依赖，链接时保留调用方的常量并校验每个改动的
SPIR-V 模块。签名变化、调用已内联、依赖不明确或原入口对象缺失时，按需重建
受影响的入口。定位替换所用的函数标识只留在生产缓存，部署不需要该缓存。

函数内可以使用条件分支、串行 `range` 和 `while` 循环、`break`、`continue`、形状查询、
数组读写和后端支持的原子操作。嵌套调用保留调用方的描述符路径。同一个函数
绑定到不同路径时，可能生成多份 SPIR-V 函数。

当结果按原顺序直接返回时，Produce 可以把尾递归（例如
`return fold(a, n - 1, acc + a[n - 1])`）转成循环。互递归函数共用一个循环，按状态选择函数体。
参数不同时，编译器按类型分配值槽，并保持每个调用点的参数顺序。返回布局不同
时，私有栈保存各层的返回位置，调用者按被调函数的类型取出结果。递归调用可重排或合并
完整 ndarray，例如 `return walk(b, b, n - 1)`。按实际可达的绑定组合生成状态，
每个状态保留各自的数组形状和读写效果。为限制着色器大小，含 N 个资源描述符参数的函数
在一次递归展开中至多生成 1 + N² 种绑定状态。着色器无需递归调用。

如果每层只把一个 `i32` 返回值与标量参数或常量做同一种加法、乘法或按位异或，
例如 `return n + sum_to(n - 1)`，编译器可用循环累积结果。

单个顶层自调用还可以在返回后执行浮点计算或写入资源。多个 `i32` 参数
可以分别按各自的非零常数步长递增或递减，其余标量和数组绑定保持不变。编译器用第二个
循环倒推每一层的计数器，按返回顺序执行直线代码，无需保存调用栈。例如
`v = fold(src, dst, n - 1) + src[n - 1]` 后可以写入 `dst[n - 1]` 并返回 `v`。
无返回值函数也可以用 `return` 提前退出。严格浮点模式下保留逐层加减的舍入。
如果需要保留递归前的读值或分叉调用，Vulkan JIT、专用包的 Produce 和统一包
的 Prepare 还可以使用私有栈。编译器保存参数及返回后仍要用的私有标量和
定长向量、矩阵，恢复调用者的数组绑定。局部向量的下标可在运行时确定。
只有一个返回位置时无需逐层保存它。如果没有其他值需要保存，只记录调用深度。
默认情况下，编译器按每个线程、每组递归函数约 4 KiB 的私有存储目标估算可挂起的层数，
至少保留 64 层。每层只保存一个 32 位值时可以挂起 1,024 层。若有两个返回位置
并共用两个 32 位值的存储列，每层再加一个返回位置，共可挂起 341 层。
驱动实际分配的空间可能不同。超限时，同步会报告该组的层数上限。
应丢弃本次调度的输出，之前的写入不会回滚。上述无栈循环不受此深度限制。
即使其他分支需要挂起，编译器能确认原样返回同一类型结果的尾调用
也可以沿用当前返回位置，无需额外占用一层。串行 `range` 和 `while` 循环内可以挂起递归调用，返回后从当次
迭代中调用点的下一条语句继续执行。不能跨调用保存指针或共享分配。
统一数值单元可共同记录互递归函数，支持无返回值、单个标量和有序的数值元组。
消费端按后端降低。

用 `ti.init(arch=ti.vulkan, vulkan_stack_limit=8192)` 给每个线程的每组递归函数
设置 8 KiB 预算。参数单位是字节，`0` 使用默认策略。正值按估算的每层字节数
向下取整，此时不再保底 64 层。例如只保存一个 `f32` 时，8 KiB 能容纳 2,048 层。
连一层都放不下会在编译时报错。无栈路径不占用该预算。

- JIT 编译和 `vulkan-spirv` 导出使用当前程序的配置。也可以在初始化前设置
  `TI_VULKAN_STACK_LIMIT`，显式参数优先。更换预算后需重新导出专用包，
  运行时无法修改已有着色器的私有数组长度。
- 统一包在 Vulkan Prepare 阶段生成着色器。独立进程应在创建编译器前设置
  `TI_VULKAN_STACK_LIMIT`，借用当前程序的运行时沿用其配置。
- 改变预算会改变 Vulkan 编译缓存键。驱动的私有内存开销和并行度可能随之变化。

普通 Vulkan JIT 可以在真实函数中访问稠密 Field。导出时可以把已声明的模型资源
转成显式参数。启用 Vulkan 稀疏支持时，普通 JIT 和低层 `ti.aot.Module` 的
真实函数可以读写 pointer、bitmasked、hash 和 dynamic 字段，查询或变更哈希项的
活跃状态，向动态列表追加元素、查询长度或清空列表。
嵌套调用的拓扑变更会使相关的缓存列表失效。稀疏遍历仍由 kernel 发起。

定义包可以通过 `ResourceScope` 把模型字段放在 pointer 或其 bitmasked 子节点上。
`vulkan-spirv` 允许常量轴长和有限的正整数候选集。可以声明
`scope.static("rows", choices=(3, 257))`，把 pointer 的形状写成
`(self.rows, 5)`，对应字段写成 `(self.rows * 2, 10)`。Produce 为所需布局生成
对应入口，模型构造时选择布局。增加候选项可能增大包体。字段形状按轴校验，
例如 `(3, 5)` 的 pointer 下接每轴长度为 2 的 bitmasked 节点，字段形状应为
`(6, 10)`。每个模型根据可选字段选择自己的布局，独立管理活跃单元和数值。
运行时利用字段读取入口定位树，按需为数值入口绑定实例，多个实例共享已特化的代码。
根 pointer 的各轴可分别使用常量、有限静态选择或 `scope.dim` 声明，支持
`i`、`j`、`k`、`l` 的有序子集（如 `ti.ik`）。例如可以同时声明 `scope.dim("rows")`
和 `scope.dim("cols")`，把 pointer 形状写成 `(self.rows, self.cols)`，
对应字段写成 `(self.rows * 2, self.cols * 2)`。同一静态布局下的所有网格
尺寸共享代码。kernel 和真实函数中的字段 `.shape` 读取实例的实际形状。

根 pointer 下可以逐层放置 bitmasked 块，字段放在最内层。各层可以引入新轴，
也可以拆分已有轴。字段按轴名顺序排列，只保留实际使用的轴，同轴长度相乘。
例如，`self.blocks = ti.root.pointer(ti.k, self.cols)` 下放置
`self.blocks.bitmasked(ti.i, self.rows)`，字段形状为 `(self.rows, self.cols)`。
此布局也适用于 x64 和 CUDA 的统一包。
每层的轴长可以独立选择常量、有限静态值或 `scope.dim`。例如外层块为
`(self.h, self.w)`，内层为 `(self.x, self.y)`，对应字段形状写成
`(self.rows * self.h * self.x, self.cols * self.w * self.y)`。
字段类型、成员偏移和最内层单元大小在导出时确定。若子块尺寸可变，绑定时从内到外
计算对齐后的各层步长，包括每层独立的活跃掩码。旧版可变子块包需要重新导出。

实例在构造时确定各轴长度，按需分配槽位、数据池和遍历列表。着色器从根缓冲区
长度取得槽位总数。除物理轴 `i` 外，每个可变轴在槽位表末尾占 4 字节。
子块尺寸可变时，每层另用两个 4 字节整数记录单元数和对齐后的块步长，绑定时一次写入。
每块的活跃掩码按每 32 个单元一个字向上取整，停用 pointer 时清除整块内容。
该路径要求独立的确定性槽位分配和零值单元。轴长必须为正，分配须满足着色器
寻址及设备缓冲区限制。

`vulkan-spirv` 也允许直接在根 bitmasked 节点、固定容量哈希表或动态列表上放置字段。
例如，`self.table = ti.root.hash(ti.i, 64, capacity=8)` 对应形状为 `(64,)` 的字段，
`self.queue = ti.root.dynamic(ti.i, 16, chunk_size=4)` 对应形状为 `(16,)` 的字段。
这些节点的轴长、`capacity`、`expected_active`、`max_active` 和 `chunk_size`
可以使用常量或由 `scope.static` 正整数选项计算。比如声明
`scope.static("slots", choices=(64, 256))` 后使用 `capacity=self.slots`。
按模型和目标设备选择候选值。每个存储组只根据自身依赖的选项选择物理布局。
哈希掩码和列表步长已经编进着色器，不能直接用 `scope.dim` 改变它们。
`hash_load_factor` 使用数值字面量。
各实例独立维护列表长度和哈希表占用情况。即使没有直接索引字段，
`ti.append(self.queue, [], value)` 和 `ti.length(self.queue, [])` 也会绑定所属字段组。
超出容量时同步会报告错误。`deactivate_all()` 可在录制的 Graph 中重放。

每个分组可以独立维护一个列表，父节点可以是 pointer、hash 或 bitmasked。
例如，先声明 `self.bins = ti.root.pointer(ti.i, self.rows)`，再声明
`self.queue = self.bins.dynamic(ti.j, 8, chunk_size=2)`。列表沿一个独立的新轴展开，
字段形状为 `(self.rows, 8)`。追加和查询长度时传入分组索引。各组容量固定，
根 pointer 可使用 `scope.dim("rows")`，不同组数共用一份布局。

分组下还可以继续放置哈希表和 dense 数据块，可引入新轴或拆分已有轴。例如，在上述
`self.bins` 下声明 `self.cells = self.bins.hash(ti.j, 8, capacity=4)`，
再声明 `self.lanes = self.cells.dense(ti.k, 2)`。字段形状为
`(self.rows, 8, 2)`，每组最多同时保存四个键，每个键有两个值。
遍历时按物理槽数预留列表空间，返回的是逻辑键。逻辑坐标展平后必须能用
一个 32 位无符号整数表示。用旧版导出的嵌套哈希包应重新导出。

在 `vulkan-spirv` 包中，kernel 的并行循环可以直接或间接调用声明
`ti.simt.block.SharedArray` 的 `@ti.real_func`。除了固定尺寸，函数还可以用
已声明的不可变模型维度，例如 `(2, self.scratch + 1)`。Produce 沿调用链将尺寸
表达式绑定到入口的标量参数。Prepare 按实例求值并检查设备共享内存上限。
同一着色器内多次调用同一特化函数时，同一声明只分配一次。不同入口各自安排分配编号。

组内所有线程须按相同顺序到达屏障。使用模型尺寸时，并行调度留在 kernel 中。
串行调用、依赖线程数据的尺寸和递归传递这类分配都不支持。

Produce 在包内共享内容相同的 ABI 与调度记录、按指令边界切分的声明段，以及顺序
相同的着色器片段引用。每个任务保留自己的名称和有差异的常量。加载时按需还原原始
SPIR-V 字序列。Prepare 仍按各实例的特化值和资源绑定处理，无需其他目标包。
