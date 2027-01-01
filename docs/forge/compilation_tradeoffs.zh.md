# 编译与高级优化权衡

[English](compilation_tradeoffs.en.md)

> 适用范围：当前源码文档。请按安装版本核对[版本与安装说明](index.zh.md#版本与安装)。

下文 CPU O1 策略、嵌套反向 AD 清理（含 Vulkan 求导前准备）与 CPU/CUDA 零维矩阵赋值属于
[待发布源码修复 F070-3–F070-6](pending_fixes.zh.md)，已发布的 0.7.0 包尚未包含。

本文说明如何缩短 Taichi Forge 冷编译，同时避免悄悄牺牲生产吞吐、数值可信度或
自动微分覆盖。缓存与复用机制见[编译与缓存说明](cache_compile.zh.md)，完整 Forge
配置清单见 [Forge options](forge_options.zh.md)。

## 默认快速编译，按需选择运行期优化

Python `ti.init()` 默认使用 `compile_tier="fast"`、`advanced_optimization=False`。
默认配置兼顾首次出结果的时间和编译后每次运行的成本。例如，CPU 的 `fast` 保留 LLVM O1。
评估一项优化是否适合默认启用时，应同时测量短任务、频繁产生新特化的任务，以及反复复用
同一特化且能从中获益的任务。如果需要运行很多次才能收回编译成本，可由这类应用显式启用。
哪个档位运行最快取决于具体 kernel 和后端。

| 使用需求 | 初始化配置 | 选择依据 |
| --- | --- | --- |
| 日常开发、短任务、频繁产生新特化 | `ti.init(arch=ti.cuda)` | 保留默认 `fast`，先控制冷编译成本 |
| 长时间重复执行的仿真或渲染 | `ti.init(arch=ti.cuda, compile_tier="balanced")` | 开启高级 IR 优化并保留配置的后端优化等级；先比较实际运行时间 |
| `balanced` 后仍有可验证收益的热点 | `ti.init(arch=ti.cuda, compile_tier="full")` | 进一步允许高级全局简化迭代到不动点；不自动覆盖显式选项 |
| 只尝试高级 IR，保留快速后端编译策略 | `ti.init(arch=ti.cuda, compile_tier="fast", advanced_optimization=True)` | 将高级 IR 的作用与后端优化等级分开评估 |

这些初始化选项也可用于 `ti.cpu`、`ti.vulkan`；收益与成本必须分别测量。
每次启动选择一种配置，在创建字段和编译 kernel 前调用 `ti.init()`。
`advanced_optimization=True` 是受支持的独立开关：与 `fast` 组合时，LLVM 仍按 fast
策略选择等级，Vulkan 仍跳过外部 SPIR-V optimizer。它不等同于 `balanced`。
显式传入 `advanced_optimization=False` 时，`balanced/full` 也不会强行打开它。

Vulkan 的各编译档位（含默认 `fast`）都会优先使用设备原生的 `f32` 缓冲区原子
min/max。需要软件原子操作、且支持子组算术的设备，可以在子组内合并对同一标量字段的更新。
适用条件是循环范围静态已知且至少迭代 65,536 次，工作组至少有 32 个线程，
每次迭代无条件执行这一处原子操作，旧值没有被使用，任务也没有其他原子操作或对目标的访问。
归约只需一次派发，无需临时缓冲区。遇到有符号零、次正规数、无穷或 NaN 时，
相应子组沿用逐线程原子操作，保留设备对这些值的处理方式。

在当前源码的 CPU 后端，`full` 配合高级 IR 优化还会把嵌套循环中按值传入的顶层标量参数
提到内层循环之前。依赖这些参数的循环不变表达式也可以随之外提，例如光线步进中由视角计算的
正弦和余弦。每次 kernel 调用使用本次传入的参数。全局内存缓存由独立选项
`cache_loop_invariant_global_vars` 控制。

高级优化的**总编译成本不一定更高**。LICM、CSE、CFG 和代数化简需要时间，但精简后的
IR 也可能减少后续 LLVM、代码生成和驱动编译工作。当前管线已减少重复扫描，并限制
`balanced` 的全局简化批次；不能沿用旧版本的开销估计，也不能从少量小 kernel 推断
所有大规模静态展开都便宜。`full` 允许更多优化工作，并不保证比 `balanced` 更快。

选择时分别记录冷编译、首次执行和关闭 profiler 后的稳态完整步骤；改变配置后复核
状态、梯度和应用误差要求。浮点求值顺序及原子累加顺序可能变化，不能只看速度。
若额外编译成本为 ΔC、每步节省 ΔT，且两者都为正，约需 ΔC / ΔT 步才能回本。
使用 offline cache 可以减少后续相同配置的重复编译，但首次缓存未命中仍有这项成本。
`ti.compile_profile()` 可导出分阶段记录；父子事件存在包含关系，不能直接全部相加。

基准报告应分别标明“默认配置”和“显式调优配置”，记录完整选项；默认配置的比较不代表
该实现所有配置中的最佳运行性能。局部 kernel 档位的继承边界见下文。

## 推荐决策顺序

生产环境建议按以下顺序决策：

1. 先保证正确性、内存安全和后端结果一致性。
2. 再保证工作负载真正关心的稳态吞吐和延迟。
3. 优先通过 cache、预编译和局部 compile tier 降低冷启动。
4. 只有在有测量依据时，才把关闭大类优化作为诊断或明确的部署 profile。

不要只比较首次启动时间。一次节省 30 秒、但让长时间仿真慢 10% 的设置通常得不偿
失；同一设置对短命令行工具或高频 edit-run 开发循环却可能合理。

## 各配置并不等价

| 配置 | 作用范围 | 主要收益 | 主要代价或风险 |
| --- | --- | --- | --- |
| `offline_cache=True` | 相同后端与编译配置 | 后续进程可免去未改变产物的重复编译 | 首次运行仍需编译；源码、shape、layout、后端或进入 key 的配置变化都会 miss |
| `ti.compile_kernels(...)` | 指定 specialization | 把编译移到热循环前 | 不会减少编译工作量；参数必须有代表性 |
| `compile_tier='fast'` | Python `ti.init()` 默认，或 `@ti.kernel(opt_level='fast')` 指定的单 kernel | CPU 使用 LLVM O1 保留基本运行期优化，CUDA/AMDGPU 使用保证正确 lowering 的 O1 下限，SPIR-V 跳过 optimizer | 可能降低 kernel 吞吐并改变浮点舍入；必须测稳态工作负载 |
| `compile_tier='balanced'` | 显式选择的 Program 或单 kernel | 面向生产的折中；LLVM/SPIR-V 保持配置的优化级别 | 增加优化工作；总编译耗时取决于后续 IR 是否缩小 |
| `compile_tier='full'` | Program 或指定 kernel | 默认 global IR cap 未显式改动时，允许全局简化迭代到 fixed point | 可能增加编译时间而没有额外运行收益；用于已测量的热点 |
| `advanced_optimization=False` | 大范围 Taichi IR pipeline | 可显著缩短病态 IR 简化，也可隔离 optimizer 故障 | 成组关闭高级 LICM、whole-kernel CSE 和全局 CFG 优化；基础简化、嵌套反向 AD 的局部清理与 fast LLVM 局部 CSE 仍保留 |
| `debug=True` 及越界/AD validation | Program | 更强诊断与安全检查 | 改变生成代码和运行成本；debug 与 release 必须分开测量 |
| `kernel_profiler=True` | 运行期测量 | 把设备时间归因到 kernel | profiler 可能增加同步或 instrumentation；不能不加说明地把 profiler-on 数字当发布延迟 |

`compile_tier`、`advanced_optimization`、debug 状态、后端 optimizer level 等会改变
代码的配置已经进入 Forge offline-cache identity。切换它们应生成或加载独立产物，而
不是复用不兼容 cache。

CPU `fast` 现在由 O0 改为 O1，增加部分冷编译工作，消除仿真循环中反复执行的地址和
聚合对象操作；不同时开启高级 Taichi IR 优化。需要单独诊断 LLVM O0 时，可使用
`compile_tier='balanced', advanced_optimization=False, llvm_opt_level=0`。
编译器 schema 更新会使旧 offline-cache 条目失效；CUDA、AMDGPU 和 SPIR-V 的优化
等级保持不变。

O1 是运行与编译成本的权衡，不保证每个 kernel 都更快。局部场景也可能回退；
部署前同时测量正反例、冷 JIT 和实际运行时长，保留上述 O0 配置用于定位。

关闭高级 IR 优化时，含局部变量的嵌套反向 AD 循环仍在生成伴随前执行一次局部
CFG 数据流清理和代数简化，避免把冗余控制状态变成 AD 栈操作。Vulkan 还在此处执行
一批高级简化，在重复的条件字段读取变成多次梯度原子更新前将其合并。全局 pass 批次
上限为一，保留既有 AD 内存保护和 `fast_math`，可由 `cfg_optimization=False` 关闭。
primal kernel、前向模式和非嵌套循环不进入此路径，后续 lowering 保持原档位；CPU/CUDA
仍只执行局部 CFG 清理。额外的 Vulkan 准备可能增加编译成本，不保证所有 AD 工作负载
加速；独立缓存 schema 更新会使旧产物失效。

在 CPU/CUDA 的 AD 记录之外，把独立的 Python `ti.Matrix` 值整体赋给零维、同质 f32/f64 矩阵字段
（`field[None] = value`）会复用数组传输，避免为每个分量保留一个标量写入内核。
混合类型、主机访问别名和 AD 上下文仍使用原逐元素路径。Vulkan 也保留标量赋值：实测批量
路径虽然减少编译产物，却增加主机内存。大矩阵的静态展开代价仍存在；
这一改动减少的是主机整体赋值产生的编译产物，不改变仿真内核的矩阵运算。

CUDA 和 AMDGPU 的逐 kernel LLVM 等级及 fast-math 设置现在随编译模块保存，覆盖克隆、
offline cache 和延迟 JIT 注册。kernel 的 `opt_level='fast'` 或 `'full'` 会传到 GPU
LLVM optimizer，不再被 Program 档位覆盖。kernel 档位仍继承 Program 的
`advanced_optimization` 布尔值，不会单独将它开启。CUDA 已有实际产物与缓存恢复回归；
AMDGPU 执行仍需对应硬件验证。编译器 schema 更新会使旧缓存失效。

高级读取与地址复用遵守不透明调用和稀疏节点生命周期边界；CFG 对无法完整建模的内存
副作用保守保留相关访问。

whole-kernel CSE 按索引改写直接使用点，并批量删除语句，减少优化器自身的工作。
没有关闭对应 pass，也没有增加 kernel 大小限制；默认档位保持不变。

SPIR-V 冗余消除沿当前支配树路径保存可用值，退出作用域时撤销记录，避免给每个块
复制累计映射。保留既有消除规则和优化等级选择。

CFG 读写转发按地址索引标量局部变量的定义，避免重复扫描整个块及全部到达定义。
控制流合流、可见性与未知定义仍决定能否转发；矩阵/全局内存保留原有别名检查。
入口定义目录由整张 CFG 共享，各节点只针对实际查询的地址，用到达定义位集筛选。
转发仍遵守原有定义顺序，并读取更新后的操作数。
没有增加大小限制，也没有绕过该优化。

CFG 数据流的 kill 分析按所属局部存储对直接张量分量分组。查询一个分量时只检查
同一局部存储的候选，常量和动态下标仍使用原有别名判定。整张量与分量的重叠不会
被当作地址确定相等；嵌套指针和非局部指针继续使用原有回退路径。这样减少无关地址
之间的比较，不限制程序大小，也不改变优化档位。

在当前 Taichi Forge 源码中，`debug=True` 只会在未显式指定
`check_out_of_bound` 时启用越界检查。传入 `check_out_of_bound=False`，或设置
`TI_CHECK_OUT_OF_BOUND=0`，可以单独隔离 bounds-check 成本，同时保留其它 debug
行为。这是面向诊断或已经验证过的应用 bounds contract 的定向控制，不是通用的生产调优
默认值：关闭检查后，非法索引将恢复为后端未定义行为。

## 嵌套静态循环

嵌套 `ti.static` 循环在 fast 档位仍会展开。`8 x 8` 正常支持，编译成本还取决于
循环体大小及更深的嵌套。AST 降低、常量折叠和原子操作降级通过批量替换 IR 避免
重复扫描块；展开本身、后端代码生成以及其它 pass 仍会随生成的程序规模增加耗时。

前端还会在展开重复访问同一源码位置时复用源码片段排版，同一内联函数模板的副本也可共享。
缓存归属于源码模板，仅保存文本，不持有 AST 节点或特化值；错误位置和下划线保留原格式。
这减少了诊断信息的重复格式化工作，不改变生成的程序。

`unrolling_limit` 和 `unrolling_kernel_warning_limit` 是开发时显式启用的诊断，
两者均默认 `0`。默认编译不创建展开诊断收集器及其计数器；需要定位展开量时，
可用 `ti.init(unrolling_limit=32, unrolling_kernel_warning_limit=1024)` 启用。
同一次编译的内联函数共享累计计数。只统计实际访问的语句，不把静态 break 或跳过分支
后的假想迭代计入。提示包含函数名、源码位置，继续编译并保留循环语义。
此计数用于估算展开量，并非原生 IR 规模，也不直接判定写法低效。
两个显式硬上限仍默认 `0`。

## `real_func` 的定位

普通辅助函数继续使用 `@ti.func`，便于共享 CPU/CUDA/Vulkan 代码和自动微分。
`@ti.real_func` 适合显式用于需要运行时递归，或反复展开较大公共函数体的 LLVM 工作负载。
[最初的提案](https://github.com/taichi-dev/taichi/issues/602) 要解决的是 IR 重复和递归。
加速 AST 访问和 IR 改写可以降低展开成本，但没有消除这两个需求。

Forge 在同一 Program 内按特化与编译档位缓存 real function 的前端和 Taichi IR，
`ti.reset()` 后重新构建。JIT 与 AOT 现共用 LLVM 函数单元缓存：目标相容且不依赖 task
上下文的函数，可以跨调用模块复用序列化 bitcode。直接 SNode 重定位、递归闭包和
task 局部依赖仍按原路径生成。最终 kernel 保持自包含，后端优化仍需执行，
因此不保证跨所有 kernel 的机器码只编译一次。函数内部的静态循环仍会展开，不同的 `ti.template()`
实参仍会产生特化。Graph replay 减少重复提交 kernel 的成本，与 kernel 内的函数边界互补。

CPU 和 CUDA 使用 LLVM。Vulkan 支持显式 `@ti.real_func` 的值参数、完整 ndarray、
嵌套调用、布局相容的尾递归与互递归，以及部分整数归约。模型尺寸决定的工作组数组和相关限制见
[Vulkan 专用包](aot_deployment_profiles.zh.md#vulkan-专用包)。梯度 kernel 会拒绝 real function。
函数体在每个调用线程内部串行执行，设备调用、参数缓冲和递归栈可能增加运行成本。
纯标量或简单递归通过，不代表 Field、ndarray 参数路径已经验证。
CUDA 模板 Field 的根绑定问题已修复。回归覆盖嵌套和递归调用、
返回值、独立 Field 树、Graph 重放及依赖退休。采用这条路线前仍须验证实际使用的
参数形式和生命周期模式。

保持 `auto_real_function=False`。它根据累计前端展开时间进行单向提升，并不衡量运行期
收益，启用前需按实际工作负载验证。对显式 `real_func` 改动，分别测冷预编译、首次启动和暖态完成
耗时；小辅助函数在没有收益证据时继续使用 `@ti.func`。

### 可选的 JIT 函数单元与后期内联

JIT/AOT 的后续工作先限定为[协议对照与收敛](../design/jit_aot_protocol.zh.md)。
请求、函数边界、产物和消费语义对齐；缓存、存储与生命周期继续独立，暂不开展全面实现统一。

`ti.init(jit_function_library=True)`（或 `TI_JIT_FUNCTION_LIBRARY=1`）让普通
`@ti.func` 使用包构建器已有的类型化函数边界，默认 `False`。CPU/CUDA/Vulkan 非 AD 编译中，
合格函数体在每个 kernel 特化内降级一次，再与调用方组合。CPU/CUDA 在 LLVM 中后期
内联；Vulkan 每个任务模块生成一份类型化 SPIR-V 函数体，以 `OpFunctionCall` 引用，
带内联提示交给 SPIR-V 优化器或驱动。原装饰器不变，也不启用单向提升的 `auto_real_function` 策略。

首批覆盖有返回类型标注，以及末尾返回标量/向量/矩阵数值参数的未标注函数；数值参数
仍具有局部副本语义。提取要求调用位于单线程工作上下文，并能确定数值依赖；未知
Python 回调、属性读取副作用、未支持的返回类型推断和 kernel 根部并行 helper 仍按原方式
展开。AD 和其他后端也保留原路径。Vulkan 的共享边界支持标量、固定向量/矩阵值、
元组返回及模板绑定的字段/owner；数组/引用参数仍内联，不据此扩展显式 `real_func` 的
Vulkan 支持范围。准入仅在编译时判断，不增加暖态调用检查或调度。
编译剖析按需开启，`function_body_emit` 与 `function_unit_reuse` 区分 LLVM 函数体生成
和代码单元导入；`cpp.compile.spirv.function_body_emit` 记录 Vulkan 函数体生成。

CPU/CUDA 的可复用 LLVM 单元由 Program 持有；Vulkan 当前共享范围是单个任务模块，
不提供跨模块 SPIR-V 代码缓存。两者均不新建磁盘缓存或 JIT TCM 包。目前不提供跨 kernel 的
前端共享或通用 SNode 重定位。后期内联仍可能增大最终代码，不同真实静态参数和类型仍需
特化；扩大使用前须在真实负载上对照冷编译加首次完成调用、暖态完成耗时及内存。

## 何时使用 `advanced_optimization=False`

Taichi 官方 global settings 文档说明，关闭 advanced optimization 可以节省编译时间并
减少部分潜在错误；官方 debugging 文档也建议用它判断编译失败是否由 optimizer 引起。
Forge 的 Python 默认 `fast` 也使用这个设置，面向较低的编译预算；它不代表运行性能不变：

- 适合隔离 compiler crash、invalid IR 或极端冷编译离群点。
- 对冷路径、串行、launch-bound 或 I/O 主导 kernel，经测量后可以成为部署 profile。
- 长时间运行的 solver、renderer、sparse traversal 或 reduction 不应仅凭默认设置
  就认定运行性能最优；应在目标后端与显式开启高级优化的配置比较。
- 必须重跑数值和梯度检查。关闭优化应保持语言语义，但 instruction selection 与浮点
  reassociation 机会变化可能改变舍入和所需 tolerance。

## 少量热点可单独选择 tier

从 Python 默认的 `fast` 开始，只为实测运行收益足以抵消额外编译成本的 kernel
选择更高档位：

```python
import taichi_forge as ti

ti.init(arch=ti.cuda, compile_tier='fast', offline_cache=True)

@ti.kernel(opt_level='fast')
def import_once(dst: ti.types.ndarray()):
    for i in dst:
        dst[i] = 0

@ti.kernel(opt_level='full')
def long_running_solver_step():
    # 只有代表性 benchmark 证明运行期收益后才使用 full。
    pass
```

单 kernel tier 有独立 cache identity。当少量超大 specialization 主导启动时间、而主
timestep 仍受益于优化代码时，这比全局关闭更合适。

这里的 `opt_level='full'` 仍继承 Program 的 `advanced_optimization=False`，
不会单独开启高级 IR。需要高级 IR 时，应在 `ti.init()` 中显式开启该开关，或选择
`balanced/full` 初始化。此开关是 Program 级配置，不能用单 kernel tier 将其局部开启
或关闭；上例只演示档位覆盖。

## 其他编译配置

- `num_compile_threads` 控制外层预编译 worker 预算。LLVM/SPIR-V worker 过量订阅会
  增加 wall time 和峰值内存；可从物理核心数附近开始测量。
- `compile_dag_scheduler=True` 防止批量编译时嵌套 thread pool 相乘；除非诊断 scheduler
  本身，否则建议保持开启。
- `spirv_parallel_codegen=True` 改变调度而非预期结果；除了 wall time，也要测 host 峰值
  内存。
- 应用层 Vulkan 优化只使用 `compile_tier`。`spv_opt_level` 会被拒绝；
  `external_optimization_level` 是实现层原始字段，不应由引擎暴露。
- 编译器实现字段保持默认值，不作为应用调优 API。旧配置处理参见
  [配置迁移说明](forge_options.zh.md#29-已删除仅兼容保留与仅供验证的设置)。
- `use_fused_passes`、`vulkan_listgen_lite_barrier`、
  `vulkan_launch_buffer_pool` 等已删除/no-op 设置应直接从应用配置移除，不要维护
  按版本分支。
- `ti.init()` 按最终选择的后端设置默认值。CPU 默认 `fast_math=False`，
  便于用固定遍历顺序做数值参考。GPU 保持原默认值。显式 `fast_math` 优先于
  `TI_FAST_MATH`，二者都优先于设备默认值。此设置不固定并行原子累加的执行顺序，
  也不保证跨设备或编译器逐位相同。
- `fast_math=True` 可能采用更快的浮点变换。若严格 IEEE 行为、异常值或紧密跨后端
  一致性比吞吐更重要，应关闭并重新测量。
- 诊断展开导致的编译增长时优先使用警告。unroll/inline hard limit 仅供显式选择，默认
  关闭；主动设置的上限触发时应明确失败，不能静默换算法。

## Graph replay

Graph replay 包含后端特定的容量、生命周期、失败恢复、诊断与显存策略。例如，Vulkan
使用有界的在途 replay 存储；CUDA 则区分结构性
capture 拒绝、暂态失败与 context-fatal 错误。

这些策略及公开 `Graph.execution_stats()` schema 统一维护在
[Graph Runtime 与优化](graph_runtime_optimization.zh.md)。集中维护可以避免这份通用编译
指南变成第二份、以后可能漂移的 graph 规范。
Dense Field 专属编译扩展、prewarm 与静态 binding 权衡见
[Dense Field Graph](dense_field_graph.zh.md)。

## 数值与自动微分验证

每个部署配置应根据实际使用的后端与功能选择相关检查：

- 实际部署后端的 primal output 对可信 reference 的绝对/相对误差；
- 长时间 drift、守恒量、NaN/Inf 行为和确定性 seed；
- 应用实际使用的 reverse/forward AD，以及非光滑点附近的 finite difference；
- 明确的 primal-only Graph 边界：active Tape/FwdMode 必须清晰失败，手工 dispatch 的
  grad-kernel Graph 在 AD context 外运行；
- sparse activate/deactivate、atomic、reduction 和 graph replay；
- release 配置与 `debug=True` / profiler-on 配置分开验证。

optimizer 配置不是应用级同步机制。异步仿真/渲染仍需 snapshot、slot、fence 或其他明确
的 producer-consumer ownership 协议。

### 测试次正规数运算前先核对存储位型

初始化所测后端后，用 NumPy（`np`）比较两条输入路径。

```python
x = ti.ndarray(ti.f32, 1)
x[0] = 2.0**-130
print(x.to_numpy().view(np.uint32)[0])
x.from_numpy(np.array([1 << 19], np.uint32).view(np.float32))
print(x.to_numpy().view(np.uint32)[0])
```

在实测的 CPU、CUDA 和 Vulkan 上，两行都应输出 524288（`0x00080000`）。
此前第一行输出 0。启用宿主冲零时，`Ndarray::write_float` 在传输前将
`f64` 窄化为 `f32`，丢失了次正规数。现在对绝对值小于最小正规数的输入，
标量写入按 `2**-149` 为单位舍入并保存符号位。已经在调用前冲成零的值无法恢复。

测试数值保护时仍应保留按位型上传的独立对照。存储位型正确并不保证运算保留
次正规数，即使关闭 `fast_math`，乘法仍可能得到零。

## 测量协议

冷编译使用 fresh process；稳态运行使用独立 warm process 或 warm iterations。记录源码
revision、wheel revision、后端、CPU/GPU、driver、编译配置、cache 状态、尺寸和
specialization 数量。报告 median/p95，不只报告最好的一次，并在接受 speedup 前验证
结果。

Taichi 社区案例也说明源码结构的重要性：dynamic indexing 曾把一个静态展开 FEM 示例的
编译从 70 秒降到 2.5 秒；运行性能讨论则显示 scheduling 和 block shape 足以主导后端
比较。重构病态 static unrolling 或 specialization，往往比全局削弱优化更好。

参考：

- [Taichi global settings](https://docs.taichi-lang.org/docs/global_settings)
- [Taichi debugging guide](https://docs.taichi-lang.org/docs/debugging)
- [Taichi v0.9.0 讨论：dynamic indexing 与编译时间](https://github.com/taichi-dev/taichi/discussions/4362)
- [Taichi issue 8526：运行性能测量与 scheduling 讨论](https://github.com/taichi-dev/taichi/issues/8526)
