# 各版本修复记录

[English](pending_fixes.en.md) · [发布说明](release_notes.zh.md) · [文档入口](index.zh.md)

以下条目列出各项修复所属的版本，并保留当时的验证记录。

## 0.7.3 的编译与执行修复

[0.7.3 升级说明](release_notes.zh.md#073)涵盖重叠数组、Vulkan 字段读写、稀疏节点、GPU 算法、Graph 生命周期与统一 AOT 的修复。发生设备错误时，先保存[执行诊断](execution_diagnostics.zh.md)，再重置 Runtime。

## 0.7.2 的 Python 与数组修复

FG-PYAPI-01（已确认影响 PyPI 0.7.1 与 `c1d7167a5e84` 开发源码）：
Python `float`／`int` ndarray 注解改为跟随当前 runtime 默认类型；
外部数组检查维数、向量／矩阵标量 dtype 及已指定的元素维度。
19 项 CPU 定向回归通过（含 8 项 PyTorch 用例与显式梯度／Tape；最初 11 项中，固定起点有 9 项失败）。
输入检查收紧的迁移方法及扩大验证中的发行 shim 限制，见
[迁移说明](python_array_migration.zh.md)和[验证记录](python_array_validation.md)。

FG-PYAPI-02（`a8e0126` 开发源码）：`ti.reset()` 后保留的 ndarray，在 Python 解引用
或进入原生数据操作前明确报告 runtime 生命周期错误。覆盖标量／向量／矩阵数组、保存的元素访问器、
StructNdarray 和成员 view；`deepcopy` 也在新分配前检查源数组。8 项生命周期回归通过，
不改变底层资源所有权。迁移和验证见同上页面。

FG-PYAPI-03：field 在 reset 后的旧对象访问增加 runtime generation 检查，
保存的元素访问器同时复用现有 tree lifetime 标记。修复已复现的进程段错误及树销毁后的
内部 map 错误；SNode 包装器独立保存后也检查 reset 代际和树失效，
包含 finalize 前取得的节点；旧 FieldsBuilder 在 reset 后拒绝操作。
16 项子进程回归覆盖四种 field、梯度、保存的元素、SNode、builder 及 tree id 复用。

FG-PYAPI-04：结构体构造拒绝未知关键字、重复绑定和多余位置参数，保留省略成员置零、
嵌套类型及隐式转换。7 项 Python/DSL 回归通过。迁移影响、剩余只读数组问题和扩大验证，
见[问题清单](python_api_issue_inventory.md)。

FG-PYAPI-05：CPU 普通 kernel 的 C／Fortran 连续 NumPy 参数保留真实共享存储，
覆盖不同 shape、连续列切片及 flat／向量／矩阵参数。修正 CPU 别名分析，使 `full`
档不会返回另一个共享参数写入前的旧值。11 项新增公共回归、8 项局部原生测试及
冷／热磁盘缓存执行通过；GPU 路径不变。两种保留暂存的配置边界见问题清单 H-14。

FG-PYAPI-06：`float/int` 标量注解的类型错误解析当前 dtype，避免内部 AttributeError；
初始化默认 dtype 使用明确的 ValueError 校验，在 `python -O` 下同样生效。
4 项参数诊断和 2 项初始化回归通过；允许类型、有效参数转换和默认编译配置不变。

FG-PYAPI-07：再次初始化在独立配置中完成准备后才替换 runtime，配置错误不再销毁
现有数据和编译调用。9 项 CPU 回归覆盖七类错误后的继续执行、Tape/Graph 保留和
成功 reinit 语义；原生 Program／驱动创建失败回滚尚未覆盖。见问题清单 H-17。

FG-PYAPI-08：CPU 非递归 real_func 的数组读写效果映射回每个调用点，复用正式描述符
来源证明；合法只读输入、矩阵 mmap、共享视图和 dense field 更新正常执行。
已知写入失败保留原状态，换成可写实参后继续使用同一 kernel。9 项新增回归通过，
调用同步／融合边界保留。递归、ti.ref 和 AD 等边界见问题清单 H-06。

## 0.7.1 的修复

| 编号 | 受影响版本 | 症状与修复 | 修复发布版本 |
| --- | --- | --- | --- |
| F070-1 | 0.7.0 | `@ti.data_oriented` 类中的 `@ti.kernel(opt_level=...)` 方法可能在导入时要求给 `self` 添加类型标注。已修正参数化装饰器的类方法识别；保留裸 `@ti.kernel` 和模板 owner 绑定。 | 0.7.1 |
| F070-2 | 0.7.0 | Graph 配置候选漏掉 Sequential、WHILE 条件/循环体；同一 kernel 的 `A → B → A` 调用可能使 `recipe_catalog()` 报“不连续区域”错误。已支持原位配置每处 dispatch，并递归处理冻结的结构化区域，保留顺序、绑定、停止条件和 baseline。 | 0.7.1 |
| F070-3 | 0.7.0 | CPU `fast` 强制 LLVM O0，仿真循环保留反复执行的地址和聚合对象操作。已通过统一模块配置改为 O1，并单独更新缓存 schema。冷编译可能增加，个别工作负载可能回退。 | 0.7.1 |
| F070-4 | 0.7.0 | 关闭高级 IR 优化时，嵌套反向循环可能把冗余局部控制状态变成昂贵的 AD 栈操作。已在生成伴随前清理局部数据流，遵守 `cfg_optimization` 和 `fast_math`，并使旧产物失效。 | 0.7.1 |
| F070-5 | 0.7.0 | 零维矩阵字段整体赋值可能为每个分量保留一个写入内核。CPU/CUDA 在 AD 记录之外，对独立同质 f32/f64 Matrix 值复用批量传输，保留主机舍入和回退语义。Vulkan 因批量路径实测增加主机内存，继续使用标量赋值。 | 0.7.1 |
| F070-6 | 0.7.0 | Vulkan 嵌套反向 kernel 中重复的条件字段读取可能生成冗余梯度原子更新。已在求导前执行一批有上限的高级简化，保留 AD 内存保护、配置开关和后续 lowering，并使旧缓存产物失效。 | 0.7.1 |
| F070-7 | 0.7.0 | SPIR-V 随机数初始化对共享计数器使用未同步的普通读写。现通过一次设备作用域原子递增取得计数值，并使旧 shader 缓存失效。此项修复共享状态竞争；种子配置另行处理。 | 0.7.1 |
| F070-8 | 0.7.0 | Vulkan 忽略 `random_seed`。现从运行时配置初始化共享 RNG 计数器，独立固定 Graph 工作区同样传入种子；缓存 shader 仍与种子无关。 | 0.7.1 |
| F070-9 | 0.7.0 | SPIR-V 的 f32/f16 与 LLVM 的 f16 随机数可能舍入到 1.0，违反 `[0, 1)`。现按目标类型有效位数截取整数再缩放，并使旧编译产物失效。 | 0.7.1 |
| F070-10 | 0.7.0 | 跨任务临时变量可能覆盖 SPIR-V RNG 计数器，导致不含随机调用的 kernel 也能破坏随机流。现为历史 RNG 槽位预留空间，保持张量连续与标量对齐，并使旧编译产物失效。 | 0.7.1 |
| F070-11 | 0.7.0 | F070-5 之后，CPU/CUDA 连续零维矩阵整体赋值仍会编译传输辅助内核。现优先使用既有原生连续布局主机复制，保留原回退与主机舍入。 | 0.7.1 |
| F070-12 | 0.7.0 | 首次主机读或写会同时创建两个方向的访问器内核定义，使单向访问字段保留未使用的另一内核。现按实际访问方向延迟创建，SNode 树销毁时回收已存在的定义。 | 0.7.1 |
| F070-13 | 0.7.0 | 已编译 kernel 到 reset/正常退出时才写盘，强制终止会丢失缓存。现逐个原子发布 `.tic`，允许恢复无索引产物，并保留损坏重编译与关闭缓存行为。 | 0.7.1 |

F070-15：当前源码的 GGUI 窗口标题 FPS 把所有 `show()` 调用都计入，即使没有提交画面。
现仅在窗口帧提交时计数；不改变呈现模式、事件泵或限帧策略。受影响 C++ 方法的
时钟/窗口桩前后对照覆盖空循环、提交、丢帧、统计重置和离屏计数；旧代码失败、修复后通过。
此检查不代表有头显示或驱动资格化。与此条目同次提交
`Count submitted window frames in the GGUI FPS title`，待下一版本发布。
vsync 与提交频率的区别见[运行与显示调度](graph_runtime_optimization.zh.md)。

F070-14：静态展开警告改为定位实际源语句贡献最大的外层静态循环，包含内联 helper，
避免阈值越界语句误导定位。9 项定向检查覆盖内联共享计数、后出现的更大循环、失败重试、
提前退出和关闭警告。与此条目同次提交 `Locate static expansion warnings at the largest outer loop`，待下一版本发布。

F070-13：与此条目同次提交 `Publish offline kernel cache artifacts before process exit`。
17 项定向检查覆盖 CPU/CUDA/Vulkan 强制终止、损坏恢复、并发发布、索引重建及既有重置回归。
环境缓存路径及显式参数优先级通过，反馈中的空路径未复现；不声称断电持久性。

F070-2 的配置候选适用于 CUDA/Vulkan primal kernel；CPU 保留原有执行路径，
梯度 kernel 不作为本轮配置候选。候选只在物化时编译，重放不增加搜索或配置转换。
物化报告新增结构化区域的已编译 task 记录，用于核对实际配置；它不是逐轮执行轨迹。

修复提交与小型回归：

- F070-1：`0e7181148`；CPU/CUDA/Vulkan 装饰器、owner 绑定与 Graph 调用。
- F070-2：`47bd01d1d`、`f921d6217`；交错调用、重复 Sequential、WHILE 零轮/提前结束/预算耗尽、嵌套分支、retry、AOT 前向与反向。
- F070-3：`e50ec7014`；CPU 聚合对象访存消除、克隆/缓存中的模块配置，以及 CPU AD、原子和缓存回归。显式 `balanced` 配合 `llvm_opt_level=0` 仍可使用；GPU 优化等级保持不变。
- F070-4：`65ca7840c`；带分支、空循环和相邻输入的嵌套递推解析梯度，以及 CFG、AD、缓存和 AOT 检查。CUDA Wave AD 从此局部状态清理获益，Vulkan 另由下方 F070-6 准备步骤处理；F070-4 不启用全局内存转发或完整高级优化。
- F070-5：`be6680f24`；编译产物数量、大整数到 f32 的双重舍入、f64/特殊值、别名、Tape 与 Vulkan 回退。独立 LBM 对照覆盖 CPU/CUDA/Vulkan；内存与编译收益限定于 CPU/CUDA，不声称 CUDA 稳态吞吐提高。
- F070-6：`ef5c90d14`；CPU/CUDA/Vulkan 独立转置模板梯度，覆盖边界读取、邻居贡献、变化/空循环以及 CFG/fast-math 开关；另有现有 AD、CFG、缓存与 AOT 回归。六对无 profiler 的 Vulkan Wave AD 实测改善 1.40 倍，原严格字段检查通过。primal 与非嵌套路径保持原档位，不代表所有 Vulkan 工作负载普遍加速。

- F070-7：`82e3e4075`；SPIR-V 1.0/1.3/1.5 验证和仅允许一次原子领取、禁止普通计数器读写的回归。Vulkan 实际驻留 shader 确认访问方式，SDF/Cornell 定向筛查未见明显吞吐退化。CPU/CUDA RNG 不变，不保证并行抽样顺序。
- F070-8：`845702fe9`；串行 JIT 与绑定 Graph 回归覆盖不同种子、重置复现、连续调用推进，以及相同离线缓存代码的复用。未显式传入种子的 AOT runtime 仍从零初始化，导出 shader 不嵌入种子。不保证并行抽样顺序可复现或不同工作区的流相互独立。
- F070-9：`9ce09cbe6`；通过整数反演构造首次抽样为 UINT32_MAX 的种子，确定性复现四个舍入失败。六项 CPU/CUDA/Vulkan 类型边界、三项现有分布、两项 seed/cache/Graph 检查及 SPIR-V 验证通过。整数流和 LLVM f32/f64 转换不变，受影响的浮点流会改变。
- F070-10：与此条目同次提交 `Reserve SPIR-V random state in global temporary allocation`；1032 元素跨任务整数数组在修复前会改变下一次随机值。JIT 与绑定 Graph 回归要求插入该无关 kernel 前后的整数流完全一致，种子/cache/Graph 与浮点边界检查亦通过。计数器仍位于 byte 4096，保留既有 shader/runtime 布局；旧 AOT 产物需重新导出才能获得分配修复。既有 1 MiB 缓冲区不变，跨越预留槽位的张量整体移到其后。CPU/CUDA 临时变量分配不变。

- F070-11：与此条目同次提交 `Avoid transfer kernel compilation for packed scalar matrices`；CPU/CUDA 矩阵与向量赋值要求不产生新编译产物或主机访问器，保留舍入、f64、别名与 Tape 回归。Vulkan 仍使用标量赋值：原生复制候选依然增加 LBM 常驻主机内存，因此未启用。

- F070-12：与此条目同次提交 `Create SNode accessor kernels only when used`；24 项 CPU/CUDA/Vulkan 检查覆盖浮点、有符号/无符号整数、重复访问、切换方向，以及仅有一个访问器时的销毁重建。旧包只读复现创建两个定义，修复后为一个。减少的是未使用内核定义，不是已编译 writer 数量或 Vulkan 设备初始化分配。

F070-3 至 F070-12 描述源码改动，不代表已发布 0.7.0 wheel 的行为。范围与诊断开关见
[编译权衡](compilation_tradeoffs.zh.md)。这些改动均不保证所有工作负载加速或跨后端逐位一致。

## 接口增强

FG-MATH-01：局部 `ti.solve` 和 `Matrix.inverse()` 新增部分选主元运行期消元，
取消原有尺寸上限，保留低阶原路径；`ti.solve` 的新增路径使用 f32/f64。
34 项新定向用例（失败项修正后单独复测）、既有 100 项 solve 与 12 项低阶 inverse 通过，
另有 CPU 64 阶 f32 探针通过。CUDA 64 阶编译成本仍高，不列为已资格化。
与此条目同次提交 `Support general fixed-size local matrix solves and inverses`；
尺寸、精度、奇异输入及大型 ndarray 系统的边界见[局部矩阵求解](local_matrix_solve.zh.md)。

FG-LANG-01：运行期 `if/else` 中两边定义的同类型、同形状变量可以在分支后读取，
标量、聚合值、嵌套分支和解析反向梯度通过 CPU/CUDA/Vulkan 定向检查。
单侧定义和类型冲突仍拒绝；静态对象及循环作用域不放宽。
与此条目同次提交 `Merge matching variables defined in both runtime branches`；
见[语言语义与迁移限制](language_semantics.zh.md)。这是增强，不是原版作用域的 bug。

| ID | 范围与验证 | 包含版本 |
| --- | --- | --- |
| FG-AOT-01 | 增加显式 `GraphBuilder.dispatch_loaded`，在当前借用 Program 上调用无返回值的 loaded AOT kernel。保留入口/模块身份、原生 ABI 校验、保守 effects 与 completion 所有权，不恢复 Python 数值定义。Windows CPU/CUDA/Vulkan：9 项定向检查及 14 项既有 borrowing、native storage、BindingSet 回归通过。范围为主顺序、基本类型标量和紧凑 JIT ndarray；这是相对 0.7.0 的接口增强，不是 Runtime ExecutionPlan 的新缺陷。 | 0.7.1 |

与本条一并提交，提交名为 `Add explicit loaded AOT kernel dispatch to frontend Graph`。
生命周期、绑定和范围见 [AOT SDK](aot_sdk.zh.md)。
GP-AOT-01/02 继续归属 GeoPhys 接入工作，不列为 Forge 缺陷。

## 随版本维护

- 新问题使用固定编号，写清已知受影响版本、症状、修复提交和修复发布版本；不推断未核查的旧版本。
- 准备新版本时，核对发布源码确实包含修复，并填写计划发布版本；发布完成前仍留在“待发布”。
- GitHub Release 与对应发行包发布后，将条目移到下方“已发布修复”，填写实际版本并链接发行说明；中英文同步更新。
- 若修复撤回或仍不完整，应立即修正状态与范围。此页不代替未修复问题的 issue 跟踪。

## 已发布修复

[0.7.3 发布说明](release_notes.zh.md#073) · [0.7.2 发布说明](release_notes.zh.md#072) · [0.7.1 发布说明](release_notes.zh.md#071)
