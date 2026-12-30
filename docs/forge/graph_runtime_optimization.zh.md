# Graph 执行与优化

[English](graph_runtime_optimization.en.md) · [文档入口](index.zh.md)

Graph 用于复用稳定的 kernel 与受支持 native 操作序列。本页说明绑定、完成等待、
控制流、诊断和优化；首次使用可从[可运行示例](quickstart.zh.md)开始，
精确签名见 [API 参考](forge_api_reference.zh.md)。
以下描述当前源码，已安装版本可能缺少较新的可选能力。

## 构建、绑定与复用

```python
# builder 已添加 dispatch；数组符合它声明的 runtime 参数。
graph = builder.compile()
bindings = graph.bind({"source": source, "output": output})
try:
    graph.run(bindings)
    ticket = graph.submit(bindings)
    ticket.wait()
finally:
    graph.close()
```

- `compile()` 固定 dispatch 结构，之后修改 builder 不改变已编译 Graph。
- `run()` 接受精确参数字典或该 Graph 的 `GraphBindingSet`，缺少/多余 key 都是错误。
- `bind()` 发布 scalar/matrix 值与资源身份；数组内容仍是动态的，允许的原位更新会在后续执行可见。
- 固定资源应复用绑定；更换资源时发布新绑定，shape、拓扑或语义假设变化时重建 definition。
- `GraphBindingSet.update()` / `replace()` 验证成功后才发布新版；失败时保留旧版本。
- `run()` 不通用地等待 device 完成。不要覆盖仍在执行的输入或未经完成等待就在 host 消费结果。

同一 Graph 的 host invocation 会串行化，但这不能消除独立 Graph 或仿真/渲染对共享数据的竞争。
应用仍需 slot、snapshot 或 producer/consumer 所有权协议。

## 按最后一次读取决定何时等待

以工作队列为例，先发布有效项数，供当步调度使用，最后重置队列。显示可以晚到，
调度必须用当步计数。把真实读者留在图里，在重置前一起观测计数和代次。

| 谁要用结果 | 如何表达依赖 | 调用者还要负责什么 |
| --- | --- | --- |
| 当步设备计算 | 把有效范围交给 `dispatch_bounded`，或在设备控制流中使用谓词。发布与消费之间可保留无关写入。 | 定义容量、溢出和重试规则。视图可能写入计数时，会保留必要的准备步骤。 |
| 主机反馈 | 默认保留精确票据，在依赖该值的更新前调用 `ticket.observations()`。 | 限制持有的票据数。槽忙时可能等待或复制旧结果。仅当下一次使用前能取齐所需决策时才可合并读取。 |
| 按需显示 | 调用 `request_observation()`，提交时用 `observations="requested"`。调用 `poll_observations()` 返回一份完整快照或 `None`。 | 请求会合并，槽满可能推迟采样。用包里的代次判断来源。 |
| 主机反馈和显示共用 | 用 `observations="exact_and_requested"` 让两个读者共享一份快照。 | 每步仍需精确交付。显示端取走快照后票据仍可读取。 |
| 外部读者或另一条流 | 与消费者建立执行顺序，让存储所有者存活到末次读取完成。 | 图票据只覆盖自身工作，外部使用者释放后才能复用对应存储。 |

私有存储默认独占。仅当全部访问已有顺序保证时才声明 `exclusive_submission=False`，
该选项不会插入同步。观测槽限制待取显示快照数，持有的精确结果、业务历史和不同绑定下的
录制存储须另计。短任务、频繁精确读取或活跃域多于可用槽时，保留手写路径做整步对照。

## 在构建时选择执行合同

应用需要确定的完整执行合同，而不是搜索性能最优方案时，使用公开选择入口：

```python
definition = builder.freeze()
selection = definition.select_execution_recipe(
    queue="graphics", binding_reuse="require",
)
with definition.materialize(selection) as materialized:
    graph = materialized.executor
    bindings = graph.bind(arguments)
    graph.submit(bindings).wait()
```

`queue="graphics"` 要求整个 Vulkan Graph 在具备 compute 能力的 graphics 队列执行；
`queue="preserve"` 保留既有 compute/native 队列及有序边界，两者都不隐式启用独立 fork/join。
`binding_reuse="require"` 要求不可变的已发布绑定；`"prefer"` **仅在** `queue="preserve"`
时允许退回 baseline，通过 `selection.manifest.is_baseline` 区分。必须满足的合同不可用时抛出
`ti.graph.GraphRecipeProviderError`，`error_key="execution_contract_unavailable"`，不静默换队列。

返回的 `GraphRecipeHandle` 携带 `definition.materialize()` 所需 provider 合同；应用无需导入
私有 provider 或匹配 fragment 名称。选择只判断结构适用性，具体绑定的布局、别名和生命周期
仍在 `graph.bind()` 验证；绑定失败不再尝试 baseline。固定资源应复用已发布绑定，不每帧
重新构造参数字典。在资源 owner 关闭前先关闭 materialized handle。

该入口不测性能，不改变 `compile()` 或 runtime 默认路线。比较物理策略时使用完整 recipe 搜索
与应用窗口评价；显式选择 graphics 队列本身不是整帧收益证据。

## Runtime 参数与 dense field

用 `ti.graph.Arg` 声明 runtime 输入。data-oriented `self`、捕获 Field 或其他
`ti.template()` 参数通过 `dispatch(..., template_args={...})` 在定义时绑定，
不要重复放入 run 字典。

需要在 invocation 间替换的兼容 dense Field/view 可使用 `ArgKind.NDARRAY` 槽。
view 可以创建，不代表所有 native consumer 或 capture 路径都能消费它。

| 资源 | 使用要求 |
| --- | --- |
| Compact ndarray | 匹配 dtype、rank、element shape，保留 owner |
| Dense Field / 正步长 view | 核对[布局与 consumer 支持](storage_views.zh.md)，不能擅自让可写参数重叠 |
| 静态/template Field | 内容可变；更换 layout/tree 时重建 Graph |
| Texture / RW texture | 匹配维数、format、sampler；后端 replay 范围窄于普通 kernel 执行 |
| Acceleration structure | 使用声明的 AS 参数类型和兼容且存活的 scene，见 [ray API](forge_api_reference.zh.md) |
| 受管外部存储 | 遵守[互通所有权与同步](zero_copy_interop.zh.md)；零拷贝不等于跨设备支持 |

销毁依赖树或 `ti.reset()` 后，旧 Graph 和绑定失效。新对象即使使用同一地址也不会使旧绑定复活。

## 后端执行模型

| 后端 | 执行路径 | 必须区分 |
| --- | --- | --- |
| CPU | 缓存的 compiled dispatch | 不是 GPU Graph capture |
| CUDA | 合格工作 capture/replay；支持时使用 ordinary 路径 | 新绑定可能需要 patch/准备；显式选定 recipe 不能静默换物理策略 |
| Vulkan | 合格工作 command replay；支持时使用 ordinary 路径 | 在途 replay 存储有界；饱和时可能 ordinary 执行 |

顶层 replay 标签不代表每一段都被 capture。Graph 可以混合 recorded region、ordinary kernel
和 root-ordered native call；应查看每段的实际路径。
安装可选库不会自动启用新算法，参见[硬件 recording 与搜索支持](external_hardware_providers.zh.md#recording-与完整-recipe-搜索是不同能力)。

### CUDA 随机状态的按需准备

CUDA 使用已有的编译期 runtime-state inventory 决定是否需要随机数状态，
适用于普通 JIT、CUDA Graph 注册以及 LLVM bitcode/PTX/cubin AOT 注册路径。
Produce 记录直接和被调用函数中的随机依赖；Prepare 在首次需要时，由当前 runtime
分配并初始化状态，完成初始化后才发布可供执行或捕获的句柄。Perform 复用已准备的状态，
不逐步扫描依赖、分配或重复初始化。首次随机使用的准备成本应与常态执行分开记录。

已证明不需要随机状态的 kernel 不触发这笔分配；缺少 inventory 的旧代码、外部调用和
尚未确认的状态用途保留保守准备。随机算法、初始 seed 和线程状态索引保持原有语义，
状态归各自 runtime 所有，随该 owner 正常退休。CPU/AMDGPU 保持既有初始化方式。
此策略不扩大 Graph 的执行资格：例如独立执行域对共享随机状态的既有限制仍然适用，
也不把通用 AOT 注册路径等同于所有 artifact/Graph 组合已经完成性能验证。

## 结构化控制

通过 `builder.create_sequential()` 构建 condition/body，再使用 `while_loop()`、
`if_then_else()` 或 `switch()`。condition 是 Graph 工作，不是 Python callback。
while condition 写入单元素整数 predicate，非零继续；可选 status 记录应用定义的原因，
可选 counter 记录逻辑轮数。始终提供有限的 `max_iterations`。

以下是构图片段，`evaluate_stop`、`update_state` 与符号参数由应用提供：

```python
condition = builder.create_sequential()
condition.dispatch(evaluate_stop, state, predicate)
body = builder.create_sequential()
body.dispatch(update_state, state)

builder.while_loop(
    condition,
    body,
    predicate=predicate,
    carried_state=(state,),
    counter=counter,
    max_iterations=32,
    lowering_mode="auto",
    name="iterate",
)
```

Sequential 控制区域只有一个 owner，组成树；当前结构化深度上限为二。
不要在多个位置复用可变控制节点或形成环。
只有 provider 明确允许时，recordable native action 才能进入 body。

`Sequential.append_native()` 也接受 host native action，包括只有 host 操作的 body；
这些节点在编译后的 kernel 段之间保留显式 host 边界。CUDA/Vulkan 的外层 IF/SWITCH/WHILE
须选择 `lowering_mode="portable"`，通过 `Graph.run()` 执行。循环每轮检查条件，即使 kernel
请求 masked chunk，也不会在条件已结束后继续调用 host 操作。这属于宏观 Graph 组合；
CUDA conditional capture 的准入要求保持。provider 继续负责自身同步和生命周期合同。
AOT 导出还要求节点具有重建合同；CUDA host 分支及精确 portable host WHILE 可导出。
host WHILE 使用执行计划版本 26，frontend/native 需匹配私有 ABI 144；保留选中的 body
及其尾部 condition，不把投机 chunk replay 改写为精确循环。独立 runtime 每轮读取一个条件标量。

| 模式 | 含义 |
| --- | --- |
| `portable` | 强制 portable control |
| `auto` | 选择受支持的控制实现 |
| `native_required` | 不能满足后端控制要求时明确拒绝 |

在当前 runtime 查询 `ti.graph.structured_control_capabilities()`。主要边界：

- CPU 在 compiled dispatch 上使用精确 host control。
- 合格 flat CUDA control 在支持的 Driver API 12.8+ runtime 上使用 conditional Graph；
  较旧且可 capture 的 runtime 可使用有界 masked control。后者保留逻辑结果，但可能仍 issue 非活跃 task。
  JIT 的条件和分支均为合格普通内核时，CUDA 单层分支可用 `auto` 提交。
  provider 捕获仍沿用显式路径。若执行条件后才发现捕获失败，提交报错，
  不在主机重试。同步 `run()` 为延迟统计在执行分支前另存选择值，每个节点
  需要 4 字节，每次决策增加一条设备命令。异步提交省去这条统计命令。
- Vulkan 在 JIT 和 AOT 中可直接在设备上选择单层 `if` 和 `switch`。选择器使用单元素 i32 数组，
  每个分支可以依次执行多个内核，各分支长度可以不同。每个内核只含一个任务，
  可以是串行任务或遍历一维标量数组的 range 任务，运行时参数均为数组。
  所有间接参数都在执行首个分支内核前根据同一选择值生成。选中的串行任务
  发射一个工作组，未选任务发射零个工作组。同一分支内的串行任务共用一份
  间接参数，遍历同一数组且块宽相同的任务也可共用一份。
  清理或分支内写入可随后覆盖选择器。显式查询 JIT 同步运行的分支统计时，读回的是
  做决定时保存的值。每份间接参数占用 12 字节，每个分支节点另存 4 字节选择值。
  任一任务不合格时，`auto` 同步运行仍在主机选择整个分支，设备提交和
  `native_required` 拒绝不支持的路线。profiler 或 dispatch cache 开启时不使用间接执行。
- 在 CUDA、Vulkan 上，若下游只用最终谓词或状态，合格的单层 `auto` 循环可以省略
  `counter`，通过 `graph.submit()` 提交。使用普通直接调度和非负的有符号 32 位迭代上限。
  进入循环时和每次实际执行循环体后都检查条件。上限为零也检查一次。达到上限时谓词
  仍非零，表示算法还要求继续，消费解之前要先处理这种情况。复用状态前先捕获显示记录。
  普通提交不逐轮更新计数。正上限的 Vulkan 路径预留 4 字节私有绑定。显式请求
  `summary` 或 `timestamps` 遥测时，单独录制的路径在每次实际执行循环体时更新票据中的
  计数。可用 `graph.prepare_telemetry()` 指定模式，将编译移出计时区间。
  省略计数器的同步 `run()` 仍使用可移植路径读取控制值。显式要求 `native_required`、
  原生嵌套循环和业务本身消费轮数时保留计数器。调试模式、间接任务、原生提供者和
  临时存储操作不在这条路径范围内。
  可用 `python benchmarks/graph_projected_terminal_bench.py --arch cuda --mode predicate`
  对比完整交付。在独立进程中分别测量 `counted`、`guarded`、`portable` 和 CUDA 专用
  `block`。加上 `--schedule mixed`，让七种载荷在每批八步中轮换。
  同时比较冷启动和稳态成本，专用求解器可能更快。
- 求解可以直接写进 `if_then_else` 或 `switch` 的条件序列。在序列里放入一个或多个
  合格的单层循环和普通直接调度。可以直接用循环检查或无条件调度中已有的 i32 标量选择
  分支。例如 `changed` 的 0、1、-1 分别表示成功、未完成、输入无效时，可以直接写
  `switch(solve, [accept, reject], selector=changed, default_region=invalid)`。
  该标量须与循环谓词、计数器和状态码独立，零次迭代时也要有初值。仅循环体引用的
  绑定不适用。末次检查后的写入仍会影响选择。需要转换时可以在末尾加分类内核。
  CUDA 和 Vulkan 上合格的 `auto` 提交会先执行一次条件序列，再选择分支。分支体内的
  循环仍受选择结果约束，不适用这条路径。同步执行保留原来的跟踪和控制报告，独立执行
  计划保留相同顺序。循环遥测保留嵌套路径，每次求值报告一次调用。父分支和条件中的
  控制资源仍须通过原有别名检查。
  Vulkan 上，如果 Graph 私有标量选择器只用于这个分支，能够证明最后单个分类内核
  完整覆盖它，且准备阶段和分支体均未引用它，就可以使用观测槽中的私有存储。
  先读旧值、无法证明的索引读取或其他存储依赖可能需要保留原来的工作区租约。
  分支外的独立私有标量经证明完整覆写后也可复用槽内存储。关闭显示后，求解、选中的
  分支、必需的生产与消费仍照常执行。
  使用 `python benchmarks/graph_projected_commit_bench.py --mode ordered` 与
  `split`、`hand`、`guarded`、`portable` 和 CUDA 专用 `block` 比较。
  `--storage bound` 由应用绑定选择器，`--storage indexed` 重新索引原载荷进行分类。
  `--mode direct` 直接使用已有终态。加上 `--device-only` 可关闭主机快照计时，事后核对
  设备历史。`benchmarks/graph_frontier_commit_bench.py --mode direct` 的队列容量
  始终为正，溢出后前沿仍非空。若队列可能截断至零，仍须另行判断溢出。
- Vulkan 原生 replay 支持有界 while。单 region 最多八个 chunk，
  每个最多 64 轮、合计 512 轮；profiler/dispatch-cache 配置可能阻止该路径。
- GPU 还支持另一种异步二层形状，即 outer while 内含一个或更多有序 inner while，间隔为合格 dispatch/action。
  不单独限制 region 数量；结构控制能力 schema 9 在路线可用时报告
  `nested_native_max_ordered_inner_regions=None`。
  每个 loop 需要独立 counter；predicate、counter、可选 status 是同一 runtime 的互异单元素 i32 数组。
  CUDA 展开式各 loop 使用正 int64 预算；Vulkan 使用正 uint32 预算。其他嵌套形状可能需要 portable parent control，并可能拒绝异步提交。
- CUDA 显式选择的嵌套 device-update/masked recipe 不再受旧 64 轮/4096 action 软件准入限制。
  共用录制器继续检查计数溢出、节点字段表示和实际存储；能力 schema 9 报告
  `nested_native_max_encoded_actions=None`，表示没有固定软件 action 上限，不表示无限资源。
  默认成本偏好仍可在超过旧量级时选择合格的紧凑路线；显式 recipe 保持用户选择。
  flat CUDA masked 同样不再限制 4096 dispatch，`max_encoded_dispatches=None`；
  仍检查编码乘法溢出及分支计数与实际序列的一致性。Vulkan嵌套JIT与AOT/GFX使用同一容量合同：
  loop/chunk为正uint32，不设固定4096 action上限，保留录制器的存储/地址/溢出检查。
  预算经int64绑定传递后检查转换，私有ABI83要求Python/native组件成对更新；不改变flat Vulkan准入。
  masked 路线仍会 issue 未激活节点，大预算可能增加物化和重放成本；解除准入限制不代表加速。
  支持的 CUDA runtime 可通过完整 recipe 搜索
  提供压缩 nested conditional 路线，使用 int64 预算、每个静态 region 仅一份，不另设静态 dispatch 上限。
  kernel/native body action 各自需要条件体资格，不能据普通 vendor capture 推断支持；压缩路线不全局改为默认。

Windows 小用例覆盖 CUDA device-update、CUDA masked 与 Vulkan replay 的九个顺序内循环；
该 Vulkan Graph 还验证了带实际后段伴随的 AOT 导出及独立/借用消费。CUDA 已选展开式路线
也支持保存和恢复，见 [AOT SDK 的 v13/v14 合同](aot_sdk.zh.md)；它与 JIT 共用录制器。
四元素用例覆盖显式 65×1、1×65 与约4098个展开dispatch，以及实际后段 `kernel.grad`；
这证明上述资格边界，不代表大展开图具有低构建成本。

Vulkan另覆盖65×1、1×65、64×20（4097个编码dispatch）和1×513，含零轮、早停、预算耗尽、
独立/借用AOT真实梯度及退休。产物保留每个静态kernel一份，但驱动命令录制和重放仍随编码预算
增长；预算可表示不代表物化或运行成本低。

压缩控制可能适合大预算、早退出；高度活跃的小 kernel 可能更适合展开路线。
应按实际 workload 测量，不设固定加速门槛。
`control_flow_stats()`、显式 trace/terminal observation 说明逻辑进度；
逻辑早停不能证明 device 已停止 issue 所有编码工作。

### 已收敛时跳过剩余迭代

当迭代在收敛后仍会遍历全域，可先用现有 `while_loop` 包住一次更新。
条件读取设备端残差，保留原精度、判据和上限。迭代次数仍由更新成功的分支累计。
需要最终残差或修正的消费者始终保留在循环外。到上限仍为真的谓词表示求解尚未收敛。

若每轮控制成本较高，可将多次**已有收敛保护**的更新放进同一个循环体。
此时外层检查只决定是否启动下一组。每次内部更新仍须判断是否继续，收敛后不得再改变
变量、计数、失败标志或随机状态。按整组数设置循环预算，余数单独执行带保护的更新。
控制统计记录组数，不能用它代替真实迭代数。

```sh
python benchmarks/graph_projected_terminal_bench.py --arch cuda --mode predicate --budget 11 --group-size 4 --schedule mixed
```

用默认组长 1 和 `--mode guarded` 作对照。分别检查提前收敛和用尽预算的情况，
比较完整输出、绑定、提交、最终等待和观察成本。Vulkan 可能仍编码整个预算。
小型或经常跑满预算的求解应保留固定图作为备选。

Vulkan 提前收敛后可以继续空执行到预算结束。下面的例子把 96 次更新编为 12 组，
每两组一个控制块，最后单独处理一次带保护的更新。若第 16 次收敛，外层可报告
`[2, 12]`，表示进入两组、编码十二组。即使整块跳过，编码预算也不会缩短。
`skipped_chunks` 单列由粗粒度条件跳过的整块数。没有跳过整块时，块内的空调度
仍可避免实际更新。上述统计来自单独的诊断窗口。

连续提交时，若必须等待回放槽，运行时先提交当前批次中排队的命令，后续命令
仍可在同一批次内继续。计时区间的 `batch_totals` 记录可用的后端等待次数、
队列提交次数和命令缓冲区数，包含回放槽背压。

```sh
python benchmarks/graph_projected_terminal_bench.py --arch vulkan --mode predicate --budget 97 --group-size 8 --chunk-size 2 --schedule mixed
```

用 `--first-chunk coarse_conditional` 可在支持条件渲染的设备上对首块也做整块判断。
分组过长会增加单组任务包数量，分块过细会增加提交成本。按实际编译出的任务数核对
设备限制，分别与默认分块、单次检查和固定预算比较。

### 试算失败时恢复同一步

如果每一行只读写自己的旧值，可以在第一次改写前就地保存旧值，独立记录各类错误。等所有行完成检查后，按设备端的判定结果恢复整批。最后再公布已接受步数、拒步次数和首次拒步位置。这样，即使显示消费者漏掉一次拒步，下一次试算仍从已恢复的状态开始。

- 示例用两个独立的错误位分别记录负值和非有限值。某些 Vulkan 驱动会在合并浮点比较和指数位检查时漏判算术产生的 NaN 或无穷。对于直接检查浮点位型的计算任务，Forge 在 Vulkan 1.2 及以上创建管线时，按设备支持的精度请求 `SignedZeroInfNanPreserve`。JIT 和已有 AOT 包共用这条路径。旧版 Vulkan 或不支持相应精度的设备沿用原行为。部署时应同时验证计算得到和直接读取的异常值。
- 对于短小的恢复操作，可以在一个内核中先做并行试算，再用 `range(ti.select(rejected[None] != 0, n, 0))` 控制第二个循环。每次都要重置判定值。范围为零时仍可能有调度成本。
- 需要选择一组内核时，可把清除标志和并行试算分别放入 `if_then_else` 的条件序列，恢复放在真分支，最后的状态发布放在分支后。要求设备分支时显式使用 `native_required`。CPU 的可移植分支由主机选支。
- 有跨行依赖时，先对完整来源做快照，或把候选写入单独的缓冲区。在接受前不要对外发布候选、推进时钟或覆盖不可恢复的历史。模型应明确哪些状态需要恢复、哪些诊断计数要保留。以上写法只处理模型的显式拒步，不能恢复任意内核异常。

[可运行示例](../../benchmarks/graph_checked_update.py)比较主机精确判定、设备端控制循环长度和条件图。用 `python benchmarks/graph_checked_update.py cuda --every 8` 在第 8、16、24 等有效步之前各插入两次连续拒步。改用 `--every 0` 可测无拒步路径。`bound` 和 `guarded` 使用相同的预绑定参数。前者使用条件图，后者在图中调度一个逐行更新的核，成功时恢复循环长度为零。只有各行不会读取其他行已修改的状态时，才能在更新时逐行备份。首轮包括首次编译，后续轮次交替执行顺序。每个有效步的总耗时包括本轮建图、分配、上传、全部尝试、同步、最终读回及关闭。不同规模及拒步率应分别测量。

### 动态前沿与显示采样

`benchmarks/graph_frontier_bench.py` 在设备上轮换空队列、单源、条带、满载、
容量不足和周期多源网格。每层先处理当前前沿，再发布下一层有效数量并回收旧队列。
溢出时停止遍历并记录失败，下一次搜索重新初始化。达到预算时保留深度和剩余前沿。
求解端每次保存终态，显示端按需统计已到达的网格。增加一个读取统计值的当步命令，
即使停读显示也必须执行归约。

```sh
python benchmarks/graph_frontier_bench.py --arch vulkan --samples 11 --rounds 16 --period 8
python benchmarks/graph_frontier_bench.py --arch cuda --schedule short --budget 64 --period 8
```

按相同参数对照两个后端。切换 `--device-range` 可让每层循环直接读取设备上的有效数量。
`probe` 和 `retained` 是同一张控制图的两种调度，后者强制保留归约。
`masked` 用同样的采样请求展开全部层，`hand` 和 `control` 都不提供显示结果。
`reader` 额外保存每次搜索的统计值。比较 `p50` 和 `p95` 的第四项可计入批末取样时间。
前三项依次是每次遍历的提交返回、含完成耗时和整批的尾部等待。检查
`displayed_kinds`、`superseded` 和 `host`，避免把读到更少结果误当成等量加速。

### 连续采样与工作区占用

JIT 的 `observations="latest"` 和已收到请求的 `"requested"` 在提交前先尝试取得
观测槽。若只有显示会使用整组私有标量，且能证明每个值在本次读取前都会完整重写，
当原工作区仍在使用时，Forge 可以把这组标量绑定到已经取得的槽。槽位复用仍须等
原完成信号就绪。标量随槽保留，计入 `persistent_observation_bytes`，不会额外读回。
槽满时保留原有的合并规则。需要每份结果时仍用精确票据并承担相应的背压。

仅供显示的已完成快照在下一次显示提交的准备阶段仍持有原槽。缺参或形状不符时，
旧快照仍可读取，待处理的请求也会保留。成功替换无需额外读回。一旦执行可能写入
槽位，发射异常后就不能安全地恢复旧数据。

此选择限于默认自动单通道等待策略和 2 至 4 个观测槽。Vulkan 可用于普通回放和
已支持的设备控制。CUDA 要求能把观测与唯一条件循环按原顺序录入同一张图。
遥测、显式通道的工作区预留、指定存储方案和外部所有者保留原规则。
增加前值读取、当步读者或不确定写入都可能让原工作区重新成为必需。
回退只发生在确认后端未执行时。执行异常向调用方传递。

```sh
python benchmarks/graph_frontier_bench.py --arch cuda --early-history --rounds 4 --period 1 --samples 90
python benchmarks/graph_mpm_display_bench.py --arch vulkan --rounds 3 --samples 112 --backlog
```

在两个后端分别运行。每批采样次数不超过 `TI_GRAPH_OBSERVATION_SLOTS`，以便核验
每批最后一次请求确实交付。前沿的 `shared` 仍跳过停读时的归约，只保留原共享工作区。
`capture_submissions` 在计时外单测一次请求。`inclusive_us` 计入各图构造、预热、
批尾等待和轮询，首个模式还会承担共用内核的首次编译成本。计入的已知字节不含
驱动内部占用。比较 `local_bytes`、`local_captures`、`waits` 和整步时间，
提交返回提前可能只是把等待移到了批尾。

MPM 对照在原地清空网格前取质量和质量加权速度。`public` 由应用提供标量，
`private` 使用自动选择，`reader` 每步累积质量。CUDA 的 `trial` 仅在基准中
覆盖代价选择，仍须通过相同的依赖证明。直线 CUDA 图在这组负载上用独立标量
返回更早、完成更迟，默认保留共享工作区。`--backlog` 在计时后用精确票据占满槽，
检查停读期间的占用、恢复采样的代次以及未交付的精确结果。

### 遍历结果决定下一组命令

例如，网格前沿遍历结束后，只有部分单元可达时才需要标记访问情况、再从相邻
单元提取边界。全空和全满都只需清空旧边界。将前两个内核按顺序放入同一个
`if_then_else` 分支，另一个分支放入清空内核。后续统计、观测和历史记录仍按声明
的顺序读取边界。无需回读访问数，也无需复制条件或在每个内核里手写保护。

在下述 Vulkan JIT 私有标量轮换条件下，分支条件可以只读本步完整重写的标量。
分支任务也使用该值时，还要检查联合录制和所有可能的读者，详见下文的计数复用。
分支固有的调度参数仍沿用原绑定。条件或分支写入、先读旧值或访问不明时保留
原工作区保护。关闭观测后仍执行条件所需的归约。

```sh
python benchmarks/graph_frontier_boundary_bench.py --mode auto
python benchmarks/graph_frontier_boundary_bench.py --mode shared
python benchmarks/graph_frontier_boundary_bench.py --mode hand
python benchmarks/graph_frontier_boundary_bench.py --mode unrolled
python benchmarks/graph_frontier_boundary_bench.py --mode auto --sync
python benchmarks/graph_frontier_boundary_bench.py --mode portable
```

`shared` 保留单份归约工作区。`hand` 把邻居判断直接写进距离数组的遍历，
`unrolled` 还手工展开前沿循环。`portable` 使用同步分支选择，与 `auto --sync`
对照。异步模式每步保存精确记录，每批轮换一次显示位置。计时后单独核对完整
距离和边界数组。`reads` 只统计检查阶段的主机控制标量读取次数，不包括快照
交付或后端内部等待。额外数组占用与图内已知常驻量分别列出。

### 只发布已完成的遍历

运行 `python benchmarks/graph_frontier_commit_bench.py --arch vulkan`。
遍历后由 `switch` 决定如何发布。收敛后才复制距离场并发布代次，预算
耗尽或容量溢出时分别返回错误码，保留上一次成功的距离场。后续设备读者
先核对代次，再读取当步距离。清理前保存精确票据和按需显示的数据。

在既有 Vulkan 观测槽限制下，若单个条件内核总能在使用前完整定义私有
选择器，且分支动作和其他命令均不使用它，选择器也可以随槽轮换。
允许随后观测选择值。仅在某些情况下写入、读取旧值或提前观测都会保留
原工作区。轮换可能增加录制开销。

用 `--mode shared` 固定工作区，`public` 由应用提供选择器，`hand` 手写
带保护的发布内核，`unrolled` 还展开遍历。同步主机选择用 `--mode portable`
与 `--sync` 对比。可用 `--arch cuda` 运行 CUDA 对照。

### 仅在显示时统计到达单元数

把统计、观测和遍历写在同一张图里。显示端调用 `graph.request_observation()` 提出需求，
生产端每步照常调用 `graph.submit(bound, observations="requested")`，显示端通过
`graph.poll_observations()` 取得完整快照。设备读者仍须检查已发布的场是否属于当步。

在符合条件的 CUDA 和 Vulkan JIT 图中，条件求解后可以接一串显示专用内核。如果能够
证明私有标量被完整覆盖，剩余读者只有观测，未采样时就可以跳过这些生产操作。
所有可能选中的分支都参与依赖判断，包括读取上一步值的分支。新增当步读者后，保留
它需要的计算。先前必定执行的检查可以验证同一参数声明，循环体、分支体和同名的
另一声明不能替代该验证。遥测仍走原命令序列。

在有序条件分支之后，Vulkan 可以在未采样时把末尾符合条件的顶层普通调度一起录制，
保留内核顺序和必需写入。共享缓存只计一次，各段的任务数可能无法单独给出。
采样仍按原位置取值。

运行 `python benchmarks/graph_frontier_sampling_bench.py --arch vulkan`。
用 `--mode retained` 强制每步统计，`pair` 手动维护共享应用数组的两张图，
`hand` 手写发布保护，`unrolled` 同时展开遍历。比较 `--off`、`--rounds 1`
和默认的轮换请求。加上 `--history` 要求每步保存计数，此时不能用省掉统计的
`pair`。同时检查交付代次、准备耗时、等待和常驻字节。

### 在发布前后复用同一个计数器

例如，先统计已发布场中超过阈值的分量数，调用 `observe(step, above, name="before")`，
再用求解终态决定是否发布。随后用同一个私有标量 `above` 重新统计并观测
`after`。求解失败时场保持原值，当步读者根据版本号拒绝采样旧解。

在 CUDA 和 Vulkan 的普通 JIT 录制、循环和有序求解条件中，图可以分别判断前后
两次统计的用途。
这里每次统计都须无条件完整覆写该标量，且不能引入额外副作用。若只有显示需要统计，未采样步
可省去两次计算。若设备在覆写前保存第一份计数，则每步保留第一次计算。
分支或下一次提交仍要读取的计数也须保留。

```sh
python benchmarks/graph_projected_sampling_bench.py --arch vulkan --modes direct retained pair guarded_single guarded
python benchmarks/graph_projected_sampling_bench.py --arch vulkan --reader before --fixed --modes direct late pair
```

`direct` 只维护一张图，`retained` 每步执行两次统计。`pair`、`hand` 和
`guarded` 手动切换两张共享应用数组的图，后两者分别手写发布保护、再展开求解。
有当步读者时，这些双图还共用调用者提供的计数器。用 `hand_single`、
`guarded_single` 和小尺寸 CUDA 的 `block_single` 可以保留手写内核，改为
一张图和一个私有计数器。用 `--reader after` 改为保存
发布后的计数。多种模式按批随机交错，比较准备耗时请每次在新进程里只跑一种。
`--fixed` 在每批开头请求显示，默认轮换请求位置。

固定采样时，若每次采样都用原工作区，可能一直没有备用标量。在符合上述条件的
Vulkan 图中，若仍有当步读者且整组私有值均已证明每次重新定义，未采样步首次遇到
原工作区忙时，可以在已有观测槽上分配独立标量。它不改动槽中快照，
不增加槽数。取走快照不代表标量已用完，复用和关闭还要检查最后一次使用的完成信号。
`late` 只禁用这次提前分配。请同时比较记录缓存占用、尾部等待和整步耗时。

### 同一次统计的输出可以有不同的读取时刻

在 MPM 中，网格更新前存放动量，更新后存放速度。更新前求总质量和竖直动量，
更新后再求总质量和质量加权的竖直速度之和。两次可以共用质量标量，分别保留
两份动量，在清空网格前计算竖直动量变化除以总质量。若设备每步保存更新前的动量，
即使保存动作位于第二次统计之后，未采样步也必须保留第一次扫描。
若每步保存变化量，则两次扫描和换算都要执行。

CUDA 和 Vulkan 的普通 JIT 图逐次检查联合写入的所有输出。有的标量只写一次，
其他标量可以多次完整覆写。任一输出缺少证明就保留对应调度。首次写入前的
观测可能读取上一步的状态，不能依据后续覆写省掉它的来源。

普通顺序回放允许在第一条计算命令之前直接观测。例如，在入口读取步号和上一步的
清理标记。打包留在原位置。仅有观测、没有计算命令的图不走这一回放路径。

```sh
python benchmarks/graph_mpm_impulse_bench.py --arch cuda --reader before --samples 3
python benchmarks/graph_projected_sampling_bench.py --arch vulkan --entry --joint --active-change --modes direct guarded_single guarded fused
```

MPM 基准的 `single` 复用质量标量，`split` 手动拆成两个，`pair` 维护两张图。
`public` 和 `repeat` 独立运行同一组公开计数，便于检查浮点原子累加的波动。
`--active-change` 同时保留条件发布前后的活动量以求差，`--entry` 检查清理标记。

**MPM 采用边界。** 动量基准将末步仿射矩阵 `C` 与 `public` 逐分量比较，
要求 `abs(实测值 - 参考值) <= 1e-4 + 2e-4 * abs(参考值)`。每路输出
`C_mismatches`。任一分量超差即判失败，即使整体误差很小。RTX 5090 上使用
4096 粒子和 `--reader before`，CUDA、Vulkan 在 `--samples 3`（25 步）
和 `--samples 40`（321 步）均未通过。重复运行公开路径的 `repeat` 也超差。
独立的粒子到网格累加在第一次观测前就可能产生不同结果。依赖该精度的应用应保留
已验收的求解路径。

[同网格回归](../../tests/python/graph/test_graph_mpm_impulse.py)每步只做一次粒子到网格累加，
把相同网格交给直接执行和图执行两条路径。连续 25 步核对更新、粒子状态、可选读者和
网格清理。该对照用于隔离观测调度的影响，不能证明独立轨迹通过验收或推断其速度。

### 在设备决策后复用计数

投影求解可以仅在拒绝时记录旧场的高值计数，也可以仅在成功发布后记录。
即使分支先替换场再读取计数，读到的仍应是更新前的值。随后用同一个私有标量
统计发布场。若第二次统计仅供显示，未采样步可以省去这次扫描。

CUDA 和 Vulkan JIT 检查所有分支，包括默认分支。若条件也使用该值，
有序前缀中每次访问都必须只读，包括可能执行零次的循环体。可能写入、
访问不明或用作选择器时不采用这项证明。即使本步没有选中读者所在的分支，
第一次扫描也要保留。

Vulkan JIT 能把分支与周围命令一起录制时，选中分支可使用本步的独占计数副本。
采样和未采样两种录制都必须从同一提交中取得绑定。每个要移动的独占量都要在
本步读取前完整写入，控制绑定不参与这项替换。沿用单自动工作区、默认等待和
二至四槽的限制。跨步读取、分段执行和 CUDA 分支沿用原有约束。

```sh
python benchmarks/graph_projected_sampling_bench.py --arch cuda --reader rejected --joint --active-change --entry --modes direct split pair guarded_single guarded fused
python benchmarks/graph_frontier_retry_bench.py --arch vulkan --modes direct split retained pair guarded guarded_pair unrolled
```

队列示例用已到达的格子数判断是否重试并记录重试规模，再复用计数器统计两跳内的格子。
加上 `--history`，第二次统计也成为每步必需。可对照拆分计数器的 `split` 和
拆分图的 `pair`。少一次扫描不一定减少提交或共享存储等待，选用前还应比较
手写条件保护和展开方案的整步时间。

**续算时只保证游标有序。** `--ordered-cursor` 启用网格续算。直接路径的游标
在同一队列按序使用，计数仍独占。`canonical` 与 `direct` 使用相同的图和录制缓存，
前者关闭采样和未采样步的临时存储借用。使用三个观测槽复核下列命令。

```sh
python benchmarks/graph_frontier_retry_bench.py --arch vulkan --ordered-cursor --history --samples 128 --modes canonical direct split guarded ordered reuse_ordered unrolled
python benchmarks/graph_projected_sampling_bench.py --arch vulkan --entry --joint --active-change --fixed-thresholds --reader rejected --samples 144 --modes direct canonical split ordered pair guarded_single fused
```

非独占 RTX 5090，八步一批，轮换每批的显示位置。计入整批完成和轮询后，
网格续算的整步均值从 495 降至 327 微秒，批均值 P95 从 686 降至 424 微秒。
已知常驻从 3292 增至 4724 字节。若游标也独占，两个版本都要等待。
投影求解的整步均值从 436 降到 340 微秒。手工分图为 279 微秒，手写保护并
合并扫描为 188 微秒。手写路径仍有优势。已知常驻不含驱动、主机元数据和
应用数组。改变结果数组的长度或别名关系可能增加后端参数存储，即使观测槽数不变。

**检查录制常驻。** 轮换输出目标时，除了观测槽数，记录数组长度和别名关系。
例如在四槽投影图中，每两步更换一次结果数组并精确取回一份观测。4096 步内，
将轮换的目标数从 1 增到 17。所有目标长度相同时，末次检查的
`persistent_argument_bytes` 为 20496。目标长度每次相差 32 个元素时为 97312。
两组的 `persistent_observation_bytes` 都是 272。这些值对应本次录制和完成次序，
不能当作进程显存上限。

### 在独立求解域之间复用录制

如果每个域反复使用自己的场、控制量、负荷和历史数组，可以对同一张图
分别调用一次 `graph.bind(args)`，按实际到达顺序提交相应的绑定。
设备端更新负荷和场内容不需要重新发布绑定。更换数组或修改按值参数时，
仍要用 `update()` 或重新绑定。域之间不能通过图内跨步私有状态暗中传值。

在支持临时标量轮换和分槽录制的 Vulkan JIT 图中，自动通道的精确提交
（包括与显示共用一份结果）优先选择上次服务同一稳定绑定版本的空闲槽。
每槽只留一份弱引用。相同修订号、长度或存储地址不能证明是同一版本。
遇到未完成的临时使用，仍要检查完成信号。没有合适的槽时按原顺序处理，
不会为命中录制增加等待、提前读取结果或增加槽数。单独显示、原始字典、
显式通道和遥测沿用原选择规则。每个结果仍按本次提交的输入和写入顺序计算。

```sh
python benchmarks/graph_projected_domains_bench.py --samples 256
python benchmarks/graph_projected_domains_bench.py --samples 192 --stride 2 --sizes 509 1018 1527 2036 2545 3054 3563 4072
```

设 `TI_GRAPH_OBSERVATION_SLOTS=4`。每批把各域推进一步，打乱顺序，等待完成后
逆序读取精确结果。计时包括提交、等待及取回，首批单列。用 `--fixed-order`
保持顺序，用 `--modes separate` 单测逐域建图。

共享 RTX 5090 上，默认的四个长度为 509、1018、1527 和 2036。下表为
每域每步的均值 / 批均值 P95（微秒），以及末次检查的已知参数字节。
`first` 只关闭空闲槽偏好，`direct` 使用正常提交。

| 请求 | first | direct | 逐域建图 | 参数字节（first → direct） |
| --- | ---: | ---: | ---: | ---: |
| 四域乱序，全部精确 | 493 / 739 | 431 / 566 | 416 / 542 | 52572 → 14748 |
| 四域固定顺序，全部精确 | 417 / 505 | 416 / 523 | 417 / 656 | 14748 → 14748 |
| 四域乱序，长度都为 4096 | 557 / 861 | 457 / 596 | 454 / 690 | 13716 → 13716 |
| 八域乱序，隔次精确 | 597 / 818 | 569 / 808 | 441 / 642 | 119020 → 119020 |

四域乱序组各另起进程，计入初始化、建图、绑定和首批，161 批内
`first`、`direct`、`separate` 分别为 777、727、948 微秒，不计进程启动。
八域隔次精确时，逐域建图分配了八个观测槽，已知参数为 43904 字节。
稳定域多于可用槽时仍要比较逐域建图的首次成本与长期复用收益。
不能从槽数推断全部常驻，也不能保证尾延迟下降。

### 区分有序更新和显示专用的独占存储

私有数组默认独占。只有应用已经保证对数组的所有访问都有序时，才考虑
`exclusive_submission=False`。这个参数本身不建立顺序。下面的基准只用一个
提交者、一个图实例和一条有序设备执行流，计数器没有外部读写。仅对原始计数和
续算时的种子游标显式取消独占。私有状态属于各自实例，不能把同一段有状态的计算
分发到相互独立的工作区通道。

CUDA 和 Vulkan JIT 确认未采样步保留的命令后，检查这些命令实际使用的私有参数。
若其中没有独占存储，默认等待策略下的自动单通道可以保留前次独占完成信号，
不在此步等待。下次采样仍须尊重该信号。联合扫描只要仍写一个独占目标，或者后续
计算还要读取独占值，就要继续保护该存储。显式指定工作区通道、满载报错和遥测
保留原有的准入行为。这项检查不扩大槽位轮换范围。

```sh
python benchmarks/graph_projected_sampling_bench.py --arch vulkan --reader rejected --entry --joint --active-change --modes direct ordered_high ordered pair guarded_ordered guarded
python benchmarks/graph_frontier_retry_bench.py --arch cuda --resume --modes split ordered pair guarded_ordered guarded_pair unrolled
```

对照仅高值计数非独占的 `ordered_high` 和所有原始计数非独占的 `ordered`。
派生的显示值保留独占。队列的 `--resume` 让符合条件的遍历在下一步沿用队列、
深度和种子，完成、溢出或决定放弃重试后才由设备推进种子。两跳计数仍独占，
加 `--history` 可让每步都需要它。比较工作区申请和等待次数时也要比较整步耗时。

同样满足上述单提交者前提且保留重试记录时，`reuse_ordered` 在重试决策后
复用到达计数器。下一步读重试记录，所以两跳计数可以覆盖到达计数。
两次观测仍分别取得各自位置的值。加 `--history` 时，这样可以免去每步对
独立独占计数器的写入。可用 `guarded_reuse_ordered` 对比手写条件写入。
这些选择都由基准显式指定。

### 在设备决策后一起录制显示与清理

把观测放在输入仍有效的位置。例如先记录已发布的计数，再清理场。
CUDA 和 Vulkan JIT 提交可将顶层 IF 或 switch 后最后一串普通 kernel
与快照打包一起录制。打包仍在清理前读取原值。决策、各分支和前面的循环
都留在原位。即使没有显示请求，逐步写入历史需要的扫描也会保留。

未采样步的末段合并需要至少两个保留段。采样步中，Vulkan 也可以在决策前
或两次决策之间合并普通计算和打包，通常在控制边界停止。CUDA 只合并末段。
在受测求解中，于循环前单独合并缩短了提交时间，却延长了整步完成时间。

每个工作区实例独立缓存录制结果。私有工作区不轮换且含独占绑定时，每组命令
可以共用一份缓存。没有独占绑定且容量不超过四槽时，首次使用每个获准的
快照槽才为其分配缓存。更大的非独占环通常在采样步保留原分段。槽位变化只改变
打包目标，跨步保留的计数仍在原地址。

`public` 让应用持有计数器，未采样步仍须留下最终值。例如保留重试记录时，
队列先记录到达数，再用两跳数覆盖它。同一名称请复用同一参数声明，
重新声明可能阻止合并。遥测和同步 `run()` 保留原有分段。仅凭合并不能省略
生产者、轮换存储或跳过工作区等待。

```sh
python benchmarks/graph_projected_sampling_bench.py --arch vulkan --entry --reader accepted --joint --active-change --fixed-thresholds --rounds 1 --modes segmented tail_direct direct ordered pair guarded_ordered fused
python benchmarks/graph_frontier_retry_bench.py --arch vulkan --resume --history --modes segmented_reuse_ordered tail_reuse_ordered reuse_ordered public pair guarded_reuse_ordered guarded_pair unrolled
python benchmarks/graph_projected_sampling_bench.py --arch cuda --entry --trial --reader rejected --modes segmented_public public idle_ordered ordered pair guarded
```

`segmented` 与 `direct` 使用相同的生产者检查。`tail_` 各组仅合并末段。
求解基准的 `idle_ordered` 只合并未采样步。`joined` 和 `capture_runs` 分别统计两种录制包含的原始计算段数，
不能据此推断物理提交次数。用 `--rounds 1` 逐步显示。与手写方案比较时，
请分别检查构造、首步、稳态完成和批尾等待。一次录制仍可能提交多个命令缓冲。

### 让设备分支决定哪些操作执行

队列用 `if_then_else` 在当步前沿符合条件时记录重试。下一步先读记录，再决定
是否开始新种子。投影用 `switch` 区分接受、未收敛和无效负载，仅在接受时发布场。
把事件记录和需要的计数读取放在对应分支中。例如试算被拒绝时，先读上次发布的
计数，再用同一存储统计试算场。显示请求不决定是否重试或发布。

Vulkan JIT 已将平直的自动 IF 或 SWITCH 降为间接调度时，可以把条件、参数包生成、
各分支的间接命令和前后计算一起录制。两侧都要有普通计算，至少一侧还要有观测。
各分支改写选择器前，设备就已锁定本次选择。原屏障与间接调度都保留。未采样步只
省去已证明仅供显示的工作。能合并采样步时，不轮换的独占工作区可保护一份录制。
没有独占存储时，最多为四个不同快照目标分别保留录制，其他槽走原分段。
分支之前带设备循环的情况见下一节。

单工作区通道的稳定绑定可在绑定或更新时一起校验私有选择器与观测源。符合条件且
有可录制末段的 CUDA 自动分支也能复用校验，发射边界不变。原始字典和易变绑定仍需
在回放时校验。绑定校验只确认存储身份和布局，不能据此推断选择器当步值、其他流的
执行顺序或读取是否完成。

```sh
python benchmarks/graph_frontier_retry_bench.py --arch vulkan --resume --samples 96 --modes branch_ordered branch_single branch_public unrolled_ordered unrolled adaptive_reuse_ordered
python benchmarks/graph_projected_sampling_bench.py --arch vulkan --entry --trial --reader rejected --fixed-thresholds --samples 96 --modes branch_ordered branch_single branch_public guarded_ordered guarded adaptive_ordered
```

`branch_ordered` 要求非独占数组只在一条有序流上使用且无其他使用者。默认独占用
`branch_single`。`branch_public` 在没有请求时也保留对外可见的计数写入。三者都保留
固定展开或有保护的迭代，只把最后的选择从手写保护移到图中。队列加 `--history`
可强制保留两次扫描。试算去掉 `--entry` 就只在分支后采样。`adaptive` 还改变了循环实现。

一台 RTX 5090，驱动 610.88，三槽，每批八步轮换一次请求，共 96 批。首步另计，
整步中位/P95 微秒计入提交、末票等待和轮询。Vulkan 有序分支的队列、投影分别为
370/456、235/303，手写单图为 350/391、192/255。CUDA 分别为 237/248 对 140/146、
125/138 对 59/70。对延迟敏感时请保留手写路径作比较。Vulkan 一次录制仍要生成参数包并
执行间接调度。分别启动进程单跑各模式，比较构造、首次执行和 `inclusive_us`，
可避免共用已预热的内核。

### 用循环的末次检查决定下一步

队列可让设备 WHILE 决定何时退出。循环体只遍历当前活动范围，然后无条件发布
下一层。前沿为空或发生溢出时，循环必须在再次交换队列前停止。循环结束后由 IF
记录是否重试，再按需统计两跳范围。下一步先读重试记录，再决定是否换种子。
应用可以去掉逐层保护和重复调度。

对于一个自动平直 WHILE，Vulkan JIT 可把**循环之后**的工作、随后的自动 IF 或
SWITCH 和剩余普通计算一起录制。循环也可以放在分支条件中必经的位置。循环
仍做初始检查，即使预算为零也一样。完成每次迭代后再检查一次。条件有写入等
副作用时，每个检查点仍只执行一次。后段直接使用终态，不会再次执行循环。

合并要求分支已经支持间接调度，分支后有普通计算，循环后有符合条件的观测。
循环前的录制可单独缓存。每段非独占录制最多接纳四个不同目标。任一录制不能
接纳当前槽时，本次采样走原分段。快照仍在破坏性清理前完成打包。遥测、同步
执行、选中分支内的循环和显式配方沿用原路径。

```sh
python benchmarks/graph_frontier_retry_bench.py --arch vulkan --resume --budget 16 --samples 72 --modes unrolled_ordered branch_ordered loop_ordered
python benchmarks/graph_projected_sampling_bench.py --arch vulkan --entry --trial --reader rejected --fixed-thresholds --samples 96 --modes ordered direct public branch_ordered guarded_ordered guarded
```

默认独占工作区用 `loop_single`，公开计数器用 `loop_public`。`loop_ordered`
仅适用于一条有序流，非独占存储不能有其他使用者。加 `--history` 后每步都要执行
第二次扫描。无保护循环体只能在迭代有效时执行。掩码调度仍须满足原有条件。

在一台 RTX 5090 上使用驱动 610.88、三槽和 128×128 网格。首步单列，72 批，
每批八步轮换一次显示请求。表中为整步中位微秒，包含提交、等待末票和轮询。

| 预算 | 设备循环与 IF | 展开与 IF | 手写保护 |
| --- | --- | --- | --- |
| 7 | 268 | 229 | 212 |
| 16 | 288 | 365 | 358 |
| 32 | 385 | 635 | 616 |

请在同一行内比较，预算会改变哪些前沿触发重试。短遍历仍是手写保护更快。
另测 96 批，Vulkan 投影循环为 292 微秒，手写单图为 203 微秒。CUDA 16 层
队列循环为 540 微秒，手写单图为 183 微秒。这些结果不能作为默认切换阈值。

### 用一张普通图保留更多精确结果

例如，队列按固定上限展开有保护的遍历层，记录重试，再把到达数的存储用于显示
两跳范围。慢读者持有多份精确票据时，也可以把观测留在原处。超过四槽时，CUDA
和 Vulkan 的普通 JIT 图在未采样步可以一起回放保留下来的命令。重试仍读取当步
到达数。保存历史或向应用公开计数器时，两跳扫描也须执行。跨步读者会保留前一步
的末次定义。

这条路径适用于普通内核和标量观测组成的平直序列，允许在首次写入前观测。跨段重新
声明同名公开零维数组时，要核对维度、类型和梯度要求。每次调度仍保留原参数检查。
包含设备分支、显式配方或外部提供方命令的图沿用各自的准入规则。

在 Vulkan 上，未采样命令可合并的普通图还可以录制采样步。独占存储保护一份共享
录制。没有独占存储时，为前四个不同的快照目标各保留一份录制。后续目标沿用原分段，
不驱逐已有录制，也不减少可用槽数。CUDA 沿用已有采样路径。逐份保留精确结果仍会
有背压。槽位已满时，尚未满足的显示请求会保留到以后。

启动进程前设置 `TI_GRAPH_OBSERVATION_SLOTS=8`。

```sh
python benchmarks/graph_frontier_retry_bench.py --arch vulkan --resume --samples 96 --modes unrolled_ordered unrolled unrolled_public unrolled_single
python benchmarks/graph_projected_sampling_bench.py --arch cuda --entry --trial --reader rejected --fixed-thresholds --samples 96 --modes guarded_ordered guarded guarded_single
```

`unrolled` 和 `guarded` 分别用两个入口共享状态。带 `_single` 的单图保留默认独占。
仅在单一有序流且无其他使用者时选择 `_ordered`。例子仍使用手写展开或保护条件。
应用可以去掉第二个入口和按显示需求切换入口的逻辑。用 `--rounds 1` 逐步显示，
用 `--off` 停止显示。队列加 `--history` 可保留每步读者，或把 `--resume` 换成
`--carry --stream` 以固定状态大小。

要比较准备代价，每个进程只运行一种模式。单张 RTX 5090 的 CUDA 队列对照中，
整步中位数从原分段的 145 降到 136 微秒，计入构建和首步后，769 步均摊从
621 升至 643 微秒，双图为 696 微秒。短作业仍可能适合较少的录制。

### 为下一步保留计数

若首次完整覆写私有标量前有读者，它可能需要上次提交的末次写入。入口观测和
不一定会执行的分支读取都算。首次读取前须初始化状态或加条件保护，同一段有状态的
计算要使用同一个图实例。

在满足条件的 CUDA 和 Vulkan JIT 路径上，图每步都保留末次写入并固定该标量的地址。
上次结果的最后读取与下一次完整覆写之间，仅供显示的统计仍可按需省去。图须能证明
每次写入完整，并能区分各版本的读者。部分更新、未知副作用或分支中可能写入时不拆分。
联合扫描只要有一项输出仍需使用就会保留。

```sh
python benchmarks/graph_frontier_retry_bench.py --arch vulkan --carry --stream --modes direct split retained ordered pair unrolled
python benchmarks/graph_projected_sampling_bench.py --arch cuda --trial --reader rejected --joint --active-change --entry --modes direct split ordered pair guarded_single guarded fused
```

`--carry` 用前一步的到达数、活动队列和溢出状态决定是否续算，省去逐步重试记录。
两跳统计排在新的到达数之前。加 `--history` 要求两次统计每步都做，或加 `--stream`
省去逐步审计记录。`--trial` 让选中的分支先记录前一步发布场的高值计数，再分别统计
候选解和已发布场。只有候选解的扫描完全取决于显示需求。可用 `split` 单独分配计数器，
用 `pair` 维护两个共享状态的入口，与单图比较。省去扫描不保证整步更快。

### 将阈值绑定到图

用 `builder.private_scalar("high", ti.f32, 0.6)` 可以让同一个内核处理不同阈值。
JIT 图把不可变参数留在原绑定中。判断显示计算能否省略时，类型匹配、范围合法的
固定 i32 整数和 f32 浮点数无需逐步验证。公开参数仍要保留必要的输入检查。
`--fixed-thresholds` 改变阈值的提供方式，`--fixed` 单独控制请求时机。

在 CUDA 普通顺序回放中，若同一私有标量有多次完整写入、其中部分只供显示，
而当步读者仍需工作区，未采样步也可以借用已有槽的独立存储。
这要求整组私有值每步重新定义，使用默认自动通道，观测容量为二至四。
采样地址保持不变。未分配过槽、备用标量仍忙或明确指定通道时沿用原工作区。
额外地址会增加录制缓存开销。小规模、短批次未必更快。

```sh
python benchmarks/graph_projected_sampling_bench.py --arch cuda --fixed-thresholds --joint --reader after --modes guarded_single guarded_wait guarded fused
```

`guarded_wait` 和小尺寸 CUDA 的 `block_wait` 关闭未采样步借用，与对应的
`_single` 使用相同内核。`idle_reuses` 含计时窗口外的七个核对步骤。

### 只显示比例，设备保留原始计数

例如，分别统计场中超过两个阈值的分量，用高阈值计数除以低阈值计数，
显示万分比。空场显示零。只观测最终比例即可。若条件发布前后用同一组
私有标量各算一次比例，没有采样时可以省去四次计数和两次换算。
若设备每步保存发布后的高阈值计数，仍需执行最后一次高阈值计数。
如果改成一次遍历同时写出两个计数，只要一个结果仍有读者，就保留整次遍历。

每次写入都须在读取目的地前无条件完整覆盖它。全部输出都须是可证明互不别名的
私有标量。分支或循环可能写入、覆写不完整、还有可见副作用或无法证明访问关系时，
不能这样省略。只供显示的多级计算可以逐级省略。若某条命令还要验证公共输入，
它用到的那一版计数也会保留。

```sh
python benchmarks/graph_projected_sampling_bench.py --arch vulkan --ratio --modes direct pair guarded_single guarded fused
python benchmarks/graph_projected_sampling_bench.py --arch cuda --joint --reader after --modes direct pair guarded_single guarded fused
python benchmarks/graph_frontier_cadence_bench.py --arch cuda --median-rank --result-only --cadence burst
```

`--joint` 把两次计数放入一个循环，`fused` 用双图并在同一内核中计算比例。
`omitted` 统计计时外最后一个未采样步由图省略的调度，手动分图不计作自动省略。
比较相同读者、采样频率和规模下的整步时间，分别检查首次录制和缓存占用。

### 同一步读取多个状态

例如，队列初始化写入 `active`，循环每轮改写它，结束后另一个命令消费终态。
在初始化和循环之间调用 `builder.observe(active, name="entry")`，在循环之后调用
`builder.observe(active, count, name="terminal")`。两份结果使用同一次提交的序号，
各自保存声明位置的值。无需为入口数量增加暂存数组和复制内核。若终态还要用于
当步计算，仍把它直接传给消费命令。显示可以停读或合并，消费命令仍会执行。

在满足上面工作区配置的 CUDA JIT 图中，一个受支持的条件循环及其前后的普通调度
可以与多个观测一起录制。首次条件之前和终态之后的打包按实际命令数划分，
不会把入口复制移入循环。每个观测在原位置读取，后面的写入仍可覆盖原数组。
同一槽的所有输出使用一组绑定。精确票据保留原来的完成与背压约定。

### 当步统计与观测共用一个标量

例如，前沿遍历结束后，归约内核把已访问数量写入图私有的零维数组。
显示采样这个数，随后设备上的历史记录也读取它。历史记录要求每步都执行归约。
本次提交取得观测槽且标量可用时，归约、打包和记录可以使用该槽的同一份临时标量，
直到整次提交完成。应用仍然只声明一份 `private_ndarray`。

在上述单通道、2 至 4 槽的配置中，结构化 JIT 图使用默认等待方式，不指定节流器、
遥测或通道时，Forge 检查整组私有标量。当步命令所读的标量必须由普通调度
在第一次使用时完整重写，之后到下一次完整定义前须能证明为只读。CUDA 在观测槽上轮换
私有标量仍要求单个控制节点，支持连同快照一起录制，且循环内部不使用该标量。

Vulkan 和 CUDA 的非嵌套循环可以按顺序使用统计值。例如，在遍历结束后计算已访问的单元数，
下一个循环可以直接用它搜索距离中位数。Forge 核对第二个循环实际提交的条件和
循环体中每一次访问。即使该循环可能一次也不执行，仍保留产生这个输入的归约。
CUDA 保持循环读取的私有地址不变，后续写入仍可单独判断。
两次定义之间，快照取得当时的值，必需命令或循环只要可能读取该值，就保留
产生它的计算。某一次定义只给快照用时，在不影响输入检查的前提下，停读
可以单独省略这次计算。调度顺序保持不变，也无需给每一次定义另建数组。

例如，先数出超过求解阈值的分量并写入设备历史，再用同一标量计算超过显示阈值
的分量数。停读时仍然逐步记录前一项。又如，搜索用到达数量计算距离中位数，
随后才可重用该位置统计中位数以内的单元。若还要逐步记录后一个计数，停读
也会保留这次归约。以下命令分别覆盖这三种情况。

```sh
python benchmarks/graph_projected_solve_bench.py --arch vulkan --reuse-coverage --rotate-display --rounds 4 --unobserved-tail 12
python benchmarks/graph_frontier_cadence_bench.py --arch vulkan --median-rank --cadence burst
python benchmarks/graph_frontier_cadence_bench.py --arch vulkan --record-rank --result-only --cadence changes
```

在首次写入前读或采样旧值、跨调度累加、条件覆盖、循环内改写、使用该标量
作为谓词、计数器、状态或循环携带量，以及访问或别名信息不足时，保留原工作区。

在上述 Vulkan 结构化图中，快照可以只包含最终结果。比如，应用希望取回
距离中位数和对应代次，无需为了复用存储而把已访问数量也加入 `observe`。
私有中间量仍须通过整组定义与读取检查。若同一图还包含独立的显示统计，
只有满足观测专用条件的计算才可以在停读时省略。

没有请求、显式关闭观测或显示因槽满而跳过时，当步归约和历史记录仍按顺序执行。
在 Vulkan 上，如果原工作区仍忙，Graph 可以复用以前采样时已经分配的私有标量。
即使应用还没取走快照，只要写入、打包和当步读取均已完成，票据里的结果就和
后续计算相互独立。此时不占新槽、不提前读回，也不会把未满足的显示请求清掉。

反过来，取走快照释放了槽，标量可能仍在供后续计算使用。Graph 另查这次使用的
完成信号。新采样可以用原工作区计算和打包。没有可用标量时仍须等待原工作区。
关闭时也会等未完成的使用。没有采样过的图不会为了减少这类等待去分配观测槽。
CUDA 结构化循环保留采样时的复用策略。为其未采样步骤切换地址或额外录制，在混合负载下
没有稳定降低整步成本。精确票据仍逐份交付。检查
`internal_storage_waits` 时也要查看 `observation_arena_waits`、批尾等待和整步耗时。
每个使用新标量的槽都可能增加存储和录制成本。

```sh
python benchmarks/graph_frontier_cadence_bench.py --readers --cadence cycle --samples 144
python benchmarks/graph_frontier_cadence_bench.py --arch vulkan --readers --cadence pulse --samples 96
python benchmarks/graph_projected_solve_bench.py --coverage --rotate-display --rounds 9 --samples 120
```

前沿对照都把访问量逐步写入设备历史。`reader` 使用图私有标量，
`reader_ticket` 为显示另持精确票据，`reader_public` 由应用管理标量，
`reader_unrolled` 还手写展开并持票。投影求解的 `--coverage` 在发布代次前
统计超过阈值的分量数，分别检查快照和逐步历史。手写组使用应用标量。
CUDA 上规模为 64、128、256、512 时还比较专用的单线程块求解。

前沿的 `reader_shared` 和求解的 `shared` 只在基准里关闭槽内临时存储，保留同样的
命令录制方式和调度试选。用同进程交错顺序比较完成耗时，另用 `--only` 单独计入
准备和首步。分段对照还会改变提交次数，适合单独检查。

```sh
python benchmarks/graph_frontier_cadence_bench.py --arch vulkan --readers --cadence burst --samples 96
python benchmarks/graph_projected_solve_bench.py --arch vulkan --coverage --rotate-display --rounds 4 --unobserved-tail 12 --samples 72
python benchmarks/graph_frontier_recovery_bench.py --arch vulkan --reader --entry --early-history --samples 48
```

前两组先保留一次显示和三份精确记录，再连续计算十二步，批末才等待并取值。
求解的 `--unobserved-tail` 是每批额外的计算步数，计入所有整步耗时和设备历史。
前沿的 `reader_attached` 和求解的 `attached` 只允许采样步骤使用槽内标量。
`scratch` 统计未采样步骤实际复用标量的次数。恢复基准对照第一次关闭显示、
停止轮询、恢复轮询及再次关闭显示时的占用、积压和设备记录。

```sh
python benchmarks/graph_frontier_cadence_bench.py --arch vulkan --median --cadence changes --residency
python benchmarks/graph_mpm_motion_bench.py --samples 64 --rounds 8
```

中位数基准的 `reader_staged` 额外复制一份给第二个循环，`reader` 直接传入。
MPM 基准在粒子更新后归约网格速度峰值，清空网格，再用该峰值估算位移对应的
二分次数。每步记录，快照延后取回。估算不改变求解步长。标量计算很短时，
把整个循环写在单个内核中的 `serial` 路径仍可能更快。

```sh
python benchmarks/graph_frontier_cadence_bench.py --arch vulkan --median --result-only --cadence burst --samples 96
python benchmarks/graph_mpm_motion_bench.py --result-only --samples 96 --rounds 8
python benchmarks/graph_projected_solve_bench.py --arch vulkan --separate-display --rotate-display --rounds 4 --unobserved-tail 12 --samples 72
```

`--result-only` 在前沿基准保留两段设备历史，只取回代次、搜索上下界和轮次。
在 MPM 基准中，网格峰值保留在设备历史中，采样只取回代次、轮次和剩余谓词。
投影求解的 `--separate-display` 每步记录超过 0.0006 的分量数，采样时另统计
超过 0.6 的分量数。比较调度策略时须固定快照字段和请求节奏。用更小的快照
对比完整快照只能说明消费需求发生变化后的开销。

对已允许掩码试选的图，若观测切分了计算，或有多个观测，采样和停读都沿用当前选择。
每种实际运行的控制路径分别按槽缓存含快照的录制，另可保留不采样的录制。
停读只去除打包和已证明可省略的工作。单个不切分计算的边缘观测可以保留原有分段。
这项优化会增加首次录制时间和常驻字节。尤其是长循环，减少提交不保证缩短整步。

```sh
python benchmarks/graph_frontier_bench.py --arch cuda --entry --early-history --adaptive --rounds 16 --period 8 --samples 120
python benchmarks/graph_frontier_recovery_bench.py --entry --early-history --reader
python benchmarks/graph_projected_solve_bench.py --snapshots --rounds 4 --samples 120 --only auto
```

前沿基准用 `manual` 手写暂存入口值，`shared` 保留分段和共享工作区，
`split_reader` 与 `reader` 都在当步写入统计值。用 `--residency` 单独检查批尾
已知存储和积压。恢复基准会停止轮询再恢复，按实际交付代次核对入口和终态。
求解基准在发布前后取同一计数器，每批按相反顺序取回全部精确结果，计时包括解码。
将 `--only auto` 换成 `--only segmented`、`--only hand` 分进程比较准备成本，
把批长调到高于槽数可检查逐项保留时的背压。

### 逐份保留与显示切换

需要逐步记录时，直接保留 `graph.submit(binding)` 返回的票据，按需调用
`ticket.observations()`。例如，循环前记录初始队列长度，在终态发布后记录访问数，
随后复用原数组。两处读数都属于这张票据。反序读取、再次读取以及修改返回字典
都不会改变其他读取的结果。只看最新状态时仍可在同一绑定上切回 `"requested"`。

受支持的 JIT 动态控制图可以在取得精确观测槽后，将满足前述条件、本步完整重写的
私有标量绑定到该槽，避免等待上一份统计使用完共享工作区。沿用前述单通道、
2 至 4 槽及后端资格。精确轮换要求默认等待方式，未指定节流器、遥测或工作区通道。
直线图的精确提交继续预留原工作区。若又有一个当步命令依赖统计值，停读时也执行
该归约，且按实际使用的存储等待。入口和终态的打包顺序始终不变。

带观测的 JIT 图在提交节流准入后复制传入的原始参数映射，先检查键名，再申请工作区和观测槽。
缺少参数或传入多余参数不会挤走旧包，也不会消费显示请求。值、形状和别名仍需在
最终绑定上检查。这些检查失败前可能已经为精确票据保存旧包。

槽满时，新的精确提交可能等待最早一份工作完成。回收前将仍须保留的精确结果
复制为该票据独有的字节串。读取票据时才展开字典。CUDA 从已完成的页锁定缓冲区
一次复制整份主机数据，各设备源的拷贝仍按原序入队。主机可见和延迟复制路径按
各源的字节范围写入。`observation_materializations` 和 `observation_host_readback_bytes`
计入因槽满提前保存的结果，重复取值不重复计数。槽数限制设备快照和相应的暂存，
长期持有精确票据仍会带来与份数成正比的主机占用。显示请求不会挤走精确票据，
无可用槽时请求保留到后续可采样的提交。

```sh
python benchmarks/graph_frontier_exact_bench.py --arch cuda --adaptive --rounds 8 --samples 144
python benchmarks/graph_frontier_exact_bench.py --arch vulkan --rounds 4 --samples 96
python benchmarks/graph_frontier_exact_bench.py --only probe --adaptive --rounds 8 --samples 24 --hold 1024
```

默认 4 槽。`serial` 使用同样的观测和共享工作区，`probe` 允许自动轮换，
`public` 将统计标量交给调用方维护，`unrolled` 同时手写固定展开。
`reader` 另有当步写入。每批等待末张票据后反序读取全部采样结果。
`submit_us`、`decode_us`、`p50_us` 和 `p95_us` 为批内平均每步耗时的分位数，
`tail_us` 为整批末次等待的中位数。`inclusive_us` 还分摊了构造和首步。
比较独立冷启动时逐个使用 `--only`，避免首组独担共用编译。
`--residency` 抽查 Graph 已知字节。`--hold` 在计时后追踪 Python 分配，
占满槽后连续请求显示 32 步，释放一份再检查恢复代次和全部旧结果。
两种诊断都不包含驱动内部总占用。

### 精确票据和显示并发读取

工作线程用 `ticket.observations()` 读取精确结果时，主线程可以继续提交。
只要完整字节串已属于票据，设备槽即可回收，无需等待读取线程展开字典。
展开失败可以重试，已复制的字节不会重复读回。若复制本身失败，仍保留源数据。
轮询显示时，只有成功生成返回值才消费该样本。

复制尚未结束时，显示只能复用空槽或已完成且允许替换的槽。新精确提交可以
先保存另一个已完成的结果。若所有槽都在被读者复制，任一读者归还槽或复制失败
都会让提交方重新检查。没有可安全复用的位置时，精确提交仍可能阻塞。
`observation_arena_waits` 统计等待设备完成的次数，不能用它排除主机锁上的等待。

```sh
python benchmarks/graph_frontier_concurrent_bench.py --arch vulkan --pressure display
python benchmarks/graph_frontier_concurrent_bench.py --arch cuda --pressure exact --inline
python benchmarks/graph_frontier_concurrent_bench.py --pressure exact --boundary copy --pause-ms 4
```

基准使用至少两个槽。每批填满后，最早的精确票据交给工作线程，主线程继续
提交并在批末收齐结果。显示组保留最新请求的代次，精确组逐份取回。
`--inline` 在主线程先取回最早一份。`--pause-ms` 只用于模拟复制或解码期间的
线程暂停，默认不注入。比较整步时须包含最后一次设备等待和工作线程结束前的等待。

### 同一步交给精确记录和显示

JIT 图每步都要记账、偶尔需要显示时，显示方可以独立调用
`graph.request_observation()`。例如，前沿搜索先记录入口工作量，循环结束后
再记录访问数，设备端同时把访问数写进本步历史。生产方照常提交整张图。

```python
# The display can arm this request independently of the producer.
graph.request_observation()
tickets = [graph.submit(binding, observations="exact_and_requested") for _ in range(8)]

# The two consumers may run in either order.
sample = graph.poll_observations()
records = [ticket.observations() for ticket in tickets]
if sample is None:
    sample = graph.poll_observations()
```

- `"exact_and_requested"` 每步保留精确票据，仅在请求待满足时向显示方提供同一份
  快照。无请求时显示计作 `idle`，仍须执行全部精确观测。`"exact_and_latest"`
  每步也向显示方提供快照。普通 `True` 仍只交给精确票据，不响应显示请求。
- 两种共享模式都按精确提交申请槽，可能因槽满等待。显示共用同一完成标记、
  槽和不可变字节串，双方分别解码，各自可修改返回的字典。每份快照只需一次
  主机读回。票据丢弃后显示仍可读取，显示被替换或图关闭也不撤销已交付的
  精确票据。长期保留票据会增加主机占用。
- `sample.index` 按参与显示的成功提交计数，包含空闲与跳过。若还混用纯精确或
  关闭观测的提交，应以 `sample.sequence`、`sample.workspace_lane` 或快照中的业务代次
  确认来源。显示取最新可读结果，不保证逐份交付。若精确读者正在复制，轮询可
  先取另一份可读快照或返回 `None`。同一张图的提交和轮询仍受生命周期锁保护。
- 共享模式要求后端支持随完成标记就绪的读回。不满足时在执行前拒绝。可用原有
  精确提交并由应用转交票据。只需显示时使用 `"latest"` 或 `"requested"`。
  这里不改变 AOT 接口。

```sh
python benchmarks/graph_frontier_mixed_bench.py --dual --arch vulkan --device-range --only reader --stall 180
python benchmarks/graph_frontier_mixed_bench.py --dual --arch cuda --adaptive --device-range
python benchmarks/graph_projected_solve_bench.py --dual --rotate-display --reuse-coverage --rounds 5 --unobserved-tail 4
```

前沿基准轮换每批的显示位置，交替两种读取顺序。`reader_ticket` 由应用保留
指定票据，`reader_unrolled` 还手写展开循环。`--stall` 在计时后停止轮询，
保留精确消费并检查恢复代次。求解基准保留整批精确结果并在未采样尾段之后
校验显示记录、当步覆盖数和求解结果。各路径可用 `--only` 分进程计入准备成本。

### 同一绑定上交错显示和逐步记录

例如，求解器在一个窗口开始时采一次显示，随后连续保存若干步精确结果。应用决定
哪些步必须逐份保留、何时停止持票以及何时再请求显示。两类提交可以用同一份图和绑定。

```python
graph.request_observation()
graph.submit(bound, observations="requested")
records = [graph.submit(bound) for _ in range(8)]
records[-1].wait()
display = graph.poll_observations()
if display is not None:
    show(display.values)
for record in records:
    log_step(record.observations())
```

如果精确提交必须回收最近一次显示所在的槽，JIT 会在原本就要等待的完成点
保存那一份显示的完整字节。同步 `run()` 需要该槽时也一样。后续轮询仍能取得它
原来的序号、通道和各位置的值。新的显示成功采样后可替换这份结果。
槽位数量不变，Graph 最多额外保留一份因回收而移到主机的显示。
这份数据计入 `persistent_observation_bytes`，取走或替换后解除占用。
强制保存也计入 `observation_host_readback_bytes`，即使之后没有轮询。
如果暂时不显示，停止请求能省下这部分复制。

槽满时优先复用已放弃且已完成的槽。只要还有未完成的使用，就不会提前回收。
所有槽都被精确票据占用时，显示仍可跳过，未满足的请求仍保留。示例中的
`display` 可能为空或来自更早的采样，建议观测应用代次。指定步的结果必须交付时
保留那一步的精确票据。应用保留过多票据仍会消耗主机内存。

```sh
python benchmarks/graph_frontier_mixed_bench.py --adaptive --rounds 8 --samples 144
python benchmarks/graph_frontier_mixed_bench.py --arch vulkan --rounds 4 --samples 96
python benchmarks/graph_frontier_mixed_bench.py --only auto --adaptive --rounds 8 --samples 36 --stall 300
python benchmarks/graph_projected_solve_bench.py --mixed --rounds 9 --samples 120
```

前沿每个窗口有一次显示，`--rounds` 指之后的精确步数。`auto` 在窗口末轮询，
`eager` 提前等显示，`ticket` 由应用另持一张精确票据，`unrolled` 再手写展开。
`reader` 和 `reader_ticket` 额外在设备上逐步写入当步统计。整步耗时包含取值，
`tail_us` 只表示整窗末次等待。`--only` 可独立计入准备和首次运行。
`--stall` 在计时后停止轮询，交替请求、直接采样和空闲，继续逐份核对精确值。
求解基准的 `--rounds` 包含第一步的显示，反序取完后续票据再轮询。

### 在一份 CUDA 循环定义上比较两种执行方式

对于已经允许 `masked_execution=True` 的循环，使用 `lowering_mode="auto"`，
保留默认分块，重复提交同一份 `graph.bind(...)` 绑定。应用仍只声明一次条件和循环体。
两条原生路径都可用时，Forge 可以在已有的批尾 `ticket.wait()` 上比较条件图和设备谓词
控制的掩码图。每次提交只执行一次。不要为了试选额外等待，也不要给不能安全掩码的
循环打开此选项。

当前试选要求单个自动工作区通道、一个无嵌套控制的 WHILE、1 至 16 轮，条件与循环体的调度数乘以
预算不超过 64。带观测的 JIT 图还可以在循环之后有一个自动 IF 或 SWITCH。
无论本步采样与否，都要在同一决策前无条件执行同一循环。有序条件中的循环可以参与，
分支体内的循环不参与。保留选择器读取、所选分支、快照和清理的次序。
私有存储仍默认独占。只有单一有序流且没有其他使用者时，才能显式复用非独占计数器。

当各分支体只含普通数组或标量调度，且循环按上界展开后加上全部分支体仍不超过
64 次调度时，同一次比较还可涵盖末端选择。否则只改变循环。分段录制时，条件图在设备端
选择分支，掩码图在任何分支体执行前锁存选择器。分支可以覆写选择器。每次选择只计算
一次条件，保留条件副作用。

未采样时，两种循环都可以把整步录进一张 CUDA 图。条件循环仍在设备端提前退出。
循环结束后，两种路径都依次录制选择器计算、锁存、带门控的分支体和清理。
未选中的分支也有发射成本。旧原生库缺少此能力时，条件循环和末端选择继续分段。
沿用已有未采样计划，保留必需的
读者和清理。所有调度都必须是普通调度，并对同一组绑定有一致的声明。锁存的
i32 选择器必须与实际绑定指向同一分配中偏移为零的四个字节。分配改变时要命中
匹配的录制或重新录制。独立 IF 可在循环谓词最后一次读取后复用它。
若循环处于 SWITCH 条件内，两者的控制存储仍须分开。

采样步使用一至四槽时，符合合并条件的循环可以把原有快照打包一起录入 CUDA 图。
使用完整计算序列，保留未采样时可省去的生产者。循环和分支之间的快照仍在锁存前打包。
每个物理命令最多读取四个值，确定分支位置时按物理命令计数。每种循环除未采样缓存外，
每槽最多一份缓存。更大的环形缓冲、绑定有歧义或原生库不支持时继续分段提交。
两种路径沿用原有槽位准入、读回和覆盖规则。

稳定绑定可以在发布时一次转换未采样录制所需的数组和标量，转换结果和原对象由绑定版本持有。
更新时先准备新版本再发布。借用暂存时绕过未采样路径的预转换参数。

合并采样在首次使用时单独准备参数。对同一绑定版本和同一写入目标，条件与掩码
路径共用一次转换。切换到槽内暂存时替换对应参数。录制只缓存一个版本的参数，
用弱引用按版本对象区分。交替绑定可能需要反复准备。每次回放仍检查访问权、
运行时资源和分配签名。

CUDA 显示已有独立的锁页副本且复制完成时，直到下一次可能写入该副本前，
旧显示仍可读取。原生调用拒绝参数、设备已执行但尚未发起读回就报错，都能保留它。
失败前的设备副作用仍可能生效。一旦可能开始复制，就不再交付旧字节。
主机可见的打包缓冲可能在图执行中被改写，仍在发射前替换。

准备返回未发射时，停止试选，普通路径只执行
尚未发射的部分。合并录制对应整步，单独录制的分支只剩分支体。发射后抛错
直接向上传递，不重放。

参与比较的绑定调用共用已注册的门控内核。条件循环的循环门控始终开启。
只有分段条件选择才让分支体门控始终开启。各条路径仍需单独录制并占用设备存储。普通路径、
参与比较的条件图和掩码图分别缓存。字典调用仍走普通路径。

保留明确指定的配方。普通字典、遥测、阻塞等待、显式通道、
带节流的提交和其他后端不参与。绑定更新后重新收集证据。通常比较连续提交
4 至 128 步且及时等待的批次。合并循环和末端选择时也可以比较更短的批次。
未等待的票据不会触发轮询。

带观测的 JIT 图可以交替显示和精确记录。例如，应用在三批中分别提交 5、9、13 步，
只在第一批和第三批开头需要显示，每批还需保留 4 份精确记录。应用照常声明
`observations` 并在需要结果时等待，省去按批长另建图或手动切换调度的工作。

- 每批都一样时，周期为一批。对于交替变化的消费方式，检查最近 8 批的
  长度、各步的消费方式和实际采样位置，按间距累计连续匹配次数。
  长度为 2 至 8 批的序列连续出现两次后，
  从下一批重新计时。比较单位是完整周期，按周期内的总步数分摊各批从提交到等完的
  总时间。两批之间应用处理结果的时间不计入试选。
- 只保留描述和计时，试选本身不持有票据。批内改变消费次序、漏采或批长不符时，
  丢弃不匹配的测量，不把后半批当作独立样本。批内相邻提交之间或进入等待前
  停顿超过 1 毫秒会中断学习。无规律的请求可能一直走条件图。

以下两组基准在同一份允许掩码的循环上关闭（`conditional_*`）或允许（`adaptive_*`）
试选。用 `looponly_*` 单独试选循环，用 `separate_*` 同时试选末端分支并保留分段录制。
用 `splitchoice_*` 仅合并掩码循环，条件循环仍与末端选择分段。`fullcycle_*` 保留这种
录制方式，沿用原 12 周期比较。`idleonly_*` 合并两种循环的未采样步，逐次转换参数。
`boundidle_*` 在此基础上预先转换稳定绑定。两者的采样步均分段。
`batchonly_*` 再合并采样步，忽略短批次计时。`adaptive_*` 也比较短批次。
`percall_*` 保留自适应试选，每次采样都重新转换参数。
`comparison.prepared_capture_slots` 统计计时结束后当前版本仍缓存参数的目标槽数。
用 `ungrouped_*` 仅关闭读回源合并。`comparison.readback_sources` 列出计时结束时
各个已分配观测槽的读回源数量，空列表表示没有分配槽。
投影各模式使用同一带计数器的扫描。
用 `--load-profile short` 或 `--load-profile long` 在相同预算下改变提前退出
比例。`reference_sweeps` 列出各输入所需轮数，不含掩码或展开路径上的空跑。
使用默认轮次预算和八位置轮转时，`--load-profile alternating` 每八批在零轮与六轮间切换。
`reversed` 将计时批次的第一组改成满载。计时后检查 `comparison.idle_choice` 和
`comparison.joined_conditional`，分别表示掩码循环和条件循环成功发射过未采样合并图。
`comparison.arm_trial` 还涵盖分段掩码分支缓存的创建。
`prepared_arguments` 表示绑定已完成参数准备。`sampled_conditional_slots` 和
`sampled_masked_slots` 分别统计两种循环成功录制的采样槽数。这些标记都不能判定最终选择。
`period` 是匹配周期的批数，`measurement_batches` 是一次完整计时的批数。
手写保护、展开和融合对照改变了实现。
默认每批轮换一次请求位置。覆盖八个位置需要 16 批确认周期，之后再用 48 批
即可提前选择，完整比较需要 96 批。复核最快需要 32 批。
加 `--fixed` 固定在每批第一步，或加 `--off` 关闭请求。要比较构建、首次使用和
`inclusive_us`，每次只指定一种模式，分别启动进程。

```bash
python benchmarks/graph_frontier_retry_bench.py --arch cuda --resume --samples 192 --modes conditional_reuse_ordered looponly_reuse_ordered separate_reuse_ordered splitchoice_reuse_ordered unrolled_ordered
python benchmarks/graph_projected_sampling_bench.py --arch cuda --entry --trial --reader rejected --fixed-thresholds --samples 192 --modes conditional_ordered looponly_ordered separate_ordered splitchoice_ordered guarded_ordered
```

下表使用一张 RTX 5090、三个槽和每批八步，在以上命令中加 `--fixed`，
每种模式单独启动进程。单位为微秒。P50、P95 取 192 批的整步均摊耗时，
包含试选。提交列为每步提交中位数，等待列为**八步整批**末票等待的中位数。
最后一列将构建与首步一并计入 1,537 步。手写对照使用单图。

| 工作负载和模式 | P50 | P95 | 提交 | 整批等待 | 含准备均摊 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 重试队列，分段 | 178 | 318 | 88 | 728 | 472 |
| 重试队列，合并 | 168 | 329 | 59 | 863 | 455 |
| 重试队列，手写展开 | 135 | 138 | 37 | 770 | 374 |
| 投影，分段 | 93 | 220 | 88 | 26 | 394 |
| 投影，合并 | 71 | 219 | 52 | 144 | 367 |
| 投影，手写保护 | 61 | 67 | 51 | 56 | 265 |

主机更早返回，末票等待增加。队列和投影的已知常驻存储分别从 1,816 增至 2,704
字节、从 2,876 增至 3,956 字节，不含驱动内部分配。合并的未采样步只需一次后端提交。
条件图和分段核对路径仍分别为五次和三次。额外核对步改变了等待节奏，提交次数
取决于该步实际执行的路径。

在原 12 周期比较下，轮换请求并交错运行各模式时，合并使队列和投影的整步均值
分别从 251 降至 243 微秒、
从 147 降至 142 微秒，但中位数分别从 257 升至 269、从 183 升至 193 微秒。
此前另一组对照中，从只试循环改为同时试选分段分支，均值分别从 281 降至 244 微秒、
从 170 降至 145 微秒。替换专用路径前应检查完整分布。

下面只改试选策略，保留同一份合并录制。沿用上述 RTX 5090、三个槽和每批八步，
去掉 `--fixed`，在同一进程中交错执行每行的三种模式，各 192 批。
表内为整步均值和 P95，单位为微秒，含试选、末票等待和轮询，不含构建与首步。

| 负载 | 原 12 周期 | 轮转试选 | 手写单图 |
| --- | ---: | ---: | ---: |
| 重试队列 | 243 / 347 | 217 / 342 | 140 / 145 |
| 投影 | 147 / 232 | 119 / 225 | 60 / 69 |

```bash
python benchmarks/graph_frontier_retry_bench.py --arch cuda --resume --samples 192 --modes unrolled_ordered splitchoice_reuse_ordered fullcycle_reuse_ordered
python benchmarks/graph_projected_sampling_bench.py --arch cuda --entry --trial --reader rejected --fixed-thresholds --samples 192 --modes guarded_ordered splitchoice_ordered fullcycle_ordered
```

两组的掩码执行均从 96 批增加到 136 批。节省来自减少试选中代价较高的批次。
固定位置不启用提前判定。主机和设备负载会影响计时。投影改为 `--load-profile short --size 1048576`，
采集 144 批时，一组整步均值从 322 升至 363 微秒，反序复测则从
263 降至 243 微秒。不能据此承诺尾延迟或大规模加速。

要单独比较条件循环的录制方式，保留同一轮转规则，改变未采样步如何执行末端选择。
下表使用同型号 GPU 和相同槽数，系统负载有波动。每行四种模式在同一进程交错运行。
每格为整步均值 / P50 / P95，单位为微秒，包含试选、等待和轮询，排除构建和首步。
只作行内比较。

| 负载 | 关闭试选 | 仅合并掩码循环 | 两种循环均可合并 | 手写单图 |
| --- | ---: | ---: | ---: | ---: |
| 重试队列 | 659 / 694 / 902 | 354 / 234 / 822 | 300 / 239 / 572 | 191 / 188 / 239 |
| 投影 | 342 / 288 / 627 | 188 / 97 / 608 | 150 / 101 / 373 | 81 / 78 / 115 |

```bash
python benchmarks/graph_frontier_retry_bench.py --arch cuda --resume --samples 192 --modes conditional_reuse_ordered splitchoice_reuse_ordered idleonly_reuse_ordered unrolled_ordered
python benchmarks/graph_projected_sampling_bench.py --arch cuda --entry --trial --reader rejected --fixed-thresholds --samples 192 --modes conditional_ordered splitchoice_ordered idleonly_ordered guarded_ordered
```

两种试选均执行 56 批条件循环和 136 批掩码循环。合并条件循环后，均值和 P95 降低，
中位数略升。每种模式另起进程，队列已知常驻从 2704 增至 3600 字节，投影从 3956
增至 4844 字节，不含驱动内部分配。计入准备后按 1537 步均摊，队列从 613 降至
584 微秒，投影从 459 降至 445 微秒。手写单图分别为 455 和 320 微秒。
投影改用 `--load-profile alternating --size 4194304 --samples 240` 时，均值从 378
降至 364 微秒，最慢一批均摊却从 760 升至 941 微秒。需要可预测的调度时保留固定路径，
试选无法保证延迟上界。

**短任务，每批轮转请求一次。** Windows、RTX 5090、驱动 610.88。首步后各模式交错
运行 192 批，每批八步。从提交到等完末张票据并轮询显示，按批均摊到每步。
表中为均值 / P50 / P95，单位微秒。三种试选均执行 56 批条件循环和 136 批掩码
循环。手写单图分别展开重试和逐轮保护投影扫描。

| 任务 | 关闭试选 | 合并未采样步 | 再预备参数 | 再合并采样步 | 手写单图 |
| --- | --- | --- | --- | --- | --- |
| 重试 | 251 / 252 / 268 | 120 / 97 / 186 | 119 / 97 / 185 | 115 / 94 / 174 | 80 / 80 / 84 |
| 投影 | 180 / 178 / 190 | 84 / 68 / 117 | 81 / 66 / 117 | 77 / 67 / 107 | 55 / 54 / 61 |

```bash
python benchmarks/graph_frontier_retry_bench.py --arch cuda --resume --side 65 --budget 7 --samples 192 --modes conditional_reuse_ordered idleonly_reuse_ordered boundidle_reuse_ordered adaptive_reuse_ordered unrolled_ordered
python benchmarks/graph_projected_sampling_bench.py --arch cuda --entry --trial --reader rejected --fixed-thresholds --size 256 --load-profile short --samples 192 --modes conditional_ordered idleonly_ordered boundidle_ordered adaptive_ordered guarded_ordered
```

独立计数显示，采样步的后端提交次数在重试中从 7 次降至 1 次，在投影中从 4 次
降至 1 次。首次录制仍可能等待。各模式单独启动进程，从仅合并未采样步到两项
改动都开启，已知常驻分别从 3600 增至 4584 字节、4844 增至 5932 字节，未计
驱动和主机参数存储。计入准备后按 1537 步均摊，分别从 379 降至 376 微秒、
378 降至 346 微秒。提交提前返回，批末等待可能随之增加。

将 `adaptive_*` 换为 `batchonly_*`，关闭短批次比较，用 `--rounds 1` 逐步采样
并等待。均值分别从 311
降至 231 微秒、242 降至 206 微秒，投影最慢一步却从 369 升至 1874 微秒。
恢复每批八步，投影改用 `--size 1048576 --load-profile reversed --samples 144`，
均值从 177 升至 180 微秒。合并采样步需要额外录制，整步收益取决于负荷。

另做独立诊断，在原有试选入口之后固定合并图的执行方式。按固定条件、固定掩码、
自动试选和手写单图的顺序，交错运行，短队列均值 161 / 93 / 113 / 81 微秒，
短投影 198 / 96 / 131 / 80 微秒。固定掩码仍会发出空跑工作。投影扩大到
16777216 项，上界 12 轮，七个输入合计只需两轮，112 批均值为
691 / 582 / 620 / 622 微秒，自动试选最慢一批均摊 1113 微秒。
这组诊断只反映本机切换调度的代价，无法据此决定普遍适用的提前退出阈值。

**短批次和当步读者。** 同一张 RTX 5090，首步后交错运行 240 批。两种配置
使用相同的合并录制，分别排除（`batchonly_*`）和计入（`adaptive_*`）短批次。
表中为从提交到等完并轮询的每步均值 / P95，单位微秒。手写列为展开或保护的单图均值。

| 任务 | 每次等待的步数 | 排除 | 计入 | 手写单图 |
| --- | --- | --- | --- | --- |
| 重试 | 1 | 232 / 277 | 204 / 261 | 167 |
| 重试 | 2 | 186 / 223 | 147 / 217 | 125 |
| 重试 | 3 | 179 / 214 | 133 / 203 | 106 |
| 投影 | 1 | 200 / 248 | 200 / 241 | 171 |
| 投影 | 2 | 148 / 173 | 148 / 172 | 118 |
| 投影 | 3 | 133 / 151 | 120 / 142 | 97 |

每两步等待时，两种配置每步都只提交一次。首次录制掩码图会增加等待。各起独立
进程，队列已知常驻从 2352 增至 4584 字节，投影从 3036 增至 5932 字节，
未计驱动和主机参数存储。逐步等待时，队列最慢一步从 330 升至 1163 微秒。

```sh
python benchmarks/graph_frontier_retry_bench.py --arch cuda --resume --side 65 --budget 7 --rounds 2 --samples 240 --modes conditional_reuse_ordered batchonly_reuse_ordered adaptive_reuse_ordered unrolled_ordered
python benchmarks/graph_projected_sampling_bench.py --arch cuda --entry --trial --reader rejected --fixed-thresholds --size 256 --load-profile short --rounds 2 --samples 240 --modes conditional_ordered batchonly_ordered adaptive_ordered guarded_ordered
python benchmarks/graph_projected_feedback_bench.py --samples 240
python benchmarks/graph_projected_feedback_bench.py --samples 240 --writer index
```

默认配置下，闭环基准等到**当步精确票据**完成再决定下次负荷。接受则翻倍，最高 4096，
拒绝则降到四分之一。显示轮询共用同一份快照。主机写回的输入只有一个 f32 元素，
因此 `fill` 可以覆盖整个输入，局部更新不可照用。下标写入还会分配暂存并同步。

4096 项投影的三种配置都接受 163 次、拒绝 78 次，每步读回 48 字节。
使用 `fill`，排除首步后，原策略、短批次试选和手写单图的均值为 296 / 262 / 207
微秒，精确读回中位数为 143 / 97 / 81 微秒。两种策略的 P95 均约为 305 微秒。
另起进程改用下标写入，短批次试选仅更新输入的中位数就达到 13.2 毫秒。
这项成本受设备和运行时影响，可能主导整步耗时。

**轮换输入。** `--lanes` 指负荷数组的元素数。它们共用一份已发布的场和一个
Graph 工作区通道。每步只更新刚用过且后面还要用的元素。`--writer kernel`
等本批最后一张票据完成，主机逐张读取精确结果，在同一设备流上逐项写回后
再提交下一批。这里假设没有外部并发访问，一批内每个元素最多用一次。
用 `--writer index` 对照同步下标赋值。只有单元素输入才能用 `fill`。

当设备可以独立做决定时，`--writer device` 在已有清理核中等最后一个读者
用完再更新该元素，同一批内可以再次使用。精确模式仍检查每张票据，显示共用
最后一张。只有设备反馈可以选择 `--readback display`（每批一次）或 `off`，
两者都保留设备当步读取。独立主机参考逐项核对历史、发布场、清理和最终输入数组。

```sh
TI_GRAPH_OBSERVATION_SLOTS=3 python benchmarks/graph_projected_feedback_bench.py --lanes 4 --rounds 4 --samples 192 --writer device --readback exact --modes canonical_ordered adaptive_ordered guarded_ordered
```

对于已合并录制的 CUDA 循环和末端选择，工作区占用可能阻塞下一次采样。
使用绑定、自适应调度、自动工作区通道和两至四个观测槽时，如果无采样路径
只需显式非独占的私有状态，采样可借用槽内暂存。每个独占输出都必须能证明
会被完整覆写。跨步计数保留原地址，原完成信号继续保护工作区。槽完成后
才能复用两个局部标量（此处 `share` 和 `delta` 共八字节）。
基准中的 `canonical_ordered` 仅关闭这项替换。

RTX 5090 上运行 4096 项，以上三种模式的 769 步结果一致，接受 516 次、
拒绝 253 次，每种读回 36,912 字节。排除首步后，按每批耗时除以四统计，
原存储和局部暂存的均值 / P95 / 最大值分别为 200 / 240 / 1096 和
191 / 226 / 1369 微秒，手写图均值为 161 微秒。每步提交中位数从 155 降至
95 微秒，返回后的等待及解码从 29 增至 79 微秒。内部存储等待从 576 次降至零。
含缓存的已知常驻字节从 12,764 增至 16,860，未计驱动和主机参数存储。

前两种模式换序跑 384 批，按原顺序列出均值为 193 / 184 / 157 微秒。
每批两步的两次结果方向不同（204 到 208、223 到 205 微秒）。每批八步跑
192 批，内部等待减少 1344 次，槽等待从零增至 507 次。精确票据仍有容量
限制，槽满时仍需等待读取完成。

**逐步精确反馈。** 在同一进程比较以下三种模式以分离采样参数转换成本。
比较构建和首次使用时，每次只指定一种模式，分别启动新进程。

```sh
TI_GRAPH_OBSERVATION_SLOTS=3 python benchmarks/graph_projected_feedback_bench.py --writer kernel --lanes 4 --rounds 1 --samples 1024 --modes percall_ordered adaptive_ordered guarded_ordered
```

在同一张显卡上，含首步各接受 686 次、拒绝 339 次。排除首步后，三组均值为
256 / 236 / 219 微秒。提交中位数从 106 降至 90 微秒，返回后的精确等待及
解码为 91 / 89 微秒。前两种模式换序，测量 1536 步，按原顺序列出均值为
239 / 227 / 203 微秒。P95 从 301 降到 283 微秒，最大值从 1206 增至 3701 微秒。
计时样本会影响调度决定。两种自适应模式的已知设备和读回存储相同，
额外的主机参数表未计入。

换序后改用 `--writer device --rounds 8 --samples 192`，两种自适应模式的
每步均值都约为 181 微秒，槽等待从 363 次增至 497 次。
减少提交时间并不保证吞吐提高。

**减少相同精确包的 CUDA 复制次数。** 已合并录制且只有一个自动工作区通道时，
同一观测槽内的同类型标量可以共用一个私有数组。各打包命令仍在原位置读值，
写入互不重叠的区间，因此同一值被覆写前后都可以采样。末尾读回到锁页内存时
每个数组只复制一次。票据固定字节时恢复原分组顺序，再按原方式解码。
视图不符合要求的槽沿用分散缓冲。同步读取同样使用该槽的实际布局。

只对原来就允许合并录制、使用一至四槽和附带锁页读回的 CUDA 图启用，
并要求至少省去三次复制。短队列从三个源合成一个源时，提交缩短但整步收益
不稳定，因此保留三个源。大环、主机可见打包和延迟读回沿用原布局。

```sh
TI_GRAPH_OBSERVATION_SLOTS=3 python benchmarks/graph_projected_feedback_bench.py --lanes 4 --writer device --readback exact --rounds 8 --samples 192 --modes guarded_ordered adaptive_ordered ungrouped_ordered
```

RTX 5090 上，含首步三种模式都接受 1028 次、拒绝 509 次，各读回 73,776 字节。
十个 i32 和两个 f32 按类型合并后，每槽读回源从七个减至两个。两次自适应运行都用
168 批掩码。排除首步，每批耗时除以八，均值 / P95 / 最大值从 194 / 233 / 1044
变为 180 / 220 / 816 微秒。手写图为 181 / 200 / 654 微秒。每步提交中位数从
120 降至 108 微秒，余下等待及解码为 57 / 55 微秒。槽等待从 383 增至 601 次。
两种自适应模式的已知常驻均为 16,860 字节，手写图为 8444 字节，未计驱动和
主机元数据。合并会增加视图描述符，也可能需要在主机重排字节。

改用 `--rounds 4 --samples 384`，自适应均值从 187 降至 176 微秒，手写图为
169 微秒。八步只在末步采样时收益很小（85 到 84 微秒）。机器忙时，部分主机
反馈和大规模投影复测出现退化。应保留实际所需读者，按整批与有竞争力的实现对照。

设备上的当步读者也可以依赖显示值。投影基准用 `--metric share` 按基点记录
发布场的覆盖率，用 `--metric delta` 记录发布场与试算场的活跃项数之差。两者都
核对整段设备历史，包括试算被拒绝和没有主机观测的步骤。

显式启用的 CUDA 循环与末端 IF 或 SWITCH 合并后，单自动工作区可以复用二至
四槽观测区内的临时存储。每个独占输出都必须证明在使用前完整覆写。生产者和
必需读者在完成前使用同一组地址。拒绝分支读取的上一步计数仍留在原有序存储中。
遇到争用时，未采样步可以借用已有槽的空闲临时存储，保留槽内完整结果，也不会
为此新建观测槽。后续捕获会单独检查借用是否完成。没有安全可用的槽时，仍按
原工作区的完成条件等待。

```bash
TI_GRAPH_OBSERVATION_SLOTS=3 python benchmarks/graph_projected_feedback_bench.py --metric share --lanes 4 --writer device --readback display --rounds 8 --samples 192 --modes canonical_ordered adaptive_ordered guarded_ordered
```

RTX 5090 上三组各交付 193 份显示。排除首步，从提交到完成并取回显示的每批
耗时除以八，均值 / P95 / 最大值依次为原工作区 244 / 387 / 593 微秒、
复用 169 / 398 / 621 微秒、手写守卫图 202 / 263 / 697 微秒。工作区等待
从 1344 次减至 653 次。含参数存储的已知常驻从 6852 增至 13500 字节，未计
驱动和主机元数据。改为四步一批、每步精确读取时，工作区等待减少，均值却从
321 升至 323 微秒。从头关闭观测时没有槽可借。

机器非独占。另一组 128 批的末步显示对照中，复用耗时 184 微秒，相同分类型
读回的手写守卫图为 213 微秒。显式允许两个派生标量在单设备队列上顺序复用后，
手写图为 99 微秒。运行时不会根据显示频率推断这项更强的应用保证。

**Vulkan JIT 中的跨步读取。** 投影求解拒绝当前试算时，分支可以读取上次发布的
计数，同时本步记录活跃数差。显式声明按队列顺序使用的计数保留原地址。
独占的派生量若都能证明在读取前完整定义，就可以借用独立的临时存储。
这适用于合格的控制图和手写守卫图。若需要跨步保留的值本身是独占的，
仍须使用原工作区。即使关闭显示，本例也保留当步读者所需的归约。

单自动工作区、默认等待策略和二至四槽下，首次采样前遇到争用可以只分配
第一槽的私有标量。第一次分配快照包时，槽继承临时存储尚未完成的使用记录。
如果一直没有采样，关闭图时也会等待该次使用完成。首次采样后只借用已有槽的
临时存储。精确票据保留完整结果，槽满时显示可以跳过。显式指定工作区时
仍按原完成条件等待。

```bash
TI_GRAPH_OBSERVATION_SLOTS=3 python benchmarks/graph_projected_feedback_bench.py --arch vulkan --metric delta --lanes 4 --writer device --readback off --rounds 8 --samples 144 --modes canonical_ordered adaptive_ordered canonical_guarded_ordered guarded_ordered
```

非独占 RTX 5090 上，4096 项、至多六次迭代，计入完成的每步均值在循环图上
从 429 降至 306 微秒，手写守卫图从 303 降至 250 微秒。两种固定工作区对照
都禁用临时存储借用并保留相同的录制缓存。各组都没有读回快照包。两个私有
标量共八字节。计入后端参数后，循环图已知常驻从 2456 增至 4848 字节，
守卫图从 3188 增至 6364 字节，未计驱动和主机元数据。

四槽、每批精确读取四步时，循环图均值从 544 降至 419 微秒，批均值 P95
却从 625 升至 675 微秒。若应用能显式保证所有派生量只在单队列上按序使用，
仍可更快。运行时不会根据显示频率推断这项保证。

**主机逐步获取准确决策，显示只取批末。** 投影示例在主机只需知道各步是否接受时，
可用 `--readback decisions` 在清理前每步记录一位。批末精确票据含已完成步数、
最近 31 个决策（最低位最新）及末步完整显示。主机检查结束位置，按执行顺序读取
本批对应的位。每批至多 31 步，每项负荷至多访问一次，再次使用前必须完成反馈。
无效输入和迭代预算耗尽都阻止发布，并按同一规则降低负荷。设备历史仍区分两者。

需要中间步骤的采样值、版本或拒绝原因时，保留默认的 `--readback exact`。
显示请求共享批末精确票据。`--display-every 0` 关闭显示请求，主机仍精确读取。
两种读取都可以用 `--writer batch` 通过一次发射写回主机决策，跳过不再使用的负荷。
这些选择由应用显式作出，Graph 不会自动舍弃中间结果。

```bash
TI_GRAPH_OBSERVATION_SLOTS=3 python benchmarks/graph_projected_feedback_bench.py --compare-host --metric share --lanes 8 --rounds 8 --samples 128 --modes adaptive_ordered guarded_ordered
```

对照随机交错四种读写组合，把主机写回后的同步计入所在批次。RTX 5090 上各组
含首步接受 733 次、拒绝 292 次，都交付 129 份完整显示。读回量从 49,200 降至
6708 字节。排除首步，每批耗时除以八，自适应图逐步完整读取并逐项写回为
198 微秒，改为读取决策后为 120.5 微秒，再用一次批写回为 99 微秒。最后一种组合
在手写守卫图上为 94 微秒。自适应图 P95 从 234 降至 157 微秒。交换模式顺序后
均值从 202 降至 108 微秒。每批只有一步时，每份包从 48 增至 52 字节，没有稳定
加速。比较启动成本应分别启动进程。测量不含额外同步的连续执行时，单独指定
写回和读回方式。

合并 CUDA 循环和末端分支时，如果周期中有**一至三步的短批次**，按完整周期
重复到至少覆盖四次等待。一批的周期重复四次，两批或三批的周期各重复两次，
其余周期一次即可。应用仍在原处等票据。整组使用同一调度，按总步数分摊
各批从提交到完成的时间。换绑或匹配失败时丢弃未完成的计时。

比较单位跨越多次等待时，两条路径各预热一个单位，再依次运行掩码、条件、
条件、掩码。这样两条路径都覆盖前后位置和奇偶位置。只有一条路径的较慢单位
仍比另一条的较快单位少用超过 20% 的时间，才会提前选择。复核时交换两条路径
的次序，仅允许同一优势方提前续用。复核发现反转或比较结果不明确时，完成全部
12 个单位。

其他试选先用条件图运行四个比较单位。完整比较时排除两种调度各自首次测量。
通常余下五次掩码测量至少四次比条件图中位数快 10% 以上才选掩码。
合并录制且观测轮转时，负荷可能逐周期交替。若剩余奇偶周期的耗时范围完全分开，
则按奇偶分组，**两组**都要求最慢的掩码周期耗时低于同组最快条件周期的 90%。
这样可以避免一条路径有三个短周期、另一条有三个长周期造成误判。只用已有计时，
不向主机读回负荷计数。
选择最多沿用 48 批，连续明显变慢时提前重测。试选会增加首次录制、缓存和部分批次的
耗时。主机干扰可能影响选择。无法接受偶发长批次时，保留固定路径。

```sh
python benchmarks/graph_frontier_cadence_bench.py --cadence cycle --samples 144
python benchmarks/graph_frontier_cadence_bench.py --cadence changes --samples 288 --only auto --residency
python benchmarks/graph_projected_solve_bench.py --rotate-display --rounds 9 --samples 120
```

前沿基准的 `changes` 依次切换为每三批显示一次、批长轮换、不规则请求和恢复原节奏。
`ticket` 由应用另持显示步的精确票据，`unrolled` 还手写展开整个循环。
`reader` 和 `reader_ticket` 额外逐步发布当步统计。每条路径都核对完整的代次和交付量。
`p50_us` 和 `p95_us` 取各批每步完成耗时的分位数，包含等完和取值。
`mean_us` 按总步数平均，`inclusive_us` 还计入构造和首步，比较冷启动时应以
`--only` 分进程测量。求解基准将显示放在第 1、3、2 步循环轮换，其余步骤全部
保留精确结果。等量交付至少要有 3 个观测槽和每批 4 步。

希望自动比较时，从第一次提交就使用绑定。首次录制符合条件时，两条路径共享条件和
循环体内核的门控版本。条件图始终打开门控。掩码图首次检查时打开门控，此后每轮
使用设备谓词。两条路径分别缓存录制结果。内核准备从首次提交就开始，即便作业
在比较前已经结束也会承担这部分开销。短作业可能用固定路径更快。

若先用字典录制了普通区域，这份 Graph 后续改用绑定仍走条件图，避免在中途再编译
一套内核。若已完成共享准备，再穿插字典调用只会中断当前比较，后续绑定提交仍能
重新比较。

自动选择的掩码路径先执行一次前缀和首次条件。每轮由同一个决定控制循环体和下一次
条件检查，包括谓词更新后的可见写入。i32 非零即继续。即使立即退出，后缀也执行一次。
嵌入父图的顺序步骤在整个计算能合并为一个 CUDA 区域时也可参与。显式选择过设备范围
调度的执行计划保留条件图。启动前拒绝时可以回退，启动抛错时直接传播异常，避免重复执行。

CUDA JIT 自动录制可以省去预算内每轮的锁存内核。Graph 对照编译得到的读写信息和
实际设备分配。只有本轮最后一次调度可写谓词，且该调度须为单线程执行的单个串行
任务。它在入口读取本轮决定，随后可以发布下一轮的谓词。较早的操作通过别名写入、
副作用未知或并行检查时仍锁存。即使形状不变，重新绑定也可能改变判断。所有条件
调用及其副作用都保留。

有快照时，复制仍在后续写入之前完成。无需复制或没有空槽时，可单独录制跨过该位置的
剩余工作。当步读者依赖的归约继续执行。只有已证明可选的生产者可以省略。两份录制
可能增加常驻存储，掩码命令仍可发到预算上限。`execution_stats().segments` 中
WHILE 或整段被覆盖的顺序步骤通过 `last_path` 显示刚执行的路径。

运行 `python benchmarks/graph_frontier_policy_bench.py --schedule phases --samples 144`
可在一个绑定上依次验证短程、长程和短程。比较 `mean` 时包括试选批次，
`last_half` 给出后半段中位数。手写展开对照单独维护，不参与自动选择。

分别在独立进程加 `--only auto`、`--only conditional` 和 `--only hand`，
避免其他路径先付编译成本。前沿基准另跑 `--counters`，区分后端提交次数、实际
传输量和交付给应用的快照数量。

```sh
python benchmarks/graph_projected_solve_bench.py --samples 48 --only auto
python benchmarks/graph_projected_solve_bench.py --samples 240 --only auto
```

嵌入父图的红黑投影迭代逐次记录迭代数、检查次数、终态谓词和中点值。Graph 版的
分色更新无需传入谓词或检查计数器。手写版自行保护各次更新，并将条件并入初始化
和第二次分色更新。两套基准的 `direct_predicate` 标记已录制的掩码版本能否直接读取
谓词，实际使用量见掩码批次数。比较首步后的 `mean_us`（含试选）、额外计入
构建和首步的 `inclusive_us` 以及最长整批 `worst_batch_ms`。单看分位数可能漏掉
代价最高的一次录制。两套基准都用 `first_masked_batch_ms` 记录首次采用掩码时的
整批耗时，可比较该批序号与 `worst_batch`，均从 1 开始。前沿基准的 `inclusive_us`
包括两步预热和首次轮询。求解基准可用 `--only auto --raw-first` 检查字典先提交的情形。

运行 `python benchmarks/graph_frontier_recovery_bench.py`，再加 `--reader`，
可独立检查显示端每步请求但停止轮询后的恢复行为。设 `TI_GRAPH_OBSERVATION_SLOTS=1`
可以观察容量不足时的跳过。快照可能早于最后一步，按其代号检查内容，当步读者的
覆盖数则逐步核对。峰值来自批尾抽样的 Graph 已知存储，不含驱动内部占用。

## 按需完成票据

在 CUDA 条件图路径上，普通 `submit()` 在物化时将合格的 flat WHILE 与相邻普通 kernel 段
组成同一个 CUDA 根图。前段和首次条件计算先执行，收尾依赖 conditional 节点完成；
包括零轮循环在内，整个区域只调用一次 `cuGraphLaunch`。Sequential step 嵌入父 Graph
时同样适用。绑定、物化代次失效、存储 lease 和完成票据保持原合同，应用无需另建提交管理器。

不满足有序打包条件时，外部探针可以单独保留提交边界，复用原条件区域。
联合回放的前后段沿用所在区域的执行路径，不能单独拆出任务数时报告未知。
控制区缓存仍计入常驻字节。

当前要求 conditional Graph 路线及普通 kernel dispatch。原生 provider 命令、
indirect/bounded dispatch、嵌套控制，以及显式选择融合或并行的段保留原执行边界。
`run()` 和 `submit(..., telemetry=...)` 保留控制观测边界，遥测耗时描述该带观测路径，
不能代替单根图路径的测量。区域准备失败会在用户工作启动前回退；执行失败不会重跑 step。

`ticket = graph.submit(bindings)` 返回该 invocation 的完成票据。
`ticket.done()` 查询，`ticket.wait()` 等待完成。CPU 工作通常已完成，短 GPU 工作也可能在返回前完成。

资源应保持有效直到执行完成。丢弃 ticket 不是取消，也不代表可以覆盖 buffer。
完成或观测失败应显式处理，不要通过 fallback 重跑有副作用的工作。

可在提交时选择 `graph.submit(bindings, wait_mode="blocking")`，再调用原有的
`ticket.wait()`。CUDA 使用带 blocking 标志的无计时事件，让等待线程休眠；默认
`wait_mode="default"` 保留原来的忙等方式。blocking 适合需要释放 CPU 的等待线程，
但唤醒延迟可能增加，短工作和端到端吞吐应分别测量。Vulkan 两种模式都使用已有的
fence 等待；CPU 提交通常已经完成。其他后端显式选择 blocking 会在提交前报错。

模式在创建票据时固定，不能在 `wait()` 时切换；不会补录事件或等待后续无关的 stream
工作。两类 CUDA 事件分别复用，共用原有缓存总量限制。`done()` 仍是非阻塞查询，
同票据的后端等待不占用状态查询锁；首次错误、reset 和资源释放合同保持不变。

使用启动阶段的只读能力合同识别修复，不按 `0.7.0` 版本号或源码 hash 猜测：

```python
features = ti.validate_runtime_contract()["features"]  # ti.init() 前也可查询
can_block = (
    features.get("completion_wait_concurrent") is True
    and features.get("completion_blocking_wait") is True
)
# can_block 为 True 时可选择 wait_mode="blocking"；否则保留应用既有轮询策略。
```

| feature | 声明范围 |
| --- | --- |
| `display_shared_image_reuse` | 编译含 CUDA、Vulkan、GGUI；重复显示优先复用已持有同一共享图像的 renderable，避免因此替换/销毁旧存储。保留 acquire/release semaphore 协议。 |
| `completion_wait_concurrent` | 后端完成等待不持有完成状态锁；同票据查询与其他提交可继续。不是多 stream 或并行设备执行声明。 |
| `completion_blocking_wait` | 配对 shim/runtime 支持上述 CPU/CUDA/Vulkan 的 `Graph.submit(wait_mode="blocking")` 合同。 |

这些是 native 构建能力，不创建 Program、GPU context 或窗口，不保证机器具有可用设备，
也不是跨平台性能验收。先通过现有 ABI/编译器兼容校验，再消费能力；必须使用配对包。
字段缺失表示未知，即使旧包实际上已包含某项修复，也应采用保守路径。

相关异步 producer 可选地共享 `SubmissionPacer`：

```python
pacer = ti.graph.SubmissionPacer(2, max_in_flight_per_lane=1, max_queued=8)
first = graph_a.submit(bindings_a, pacer=pacer, lane="simulation")
second = graph_b.submit(bindings_b, pacer=pacer, lane="render")
first.wait()
second.wait()
```

pacer 限制已准入 invocation 与排队 caller，不保证独立 GPU stream、并行执行、优先级或内存上限。
只有使用该 pacer 的调用受它管理。先用小队列，仅在有效重叠足以抵消保留内存与延迟时增加深度。

## 让有头提交独立于完成等待

对于提交到同一 Forge runtime stream 的 CUDA 操作，可以按依赖顺序排入
`simulation(n) -> snapshot(n) -> render(n) -> pack(n)`。只要存储仍然有效、没有其他
producer 提前覆盖它，阶段之间不需要主机 completion 等待。会改变该顺序的其他主机
producer 应通过短提交段保证顺序；等待票据时不得持有准入锁。这不建立外部 stream 或
另一个 Program 的依赖。

使用有界 snapshot ring，并为同时在途的 Graph invocation 配置足够的 workspace lane。
已提交快照可在 CPU 发布提交前租给同流有序的设备消费者，但必须区分这两种状态：只有
simulation ticket 真正完成才可推进 completed 物理时钟。render ticket 完成后归还
snapshot lease；pack 完成读取后再复用 framebuffer。后者可用
`Canvas.submit_frame(frame, track_source=True)` 记录的 `frame.source_completion` 判断。
CUDA/Vulkan 共享图像仍由外部 semaphore 和 display completion 管理，不能仅因 pack
结束就释放共享存储。关闭/reset/fault 时停止准入，先排空或失效用户，再释放 owner。

显示繁忙时 `acquire_frame()` 可以返回 `None`，`Window.show()` 可以返回 `False`。
仿真准入应独立于显示背压，保留上一画面并限制待渲染工作数量；不得在仿真提交锁内等待
显示 fence。Vulkan 的 `vsync=False` 在支持时优先选择 IMMEDIATE，允许撕裂；否则仍
回退到 MAILBOX/latest-ready/FIFO。桌面合成器与显示器的调度约束依然存在。

`vsync=True` 优先选择受支持的 MAILBOX：屏幕在垂直消隐时更新，但待显示帧可以被
新提交替换，因此主机循环或提交频率高于显示器刷新率不代表 vsync 失效。
这是 [Vulkan 呈现模式](https://docs.vulkan.org/refpages/latest/refpages/source/VkPresentModeKHR.html)
的行为。只在 `window.show()` 返回 `True` 时累计提交帧数，或读取
`window.get_display_stats()["window_submitted_frames"]`；这些仍不是屏幕实际显示帧数。
源码的窗口标题 FPS 也只统计窗口提交，空循环、丢帧和最小化期间的事件泵不计入。
需要限制可见画面提交频率时可显式设置 `fps_limit=60`；它不会限制未提交帧的空循环
或仿真步频。诊断 vsync 时先区分这些计数，再用呈现跟踪工具检查实际显示；
仅凭循环帧率不必先停用显示适配器。

同时测量成功呈现的**新画面**、完成物理步数、主机提交耗时和服务 p95。同流 render 服务
区间包含之前的设备工作，不能全部算作主机阻塞。将忙等改成 blocking wait 可以节省 CPU，
但不消除设备排队。移出等待应带来有效工作或延迟收益，不能换来无界队列、过期快照或
更多已计算却被丢弃的 render。

## 关闭、reset 与失败恢复

- 不再使用时关闭 Graph/materialization owner。`Graph.close()` 幂等；调用者输入不转归 Graph 所有。
- recipe executor 使用期间保留 materialized handle，之后关闭 handle/context。
- reset 使执行 plan、绑定和 prepared 资源失效；在新 runtime 重建。
- 提交前发现优化路径不支持时，可走已说明的 ordinary 路径；显式所选 recipe 必须保留执行合同。
- 工作产生副作用后报错，不应重新 ordinary 执行一遍。
- context-fatal CUDA 错误或 Vulkan device lost 时停止 producer 并退役 runtime。
  reset 不保证设备恢复，必要时重启进程。

## 诊断

`graph.execution_stats()` 是被动的执行与资源快照，应用应读取公共报告，不访问下划线缓存。

| 问题 | 查看内容 |
| --- | --- |
| 是否 replay | 各 segment 的 path、eligibility 与 fallback 分类 |
| 为什么有 ordinary/native-ordered 工作 | 每段边界与原因，不能只看顶层标签 |
| 是否采集计数 | `counters_complete`；未采集的零不能证明没有活动 |
| 保留了什么资源 | Graph memory 与去重的 provider memory |
| 时间花在哪里 | 显式 ticket telemetry 或 profiler，不能从普通 status 推算 |
| 如何结束控制流 | 符合控制合同的 control-flow/terminal observation |

需要测量某次 invocation 时使用 `graph.submit(..., telemetry="summary")` 或 `"timestamps"`；
读报告不会隐式开启 telemetry。kernel/Graph `task_manifest()` 和 dispatch label 用于关联工作，
不是 launch 参数搜索 API。

对于 profiler 未能完整归因的缓存 Vulkan 工作，可以读取 ticket 的显式 GPU 时间戳：

```python
report = graph.submit(bindings, telemetry="timestamps").telemetry()
for stage in report.pipeline.stages:
    print(stage.path_id, stage.name, stage.gpu_timestamp_scope, stage.gpu_duration_ns)
```

`execution_stage` 对应编译 Graph 或 native stage。prepared Vulkan 的合并 secondary、
单 graphics queue 和 fork/join 缓存命令也能记录内部 source-stage 边界，不为计时拆分提交。
首次计时会按实际在途并发量缓存带时间戳的命令版本，每个版本使用独立查询槽；ticket 冻结结果后
才能复用。应单独预热诊断路径：首次可能准备参数和命令，缓存版本也占用额外内存，并随绑定／Graph
关闭；driver query pool 字节数仍未知。普通执行命令及其物理身份不变。

一个 stage 包含多个 kernel/pass 时，**不能**将它解释为逐 kernel/pass 计时。旧 shim 或不支持
队列时间戳时，不可获得的时间为 `None`，不是零。时间跨度可能包含依赖等待和 GPU 空闲，不等于
纯 shader 时间；并行 fork 分支有重叠，不能相加当作整帧时间。
时间戳会标注 `gpu_measurement_path_changed=True`，完整帧收益应另用未插桩路径验证。
query 由 ticket 持有，完成后读取，不在 pass 之间插入 host wait。
普通执行及 `summary` 模式不记录这些时间戳。

阶段与编译后任务的关联使用已有映射：

```python
for stage in report.pipeline.stages:
    print(stage.path_id, stage.gpu_queue_or_stream_id, stage.task_mapping_status)
    for task in stage.tasks:
        print(task.dispatch_index, task.kernel_name, task.task_name, task.task_id)
```

这些字段描述任务归属，不新增逐任务计时；native stage 使用 `native_actions`，缺失映射仍是
unavailable。dispatch label 可能阻止组合，只在接受这种变化的诊断版本中添加。profiler 应从录制
之前启动，捕获中包含暖机，保留 command buffer 创建上下文。CUDA Graph 的 kernel 细节使用
`--cuda-graph-trace=node`；Vulkan 同时查看 API 和 GPU workload 轨道。覆盖取决于 profiler 版本
和捕获模式，缺事件不等于没有 GPU 工作。参见
[Nsight Systems 指南](https://docs.nvidia.com/nsight-systems/UserGuide/)。
性能结论仍以暖态、未插桩的完整窗口对比为准。

## 性能与显存权衡

将准备、首次执行、重复执行分开。测量包含必要完成等待和结果发布的完整 step/frame，
保持输入状态、数值容差与同步边界一致。CUDA event span 可能包含空闲间隔；
host wall time 不能改称 device time。

微小收益应重复测量并交替 baseline/candidate 顺序。用 Nsight Systems 检查 launch/copy/wait，
需要 kernel 机制归因时使用 Nsight Compute；profiler 是显式诊断工具，也可能影响计时。

区分调用者数组、Graph/plan 的 persistent/temporary 申请量、多绑定/多 lane 保留量、
allocator reservation/high-water、未知 driver/vendor 存储，以及进程/device 实测峰值。
未知不是零，也不要把 owner 已计入的 provider 字节重复求和。

`memory.deferred_host_argument_bytes` 是仍保留的 CPU 上传副本，不是显存或累计传输量；
旧报告可能表示 unavailable。仅凭 Graph requested bytes 不能得到显存峰值。

## 离线魔改 CompileIQ Graph recipe 搜索

`builder.freeze()` 建立语义 definition，随后通过
`definition.search_recipes(...).run(evaluator)` 评价完整物理方案。
普通 `definition.compile()` 显式采用 baseline；搜索不安装全局 selector，不改变 runtime 默认行为。

候选取决于语义、后端和 provider set，可包含 map fusion、memory staging、offload phase、
traversal、schedule、workspace 和 structured control。provider 存在不代表任何 Graph 都有候选；
硬件 region 可能需要显式 provider 和预先准备的 operation。

安装、可运行示例、JSON/Markdown 报告、checkpoint resume 和跨进程选择恢复见
[完整 Graph recipe 接入](graph_recipe_integration.zh.md)。
CompileIQ 不接收裸 block、workgroup、PTXAS 或 library-route 搜索轴。

## 数值与自动微分合同

Graph 执行保留声明语义，但合法物理 recipe 可能在数值合同允许范围内改变浮点归约顺序。
reference 与容差由应用决定，不能假定逐 bit 相同或统一的 f32/f64 容差。

不支持通过 `Graph.run()` 自动 Tape/FwdMode 录制，会明确拒绝。
显式 dispatch 的 `kernel.grad` Graph 可在自动 AD context 外运行；
primal 执行成功不代表 native node 有梯度支持。

## Native 与 AOT 边界

`GraphBuilder.append_native()` 接受受支持的 Forge action，不接受任意 Python callback，
也不是通用 native ABI。root 有序不代表 backend capture。

`ti.aot.Module.add_graph()` 只支持文档列出的普通 kernel CGraph 子集。
完整 recipe selection artifact 不是 AOT 二进制；不能假定 JIT native/control/fusion 能被序列化。

各操作限制见 [API 参考](forge_api_reference.zh.md)、
[Dense Field Graph](dense_field_graph.zh.md)、
[native algorithms](native_algorithms.zh.md)和[硬件 provider](external_hardware_providers.zh.md)。
