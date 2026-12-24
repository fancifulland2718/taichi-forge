# Graph 兼容性与迁移指南

> 基础 Graph modernization 与 native replay 模型首次公开于 `0.4.1`；Dense Field
> Graph、replay 生命周期加固、诊断和更严格的并发/AD 合同属于 `0.5.0`。
> `0.6.0` 增加结构化控制、异步 ticket/pacing、runtime dense-storage binding、
> recordable operator action 与 Vulkan device-written indirect dispatch。
> 版本归属见[版本更新说明](release_notes.zh.md)。

本文说明 Forge graph 相比 vanilla Taichi 1.7.4 的公开行为与兼容边界。后端架构、性能、
显存策略与诊断统一维护在 [Graph Runtime 与优化](graph_runtime_optimization.zh.md)。
使用 dense Field 的用户还应阅读 [Dense Field Graph](dense_field_graph.zh.md)中的
静态 binding 合同。

`0.6.3` 新接入请阅读[完整 recipe 与外部 provider 指南](graph_recipe_integration.zh.md)：
`freeze/search/resolve` 是显式离线流程，不改变原 `compile/run` 或 runtime `auto`。
部分搜索结果、跨进程合同和物化 handle 与执行器的区别均在该指南说明。

Forge-only graph 与 native replay API 的精确签名见
[Forge API 参考](forge_api_reference.zh.md)。

## 公开兼容性

Forge 保留用户熟悉的 graph builder 表面：

- `ti.graph.GraphBuilder`
- `GraphBuilder.dispatch(kernel, *args, template_args=None, label=None)`
- `GraphBuilder.create_sequential()`
- `GraphBuilder.append(sequential)`
- `GraphBuilder.compile()`
- `Graph.run(args)`
- `ti.graph.Arg(...)`

普通 kernel graph 继续使用公开 CGraph 模型。只包含普通 kernel dispatch 的 AOT graph
序列化仍兼容既有公开模型。

## Forge 增加的能力

Forge 保留 graph-builder 模型，并增加显式 Forge extension 与 backend-owned execution
planning，用于结构化控制、异步提交、device-driven dispatch 和 DSL-defined native replay。

用户可见的新增能力包括：

- `GraphBuilder.dispatch()` 与 `Sequential.dispatch()` 可通过 keyword-only
  `template_args=` 正式绑定 data-oriented `self`、Field 等构图期参数；
- 可选的逐 dispatch `label=` 与 thread-local `ti.profiler.dispatch_label()` scope 将稳定
  task identity 关联到 profiler/NVTX event；
- 只读 `kernel.task_manifest()` 与单 segment JIT `Graph.task_manifest()` report 可观测
  requested/selected/actual geometry，但不增加 launch control；
- scalar、matrix、ndarray、texture 与 RW texture 的 runtime 参数路径；
- 兼容 dense Field、`DenseNdarrayView` 与受管 external storage 的 runtime-storage binding；
- `GraphBuilder.while_loop()`、`if_then_else()`、`switch()` 与最大 depth=2 的
  structured `Sequential`；
- `GraphBuilder.dispatch_indirect()` / `Sequential.dispatch_indirect()` 的 Vulkan
  device-written 单 task 路径；CPU/CUDA 当前明确失败；
- `Graph.submit()`、`SubmissionTicket`、opt-in region telemetry 与共享
  `SubmissionPacer`；
- 优化 replay 路径不支持时稳定回退到 ordinary dispatch；
- 公开 `Graph.execution_stats()` execution/fallback/resource report；
- `Graph.control_flow_stats()` 与 `Graph.run(trace=True)` 的停止位置/分支报告；
- 可显式 dispatch `kernel.grad`，在自动 AD context 外手工管理 gradient Graph；
- algorithm 层生成的 Forge-defined primitive sequence 可内部 native replay；
- `GraphBuilder.append_native(node, prewarm=False)` 可追加
  `PrimitiveSequence`、`DeviceCheckResult`、`DeviceMetricResult` 等
  Forge DSL-defined node；
- `LinearOperator.graph_action()` 等合格 recordable provider action 可进入 Graph root 或
  structured body，并与相邻 ordinary CGraph 合并为 same-backend region。

## 定义与生命周期合同

- `GraphBuilder.compile()` 冻结当前 dispatch 与 sequential 定义；之后修改 builder
  不会改变已经编译的 graph 或其 lazy AOT 结果；
- `Graph.run(args)` 的参数 key 必须与声明完全一致，missing/unexpected key 会在提交前
  抛出 `TaichiRuntimeError`；
- 同一个 `Graph` 的一次调用是完整 host invocation；不同 graph 仍可独立提交，该保护
  不等待 GPU 完成，也不增加默认 `ti.sync()`；
- `ti.reset()` 会使旧 runtime 的 graph 失效，reset 后应重建 builder 与 graph；
- 闭包或 `template_args` dense Field 是 definition-time binding；内容可变，但替换
  identity/layout 或销毁其带 generation 的 SNodeTree 后必须重建 Graph。需要在 run 之间
  替换兼容 dense Field 时，使用 `ArgKind.NDARRAY` runtime slot；复用相同数值 tree id
  不会恢复旧静态 binding；
- 结构相同的 runtime resource 可使用后端 replay；结构变化可触发 recapture 或 fallback，
  两条路径都保持 binding 与执行语义；
- runtime graph 安全不能替代应用对共享仿真/渲染数据使用 snapshot、slot 或
  producer-consumer 协议。
- 新引擎代码应使用 `template_args=` 绑定 `self`、Field 等 `ti.template()` 参数；Field
  仍不进入每次 run 的字典。不要直接修改底层构图状态。
- `Graph.run()` 是 primal-only；active `ti.ad.Tape()` 与 `ti.ad.FwdMode()` 会在提交前
  被拒绝，而不是静默漏记 gradient/dual。显式 `kernel.grad` Graph 可在这些 context 外
  手工运行。

CUDA resource lease 与 dynamic patch、Vulkan identity 与延迟退役、固定 replay 容量、失败
恢复和 `Graph.execution_stats()` 的实现策略见
[Graph Runtime 与优化](graph_runtime_optimization.zh.md)。

## 严格 runtime key 迁移

definition-time template binding 必须从 runtime 字典移除。旧的 permissive adapter 可能
曾容忍重复传入，但 Forge 现在会拒绝这个 extra key：

```python
builder.dispatch(
    solver.step,
    template_args={"self": solver, "state": solver.state},
)
graph = builder.compile()

graph.run({"state": solver.state})  # 错误：unexpected runtime argument
graph.run({})                       # 正确：该 Graph 没有 runtime argument
```

`Graph.run()` 中只保留已声明的 `ti.graph.Arg` 名称。这会在 backend submission 之前发现
过期 engine adapter 和参数拼写错误。

## 异构多环境 layout

不要为每个同构环境创建一张 Graph。应按稳定的 solver-layout-shape-feature signature
建立 block/Graph，并把同构环境放到 Field 前导维度。不同异构 block 持有独立可写 Field
并独立提交。simulation/render overlap 仍须使用 slot/epoch-owned snapshot Field；
Graph 不增加 data-hazard tracking。

## 部署带观测的 Graph

将 `builder.observe(step, total, vertical, name="probe")` 放在值仍然可用的位置，
例如原地清理之前。显式记录步号，便于识别迟读结果。在生产端编译一次 Graph。

```python
# 生产端
module.add_observed_graph("step", graph)
module.archive("solver.tcm")

# 独立消费端，公共数组已在 runtime 中分配
from taichi_forge_runtime.aot import WorkspaceLease

loaded = runtime.load_module("solver.tcm")
with loaded.prepare_observed_graph("step", arguments, capacity=3) as step:
    step.request_observation()
    with step.submit(observations="requested") as ticket:
        ticket.wait()
        if isinstance(ticket, WorkspaceLease):
            values = step.read(ticket)
            print(values["probe.step"], values["probe.vertical"])
```

- `step` 与 `step.observed` 是复用内核的普通执行计划。预留两个名字并部署完整模块。
  采样计划额外绑定输出数组。跨步状态通过同一组公共参数传递。
- `submit()` 执行一步并返回完成票据。指定 `observations=True` 时返回精确结果的租约，
  满槽则在提交前抛出 `WorkspaceBusyError`。使用 `"requested"` 时，多次请求可以合并。
  满槽仍执行当步计算，保留待处理请求，直到按需采样成功。
- 等待或轮询完成后仍可持有租约。调用 `read` 按 `观测名.参数名` 取得主机副本，
  每个观测的同类型值共用存储。读完调用 `release`，放弃结果可用 `discard`，
  槽位仍须等到设备完成后才能复用。
- 可以先继续提交，再用 `step.read(lease)` 等待该次采样。使用主机可见的私有输出时，
  读取已完成的快照无需等待后续工作。使用后续结果前仍须单独等它完成。独立运行时
  在 Vulkan 上用主机可读存储，在设备匹配且支持统一寻址的普通 CUDA 主上下文中
  用页锁定主机存储。预算需计入每个槽位各组存储的驱动分配开销。
- 直接调用 `read` 可保持结果私有。访问 `lease.arrays` 后可能有其他写者，
  该槽位即使复用也按队列顺序传输。借用运行时和不支持这类存储的路径同样走
  有序传输，可能等待后续提交。执行完成检查和映射过程中的错误继续向调用者报告。
- CUDA 和 Vulkan 验证覆盖标量 ndarray 观测、扁平标量及数组调度，以及已选用的单层
  原生 while 循环。私有标量每步首次使用前须完整覆盖。当前读者或循环条件依赖的
  生产者在关闭采样时仍保留。无法证明安全的图和输出重名会在导出时被拒绝。
  既有 `add_execution_plan` 与 `add_graph` 的行为不变。

可用 [MPM 对照](../../benchmarks/graph_observed_aot_bench.py) 和
[工作队列遍历](../../benchmarks/graph_frontier_aot_bench.py) 分开测量准备、执行和读回。
每个槽位独立准备资源。短循环使用手工展开和掩码仍可能更快。
复用 MPM 导出目录，运行[延迟读取基准](../../benchmarks/graph_observation_tail_bench.py)
`python -I benchmarks/graph_observation_tail_bench.py cuda <目录> --independent`。
加 `--defer` 省去首次等待，或加 `--expose` 验证有序读回。比较读取前后仍有工作
未完成的窗口数，评估吞吐时计入最后一次等待。

### 在独立 AOT 观测图中比较 CUDA 循环

如果循环本身允许 `masked_execution=True`，保留默认分块和 `lowering_mode="auto"`，
按上文调用 `add_observed_graph` 和 `prepare_observed_graph`。无需专门训练或另写一张图。
原有的普通执行和采样计划仍可单独使用。

循环可以封装在按顺序执行的 `Sequential` 里。观测留在父图，例如放在求解和发布结果、
清理临时数据之间。规划器按顺序检查子节点。即使本步循环体不执行，控制区域的所有输入
也按可能被读取处理。只有调度匹配、写入得到证明且没有其他读者的私有标量探针才能跳过。
有当步读者时，关闭采样也会保留对应计算。

满足条件的单个 CUDA 循环，预算 1 到 16 次，按预算展开的条件和循环体调度合计不超过
64 次。导出器可增加一个私有执行计划，为循环体和尾部条件生成带设备门控的内核版本。
运行时为每份绑定多准备一个普通执行帧。快照池最多 4 个槽时，每槽也用这些内核多录制
一次采样。两条路径共用输出数组、租约代次和归还规则。池统计计入额外参数和工作区。
更大的池沿用原采样方案。候选准备因不支持或内存不足而失败时，保留对应原路径。
提交后报错不重放。固定方案、已选设备范围调度、借用运行时及 Vulkan 保持原控制路径。

保留应用本来的批末等待。[共用策略](graph_runtime_optimization.zh.md) 比较从提交到完成
的代价，通常要求每批 4 到 128 步且采样位置一致。两条采样路径都已准备好时，
独立 AOT 也支持每批 1 到 3 步且每步都采样。下文说明稳定谓词下可用的稀疏采样。
每步仅执行一次。等待旧票据不会结束当前测量。两次等待之间的消费时间不计入选择，评估总成本时
还应计入读回和准备。掩码路径在提前结束后仍会调度任务。短作业保留默认的
`masked_execution=False` 可能更省时。

复测工作队列基准时，分别带和不带 `--compare` 导出到两个目录。消费端用
`--schedule mixed --batches 120`，再加 `--reverse` 让手写对照先准备。
用 `--schedule shift` 在同一绑定上依次执行长、空和混合负载。基准中的 `masked`
为手工展开并在内核中保护写入。自动候选对完整循环体及尾部条件做门控，
保留条件的副作用和最终谓词。

用 `--batch-size 1 --period 1 --batches 1920` 测逐步读取。导出时加
`--workload solve --side 256` 可比较带条件计数的投影红黑迭代。三个方案使用相同载荷
和采样频率。分别在独立进程消费时加 `--only auto`、`--only conditional` 或
`--only hand` 可隔离首次准备代价。已知 CUDA 部署目标时，可将默认 bitcode 与
`--artifact cuda-cubin --sm 120` 比较，按实际目标替换 120。后者需要 ptxas，
把部分编译移至导出，二进制没有隐式 PTX 回退。

### 合并循环体的串行末尾和条件检查

用上面的接口即可。单个条件内核使用零维 i32 数组，如果循环体最后一个内核以串行任务
结束，导出器可在私有 CUDA 门控候选里把两段按原顺序合并。前面可以有一次独立的并行
扫描。初始条件仍在循环外执行。每次实际迭代先完成更新，再执行一次条件检查，包括
耗尽预算的最后一次。提前停止后不再写入检查计数，但门控与空跑任务仍有成本。

只有编译后实际减少一个任务，且前面的任务类型不变，才采用合并。要求参与合并的参数
为公开普通数组，不同名字在准备时须绑定独立的自有存储。别名、导入存储或无法证明
分离时保留原条件路径。显式编译选项、任务策略、多个条件内核、标签和无法确认的副作用
保留分开的执行。手写、固定方案、普通执行和采样计划不变。旧消费端可以忽略新私有候选。

### 在设备上直接读取稳定谓词

如果循环体先做常量范围扫描，再用独立的串行更新或一次带串行末尾的扫描结束，
导出器还可以为一次完整迭代生成一个普通 CUDA 内核。它在并行循环内部和串行段入口
判断 i32 谓词是否非零，负数也表示继续。最终检查在同一保护内写出新谓词并完成其余
副作用。调用者仍分别编写循环体和检查。公开计划和门控 ABI 不变。

这个候选要求循环体完全不绑定谓词，只有最后的检查能更新它。准备时核对整个迭代的
实参顺序、重复次数和存储分离。循环体访问谓词时仍可用独立锁存保存本轮决定。
即使清零谓词，已经进入的迭代也要执行完。别名导致无法证明分离时，使用普通条件图。

准备观测图时，条件图的普通帧和采样帧也可在循环体使用同一迭代入口。
这样可以避免为两条调度分别加载或编译循环体。条件图仍逐次判断退出，初次检查、
循环上界和每个观测的位置不变。若准备共享入口时设备不支持或内存不足，先撤销
未初始化的部分录制，再按原公开计划准备。初始化或提交后发生的错误直接传播。

私有计划按预算重复该入口，省去每个预算位置的一次设备锁存。提前退出后仍会启动任务
并执行保护判断。计划里的调度条数可能增多。平坦固定图中，连续调用同一内核且只读参数
逐字节相同时，可复用同一份设备参数。每次调度仍然执行。动态提交参数和可更新绑定帧
不参与这种复用。比较短作业时要计入两条路径的准备成本。

### 一个 CUDA 线程块内的提前退出

如果所有扫描都能由同一个完整线程块执行，独立 AOT 可以把整个循环放进一个普通入口。
仍然用上面的 `while_loop` 和 `add_observed_graph`。初始检查保留在循环外。块内所有
线程按谓词非零与否一起决定是否进入下一轮。串行写入由一个线程执行，每个并行阶段
结束时同步。最后的更新和检查在一起，包含判定停止之后仍应执行的副作用。
退出后不会为剩余预算启动任务。零轮仍要执行初次检查、进入该入口并判断退出。

该路径只考虑已获准比较的单层循环，预算 1 至 16，满足上面的稳定谓词和独立存储条件。
常规情形下各扫描从零开始，且等长，长度为 32、64、128 或 256。不能指定线程块大小，
也不能依赖原线程编号、共享内存、用户同步、嵌套循环或跨线程浮点原子更新。
导出时复核实际任务数、固定网格和块大小。不同预算使用不同的私有入口。
普通帧和每个采样槽各录一次，不再准备第二套候选或计时选路。准备失败的处理与上文相同。
除下述活跃前缀外，范围更大、长度不齐或几何无法确认时仍走原有选路。旧消费端可忽略私有计划。

例如导出 `--workload solve --side 256` 会让两次颜色扫描各使用 128 个线程。
加 `--block-hand` 可同时测量专门手写的 `hand_block`，它还把初始化和初次检查放在块内。
队列使用 `--compare --side 16`，改成 `--side 256` 可对照多块路径。
保留固定和手写方案，特别是已经合并初始化的专用实现或只运行少量步骤的应用。

### 扫描设备发布的活跃前缀

队列常用常量范围表示容量，在循环内部用 `if i < active[None] and status[None] == 0:`
限制实际处理的条目。当一个有界循环由一次扫描、串行更新和检查组成时，导出器可以
把原本需要多个块的扫描分给一个块里的线程。无需为此改写条件或在主机上读取活跃数。
每轮先按原谓词决定是否进入，再读取该轮的 i32 活跃数。负数按零处理，超过容量时
只扫描原范围。最后一组不足整块时仅有效线程访问元素，全块仍在更新前后同步。
即使本轮没有有效条目，已经进入的串行更新和检查也会执行。

仅限从零开始、容量 257 至 16384 的单次常量扫描。编译器检查索引在前缀以外时的
执行路径，包括短路条件。若无法证明该路径没有其他访问和副作用，或同一扫描可能
改写活跃数，则保留原调度。不同符号绑定的存储仍需分离。后续串行更新可以改变
下一轮的活跃数。显式设备范围策略不参与这项改写。

容量至多 4096 时用 256 个线程，更大时用 512 个线程，每线程每轮至多处理 32 项。
这会限制持续满载时的并行度。保留手写和固定方案，按实际输入比较。
运行 `benchmarks/graph_frontier_aot_bench.py produce cuda <目录> --compare --side 128 --block-hand`
可加入同样支持采样的手写单块队列。消费时用 `--schedule full`、`overflow` 或 `shift`
分别验证满载、容量不足和负载变化。`expanded_items` 与 `fixed_scan_items` 分别由参考距离和
实际层数计算，表示应扩展的条目与按层扫描整个容量的位置数，不代表硬件计数。

### 短批次与按需观测

当两条路径都已用同一迭代入口准备好普通和采样帧时，沿用已有的提交与等待方式即可。
每批 1 到 3 步时，运行时按固定批长累计至少 16 步，匹配整段内每次实际采样的位置。
不采样、每步采样或固定间隔采样都可以比较。比如每步等待、每 8 步取一次结果，
比较的是相同采样位置的 16 步。三步一批则按 18 步比较。期间没有额外等待或重跑。
若慢读导致请求合并，按实际拿到槽的步骤计数。批长或采样位置发生变化时，
丢弃不匹配的比较。采样不规律时可能始终用条件图。

首次比较丢弃两条路径各自的首个样本。各有三个有效样本后，若较快一方最慢的样本
仍比另一方最快的样本耗时低 20% 以上，可提前选择。其余情况用完整的 12 个样本。
再经过 48 次测量会交错复查两条路径，优势仍明显时只需各两次。连续三次明显变慢会
提前重测。设备或主机干扰可能改变选择，不能保证每种输入都更快。

消费基准时用 `--batches 960 --batch-size 1 --period 8` 复测稀疏观测。
改为 `--period 0` 关闭采样。用 `--batches 480 --batch-size 2 --period 2`
比较每两步等待一次、只采第一步的组合。另加 `--schedule empty` 可检验全空队列。

`benchmarks/graph_frontier_aot_bench.py` 在 CUDA 机器码或 PTX 模式下分别报告
`gated`、`guarded` 和 `block_while` 的代码字节及任务入口数。入口可复用，这些数值不能直接当作驱动提交数。
消费时加 `--baseline <旧导出目录>` 可在同一进程交错复测两次导出的自动路径。基准核对
参考数据及两份公开计划，为两次导出分配独立状态。`paired_us_saved_p50` 按批次配对，
去掉首批，依次给出提交返回、完成、读回归还的每步耗时差中位数，正数表示新方案省时。
`mean_us` 仍包括首批。该选项默认使用同一套消费代码。比较消费端版本时，应固定导出目录，
用各自的消费端分进程复测。测首次成本时去掉 `--baseline` 并用 `--only` 分进程运行。

## Native graph 边界

Native graph 支持有意保持窄边界：

- 支持：Forge 自有 DSL/native algorithm 层产生的 native node；
- 不支持：任意用户 native callback 直接放入 graph；
- 不支持：包含 Forge native node 的 graph 做 AOT 序列化；
  `ti.aot.Module.add_graph()` 只接受普通 kernel CGraph；
- same-backend ordinary CGraph 与 recordable provider 可以融合；所有 node 必须匹配 active
  runtime/backend，不支持借此跨设备执行；
- 数值检查 result node 只 replay device-side native 工作，读取结果仍须显式调用
  `to_int()`、`to_bool()`、`ok()` 或 `to_float()`。

这使资源所有权与后端生命周期边界保持明确。

## 适用工作负载

Graph 最适合 dispatch 拓扑稳定且会重复 replay 多次的场景：

- fixed-shape 仿真 substep；
- 重复 native primitive chain；
- 资源结构稳定的 rendering/staging chain；
- 需要命名 graph 入口的 AOT 部署。

若 Python 每帧改变 dispatch 拓扑、shape 或资源结构频繁变化，或一个大 kernel 已占主要
launch 开销，graph 收益通常较低。

## 与 vanilla 的区别

Vanilla Taichi 1.7.4 主要记录普通 kernel dispatch。Forge 保留该模型，并在同一公开入口
下增加后端 execution planning 与 native primitive replay。不支持的优化路径会回退，而
不是改变 graph 语义。
# 重复区域中的私有存储

可复用录制函数需要按局部名称声明私有 ndarray 时，使用
`builder.create_sequential(private_scope=True)`。同一父录制中的各区域获得独立且
确定的名称，重复或嵌套区域都可声明 `region.private_ndarray("scratch", ti.i32, ())`，
不会因此共享存储。子区域需要使用外层资源时，显式传递原返回符号；未申请新作用域的
子区域继承当前作用域。

默认仍为 `private_scope=False`。此选项只处理私有名称，不改变控制 lowering、顺序、
分配寿命或设备资格。组合区域应由同一个 builder 创建；独立录制的 Graph 仍遵守
原有组合及绑定合同。
