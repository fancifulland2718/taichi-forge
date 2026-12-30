# Dense Storage 零拷贝与互操作

> 适用范围：当前源码文档。请按安装版本核对[版本与安装说明](index.zh.md#版本与安装)。

Taichi Forge 通过统一 runtime-storage 协议描述已有 dense memory，而不新增另一种 Tensor。该协议把五类问题分开处理：

1. **storage ownership**：Program-owned Ndarray、dense Field，或受管的外部 owner；
2. **layout**：scalar type、logical shape、element shape、byte offset、byte stride 与 reachable byte range；
3. **consumer capability**：kernel、Graph、LinearOperator、native algorithm 或显示链路；
4. **execution mode**：compact direct binding、positive-affine direct binding、replay 或显式 staging；
5. **lifetime 与 synchronization**：带 generation 的 lease，以及可选 synchronization domain。

Storage description 不承诺每个 consumer 都能执行所有 layout。每个 consumer 会独立资格验证；不支持的组合会在 backend submission 前失败。严格 zero-copy 入口不会静默 materialize copy。

## 公开入口

| 入口 | 用途 | Copy 策略 |
| --- | --- | --- |
| `ti.ndarray_view(source, slices=..., access="readwrite")` | 通过 ndarray kernel ABI 查看合格的 Forge Ndarray 或 root-dense Field storage。 | 严格 zero-copy；layout 不支持时失败。 |
| `ti.interop.from_external(source, ...)` | CPU 和 CUDA 适配 DLPack 张量，Vulkan 适配已打开共享会话中的 Torch 别名。 | 严格零复制。 |
| `ti.interop.from_dlpack(source, element_shape=(), access="readwrite", copy=False)` | 受管 DLPack import 的兼容名称。 | 与 `from_external()` 相同的严格合同；拒绝 `copy=True` 和跨设备 materialization。 |
| `ti.interop.import_external_allocation("vulkan_cuda", memory_handle, ...)` | 把 Vulkan 导出的 memory 与 binary semaphore 导入 CUDA runtime。 | 严格 zero-copy；没有 staging fallback。 |
| `ti.interop.import_vulkan_cuda_allocation(...)` | 上述入口的 provider-specific 兼容名称。 | 合同相同。 |
| `ti.interop.import_external_allocation("vulkan", descriptor, ready_gate=gate)` | 导入 Win32 Vulkan 生产者的缓冲区，供固定的独立 Vulkan 执行域使用。 | 需要原生就绪检查和两个二进制信号量，不回退到暂存。 |
| `ti.interop.capabilities()` | 同时查询旧 DLPack capability shape 与 provider-scoped capability。 | 只读 capability query。 |
| 既有 NumPy、PyTorch、Paddle kernel 参数 | 保持已有应用源码兼容。 | 可资格验证时使用 direct path，否则保留既有 copy fallback 行为。 |
| `canvas.set_image(image)` | 提交普通图像输入。 | 合格的 CUDA 图像自动使用 CUDA-Vulkan shared storage，否则使用既有 device/host staging。 |
| `canvas.acquire_frame(width, height)` | 为 CUDA producer 借用 Canvas 自有 packed RGBA8 存储。 | 显式共享，不做 staging fallback；submit/cancel 结束写入借用。 |
| `window.get_display_stats()` | 检查显示 admission 与实际 render path。 | 报告 `zero_copy_render_submissions` 和 `last_render_zero_copy`。 |

storage-view API 返回 metadata object，不创建新的 payload allocation，也不会改变 source 原有 indexing API。
显示借用则使用 Canvas 管理的可复用 allocation。完成通知与缓存重显见[显示帧提交](display_frame.zh.md)；
source 消费完成与 display reader 完成是不同的边界。

## 按物理接受步交换 CUDA 数据

运行 `python -m taichi_forge.examples.graph.torch_control` 可复现双向闭环。
应用负责物理更新、限幅和复位。策略在当前流上填满所有命令成员，写入未完成时抛出异常。

```python
with ti.interop.TorchCudaExchange(
    observations={"qpos": (qpos, nq), "qvel": (qvel, nv)},
    commands={"force": (applied, nv)},
    worlds=(4, 1), period=4, delay=2,
) as exchange:
    cycle = exchange.prepare_cycle(policy, torch.cuda.Stream(), step)
    while exchange.tick < 128:
        cycle()
```

每项声明一个零起点、单层 dense 的二维 f32 标量 Field 及有效列数，支持 SoA 和 AoS 成员。
按给定世界顺序保存各列前缀，默认观测三槽、命令双槽。原地数据覆盖前在设备上提取，
Torch 借用有步幅的槽视图，再由设备成组写回。`strict_zero_copy=True` 会拒绝所需的提取和写回。
已有张量可在生产流上调用 `submit(frame, **values)` 显式复制。

第零步先采初值，第 k 步命令在第 k + delay 步物理计算前生效。目标步缺少提交时抛出
`BlockingIOError` 并保留当前步，已提交则由设备等待，其余步保持原值。`step()` 返回 None 或
True 表示接受。应用恢复拒绝的物理状态后返回 False，下次调用重试该步且不重复写回。
重试结束后可局部复位，再用 `invalidate(worlds)` 屏蔽队列中旧代的相应行。

局部复位时在原有设备行号数组中暂时屏蔽旧代行，写回后在同一流上用提取行号恢复。
每一段等间距旧代行需要一次填充。恢复时每个选中世界在设备内复制 4 字节，行号流量与载荷计数分开。
整组命令已过期时跳过写回。

按步安排复位时，在构造函数中同时传入 `reset_at=schedule.get` 和 `reset=solver.reset`。
用接受步号索引不重复的世界编号，也可包含需要物理复位的未选世界。缺项或空序列表示无需复位。
交换在采样或消费到期命令前校验整组编号，然后在 Forge 流上将编号元组交给应用。
成功后只增加选中行的代次，策略、读者或物理步重试均不会重复已成功的复位。
复位回调抛出异常或返回 False 时，应用须在重试前恢复物理状态。同一复位无需再调 `invalidate`。

有额外读者时，在 `due` 为真时用 `sample()` 获取帧并持有。在每条 Torch 消费流上进入
`frame.read()`，或在 Forge 默认流上用 `frame.read_forge()` 读取按声明顺序拼接的 ndarray。
用 `write(frame)` 直接填写命令，或用 `cancel(frame)` 明确保持原值。每次尝试调用一次
`advance(step)`。所有读者提交完毕后用 `close()` 归还帧。满槽抛出 `BufferError` 并保留观测。
禁止保存、变形、重新绑定借用视图，禁止修改观测、记录梯度或在未声明的流上使用它们。

使用同一主机线程与同一 CUDA 设备，运行时重置前关闭交换。传输默认使用预绑定的 JIT Graph，
`graph=False` 使用普通 Kernel。两者都可配合[独立 CUDA 物理执行域](#在独立-cuda-执行域中推进物理)，
包括同一 Program 上准备好的 AOT 计划。仍不支持 Vulkan 和外部 CUDA Graph 捕获。

### 如何选择 Vulkan 交接方式

可以在初始化前声明 `TorchCudaExchangeSpec`。绑定需要 CUDA Program 和相容的 Field。
即使选中同一块 GPU，Vulkan Program 也会拒绝此绑定。指定后端时可用
`enable_fallback=False`，初始化后查询 `ti.interop.capabilities()["providers"]`。

| 接口 | 交接范围 | 应用责任与限制 |
| --- | --- | --- |
| `torch_vulkan` | Vulkan Program 向一条非捕获的 Torch CUDA 流共享专用缓冲区，一对二进制信号量为整组排序。在 `session.vulkan_access()` 内可把预备别名用于 Program 队列上的普通内核或 Graph 回放。 | 先查 `candidate`，打开缓冲区时再验证句柄、设备 UUID 和上下文。归还前须汇合其他使用流。独立 Graph 执行域拒绝这些别名。 |
| `vulkan_cuda` | CUDA Program 导入外部 Vulkan 生产者的专用内存。同步模式下，每块导入分配的类型视图共用一对信号量。 | 提供匹配的生产者句柄，逐次安排复用。即使 Forge 自身关闭 Vulkan 后端，CUDA 导入接口也可能可用。 |
| `vulkan` | [固定的独立 Vulkan 执行域](vulkan_external_buffers.zh.md) 使用 Win32 描述符、二进制信号量对和原生就绪检查。 | 按每次握手的序号提交生产者信号，复用前等归还信号。普通调用和默认队列回放拒绝这些视图。 |

这些协议只负责存储访问顺序。应用仍需选择世界、保护观测直至末读、安排命令生效并判断物理步
是否接受。信号量本身不能作出这些决定。需要 Vulkan 主机快照时可显式使用 `readback_batch`。
Canvas 的暂存回退仅适用于显示。

### 如何测量控制周期

在相同工作量和相同延迟下对照同步 Host、设备串行、手写事件和自动交换。
下例使用三个读者，每周期汇总一次。加 `--reverse` 可反转路径次序复测。

```sh
python benchmarks/torch_cuda_exchange.py --aos --resets --periods 96 --windows 11 --map-size 768 --extra-reader --forge-reader --summary-every 1 --domain-capacity 32 --diagnose
```

省略 `--domain-capacity` 即使用普通物理。正容量要求配套的分离运行时，对所有对照路径生效。
队列拒收时先重试尚未提交的物理步，完成后才计入周期。重试次数受轮询速度影响，不能换算成等待时长。

- `single` 从周期入口计到物理、读者和到期汇总都完成，每周期排空一次。单周期 P95、P99
  应从这组墙钟样本计算。`single-drain` 是其中末次排空的用时。提交和应用调用中也可能有等待。
- `window-mean` 将每个连续窗口的墙钟时间连同最后排空除以周期数，分位数描述各窗口的均值。
  `window-final-drain` 单列每窗最后一次排空的完整用时。吞吐按总周期数除以窗口总用时计算。
- `--diagnose` 在正式计时前独立运行，在所属流和参与的读者流记录 CUDA 事件。
  每周期取最晚的完成标记，相邻标记之差表示持续运行时的产出间隔。
  事件会增加开销，墙钟计时期间关闭这些标记。

若应用冻结 Field 布局，请在冻结前为统计读者单独分配形状为 `(len(worlds), 4)` 的
标量 f32 Field 并保持其存活。调用基准时传入 `measure(..., forge_reader=True, stats_field=total)`。
每次运行前基准会清零此输出。独立示例在准备物理前创建 Field。即使数值相同，也应核对存储布局没有增长。

短策略优先测设备串行。应用已有独立读者时，将 `exchange_local` 与 `events_local`、`serial`
对照。汇总仅依赖当前观测和读者结果时可以提前。需要新物理状态时，请保留步后边界。
末次排空较短时，提交阶段仍可能耗时更长。应在业务要求的延迟下同时核对整周期延迟和持续吞吐。

### 重建后复用交换声明

运行 `python -m taichi_forge.examples.graph.torch_rebind`，对比普通内核的 SoA 实例和重建运行时后
容量更大的 AoS 实例。声明只保存成员列宽、世界顺序、控制时序和槽数，不持有 Field、回调、绑定、流或设备缓冲。

```python
spec = ti.interop.TorchCudaExchangeSpec(
    observations={"q": 2, "v": 2}, commands={"force": 2},
    worlds=(5, 1, 3), period=4, delay=2,
)
with spec.bind(
    observations={"v": state.velocity, "q": state.position},
    commands={"force": force}, graph=True,
) as exchange:
    cycle = exchange.prepare_cycle(policy, worker, step)
    cycle()
```

传入的成员名必须与声明完全一致。绑定时即使调换字典顺序，视图仍按声明顺序排列。
每次绑定都重新校验当前 Field 的类型、尺寸、布局、别名、寿命和世界范围。
容量可以改变，所有已声明的世界编号仍须有效。执行器自行提交整组命令时，用 `apply=apply_controls` 替换命令 Field 映射。

| 变化 | 处理方式 |
| --- | --- |
| 同一份有效存储上切换物理执行方式 | 保留交换和待生效命令，应用负责维持所属流顺序与物理接受规则。 |
| 仅部分世界结束 | 报告局部复位，其他命令和接受步号仍有效。 |
| 交换 Field 所在的树退役 | 该绑定停止推进，归还借用并关闭。若退役的是读者输出，请在下次采样前换用新读者。 |
| 重建运行时、布局或存储 | 完成需要保留的工作，在拆除前关闭交换，重新绑定新 Field。依赖原资源的流、策略、读者和物理回调也要重新创建。 |

每次绑定都从第零步、全零代次和空队列开始，不能续接在途回合。`drain()` 等待已提交的工作，
不会让排队命令生效。关闭会丢弃待生效命令。不同绑定有各自的队列，若访问同一求解器，仍由应用安排顺序。

`graph=False` 选择普通传输内核，`graph=True` 选择预绑定 JIT Graph。
`prepare_cycle` 预先绑定 Python 控制循环。两者都不创建 `Graph.prepare` 独立执行域，也不加载 AOT 模块。
其他模式值和非 CUDA 运行时会被拒绝。

读者未通过校验时，报错会标出内核名及编译器提供的访问分析阻碍原因。
在示例的三行输出上，直接遍历输出 Field 会得到不透明的访问摘要。
示例改用明确的三行范围与静态两列。两种执行方式都在采样前完成相同的只读校验。

### 在独立 CUDA 执行域中推进物理

使用包含运行时 C API 的同源分离构建，运行
`python -m taichi_forge.examples.graph.torch_domain`。示例先运行准备好的 JIT Graph，
再重建 Program，按同一声明运行保存的 AOT 计划。两者都访问当前 Field。
AOT 通过 `ti.aot.borrow_runtime()` 导入稠密视图。单独创建 Runtime 或使用产物内部的
私有状态，均无法替代这些存储借用。

**仅在提交获准即代表接受一个物理步时使用此入口。** 需要试算、回滚或在计算后决定
是否接受时，继续用应用回调。沿用上面的声明、成员映射、策略和工作流，将物理 Graph
绑定到交换所用的同一份存储。

```python
with ti.graph.execution_domain(capacity=16) as domain:
    with graph.prepare(arguments, execution_domain=domain) as execution:
        with spec.bind(observations=observations, commands=commands) as exchange:
            step = exchange.prepare_step(execution)
            cycle = exchange.prepare_cycle(policy, worker, step)
            completed = cycle()
```

AOT 可传入借用运行时上 `module.prepare_execution(..., execution_domain=domain)`
的返回值。应用负责绑定实际求解器存储，包括计划所需的其他字段。
`prepare_step` 在准备阶段完成初始化，拒绝逐次可变参数和返回值。
先关闭交换，再释放执行实例、执行域与存储。提交和退役由交换线程串行安排，
循环期间执行域的流仅供这份物理计划使用，不能参与外部捕获。

把绑定结果交给 `advance` 推进一步，或交给 `prepare_cycle` 推进一个周期。
不要直接或包装后把原始 `submit`、`run` 用作普通回调。
交换器在 Forge 流与独立流之间建立双向依赖。连续物理步可共用一对事件，遇到采样或命令生效
时分开。有逐步复位回调时保留每步边界。交换器在提交获准后释放每张回执，
在 `drain()` 时等待已提交的工作。

队列满时调用返回 `False`，稍后重试同一次调用。先前接受的步和已经生效的命令都保留。
此时不要重新采样、复位或另起物理路径推进未完成的步。提交异常时设备可能已经开始执行，
应退役该交换并从已知的应用状态恢复，避免重复推进。重建后重新创建执行域并绑定物理步。

### 应用报告复位与接收命令

运行 `python -m taichi_forge.examples.graph.torch_episodes` 可复现采样后、命令生效前的局部超时。
主机已知哪些世界结束时，在对应的接受步边界调用一次 `exchange.reset_worlds(done, solver.reset)`。
传入不重复的世界编号，或按物理编号排列、覆盖**全部**世界的一维 NumPy 布尔掩码。
设备张量会被拒绝，按步安排的复位也支持上述两种主机输入。空集合直接返回 `()`。
非空时，应用在 Forge 流上接收已校验的编号元组。成功后只增加选中行的代次，并返回该元组。
失败时由应用恢复物理状态后重试。同一事件只报告一次，无需再安排复位或调用 `invalidate`。
报告前先结束命令写入并完成重试。

执行器需要自行提交整组命令时，可将所有命令成员改为声明正整数列宽，并提供一个回调。

```python
def apply(worlds, command):
    actuators.set_speeds(worlds, command.speed)

with ti.interop.TorchCudaExchange(
    observations={"q": (position, 1)}, commands={"speed": 1},
    worlds=(4, 1, 3), delay=2, apply=apply,
) as exchange:
    cycle = exchange.prepare_cycle(policy, worker, step)
    cycle()
```

目标步物理计算前，`apply` 在 Forge 流上借用连续的 CUDA f32 张量。
每个成员形状为 `(len(worlds), width)`，只保留有效行，顺序与声明一致。
全部过期时跳过回调。连续行直接借用视图，分散行使用每个成员各自的可复用设备缓冲，
每次尝试的整理字节计入 `copy_bytes`。该模式不写回 Field。执行器端的搬运、校验、限幅和物理副作用由应用负责。

只能在当前流上读取，禁止修改或保留命令。返回 None 或 True 表示成功，返回 False 会抛出
`RuntimeError`。回调失败会保留排队的命令，应用恢复部分写入后可重试周期或 `advance`。
提交成功后若物理步被拒绝，只重试物理步。回调接口无需增加主机观测或同步。

### 另一条 CUDA 流上的独立读者

向 `prepare_cycle` 或 `controller` 传入 `readers=((monitor, observe),)`。每个回调获得同一帧的
借用视图、接受步号和按所选世界顺序排列的复位代次。下面的读者累计速度平方，不需要复制观测或选择槽号。

```python
monitor = torch.cuda.Stream()
energy = torch.zeros((len(exchange.worlds), nv), device="cuda")

def observe(state, tick, generation):
    energy.addcmul_(state.qvel, state.qvel)

cycle = exchange.prepare_cycle(policy, worker, step, readers=((monitor, observe),))
for _ in range(32):
    cycle()
exchange.drain()
```

每条读者流注册一个回调，输出需保持到完成。策略先提交命令，再调度读者。
独立读者只在复用相应槽或显式排空时引入等待。读者抛出普通 Python 异常时保留已提交的命令，
其余读者仍会执行。再调用周期函数即可继续。物理拒绝重试也不会重复策略或读者。
策略抛出异常时中止本次提交，不调用读者。`drain()` 要求手动租约均已归还，只完成已提交的设备工作，
不推进物理或消费待生效的命令。关闭时也会排空。

运行 `python benchmarks/torch_cuda_exchange.py --map-size 768` 比较独立流速度分布图、完全串行和手写事件。
带 `_owner` 的路径把策略留在 Forge 流，分布图仍在独立流。加 `--reverse` 可反转起始顺序。

### 在另一条流上读取累计结果

用下面的循环替换上一例的循环，即可边更新边取样。进入作用域时切到汇总流，在设备上等待未完成的读者。
退出时让下一周期等待读取结束，作用域内抛出 Python 异常时也保留这条依赖。

```python
summary = torch.cuda.Stream()
history = torch.empty((4, *energy.shape), device=energy.device)
for i in range(4):
    for _ in range(8):
        cycle()  # 假设各步均接受
    with exchange.read_results(summary):
        history[i].copy_(energy)
exchange.drain()
```

先归还全部观测和命令租约。只在传入的流上读取应用自有结果，缓冲区须保持到完成。
作用域内禁止重入交换，周期外的写入需另行排序。如果后续生命周期完全由消费者管理，
可用 `exchange.wait_on(stream)` 单向交接。它不阻止之后的覆盖，也不让 `drain()` 等待下游消费。

运行 `python benchmarks/torch_cuda_exchange.py --aos --resets --map-size 768 --extra-reader --forge-reader`
可测试合成复位序列、两个 Torch 读者和一个 Forge 内核。加上 `--summary-every 8`，每八个周期对两项累计结果一起归约。
用 `window-mean` 对照设备排序的 `exchange_owner`、每次汇总主机等待的 `exchange_drain`、
手写事件 `events_owner` 和设备串行 `serial`。`single` 列对所有路径逐周期排空。
请用实际负载对照设备串行路径，
每次采样都让主机等待可能抵消异步提交的收益。

### 在物理推进期间汇总本次采样

如果结果完全来自本次已接受状态的采样，可用 `after_readers=(stream, callback)`
声明最后一位读者。它可以借用同一帧和读取其他已声明读者的输出。交换让它在策略和这些读者
之后、下次发布之前运行。在独立流上可与物理计算重叠。需要物理步结束后才能读取的结果，
仍在周期结束后用 `read_results`。

```python
def summarize(state, tick, generation):
    history[tick // 32].copy_(energy)

cycle = exchange.prepare_cycle(
    policy, worker, step, readers=((monitor, observe),),
    after_readers=(monitor, summarize), summary_every=8,
)
for _ in range(32):
    cycle()  # 假设各步均接受
exchange.drain()
```

每四步采样、每八次采样汇总时，前两次汇总对应步号 28 和 60。从步号 0 起计数，重试不改变相位。
默认每次采样都汇总。任一读者失败时跳过该次汇总。若汇总本身抛错，保留已提交命令和返回依赖。
恢复调用会继续物理步，不重放回调。应用负责处理部分写入的结果。

策略也可读取上次汇总。运行 `python -m taichi_forge.examples.graph.torch_feedback`，
可查看按行检查复位代次的速度滤波示例。`readers` 为空时仍等待策略完成。
应用须保持结果有效，只在声明流上操作，不得保留借用视图，汇总时不得访问可变的求解器状态。
独立写者（含复位和物理步代码）若会改写结果，须另行排序。

运行 `python -m taichi_forge.examples.graph.torch_alternating_feedback` 可查看两条 CUDA 流轮换的例子。
两条流分别保存一次速度采样，每两次采样在汇总流上求平均，并替换下一组策略使用的反馈。
即使本周期换了控制器，汇总也会按记录的事件等待各控制器流尚未完成的最后一次使用，包括先前
策略对旧反馈的读取。汇总只借用当前观测。应用须自行保存较早的结果，多条流若写入同一位置，
还需另行排序。手工 `frame.read()` 租约保留自身的复用依赖。物理拒绝时先重试同一周期，再切换策略流。

使用 `--summary-every` 时，`exchange_sample` 用独立汇总流，`exchange_local` 复用速度图流，
对应的手写路径以 `events_` 开头。它们和物理步结束后再汇总的 `exchange_owner` 读取相同的读者输出。
判断是否值得引入多流时也要对照 `serial`。

### 在 Forge 内核中读取同一帧

把内核直接放进 CUDA 交换的 `readers`。交换器按形参名称匹配观测成员，为每个槽准备只含有效列的
ndarray 视图。可只读部分成员，形参顺序可以不同于声明顺序。源从 SoA 换成交错 AoS 时沿用相同内核。
下面保留上面的 Torch 速度监测，同时在 Forge 默认流上累计位置。

```python
position_sum = ti.field(ti.f32, (len(exchange.worlds), nq))
position_sum.fill(0)

@ti.kernel
def accumulate(qpos: ti.types.ndarray(ti.f32, 2)):
    for i, j in qpos:
        position_sum[i, j] += qpos[i, j]

cycle = exchange.prepare_cycle(policy, worker, step, readers=((monitor, observe), accumulate))
for _ in range(32):
    cycle()
exchange.drain()
```

使用独立的 `@ti.kernel`，只接收二维标量 f32 ndarray 参数，无返回值和打印。结果写入单独的 Field，
并保持到执行完成。准备阶段会拒绝未知成员名、可能写入借用参数的内核、直接访问交换字段的内核及
无法确认读写范围的内核。Torch 回调可获得步号和代次，Forge 内核按 `exchange.worlds` 的顺序读取各行。
统计量的复位由应用负责。

不同周期复用视图和 JIT Graph 绑定，`graph=False` 时直接调用内核。Forge 读者在命令提交后、
物理步前排入默认流。计算耗时计入完整周期，无需额外跨流等待或复制帧。

运行 `python benchmarks/torch_cuda_exchange.py --aos --forge-reader` 可与固定列偏移的手写 Graph 绑定对照。
加 `--map-size 768` 可同时启用独立流 Torch 监测。分别比较持续周期和逐周期排空的用时，短策略可能在
同一流上串行执行最快。

## DLPack 导入

```python
import taichi_forge as ti
import numpy as np

ti.init(arch=ti.cpu)
values = np.arange(4096, dtype=np.float32)

with ti.interop.from_dlpack(values) as view:
    update_kernel(view)
```

`ExternalDenseView` 可传给兼容的 `ti.types.ndarray(...)` kernel 参数，也可传给声明了相应 runtime-storage capability 的 Graph 或 LinearOperator provider。该 view 提供 `provider`、`device`、`allocation_bytes`、`closed` 与 `close()`。

支持的 device 矩阵：

| 当前 Forge 后端 | 接受的 DLPack device | 结果 |
| --- | --- | --- |
| CPU（`x64`/`arm64`） | CPU、CUDA host memory | 受管 direct binding |
| CUDA | CUDA、CUDA managed memory | 受管 direct binding |
| Vulkan | 无 | 拒绝；DLPack pointer 不携带 Vulkan allocation 与 semaphore 合同 |
| 任意后端 | 不同 compute device | 拒绝；不做隐式 transfer |

当前 DLPack 执行要求 writable compact AOS storage，并且 byte range 可证明有效。负 stride、broadcast/overlap mapping、noncompact external affine layout 与 gradient binding 均不接受。当前可执行 access mode 为 `access="readwrite"`。

对于 CUDA producer，Forge 会按照 DLPack 协议为 CUDA stream 请求 capsule。受管 owner 会保留 capsule deleter，直到 `view.close()`、runtime finalization，或 in-flight work 完成后的安全延迟回收。`ti.reset()` 后调用 `close()` 也是安全的。除非另一个框架参与兼容的 stream/semaphore ownership 协议，应用不得同时从其它框架修改同一 allocation。

## Raw Vulkan-CUDA allocation import

外部 Vulkan producer 可以导出一块 dedicated buffer allocation 与两个 binary
semaphore，然后直接建立带类型的 CUDA view：

```python
import taichi_forge as ti

ti.init(arch=ti.cuda)
allocation = ti.interop.import_external_allocation(
    "vulkan_cuda",
    memory_handle,
    allocation_bytes=buffer_bytes,
    device_uuid=ti.interop.current_cuda_device_uuid(),
    ready_for_cuda_handle=vulkan_to_cuda_handle,
    ready_for_vulkan_handle=cuda_to_vulkan_handle,
)
positions = allocation.view(
    dtype=ti.f32,
    shape=particle_count,
    element_shape=(3,),
    offset_bytes=positions_offset,
)
```

Producer 在 CUDA 访问前 signal `ready_for_cuda_handle`，并在复用 allocation 前 wait
`ready_for_vulkan_handle`。Windows 接受 `opaque_win32`，Linux 接受 `opaque_fd`；
memory 与两个 semaphore handle 必须互不相同。preflight 验证失败时，handle 仍由 caller
持有。一旦进入 native import，Forge 会消费所有已提供的 OS handle，即使后续 CUDA
import 失败也会完成回收；原始 Vulkan allocation 与 semaphore object 仍由 producer
持有。

当前 provider 支持 dedicated buffer memory、compact AOS typed-offset view 与
read-write access。同一 allocation 的多个 view 共享一个 synchronization-domain
identity。省略 semaphore pair 必须显式设置 `allow_unsynchronized=True`；这是 unsafe
mode，caller 必须自行保证独占访问。`allocation.close()` 会 retire base owner，已有
view 则继续让 imported mapping 存活，直到其 in-flight lease 和 view owner 都完成
retire。

## Kernel 与 Graph 执行

普通 kernel submission 会解析 storage owner 与 byte range，获取带 generation 的 lease，并直接绑定已有 allocation。GPU work 会持有 lease 直到执行完成。

Graph submission 会按 synchronization-domain identity 对所有受管外部参数分组。每个 domain 在整次 submission 前只 acquire 一次，并在 enqueue 完成或异常时逆序 release。这种粗粒度 access epoch 避免同一 producer allocation 的多个 typed view 产生逐 kernel semaphore 流量。

Compact Program-owned storage 仍可进入 CUDA Graph capture。受管外部 storage 具有稳定 replay identity，但不会被捕获进 CUDA Graph；CUDA 使用 ordinary zero-copy fallback。CPU ordinary dispatch 与 Vulkan command replay 保持相同 storage/result 合同。一般 external affine view 仍不支持。

## CUDA-Vulkan 显示共享

Taichi compute backend 为 CUDA、GGUI 使用 Vulkan 渲染时，普通 `canvas.set_image(field_or_ndarray)` 会自动尝试 shared path：

1. Vulkan 分配 exportable packed-RGBA8 storage buffer；
2. CUDA 导入同一 allocation；
3. image-pack kernel 直接写入该 allocation；
4. CUDA 与 Vulkan 通过 external semaphore 交换所有权；
5. Vulkan 在常规 GGUI render submission 中采样该 storage buffer。

初次 handoff 后，一次 Vulkan render submission 会同时消费已完成的 CUDA frame，并把 allocation 释放给下一次 CUDA write。该路径不增加 device-to-host 往返、同帧 CUDA-to-Vulkan buffer copy 或默认 `ti.sync()`。Shared allocation 通过有界 renderer in-flight slot 复用。

自动路径会检查 external-memory、external-semaphore 支持，以及 CUDA/Vulkan physical-device identity。资格验证失败时，`canvas.set_image()` 的 API 不变，并自动使用既有 staging path。Host NumPy 图像继续走 host RGBA8 路径；Vulkan-native texture 和兼容 packed buffer 保持各自 native path。

可通过显示统计验证实际路径：

```python
window.reset_display_stats()
canvas.set_image(image)
window.show()
stats = window.get_display_stats()
print(stats["zero_copy_render_submissions"])
print(stats["last_render_zero_copy"])
```

`zero_copy_render_submissions` 统计真正消费 CUDA-Vulkan shared allocation 的 graphics submission。它与 `submitted_frames` 分离；后者描述 display-loop submission。

## 向后兼容行为

既有 external-array API 保持源码兼容，内部实现遵循以下策略：

- CPU 上 C-contiguous NumPy array 继续使用同步 direct ABI，避免每次小调用都注册 managed owner；
- 既有 noncompact 或其它不兼容 host array 保留原 copy fallback；
- 合格的异步 device producer 可表示为受管 DLPack owner，使 launch 持有 allocation 并进入 runtime access epoch；
- `from_dlpack()` 保持源码兼容，并进入与 `from_external()` 相同的 owner/view
  协议。历史 provider 无法满足该协议时，继续使用已有 adapter 行为；显式导入入口不会自动复制。

普通 CUDA Kernel 隐式借用临时 DLPack 参数时，Forge 为一批借用记录一个流完成事件，后续批次释放 GPU 已用完的所有者。显存占用取决于在途工作和当前批次。应用需要清空最后一批引用时可调用 `ti.sync()`。CUDA DLPack 提供方须在导出时接受消费者流。

Torch 在非默认 CUDA 流上调用 eager Kernel 时，需要同时安排输入和输出的顺序。下面的两个张量都已在当前流 `caller` 上准备好。Forge 在默认流执行，完成后由 `caller` 继续消费。两次等待均通过 GPU 事件排队，Host 可以继续提交工作。

```python
caller = torch.cuda.current_stream(x.device)
default = torch.cuda.default_stream(x.device)
default.wait_stream(caller)
try:
    with torch.cuda.stream(default):
        my_kernel(x, out)
finally:
    caller.wait_stream(default)
result = out.sum()  # 在 caller 上提交
```

## 批量借用 Torch CUDA 张量

手写前向或反向时，把无返回值的独立内核与位置参数配对提交。调用前，输入需在当前 Torch 流就绪。Forge 检查整批参数，向 Torch 分配器登记存储使用，在默认流执行普通内核，再把完成依赖交还同一调用流。非默认流每批每个方向各排一次事件等待，交接本身无需 Host 等待。提交中途出错时，已经入队的命令仍会执行，返回依赖覆盖这部分工作。

```python
import torch
import taichi_forge as ti


@ti.kernel
def add(x: ti.types.ndarray(ti.f32, 1), y: ti.types.ndarray(ti.f32, 1), b: ti.f32):
    for i in x:
        y[i] = x[i] + b

ti.init(arch=ti.cuda, enable_fallback=False)
stream = torch.cuda.Stream()
with torch.cuda.stream(stream):
    x = torch.arange(32, device="cuda", dtype=torch.float32)
    tmp, out = torch.empty_like(x), torch.empty_like(x)
    ti.interop.launch_torch_batch([(add, (x, tmp, 1.0)), (add, (tmp, out, 2.0))])
    result = out.sum()
```

支持当前设备上由 Torch 分配的连续 CUDA 张量、无梯度的稠密 Forge ndarray 和数值标量。`ti.template()` 选择器可用内置 `bool`、`int`、`float` 或 `str`。使用字符串前检查 Torch CUDA 能力字段 `string_templates`。不同选择值可能分别编译特化，建议只用有限的模式集合。运行时标量仍须是数值。设备按 UUID 匹配。每次重新绑定地址、逻辑尺寸和标量值，替换存储后可复用特化信息。默认拒绝非连续张量，不复制并返回 `None`。独立所有者管理的外部存储请使用对应的受管互操作协议，Torch 分配器无法控制其寿命。

微分由调用方负责。传入已分离的张量或使用 `torch.no_grad()`，用 `ctx.save_for_backward` 保存所需值，并提供反向计算。直接写指针不会更新 Torch 版本计数，请使用独立输出，避免覆盖已保存的数据。不支持 Forge 自动微分、打印、标量返回或 CUDA Graph 捕获。可从 `ti.interop.capabilities()["providers"]["torch_cuda"]` 查询后端和原生绑定条件，提交时仍需通过运行时检查。

能力项 `cached_array_shapes` 支持每个内核保留最近两种纯 Torch 形状布局。`cached_mixed_shapes` 为带 Forge 数组的调用独立保留最多八种布局，包括混用 Torch 张量的情况。流水线和显式整理后的输入也能复用连续布局。只有编译后的内核对象和所有逻辑形状都匹配时才复用。每次仍检查布局和保护范围，创建新提交上下文，并重新绑定 Torch 指针和字节数、Forge 分配引用和元素数以及标量。缺少相应的原生绑定支持时仍逐项绑定。

Python 布局还会按参数位置记住最近一次使用的原生元素类型和维数，不保留用户缓冲。设备索引来自 UUID 匹配。每次提交仍查询实际流并检查当前数组，同形状存储替换也要重新检查。

准备后续参数和交接流时可能再次执行 Python 代码。此时若新增预约，Forge 会在整批执行前复查原始参数。例如，批尾输出新增了待读预约，批首的清零也不会执行。拒绝后待消费的读取仍可重试。开始执行后的错误可能留下部分写入。整批期间应保持绑定稳定，并将独立工作排序到最后一次使用。

Torch 钩子还可能在**首个清零或输入复制已经执行后**保存张量。支持 `batch_reentrant_reservations` 时，Forge 在后续各个清零目标和内核执行前检查新增预约，显式整理输入后也会复查。已经写完的输出可以借读，后续重叠写入会被拒绝。批内新导出的原生目标也不能再绕过 Torch 版本计数直接清零。保护发生在操作之间。单个 Torch 操作内部的顺序和 Forge 之外的写入仍由调用者负责。

用 `ti.interop.TorchCudaReservedWriteError`（继承 `RuntimeError`）识别可能写入预约范围的冲突。执行中途遇到冲突时，先前操作已经提交，已启用的延迟输入也会被消费。先在收集流上完成读取，重建已消费的输入。只重试已知可重跑的操作，或先恢复受影响的状态。单凭异常类型无法判断整批执行到了哪一步。

运行 `python benchmarks/torch_cuda_batch_reentry.py`，比较在工作区被改写前观测其内容的三种做法。受保护的借用会阻止末尾内核，示例消费保存值后只重新提交该内核。允许重定向保存值时，可用 `torch_cuda_saved_group(protect=True, snapshot=(value,))` 复制重叠的保存值，通过 `snapshot_bytes` 核算成本。显式克隆也能保住梯度。两条复制路径都无需重试。快照不会重定向另外持有的固定工作区别名。

运行 `python benchmarks/torch_cuda_mixed_batch.py`，在两种尺寸间交替使用六个原生数组、一个 Torch 输入和一个 Torch 输出，比较默认流和独立调用流的提交成本。

### 混合批次只交接一次流

初始化 CUDA 后，用 `ti.interop.torch_cuda_device()` 按 UUID 找到匹配的 Torch 设备。查询不会切换设备，重置后应重新查询。即使只有一张卡，无法匹配也会报错。能力位为 `ti.interop.capabilities()["providers"]["torch_cuda"]` 下的 `device_query` 和 `submission`。

若整批 Torch 操作和 Forge 内核返回新分配的 Torch 结果，使用 `torch_cuda_call(operation, *inputs, device=None, reads=())`，对应能力位为 `submission_call`。调用前在匹配的设备和当前流上准备好输入。可选的设备参数用于核对预期设备。函数在 Forge 默认流执行，整批只在进入和退出时各交接一次。已在默认流上的嵌套调用不增加交接。Forge 会在交回前为所有返回张量登记调用流。

```python
@ti.kernel
def add_one(x: ti.types.ndarray(ti.f32, 1), y: ti.types.ndarray(ti.f32, 1)):
    for i in x:
        y[i] = x[i] + 1.0


def mixed_step(x):
    tmp = torch.empty_like(x)
    ti.interop.launch_torch_batch([(add_one, (x, tmp))])
    squared = tmp.square()
    result = torch.empty_like(squared)
    ti.interop.launch_torch_batch([(add_one, (squared, result))])
    return result, None, tmp[::2]


device = ti.interop.torch_cuda_device()
with torch.cuda.stream(torch.cuda.Stream(device=device)):
    x = torch.full((64,), 3.0, device=device, dtype=torch.float32)
    result, unused, diagnostic = ti.interop.torch_cuda_call(mixed_step, x, device=device)
    assert result.eq(17).all() and unused is None
    assert diagnostic.eq(4).all()
```

- 以位置参数传入 Torch 自有的只读 CUDA 张量，函数收到原始参数。返回单张量或至少包含一个张量的扁平元组。未使用的梯度可在输入和返回元组中填 `None`。允许带步长的稠密张量。新结果的多个视图可以共用一块分配。拒绝输入别名、外部存储和嵌套返回值。Forge 能核对声明的输入，无法识别所有隐藏别名。私有缓冲区应留在内部，只返回新结果。内核仍单独检查绑定，不会自动整理布局、跨设备传输或录制 Graph。
- 若需要自定义返回结构，使用 `with ti.interop.torch_cuda_submission(device, inputs=(x,)) as caller:`。当 `caller` 非空时，退出前对每个要交回的 Torch 结果执行 `result.record_stream(caller)`。这个底层作用域不检查输出。两种形式都会阻止受检查的写入覆盖已声明的输入，直到交回依赖。Forge 保存钩子也会检查与保存值重叠的已声明输入版本，包括通过 DLPack 别名保存的值。需要提前覆盖时使用显式快照。
- 自动登记只保护结果在原调用流上的分配器寿命。若再交给另一条流，可用 `workers.apply`，也可自行排序并登记新流。函数内部发出的其他流工作应在函数退出前汇合，异常时也一样。保存值及共享工作区仍需单独保护。对于函数内部的保存，在函数内建立组。可在该默认流上使用 `consume()`，或从请求流通过 `group.call_backward()` 获取新梯度。流水线中仍需在外层阶段声明共享数据的读写，并用 `consume()` 消费。
- 部分提交后抛错也会交回依赖。若交回失败，先同步发出工作的流再抛出异常。工作组未能记录事件时同步相应工作流，最终汇合失败时等待覆盖原生存储及调用方工作的已记录事件。这些异常恢复等待需要 CUDA 上下文仍能完成工作，已写入的内容不会回滚。

运行 `python benchmarks/torch_cuda_submission.py`，分别加 `--depth 1` 和 `--depth 6`，再用 `--reverse` 反向复测。用 `--default` 测量调用流已是默认流时的代价。

如果操作中会创建工作区，可用 `--depth 12 --scratch` 配对比较新建与复用。两组每环都运行两个 Forge 内核，前者每环新建原生中间数组，后者在计时前分配一次。每轮交换先后顺序。配对差值包含分配、初始化、诊断和回收。这里能复用是因为第二个内核就是最后一位读者，所有原生访问都在 Forge 流上排序。Torch 峰值不含这块原生存储。默认基准每环只运行一个 Forge 内核。

在 Python 3.11 及以上版本，`torch_cuda_call` 和 `torch_cuda_submission` 在一次提交内创建数组时可以复用相同栈帧的格式化文本。每次分配仍获取当前源码和调用栈。多次分配时可减少主机工作。工作流内部调用 `torch_cuda_call` 时，复用范围限于该次调用，单独进入工作流不会启用。调用方仍要决定工作区容量，保护保存值，并确认未结束的读者何时完成。

### 声明闭包或工作区中读取的张量

混合调用可能通过闭包读取相机字段、目标图或上游梯度。将这些张量列入 `reads`，让系统在同一次流交接中完成检查和登记，保持原函数参数不变。开放返回结构的形式也可用 `torch_cuda_submission(device, inputs=(x,), reads=(label, weights))`。能力项为 `submission_reads`，原生视图另查 `submission_native_views`。

```python
def weighted_error(x, label, weights):
    def evaluate(value):
        return (value - label).square() * weights

    return ti.interop.torch_cuda_call(evaluate, x, reads=(label, weights))


storage = ti.interop.torch_cuda_view(ti.ndarray(ti.f32, 128))
label, weights = storage[::2], storage[1::2]
label.fill_(1)
weights.fill_(3)
caller = torch.cuda.Stream()
caller.wait_stream(torch.cuda.default_stream())
with torch.cuda.stream(caller):
    x = torch.full((64,), 3.0, device="cuda")
    result = weighted_error(x, label, weights)
    assert result.eq(12).all()
```

- 传入元组或列表，元素为已就绪的只读 CUDA 张量或 `None`。可使用 Torch 自有存储，或与当前运行时导出的 Forge CUDA 数组共享原始存储的视图。切片和 detach 别名在放掉原数组后仍可用。拒绝独立 DLPack 包装和旧代次导出，即使地址相同。位置参数仍要求 Torch 自有存储。
- 同一块 Torch 存储上的附加视图共用分配器登记。每个声明范围分别保护至交回依赖，步幅范围包含空隙。原生分配的租约覆盖排在 Forge 默认流上的访问。入口不整理布局。请声明每一处实际读取，期间保持绑定稳定。受检查的写入不能覆盖保留范围。`torch_cuda_call` 会拒绝与输入共用存储的结果，即使位于声明范围之外。底层 `torch_cuda_submission` 不检查返回值。
- 调用者仍须排好此前的生产和后续读取。普通 Torch 写入可能绕过检查。反向需要保存值保护，并在提交时重新声明读取。不要用此入口隐藏写入或未汇合的其他流工作。

运行 `python benchmarks/torch_cuda_submission_reads.py`，分别加上或去掉 `--native` 和 `--reverse`，比较手工登记、显式复制及一次声明的调用流完成代价。

### 在内核之间清零混合 CUDA 缓冲区

有 `batch_zero` 能力时，可直接调用 `ti.interop.torch_cuda_zero(*buffers)` 清零。在批次中传入函数本身和目标元组或列表。下面两个视图共用临时区并向同一个输出累加。第二次只清临时区，保留第一次的贡献。

```python
@ti.kernel
def visit(tmp: ti.types.ndarray(ti.f32, 1), dst: ti.types.ndarray(ti.f32, 1), value: ti.f32):
    for i in dst:
        tmp[i] += value
        dst[i] += tmp[i]


device = ti.interop.torch_cuda_device()
caller = torch.cuda.Stream(device=device)
scratch = ti.ndarray(ti.f32, 64)
zero = ti.interop.torch_cuda_zero
with torch.cuda.stream(caller):
    total = torch.empty(64, device=device, dtype=torch.float32)
    ti.interop.launch_torch_batch([
        (zero, (scratch, total)),
        (visit, (scratch, total, 2.0)),
        (zero, (scratch,)),
        (visit, (scratch, total, 3.0)),
    ])
    assert total.eq(5).all()
```

- 批次先准备全部命令并检查清零目标，再按顺序执行，只交接一次流。后续显式整理的输入能看到清零后的值，清零不计入整理字节数。`pipe.launch_batch` 将这些写入与内核计入同一阶段。
- 目标可以是无梯度的稠密 Forge CUDA 数组，或脱离梯度图、有版本计数器的 Torch CUDA 张量。张量存储必须由 Torch 持有或属于本代规范 Forge 导出。非连续视图必须能证明各元素互不重叠，保护范围保守包含步幅空隙。不转换类型，不整理目标布局，不隐式回退。提交期间保持绑定稳定。
- 受检查的写入不能清除仍受保护的保存值或借用范围。原生数组已导出时，清零还会更新规范 Torch 视图的版本。独立外来别名与直接指针写入仍不在检查范围内。反向依赖先前的值时使用带保护的保存组。
- 多命令批次内重复使用同一张量对象时共用分配器登记，每个参数位置仍独立检查访问权限。下一批会重新登记。开始执行后发生异常时，部分缓冲可能已经改写。复用前应重新初始化或停用相关工作区。

运行 `python benchmarks/torch_cuda_batch_zero.py` 比较受检查的视图写入、单独清零和批内交错清零。已有外层提交作用域时加 `--submission`，加 `--reverse` 反转起始顺序。

### 仅为允许复制的输入整理布局

如果同一批次先写入一块存储再读取它的步幅切片，提前调用 `.contiguous()` 可能复制到旧值。沿用前文的 `add` 内核和缓冲区，把切片直接交给批次，在第二个内核使用前再复制。

```python
with torch.cuda.stream(stream):
    selected = x[::2]
    short = torch.empty_like(selected)
    copied = ti.interop.launch_torch_batch(
        [(add, (x, tmp, 1.0)), (add, (tmp[::2], short, 2.0))],
        pack_inputs=True,
    )
    assert copied == selected.nbytes
    torch.testing.assert_close(short, selected + 3)
```

- 仅当整批允许对非连续只读输入做布局复制时，给 `launch_torch_batch` 或 `pipe.launch_batch` 传 `pack_inputs=True`。可通过 `input_packing` 能力项查询支持。连续参数仍直接借用。不会转换类型、设备或自动分离梯度。
- Forge 在提交前检查整个批次。只对能证明只读的参数进行复制。非连续的输出、原地参数、作用不明的参数，以及与同一内核可能写入的范围重叠的待复制输入都会被拒绝。范围包含步幅空隙。需要写回非连续输出时，由调用者提供连续目标并在正确排序和保护下显式写回。
- 流水线按原输入的字节范围排序。在此前的写入和等待之后，Forge 在默认流上复制，再提交消费内核。相同张量对象在同一命令内只复制一次。后续命令可复用临时存储，每次重新填充。成功时返回本批复制的逻辑字节数，包含重复填充，不代表峰值显存。临时副本只供本次内核读取，反向保存值仍需单独保护。
- 如果只有部分输入允许复制，保留严格模式，仅在这些输入就绪后自行整理。不要把临时连续副本当成原输出。原始数据需要在发布后等待外部读取时，仍要登记延迟读取或由调用方确保不会提前覆盖。

运行 `python benchmarks/torch_cuda_input_packing.py` 比较 Forge 发布、Torch 池化和 Forge 消费。可改布局时，优先试用按通道读取的 `planar` 或发布相邻 RGB 的 `aligned`。后者先给 HWC 数据加批维再移动通道轴，实际检查池化结果能否直接作为连续向量输入。仅检查输入的 channels-last 标志并不足够。布局固定时可比较 Torch 端显式整理与批次内复制。

运行 `python benchmarks/torch_cuda_spectral_step.py` 查看一维去卷积。Forge 计算 Torch FFT 模糊结果的残差，再读取反向梯度。检查实际步幅。若实梯度隔一个元素取一个，严格绑定会拒绝。可以显式允许整理只读输入，也可以传入覆盖首尾元素的连续视图，让内核只读取 `i * stride`。后一种方式要求调用方控制整个区间及其空隙，末项索引也须在内核索引类型范围内。示例还在逐步更换工作流时比较手写事件与 `torch_cuda_access`。换流前释放已完成的计算图，避免保留前一条流的叶张量梯度累加器。

### 什么时候能再次写入视图？

提交前先确定每个内核**可能写入哪些字节**，包括经其他视图写入的范围，以及报错前可能执行的命令前缀。流依赖保护已提交的读取，分配器登记防止释放后过早复用。两者都不会为未来的反向计算保留旧值。

只要反向还需要某段数据，就把该范围视为只读，包括 `requires_grad=False` 的常量。同一设备上的连续张量可比较半开区间 `[data_ptr(), data_ptr() + nbytes)`，起始地址不同仍可能重叠。流顺序满足时，Forge 可以读取保存区，也可以写入与之不重叠的输出。沿用上面的 `add` 和 `stream`，这里乘法会保存权重，供计算 `u` 的梯度使用。

```python
with torch.cuda.stream(stream):
    buf = torch.arange(16, device="cuda", dtype=torch.float32)
    weights = buf[:8]
    u = torch.ones_like(weights, requires_grad=True)
    loss = (u * weights).sum()
    ti.interop.launch_torch_batch([(add, (u.detach(), buf[8:], 1.0))])
    (du,) = torch.autograd.grad(loss, u)
    torch.testing.assert_close(du, torch.arange(8, device="cuda", dtype=u.dtype))
```

若把输出改成 `buf[4:12]`，虽然内核从独立输入读取，仍会覆盖四个已保存的权重。默认情况下 Forge 看不到这项反向依赖，损失不变时梯度也可能静默改变。`detach()`、`no_grad()` 和对连续视图调用 `contiguous()` 都不能隔离存储。Torch 自身的原位写入还可能递增共享版本号，即使写的是相邻区间，也可能导致反向报错。

只有在最后一次消费已排在写入之前，且没有其他计算图再需要旧值时，才能复用这段存储。使用 `retain_graph=True` 时要计入后续反向。无法证明安全时，请改用独立输出或推迟写入。确需提前覆盖时，可以在保存旧值的操作**之前**显式克隆，并让该操作使用快照。

### 自动保护反向所需的值

用 `ti.interop.torch_cuda_saved_values()` 包住会保存共享数据的前向操作。默认不复制。Torch 实际保存的 CUDA 张量在计算图释放该份保存值前受保护，离开前向作用域、事件完成或执行一次保留图的反向都不会提前解除保护。下面的第一个例子若在反向前提交 `write`，整批会在首个内核启动前被拒绝。第二次前向明确允许快照，所以可以先覆盖。

```python
with torch.cuda.stream(stream):
    buf = torch.full((16,), 2.0, device="cuda")
    u = torch.ones_like(buf[:8], requires_grad=True)
    with ti.interop.torch_cuda_saved_values() as saves:
        loss = (u * buf[:8]).sum()
    assert saves.saved_count == 1 and saves.snapshot_bytes == 0
    write = [(add, (u.detach(), buf[4:12], 6.0))]
    with saves.consume():
        (du,) = torch.autograd.grad(loss, u)
    ti.interop.launch_torch_batch(write)
    torch.testing.assert_close(du, torch.full_like(u, 2.0))

    expected = torch.tensor([2.0] * 4 + [7.0] * 4, device="cuda")
    with ti.interop.torch_cuda_saved_values(snapshot=(buf[:8],)) as saves:
        loss = (u * buf[:8]).sum()
    assert saves.snapshot_count == 1 and saves.snapshot_bytes == 32
    ti.interop.launch_torch_batch([(add, (u.detach(), buf[:8], -1.0))])
    with saves.consume():
        (du,) = torch.autograd.grad(loss, u)
    torch.testing.assert_close(du, expected)
```

- `snapshot=(buffer,)` 选择当前设备上的连续张量或合格的 Forge 原生数组。每次保存的范围与它相交时复制**整个被保存的张量**。未命中的保存值仍按借用处理。步幅视图按含空隙的外包字节区间保守判定。不要在作用域中调整大小或重绑存储。`saved_count`、`snapshot_count`、`snapshot_bytes` 分别统计累计 CUDA 保存次数、快照次数和快照逻辑字节，不含算子工作区。
- 自定义反向可能同时读取 `ctx.saved_tensors` 和工作区里另存的输入别名。保存钩子的快照只能替换前者。提前覆写原值可能使损失不变、梯度却出错。应让最后一次工作区读取排在原存储复用之前。未做快照时，相交的实际保存值可以在其存活期间阻止受检查的写入。单独留在工作区的别名不会建立保护。必须提前复用时，在启用梯度的情况下调用 `op(x.clone())`，让工作区也只引用传入的副本。这份分配在 `snapshot_bytes` 之外另计。算子仍须维护工作区寿命和流顺序。
- 保存作用域不排序。让前向在数据就绪的流上运行。在相同流上用 `with saves.consume():` 包住反向，自动保活仍需读取的存储，退出时向 Forge 默认流排入返回依赖，包括异常前提交的工作。已发生的写入不会撤销。每次反向都要交接。若只产生新结果，且保存值与额外输入合起来非空、满足流水线的布局要求并覆盖所有共享读取，可以用 `with saves.consume(pipeline=pipe, reads=(late,)):` 包住 `torch.autograd.grad`。这只登记一个读阶段。已有梯度缓冲区可在 `writes` 中声明，其他隐式写入仍须显式排序。
- 保护覆盖普通 CUDA 内核的直接数组参数、严格批次、导出数组的常用写入方法及 `pipe.access(writes=...)`。无法证明只读的重叠参数会被拒绝。无法确认地址的受管外部视图也可能被保守拒绝。Torch 原位修改仍检查版本，独立指针别名和第三方写入可能绕过保护。请在提交前声明所有可能写入的缓冲区，或显式快照。声明本身不能证明其他执行队列已经完成。
- 限单设备、单提交线程的普通 CUDA 操作。此功能占用 Torch 的 `saved_tensors_hooks`，只支持稠密 strided 张量。不要与其他保存钩子、重算、图捕获或运行时重置混用。仅包住会保存共享数据的部分可降低开销。用 `python benchmarks/torch_cuda_saved.py` 对照手写事件、两种交接与提前覆盖的复制成本。

### 扩容后何时清理旧的 CUDA 工作区

查询 Torch CUDA 提供方的 `retirements`。工作区扩容时，其他流可能还在读取旧分配。确认不会再提交新访问后，可以让限量队列保留旧对象，在已声明的最后访问完成后执行主机清理。无法确认所有访问时，保留原有的同步关闭路径。

```python
class Scratch:
    def __init__(self, size):
        self.array = ti.ndarray(ti.i32, size)
        self.view = ti.interop.torch_cuda_view(self.array)

    def close(self):
        self.array = self.view = None


reader = torch.cuda.Stream()
with torch.cuda.stream(torch.cuda.default_stream()):
    with ti.interop.torch_cuda_retirements(limit=4) as queue:
        scratch = Scratch(1024)
        scratch.view.fill_(7)
        reader.wait_stream(torch.cuda.current_stream())
        try:
            with torch.cuda.stream(reader):
                total = scratch.view.sum()
            queue.defer(scratch.close, streams=(reader,))
        except BaseException:
            reader.synchronize()
            raise
        del scratch
    assert total.item() == 7168
    assert queue.pending == 0
```

- 先让读者等到生产完成。最后一次提交后，传入能持有旧对象的绑定方法或闭包。队列在 Forge 默认流、调用时的当前流和 `streams` 中列出的其他流上记录事件，同一流只记录一次。之后提交的工作不在这些事件的覆盖范围内。示例在失败时仍持有输入，并局部等待读者。若无法确认完成，应保留受影响的资源，恢复前停止使用。
- 只有 `defer` 正常返回才转交清理责任。若抛错，包括清理更早条目时报错，本次候选对象仍由调用者管理，不得提前释放。若保留图或其他模块将来还会提交访问，就不能交给队列。租约归还本身不能证明设备已完成。`defer` 不会检查张量别名或修复部分写入的工作区。
- 仅限同设备、同提交线程。独立回调在 Forge 默认流为当前流时执行，顺序可能与提交顺序不同，不能重入队列。默认最多保留八个已接管的回调，按条目计数，未限制字节数。队列满时先查询，仍满才等最早一项。`collect()` 不等待事件，执行就绪回调并返回数量，回调自身可能阻塞。`drain()` 等待全部条目，退出作用域时也会执行，含异常退出。
- 若事件检查失败，相关回调留在队列中。应保留队列，在恢复后、重置运行时前重试 `drain()`。已经执行过的回调即使抛错也不会重放。排空时会尝试其余条目再传播首个异常。`pending` 统计待清理条目。`capacity_waits` 和 `drain_waits` 分别统计队满及排空时尝试同步事件的次数，包含失败，不额外查询。它们不表示等待时长、分配器复用或物理回收。

#### 将最后一次读取和清理一起提交

有 `retirement_final_read` 能力时，队列可以负责单个工作流上的最后一次读取。沿用上面的 `Scratch` 类，可把手工等待、切流和失败排空换成下面的写法。

```python
reader = torch.cuda.Stream()
with ti.interop.torch_cuda_retirements(limit=4) as queue:
    scratch = Scratch(1024)
    with ti.interop.torch_cuda_access(writes=(scratch.array,)) as (dst,):
        dst.fill_(7)
    del dst
    with queue.final_read(reader, scratch.close, reads=(scratch.array,)) as (values,):
        total = values.sum()
    del scratch, values
assert total.item() == 7168
```

- 选择工作流并让输入在当前流或 Forge 默认流上就绪。工作流按需等待这两个生产流。把退役对象最后的读取全部提交到这个工作流。队列只需跟踪覆盖此前工作的一个完成事件，两个生产流都无需为此等待工作流。示例在排空后使用结果，更早使用需要另行交接。
- 传入非空元组或列表，元素为稠密 Forge 数组或已分离梯度、有版本计数的 Torch CUDA 张量。使用 Torch 自有存储或当前运行时的原生规范导出。步幅视图保持布局，不进行整理。检查包含步幅空洞，遇到重叠的保存值、已有登记或活动写入会拒绝。队列保活输入并阻止受检查的写入，收集时先解除保护，再在默认流上执行清理。
- 只交接没有其他未完成或未来用途的独立对象。检查无法发现未声明的别名、隐藏的图访问、直接 Torch 写入或声明范围之外的资源。不要换绑、调整大小、保存供反向使用或再提交访问。多个流的最后一次使用都已提交且范围明确时，沿用 `defer`。
- 进入读取前先腾出队列容量。只有正常退出读取范围才转交清理责任。部分提交失败时，队列先尝试同步该工作流。若同步也失败，原异常会链接等待异常。保留对象和队列，恢复后先重试 `drain()` 再复用。此时待处理条目保持保护和对象引用，不会调用未接收的清理函数，恢复时可能等待整个工作流。

容量为 1 时，`final_read` 在启动下一个读者前等到队列有空位。手工 `defer` 到这一步时可能已提交另一个读者。使用基准中的 `admitted` 对照相同的提交顺序。

运行 `python benchmarks/torch_cuda_retirements.py`，分别用 `--limit 1` 和 `--limit 4`，对照默认延迟与 `--cycles 0`。计时包含最后排空，清零旧缓冲区后核对读者算出的和。

#### 在清理前使用新结果

有 `retirement_final_call` 能力时，可用 `final_call` 让结果和退役队列共用一个工作流事件。最后读取、容量准入和异常排空的条件与 `final_read` 相同。

```python
reader, consumer = torch.cuda.Stream(), torch.cuda.Stream()
with ti.interop.torch_cuda_retirements(limit=4) as queue:
    scratch = Scratch(1024)
    with ti.interop.torch_cuda_access(writes=(scratch.array,)) as (dst,):
        dst.fill_(7)
    del dst
    ticket = queue.final_call(reader, lambda x: (x.sum(), None, x.max()), scratch.array, cleanup=scratch.close)
    del scratch
    with torch.cuda.stream(consumer):
        total, _, peak = ticket.join()
        score = total + peak
    assert queue.pending == 1
    torch.cuda.current_stream().wait_stream(consumer)
assert score.item() == 7175
```

- 在指定工作流上提交全部读取。返回在该流新分配、已脱离梯度图的稠密 Torch CUDA 张量，或含至少一个此类张量、允许有 `None` 的扁平元组。不要在算子中保留输入或结果。输入别名、外部分配和需要梯度的结果会被拒绝。检查无法证明无关张量的实际分配来源。只做副作用时仍用 `final_read`。
- 在原提交线程和同一运行时代次中，切到消费流调用一次 `join()`。它让该流等待工作流已记录的那段操作，并向 Torch 分配器登记结果的消费流。等待或登记失败可重试，无需重算。示例中还有第二个消费者，所以读取分数之前显式等待消费流。若多个消费者需要独立读取同一个输出，可用下文的 `queue.adopt_result`。
- `join()` 不阻塞主机，也不解除输入保护。只有收集或排空（含容量处理）才能运行清理。清理后仍可领取结果。队列容量不限制未领取结果的数量，调用者需另行控制。丢弃票据只丢弃结果，队列仍负责清理。

运行 `python benchmarks/torch_cuda_final_call.py`，可在同等输入保护下对照手工补事件并登记消费流的做法。

#### 把输入视图交给稍后才确定的消费者

有 `retirement_final_borrow` 能力时，工作流可以返回输入视图。工作流的事件只表示结果就绪，清理还要等到实际末读完成。队列在这两个阶段之间持续保护输入。

```python
device = ti.interop.torch_cuda_device()
if torch.cuda.current_device() != device.index:
    raise RuntimeError(f"Select the Forge CUDA device {device} first")
worker = torch.cuda.Stream(device=device)
with ti.interop.torch_cuda_retirements(limit=2) as queue:
    scratch = Scratch(1024)
    with ti.interop.torch_cuda_access(writes=(scratch.array,)) as (dst,):
        dst.fill_(7)
    del dst
    ticket = queue.final_borrow(worker, lambda x: (x[::2], x.max()), scratch.array, cleanup=scratch.close)
    del scratch
    consumer = torch.cuda.Stream(device=device)
    with torch.cuda.stream(consumer):
        with queue.consume(ticket) as ((part, peak),):
            score = part.sum() + peak
            del part, peak
    torch.cuda.current_stream().wait_stream(consumer)
assert score.item() == 3591
```

- 沿用末读入口对输入归属和生产顺序的要求。队列按 Forge 运行时 UUID 核对 Torch 当前设备，并检查显式工作流的设备。`consume` 在**进入作用域时**取得当前消费流。设备相符和流身份无法说明其他流上的早先写入是否完成，调用者须先建立这些依赖。外部流须按已知设备包装真实句柄，并将流的所有者保留到清理或故障恢复结束。包装本身无法证明原始句柄的来源。
- 至少返回一个非空、脱离梯度图、同类型且由已声明输入覆盖的视图。检查包括存储身份和逐元素覆盖关系，不能借用步幅空洞。扁平元组还可含工作流新分配的无梯度 Torch 张量与 `None`。不会自动复制或重新绑定外来别名。需要独立寿命时显式克隆视图并使用 `final_call`。
- `queue.consume(*tickets)` 按票据顺序返回元组。在该消费流的作用域内提交所有最后读取。不许保存、修改、留存或向外传递视图。内部用到的其他流必须在退出前交回消费流。不得重入队列。整批共用一个消费完成事件，收集时确认完成后才解除输入保护。消费时新产生的结果仍遵循 Torch 的流和分配器规则。
- 进入失败可重试或丢弃。成功进入后即使中途异常也不能再次消费。记录完成事件失败时，队列改为跟踪整条消费流。排空失败须保留队列，恢复后重试。
- 未消费票据占用容量，`collect()` 跳过这些条目。如果所有空位都被未消费票据占用，队列会在启动下一次读取前拒绝提交。显式 `drain()` 前须先消费或调用 `queue.discard(*tickets)`。丢弃后退役仍等工作流。退出队列时自动丢弃未用票据再排空。仅删除 Python 票据引用不会腾出空位。

运行 `python benchmarks/torch_cuda_final_borrow.py`，对比借用切片与显式克隆，并计入延迟 Forge 批次所需的输入保活成本。

#### 多个独立读者共享借用结果

有 `retirement_fork` 能力时，在消费前调用 `queue.fork(*tickets)`。它按传入顺序返回额外的一次性票据元组。原票据继续有效。所有读者共享同一份结果存储，包括工作流新分配的输出。算子只执行一次。首次分出额外票据时，队列也保护这些新输出，收集前拒绝受检查的写入。直接写入和未声明的别名仍不在检查范围内。建立保护失败时不发出额外票据。

```python
device = ti.interop.torch_cuda_device()
worker, training, display = [torch.cuda.Stream(device=device) for _ in range(3)]
with ti.interop.torch_cuda_retirements(limit=1) as queue:
    scratch = Scratch(1024)
    with ti.interop.torch_cuda_access(writes=(scratch.array,)) as (dst,):
        dst.fill_(7)
    del dst
    first = queue.final_borrow(worker, lambda x: (x[::2], x.max()), scratch.array, cleanup=scratch.close)
    del scratch
    (second,) = queue.fork(first)
    with torch.cuda.stream(training), queue.consume(first) as ((part, peak),):
        loss = part.sum() + peak
        del part, peak
    assert queue.collect() == 0
    with torch.cuda.stream(display), queue.consume(second) as ((part, peak),):
        intensity = part.float().mean() / peak
        del part, peak
assert loss.item() == 3591 and intensity.item() == 1
```

各读者进入 `consume` 时自行选择流，按需等待工作流，无须等待其他读者。若取消显示，直接调用 `queue.discard(second)` 代替第二次消费。进入失败仍可重试。进入后发生异常只消耗该批票据。重试前需处理部分提交已有的副作用。

一次发布只占一个容量名额。收集要求所有票据均已消费或丢弃，并确认全部已提交的读取都完成。队列为每条消费流保留最近的完成标记，丢弃其他票据不会撤销已提交的读取。没有任何读者提交时仍须等工作流。慢读者可能让整块输入继续存活，票据数量也须另行控制。若某读者要写入或需要独立寿命，可在它的读取作用域内显式复制所需切片。

运行 `python benchmarks/torch_cuda_retirement_fork.py`，再加 `--cycles 0` 复测。基准对照独立的 Torch 与 Forge 读者，以及手工通过第一条流归并第二个读者的单作用域做法。另设 hub 对照，使用额外的流手工归并两个读者，避免第二个读者绕经第一条流。默认负载包含第一条流已有的排队工作。

### 在分派过程中确定额外读者

模块需要先检查批次再决定增加哪些读者时，使用 `queue.readers(*tickets)`。检查 Torch CUDA 的 `retirement_readers` 能力。交回独立结果还需 `retirement_reader_call`。单流可继续用 `consume`。若其他模块要在本次分派结束后才读取，可提前用 `fork` 分票。

```python
device = ti.interop.torch_cuda_device()
worker, main, side = [torch.cuda.Stream(device=device) for _ in range(3)]
data = torch.arange(8, device=device, dtype=torch.int32)
with ti.interop.torch_cuda_retirements(limit=1) as queue:
    ticket = queue.final_borrow(worker, lambda x: (x[1::2], x.max()), data, cleanup=data.zero_)
    with queue.readers(ticket) as readers, readers.on(main) as ((part, peak),):
        if part.stride(0) > 1:
            pending = readers.call(side, lambda pair: pair[0].sum())
            first = peak * 2
            score = first + pending.join()
        else:
            score = peak * 2 + part.sum()
        del part, peak
assert score.item() == 30
```

- 进入外层作用域时消耗传入的票据，保护输入及工作流新分配的结果。没有读者时相当于丢弃这些票据。此前分出的其他票据仍有效。离开前结束所有内层作用域，期间不要重入队列。
- 每次 `readers.on(stream)` 都按票据顺序给出同一批只读结果。省略流时按进入内层作用域时的当前流选择。首次访问时各流按需等待原工作流。嵌套读者彼此独立，父级或同级产生的新数据需要另外交接。须声明每个读者，并保持外部流的所有者存活至清理或恢复完成。仅限提交线程、当前 Forge CUDA 设备，不支持图捕获。裸句柄不能证明设备归属。
- `readers.call(stream, operation)` 按票据顺序传入位置参数，每张票据一个。返回在该流新分配且脱离梯度图的张量，或由这些张量和可选 `None` 组成的扁平元组。拒绝输入别名，包括工作流结果的别名。在实际消费流上调用一次 `join()`，原存储清理后仍可交接。它与退役复用同一事件，同流的后续读取不会延长这次等待。需要独立保留原值时，在读取作用域内显式克隆。
- 借用结果不能带出、修改或保存供反向使用。版本检查无法发现隐藏的工作。读者报错时可能已有部分工作提交，清理仍等每条流的末次使用。记录失败时跟踪相应整条流，排空失败须重试成功再复用。

运行 `python benchmarks/torch_cuda_retirement_readers.py`，再加 `--cycles 0` 复测，对比单流、显式回传和复用完成事件。加 `--reverse` 反转起始顺序。

### 让 Warp 在实际读者的流上提交

外部模块使用 NVIDIA Warp 的隐式流时，只切换 Torch 流可能让两边在不同的流上工作。即使刚才使用过相同的 Torch 句柄，其他模块也可能已经换了 Warp 流。Torch CUDA 提供方的 `warp_stream_scope` 表示有此作用域。Warp 是可选依赖，使用前安装并初始化。以下示例假设 Forge 和 Torch 已在同一 CUDA 设备上运行。

```python
import warp as wp

wp.init()
device = ti.interop.torch_cuda_device()
worker, reader = [torch.cuda.Stream(device=device) for _ in range(2)]
src = torch.arange(16, device=device, dtype=torch.float32)


@wp.kernel
def twice(x: wp.array(dtype=wp.float32), y: wp.array(dtype=wp.float32)):
    i = wp.tid()
    y[i] = 2.0 * x[i]


def run(x):
    with ti.interop.torch_cuda_warp_stream():
        y = torch.empty_like(x)
        wp.launch(twice, dim=x.numel(), inputs=[wp.from_torch(x), wp.from_torch(y)])
        return y


with ti.interop.torch_cuda_retirements() as queue:
    ticket = queue.final_borrow(worker, lambda x: x[1::2], src, cleanup=src.zero_)
    with queue.readers(ticket) as readers:
        pending = readers.call(reader, run)
assert pending.join().sum().item() == 128
```

- 在读者、工作流或有序访问的**内部**进入作用域。进入时核对当前 Torch 流、Warp 主上下文设备及 Forge UUID，按需绑定隐式 Warp 流。退出或异常时恢复先前设备和流。作用域不插入流等待，不复制数据，也不负责存储寿命。示例由读者负责排序与保活，`join()` 交回新结果。
- 绑定单流的计划可保存 `with ti.interop.torch_cuda_warp_stream() as stream` 得到的 Warp 流。复用或反向时用 `expected=stream` 要求原设备和流。若当前 Torch 流不同，提交前拒绝。保持实际流的所有者存活，不要仅保存裸句柄。
- 外部操作须在作用域内提交到选定流。显式选用其他流、保留命令以后执行、未声明的外部写入都需要另行安排。不得在图捕获中使用。嵌套限同一主机线程，独立修改 Warp 全局设备或流的代码也须由应用串行化。
- 对自定义反向，使用下节的 `torch_cuda_save_workspace` 绑定计划的生存期。在 `handle.unpack(ctx)` 之后按该计划要求的流进入作用域。保存值释放只允许在已有顺序保证下复用，并不表示设备已执行完毕。仅做记录时也可以保存脱离梯度图的损失值。

运行 `python benchmarks/torch_cuda_warp_workspace.py`，比较保存在上下文、仅保留脱离梯度图的历史及按反向保存值管理计划，使用 `--reverse` 反转起始顺序。统计的是斜率缓冲区的逻辑字节数。

#### 在 Warp 作用域内为训练计划查询流

内层函数选择绑定到特定流的计划时，可用 `current_torch_cuda_warp_stream(device)` 读取当前作用域的 Warp 流。Torch CUDA 能力位为 `warp_stream_query`。若已有进入作用域时得到的流，也可直接传递。下面沿用上文的 `twice` 核。

```python
import warp as wp

wp.init()
device = ti.interop.torch_cuda_device()
worker = torch.cuda.Stream(device=device)


def plan_stream(x):
    return ti.interop.current_torch_cuda_warp_stream(x.device)


def evaluate(x):
    with ti.interop.torch_cuda_warp_stream(x.device):
        stream = plan_stream(x)
        assert (stream.cuda_stream or 0) == torch.cuda.current_stream().cuda_stream
        y = torch.empty_like(x)
        wp.launch(twice, dim=x.numel(), inputs=[wp.from_torch(x), wp.from_torch(y)])
        return y


x = torch.arange(16, device=device, dtype=torch.float32)
with ti.interop.torch_cuda_workers() as workers:
    y = workers.apply(worker, evaluate, x)
assert y.sum().item() == 240
```

- 进入作用域和查询时都可传入预期的 Torch 设备。查询检查本线程最内层作用域、当前运行时代次和两个框架的实际绑定。作用域外、换设备或换流后查询会报错。查询不会修复绑定或插入等待。有意换流时，用嵌套作用域重新绑定，在实际使用处查询。
- 保持物理流的所有者存活。裸句柄可能复用。若计划跨调用使用，保留其 Warp 流，下次用 `expected=plan.stream` 进入。缓存键、淘汰、工作区寿命和共享启动参数的串行修改仍由应用负责。
- 联合反向时可用 `torch_cuda_workers(saves=group)` 加入外层受保护的保存组。分开收集时，工作流汇合后将各份记录传给 `group.consume(also=...)`。单独套一层 `torch_cuda_saved_values()` 会漏掉内层钩子的保存值。运行 `python benchmarks/torch_cuda_warp_workspace.py --workers`，在两个流各有工作区池、两次反向的条件下比较直接传流和现场查询。基准用调用流上的共享视图让梯度先合并再到达共同叶子。

### 先记录命令，离开读者作用域后再提交

Warp 的 `record_cmd=True` 只记录命令。调用 `launch()` 时仍需读取原输入。Torch CUDA 提供方的 `retirement_prepared_call` 表示队列可以接管一次未来的读取。这里在记录作用域结束后才选择执行流。

```python
import warp as wp

wp.init()
device = ti.interop.torch_cuda_device()
worker, prep, late = [torch.cuda.Stream(device=device) for _ in range(3)]
src = torch.arange(16, device=device, dtype=torch.float32)


@wp.kernel
def twice(x: wp.array(dtype=wp.float32), y: wp.array(dtype=wp.float32)):
    i = wp.tid()
    y[i] = 2.0 * x[i]


def build(x):
    with ti.interop.torch_cuda_warp_stream():
        y = torch.empty_like(x)
        cmd = wp.launch(twice, dim=x.numel(), inputs=[wp.from_torch(x), wp.from_torch(y)], record_cmd=True)

    def execute():
        with ti.interop.torch_cuda_warp_stream():
            cmd.launch()
        return y

    return execute


with ti.interop.torch_cuda_retirements(limit=1) as queue:
    ticket = queue.final_borrow(worker, lambda x: x[1::2], src, cleanup=src.zero_)
    with queue.readers(ticket) as readers:
        token = readers.prepare(prep, build)
    assert queue.collect() == 0
    pending = queue.submit(token, stream=late)
assert pending.join().sum().item() == 128
assert src.count_nonzero().item() == 0
```

- `readers.prepare(stream, build)` 和 `readers.call` 传入相同的参数。构造函数返回无参可调用对象，由它独占命令与临时缓冲。借用视图只读，只能在该对象和读者作用域内使用。若构造过程在返回前失败，构造方负责其私有状态的清理。
- 离开 `readers` 后，在原线程、原队列上提交一次。两个阶段各自默认使用进入时的当前流。换流提交时，执行流等待准备完成。其他读者和记录结束后准备流上的后续工作不会自动成为依赖。可调用对象须在选定流上提交**全部**访问，返回独立、脱离梯度图的 Torch 结果。在实际消费流上调用一次 `join()`。
- 保持私有命令参数不变。若下一批改写了共享命令的参数，即使两批输入都还活着，旧命令也可能访问新地址。使用可变缓存时，将绑定参数和启动一起放进返回的可调用对象。遵守计划原有的流限制，保活外部流的所有者。不支持图捕获、隐藏的后续重放或跨设备调用。
- 进入可调用对象前失败可重试或用 `queue.discard(token)` 取消。一旦进入，即使出错也不能再次使用令牌。队列退出时自动取消未提交的命令。取消无法撤销已提交的工作，清理仍会等待准备阶段等已记录的访问。排空前必须先提交或取消。令牌沿用原输入的队列名额，可能让后续申请因容量不足而失败。
- 用 `queue.collect()` 回收已经完成最后一次访问的命令私有状态，即使还有其他读者持有同一输入也可回收。返回值只统计退役的输入所有者。返回零时也可能已经释放了临时缓冲。收集只查询完成状态，不等待。可另设下文的 command_limit 来限制在途调用数量。

### 查看布局后再决定未来的读取

若调用在提交前无需准备 GPU 数据，可使用 `readers.defer_call(operation)`。能力位为 `retirement_deferred_call`。当前读者可查看布局后再决定，无需事先分票。

```python
device = ti.interop.torch_cuda_device()
worker, primary, late = [torch.cuda.Stream(device=device) for _ in range(3)]
src = torch.arange(16, dtype=torch.float32, device=device)
with ti.interop.torch_cuda_retirements(limit=1) as queue:
    ticket = queue.final_borrow(worker, lambda x: x[1::2], src, cleanup=src.zero_)
    with queue.readers(ticket) as readers, readers.on(primary) as (view,):
        reduce = torch.amax if view.stride(0) > 1 else torch.sum
        token = readers.defer_call(reduce)
    result = queue.submit(token, stream=late)
assert result.join().item() == 15
assert src.count_nonzero().item() == 0
```

提交时，操作按票序接收原发布结果。将可变命令的参数绑定和启动放在这次调用内。登记操作不记录事件，执行流按需等待各原始生产者。它不会继承首个读者的工作。不要让闭包捕获借用视图或依赖首个读者的中间结果。需要流上准备时使用 `prepare`。两种方式遵循相同的提交、取消、失败处理和结果交接规则。

立即执行可用 `readers.call`，读取前需要独立票时用 `fork`。若要尽早释放原输入，在作用域内显式克隆并交接副本。运行 `python benchmarks/torch_cuda_prepared_call.py` 对照分票、复制和提前记录。加 `--shared` 对照长寿命输入下保留命令、轮询回收和延迟构造。用 `--native` 选择 Forge 输入，`--reverse` 反转初始顺序。

### 限制长寿命输入上的在途调用

`limit` 限制输入所有者数量。同一所有者可以有许多读者。另设 `command_limit`，可限制整个队列中 `prepare`、`defer_call` 和 `submit_read` 的调用数量。Torch CUDA 能力位为 `retirement_command_limit`。默认值 `None` 不限制此数量。

```python
device = ti.interop.torch_cuda_device()
worker, prep, late = [torch.cuda.Stream(device=device) for _ in range(3)]
src = torch.arange(16, device=device, dtype=torch.float32)


def build(x):
    scratch = x.square()
    return lambda: scratch.sum()


outputs = []
with ti.interop.torch_cuda_retirements(limit=1, command_limit=2) as queue:
    last = queue.final_borrow(worker, lambda x: x[1::2], src, cleanup=src.zero_)
    for _ in range(8):
        (ticket,) = queue.fork(last)
        with queue.readers(ticket) as readers:
            token = readers.prepare(prep, build)
        outputs.append(queue.submit(token, stream=late).join())
        assert queue.pending_commands <= 2
    with queue.readers(last) as readers:
        tail = readers.call(late, torch.sum)
assert tail.join().item() == 64
assert torch.stack(outputs).eq(680).all()
assert src.count_nonzero().item() == 0
```

- `pending_commands` 统计构造中、尚未提交和等待回收的调用。跨多个输入的一次调用只计一次。`readers.on`、`readers.call` 和应用仍持有的独立结果不占这个名额。缓冲大小与保留的结果总量需另外控制。
- 达到上限时，登记操作先查询并回收已完成的命令，不执行输入清理。仍无空位时，**主机等待**一条已提交或已取消的命令。优先选最先登记完成标记的提交或取消，记录失败时才需要按整条流恢复。队列无法预测哪条流先结束。`command_waits` 统计这类主机等待尝试。查询或等待失败仍保留相应命令。
- 若所有名额都在构造或等待提交，登记会在调用新构造函数前抛出 `RuntimeError`。离开读者作用域后可提交或取消已有令牌。上限至少要容纳提交前必须一起登记的最大一组。启用前确保已提交工作无需等待主机后续提交就能完成。
- 取消尚未启动的延迟回调可直接释放名额。提前准备的命令可能已经访问了临时缓冲，取消后仍保留准备阶段的完成标记。共享输入受保护直到全部读者用完。

运行 `python benchmarks/torch_cuda_prepared_call.py --shared --cycles 2200000` 比较轮询与限制名额。用 `--command-limit 8` 调整上限，用 `--cycles 0` 去掉模拟慢读者的延迟。

### 直接用已有读票提交

已有读票、操作和执行流时，可用 `queue.submit_read(stream, operation, *tickets)`。Torch CUDA 提供方的能力位为 `retirement_submit_read`。传入 `final_borrow`、`adopt_result` 或 `fork` 返回的原票。队列检查命令名额，用实际末读的完成事件交接新结果。

```python
device = ti.interop.torch_cuda_device()
worker, late = [torch.cuda.Stream(device=device) for _ in range(2)]
src = torch.arange(16, device=device, dtype=torch.float32)
bias = torch.ones(8, device=device, dtype=torch.float32)

with ti.interop.torch_cuda_retirements(limit=2, command_limit=1) as queue:
    a = queue.final_borrow(worker, lambda x: x[1::2], src, cleanup=src.zero_)
    b = queue.final_borrow(worker, lambda x: x, bias, cleanup=bias.zero_)
    (extra,) = queue.fork(a)
    total = queue.submit_read(late, torch.add, a, b)
    queue.discard(extra)
assert total.join().sum().item() == 72
assert src.count_nonzero().item() == 0 and bias.count_nonzero().item() == 0
```

- 回调按票序接收各份发布结果。流传 `None` 时使用当前流。依赖仅来自原生产者。所有读取都须在选定流上提交，输入只读。在该流上分配独立、脱离梯度图的 Torch 输出。在实际消费流上调用一次 `join()`。
- 名额全被未提交的命令占用、流无效或等待生产者失败时，原票仍可重试或取消。进入回调后即使部分失败也会用掉这些票，其他读票仍然独立。多张票合成一次调用时共用一个命令名额、完成事件和失败边界。需独立取消或完成时分别提交。
- 已在读者作用域内且要立即执行时用 `readers.call`。要在作用域内选择操作、稍后提交时用 `readers.defer_call`。需要在流上提前准备数据时用 `readers.prepare`。后两者的令牌交给 `queue.submit`。操作使用的私有状态须保持有效，可变命令参数在执行时绑定。
- 运行 `python benchmarks/torch_cuda_prepared_call.py --shared` 在相同的四个名额下对照 `bounded-deferred` 和 `direct`。前者在分派前预留命令名额，后者在提交时申请。两者都在等待提交时保留输入。

### 在同一作用域内选取部分输入提交命令

检查整批数据后，用 `readers.submit_read(stream, operation, *tickets)` 选择本次命令的输入。Torch CUDA 能力位为 `retirement_scoped_submit_read`。例中先计算整批的和，再根据步幅选择一个输入计算最大值，最后反序传入两份数据做差。

```python
device = ti.interop.torch_cuda_device()
worker, main, side = [torch.cuda.Stream(device=device) for _ in range(3)]
x = torch.arange(16, device=device, dtype=torch.float32)
y = torch.ones(8, device=device)

with ti.interop.torch_cuda_retirements(limit=2, command_limit=1) as queue:
    a = queue.final_borrow(worker, lambda v: v[1::2], x, cleanup=x.zero_)
    b = queue.final_borrow(worker, lambda v: v, y, cleanup=y.zero_)
    with queue.readers(a, b) as readers:
        with readers.on(main) as (left, right):
            total = (left + right).sum()
            source = a if left.stride(0) > 1 else b
        peak = readers.submit_read(side, torch.amax, source)
        delta = readers.submit_read(side, torch.sub, b, a)

assert total.item() == 72 and peak.join().item() == 15
assert delta.join().sum().item() == -56
assert not x.count_nonzero() and not y.count_nonzero()
```

- 进入 `queue.readers` 时已经消费读票。在该作用域内可用传入的原票指定参数，至少一张，顺序与回调参数一致。同一票可跨调用复用，包括发生失败后，但在一次调用中不可重复。未传入该作用域的分票不可选。若要在退出后继续提交，请事先用 `fork` 留出独立读票或使用延迟命令。
- 只依赖选中的生产者。在同一作用域内，同一条流复用已成功建立的依赖，再次使用会复查版本。一组等待中途失败，重试时会重新等待这一组。读者之间不传递新数据依赖。即使闭包能看到其他视图，也只能读取所选输入。流、只读和新输出的要求同 `queue.submit_read`。成功返回的新结果须各自交接一次。
- 多份输入合用一个命令名额，持续到完成，准入可能阻塞主机。嵌套提交时，正在执行的外层回调仍占用名额。若自行管理命令资源，读取整批可用 `readers.call`。
- 报错前可能已有读取在执行，队列保留完成依赖。已提交的操作和副作用无法撤回。只重试能安全重做的操作。退出时无需再丢弃这些原票。
- 运行 `python benchmarks/torch_cuda_prepared_call.py --shared --native` 对照 `scoped` 和 `direct`。两者都限制命令数量，前者在同一作用域完成 64 次读取和末次求和。

### 让多个消费者独立读取新结果

单个消费者可以通过 `result.join()` 直接接收输出。多方只读时，可改用 `queue.adopt_result(result)`。Torch CUDA 提供方的能力位为 `retirement_adopt_result`。每个读者都依赖原生产事件，无需复制、中间流交接或由调用方给每个读者登记分配器使用。

```python
device = ti.interop.torch_cuda_device()
worker, left, right = [torch.cuda.Stream(device=device) for _ in range(3)]
src = torch.full((32,), 3.0, device=device)
with ti.interop.torch_cuda_retirements(limit=2) as queue:
    result = queue.final_call(worker, torch.square, src, cleanup=src.zero_)
    ticket = queue.adopt_result(result)
    with queue.readers(ticket) as readers:
        total = readers.call(left, torch.sum)
        peak = readers.call(right, torch.amax)

assert total.join().item() == 288 and peak.join().item() == 9
assert src.count_nonzero().item() == 0
```

- `final_call`、`readers.call`、`submit` 或 `submit_read` 的新结果只能交接一次，在 `join` 和 `adopt_result` 中二选一。使用原线程和运行时，在图捕获外调用。再次操作同一队列前须退出读者作用域。接收方也可以是另一个队列。
- 单个张量或含可选 `None` 的扁平元组对应一张读票。立即分派可用 `readers`。多个模块稍后分别消费、提交或丢弃时，先用 `fork` 分票。只读访问，不得保留别名或保存供反向使用。回收前会拒绝受检写入。版本检查无法阻止外部代码任意改写。
- 移交后占用一个独立的所有者名额直至回收，原输入可独立清理。容量不足时可能执行清理或在主机等待。若名额全被未消费的票占用，则拒绝接收。移交失败时原结果仍可用。推理张量、带共轭或负号标记的视图不符合借用要求，可另选 `join()`。丢弃最后一张未用票仍会保护已提交的设备工作。

多条生产流的结果可用 `queue.adopt_results(*results)` 一起接收，能力位为 `retirement_adopt_results`。返回的读票元组按实参排序。每份结果保留自己的生产事件，即使包含多个视图也只占一个所有者名额。传入至少一份结果，不可重复，数量不得超过队列总上限。尚未消费的读票可能暂时阻止入队。

```python
with ti.interop.torch_cuda_retirements(limit=2) as queue:
    x = torch.full((32,), 3.0, device=device)
    y = torch.full_like(x, 5)
    first = queue.final_call(left, torch.square, x, cleanup=x.zero_)
    second = queue.final_call(right, torch.neg, y, cleanup=y.zero_)
    tickets = queue.adopt_results(first, second)
    with queue.readers(*tickets) as readers:
        total = readers.call(left, lambda a, b: (a + b).sum())
        peak = readers.call(right, lambda a, b: (a - b).amax())

assert total.join().item() == 128 and peak.join().item() == 14
```

- 整批准入失败时，传入的结果均未被消费。可以腾出名额后重试整批，或分别调用 `join()`。如果循环调用 `adopt_result`，后续失败时要保管好此前已返回的每一张读票。已提交的生产操作和准入期间执行过的清理不会回滚。成功后须逐票消费或丢弃。进入 `readers` 即消费票据，后续读者出错也不会恢复。
- 运行 `python benchmarks/torch_cuda_adopt_result.py --native --cycles 6000000`，再去掉延迟对照。`hold` 手工保留整批结果，由生产流通知两条流。`chain` 还让第二条流等待第一条流上的无关工作。`copy` 为第二个读者复制输入。`repost` 先接收再用 `final_borrow` 重新发布。`repost`、`adopt` 和 `batch` 对中间结果使用队列保护。后两者分别逐份和整批接收。

### 让自定义算子的工作区随反向保存值释放

查询 Torch CUDA 提供方的 `saved_workspace`。自定义 `torch.autograd.Function` 每次前向可能借用一个计划或原生工作槽。将强引用直接放在 `ctx` 上，会让保留的损失张量继续占用槽位。在第一次反向时交还，又会破坏保留图上的重复求导。可以把工作区的租约交给 Torch 的保存机制管理。下面用调用期间保持不变的权重演示。

```python
from types import SimpleNamespace


class WeightedSquare(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, plan):
        ctx.state = ti.interop.torch_cuda_save_workspace(ctx, plan, x)
        return x.square() * plan.weight

    @staticmethod
    def backward(ctx, dy):
        plan, (x,) = ctx.state.unpack(ctx)
        return dy * x * (2 * plan.weight), None


x = torch.ones(8, device="cuda", requires_grad=True)
y = WeightedSquare.apply(x, SimpleNamespace(weight=3.0))
for retain in (True, False):
    (dx,) = torch.autograd.grad(y.sum(), x, retain_graph=retain)
    torch.testing.assert_close(dx, torch.full_like(x, 6.0))
```

- 在前向中以一次 `torch_cuda_save_workspace` 代替 `ctx.save_for_backward`。传入非张量的所有者，再列出 Forge 当前设备上的 CUDA 张量或 `None`。上下文只保存弱句柄。反向通过 `unpack(ctx)` 一起取回所有者和保存值元组。此操作检查运行时代次，沿用 Torch 的解包及输入版本检查。
- 一个字节的 CPU 张量通过 Python 缓冲区持有所有者，无设备传输。最后一次反向或丢弃计算图时，Torch 可以释放这份引用。其他引用、外部保留的保存值或异常回溯可能延长寿命。租约不得反向持有本次计算图、上下文或输出。保持所有者内容稳定。
- 限普通 eager 保存或 Forge 保存钩子。CPU 标记不计入 CUDA 保存或快照统计。复制或重建标记的钩子可能提前释放所有者，使解包失败。使用卸载、重算或其他不兼容钩子时，应显式在上下文中保留强引用并计入更长的占用。
- 管理对象寿命不会保护隐式别名或等待 GPU 完成。另行保留输入别名时使用保存组的 `workspace()`。复用槽位前排好最后一次访问的依赖。部分写入后无法安全复用的槽位应由应用隔离。

运行 `python benchmarks/torch_cuda_save_workspace.py`，分别加上或去掉 `--protect`，对照原生工作槽、重复反向及保留损失时的开销。池容量只统计数组逻辑字节，未计分配器开销。空闲槽仍占用分配。

### 在反向中使用快照替换后的输入

如果工作区单独保存了原始输入的别名，替换 Torch 保存值后，反向仍可能通过该别名读到新数据。让工作区只持有计划或专用临时存储，把反向所需的输入交给 `torch_cuda_save_workspace`。通过句柄的 `call` 进入混合提交，能力项为 `saved_workspace_call`。

下例在前向之后才决定覆盖输入。两次反向都应读到覆盖前的值。

```python
from types import SimpleNamespace


def adjoint(plan, saved, dy):
    (value,) = saved
    return dy * value * (2 * plan.weight)


class WeightedSquare(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, plan):
        ctx.state = ti.interop.torch_cuda_save_workspace(ctx, plan, x)
        return x.square() * plan.weight

    @staticmethod
    def backward(ctx, dy):
        return ctx.state.call(ctx, adjoint, dy), None


x = torch.ones(8, device=ti.interop.torch_cuda_device(), requires_grad=True)
with ti.interop.torch_cuda_saved_group(protect=True) as group:
    y = WeightedSquare.apply(x, SimpleNamespace(weight=3.0))
with ti.interop.torch_cuda_pipeline() as pipe:
    copied = pipe.snapshot_saved([group], before_writing=(x,))
    assert copied == x.nbytes
with ti.interop.torch_cuda_access(writes=(x,)):
    x.detach().zero_()
for retain in (True, False):
    with group.consume():
        (dx,) = torch.autograd.grad(y.sum(), x, retain_graph=retain)
    torch.testing.assert_close(dx, torch.full_like(x, 6.0))
```

- 每次 `handle.call(ctx, operation, *gradients)` 重新解包并调用 `operation(workspace, saved, *gradients)`。保存元组及上游梯度共用 `torch_cuda_call` 的读取检查、流交接和新结果要求，保留 `None`。返回值不能与输入共用存储。按需传入本代原生 CUDA 视图，但仍须满足实际内核的布局限制。
- `call` 本身不复制输入。例中的复制由首次解包前的 `snapshot_saved` 显式发起。必须在读取时使用 `saved`，不要把它缓存到下一次反向。接口无法重定向工作区中另存的指针或引用。不能消除这类引用时，继续在前向前使用 `group.workspace()` 保护它们。
- 可传入 `on_error=quarantine`。解包成功后若提交、结果检查或交回失败，系统调用 `quarantine(workspace)`，再抛原异常。该回调适合标记槽位不可复用。计算图可能还会重试，不能在此提前释放槽位。解包本身失败时不会调用回调。

纯 Torch 前向可能使首个 Forge 内核在反向工作线程上运行。完成字段声明后，在初始化 Forge 的线程上向 `torch_cuda_save_workspace` 传入 `prepare_backward=True`，按首次启动的规则完成待处理的字段布局。此操作不会预编译或执行反向内核。反向结束前保持布局不变。默认仍为延迟初始化，能力项为 `saved_workspace_prepare_backward`。下方基准先验证冷启动，再测预热后的整步耗时。

运行 `python benchmarks/torch_cuda_workspace_call.py`，分别加上或去掉 `--native` 和 `--reverse`。对比提前克隆、按需快照加手工解包以及按需快照加句柄调用的复制量和两次反向总成本。

### 保护工作区中地址固定的输入

若计划必须在原地址保留相机矩阵或标定常量，在算子保存工作区时声明这些读取。即使不安装 CUDA 保存钩子，每个存活的标记都会独立保护自己的读取。能力项为 `saved_workspace_fixed_reads`。

```python
from types import SimpleNamespace


class Scale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        plan = SimpleNamespace(weight=weight.detach())
        ctx.state = ti.interop.torch_cuda_save_workspace(ctx, plan, fixed_reads=(plan.weight,))
        return x * plan.weight

    @staticmethod
    def backward(ctx, dy):
        def grad(plan, saved, incoming):
            return incoming * plan.weight

        return ctx.state.call(ctx, grad, dy), None


device = ti.interop.torch_cuda_device()
x = torch.ones(8, device=device, requires_grad=True)
weight = torch.full_like(x, 3)
first = Scale.apply(x, weight)
second = Scale.apply(x, weight)
for y in (second, first):
    (dx,) = torch.autograd.grad(y.sum(), x)
    torch.testing.assert_close(dx, torch.full_like(x, 3))
with ti.interop.torch_cuda_access(writes=(weight,)):
    weight.zero_()
```

- 传入元组或列表，元素为已就绪、带版本计数的步幅布局 Torch CUDA 张量。支持 Torch 自有存储和本代 `torch_cuda_view` 原始存储。入口不复制或整理布局，保护范围包括步幅空隙。期间保持地址、形状和绑定稳定。
- 标记持有分离梯度的别名，不把它们加到保存元组。`unpack` 和 `call` 都检查版本，后者还为固定读取处理流登记和返回别名检查。收集组的 `consume()` 会将保护维持到交回依赖。保留图、其他所有者或标记都可能延长保护。丢弃计算图时即使没有反向也可解除保护。仍须排好生产者与消费者的顺序，标记释放不表示设备完成。
- 受检查的写入不得与保护范围重叠。普通 Torch 原地修改可以绕过检查。共用版本计数时，修改切片之外的内容也可能触发版本错误。独立包装可能拥有另一份版本计数。保存组快照不能重定向固定输入。若需提前复用，请在绑定前显式克隆、通过 `group.workspace()` 准备输入，或改由反向读取可替换的保存元组。
- 对扁平 CUDA Graph，局部集合操作涉及的受保护数组只有在每处使用均能证明只读时才能读取。每次回放仍核对当前绑定。可能写入的参数、原子写目标和活动外部写冲突仍会被拒绝。该检查不改变调度或 CUDA Graph 捕获资格。

运行 `python benchmarks/torch_cuda_fixed_reads.py`，分别加上或去掉 `--native` 和 `--reverse`。`copy`、`outer` 和 `fixed` 均开启保存组保护。`plain` 仅声明固定权重，不安装额外保存钩子，输入沿用 Torch 的普通版本检查。

### 反向还要读取前向之后才生成的数据

如果标签或上游梯度由 Forge 在前向之后生成，可以用 `saves.consume(reads=(late,))` 把它和保存值放在同一次交接里。沿用上文的 `stream`，下例在反向提交后立即复用梯度输入。

```python
with torch.cuda.stream(stream):
    u = torch.ones(32, device="cuda", requires_grad=True)
    scale = torch.full_like(u, 2.0)
    with ti.interop.torch_cuda_saved_values() as saves:
        prediction = u * scale

late = ti.ndarray(ti.f32, 32)
cotangent = ti.interop.torch_cuda_view(late)
late.fill(4)
with torch.cuda.stream(stream), saves.consume(reads=(late,)):
    (du,) = torch.autograd.grad(prediction, u, grad_outputs=cotangent)
late.fill(0)
torch.testing.assert_close(du, torch.full_like(u, 8.0))
```

`reads` 接受由同设备稠密 Torch CUDA 张量或合格的 Forge 原生数组组成的元组或列表。进入时按当前存储借用，作用域内只读，退出时交回依赖，异常时也一样。额外读取不会自动快照、计入前向保存次数或延续到下一次反向。若同一区间另有前向保存值，它仍按原有寿命保护。可运行 `python benchmarks/torch_cuda_graph_training.py`，对照延后生成标签时的分开交接、合并交接和提前覆盖。

### 在流水线退出前消费梯度

仅登记读取不会跟踪新结果。若只在流水线退出后由进入流或默认流使用结果，可省去发布。在流水线内要把新分配的 Torch 张量交给后续阶段，请在生产流上、离开 `pipe.access` 或 `saves.consume(pipeline=pipe)` 之前发布。下例复用前面的 `add` 和 `stream`。

```python
w = torch.ones(32, device="cuda", requires_grad=True)
scale = torch.full_like(w, 3)
out = torch.empty_like(w)
with ti.interop.torch_cuda_pipeline() as pipe:
    with torch.cuda.stream(stream):
        with pipe.access(reads=(w, scale)), ti.interop.torch_cuda_saved_values() as saves:
            loss = (w * scale).sum()
        with saves.consume(pipeline=pipe):
            (dw,) = torch.autograd.grad(loss, w)
            pipe.publish(dw)
    pipe.launch_batch([(add, (dw, out, 1.0))])
torch.testing.assert_close(out, torch.full_like(w, 4))
```

已有目标必须在反向前声明写入。下面向已有的叶节点梯度累积。缓冲区由调用方提供，调用方还须保证 Torch 确实在原位更新。

```python
w.grad = torch.full_like(w, 2)
with ti.interop.torch_cuda_pipeline() as pipe:
    with torch.cuda.stream(stream):
        with pipe.access(reads=(w, scale)), ti.interop.torch_cuda_saved_values() as saves:
            loss = (w * scale).sum()
        with saves.consume(pipeline=pipe, writes=(w.grad,)) as (dest,):
            loss.backward()
            assert w.grad is dest
    pipe.launch_batch([(add, (dest, out, 1.0))])
torch.testing.assert_close(out, torch.full_like(w, 6))
```

- `pipe.publish(dx, dy)` 把新分配的整个存储加入本阶段事件，无需复制或主机等待。后续阶段按冲突等待。只传本阶段由 Torch 新分配的张量，跳过缺失梯度。有些导数会直接返回传入的上游梯度。与已声明输入或目标共用存储、不可调整大小的外部分配及不支持的布局会被拒绝。Forge 无法证明未声明存储的来源。发布失败后可先退出流水线，再在进入流上使用结果。已有目标不能写完再补报。
- `consume(writes=(buf,))` 在流水线内外均可用，按声明顺序返回解析后的目标。列出全部更新的缓冲区，包括累积梯度。它们之间、与保存值和晚到读取之间都不能重叠。不指定写入时仍返回 `None`。调用方负责初始化、布局、自动微分行为和存储稳定性。
- 已发布结果和已声明写入在异常退出时仍会交回依赖。部分写入的结果可能无效，应丢弃或重算。离开生产阶段前须交回其他队列。若还有延迟读者，在复用前登记读取，再交给实际消费者。梯度就绪时仍可能有未完成的读取。
- Torch CUDA 能力字段为 `pipeline_publish` 和 `backward_writes`。运行 `python benchmarks/torch_cuda_backward_outputs.py --delay 2000000`，可比较周期弹簧链上带延迟诊断的交接方式。

### 排队交接可能借用输入的结果

同一次 Torch 反向可能为一个参数直接返回传入的上游梯度，为另一个参数返回新张量。如果后续读者需要保护，请在生产结果的 `pipe.access` 或流水线反向阶段内使用 `pipe.defer_results`。下例复用前面的 `stream` 和 `add` 内核。在传入的读取登记关闭前，返回结果已获得各自的保护。

```python
a = torch.ones(32, device="cuda", requires_grad=True)
b = torch.ones_like(a, requires_grad=True)
scale, late = torch.full_like(a, 3), torch.full_like(a, 2)
left, right = torch.empty_like(a), torch.empty_like(b)
with ti.interop.torch_cuda_pipeline() as pipe:
    with torch.cuda.stream(stream):
        with pipe.access(reads=(a, b, scale)), ti.interop.torch_cuda_saved_values() as saves:
            y = a + b * scale
        source = ti.interop.defer_torch_cuda_read(late)
        with saves.consume(pipeline=pipe, reads=(source,)):
            gradients = torch.autograd.grad(y, (a, b), grad_outputs=source.tensor)
            da, db = pipe.defer_results(*gradients)
    assert source.closed
    pipe.launch_batch([(add, (da, left, 1.0)), (add, (db, right, 1.0))])
    assert da.closed and db.closed
torch.testing.assert_close(left, torch.full_like(left, 3))
torch.testing.assert_close(right, torch.full_like(right, 7))
```

- 算子须保证每个结果都是 Torch 新分配的存储或已声明输入的只读视图。声明全部共享参数，保持绑定和尺寸固定，其他队列须交回阶段流。已有目标必须提前声明 `writes`，不能把原地更新当作借用结果。
- 每个张量对应一次独立读取。多个读者可重复传同一个结果。缺失梯度 `None` 保留位置，不登记读取。用 `close()` 取消不用的读取。成功登记后即使作用域抛错也会交回已提交的依赖。部分失败时丢弃无效结果。
- 只有新存储获得新的写入事件。借用结果须与一个已声明读取共享 Torch 存储且类型相同，只能引用该读取包含的元素。对于非连续输入，流水线根据起始偏移和各轴步幅检查元素覆盖，支持常见切片、轴置换、单元素轴和广播轴。外包范围可能有空隙。无法证明覆盖的布局和与声明目标共用存储的结果会被拒绝。默认拒绝重新导入的独立重叠别名。
- 不复制，不隐式分离梯度。待登记张量须无需梯度且具有版本计数。步幅结果须启用 `allow_strided=True`。Forge 批次整理非连续只读输入仍须显式选择 `pack_inputs=True`。整组校验失败时不会留下部分结果登记，先退出流水线再在外部使用未发布的结果。
- Torch CUDA 能力字段为 `deferred_results`。已知是新分配且无需防止提前复用时保留 `pipe.publish`。运行 `python benchmarks/torch_cuda_deferred_results.py --delay 2000000`，可比较手工判断、整批登记、显式复制诊断输入和双缓冲轮换。

### 接收经 DLPack 返回的只读子视图

外部模块可以返回新结果，也可以把输入切片经 DLPack 交回。新的包装对象可能有独立的 Torch 版本计数。用 `pipe.defer_call` 只传入声明的张量，接收每个结果的待执行读取。切片由模块选择，调用方无需重复选择规则或访问模块内部缓冲区。

```python
def sensor(x):
    crop = x[1:, 2::2]
    return torch.from_dlpack(crop), crop.square()


samples = torch.arange(32, device="cuda", dtype=torch.float32).reshape(4, 8)
worker = torch.cuda.Stream()
with ti.interop.torch_cuda_pipeline(allow_strided=True) as pipe:
    with torch.cuda.stream(worker):
        raw, energy = pipe.defer_call(sensor, samples, rebind_aliases=True)
    squared = pipe.apply(torch.square, raw)
    with pipe.access(reads=(energy, squared)) as (expected, actual):
        torch.testing.assert_close(actual, expected)
    assert raw.closed and energy.closed
```

- 在生产流上调用，传入至少一个已就绪且有版本计数的只读输入。模块收到独立的张量元数据，底层存储共享。使用当前流或在返回前接回内部工作，保持输入不变，不保留未声明的用途。调用期间保护输入免受经过检查的写入，正常返回时核对版本。失败也会接回已提交工作，已经发生的写入不会撤销。
- 返回一个分离梯度的张量或符合 `defer_results` 约定的非空元组。已有访问阶段或反向上下文时可直接用 `pipe.defer_results(*values, rebind_aliases=True)`。两个接口默认均拒绝独立包装的重叠别名。Torch CUDA 能力项为 `deferred_call` 和 `rebind_result_aliases`。
- 主动启用重建后，非空且存储大小固定的外部别名只提供布局。流水线核对类型、偏移、步幅和元素覆盖，在已声明的读取上零复制重建视图，沿用其存储、版本计数和原写入依赖。重建时使用 Torch 管理的输入或直接传入 Forge ndarray。另一层独立 DLPack 包装无法证明所有权。所有者有歧义、覆盖不能证明或与声明目标共用存储时拒绝。新分配的结果须由 Torch 管理。
- 交接后停用外部别名。独立指针写入可能绕过版本检查。保持绑定不变，声明所有用途。一次读取在消费或取消后结束，其他读取和反向保存值仍可能阻止复用。对非连续批次输入，可比较显式整理和模块在合法访问期间主动复制的代价。

运行 `python benchmarks/torch_cuda_alias_results.py`，分别使用 `--stride 1` 和 `--stride 2`，再加 `--reverse` 交换初始顺序。

### 拆分带行填充的上游梯度

检查 Torch CUDA 能力字段 `strided_result_subviews`。下例中，`a` 的梯度可以借用带行填充输入的第二行，`b` 的梯度则新分配。两者一起交接，当步更新和诊断各自登记一次对第一个梯度的读取。这里复用前面的 `stream` 和 `add` 内核，取消不用的第二个梯度。

```python
a = torch.ones(32, device="cuda", requires_grad=True)
b = torch.ones_like(a, requires_grad=True)
pool = torch.full((2, 40), 3.0, device="cuda")
force = pool[:, :32]
out = torch.empty_like(a)
with ti.interop.torch_cuda_pipeline(allow_strided=True) as pipe:
    with torch.cuda.stream(stream):
        with pipe.access(reads=(a, b)), ti.interop.torch_cuda_saved_group(protect=True) as saves:
            pair = torch.stack((b, a - b.square()))
        with saves.consume(pipeline=pipe, reads=(force,)):
            ga, gb = torch.autograd.grad(pair, (a, b), grad_outputs=force)
            first, second, monitor = pipe.defer_results(ga, gb, ga)
    pipe.launch_batch([(add, (first, out, 1.0))])
    second.close()
    check = pipe.apply(torch.square, monitor)
torch.testing.assert_close(out, torch.full_like(out, 4))
torch.testing.assert_close(check, torch.full_like(check, 9))
```

每份登记保护自身的外包范围，含步幅间隙。其他保存值和读者仍然有效。即使字节范围不相交，Torch 写入同一存储的其他视图也可能递增共享版本计数。消费前保持版本不变。运行 `python benchmarks/torch_cuda_shared_pipeline.py --ground` 比较固定调度、显式复制和自动交接。

### 交接后增加读者

生产方返回后才收到诊断请求时，调度方可以从尚未进入消费阶段的登记追加独立读取。下例复用前面的 `add` 内核。生产方把输入直接交给当步更新，调度方需要在诊断执行前复用这块存储。

```python
slot = torch.full((32,), 2.0, device="cuda")
updated = torch.empty_like(slot)
with ti.interop.torch_cuda_pipeline() as pipe:
    with pipe.access(reads=(slot,)):
        (current,) = pipe.defer_results(slot)
    monitor = ti.interop.defer_torch_cuda_read(current, snapshot=(slot,), pipeline=pipe)
    pipe.launch_batch([(add, (current, updated, 1.0))])
    with pipe.access(writes=(slot,)):
        slot.fill_(9)
    diagnostic = pipe.apply(torch.square, monitor)
assert monitor.snapshot_bytes == 128
torch.testing.assert_close(updated, torch.full_like(updated, 3))
torch.testing.assert_close(diagnostic, torch.full_like(diagnostic, 4))
```

- 严格共享时调用 `ti.interop.defer_torch_cuda_read(current)`，不复制也不增加流等待。各个读者可以任意顺序提交，每个读者在交回执行依赖或调用 `close()` 取消之前都会独立阻止受检查的写入。已经进入消费阶段或关闭的登记不能再追加读者。
- 复用哪块存储由调用方决定。`snapshot=(slot,)` 显式允许在字节范围重叠时复制整个逻辑值。位于其他分配的结果继续共享。原有读者仍使用原存储。新登记的 `snapshot_bytes` 在消费后仍可查询。各次请求相互独立。若需共享同一份快照，可从这份快照尚未消费的登记追加读取。
- 复制会在当前 Torch 流上读取。流水线的两个阶段之间传入同一个 `pipeline=pipe`，让复制与之前的写入及后续读写正确排序。在流水线外按 `torch_cuda_access` 的约定提供已就绪的输入。步幅数据需在登记和流水线分别启用 `allow_strided=True`。范围包含步幅空隙，复制可能改变步幅。调用方须保持绑定稳定并声明外部访问，隐藏写入仍有风险。
- 可查询 Torch CUDA 的 `deferred_read_fanout` 和 `deferred_read_snapshot`。如果所有读取均可先行完成，直接交接能省去登记成本。严格共享的延迟读者需要推迟复用或轮换缓冲区。可运行 `python benchmarks/torch_cuda_deferred_results.py --queued --delay 2000000` 比较。

### 读者排队后再腾出缓冲区

调度方可能在读取登记已经分发后才发现需要复用原槽。优先使用空闲槽，或者在时序允许时提前提交读者。如果允许复制，在同一流水线或已关联的流水线中，阶段之间调用 `snapshot_reads`。明确列出允许迁移的读者和即将写入的缓冲区。队列沿用原来的登记，可以逆序消费。

```python
slot = torch.full((32,), 2.0, device="cuda")
with ti.interop.torch_cuda_pipeline() as pipe:
    with pipe.access(reads=(slot,)):
        first, second = pipe.defer_results(slot, slot)
    copied = pipe.snapshot_reads([first, second], before_writing=(slot,))
    with pipe.access(writes=(slot,)):
        slot.fill_(9)
    b = pipe.apply(torch.neg, second)
    a = pipe.apply(torch.square, first)
assert copied == 128
torch.testing.assert_close(a, torch.full_like(a, 4))
torch.testing.assert_close(b, torch.full_like(b, -2))
```

- 以元组或列表传入尚未提交的读取登记。只有与 `before_writing` 重叠的读取会迁移。命中时在当前流复制**整个逻辑值**，判断重叠时包含步幅间隙。处理步幅值需要流水线启用 `allow_strided=True`，复制可能改变步幅。
- 返回本次实际复制的逻辑字节数。共享 Torch 存储且类型、偏移、形状和步幅相同的视图共用一份副本。每份登记的 `snapshot_bytes` 累计该读者的逻辑快照字节，含共享副本，不要相加估算实际流量。
- 先校验和复制，再替换登记指向的值。复制失败保留原登记。未列出的读者和保存值继续受保护。后续仍使用同组受检查写入。迁移后再选择交回范围，先前选定的范围仍指向原存储。不要并发修改、换绑或消费这些登记。
- Torch CUDA 能力字段为 `pipeline_snapshot_reads`。运行 `python benchmarks/torch_cuda_queued_snapshots.py --delay 1000000` 比较提前复制、手工替换、按需快照与直接交接。

### 前向结束后才确定要复用的反向输入

可以等待时，先完成反向或轮换槽位，避免复制。已知覆盖计划时，前向期间就可以选定快照。
如果复用需求在前向结束后才到达，先查询 `pipeline_snapshot_saved`。只有模块允许克隆，
且保存张量覆盖对相关字节的**全部反向读取**时，才使用下面的做法。

```python
@ti.kernel
def reuse_weight(row: ti.types.ndarray(ti.f32, 1)):
    for i in row:
        row[i] = -1.0


weights = torch.full((2, 32), 3.0, device="cuda")
x = torch.ones(32, device="cuda", requires_grad=True)
worker = torch.cuda.Stream()
with ti.interop.torch_cuda_pipeline() as pipe:
    with torch.cuda.stream(worker):
        with pipe.access(reads=(x, weights)), ti.interop.torch_cuda_saved_group(protect=True) as group:
            loss = (x * torch.from_dlpack(weights[0])).sum()
        requested = weights[0]
        copied = pipe.snapshot_saved([group], before_writing=(requested,))
        assert copied == requested.nbytes
    pipe.launch_batch([(reuse_weight, (requested,))])
    with torch.cuda.stream(worker), group.consume(pipeline=pipe):
        (grad,) = torch.autograd.grad(loss, x)
        pipe.publish(grad)
torch.testing.assert_close(grad, torch.full_like(x, 3))
```

- 在收集时的线程和 CUDA 流上，于前向结束后、相关保存值首次解包前，在阶段之间调用
  `snapshot_saved`。即使保留了计算图，已经解包的保存值也不能再迁移。保持绑定稳定，
  通过流水线安排相关访问与每次反向的顺序。
- 用元组或列表传入收集组及写入目标。每个仍存活且与目标重叠的保存值都会完整复制。
  跨步视图按含间隙的范围判断重叠，跨步读取需要 `allow_strided=True`，克隆后步幅可能变化。
  嵌套组共享的同一次保存只计一次。同一个值分别保存多次则分别计费。返回值是这次实际复制的
  逻辑字节数。组的 `snapshot_bytes` 仍只统计前向快照。
- 克隆或注册失败时保留原保护。版本冲突时需要重新取得有效的前向结果。工作区引用无法事后替换，
  请在算子调用前用 `group.workspace` 准备。其他组、待消费读取和未声明的使用仍需单独处理。
  写入必须经过检查。隐含别名、并发提交、外部直接改写和图捕获不在保障范围内。
- 运行 `python benchmarks/torch_cuda_saved_aliases.py --reuse-first` 比较固定调度、
  前向快照和事后复用。复制字节数降低时，峰值显存和整步耗时仍可能不变或上升。

### 诊断排队期间复用缓冲区

消费顺序固定时可直接交接。延迟变化时，调度方可在流水线阶段之间检查候选缓冲区。在计划执行写入的 Torch 流上查询，Forge 批次则在默认流上查询。下例沿用前面的工作流 `stream`，只提前提交读取 `slot` 的诊断。

```python
slot = torch.full((32,), 2.0, device="cuda")
other = torch.full_like(slot, 3)
with ti.interop.torch_cuda_pipeline() as pipe:
    with pipe.access(reads=(slot, other)):
        waiting = list(pipe.defer_results(other, slot))
    assert pipe.write_status(slot) == "protected"
    reader = next(job for job in waiting if job.overlaps(slot))
    waiting.remove(reader)
    with torch.cuda.stream(stream):
        diagnostic = pipe.apply(torch.square, reader)
    assert reader.closed and pipe.write_status(slot) in ("pending", "ordered")
    with pipe.access(writes=(slot,)):
        slot.fill_(9)
    later = pipe.apply(torch.square, waiting.pop())
torch.testing.assert_close(diagnostic, torch.full_like(slot, 4))
torch.testing.assert_close(later, torch.full_like(other, 9))
```

| `pipe.write_status(buffer)` | 对流水线写入的影响 |
| --- | --- |
| `protected` | 仍有读取登记、反向保存值或外部访问保护该范围。换槽或先结束相关使用。 |
| `pending` | 其他流上有未完成的冲突访问，当前流尚未等待。流水线可以为写入排序，想避开这次依赖时可另选缓冲区。 |
| `ordered` | 未发现上述冲突，当前流上的工作仍可能尚未完成。 |

查询复用已有范围保护和事件，不插入等待、不记录新事件、不复制数据。它不预留存储，也不验证写入布局。公共入口依赖不计入选槽提示，未声明的工作和未关联流水线的事件历史不可见。登记关闭只表示已交回执行依赖或已取消，不能据此认定设备已完成。须继续通过受检查的阶段提交并保持尺寸和绑定稳定。

`reader.overlaps(*buffers)` 检查尚未消费的读者是否与任一指定存储重叠，包含步幅空隙，不消耗登记。提交一个读者后还应复查，其他用途可能仍在保护这块存储。没有可提前执行的读者时，可换槽、推迟复用或事先显式选择快照。队列上限、是否取消和能否提前执行由调用方决定。不要轮询等待尚未提交的读者自行结束。发生异常时关闭不用的登记。

可查询 Torch CUDA 能力 `pipeline_write_status` 和 `deferred_read_overlap`。运行 `python benchmarks/torch_cuda_deferred_results.py --lag 4`，比较固定轮换、手工维护寿命、按状态选槽、单槽快照和允许提前提交的小池。

### 多个流水线作用域协作

模块可以复用同一个句柄时优先用一条流水线。各自打开作用域时，在同一宿主线程上、交换数据前向新作用域传入 `share=engine`。下例沿用前面的 `add` 内核和 `stream`，训练作用域仍然打开时，计算模块已能提交更新和复用保存过的输入。

```python
src = torch.ones(32, device="cuda")
weight = torch.ones_like(src, requires_grad=True)
slot, out = torch.empty_like(src), torch.empty_like(src)
with ti.interop.torch_cuda_pipeline() as engine:
    engine.launch_batch([(add, (src, slot, 1.0))])
    with ti.interop.torch_cuda_pipeline(share=engine) as train:
        with torch.cuda.stream(stream), train.access(reads=(weight, slot)):
            with ti.interop.torch_cuda_saved_group(protect=True) as saves:
                loss = (weight * slot).sum()
        assert engine.write_status(slot) == "protected"
        with torch.cuda.stream(stream), saves.consume(pipeline=train):
            (grad,) = torch.autograd.grad(loss, weight)
            (reader,) = train.defer_results(grad)
        engine.launch_batch([(add, (reader, out, 1.0)), (add, (src, slot, 8.0))])
torch.testing.assert_close(out, torch.full_like(out, 3))
torch.testing.assert_close(slot, torch.full_like(slot, 9))
```

- 关联作用域共享已声明的访问范围、阶段事件、等待记录和存储保活。计算图仍保存该值时，受检查写入会被拒绝。最后一次反向后可提交写入，流水线将它排在实际读取之后。反向仍须在收集流上提交。快照、发布和取消约定不变。步幅和整理选项各自独立。
- 入口接收进入流之前的工作。默认情况下，每个作用域退出时，包括异常退出，默认流都会收齐截至此时**全部关联作用域**提交的阶段，再把依赖交回该作用域的进入流，无需宿主等待。共享期间继续通过声明过的阶段访问。各模块可交替提交，不能互相嵌套阶段。尽量按一组操作打开作用域，减少反复汇合。
- 未关联的流水线各自维护事件历史。读取登记在提交前保护字节，仅传递句柄无法为独立流排序。登记关闭或查询返回 `ordered` 都不能证明组外工作已完成。分开的组需显式交接双向依赖，或先结束一个作用域，在收到返回依赖的流上把结果交给下一个作用域。
- 可查询 Torch CUDA 能力 `shared_pipeline_order`。运行 `python benchmarks/torch_cuda_shared_pipeline.py --delay 2000000`，比较即时消费、单流水线、显式事件与三个协作模块。固定调度已知别名关系和每槽的最后使用时机，可以省去登记。这些条件会改变时应保留检查。

### 交回当步结果，让其他工作继续执行

每步退出一次的模块可能被无关诊断拖慢。如果另一个关联作用域仍会保持打开，可在阶段之间调用一次 `return_only`，选出正常退出时默认流和进入流需要的范围。下例沿用前面的 `stream`，将诊断留给计算模块。通过计算模块复用 `other` 时，仍会等诊断读完。

```python
src = torch.full((32,), 2.0, device="cuda")
other = torch.full_like(src, 3)
diagnostic_stream = torch.cuda.Stream()
with ti.interop.torch_cuda_pipeline() as engine:
    with ti.interop.torch_cuda_pipeline(share=engine) as model:
        with torch.cuda.stream(stream):
            updated = model.apply(torch.square, src)
        with torch.cuda.stream(diagnostic_stream):
            diagnostic = engine.apply(torch.square, other)
        model.return_only(updated)
    delivered = updated + 1
    with engine.access(writes=(other,)):
        other.fill_(9)
torch.testing.assert_close(delivered, torch.full_like(src, 5))
torch.testing.assert_close(diagnostic, torch.full_like(src, 9))
```

- 选择时按当前存储确定范围，包含步幅空隙。退出时收齐所有与这些范围重叠的已提交读写，包括选择后由其他关联方提交的访问。相同流上的前序工作、入口和默认流的正常依赖仍然生效。查询和交接不增加宿主等待或数据复制。
- 如果后续使用全部通过仍打开的流水线提交，可调用 `model.return_only()`，将所有阶段留给关联组。未选存储仍受组内排序和寿命约束。保持绑定稳定，组外访问不会自动被识别。交回范围不会消耗待提交的读取登记，也不会释放反向保存值。
- 带异常退出及最后一个作用域退出时始终收齐整组工作。没有其他打开的关联作用域时会拒绝选择。可共用一条长寿命流水线时，能省去重复进入和选择的开销。
- 可查询 Torch CUDA 能力 `pipeline_return_only`。运行 `python benchmarks/torch_cuda_shared_pipeline.py --per-step --delay 2000000` 比较不同交接策略。改用 `--delay 8000000 --delay-every 4` 可将相同的额外周期集中到每四个样本中的一个。

### 合并多次前向的损失

一次反向用到多次独立保护的前向时，把相关保存记录一起传入。即使反向途中释放了最后一份保存引用，Forge 也会等这次读完再写。下例的前向和反向在同一 CUDA 设备和流上执行。需要独立工作流时，参见下文 `saved_group_workers` 示例。

```python
with torch.cuda.stream(stream):
    w = torch.ones(32, device="cuda", requires_grad=True)
    left = torch.full_like(w, 2)
    right = torch.full_like(w, 5)
    with ti.interop.torch_cuda_saved_values() as first:
        a = w * left
    with ti.interop.torch_cuda_saved_values() as second:
        b = w * right
    loss = (a + b).sum()
    with first.consume(also=(second,)):
        (dw,) = torch.autograd.grad(loss, w)
torch.testing.assert_close(dw, torch.full_like(dw, 7))
```

`also` 接受元组或列表，重复传入同一组只计一次。各组独立决定快照并分别计数。每次反向都要列全相关组，包括 `retain_graph=True` 后的再次反向。Forge 无法从损失推断其他组。前向已经执行完，后续反向仍可能需要原值。

在流水线中用 `first.consume(also=(second,), reads=(late,), pipeline=pipe)` 登记一个读取阶段。沿用上文的布局和新分配输出要求。晚到的输入仍放在 `reads` 里。漏列一组可能导致后续写入抢在设备读完之前执行。流水线阶段不能嵌套。如果一个作用域已覆盖全部保存值，沿用 `saves.consume()` 即可。

上游梯度在反向入口就绪时，直接列入 `reads` 即可。支持 `guarded_handoff_registration` 时，即使登记前一个参数的分配器使用情况触发回调，受检写入也无法覆盖这个梯度。`torch_cuda_access`、`pipe.access`、`pipe.apply` 和 `pipe.defer_call` 声明的输入同样受到保护。保护从登记前持续到提交返回依赖或流水线阶段事件。已有反向目标、`torch_cuda_access` 写入目标及 `pipe.apply` 的输出还会拒绝受检读取。普通 `pipe.access` 的写入目标在登记和准入期间排除重入，进入后由阶段主体接管，可以运行受检 Graph 完成写入。此时设备可能仍在执行，后续使用仍需通过流水线排序。

若生产更早或需跨越阶段间隙，在生产时用 `defer_torch_cuda_read` 或 `pipe.defer_results` 预约，再把句柄列入 `reads`。登记失败时待用句柄仍可用。阶段开始后发生错误，句柄可能已消费，也可能留下部分写入。参数解析和提交期间保持绑定稳定，独立工作须自行汇合，并排除未声明的写入。

运行 `python benchmarks/torch_cuda_joint_backward.py` 可比较手工排序、嵌套交接、合并交接，以及流水线里手工列出第二组输入和直接传入保存记录的代价。Forge 在流水线退出后消费新梯度，计时包含缓冲区复用。

### 由调用方收集模块内的保存值

当参与损失的模块随输入变化时，可以用 `torch_cuda_saved_group()` 包住这次组合。模块仍用 `torch_cuda_saved_values()` 标出需要保护的计算，只需返回结果。普通保存作用域嵌套时，Torch 只使用最内层的钩子，外层可能漏掉内层保存值。收集组默认不安装钩子。

```python
def project(w, feature):
    with ti.interop.torch_cuda_saved_values():
        return w * feature


with torch.cuda.stream(stream):
    w = torch.ones(32, device="cuda", requires_grad=True)
    features = [torch.full_like(w, v) for v in (2, 5, 3)]
    with ti.interop.torch_cuda_saved_group() as group:
        loss = sum(project(w, feature).sum() for feature in features)
    with group.consume():
        (dw,) = torch.autograd.grad(loss, w)
torch.testing.assert_close(dw, torch.full_like(dw, 10))
```

- 默认只收集作用域内通过 Forge 保存钩子实际保存的 CUDA 值。未保护的运算、进入组之前的保存和其他线程的保存不会自动加入。`consume()` 要求组中收集过 CUDA 保存值或仍有工作区标记持有 `fixed_reads`。后者的保存计数可以为零。已有部分记录时，组无法判断是否还有遗漏。
- 组跟踪仍存活的记录，不延长计算图寿命。嵌套组共享记录，每组的计数包含其范围内的快照，重复统计不代表再次复制。模块可以自行指定 `snapshot`。即使丢弃输出或前向中途抛错，也按实际保留的记录保护。
- 直接消费时，每次反向都在收集保存值的线程、设备和流上进入 `group.consume()`。晚到输入可用 `group.consume(pipeline=pipe, reads=(late,))`。返回依赖覆盖该组全部存活记录，可能包含本次损失没有用到的分支。需要缩小范围时可分组或用 `also` 明列。默认流水线拒绝非连续保存值。可选用 `allow_strided=True` 或在流水线外直接交接。
- 组不安排不同流之间的梯度累积。两条流同时持有引用同一叶节点的计算图时，Torch 可能增加同步。已知最后使用者且能保证原值不被提前覆盖时，可继续直接借用。

用 `python benchmarks/torch_cuda_joint_backward.py --alternate` 在隔步加入第三个分支的条件下比较手工排序、列出保存记录和按组收集。

#### 从另一条流请求梯度

前向完成后才由调度方提供上游梯度时，可在调度流调用 `group.call_backward(operation, *reads)`。Forge 在收集保存值的流上运行回调，并将完成依赖交回请求流。可查询 Torch CUDA 能力字段 `saved_group_call_backward`。

```python
collector = torch.cuda.Stream()
coordinator = torch.cuda.Stream()
with torch.cuda.stream(collector):
    w = torch.ones(16, device="cuda", requires_grad=True)
    x = torch.full_like(w, 3.0)
    with ti.interop.torch_cuda_saved_group(protect=True) as group:
        y = w * x

with torch.cuda.stream(coordinator):
    late = torch.full((32,), 2.0, device="cuda")[::2]
    (dw,) = group.call_backward(lambda dy: torch.autograd.grad(y, w, dy), late)
    ti.interop.torch_cuda_zero(late)
    torch.testing.assert_close(dw, torch.full_like(dw, 6.0))
```

- 保持收集时的线程、设备和运行时代次，确保外部流的所有者仍然存活。用 `also=(other_group,)` 合并在同一条流上收集的组。不同收集流分别调用。先结束前向工作流的提交。共享叶节点时 Torch 可能增加同步。
- 晚到的只读输入须在请求流或 Forge 默认流就绪。支持 Torch 自有存储、当前代次的标准 Forge 导出、可导出的稠密 Forge 数组及这些数据的待消费读凭据。回调按顺序收到解析后的张量，保留布局，不做打包。独立流上的操作须在回调返回或抛错前接回收集流。只切流无法保证写入顺序。
- 返回独立新分配且已分离的 Torch CUDA 张量，或含此类张量和可选 `None` 的一层元组。接口检查结果与存活的保存值、工作区固定输入及声明输入的别名关系，跨流时为请求流登记结果。调用方仍须排除隐藏别名。有些导数会直接返回上游梯度，需要独立存储时显式克隆。若保留别名、写入已有缓冲区或使用流水线，在收集流上用 `consume()`。
- 两条返回依赖都在读保护内提交。进入前失败保留待读凭据。进入后即使结果校验失败也会消耗凭据，此时反向可能已释放计算图。返回等待失败时，恢复可能需要同步收集流。

运行 `python benchmarks/torch_cuda_group_call.py` 可比较两种交接方式的整步代价，一种手工等待和登记，另一种调用 `call_backward`。示例包含两次受保护前向及逆序反向。

#### 由调度方选择提前复用的存储

受保护模块旁边还有普通 Torch 运算时，即使组中已有保存记录，也可能漏掉普通运算。用 `protect=True` 为外围代码安装 Forge 保存钩子。尽量缩小作用域，覆盖整个模型可能比只覆盖损失多收集许多保存值。下例中，前面的模块保存 `a`，普通 Torch 运算保存 `b`，只有调用方知道第一块存储要提前复用。

```python
with torch.cuda.stream(stream):
    w = torch.ones(32, device="cuda", requires_grad=True)
    early = torch.full_like(w, 2)
    late = torch.full_like(w, 4)
    queued = ti.interop.defer_torch_cuda_read(early)
    with ti.interop.torch_cuda_saved_group(protect=True, snapshot=(queued,)) as group:
        with ti.interop.torch_cuda_access(queued, late) as (a, b):
            loss = (project(w, a) + w * b).sum()
    assert queued.closed and group.saved_count == 2
    assert group.snapshot_count == 1 and group.snapshot_bytes == early.nbytes
    with ti.interop.torch_cuda_access(writes=(early,)):
        early.fill_(9)
    with group.consume():
        (dw,) = torch.autograd.grad(loss, w)
torch.testing.assert_close(dw, torch.full_like(dw, 6))
```

- 两个选项独立生效。各层都不指定 `snapshot` 时，保存值全部借用。不开启 `protect=True` 时，选择只对已经经过 Forge 钩子的保存生效。局部钩子与所有活跃组的选择合并，一次保存同时命中多层时只复制一次完整保存张量。即使地址和版本相同，多次保存也可能读到不同内容。
- 组可选择同设备的稠密步幅 Torch 张量、合格的 Forge 数组、Torch CUDA 直接导入或尚未消费的延迟读取。选择范围和保存范围都包含步幅空隙。选中延迟读取会将存储保留到组作用域结束，读取仍待消费。已进入读取阶段时请传解析出的张量。保持存储尺寸固定。其他读者和没有快照的保存值仍会阻止提前复用。
- 组不安排前向顺序，也无法发现隐藏写入。仍须声明访问，交回工作流，在收集时的流上交接每次反向。其他线程或第三方保存钩子可能绕过收集。作用域内避免使用检查点重算、图捕获和运行时重置。
- Torch CUDA 能力字段为 `saved_group_protection` 和 `saved_group_snapshot`。运行 `python benchmarks/torch_cuda_group_reuse.py` 比较双缓冲、手工克隆、立即消费并保护反向及两种排队交接，覆盖独立当步读取和逆序反向。

#### 联合反向时收集工作流保存值

模块可以保留自己的 Forge 保存钩子，只返回计算结果。下例在调用流保存一个输入，两条工作流各保存一份权重引用。Torch CUDA 能力项为 `saved_group_workers`。

```python
device = ti.interop.torch_cuda_device()
left, right = torch.cuda.Stream(device=device), torch.cuda.Stream(device=device)
x = torch.full((64,), 3.0, device=device, requires_grad=True)
weight = torch.full_like(x, 2.0)


def term(image, w):
    with ti.interop.torch_cuda_saved_values():
        return (image * w).sum()


with ti.interop.torch_cuda_saved_group(protect=True) as group:
    image = x.square()
    with ti.interop.torch_cuda_workers(saves=group) as workers:
        a = workers.apply(left, term, image, weight)
        b = workers.apply(right, term, image, weight)
    loss = a + 2 * b

assert group.saved_count == 3 and group.snapshot_bytes == 0
with group.consume():
    (grad,) = torch.autograd.grad(loss, x)
assert grad.eq(36).all()
```

- 在收集线程、设备和流上传入当前唯一活跃的 `torch_cuda_saved_group(protect=True)`。只允许通过该工作流组进入相应的流。即使已经部分汇合，也要先退出整个工作流组，再在收集流上用 `consume()` 包住每次反向。所用自动微分算子须把反向工作交回收集流。
- `apply` 负责前向依赖和分配器登记。使用 `on` 时自行管理存储寿命。另有外部读取时须声明并保护到末读。第三方保存钩子可能绕过收集。
- 要显式复制工作流保存的权重，可在前向开始前给外层保存组传入 `snapshot=(weight,)`。前向后在调用流上替换保存值需要给原工作流的反向另加依赖，因此 `snapshot_saved` 命中工作流保存值时整批拒绝。只命中调用流保存值时仍可按需复制。工作区单独持有的别名请用 `fixed_reads` 声明并保持到反向读完。即使自定义算子只保存 CPU 标记，声明时也会检查实际前向流。
- 运行 `python benchmarks/torch_cuda_warp_workspace.py --worker-saves`。没有模块内钩子时比较分开收集与合并收集（`split`、`joined`），有内层钩子时比较逐模块导出记录与直接合并（`manual`、`nested`）。

#### 模块在反向中使用独立包装的保存值

模块可能经 DLPack 重新导入只读输入，再保存其中一段供反向使用。新包装和原始输入的 Torch 版本计数可能相互独立。声明原输入并启用保存钩子后，下例中的调用方无需知道模块的选行规则，就能提前复用空闲行。

```python
@ti.kernel
def clear_gain(row: ti.types.ndarray(ti.f32, 1)):
    for i in row:
        row[i] = 0.0


def module(x, gains):
    gain = torch.from_dlpack(gains[1])
    return (gain * x).sum()


x = torch.ones(32, device="cuda", requires_grad=True)
gains = torch.full((2, 32), 3.0, device="cuda")
worker = torch.cuda.Stream()
with ti.interop.torch_cuda_pipeline() as pipe:
    with torch.cuda.stream(worker), pipe.access(reads=(x, gains)):
        with ti.interop.torch_cuda_saved_group(protect=True) as saves:
            loss = module(x, gains)
    for row in gains.unbind():
        if pipe.write_status(row) != "protected":
            pipe.launch_batch([(clear_gain, (row,))])
    with torch.cuda.stream(worker), saves.consume(pipeline=pipe):
        (grad,) = torch.autograd.grad(loss, x)
        pipe.publish(grad)
torch.testing.assert_close(grad, torch.full_like(x, 3))
assert gains[0].eq(0).all() and gains[1].eq(3).all()
```

- 前向使用 `torch_cuda_access(reads=...)`、`pipe.access(reads=...)` 或 `workers.apply`，并通过 `torch_cuda_saved_values` 或启用保护的保存组收集实际保存值。访问阶段也可消费待执行读取。读取结束后，保存的子视图仍受保护。工作流内部的保存组须在对应前向流上收集和消费。
- 钩子借用 CUDA 保存值时，会一并跟踪当前线程访问作用域内与之重叠的已声明输入。每次解包都检查版本，包括保留图的多次反向。额外引用已分离梯度，随该保存值释放。显式钩子快照解除这项依赖。相交输入若没有版本计数，须选择快照或使用带版本的来源。
- 经过检查的写入按实际保存范围排除冲突，步幅空隙也计入。Torch 原位操作可能递增与不相交视图共享的版本计数。复用不相交的行时使用经过检查的 Forge 写入。`write_status` 只用于选择候选，提交时仍须检查冲突并处理流依赖。
- 保持输入绑定稳定。版本检查不能发现另一独立指针的写入，也不会保护未声明的访问、其他线程的工作和工作区另存的引用。反向另有工作区读取时仍须显式声明。

运行 `python benchmarks/torch_cuda_saved_aliases.py`，分别选择 `--stride 1` 和 `--stride 2`，再加 `--reverse` 交换起始顺序。基准核对梯度、状态和反向前仍受保护的行数。

#### 声明反向工作区另存的输入

有些自定义算子通过 Torch 保存中间量，另外在工作区保留输入的视图。中间量的钩子快照无法替换该视图。如果每个依赖工作区的反向都持有本次调用的非空 CUDA 保存值，可以在收集组中用 `group.workspace(*inputs)` 声明额外只读输入。算子和工作区中相关引用**全部使用返回的张量**。下例用两次平方表示共享输入的两次调用，一份可求导副本即可供两次使用。

```python
with torch.cuda.stream(stream):
    x = torch.full((32,), 2.0, device="cuda", requires_grad=True)
    with ti.interop.torch_cuda_saved_group(protect=True, snapshot=(x[8:16],)) as group:
        with group.workspace(x) as (operand,):
            loss = (operand.square() + operand.square()).sum()
    assert group.workspace_snapshot_bytes == x.nbytes
    assert group.snapshot_bytes == 0
    with ti.interop.torch_cuda_access(writes=(x.detach(),)):
        x.detach().fill_(9)
    for keep in (True, False):
        with group.consume():
            (dx,) = torch.autograd.grad(loss, x, retain_graph=keep)
        torch.testing.assert_close(dx, torch.full_like(x, 8))
```

- 在收集线程和流上启用梯度记录，传入已就绪、有版本计数的稠密 strided Torch CUDA 张量。声明本身不安排流依赖。前向仍须排序，例如放在流水线的读取阶段中。保持实际使用的绑定和值稳定，直至最后读取。
- 没有命中选择范围时原样借用。调用前只应用声明时已生效的**组级**快照选择。相交判定包含步幅间隙。同一个张量对象在一次声明中最多克隆一次。不同视图可能分别克隆，步幅也可能变化。仅在算子允许时选择复制。声明时各活动组的 `workspace_snapshot_bytes` 单独累计工作区快照逻辑字节，钩子复制仍计入 `snapshot_bytes`。不要累加嵌套组的计数。稍后的快照选择不能替换已形成的工作区别名。
- 声明块内收集的每个存活非空 CUDA 保存值都保持这些读取的保护。每次反向用 `consume()` 把它们加入交接，保护持续到排入返回依赖。保留图或其他存活保存值可能延长保护。丢弃图会释放相应保存值。前向出错仍可能留下存活的保存值，反向出错也不保证全部释放。若异常回溯仍引用 Torch 输出，计算图和保护可能继续存活。需要丢弃图时可以只保存错误文本。已提交操作不会回滚。
- 正常退出时若没有存活的非空 CUDA 保存值会报错。这项检查不能证明每个算子的保存期都满足要求。缩小声明范围，无关分支的保存值无法代替本算子的寿命保证。工作晚于图结束或缺少合适保存值时，单独为读取保留存储到实际最后使用。独立写入、隐藏队列和工作区回收仍归外部管理。反向只用实际保存值的算子继续直接用保存钩子。

能力项为 `saved_group_workspace`。运行 `python benchmarks/torch_cuda_workspace.py` 比较另存变换矩阵的自定义反向、普通 Torch 实现和固定事件。

### 比较训练缓冲区的归属

若输入已经在 Torch 中，请直接用 `from_dlpack` 借用。若由 Forge 每步重新生成输入和标签，可以先分配两块 `ti.ndarray`，把原数组绑定给 Graph，再用 `torch_cuda_view` 把同一分配交给 Torch。两种做法都要安排流依赖并保护反向所需的值。

用 `python benchmarks/torch_cuda_graph_training.py --compare-owners` 在同一组 Graph 和同一条消费流上交替测试两种做法。基准会逐步核对梯度与更新后的参数，输出绑定资格、阻碍快速路径的原因及每对耗时之差的中位数（Forge 自有减 Torch 自有）。负值表示本次测试中 Forge 自有路径较快。绑定能否复用预先展开的参数与是否共享存储是两个独立条件。计时不含初次分配和绑定，也不含迁移已有数据的代价。原生导出不受支持时，对照会明确报错。

### 重复提交同一组 CUDA 导入

对布局固定的紧凑 CUDA 张量，先用 `ti.interop.from_dlpack(tensor, copy=False)` 导入一次，把返回的视图传给 `graph.bind`。普通 JIT Graph 的其他参数也满足条件时，`bound.fast_path_qualified` 为真。重复调用 `graph.submit(bound)` 可以复用参数描述，每次仍检查导入是否关闭、实际存储代次以及与反向保存值重叠的写入。它不会建立后续 Torch 写入与 Graph 之间的流依赖，也不授予 CUDA 图捕获或 `bind_batch` 资格。

- 在原分配上改值时，安排好流依赖后可直接提交。换了存储就重新导入并调用 `bound.update(dst=new_view)`。这里的 `dst` 是图参数名。即使新旧地址相同，关闭旧视图后也不能再提交旧绑定。已经提交的工作由运行时持有到完成。
- 只用一次时可直接给 `submit` 传字典。原始参数缓存不会为下一次提交保留这个直接导入的 CUDA 视图。重复传相同字典仍会逐次验证和准备参数。
- 用 `python benchmarks/torch_cuda_graph_training.py --compare-bindings` 固定同一对导入、Graph 和消费流，轮换提交预先建好的字典和绑定。负的配对差值表示本次测试中绑定较快。计时包括整组训练完成和一次诊断读取，排除初次导入、字典创建和绑定发布。

### 生产者换了存储，消费者仍需原数据

直接导入普通的紧凑 Torch CUDA 张量后，同一份导入视图可以交给 Forge 和 Torch。沿用前面的 `add` 和 `stream`。这里生产者用 `set_` 换到下一块分配，消费者通过 `dst` 读取刚写完的那一块，无需另存张量与导入之间的对应表。

```python
with torch.cuda.stream(stream):
    producer = torch.empty(8, device="cuda")
    x = torch.arange(8, device="cuda", dtype=torch.float32)
    with ti.interop.from_dlpack(x) as src, ti.interop.from_dlpack(producer) as dst:
        add(src, dst, 2.0)
        producer.set_(torch.zeros_like(producer))
        with ti.interop.torch_cuda_access(dst) as (original,):
            w = torch.ones_like(original, requires_grad=True)
            with ti.interop.torch_cuda_saved_values() as saves:
                loss = (original * w).sum()
    with saves.consume():
        (grad,) = torch.autograd.grad(loss, w)
    torch.testing.assert_close(grad, x + 2)
    torch.testing.assert_close(producer, torch.zeros_like(producer))
```

- `torch_cuda_view(dst)` 返回共享原存储、偏移和 Torch 版本计数器的独立张量元数据。它不安排流依赖。也可把导入直接交给 `torch_cuda_access`、流水线的 `access` 和 `apply`、`snapshot` 或 `consume(reads=...)`。只传 Torch 张量时，访问作用域仍返回 `None`。其他 DLPack 生产者不自动获得 Torch 别名。可查询 `capabilities()["providers"]["torch_cuda"]["torch_dlpack_alias"]`。
- 换存储应在前向保存之前或最后一次反向之后。即使是相邻切片，`set_` 也可能递增共享版本计数器，使反向拒绝执行。确需提前修改时，在前向显式请求快照。借用期间禁止调整底层存储容量。直接导入检测到地址或容量变化会关闭并拒绝使用，无法保护并发调整或已经发出的设备工作。
- 关闭导入后不能再用它提交或取得新别名。已交出的 Torch 张量及反向保存值仍可持有原分配。若需要在组末确认释放所有 Graph 租约，保留该组的每张票据，在已排序的消费流完成后逐一查询 `done()`。最后一张票据只反映它自己的提交。反向仍在使用的数据须继续保护。

用 `python benchmarks/torch_cuda_import_turnover.py` 比较每块存储用 1、4、32 步的整组成本。计时包括分配、导入、发布或更新、消费、反向、关闭及组末完成检查。`manual` 在 Graph 绑定之外另存一个 `detach()` 别名，`raw` 和 `bound` 直接使用导入，分别提交字典和绑定。只要一个普通内核时，也可比较 `batch`，它直接借用张量，跳过导入和 Graph 发布。

### 何时可以让 Graph 再次写入

沿用上面的 `add` 和 `stream`。第一张票据完成后，Torch 可以读输出。前向保存了该输出，改参数或等待票据都不能让下一次写入变得安全。若把第二次提交移到 `consume()` 前，Forge 会在执行前报错。退出 `consume()` 时，Forge 默认流已排入对消费流的等待。如果还有其他计算图或保留的反向需要该值，写入仍会被拒绝。

```python
builder = ti.graph.GraphBuilder()
builder.dispatch(
    add,
    ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "src", ti.f32, ndim=1),
    ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "dst", ti.f32, ndim=1),
    ti.graph.Arg(ti.graph.ArgKind.SCALAR, "bias", ti.f32),
)
graph = builder.compile()
src, dst = ti.ndarray(ti.f32, 8), ti.ndarray(ti.f32, 8)
src.fill(1)
bound = graph.bind({"src": src, "dst": dst, "bias": 1.0})
graph.submit(bound).wait()
with torch.cuda.stream(stream):
    with ti.interop.torch_cuda_access(dst) as (target,):
        u = torch.ones_like(target, requires_grad=True)
        with ti.interop.torch_cuda_saved_values() as saves:
            loss = (u * target).sum()
    bound.update(bias=6.0)
    with saves.consume():
        (du,) = torch.autograd.grad(loss, u)
graph.submit(bound).wait()
torch.testing.assert_close(du, torch.full_like(du, 2.0))
torch.testing.assert_close(target, torch.full_like(target, 7.0))
```

Python JIT Graph 在每次 `run`（包括跟踪）、`submit` 和 `submit_batch` 时按当前数组绑定检查写入。双帧批次先检查两帧。可证明只读的参数和地址区间不相交的输出可继续使用。DLPack 导入及原生切片按实际可达字节区间检查，未知效果或同一参数包中的读写可能保守拒绝。检查不会增加快照或主动等待。示例中的 `wait()` 显式等待当次执行，不包含未来的反向读取。

流水线内请只用声明过的阶段，退出流水线后再直接提交 Graph。此保护不涵盖加载的 AOT 图、独立的原始指针写入或 CUDA Graph 捕获。

### 让 Torch 消费 Forge 的结果

沿用上面的张量和流，导入受管视图后可重复使用。在作用域内把外部工作提交到当前 Torch 流。下例中 `out` 的两个切片共享同一分配。退出后，Forge 可以立即提交下一个普通内核，设备会等待外部更新完成。异常前已提交的更新也受保护。

```python
with torch.cuda.stream(stream):
    shared = ti.interop.from_dlpack(out)
    source = ti.interop.from_dlpack(x)
    add(source, shared, 3.0)
    with ti.interop.torch_cuda_access(out):
        out[16:].copy_(out[:16].softmax(dim=0))
    add(shared, source, 1.0)
    # 在 Torch 再次使用 x 前，先接收 Forge 的完成依赖。
    with ti.interop.torch_cuda_access(x):
        consumed = x.sum()
    shared.close()
    source.close()
```

交接覆盖这两条流。其他生产者或消费者的完成依赖需自行接入。作用域会等待该流中排在交接前的全部工作，包括穿插的无关命令。最后一次使用后关闭受管视图。运行 `benchmarks/torch_cuda_batch.py` 可在相同完成边界下对照 eager、受管视图及批量借用。

### 在外部写入前声明读写范围

外部算子用已有缓冲区作为输出时，可在即时交接中使用 `reads` 和 `writes`。例如，独立的 DLPack 别名可以共享显存，却不共享 Torch 版本计数。声明输出后，Forge 按字节范围检查它与反向保存值和延迟读取的冲突，在进入算子前拒绝整次冲突访问。

让实际执行算子的流成为当前流。以下输入已在 Forge 默认流上就绪，退出时结果交回该流。

```python
src = ti.ndarray(ti.f32, 128)
dst = ti.ndarray(ti.f32, 128)
src.fill(3)
worker = torch.cuda.Stream()
with torch.cuda.stream(worker), ti.interop.torch_cuda_access(reads=(src,), writes=(dst,)) as (x, y):
    torch.square(x, out=y)
result = ti.interop.torch_cuda_view(dst)
torch.testing.assert_close(result, torch.full_like(result, 9))
```

如果模块把工作转交另一条流，模块必须提供最后使用的依赖。下例用两次额外的流等待保证工作流收到输入，同时让交接流在退出前接回已提交的工作。即使中途抛错，也必须接回。已发生的写入不会撤销。

```python
bridge = torch.cuda.Stream()
with torch.cuda.stream(bridge), ti.interop.torch_cuda_access(reads=(src,), writes=(dst,)) as (x, y):
    worker.wait_stream(bridge)
    try:
        with torch.cuda.stream(worker):
            torch.add(x, 1, out=y)
    finally:
        bridge.wait_stream(worker)
torch.testing.assert_close(result, torch.full_like(result, 4))
```

- 读写列表使用元组或列表，不与位置参数混用。原地操作只列在 `writes`。有 Forge 数组、Torch 导入或延迟读取时，依次返回读取和写入张量。只传 Torch 张量仍返回 `None`，直接使用原张量。旧的位置参数方式适合已自行保证读写安全的直接借用。
- 范围检查延续到返回依赖排入流为止。受检查的重入 CUDA 内核和 JIT Graph 不能提前读写输出，也不能覆盖输入。步幅空隙按外包范围保守处理。不要调整大小、换绑或通过未声明的别名写入。前向中保存给反向的值仍需单独保护。
- 声明不探测隐藏队列，不推断实际写入。其他生产者须先交回就绪依赖。未接回的异步工作、裸指针和未声明的 Torch 写入仍由调用方负责。流水线内使用 `pipe.access`。需要独立复用时分开提交，能一起交回时可共用一次交接。

运行 `python benchmarks/torch_cuda_pipeline.py --reverse-pairs`。其中 `declared` 让两个输出共用一次声明，`separate` 分别交回，`relay` 通过额外工作流执行并显式接回。

### 在最后一次使用后交回多条 CUDA 流

如果算子可以直接使用当前流，沿用单流写法即可。模块需要多条流时，在交接范围内用 `torch_cuda_workers()` 接回独立的工作。沿用上面的数组和流，两个算子分别写入输出的两半。

```python
other = torch.cuda.Stream()
with torch.cuda.stream(bridge), ti.interop.torch_cuda_access(reads=(src,), writes=(dst,)) as (x, y):
    with ti.interop.torch_cuda_workers() as workers:
        with workers.on(worker):
            torch.add(x[:64], 2, out=y[:64])
        with workers.on(other):
            torch.add(x[64:], 3, out=y[64:])
torch.testing.assert_close(result[:64], torch.full_like(result[:64], 5))
torch.testing.assert_close(result[64:], torch.full_like(result[64:], 6))
```

进入 `workers.on(stream)` 时，该流等待调用流先前的工作并成为当前流。退出时即使抛出异常，也记录已提交工作的完成事件。将无关任务放在该块之后，避免调用方额外等待。退出整个组时，调用流只等待每条工作流最后一次登记的事件。已经写入的内容不会撤销。

- 在进入组的线程和流上逐段提交。同一流上的多次使用按流顺序执行。不同流之间没有自动依赖，互相依赖的操作可以放在同一条流上。调用流在组退出后才能使用汇总结果。
- `on` 只管理流顺序。先让输入和预分配输出就绪，在外层声明读写并保留存储。先退出组，再退出 `torch_cuda_access`、`pipe.access` 或 `saves.consume`。未声明的队列仍须由模块交回完成依赖。反向仍在对应前向流上进行，单独保护保存值。仅支持同设备，不能用于 CUDA Graph 捕获。
- 对已满足布局要求的批次，可直接向 `launch_torch_batch` 传参。允许批内整理时可用 `pack_inputs=True`。手动调用 `.contiguous()` 时须确认输入只读、已就绪且允许复制。若返回新张量，按新张量的 `nbytes` 计入数据整理开销。对输出或原地参数这样处理会把写入留在临时缓冲区。

用上面的 `--reverse-pairs` 命令比较 `workers` 与 `manual_fan`。两者都用两条流独立计算、按最后使用事件交回并等待同一完成点。前者负责异常交回，后者用手写的 `finally` 交回。短任务可能受额外的流切换和检查开销影响。

### 交回独立工作流新分配的 Torch 结果

能力项 `worker_apply` 可用时，用 `workers.apply(stream, operation, *inputs)` 传入已就绪的 Torch 张量。下面在工作流上计算损失和导数，退出组后在调用流使用两项结果。临时目标无需手工保活。

```python
worker = torch.cuda.Stream()
with torch.cuda.stream(torch.cuda.default_stream()):
    image = torch.full((32, 2), 3.0, device="cuda")[:, 0]

    def objective(x, target):
        y = x.detach().requires_grad_()
        loss = (y - target).square().sum()
        (grad,) = torch.autograd.grad(loss, y)
        return loss.detach(), grad

    with ti.interop.torch_cuda_workers() as workers:
        loss, grad = workers.apply(worker, objective, image, torch.ones_like(image))
    assert loss.item() == 128
    torch.testing.assert_close(grad, torch.full_like(image, 4))
```

- 使用同一设备上由 Torch 分配器管理的步幅型 CUDA 张量或下文的 Forge 数组。只读传入的输入，默认在工作流上返回新分配的单个张量或非空张量元组。交接不额外整理或克隆数据。接口拒绝不可调整大小的 Torch 张量及已知输入的别名。能调整大小本身无法证明所有权和新分配。外部存储、其他预分配输出或别名可用 `on` 加外层访问声明，并保留所有者。
- 等待事件只能约束执行顺序，分配器仍需知道另一条流何时读完。`apply` 为 Torch 输入登记工作流，为结果登记调用流，均使用 `record_stream`。在交接前持续保留张量，对经过检查的访问保留输入读和待完成的输出写。算子抛错时也会接回已提交的工作，输入保护持续到退出组。
- 保持存储绑定不变。退出组或如下文所示显式接回后，才可在进入组的流上使用结果。其他流、隐藏访问、后续晚读及单独反向所需的保存值仍须另行交接与保护。无法拦截直接的 Torch 写入。

运行 `python benchmarks/torch_cuda_worker_results.py`，再加 `--reverse` 重跑，比较两份梯度反馈给 Forge 时的单流、固定事件、`on` 和 `apply`。

#### 工作流返回反向保存的图像

能力项 `worker_saved_outputs` 可用时，即使前向已为反向保存图像，同一次 `apply` 仍能返回原图和损失，无需额外分配图像或打包。接回损失时，同次调用的图像也可读取。

```python
x = torch.zeros(32, device="cuda", requires_grad=True)
worker = torch.cuda.Stream()


def render(t):
    image = t.sigmoid()
    return image, image.square().sum()


with ti.interop.torch_cuda_saved_group(protect=True) as group:
    with ti.interop.torch_cuda_workers(saves=group) as workers:
        image, score = workers.apply(worker, render, x)
        workers.join(score)
        observed = image.detach().mean()

with group.consume():
    (dx,) = torch.autograd.grad(score, x)
ti.interop.torch_cuda_zero(image.detach())
assert observed.item() == 0.5 and dx.eq(0.25).all()
```

- 显式接回或退出工作流组前，受检查的读写均不能访问结果。`join_reads(x)` 只交回输入。接回后，反向保存的范围仍拒绝受检查写入，直到最后使用完成。保留计算图会延长保护。即使写入的字节不重叠，Torch 写入仍可能改变保存视图共享的版本计数。
- 只接纳此次操作中产生的保存记录，包括嵌套模块和工作区固定读取。每一份重叠保留都须仍属本次前向，且与结果共享同一份 Torch 存储。早先的保存、独立读凭据或另外导入的 DLPack 别名都不能充当该证明。新分配结果、预分配 `out=` 目标和显式复制的检查保持不变。
- 返回前接回嵌套工作流，保持别名绑定稳定。其他消费流仍需独立交接，复用前须完成外部末读。接回失败时仍会保护待交付结果。提交失败后先退出工作流组再恢复。

即使工作流已接回，多个流共享叶节点时，Torch 仍可能增加依赖。Forge 保留原计算图。分支分别分离并创建新叶节点会改变梯度累积位置，仅在调用方独立求导并明确合并各分支梯度时考虑。设备等待次数减少不能单独证明整步变快。

运行 `python benchmarks/torch_cuda_worker_publication.py` 可比较 `apply`、在 `on` 内手工登记和显式克隆图像的整步代价。

### 在工作流上读取 Forge 数组

当 `torch_cuda` 提供方的 `worker_forge_inputs` 为真时，可将能导出且不带 Forge 梯度的稠密 CUDA `ti.ndarray` 直接传给 `apply`。算子收到共享同一存储的 Torch 张量，只允许读取。即使已有 `torch_cuda_view`，这里也要传数组本身。单独的包装张量无法证明谁负责释放存储，接口也不会隐式转成 Torch 自有存储。

```python
@ti.kernel
def fill_worker_input(x: ti.types.ndarray(ti.f32, 1), value: ti.f32):
    for i in x:
        x[i] = value


slot = ti.ndarray(ti.f32, 32)
fill_worker_input(slot, 3.0)
owner, worker = torch.cuda.Stream(), torch.cuda.Stream()
with torch.cuda.stream(owner):
    with ti.interop.torch_cuda_workers() as group:
        squared = group.apply(worker, torch.square, slot)
        matched = group.join_reads(slot)
        assert matched == 1
        with torch.cuda.stream(torch.cuda.default_stream()):
            fill_worker_input(slot, 7.0)
        group.join(squared)
    torch.testing.assert_close(squared, torch.full_like(squared, 9))
```

工作流等候调用流和 Forge 默认流上此前的工作。接回读取、接回结果或退出组时，组将相应读取排在两条流的后续工作之前，并保留分配直到完成交接。流重合时复用已有顺序。即使同一工作流稍后还提交了纯 Torch 调用，Forge 也可单独接回前面的数组读取。正常交接使用设备事件。接回失败时保留借用，可重试。记录事件失败或退出组时最终交接失败，可能需要主机等待，再抛出异常。

即使算子内部切片，也按整个数组声明读取。需要更细粒度时可在流水线显式声明视图。`join_reads` 只解除命中的组内读取。复用时仍要使用受检写入。另做反向时在工作流上用 `torch_cuda_saved_group(protect=True)` 保护保存值。互不重叠的 Torch 视图也可能共用版本计数，对一处原地修改可能使另一处的后续反向失败。

运行 `python benchmarks/torch_cuda_worker_results.py --native`，再加 `--reverse` 重跑，对照长期持有别名和每步显式克隆的成本。峰值只统计 Torch 分配器。

### 工作流直接写入预分配的 Forge 数组

有 `worker_forge_out` 能力时，可将一个能导出且不带 Forge 梯度的稠密 CUDA 数组作为 `out=` 传入。目标须与输入分离，类型和形状须与算子要求一致。工作流上的算子收到关键字参数 `out`，其值是目标的 Torch 视图。算子须填满并返回这个张量本身。交接不增加布局整理、中转缓冲或复制。

```python
@ti.kernel
def integrate_force(force: ti.types.ndarray(ti.f32, 1), speed: ti.types.ndarray(ti.f32, 1)):
    for i in speed:
        speed[i] += 0.5 * force[i]


force = ti.ndarray(ti.f32, 128)
owner, worker = torch.cuda.Stream(), torch.cuda.Stream()
with torch.cuda.stream(owner):
    a = torch.full((128,), 2.0, device="cuda")
    b = torch.full_like(a, 4)
    speed = torch.zeros_like(a)
    with ti.interop.torch_cuda_workers() as group:
        written = group.apply(worker, torch.add, a, b, out=force)
        count = group.join_reads(a)
        assert count == 1
        a.zero_()
        group.join(written)
        ti.interop.launch_torch_batch([(integrate_force, (force, speed))])
    torch.testing.assert_close(speed, torch.full_like(speed, 3))
```

- 提交前检查并保留整个目标的写权限。输入重叠、待消费的读取或受保护的保存值都会阻止写入。提交前被拒时，有效的排队输入仍可用。工作流承接调用流和 Forge 默认流此前的工作，接回时向两条流交回依赖。
- `join_reads` 只解除输入读取。要发布写入，须用**这次返回的张量本身**调用 `join`，或正常退出组。缓存的视图和同一数组上次的结果都不能选择这次调用。再次传给工作流时使用原数组。返回的视图共享存储，随后覆盖也会改变它看到的值。若接下来在非默认流用 Torch 读取，须在丢弃最后一个引用前用 `torch_cuda_access(reads=(written,))` 或流水线包住这次读取，另行交回依赖。Torch 分配器无法管理原生分配的释放。
- 选择支持 `out=` 且无须记录自动微分的操作。保持绑定和布局不变。算子抛错或返回值不合格时，先退出组，再重新初始化目标。部分写入不会自动回滚。直接 Torch 写和在其他流隐藏提交的工作仍须调用者管理。
- 下一步可直接借用 Torch 存储时，可沿用新分配结果的路径。原地计算或向 Torch 视图写入时，可在流水线阶段显式声明写入。

有 `worker_forge_out_tuple` 能力时，一个算子可以写入由不同 Forge 数组组成的非空元组。例如，稳定排序同时生成不同类型的数值和索引。用**本次任一返回张量**接回，即可一起发布**这次调用的全部输出**。向下一批 Forge 内核传原数组。

```python
def stable_order(x, *, out):
    return torch.sort(x, stable=True, out=out)


keys = ti.ndarray(ti.f32, 4)
indices = ti.ndarray(ti.i64, 4)
owner, side = torch.cuda.Stream(), torch.cuda.Stream()
with torch.cuda.stream(owner):
    x = torch.tensor([4., 1., 1., 3.], device="cuda")
    with ti.interop.torch_cuda_workers() as group:
        pair = group.apply(side, stable_order, x, out=(keys, indices))
        group.join(pair.indices)
    with ti.interop.torch_cuda_access(reads=(keys, indices)) as (a, b):
        assert a.tolist() == [1., 1., 3., 4.]
        assert b.tolist() == [1, 2, 3, 0]
```

算子须按原顺序返回由所收张量组成的元组，支持 Torch 返回的具名元组。所有目标通过检查后才消耗排队的读取。开始执行后如果中途失败，应把所有目标都当作可能已被改写。单独接回读取不会发布任何目标。若各输出需要独立完成，应分开调用。示例中的 `tolist()` 只在校验时等待主机可读。

运行 `python benchmarks/torch_cuda_worker_sort.py`，再加 `--reverse` 重跑，比较稳定排序和逆置换。复制对照把两个结果都搬入 Forge 存储，搬移字节只统计接口交接。排序本身仍可分配工作区。能在提交流上完成排序时，可先试直接借用新结果。需要独立调度时再使用工作流。预分配目标能省去把结果复制到已有槽的步骤，仍需登记访问并处理流依赖。

运行 `python benchmarks/torch_cuda_worker_results.py --out`，再加 `--reverse` 重跑。各路径均按同一解析公式计算梯度。复制对照把两份梯度写回原生槽。Torch 分配器峰值不含这两个槽。可加 `--native` 使用 Forge 输入，或加 `--tail-cycles 16000000 --trace-ready` 测量延迟诊断。

### 在工作流完成诊断前使用梯度

查询 `worker_join` 后，可以在进入组的流上按下一阶段所需的张量接回结果。
下例中同一次调用返回损失和梯度，稍后的诊断也在这条工作流上执行。

```python
worker = torch.cuda.Stream()
image = torch.full((32, 2), 3.0, device="cuda")[:, 0]
target = torch.ones_like(image)


def evaluate(x, ref):
    residual = x - ref
    return residual.square().mean(), 2 * residual / x.numel()


with ti.interop.torch_cuda_workers() as workers:
    loss, grad = workers.apply(worker, evaluate, image, target)
    metric = workers.apply(worker, torch.sum, image)
    workers.join(grad)
    correction = grad * loss
    # 诊断仍在读取 image。
torch.testing.assert_close(correction, torch.full_like(image, 0.5))
assert metric.item() == 96
```

- 向 `workers.join(*results)` 传入本组尚未接回的一个或多个原始结果张量。
  选择任一成员就会接回对应 `apply` 的全部结果。同次请求内可重复传入。
  视图、分离后的新包装、其他组的结果和已经接回的结果都会被拒绝。整批校验通过后才排入等待。
- 进入组的流只需等待各工作流中所选调用的最后一次提交，已经接回的依赖会跳过。
  等待在 GPU 流上排队，不阻塞主机。此后可以将结果交给新的 `apply`。
  继续使用受检写入。未选中的调用即使更早提交也保留保护，反向保存值也有独立的保护。
  剩余调用、失败提交及 `on` 区段由退出组时统一接回。
- 如果同时需要所有结果，直接退出组即可。运行
  `python benchmarks/torch_cuda_worker_results.py --tail-cycles 0`
  比较手写事件、整组、拆成两组和按需接回。正数表示在诊断前注入的延迟周期。
  加上 `--trace-ready` 可额外运行一次，分别用 CUDA 事件测量到更新完成和两项任务都完成的时间。
  每步都计入更新与诊断，提前得到梯度不保证整步提速。

### 在主机直接领取工作流统计量

查询 `ti.interop.capabilities()["providers"]["torch_cuda"]` 中的 `worker_readback`。独立运算只向主机交付结果时，可用 `group.readback`。工作组把生产事件直接交给回读流，省去先向进入流交回设备结果的步骤。

```python
def statistics(x):
    return x.sum(), x.amax()


def host_decisions():
    producer, reader = torch.cuda.Stream(), torch.cuda.Stream()
    with ti.interop.torch_cuda_workers() as group:
        requests = []
        for i in range(4):
            samples = torch.full((64,), i, device="cuda", dtype=torch.int64)
            requests.append(
                group.readback(producer, statistics, samples, reader=reader, as_values=True)
            )
        return [ticket.wait() for ticket in reversed(requests)]


assert host_decisions() == [(192, 3), (128, 2), (64, 1), (0, 0)]
```

- 输入遵循 `group.apply` 的约定。运算返回一个由 Torch 新分配的张量，或由这类张量组成的非空扁平元组。各项须为脱离梯度的紧凑非空 CUDA 张量，同为 i32、i64、f32 或 f64。拒绝输入别名及独立外部包装。不得在其他位置保留设备结果或提交未声明的工作。还需要设备结果时用 `apply` 和 `join`。
- 默认由生产流复制，也可通过 `reader` 指定同设备的回读流。票据沿用 `torch_cuda_readback` 的 `pack`、`as_values`、`copy_count`、`packed_bytes` 和 `host_bytes` 约定。回读始终复制。即使工作组已经退出，也要控制在途请求及保留结果的数量。
- 在工作组所在线程的两次提交之间，成功的 `wait()` 解除本次和同一生产流上更早成功提交的回读输入保护。其他回读流可能仍在复制，使用哪张票据就等待哪张。`done()` 仅查询完成情况。其他工作流、未交回的设备结果和反向保存值各有自己的保护。
- 如需提早复用，`group.join_reads(buffer)` 让生产方完成对输入的最后访问并交回依赖。独立回读流只需要新结果。丢弃票据时，能力项 `worker_retire_readbacks` 对应的 `group.retire_readbacks()` 可在进入流上查询生产事件，返回本次解除保护的调用数，不插入等待。进入流自己生产时可能用复制事件作为完成标记。计数不代表物理回收。提交失败后先退出工作组，再通过受检查的访问重试。

运行 `python benchmarks/torch_cuda_worker_readback.py`，分别加上或去掉 `--native`、`--tail-cycles 16000000` 和 `--reverse`。将直接回读与固定事件、进入流提交无关工作前后接回结果的两种顺序对照，同时比较主机决策和整步完成耗时。

### 在领取工作流结果之前复用输入

生产者知道要覆盖哪一行，读取哪些行则由另一个模块决定。查询 `worker_join_reads`
后，生产者可以按输入接回这些读取，省去从行到结果张量的映射表。

```python
first, second = torch.cuda.Stream(), torch.cuda.Stream()
bank = torch.full((2, 32), 3.0, device="cuda")


def schedule(group, slots):
    left = group.apply(first, torch.square, slots[0, ::2])
    right = group.apply(second, torch.neg, slots[0, 1::2])
    metric = group.apply(first, torch.sum, slots[1])
    return left, right, metric


with ti.interop.torch_cuda_workers() as workers:
    results = schedule(workers, bank)
    matched = workers.join_reads(bank[0])
    with ti.interop.torch_cuda_access(writes=(bank[0],)):
        bank[0].zero_()
    workers.join(results[0], results[1])
    combined = results[0] + results[1]
assert matched == 2
torch.testing.assert_close(combined, torch.full_like(combined, 6))
assert results[2].item() == 96
```

- 在进入组的线程和流上调用 `workers.join_reads(*buffers)`，传入准备覆盖的缓冲区。
  按本组未交回的 `apply` 实际输入视图选择读者。跨步范围包含间隙。
  重复或相交的目标命中同一次调用只计一次。
- 返回值是命中的调用数，包含已被同一工作流上更晚的事件覆盖的调用。
  进入组的流排入等待后，命中调用的所有输入读取都会交回，包括它的其他输入。
  结果仍受保护，须用 `workers.join` 或退出组领取。读取无关输入的其他调用可继续执行。
  接回不添加布局整理、克隆或主机等待。
- 返回零也不能保证可写。交回后必须使用受检写入。其他组、待消费票据、工作区及反向保存值
  仍有独立的保护。若命中提交失败的调用，须先退出组。应声明全部共享读取，
  未声明的工作和 `on` 区段仍须通过外层交接。
- 已掌握输入与结果对应关系时，直接 `join` 可能更便宜。使用共享流水线时可以直接按声明的写入排序。
  运行 `python benchmarks/torch_cuda_worker_reads.py --rows 128` 比较这些选择。
  再用 `--rows 512` 和 `--reverse` 观察队列规模和次序的影响。

### 从发布到外部读取之间也要保护原值

生产者的票据完成时，排队等待的外部模块可能还没提交读取。若提交方无法保证这段时间内无人覆盖，可在发布后立即用 `defer_torch_cuda_read` 为每个未来读者登记一次读取。它保留原分配并阻止受检查的 Forge 写入。登记本身不提交流等待。下例等两帧到齐再共用一次交接。

```python
frames = [ti.ndarray(ti.f32, (32, 32)) for _ in range(2)]
pending = []
for i, frame in enumerate(frames):
    frame.fill(i + 2)
    pending.append(ti.interop.defer_torch_cuda_read(frame))

with torch.cuda.stream(stream), ti.interop.torch_cuda_access(*pending) as (a, b):
    diff = b.mean() - a.mean()

assert all(read.closed for read in pending)
for frame in frames:
    frame.fill(0)
torch.testing.assert_close(diff, torch.ones_like(diff))
```

- 默认接受同设备、连续、未变换的 CUDA 数据，包括合格的 Forge 数组和 Torch CUDA 的直接 DLPack 导入。Torch 输入须有版本计数器且不需要梯度。不会自动分离可求导变量或复制不合格的布局。已导入的原分配可以在生产者换绑后、导入关闭前登记。
- 同一提交线程可将登记交给 `torch_cuda_access`、`pipe.access(reads=(read,))`、`pipe.apply(op, read)` 或 `saves.consume(reads=(read,))`。在最后一种作用域内可用 `read.tensor` 传入晚到的上游梯度。仍须遵守原接口的就绪和流规则。在流水线内用流水线的阶段消费。能一起交回的读取可以合并，需要分别复用的缓冲区可分阶段处理。
- 进入阶段前校验失败会保留登记，可重试或调用 `read.close()` 取消。成功进入后，正常退出或抛错都会交回已提交的依赖并关闭登记。`closed` 表示这次登记结束，设备可能仍在执行。若 Torch 会保存原值供反向读取，仍须在前向使用 `torch_cuda_saved_values()` 并分别交接反向。
- 从登记到交回都应只读。Torch 直接写、独立指针和其他队列可能绕过检查。消费前发现版本变化会拒绝，包括共享版本计数的别名改动。可确定最后使用时刻时可直接借用。必须早写时请先显式复制到独立缓冲。

#### 在多个训练阶段共享连续目标

有 `deferred_read_packing` 能力时，可以在发布时显式选择 `pack=True`。隔列切片、稠密转置等不连续输入会直接生成一份连续快照。连续输入仍借用原存储，除非被 `snapshot` 选中。不连续输入同时被选中也只复制一次。布局整理的逻辑字节计入 `snapshot_bytes`。快照只反映发布时的值，原址更新后也要重新发布。严格借用使用默认值，要保留原步长可传 `allow_strided=True`。流水线内传 `pipeline=pipe`，不连续来源需要流水线允许非连续阶段。

有 `reads_across_stages` 能力时，一个只读范围可覆盖进入流上的多次使用。下例中第一次损失的反向仍需原模型，下一次计算使用改写后的模型。

```python
bank = torch.arange(32, device="cuda", dtype=torch.float32)
model = torch.ones(16, device="cuda", requires_grad=True)
pending = ti.interop.defer_torch_cuda_read(bank[::2], pack=True)
assert pending.snapshot_bytes == model.nbytes

with ti.interop.torch_cuda_access(reads=(pending,), across_stages=True) as (label,):
    with ti.interop.torch_cuda_saved_group(protect=True) as group:
        loss = (model.square() * label).sum()
    with ti.interop.torch_cuda_pipeline() as pipe:
        assert pipe.snapshot_saved([group], before_writing=(model,)) == model.nbytes
    with ti.interop.torch_cuda_access(writes=(model,)):
        model.detach().fill_(3)
    later = model.detach() * label

with group.consume():
    (grad,) = torch.autograd.grad(loss, model)
torch.testing.assert_close(grad, 2 * bank[::2])
torch.testing.assert_close(later, 3 * bank[::2])
```

- 仅支持在 `reads` 中传入待消费的读取登记。范围在进入、退出时与 Forge 交接，其他流需要另行汇合。操作之间进行的晚快照必须避开所有共享范围及其步长空隙，既检查待写区，也检查被选中保存值的完整范围。普通读取阶段、尚在收集前向的组、正在消费的反向仍会阻止晚快照。
- 使用受检查的写入。连续借用可能阻止原址复用，此时若也需要独立存储，可在发布时加 `snapshot=(source,)`。每次复制都是有排序和分配成本的读取阶段。若消费者需要分别交回，请使用独立登记。提交期间换绑会在消费前拒绝，可按当前绑定重试。进入范围后即使算子抛错也会关闭登记。退出后保存值仍有独立的寿命。
- 运行 `benchmarks/torch_cuda_shared_reads.py`，分别带上和省略 `--native`，比较逐步整理、共享整理和手工基线。目标何时更新由应用决定，每步都变时优先逐步准备。

#### 将排队读取直接交给工作流

有 `worker_deferred_reads` 能力时，可把尚未消费的读取登记直接传给 `group.apply`，算子收到解析后的 Torch 张量。下面的生产模块通过 DLPack 返回隔列切片，流水线验证视图范围后将登记绑定到原 Forge 存储。示例在默认流上运行。

```python
def selected_pixels(image):
    return torch.from_dlpack(image[1, ::2])


image = ti.ndarray(ti.f32, (2, 32))
view = ti.interop.torch_cuda_view(image)
view.fill_(3)
worker = torch.cuda.Stream()
with ti.interop.torch_cuda_pipeline(allow_strided=True) as producer:
    (queued,) = producer.defer_call(selected_pixels, image, rebind_aliases=True)

with ti.interop.torch_cuda_workers() as group:
    energy = group.apply(worker, torch.square, queued)
    assert queued.closed and queued.snapshot_bytes == 0
    assert group.join_reads(view[0]) == 0
    assert group.join_reads(view[1]) == 1
    with ti.interop.torch_cuda_access(writes=(image,)):
        view.fill_(7)
    group.join(energy)
torch.testing.assert_close(energy, torch.full_like(energy, 9))
```

- 登记保护排队期的原值，不携带生产者事件。先完成生产流水线的交接。其他 Torch 输入须在进入组的流上就绪。原生输入另承接 Forge 默认流的依赖。仍在同一流水线内共享数据时继续使用其阶段。
- 使用 Torch 自有存储，或直接登记 Forge 数组。经验证的子视图及新增读者会沿用原生交接。为来源不明的固定存储再加一层登记无法证明所有权。登记步幅视图时启用 `allow_strided=True`，保护范围包含间隙。不会自动整理或快照。显式 `snapshot_reads` 可把选中的值复制到 Torch 存储并返回字节数。原范围可能还有其他读者。
- 一次调用可重复传入同一登记，分开调用则要分别登记。提交前校验失败时，有效登记仍可用。算子一旦开始，即使抛错也会消费登记。`closed` 不表示设备已读完。工作组保持读取保护直到接回，失败调用则保持到退出组。另做反向所需的保存值仍须独立保护。

运行 `python benchmarks/torch_cuda_worker_reads.py --queued --rows 128`，再加 `--reverse` 重跑，计入发布和输入复用。对照中的 `bridge` 用一个外层访问作用域统一接回全部读取。

#### 最后由 Forge 批次读取

在 `launch_torch_batch` 或 `pipe.launch_batch` 中，可将登记直接传给能证明只读的数组参数。同一批内可用于多个参数和多条命令。原字节在整批交回前都受保护，后续命令抛错也会交回已提交的工作。要改写原值，请在消费结束后另起一批。未使用的登记应显式取消。

登记时可用 `allow_strided=True` 保留未变换的切片或广播视图，保护范围包含步幅空隙。由 Torch 流水线阶段读取非连续视图时，仍需在 `torch_cuda_pipeline` 设置 `allow_strided=True`。由 Forge 批次读取时须另行允许整理。下例复用前面的 `add` 内核，显式复制一次切片。

```python
storage = torch.arange(64, dtype=torch.float32, device="cuda")
selected = storage[1::2]
out = torch.empty_like(selected)
read = ti.interop.defer_torch_cuda_read(selected, allow_strided=True)
with ti.interop.torch_cuda_pipeline() as pipe:
    copied = pipe.launch_batch([(add, (read, out, 1.0))], pack_inputs=True)
assert read.closed and copied == selected.nbytes
torch.testing.assert_close(out, selected + 1)
```

严格批次会在提交前拒绝这种布局，保留登记供重试。使用连续输入可免整理。能力字段分别为 `strided_deferred_read` 和 `deferred_batch_read`。运行 `python benchmarks/torch_cuda_input_packing.py --queued` 对照双帧逆序消费，交替切换 Torch 和 Forge 读者。直接借用假定调用方能控制复用时间，手工路径需另存连续父缓冲区的登记，在逻辑视图用完后自行关闭。

运行 `python benchmarks/torch_cuda_pipeline.py --reverse-pairs --owner forge`，或将所有者改为 `torch`，对照单帧和成对交接、手工事件及显式复制。逆序模式在提交读取前就发布了两帧，诊断计数包含这种先后关系。

### 用 Torch 处理 Forge 自有数组

对现有的 CUDA `ti.ndarray`，可以直接在交接时借出一份 Torch 视图。仍由 Forge 管理原分配。下例复用前面的 `add` 和 `stream`。Torch 先写回右半区，再用另一个阶段产生新结果。最后一批仍传原生数组。

```python
a = ti.ndarray(ti.f32, 32)
b = ti.ndarray(ti.f32, 32)
with ti.interop.torch_cuda_access(a) as (t,):
    t.copy_(torch.arange(32, device=t.device, dtype=t.dtype))
add(a, b, 1.0)

with torch.cuda.stream(stream), ti.interop.torch_cuda_access(b) as (values,):
    left, right = values.chunk(2)
    torch.softmax(left, dim=0, out=right)
add(b, a, 2.0)

with ti.interop.torch_cuda_pipeline() as pipe:
    with torch.cuda.stream(stream):
        squared = pipe.apply(torch.square, a)
        with pipe.access(reads=(squared,), writes=(b,)) as (src, dst):
            dst.copy_(src)
    pipe.launch_batch([(add, (b, a, 1.0))])

view = ti.interop.torch_cuda_view(a)
x = torch.arange(1, 17, device=view.device, dtype=view.dtype)
expected = (torch.cat((x, x.softmax(0))) + 2).square() + 1
torch.testing.assert_close(view, expected)
```

- 如果传入至少一个原生数组，`torch_cuda_access` 按参数顺序返回所有对应的 Torch 张量，`pipe.access` 先返回读参数再返回写参数。即使只有一个结果，也要解包元组。只传 Torch 张量时，这两种作用域仍返回 `None`。`pipe.apply` 在调用只读算子前转换原生输入。
- 如果存储会替换，直接传本次的数组。首次使用时，Forge 在数组上保留一个私有 Torch 张量，后续交接复用它的存储与版本计数，分别返回独立的张量元数据。若反复使用同一分配，可提前调用 `ti.interop.torch_cuda_view(a)`，将返回的张量或连续切片传给交接接口。准备视图本身不安排流等待。只在 Forge 默认流上直接使用它，非默认流使用上述作用域。把现有张量传给操作时，不可隐式改写形状或更换存储。
- 视图引用创建时的分配。原数组销毁或调用 `ti.reset()` 后，原生数组失效，剩余 Torch 别名仍持有原存储。创建同形新数组不会重定向旧视图。最后一个别名和所有在途使用都结束后，设备才能复用该分配。请及时释放不再使用的别名，尤其是跨重置保存的切片。Torch 的 `record_stream` 无法代替 Forge 侧的保活，分阶段接口会保留借出的存储直至完成或排好返回依赖。
- 同一原生数组经本接口重复导出的张量共享 Torch 版本计数。通过任一视图进行 Torch 原位写入，都可能使反向保存值失效，即使只更新相邻切片。直接通过 Forge 内核写入仍会绕过版本检查。请保护保存值，必要时在保存前显式克隆。

支持同一 CUDA 主上下文中，使用流顺序分配的普通非空、无梯度稠密数组。标量类型为 `f16/f32/f64`、`i8/i16/i32/i64`、`u8`，向量和矩阵的分量维附在数组维之后。字段、结构体、Graph 专用池、主机读回存储、旧式缓存子分配和 Vulkan CiG 均不在导出范围内。`forge_ndarray_export` 表示原生扩展含导出入口，具体分配仍需运行时检查。不合格时拒绝，不会隐式复制。外部算子自己的工作区和结果分配另计。

### 在 Torch 阶段直接读写步幅视图

当 Torch 算子本身能处理步幅时，可以给 `torch_cuda_pipeline` 传 `allow_strided=True`。下例在一条流上产生转置结果，在另一条流上直接写入原缓冲区的奇数列。输入和输出都无需调用方整理成连续张量。

```python
a = torch.arange(32, device="cuda", dtype=torch.float32).view(4, 8)
bank = torch.full((8, 8), -1.0, device="cuda")
dst = bank[:, 1::2]
first, second = torch.cuda.Stream(), torch.cuda.Stream()
with ti.interop.torch_cuda_pipeline(allow_strided=True) as pipe:
    with torch.cuda.stream(first):
        src = pipe.apply(lambda x: x.square().t(), a)
    with torch.cuda.stream(second), pipe.access(reads=(src,), writes=(dst,)):
        torch.add(src, 1, out=dst)
torch.testing.assert_close(dst, a.square().t() + 1)
torch.testing.assert_close(bank[:, ::2], torch.full_like(dst, -1))
```

- 未传 `out=` 时，`pipe.apply` 要求算子返回新存储上的张量，可以是新分配上的视图。流水线检查返回存储与已声明输入存储的字节重叠，包括起始地址不同的 DLPack 别名，并为整个新存储登记写入。算子负责保证存储确实是新分配的。分离的 Forge 输出可用 `out=`，原地操作用 `pipe.access(writes=...)`。
- 读取允许广播。写入时按步幅从小到大检查各轴，无法证明元素互不重叠就拒绝，包括广播目的地。跨流依赖和保存值保护覆盖含空隙的外包区间，因此不相交的交错视图也可能相互等待或被保守拒绝。只声明实际使用的视图，不要调整大小、换绑或在未交回的队列使用它们。
- `saves.consume(pipeline=pipe)` 可在此模式下登记步幅保存值和晚到的梯度输入。仍在原前向流反向，用 `writes` 声明已有目标。Torch 算子本身的布局限制和内部复制仍由调用方核实。此选项不会替 Forge 内核整理数据或写回临时输出。内核输入需要整理时仍须显式选择 `pack_inputs=True`。

运行 `python benchmarks/torch_cuda_input_packing.py --rgba`，比较声明整个父缓冲区、显式整理池化结果和直接传递 RGB 步幅视图。三条路径均在第二条流上更新已有 RGBA 存储的 RGB 分量，随后 Forge 读取并验证结果。

### 只在数据冲突时等待外部阶段

如果下一批内核只处理另一块数据，可以把相关步骤放在同一个 `torch_cuda_pipeline()` 作用域内。下面复用前文的 `add` 内核和 `stream`。右半区的计算可以与左半区的平方并行。最后一批只需等待平方结果，同一工作流上后来提交的取负操作由作用域退出时收齐。

```python
with torch.cuda.stream(stream):
    worker = torch.cuda.Stream()
    src = torch.arange(32, device="cuda", dtype=torch.float32)
    buf, dst = torch.empty_like(src), torch.empty_like(src)
    left, right = buf.chunk(2)
    with ti.interop.torch_cuda_pipeline() as pipe:
        pipe.launch_batch([(add, (src, buf, 1.0))])
        with torch.cuda.stream(worker):
            squared = pipe.apply(torch.square, left)
        pipe.launch_batch([(add, (right, dst[16:], 2.0))])
        with torch.cuda.stream(worker), pipe.access(writes=(left,)):
            left.neg_()
        pipe.launch_batch([(add, (squared, dst[:16], 3.0))])
    torch.testing.assert_close(dst[:16], (src[:16] + 1).square() + 3)
    torch.testing.assert_close(dst[16:], src[16:] + 3)
    torch.testing.assert_close(left, -(src[:16] + 1))
```

进入时，请保证已有存储（包括输出缓冲区）在调用流就绪。作用域内，所有共享数据的访问都要通过下列三种方式提交。不要在生成参数时另行提交写入，也不要在阶段内更换存储、改变大小或切换流。

- `pipe.launch_batch(commands)` 复用严格的批量绑定。Forge 根据实参地址和长度找出张量范围。只有证明只读的参数可以与其他读操作并行，其余数组按可能写入处理。所有 Forge 批次在同一默认流执行。
- `pipe.apply(operation, *inputs)` 在当前 Torch 流上执行只读算子。显式传入所有共享输入。默认返回一个连续张量，须在该流使用新分配的 Torch 自有存储。Forge 登记这个结果，交接无需额外复制。算子本身仍有分配和计算成本。返回输入的存储别名会报错。Forge 无法检查闭包中隐藏的读写或证明输出来自新分配。
- `with pipe.access(reads=(x,), writes=(y,)):` 在当前 Torch 流上使用已有缓冲区。事先列出全部共享读写范围，原地更新只列在 `writes` 中。多流读取可以并行。写入会等待之前所有重叠的读写。不同视图按实际字节区间判断。

退出时，Forge 默认流和进入作用域的流都会接收未完成阶段的依赖，包括异常前已提交的部分。退出不阻塞主机，也不撤销部分写入。其他流需要自行接入。阶段内无需立即回到调用流，需要在中途消费结果时也要通过上述接口提交。

仅支持同一线程、同一设备上的普通 CUDA 提交。默认使用 Torch 自有连续张量和上述合格的 Forge 数组。只有 `pipe.launch_batch` 可显式整理非连续只读输入。不可嵌套提交阶段、重置运行时或进行 CUDA Graph 捕获。仍须保护反向保存值。每个阶段记录事件，检查代价随跟踪的范围数增长。较长的作用域会定期非阻塞查询并清理完成记录。在途工作仍占用资源，建议按一组有依赖的工作划分作用域。若结果总是立即消费，直接使用 `launch_torch_batch` 或 `torch_cuda_access` 可以省去范围跟踪。

运行 `python benchmarks/torch_cuda_pipeline.py --window 8` 可对照即时交接、手工双缓冲事件和按范围排序。脚本交替写入两张图，Torch 池化后记录每帧均值。独立诊断统计下一帧写入先于上一帧消费完成的次数。计时组在最后等待默认流，包含池化临时分配和组末等待。使用 `--owner forge` 可以把图像与输出均改为 Forge 分配，默认使用 Torch。把窗口改为 2 可以观察小算子下的调度开销。

### 将新结果交给不同流消费

给 `pipe.apply` 传 `allow_tuple=True` 可接收单个张量或扁平张量元组，包括具名结果。对应能力位是 `ti.interop.capabilities()["providers"]["torch_cuda"]` 中的 `pipeline_fresh_tuple`。未使用的梯度可在原位置填 `None`，至少要有一个张量。Forge 将解析好的输入传给函数，保留原返回对象。整组只记录一个完成事件，后续消费者可在不同流上分别使用结果。

```python
def fresh_order(x):
    return torch.sort(x, stable=True)


device = ti.interop.torch_cuda_device()
producer, consumer = (torch.cuda.Stream(device=device) for _ in range(2))
keys = torch.tensor([2.0, 1.0, 1.0, -1.0], device=device)
with ti.interop.torch_cuda_pipeline() as pipe:
    with torch.cuda.stream(producer):
        pair = pipe.apply(fresh_order, keys, allow_tuple=True)
    with torch.cuda.stream(consumer):
        rank = pipe.apply(torch.clone, pair.indices)
    squares = pipe.apply(torch.square, pair.values)

assert rank.tolist() == [3, 1, 2, 0]
assert squares.tolist() == [1, 1, 1, 4]
```

- 结果须使用新分配的 Torch 自有存储。多个视图可共用一块新分配。即使只交回切片，依赖也覆盖整块分配。需要支持非连续结果时给流水线传 `allow_strided=True`，不会自动整理布局。
- 返回输入别名或不可调整大小的外部存储会报错。经过 DLPack 的包装可能让 `record_stream` 无法保护原分配，应保留原 Torch 结果。要把输入的视图留给未来读者，按别名约定使用 `pipe.defer_call`。写已有 Forge 槽时单独使用 `out=`，无需传 `allow_tuple`。
- 一个成员无效会阻止整组发布。放弃失败的结果，已提交的工作及输入读取仍参与排序。阶段开始后已登记的待消费输入会被消费。保持输入只读。执行期间会拦截受检查的写入，Forge 无法拦截直接修改内存的操作。
- 多语句阶段仍可用 `pipe.access` 和 `pipe.publish`。运行 `python benchmarks/torch_cuda_worker_sort.py` 并加 `--reverse` 反向复测。比较 `publish` 和 `apply`，两者都使用新结果并计入调用流完成。

## 测量互通成本

零拷贝描述的是存储路径，不保证更低延迟。测量实际应用时应包含所有权交接、packing、
同步和呈现成本；分配仍有效时复用导入 view，每次调用重建会计入准备成本。
对比时保持布局与完成边界一致。

通过显示统计区分共享与 staging 提交，分别记录独占/共享 GPU 内存和 host 内存。
不能仅凭指针相同或 capability 查询就认定实际执行没有传输。

### 将 Torch 结果写入已有的 Forge 数组

查询 `ti.interop.capabilities()["providers"]["torch_cuda"]["pipeline_forge_out"]`。
如果 Torch 算子能直接写入一个稠密 Forge 数组或由这类数组组成的非空元组，可用 `pipe.apply(op, *inputs, out=dst)`。例如，稳定排序会同时产生类型不同的数值和下标。

```python
def pipeline_sort():
    sorter, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    keys = torch.tensor([2., 1., 1., -1.], device="cuda", dtype=torch.float32)
    values = ti.ndarray(ti.f32, 4)
    indices = ti.ndarray(ti.i64, 4)

    def stable(x, *, out):
        return torch.sort(x, stable=True, out=out)

    with ti.interop.torch_cuda_pipeline() as pipe:
        with torch.cuda.stream(sorter):
            pair = pipe.apply(stable, keys, out=(values, indices))
        with torch.cuda.stream(consumer):
            squared = pipe.apply(torch.square, pair.values)
            order = pipe.readback([indices])
        with pipe.access(writes=(values,)) as (dst,):
            dst.zero_()
    return squared, order


squared, order = pipeline_sort()
assert squared.tolist() == [1., 1., 1., 4.]
assert order.wait()[0].tolist() == [3, 1, 2, 0]
```

- 显式传入所有输入，包括排队读取。算子收到 Torch 张量和关键字参数 `out` 指定的目标视图。应在当前流上写完所有目标，并依次返回传入的视图对象，保持绑定和布局不变。排序等算子的具名元组仍可按字段访问。结果与槽共享存储，覆盖前先保存或消费。
- 流水线在消费排队读取前检查目标冲突。输入与输出的字节范围必须分离，输出之间也不能重叠。原地操作用 `pipe.access`。反向仍在保护的值会阻止覆盖。提交阶段不会自动保存数值或为算子求导。
- 一次事件记录覆盖全部输入和输出。后续继续用已声明的阶段，包括把返回的视图交给关联流水线时。后续读写按冲突范围等待。调用抛错或返回错误目标时，已交给算子的排队读取会被消费。所有目标都可能只写了一部分，应先完整重写再依赖其内容。
- 交接不复制结果。算子内部仍可分配临时空间。上例显式回读把下标传到主机，末尾断言也会在主机消费结果。算子缺少输出参数时，可以直接使用新分配的结果，或在声明读写的阶段内显式复制到目标槽。

运行 `python benchmarks/torch_cuda_worker_sort.py`，再加 `--reverse` 反向复测。比较 `pipeline_out`、手工绑定同一组槽的 `pipeline`、固定事件 `manual` 与显式复制 `copy`。

## 在决定是否重试前回读 CUDA 计数

先查询 `ti.interop.capabilities()["providers"]["torch_cuda"]["readback"]`。主机需要确切数值时，用 `torch_cuda_readback` 显式请求复制。例如，渲染器提交计数回读后可继续提交不会越界的工作，在发布结果前检查容量。溢出处理和重试仍由渲染器决定。

```python
def count_snapshot(a, b):
    return ti.interop.torch_cuda_readback((a, b))


with torch.cuda.stream(torch.cuda.Stream()):
    x = torch.tensor([11, 19], dtype=torch.int64, device="cuda")
    first = count_snapshot(x[:1], x[1:])
    x.add_(1)
    second = count_snapshot(x[:1], x[1:])
    assert first.packed_bytes == first.host_bytes == 16
    assert [v.item() for v in second.wait()] == [12, 20]
    assert [v.item() for v in first.wait()] == [11, 19]
```

- 传入非空列表或元组，元素可以是 Torch 自有的紧凑、脱离梯度的 CUDA 张量，可导出的稠密 Forge 数组、其当前 CUDA 导出的紧凑视图，或对这些来源的排队读取。各项须非空且同为 i32、i64、f32 或 f64。Torch 来源在当前流上就绪，工作流结果须先接回。无效布局会在消耗排队读取前被拒绝。开始读取后打包或复制失败会消耗这些读取。原生读取的回程依赖提交失败时，Forge 会先等待执行读取的流，再释放保护并抛出异常。
- 单个来源直接复制到锁页主机内存，多个来源默认先在 CUDA 上打包。`packed_bytes` 统计写入打包缓冲区的字节数，`host_bytes` 统计传给主机的字节数。应用先前做的打包另计。严格借用和 Vulkan 的 `readback_batch` 行为不变。
- 入队后可在提交流上复用输入。Forge 默认流承接原生存储的最后一次读取，打包模式在打包后交回，直接复制在最后一次复制后交回。排队读取在消费前保护原字节，不保存历史副本。其他写入者仍需自行排序。
- `done()` 查询复制事件，`wait()` 等到本次复制完成，后续工作不在等待范围内。默认重复调用返回同一个 CPU 张量元组，保留输入顺序和形状。各次请求独立持有存储。限制未消费请求和保留结果的数量可控制锁页内存。Torch 分配器可以缓存已归还的块。即使没有显式主机等待，首次使用和分配仍有成本。

容量判断只需少量数值时，可查询同一提供方的 `direct_readback` 和 `readback_values`。两个选项也适用于 `pipe.readback`。

```python
def capacity_ticket():
    counts = torch.arange(4, device="cuda", dtype=torch.int64)
    ticket = ti.interop.torch_cuda_readback(
        (counts[1:2], counts[2:]), pack=False, as_values=True
    )
    counts.zero_()
    return ticket


ticket = capacity_ticket()
assert ticket.copy_count == 1 and ticket.packed_bytes == 0
assert ticket.host_bytes == 24 and ticket.wait() == (1, 2, 3)
```

- `pack=False` 跳过 CUDA 打包。同一存储中按顺序相邻的切片共用一次复制。不同分配、间隔或重复范围可能增加 `copy_count`。每张票据仍使用一个锁页缓冲区。若更看重减少传输次数或提早复用来源，可保留打包。
- `as_values=True` 让 `wait()` 按来源顺序把所有元素展开为一个 Python 数值元组。领取成功后票据缓存元组，释放自身对锁页存储及事件的引用。领取失败仍保留引用，允许重试。转换每个元素都要花费 CPU 时间和内存，大结果或需保留形状时宜使用默认张量模式。

运行 `python benchmarks/torch_cuda_readback.py`，再加 `--native` 测试 Forge 计数。加 `--tail-cycles 16000000` 比较主机决策和后续工作全部完成的时间，用 `--reverse` 反向复测。两项基准均使用独立计数存储。`direct` 跳过打包，`values` 还会领取 Python 数值。基准的打包统计包括应用自己做的整理。

### 从复用的前缀和数组读取末项

查询 Torch CUDA 提供方的 `readback_native_views`。多次扫描复用同一原生数组时，每次扫描后立即提交末项回读。下面每次向主机复制 8 字节，不需要额外的设备计数器、发布内核或设备暂存复制。各份结果可稍后按任意顺序取回。

```python
device = ti.interop.torch_cuda_device()
prefix = ti.ndarray(ti.i64, 337)
scan = ti.algorithms.PrefixSumExecutor(337)
with torch.cuda.stream(torch.cuda.default_stream(device)):
    view = ti.interop.torch_cuda_view(prefix)
    tail = view[-1:]
    tickets = []
    for weight in (2, 3):
        view.fill_(weight)
        scan.run(prefix)
        tickets.append(ti.interop.torch_cuda_readback([tail], pack=False, as_values=True))

second, first = reversed(tickets)
assert second.wait() == (1011,) and first.wait() == (674,)
assert all(t.host_bytes == 8 and t.packed_bytes == 0 for t in tickets)
```

使用当前运行时通过 `torch_cuda_view` 导出的紧凑、脱离梯度的视图。视图共享原分配，沿用原生数组的流依赖。更换分配后要重新取视图。独立导入同一地址的 DLPack 包装不符合条件。也可以传入对该导出视图的排队读取。在流水线内用 `pipe.readback`，后续阶段可按所选字节范围排序。独立工作流的写入须先接回。

只保存视图不会保存当时的值。下一次覆盖前必须提交回读。每个请求各有完成事件和锁页内存。若多次扫描只想在主机等一次，可以在生产流上逐次显式克隆末项，最后统一回读，另计这些设备复制。非紧凑输入须显式整理或处理拒绝。内核的严格零复制绑定要求不变。

运行 `python benchmarks/torch_cuda_prefix_readback.py`，对照上述两种路径、发布内核、复用锁页缓冲区和整数组回读。用 `--size` 和 `--views` 改变一次决策的工作量。

### 回读流水线阶段写入的计数

先查询 `ti.interop.capabilities()["providers"]["torch_cuda"]["pipeline_readback"]`。
工作流写入计数后，在两个阶段之间切到执行复制的流，调用 `pipe.readback`。
独立函数看不到流水线历史。在另一条流上直接调用它，若未先安排对写入的等待，可能读到旧值。

```python
def pipeline_counts():
    writer, reader = torch.cuda.Stream(), torch.cuda.Stream()
    counts = torch.empty(2, device="cuda", dtype=torch.int64)
    with ti.interop.torch_cuda_pipeline() as pipe:
        with torch.cuda.stream(writer), pipe.access(writes=(counts,)):
            counts.fill_(17)
        with torch.cuda.stream(reader):
            ticket = pipe.readback([counts[:1], counts[1:]])
        with pipe.access(writes=(counts,)):
            counts.zero_()
    return ticket


ticket = pipeline_counts()
assert ticket.packed_bytes == ticket.host_bytes == 16
assert [t.item() for t in ticket.wait()] == [17, 17]
```

来源限制和返回对象与上节相同。即使开启 `allow_strided=True`，仍需提供紧凑来源。在同一流水线或关联流水线内声明所有冲突访问。独立工作组的结果需先汇合。若另一关联作用域仍在，且没有数据需要提前交回，关联读取方可在提交后调用 `peer.return_only()`。

- 读取等待字节范围重叠的写入，包括关联流水线的写入。单项或 `pack=False` 时，最后一次复制的事件约束所有来源的后续写入。多项打包结束后，其他流就可以复用原始来源。复制流上的后续阶段仍按流内顺序排在传输之后。
- 即使已退出流水线，消费主机值时仍要调用 `ticket.wait()`。应用控制在途请求和保留的 CPU 结果数量，决定何时检查容量以及如何重试。
- 若阶段事件记录失败，流水线先同步该流，再释放借用并抛出异常。若向默认流交回已记录的工作失败，则等待已记录的事件。恢复等待依赖 CUDA 仍能完成工作。部分写入不会回滚。

运行 `python benchmarks/torch_cuda_pipeline_readback.py`，加上和去掉 `--tail-cycles 16000000` 各测一次，再加 `--reverse` 反向复测。分别比较主机决策和全部工作完成的耗时。对照组 `staged` 同样按范围排序，由应用显式打包计数。

### 在流水线保持打开时解除存储借用

查询 `ti.interop.capabilities()["providers"]["torch_cuda"]` 下的 `pipeline_retire_completed`。一组工作持续较久时，应用可能先释放临时 Forge 数组，工作流还需要它。流水线会为已声明的工作流访问保留存储。下例在三条流上分别生成残差、求范数和回读数值。

```python
def residual_norm():
    x = torch.full((64,), 3.0, device="cuda")
    y = torch.ones_like(x)
    residual = ti.ndarray(ti.f32, 64)
    writer, worker, reader = (torch.cuda.Stream() for _ in range(3))
    with ti.interop.torch_cuda_pipeline() as pipe:
        with torch.cuda.stream(writer):
            pipe.apply(torch.sub, x, y, out=residual)
        with torch.cuda.stream(worker):
            score = pipe.apply(torch.linalg.vector_norm, residual)
        with torch.cuda.stream(reader):
            ticket = pipe.readback([score], as_values=True)
        del residual
        (value,) = ticket.wait()
        return value


assert residual_norm() == 16.0
```

- 在提交线程的阶段之间成功调用 `wait()`，会解除复制已覆盖的流水线借用，包括通过中间事件排在它之前的工作。同一字节范围的后续使用和无关流上的读取保留各自的借用。关联生产方用 `return_only()` 退出后也适用。仅轮询 `done()` 不会解除这些引用。
- 没有主机决策且保留已完成工作代价较大时，可在阶段之间调用 `pipe.retire_completed()`。它对共享范围历史中的事件去重查询，移除已完成的记录和相应借用，不增加流等待。返回值是解除的借用数，多份借用可能指向同一分配。逐阶段查询有成本，优先用已有的决策或批次边界。
- 反向保存值、延迟读取、仍存活的别名和分配器缓存各有自己的寿命。借用数和票据完成都无法衡量实际归还的物理内存。复用时仍要经过受检查的阶段，独立外部包装的原所有者仍需由调用者保护。

运行 `python benchmarks/torch_cuda_pipeline_retirement.py`，再用 `--reverse` 反向复测。比较固定事件、流水线复用相同槽和每次新建原生数组。计时外另跟踪 Python 存储包装的存活情况。

## 允许延迟的批量读回

实时监视可以只取最新完成的一份数据。生产者在更新之后调用 `submit()`，可忽略返回值并继续计算。读者用 `poll()` 取一份完整的 NumPy 快照，没有完成结果时得到 `None`。同一包内的值属于同一次提交，取走后可跨多次更新或关闭继续使用。

```python
# position 是一维向量数组，status 是标量数组或 Field
with ti.interop.prepare_readback([(position, [7, 2, 7]), status], slots=3) as stream:
    for step in range(1, 101):
        advance(position, status)
        stream.submit()
        if step % 8 == 0:
            sample = stream.poll()
            if sample is not None:
                points, flags = sample.values
                display(sample.index, points, flags)
    counts = stream.stats()
```

- 可混用普通紧凑 ndarray 和标量、向量、矩阵 Field。对一维来源可用固定的非空整数索引序列或切片。位置从零开始，保留顺序和重复项，Field 的偏移由接口处理。索引在准备时检查并固定，改变选择需要重建。各次写入和提交须在同一 Program 队列上按序进行。
- CUDA 使用复用的锁页主机缓冲区，Vulkan 使用主机可读的暂存数组。CPU 当场复制。按原顺序完整选取一维来源时省去索引上传和间接寻址。对于其他选行，单个大小不超过 256 KiB 的 CPU ndarray 会先复制整列到可复用的主机暂存，再按索引取值。其他选行和 Field 转换会增加内核调用，首次使用还可能编译。准备、关闭和显式同步都可能等待。提交和轮询不等待某次设备操作完成，也不保证主机线程无锁。
- 对长度接近、类型相同的多个一维标量或向量 Field，运行时可合并采集内核和传输。返回顺序、各列形状和字节数不变。混合类型、偏移字段和不规则选行保留原有处理方式。
- 可以用 `stream.submit(before_capture=update_diagnostics)` 延迟准备只供显示的数据。仅在可以接收快照时才会在生产线程调用这个无参数函数，随后采集。跳过时不会调用。回调抛出的异常直接传给调用者，该次不计入提交序号，已有的设备写入不会撤销。不要在回调里递归提交，也不要把必须执行的状态更新、拒步和报警检查放在这里。
- 默认三槽，`slots` 可设为 1 至 256 的整数。准备时为每个槽分配一份完整的包存储，增加槽数会相应增加内存占用。槽满时可能替换完成的旧包，或跳过这次采样并返回 `False`。返回 `True` 表示已安排采样，消费者可以不领取。单槽可能在读者轮询前被复用。高负载时没有最大延迟或最低交付率保证。
- `sample.index` 从 1 开始，计入跳过的尝试。仅在每步调用一次时与步号一致。`stats()` 报告 `submitted`、`skipped`、`superseded`、`delivered`、`pending` 及单包字节数 `packet_bytes`。关闭会清理未领取包。若需最后一步的精确值，显式读取。
- Graph JIT 继续用 `graph.submit(args, observations="latest")` 和 `graph.poll_observations()`。已由 `add_observed_graph` 导出的独立 Runtime 图可用 `run.submit_latest()` 提交一次计算，`run.poll_observations()` 返回带 `index` 和扁平端口字典 `values` 的样本。只统计该入口的尝试，可用 `run.latest_observation_stats()` 查看。所有槽都被占用时仍执行计算。该入口需要可直接读取的私有存储，不支持时在提交前报错。已向精确读者暴露原始数组的槽不参与最新值读取。

收敛、拒步、报警等不能漏掉中间结果的决策应继续使用精确读取或设备端判定。可用 `python benchmarks/latest_readback.py cuda --every 16` 比较准备、提交、消费和排空成本，检查有效样本数、跳过数及延迟。换用 `cpu` 或 `vulkan` 可测相应后端。

### 每步都要检查时

按结果影响哪一步来选读回方式。三槽限制了在途的包数，无法保证设备在某个时刻前完成。

- 显示或趋势图可以用默认的 `delivery="latest"`。两次正常读数之间可能出现过异常。如果只需知道是否发生过，可在每次更新时把首个异常步号和原因保存在设备端，精确读回并处理后再清除。
- CPU 需要逐步记录且允许晚几步处理时，用 `delivery="ordered"`。下面的记录器可以滞后，后续计算不依赖记录结果。把真实步号一起传回，便于与应用对照。
- 下一步依赖 CPU 决策时，在提交本步后立即取到对应的精确结果再推进。若队列中有旧包，先按序处理，不能把队首当成当前步。Graph JIT 可用精确观测票据，独立 Runtime 用精确观测租约。
- 同步点能移到设备端时，在每步内核中做判断或让 Graph 的条件序列写入谓词，通过 `if_then_else` 选择接受或拒绝。只有合格的设备分支才能省去主机选支。检查 `ti.graph.structured_control_capabilities()["device_control"]["if"]`，需要设备分支时用 `lowering_mode="native_required"`。显示采集放在决策之后。见[条件控制](graph_runtime_optimization.zh.md)和[三端回归](../../tests/python/graph/test_graph_readback_control.py)。

```python
with ti.interop.prepare_readback([step_id, status], delivery="ordered") as stream:
    for _ in range(100):
        advance(step_id, status)
        try:
            stream.submit()
        except BufferError:
            record(*stream.wait_next().values)
            stream.submit()
        sample = stream.poll()
        if sample is not None:
            record(*sample.values)
    while (sample := stream.wait_next()) is not None:
        record(*sample.values)
```

有序模式下，`poll()` 只检查队首，未完成就返回 `None`。`wait_next()` 等待队首，队列空时返回 `None`。槽满时 `submit()` 在执行回调前抛出 `BufferError`，不占序号。取走一个包后，在源数据改变之前重试本步。示例采用单个生产者和消费者。正常退出前应取完结果，仍有未读包时 `close()` 会报错。显式调用 `close(discard=True)` 或因异常退出上下文会放弃未读结果，`stats()["discarded"]` 记录放弃数。

## Vulkan 批量快照

`ticket = ti.interop.readback_batch([counts, colors])` 在当前 Vulkan 计算队列上捕获两个数组在这一时点的值。提交返回后可以继续改写源数组，也可以先取后一批的结果。`ticket.done()` 查询这一批的队列完成状态。`counts_np, colors_np = ticket.wait()` 首次等待并取回 NumPy 数组，后续调用复用同一结果。

每批使用一块独立的 host-visible staging buffer。原生代码在同一次提交事务内保留源和目标资源，记录按输入顺序排列的复制、传输写到主机读的可见性屏障，并取得 Forge 的队列前缀完成凭据。首次取结果时映射一次，在主机缓存失效处理后把整块数据复制到 NumPy 所有的内存。各数组保留各自的 dtype、索引形状及紧密排列的向量或矩阵元素形状。GPU 完成与主机开始读取是两个可分别观察的时点。[Khronos 的计算到主机读取示例](https://docs.vulkan.org/guide/latest/synchronization_examples.html)

每批总大小为 1 至 2³¹−1 字节。未消费的凭据要在 `ti.reset()` 前取结果。已取回的 NumPy 数组可以独立保存。多个未完成批次各占一份 staging 空间，流水线可以用有限个在途批次控制显存和主机可见内存占用。

## Torch CUDA 与 Vulkan 共用显存

```python
with ti.interop.TorchVulkanBuffer(ti.math.vec3, n) as shared:
    project(shared.ndarray)              # 普通 Vulkan DSL kernel
    with shared.torch_access(stream) as xyz:
        xyz.mul_(2)                      # Torch CUDA, shape (n, 3)
    consume(shared.ndarray)              # GPU 队列等待 Torch 的写入
```

CUDA 算子同时使用多份共享分配时，可在一个访问域内取得全部张量。各缓冲区独立持有存储并各自记录所有权屏障，整组复用首个缓冲区的信号量对。

```python
with ti.interop.torch_access((keys, indices), stream) as (k, i):
    torch.sort(k, stable=True, out=(sorted_values, i))
```

`keys` 和 `indices` 为共享缓冲区。`sorted_values` 在循环前分配到同一 CUDA 设备。各轮复用这些存储，并在退出访问域前将参与计算的 CUDA 侧流汇入所选流。[Khronos 多缓冲区互操作测试](https://github.com/KhronosGroup/OpenCL-CTS/blob/d338b42e8f97da34dfcaf71683acb1bd31c09fcc/test_conformance/vulkan/test_vulkan_interop_buffer.cpp#L553-L605)

硬件预检入口是 `ti.interop.capabilities()["providers"]["torch_vulkan"]`。在包含互操作支持的构建中，`candidate` 取决于 Vulkan 是否启用了外部内存和外部信号量，`graphics_buffers` 还要求图形队列。设备名称和厂商仅供诊断。打开缓冲区时进一步检查句柄类型的实际导出能力、Vulkan/CUDA 物理设备 UUID 及 Torch CUDA 上下文。成功后可以读取 `shared.device_uuid`。CPU 回读与 CUDA 消费分别按各自需要的能力准入。

分配方选择 Vulkan，因为它能在创建专用 buffer 时声明外部共享方式、设备本地内存和计算队列独占所有权。Forge 把这块内存导入 CUDA 一次，以 DLPack 将紧密排列的映射交给 Torch。Torch 的张量和切片保留 CUDA 映射与其设备的所有权。关闭共享缓冲区时等待最后一次相关交接，已经派生的 Torch 切片可以跨过 Forge reset 保存。已有普通 Torch 张量要进入这条路径，可以让上游写入共享 tensor，或显式计入一次 `copy_`。DLPack 的作用是描述已映射的 CUDA 存储和管理释放。显存导出及跨 API 同步由平台和 RHI 提供。[NVIDIA simpleVulkan 的分配与句柄导出](https://github.com/NVIDIA/cuda-samples/blob/v12.5/Samples/5_Domain_Specific/simpleVulkan/VulkanBaseApp.cpp) · [PyTorch 的 DLPack 共享语义](https://docs.pytorch.org/docs/stable/generated/torch.from_dlpack.html)

每个 scope 使用一对可复用的二进制信号量。Forge 先提交已记录的 Vulkan 工作，释放整个 buffer 给外部队列并发出信号。指定 Torch 流先等信号，再执行 scope 内的算子，最后在同一条流上发出返回信号。Vulkan 计算队列等待并取得所有权后即可继续。这个过程中线程可以继续提交后续工作。普通具名流和默认流都可使用。应用须将其他 CUDA 流上的依赖汇入所选流，并在对应 scope 内使用已缓存的数组和切片。首次分配、关闭和主机观察均应计作独立成本。[CUDA 外部内存与信号量协议](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/graphics-interop.html)

该接口用于 eager、同一物理 GPU 的紧密 scalar/vector/matrix ndarray。每个 buffer 对应一份专用分配，适合跨多轮复用。编译后的 DSL 仍只接收原有 ndarray 参数。运行时创建的地址、OS 句柄、信号量与 Torch stream 归进程所有。

### 5090 上的取舍

Windows、Python 3.14.3、Torch 2.11.0+cu130，两个独立进程各预热 5 次，再取 40 次中位数。四个数组合计 1 MiB，原同步批读两轮都是 0.982 ms，带凭据批读后立即等待为 1.081–1.100 ms。单测提交调用为 0.129–0.135 ms，调用方可以把其余等待移到真正消费数据的时点。每个在途凭据都有独立的 staging 分配。当调用方马上需要 CPU 结果时，原同步接口仍有优势。

同样 1 MiB 的单数组，在 Vulkan 和 Torch 间做一轮读写并等待完成，主机中转为 4.264–4.343 ms，共享显存为 0.428 ms。另一次 Nsight Systems 只捕获预热后的 20 轮交换，得到 20 个 CUDA kernel、20 次外部信号量等待、20 次发信号，捕获窗口中 CUDA memcpy 计数为零。gswarp 的独立功能验证将 4096 个点送入 Vulkan Morton 编码、Torch CUDA 稳定排序、Vulkan gather，同卡 Forge CUDA 运行相同 DSL kernel 作为对照。Vulkan 批量回读和 CUDA 的编码、排列及坐标均与独立 NumPy 参考逐项相同。以上时间衡量互操作边界，完整渲染帧需要单独计时。[可复现的微基准](../../benchmarks/vulkan_torch_interop_bench.py)

### 消费时机与复用次数

在同一张 RTX 5090 上用两个新进程按相反顺序执行，每组预热后各取 9 个样本的中位数。回读每个样本连续提交 8 帧，每帧更新每个数组一次，计时到最后一个结果已取回。下表单位为 ms/批，范围为两轮中位数。同步基线使用默认的 `copy_ndarrays_to_host` 和预分配的 NumPy 目标。

| 每批总量 / 数组数 | 同步批读 | 凭据立即等待 | 最多三批在途 |
| --- | ---: | ---: | ---: |
| 4 KiB / 16 | 0.867–0.886 | 0.860–0.927 | 0.848–0.857 |
| 1 MiB / 4 | 0.914–0.967 | 1.001–1.023 | 0.733–0.739 |
| 8 MiB / 4 | 6.350–6.381 | 7.175–7.352 | 5.653–5.677 |

日志、诊断快照或可延迟消费的输出能把等待移出生产者的关键路径。若本轮控制流取决于本轮 CPU 结果，应比较同步批读。每个未消费批次都保留整份 staging，流水深度应同时考虑消费延迟和内存预算。

共享显存对照复用了 pinned host 和 CUDA 临时缓冲。下表为预热进程中每轮样本的总时间（ms），含新建 Vulkan 数组、指定次数的双向交换、每次完成等待及释放。

| 每个数组 / 交换次数 | pinned 中转 | 共享显存 |
| --- | ---: | ---: |
| 4 KiB / 1 | 1.005–1.015 | 1.536–1.555 |
| 4 KiB / 16 | 9.528–10.389 | 7.392–7.689 |
| 64 KiB / 4 | 3.166–3.421 | 2.601–2.751 |
| 1 MiB / 1 | 3.757–3.803 | 1.548–1.570 |
| 8 MiB / 1 | 22.858–22.977 | 1.528–1.594 |

能让上游直接写入共享数组并跨轮复用时，固定的导出、导入和关闭成本最容易摊薄。小数据只交换一次时，主机中转更快。已有 Torch tensor 的迁移、额外流同步以及实际算子执行时间会改变交叉点。上述数值只用于这套硬件与软件组合，接口由应用显式选择。[回读深度与交换次数基准](../../benchmarks/vulkan_interop_scope_bench.py)

## Vulkan 上可预备的 Torch 共享视图

`torch_access_session` 现在记录共享 Torch 存储的来源。通过
`bindings = session.prepare(*session.tensors)` 一次准备绑定，随后在
`with ti.interop.vulkan_access(bindings):` 内调用普通 Forge kernel。准备阶段复用
原生存储描述符，不分配 GPU 数据、不复制张量、不交接所有权；执行阶段由 GPU
信号量保持 CUDA/Vulkan 顺序。保留绑定供稳定尺寸与存储复用，容量或存储改变后重新准备。

`ti.interop.from_external(tensor, element_shape=(3,))` 在 Vulkan 上严格选择
`torch_vulkan` provider。普通 CUDA 分配会被拒绝，DLPack 和裸指针本身不提供
可导出的内存及所有权协议。供框架分派使用的 `torch_vulkan_view(...)` 对无共享
来源的存储返回 `None`，对已知共享存储的不合法视图报错；gswarp 据此让共享输入和输出
直接绕过暂存复制。普通 Torch kernel 参数也能识别这些别名，但须在 session 的 Vulkan
借用域内提交；稳定调用应复用预备绑定。

支持保持元素布局的正步长切片、偏移和 detach 别名；拒绝 dtype 重解释、广播、轴排列
和改变秩的 reshape。Torch 张量重新绑定不会改变已有预备视图的存储快照。session 导出
使用独立张量元数据，用户重绑定不会改动 owner 私有导出。借用组按 session 去重，要求
匹配其选定 CUDA 流，不主动等待 GPU 完成；关闭和 reset 仍是资源退休边界。
来源索引和视图缓存使用弱引用，关闭后的 session 无法继续提交，逃逸的 Torch 存储别名
保留原有存活保证。Program 主计算队列上的 kernel Graph 可接收这些视图：在借用域外
准备 `graph.bind({"x": view})`，在 `session.vulkan_access()` 内执行 `graph.run(binding)`
或 `graph.submit(binding)`。即使命中已展平的绑定，每次调用仍检查当前访问权。
显式绑定保留其存储快照；普通参数字典提交后，Graph 回放缓存不额外持有临时共享视图，
在途存储仍由 GPU 完成机制保护。provider 的 `scoped_graph_replay` 表示该能力。
独立 Graph 执行域仍被拒绝，因为 session 只对 Program 队列建立依赖。梯度由显式数组
或应用的 autograd function 处理，适配器不自动建立梯度图。

零复制只涵盖继续使用该存储的生产者与消费者。Torch 运算产生新的普通张量后就有了新的
存储边界；预分配共享输出，或使用算子支持的 `out=`，可以保持输出直通。已有张量迁移
仍需复制，应计入准备成本。局部测试覆盖别名、流、工作线程、异常退出、重置、释放和
Graph 缓存访问检查、临时视图退休及独立执行域拒绝边界，见 `test_torch_vulkan_buffer.py`。

动态容量管理者可在退休边界丢弃自己持有的绑定，再查询
`session.has_live_views`，确认是否仍有外部预备视图引用这组存储。这个查询只观察
主机侧绑定寿命，不表示 GPU 已完成，也不跟踪 Torch 的存储别名。复用前还需确认
Torch 别名全部退休，并通过原有流顺序或完成事件保护最后一次设备使用。调用者须
在已有的主机提交串行域中查询和决定复用，不能把一次查询当作跨线程独占租约。

## 支持边界

Vulkan 可使用上文的作用域内 Torch 别名和固定执行域导入。仅凭 DLPack 裸指针无法建立
Vulkan 所有权。其他未支持项包括离散显存上的 CPU-GPU 零复制、与任意外部流自动同步、
一般外部仿射视图、从所有 Forge 存储导出 DLPack，以及用户自定义同步协议。

另见 [Dense storage view](storage_views.zh.md)、[显示帧提交](display_frame.zh.md)和 [Forge API 参考](forge_api_reference.zh.md)。
