# 执行诊断与计时

[English](execution_diagnostics.en.md) · [验证与开销](execution_diagnostics_validation.md) · [Vulkan](vulkan_diagnostics.md) · [Graph 执行](graph_runtime_optimization.zh.md)

先在关闭诊断的运行中测量应用的端到端时间。需要解释峰值时，选取一个短窗口，按下表选择测量对象。CPU、CUDA Driver Event、Vulkan Timestamp Query 均可独立使用，无需 CUPTI 或外部分析器。

| 想查什么 | 入口 | 如何解读 |
|---|---|---|
| 第一次调用慢在哪里 | `with ti.compile_profile() as p`，退出后 `p.records()`、`p.dump_python_csv("frontend.csv")`、`p.dump_chrome_trace("compile.json")` | 分析前端、IR、后端、管线等已有分段。立即导出，内部阶段可能嵌套。Runtime Trace 的 prepare 区间也可能包含缓存查找与加载 |
| 哪个线程在提交、申请资源或等待 | `ti.runtime.trace`，配合 `ti.runtime.stats()` 前后差值 | 主机单调时钟。统计包含提交、Graph 回退、同步次数及等待、存活和退役资源、传输逻辑字节数。未知项保留为空，字节数无法直接推出总线耗时 |
| 哪个任务开销大 | `ti.profiler.kernel_profiler_summary()` | CPU 为任务墙钟时间，CUDA 为同一流的事件间隔，Vulkan 为队列时间戳间隔。精度和执行粒度随设备变化 |
| CPU 调度是否受限 | `ti.profiler.set_cpu_scheduler_telemetry(True, reset=True)`，再用 `ti.profiler.query_cpu_scheduler_telemetry()` | 单独观察线程池作业与参与情况。开启后增加每个作业的读钟和工作线程计数，结束后传 `False` 关闭 |
| 一次 Graph 或异步提交用了多久 | Graph 的 `telemetry` 和完成票据的 `gpu_timing` | 只按对应票据、作用域与采样状态解读。提交、任务、执行区间和等待经常重叠，不可相加 |

## 从已知的调用开始

下面的例子可以直接运行。切换设备时修改 `arch`，保留 `enable_fallback=False`。如需采样，在启动进程前设置环境变量 `TI_KERNEL_PROFILER_SAMPLE_EVERY=16`。默认值 1 会测量每个可计时任务。

```python
import json
from pathlib import Path
import taichi_forge as ti

ti.init(arch=ti.vulkan, enable_fallback=False, kernel_profiler=True)
x = ti.ndarray(ti.i32, shape=4096)
x.fill(0)

@ti.kernel
def advance(a: ti.types.ndarray(ti.i32, ndim=1)):
    for i in a:
        a[i] += 1

advance(x)
ti.sync()
tasks = advance.task_manifest(x)
ti.profiler.clear_kernel_profiler_info()
with ti.runtime.trace("run.json", max_threads=2, events_per_thread=4096) as capture:
    with ti.profiler.dispatch_label("phase=advance"):
        for _ in range(128):
            advance(x)
    ti.sync()
print(capture.summary.dropped_events)
report = ti.runtime.diagnostic_report(tasks=tasks, collect_profiler=True)
print(report["profiler"]["coverage"])
Path("report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
```

这里显式等待一次以界定批次。跟踪器自身不会插入设备同步。打开 Perfetto 的 Trace Viewer 并载入 `run.json`。`X` 表示主机区间，`i` 表示时点，JSON 中 `ts` 和 `dur` 的单位为微秒。检查 `programDomain`、`session` 和 `droppedEvents`。线程分片和每线程事件槽在开启时分配，溢出会计数。关闭时不构造事件标签、不读跟踪时钟。导出耗时应单独计量。

- `runtime.kernel.submit` 包含实际经过的主机检查和提交工作，可能包含同步。`specializationTag` 与报告任务中的 `specialization_tag` 对照，`labelTag` 可用 `ti.runtime.trace_tag("phase=advance")` 核对。32 位标签有碰撞和猜测风险，不能作为唯一身份或保密手段。
- `kernel.task_manifest(*args)` 可以触发特化与编译，不执行该任务。已有 `task_id`、`logical_task_id`、任务序号和类型用于核实编译产物与 offload 的对应关系。`graph.task_manifest()` 另有静态 dispatch 序号和标签，同一特化可出现多次。标签限 JIT，不为 AOT 增加源码、缓存键或标签表。
- `runtime.graph.run` 覆盖 JIT 的普通和缓存入口，`staticDispatches` 是静态数量。Graph 提交和后端提交时点可能嵌套于其中。`runtime.native.submit` 可表示受跟踪的原生方法区间，外部回调入口只标时点。无法推断 Provider 内部任务耗时。`runtime.ndarray.create` 和 `retire` 描述主机生命周期，回收请求与底层释放可以相隔很久。
- `runtime.completion.record` 记录创建完成凭证的工作。`sequence` 在所属 Program 内解释，不能据此认定某个任务已经完成或导致故障。部分路径只有聚合计数或时点。此文件不拼接未校准的设备时钟。

## 在陌生 Vulkan 设备上检查重放

日常先执行第一条命令获取 Host 块时间和实际路线。首次验证设备时另运行第二条，
指定新的输出目录。它显式启动六个独立进程，不在应用中逐步探测。

```text
python benchmarks/execution_diagnostics_bench.py vulkan off --workload graph --calls 128 --rounds 7
python benchmarks/execution_diagnostics_bench.py vulkan off --workload graph --compare-dir vk-first
```

先看 `comparison.json` 的设备、驱动、构建散列和 `replay_comparison`。程序域和
序号只在各自进程内有意义。A 为 run，B 为无遥测 submit，C 为 summary，D 为
timestamps。E_sample 和 E_full 使用 run 加任务计时。有效位与周期取自相同设备的
E_full。每组独立 JSON 保留原始计数，B/C/D 另有逐票数据。

1. 确认没有换卡或回退后端。先核对 A 和 B，再看 C 和 D。只要基准路线不明确、
   混有普通回退或槽饱和，就停止比较原生重放性能。有捕获的块包含录制成本。
   若 `replay_slot_saturation_fallbacks` 非零，可在新目录对**所有组**追加
   `--calls 8 --rounds 7` 做节奏对照。新结果只代表这个节奏。
2. 只有 `instrumented_exact`、`whole_ticket`、`gpu_timestamp_exact=true` 和非负
   `gpu_duration_ns` 同时成立，才将该值解释为相应票据的设备区间。`median_gpu_ns`
   仅在所有票据合格时提供。区间须短于一次计数器回绕周期。即使仍重放，
   `gpu_measurement_path_changed=true` 也要求把结果标作插桩数据。
3. `run_us` 包含块末同步，`collect_us` 包含票据读取与释放，均按调用均摊。
   预备、执行和采集的计数分开。`ticket.telemetry()` 会调用 wait，调用次数
   不说明实际阻塞。不要用 Host 时间减设备时间推算排队。缺少设备证据时保留
   Host 结果和原因。详见[验证说明](execution_diagnostics_validation.md)。

## 有界采样和查询

每 N 个符合条件的区间采一个，首个区间必采，每组轮换位置以减少周期性漏项。分组按后端任务或 CUDA 原生重放推进，末尾不足一组可能没有样本。清空记录会重置采样。`TI_KERNEL_PROFILER_MAX_RECORDS` 默认为 131072，上限 1048576，长任务请定期查询并清空。历史耗尽会报错。采样时 `coverage.reasons` 含 `periodic_sampling`，总量保留样本原值。

短窗口每次 clear 都从相同位置开始。例如交替提交 A、B 且间隔为 2，每两次提交就清空会一直只记录 A。要观察周期任务，请先预热、清空一次，再连续执行多个周期。不要按倍率放大样本或将同一短窗口反复清空后的结果视为独立抽样。

`kernel_profiler_summary(include_names=True)` 按完整记录名分组，含次数、最小、平均、最大和累计毫秒。默认省略名称。`sum_ms` 是已记录区间之和，并发流之间可能重叠。`print_kernel_profiler_info("trace")` 按记录打印时长。旧接口 `query_kernel_profiler_info` 按正则前缀匹配，可能把多个同计数任务的极值相加，无法据此得到一次调用的极值。检查 `coverage.complete`、`total_time_complete` 和缺失原因。缺少时间戳时不可把空记录当作零耗时。

`include_records=True` 按收集顺序附加各区间的 `kind` 和 `duration_ms`，名称仍需单独开启。`duration_domain` 描述区间来源，`replay_path` 提示原生重放或准入限制。用相同输入对比 `ti.runtime.stats().graph` 的增量来确认实际路径。`coverage.sampling_opportunities` 统计清空后进入采样选择的次数，包括随后提交失败的尝试。它与 DSL 调用数和 Graph 节点数没有固定比例，缺少计数时为 `None`。`recorded_intervals` 是到手的区间数。没有记录时 `sum_ms=None`，实测零时长仍为 0。结合 `window_state` 区分空窗口、不可用、未观测和提交失败。直接查询失败会抛异常。

| 示例 | recorded_tasks | recorded_graphs | sampling_opportunities | complete | total_time_complete |
|---|---:|---:|---:|---|---|
| CUDA 原生 Graph 完整计时 | 0 | 128 | 128 | false | true |
| Radeon Vulkan 任务采样 1/16 | 32 | 0 | 512 | false | false |

前者看不到节点。后者启用计时改变了重放路径。示例对应同一个四次 dispatch 的 Graph，详见[验证方法](execution_diagnostics_validation.md)。

查询、打印和清空可能等待并复制记录，请放到批次外。CUDA 在收集时按记录流等待尾事件，成功读取后最多保留 4096 对空闲事件。Vulkan 在同一命令列表内每池容纳 64 对时间戳，关联围栏完成后批量读取。查询时有未发布的结果才请求 Program 同步。按实际队列有效位计算模差，乘以设备的 `timestampPeriod`。要求区间短于一次计数周期，无法恢复多次回绕。采样模式用于通用计时，不与 CUPTI 组合。

保留原生重放时，CUDA 的 `__cuda_graph_replay__` 只给出整次重放。部分 Vulkan 重放路径会因开启任务分析而改变。优先在 `kernel_profiler=False` 的独立运行中使用 `graph.submit(args, telemetry="timestamps").telemetry()`，检查 `gpu_timestamp_status`、`gpu_timestamp_scope`、`gpu_duration_ns` 与 `gpu_measurement_path_changed`。`summary` 模式不要求 GPU 时间戳。支持的执行域可以在创建时指定 `gpu_timing=True`，为个别提交传入 `sample_gpu=True`。用票据的 owner 和 sequence 关联结果，只在 `ready` 后读取时长。原生算法和外部 Provider 没有通用的逐任务完整性保证。

## 故障定位和分享

在可疑计算前后显式调用 `ti.algorithms.all_finite(velocity).assert_ok("velocity")` 或 `ti.algorithms.index_bounds_check(indices, lower=0, upper=n).assert_ok("neighbors")`。每次断言会读取一次计数，须在复用工作区前完成。错误给出检查条件、数量及可用的类型和范围，不定位首个坏元素。`debug=True`、`check_out_of_bound` 和 DSL 断言取决于后端支持，可能显著改变执行成本。Vulkan 可用 `ti.tools.vulkan_runtime_diagnostics()` 查看管线缓存来源，按需设置 `TI_VULKAN_VALIDATE_SPIRV=1` 或用 `ti.tools.export_vulkan_kernel(advance, x, directory="shader")` 单独导出敏感的实际特化。

传入 `ticket=ticket` 只读取 JIT 票据的 `program_domain` 和 `sequence`。重置后检查 `same_program`。不要用静态清单、同域或最近的序号推断失败操作。`collect_profiler=True` 可能首次暴露设备故障，此时报告刷新首错并在 `unavailable_reasons` 标明跳过的查询。原异常和分析器采集错误分开保留。

在 `except Exception as exc` 内、重置前调用 `ti.runtime.diagnostic_report(error=exc, tasks=tasks)`。请预先保存任务清单，编译失败时可省略。默认不查询分析器，不提交新任务。报告包含构建元数据、磁盘文件散列、可用设备能力、统计和首个致命错误。散列读取可能产生明显的文件 I/O。元数据可能来自缓存构建，应以实际加载路径所指文件的散列辅助核对。

异常保留底层消息，附注中的定义位置和观察阶段用于定位调用。`last_allocated_sequence` 只是分配进度，`first_fault` 的序号也可能只指向观察到错误的等待。致命故障后跳过设备查询，查看 `unavailable`。无法确认图形资源已安全退役时，Vulkan 会将相关所有者和分配器保留到进程结束。真实设备丢失后可能需要重启进程。

仅安装 Runtime 的用户可以对现有 `taichi_forge_runtime.aot.Runtime` 实例调用 `rt.diagnostic_report(artifact="model.tcm", error=exc)`。归档参数可省略，仅按文件计算大小与 SHA-256。C 用户可调用 `ti_get_runtime_fault_snapshot_ext` 和 `ti_get_completion_gpu_timing_ext`。原始 C 故障文本及 `ti.runtime.fault_snapshot()` 可能含应用信息。默认分享报告省略路径、任务名、用户标签和错误原文。`include_sensitive=True` 会添加可用名称、标识和消息。分享前仍应检查设备、标记和散列。独立的编译记录与 Shader 导出需要另外审阅。
