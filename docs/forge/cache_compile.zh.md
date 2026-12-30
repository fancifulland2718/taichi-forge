# 编译与缓存说明

> 适用范围：当前源码文档。请按安装版本核对[版本与安装说明](index.zh.md#版本与安装)。

Forge 将可安全复用的前端信息与各后端编译产物分离。目标是在不改变运行语义、不让某个后端覆
盖另一个后端 cache 的前提下，降低重复编译成本。

包含编译辅助和 CLI 入口的模块化 API 参考见 [Forge API 参考](forge_api_reference.zh.md)。

## 公开 API

| API | 用途 |
| --- | --- |
| `ti.compile_kernels(kernels)` | 在热循环前 materialize 并预编译 kernel。任务可为 kernel 或 `(kernel, args)` 对。 |
| `ti.parallel_compile(kernels)` | `compile_kernels(...)` 的别名。 |
| `ti.compile_profile()` | Python 和后端编译耗时 profiling 的 context manager。 |
| `ti cache warmup script.py [-- script_args]` | 强制开启 offline cache 跑一次脚本，写入磁盘 cache。 |
| `@ti.kernel(opt_level="fast"\|"balanced"\|"full")` | 单个 kernel 的 compile-tier 覆盖。 |
| `ti.init(compile_tier=...)` | Program 级 compile-tier 选择。 |

## 普通 GPU kernel 的默认 block 选择

CUDA/Vulkan 在编译期为常量范围或源码可证明上界的普通 range 循环选择 block，不需要开启 CompileIQ。
编译器从原有默认值开始，尝试按二分缩小到子组宽度；仅当更小的 block 仍能把全部
工作组铺在一轮计算单元上时才采用。它是静态启发式，不是 occupancy 测量或最优性保证。
例如设备有 128 个计算单元、子组宽度为 32 时，4096 次独立迭代可以从
32 个 128 线程工作组变成 128 个 32 线程工作组。较大范围不因此缩小或截断。

- CUDA 复用初始化阶段已查询的 SM 数量；Vulkan 使用已有子组属性，以及可用的
  `VK_NV_shader_sm_builtins` / `VK_AMD_shader_core_properties2` 属性查询。
  这些可选扩展只提供性能提示，不成为 shader 或部署包的功能要求。
- `ti.ndrange`、`ti.grouped`、降为 range 的 dense Field、内联及内部 helper 中的循环
  共用最终 task 分析。源码已有 `min/max` 等边界时，可在编译期计算动态范围的上界；
  例如 `ti.ndrange(ti.min(n, 64), 64)` 最多有 4096 次迭代，实际次数仍由 `n` 决定。
  任何可能的中间 i32 溢出都会阻止这项推导，后续裁剪不能掩盖溢出。
- 计算单元数量未知时，只缩小上界可放进单个 block 的短循环。未知动态 scalar/ndarray
  shape 保留 block，不按首次参数值猜测大小，不新增 shape 特化。已有 host range 的
  grid 裁剪仍独立工作；本项不更改运行时循环、参数求值或提交。
- 显式 `ti.loop_config(block_dim=...)`、任务策略和非默认全局 `default_gpu_block_dim`
  保留设置。kernel 优化配置未指定 block 时继续使用默认选择；完整逐 task 方案仅保留
  对应 task 的显式 workgroup，未指定的 task 仍可选择。已冻结代码不被改写，CPU 调度不变。
- 保留显式 block 不会关闭已有的空工作组裁剪或其他不改变其分组合同的编译优化。
  仅对能证明大量闲置线程的独立短循环输出冷阶段建议；不会因为启发式偏好不同就覆盖
  配置或声称严重性能问题。dense Field 降为 range 时也保留显式 block，不再按元素数裁小。
- 共享内存、屏障、物理线程索引、随机数、未知调用、TLS/BLS 和原子归约等保持原 block。
  “可删空工作组”本身不足以证明“可改 block”；后者有额外检查。
- JIT/Graph 使用当前设备的冷阶段提示。普通 portable AOT 清除生产设备的计算单元
  数量和子组提示，使用保守的可移植选择；显式任务方案仍由其自身几何配置控制。
  两种入口共用选择器，但不同有效编译请求可以产生不同几何。
- 选择结果同时进入后端代码和 task metadata。配置提示纳入编译缓存身份，旧缓存
  通过 schema 更新失效；不增加多版本候选产物，重放不查询设备、不重新决策。

可通过 `kernel.task_manifest(...)` 查看实际 block。编译阶段可用
`ti.compile_profile()` 中的 `cpp.ir.exec.select_default_gpu_block_size` 观察成本。
这项默认策略不读取 CompileIQ 调优记录，也不启用自动搜索。

CPU 仍使用原有线程池和连续内循环。对于分块算术可证明安全的静态范围，编译器裁掉
尾部空 chunk，保留有工作 chunk 的原有划分、`parallelize` 请求和 `serialize` 语义。
普通动态范围在每次执行时复用本次求出的边界，图回放和已准备的 AOT 调用也按当前值派发。
采用最小块长 512 且允许至少两块时，513 个元素只需两块。空范围跳过并行作业，
边界求值和其他任务仍有开销。存在独立的线程或块回调，或分块算术可能溢出时，
保留原有派发范围。`parallelize` 限制可用工作线程数，不保证每个线程都有工作。
旧参数 `loop_config(block_dim_adaptive=False)` 没有实际消费者，现于编译时提示已弃用，
不再修改无效的全局状态；CPU 用 `parallelize/serialize`，GPU 用 `block_dim`。

## 缓存复用规则

静态展开超限警告在本次前端转换结束时汇总，定位到展开源语句贡献最大的外层
`ti.static` 循环（包含其嵌套循环和内联函数），不再指向恰好越过阈值的 helper 语句。
计数只包含实际访问的源语句；失败编译报告的是失败前的部分计数，不代表原生 IR 大小。
这是诊断定位改进，不改变展开规则。两个警告阈值均为零时不进行计数。

开启 `offline_cache=True` 后，每个可缓存 kernel 完成编译便将完整 `.tic` 产物
通过同目录临时文件原子发布，不再等待 `ti.reset()` 或正常退出。索引仍在结束时合并，
新进程可以恢复尚未记入索引的完整产物；损坏文件会重新编译。写盘失败不会阻止运行，
但会失去对应缓存。此保证覆盖已成功发布的产物，不包括被中断的编译或断电持久性。

`ti.init()` 后可用 `ti.lang.impl.current_cfg().offline_cache_file_path` 查询生效路径。
`TI_OFFLINE_CACHE_FILE_PATH` 会生效，显式初始化参数优先；本轮未复现“环境路径返回空串”。
上述即时写盘修复尚未包含在发布的 0.7.0 包中，见 [F070-13](pending_fixes.zh.md)。

Forge 只复用在当前 program、arch、dtype、shape、layout 和 compile configuration 下安全的
数据。

- 同一 Python function source 在同一 program 生命周期内可复用 source-template parse 结果。
- 后端编译产物按后端和 compile configuration 区分 cache key。
- 切换后端不会复用另一个后端的 binary artifact。
- `ti.reset()` 会使 program-lifetime 前端状态失效。
- runtime 值不会通过 cache 复用，除非对应 API 明确把它视为稳定 metadata。

诊断前端行为时，可用 `TI_SOURCE_TEMPLATE_CACHE=0` 关闭 source template cache。

重复内联的 `ti.func` 调用会复用已解析 Python AST 的复制结构。每次展开仍分配独立的
AST 节点和子列表，递归展开与编译失败后的重试也相互隔离。全局变量、闭包 cell 每次
重新读取，静态 Python 回调仍在每次展开时执行。复制结构只保存语法，不保存 Field、
表达式或原生 IR 句柄。这项优化减少 AST 准备开销，尚未合并降级后的函数体，也不引入
设备函数调用；不增加函数大小或调用次数限制。`python.frontend.<name>.ast_parse`
计时项包含首次解析、复制结构构建，以及后续 AST 实例化。

### 内联函数 IR 复用

普通 JIT 默认在单次 kernel 编译中复用合格标量 `ti.func` 的前端 IR。
用 `ti.init(inline_ir_cache=False)` 或 `TI_INLINE_IR_CACHE=0` 可关闭。收益取决于
重复降级合格 helper 占总编译时间的比例；它不会缩小展开后的后端 IR。
上文的 AST 复制结构优化仍独立默认启用。
诊断时关闭 `TI_SOURCE_TEMPLATE_CACHE` 也会绕过 IR 复用。

第一版覆盖标量值参数与返回值、基本类型的静态参数与捕获值、局部计算和分支、静态循环，
以及部分数学 intrinsic。特化键区分参数类型、静态值与实时读取的捕获值。Python 回调、
资源访问、矩阵、运行时循环、递归和其他用户函数调用继续走普通展开路径；这些普通展开
内部调用的合格 helper 仍可受益。Python 常量返回值保留编译期语义。显式启用的静态展开
硬限制和 `auto_real_function` 保留现有路径。

合格函数体只降级一次，在 kernel AST 降级时复制独立局部变量并重绑定实参，随后进入
现有求导和 offload 流程，不引入设备函数调用。模板归原生 kernel 所有，随定义退休，
不进入 Python 源码缓存。即使关闭磁盘缓存，函数体内容也参与 kernel 缓存标识。
依赖函数按调用编号序列化，避免内存地址变化影响缓存标识或混淆不同调用顺序。
这减少重复前端工作，展开后的后端 IR 仍可能随调用次数增长；不新增大小或调用次数限制。

可通过 `ti.compile_profile()` 查看 `python.func.inline_ir_build:<name>` 和
`python.func.inline_ir_call:<name>`；前者包括模板准备和首次原生降级。应用开启前应在
目标后端对比冷编译与暖态运行表现。

### 大 kernel 的诊断

选择优化前先测真实应用 kernel。即使网格很小，单个顶点更新包含材质、接触、摩擦和
线搜索时，仍可能编译很慢。增加网格元素数量不一定增加编译代码量，静态展开与特化则可能。

分别记录前端 materialize、原生编译、首次调用加 `ti.sync()`，以及暖态执行。
首次调用可能包含 LLVM 到 PTX 的编译、CUDA driver module load 或 Vulkan pipeline
创建；只测 `ti.compile_kernels(...)` 会漏掉这些成本。compile profile 的父级计时包含
子级，不能重复相加。也应记录缓存配置：当前 Vulkan 实现的 `offline_cache=False`
不会关闭独立的 RHI pipeline cache。

对于重复内联，先确认是否出现 `inline_ir_build` / `inline_ir_call` 事件。包含矩阵与
资源的方法可能全程走普通展开，开启选项本身不代表已获得收益。

若重型函数体在 `ti.static(range(...))` 中重复出现，且不依赖编译期下标或 Python
副作用，可显式对照普通 `range(...)` 循环。这可能同时减少原生编译与驱动编译工作。
这是应用层的选择：Forge 不会自动改写静态循环，也不新增展开上限。须检查接受与拒绝
行为，并分别对比各后端暖态直接执行与 Graph。即使迭代顺序不变，生成代码变化也可能
改变浮点舍入。

稀疏网格散射也值得单独剖析：即使邻点模板很小，展开后也可能复制大量节点激活与原子
更新代码。可对照保持相同邻点、权重和边界检查的运行时循环。对于小型局部矩阵，显式
选择常量下标对应的元素，可避免取消展开后引入动态局部数组访问。

Forge 的快速编译档位不保证首次启动总耗时最短。较轻的 IR 管线可能把更多工作留给
LLVM 或设备驱动。调整优化默认值前应比较完整编译和加载路径；从源头减少重复代码，
可能同时降低两端成本。

在 `advanced_optimization=False` 且 `opt_level>0` 时，Forge 的 LLVM 管线在字段访问降级后
也会在每个基本块内执行局部值编号，复用类型、操作和操作数完全匹配的表达式及合格字段地址计算。该 pass 不对
读取或调用做值编号；控制流与未知副作用会阻断查找复用。定义与使用按顺序遍历，重复语句
按块批量删除，无需全局固定点循环或规模阈值，静态展开语义保持不变。清理后仍可能有
显著的后端与驱动成本。SPIR-V 后端不启用此 pass：触发本次优化的案例中，下游驱动成本
未呈现稳定收益。

## 推荐用法

重复仿真或渲染循环中，推荐在热循环前显式预编译：

```python
ti.init(arch=ti.cuda, compile_tier="balanced")

ti.compile_kernels([
    (step_kernel, (state,)),
    (render_kernel, (image,)),
])
```

Python `ti.init()`（包括打包安装）默认使用 `compile_tier="fast"` 与
`advanced_optimization=False`。显式初始化为 `balanced/full` 时，若没有单独覆盖
该开关，则开启高级 IR 优化。`full` 允许更多全局简化迭代，但不保证比 `balanced`
运行更快。也可以使用 `compile_tier="fast", advanced_optimization=True`，单独尝试
高级 IR 并保留 fast 后端策略。按工作负载选档、编译成本和数值边界见
[编译与高级优化权衡](compilation_tradeoffs.zh.md)。

## Metadata lock 生命周期

Offline-cache metadata 使用操作系统 advisory lock。对应的空 `.lock` 文件是持久文件，
正常退出后仍可能保留在 cache 目录中；文件存在不表示仍有进程持锁。owner 只在加载或
写回 metadata 时保持 OS 文件句柄，正常 unlock 与进程异常终止都会由操作系统释放所有权。
因此，后续进程可以直接复用异常进程留下的 lock 文件，不需要删除已编译 cache。

live process 持有 advisory lock 时，另一个进程会跳过本次 metadata load/dump 并报告
lock busy，不会把文件存在本身当作所有权。owner 正常退出或被强制终止后，下一个进程可以
直接取得同一个持久文件上的 lock。

该修改只影响 metadata coordination。compiled cache artifact 继续使用原有 exclusive
create 发布协议，两个 writer 不能无声覆盖同一 artifact。

Forge 进程仍在运行时不要手动删除 lock 文件。`ti cache clean -p <path>` 仍是要求 cache
空闲的显式维护命令，不再是恢复孤儿锁的必要步骤。

## 边界

- 缓存复用不是任意源码小改的增量编译器。如果代码改动改变 IR、specialization、dtype、shape、layout 或后端配置，受影响编译产物必须重建。
- 后端 native library 和 shader artifact 属于后端 cache 层，不属于前端 parse 层。
- 安全复用不能引入运行时性能亏损或旧语义。

## 本机缓存信任边界

使用当前账户私有的目录。Forge 检查目录和文件的归属、写权限及 Windows DACL，
拒绝链接，并在解码前核对已打开的文件。正常加载和无索引恢复均要求独立的本机编译记录，
位置为 `%LOCALAPPDATA%/.taichi-forge-local-builds` 或 `$HOME/.taichi-forge-local-builds`。
记录绑定绝对路径、后端、格式版本、键、LLVM 版本、长度和内容。请保持此目录私有，
勿随缓存恢复或分发。清除此目录后会重新编译。索引及同目录摘要无法证明来源。
目前没有外部签名信任链，共享和外部导入条目不予采用。路径不可信时从源码编译，
且不写回该目录。进程内复用无需再次检查文件系统。
