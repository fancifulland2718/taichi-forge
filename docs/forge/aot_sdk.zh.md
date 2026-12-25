# 独立 AOT SDK

独立 SDK 供 Python Runtime 和 C/C++ 应用加载已导出的数值模块。需要按包名导入 Python 定义时，使用包导出指南中的执行会话。[English](aot_sdk.en.md) · [按包导出](package_aot.zh.md) · [部署配置](aot_deployment_profiles.zh.md)

<a id="component-pairing"></a>

## 组件配套与版本

使用 ABI 相容的 Forge 前端、Python 扩展和原生 Runtime。分发与目标设备相符的模块、执行计划和 provider 依赖。独立 Runtime 拥有自己的资源。通过 `borrow_runtime()` 借用的 Runtime 与原 Program 共用生命周期。

升级到 0.7.3 时，若 Vulkan AOT 内核在同一次调用的同一线程内先写后读同一字段，请重新导出。
[0.7.3 版本配套](release_notes.zh.md#073) · [执行计划格式](../../taichi/aot/execution_plan.h) · [API 参考](forge_api_reference.zh.md)

## SDK 构建与安装

从源码构建时可以单独安装 C/C++ SDK。生产端通过 Forge Python 导出模块；
消费端链接 `TaichiForge::c_api`，无需导入 Python。CPU/CUDA 仍使用随 SDK
提供的 LLVM runtime 与编译器。这是一份完整 SDK，不是无编译器 runtime。

也可以构建不包含 LLVM、CUDA 和 Python 的 Vulkan-only SDK。在独立构建目录
使用以下选项，然后按下文构建 `taichi_c_api` 并安装 `TaichiSDK` 组件：

```sh
cmake -S . -B BUILD_VULKAN -DCMAKE_BUILD_TYPE=Release \
  -DTI_WITH_LLVM=OFF -DTI_WITH_CUDA=OFF -DTI_WITH_CUDA_TOOLKIT=OFF \
  -DTI_WITH_PYTHON=OFF -DTI_WITH_SPLIT_PYTHON_RUNTIME=OFF \
  -DTI_WITH_OPENGL=OFF -DTI_WITH_METAL=OFF -DTI_WITH_GGUI=OFF \
  -DTI_WITH_VULKAN=ON -DTI_WITH_C_API=ON \
  -DCMAKE_RUNTIME_OUTPUT_DIRECTORY=/absolute/path/BUILD_VULKAN/bin
```

输出路径需替换为该构建目录内的绝对路径，避免覆盖其他配置的二进制文件。
这个较小的 SDK 复用同一份 Vulkan AOT 产物和公共 C API。Windows x64 已验证
直接执行与普通 Graph 的前向、反向、dense field、固定结构数组、内存归属和
模块退休。构建仍包含 Forge 的部分编译器代码，也仍需要 Vulkan 驱动编译
pipeline；不提供 CPU/CUDA runtime，不扩展 native Graph 或稀疏部署的支持面。

使用已配置好且版本匹配的 Forge 构建目录：

```sh
cmake --build BUILD --target taichi_c_api
cmake --install BUILD --prefix SDK --component TaichiSDK
```

这个显式安装组件包含公共 C/C++ 头文件、C API 动态库及适用平台的导入库、
runtime bitcode、许可证、CMake package 和 `sdk_manifest.json`，不会在普通
wheel 安装中额外复制一份。清单记录 LLVM/CUDA/Vulkan 构建能力、LLVM 版本、
文件大小及 SHA256。源码 revision 对应 CMake 配置时刻，文件哈希标识实际安装内容。

需要同时承载 JIT 的 SDK 可以通过可选构建，将同一套 C API 放入 split
`taichi_runtime`，避免在 Python shim 之外分发第二份完整原生核心。在匹配的
Python 构建环境中执行：

```sh
cmake -S . -B BUILD -DTI_WITH_PYTHON=ON \
  -DTI_WITH_SPLIT_PYTHON_RUNTIME=ON -DTI_WITH_RUNTIME_C_API=ON \
  -DTI_WITH_C_API=OFF
cmake --build BUILD --target taichi_runtime taichi_python
cmake --install BUILD --prefix SDK --component TaichiSDK
```

消费端仍链接 `TaichiForge::c_api`；CMake package 选择 `taichi_runtime`，
清单通过 `native_library` 和 `build_features.runtime_c_api` 记录此配置。
构建匹配的 shim 和私有导出合同需要 Python，C/C++ 消费进程无需加载 Python。
`TI_WITH_RUNTIME_C_API` 在独立 CMake 配置中默认关闭，标准 Runtime wheel 构建
会开启它；此前构建的 wheel 可能没有这些入口。shim 与原生库必须配对。
通过 `TI_PREBUILT_PYTHON_RUNTIME_DIR` 单独构建 shim 时，对包含兼容 C API 的
runtime 同样启用 `TI_WITH_RUNTIME_C_API=ON`。这会编译 `borrow_runtime()` 绑定，
核心及 SDK 文件仍由 runtime 分发包持有；发行 shim 配置已启用此选项。
CPU host 分配、runtime 回调和结果缓冲由各自的 LLVM 执行器持有。独立 CPU
`Runtime` 可在另一个 CPU/CUDA/Vulkan JIT owner 执行 `ti.reset()` 后继续使用；
`borrow_runtime()` 则共享所属 JIT 执行器，并随该 owner 一起退休。
runtime 的 host 内存统计反映当前执行器，不计入独立 AOT owner 的分配。

## 加载与调用

使用 `taichi_forge_runtime.aot.Runtime` 选择后端，通过 `runtime.load_module(path)` 加载 TCM。使用 `module.kernel(name)(*args)` 或 `module.graph(name)(args_by_name)` 提交入口。在需要结果时等待完成，保留所有在途调用所依赖的绑定资源。`runtime.ndarray(dtype, shape)` 分配设备数组，`write` 和 `read_into` 在连续 Host 缓冲与数组之间同步传输。CPU/CUDA 可在开发时选择 `Runtime(arch, debug=True)` 检查已有设备断言。[执行域与完成票据](cuda_execution_domains.zh.md)

### 替换实例状态与归还工作区

保留 `module.component(name)` 返回的组件，为每个模型分别创建实例。每个实例独占
可写存储。同一运行时内，描述和尺寸匹配的存活稠密组可以共享已编译布局。
地址改变后仍须重新准备受影响的绑定。冷检查和加载后的组件都可以通过
`contract_sections("configuration", "host_resource_sets")` 复制指定且存在的顶层字段，
也可以通过 `input_sources()` 查询输入来源。

多个函数分别读取不同字段时，可以向它们传入同一份
`facts = component.contract_view()`。例如，读取 `facts["target"]` 和
`facts["compilation"]["input_sources"]` 可以跳过编译条目的解码。
冷检查和加载后的单组件、组件族均支持此映射。顶层和 `compilation` 下的键固定，
遍历键或检查键是否存在不会解码对应值。每个视图保留序列化快照和自己读取过的
分段副本。对副本的修改只在同一视图内可见。需要隔离的读者应各取一个视图。
需要完整可写字典时使用 `component.contract`。模块关闭后仍可读取已有视图，
视图不提供设备资源的访问权限。

连续扩容时，同一只读消费者可以为选定的组件保留一份视图。冷检查与加载后
的组件各用自己的视图。例如，组件发布了输入来源和名为 `snapshot` 的资源集合时，
可以一次取出这两项声明。

```python
facts = component.contract_view()
sources = facts["compilation"]["input_sources"]
names = tuple(facts["host_resource_sets"]["snapshot"])
```

将这些声明传给绑定新模型的函数。每次仍须从当前模型读取值和尺寸，
并校验配置。改选组件后重新取视图。视图会保留所有已解码的分段，
若只需要少量声明，可以在提取后释放视图。每次调用 `input_sources()`
会获得独立副本。冷检查视图的键经过排序，依赖产物原始顺序时请用该方法。

需要同步保存主机检查点时，可以直接使用已发布的资源集合。

```python
names = component.contract_view()["host_resource_sets"]["snapshot"]
saved = current.read_resources(names)
# 待目标实例的准备绑定退役后再恢复
same_layout.initialize(saved)
```

示例假定组件声明了 `snapshot`，且应用两侧的布局一致。只能读取已初始化、归实例
所有的稠密数组，同一数组的多个别名只能选一次。返回字典按选择顺序保存所给名称和
独立的紧排字节串，实例关闭后仍可读取。应用须安排好下载与写入的顺序，并在恢复
字节前确认形状和类型相容。扩容时可使用下方带检查的设备复制。

在独立 CUDA 运行时内，符合条件的多数组读取和初始化上传每批只等待一次先前工作。
小批量可合并同一分配内相邻的区间，主机暂存最多 1 MiB。旧运行库和带步长的成员
仍逐项传输。上传失败时目标可能已部分写入，应丢弃失败的候选实例，避免发布。

扩容时先初始化候选实例，按应用的回滚规则选择要保留的状态。下面两个实例由同一个
已加载组件创建，使用默认有序队列。

```python
from contextlib import closing

with candidate.prepare_copy_from(current, ["position", "velocity"]) as transfer:
    transfer.initialize()
    ticket = transfer.submit()
    if ticket is None:
        raise RuntimeError("State transfer was not submitted")
    with closing(ticket):
        ticket.wait()
```

在源状态最后一次更新后提交复制。复制成功后发布候选实例，再退役旧实例。
若提交或完成失败，保留旧实例并关闭候选实例。设备故障仍可能导致整个运行时失效。
复制直接写入目标，不提供回滚。关闭任一实例都会让复制调用退役，另一个实例上原有的
独立调用仍可使用。若使用独立执行域，两个实例的调用和复制须传入同一个
`execution_domain`。

发布后若 `old.close()` 失败，旧实例可能已释放部分存储。停止继续换代，保留新实例，
并保留旧实例本身用于清理。若运行时仍可用且故障可恢复，重试 `old.close()`，成功后
再清除待清理的引用。若外层对象在清理前就把自身标为已关闭，第二次关闭外层对象
可能跳过未完成的工作。不要复用旧别名、重新提交退役调用或重复迁移。
复制票据完成无法证明旧实例已成功退役。

即使复制成功，普通关闭仍可能等待无关工作。分开运行时可以缩小主机传输的等待范围，
但不保证设备资源独立退役。若试验进程隔离，各进程应拥有独立运行时和存储。
一并衡量启动、内存、通信、两路工作完成及清理的代价。

反复制作快照时，只要所选字段和绑定不变，每对源、目标实例只需准备一次复制调用。
更新源内容后再次提交复制即可。
在普通有序队列上，下次覆盖目标之前先提交读取它的调用。需要检查完成状态时等待票据。
票据只记录完成状态，无法保留旧快照的内容。

```python
from contextlib import ExitStack, closing

with ExitStack() as scope:
    copies = []
    for dst in (left, right):
        copy = scope.enter_context(dst.prepare_copy_from(current, ["position"]))
        copy.initialize()
        copies.append(copy)
    for _ in range(frame_count):
        advance.run()
        for copy, draw in zip(copies, (draw_left, draw_right)):
            with closing(copy.submit()) as ticket:
                ticket.wait()
            draw.run()
```

这里两个目标各有独立存储，所有调用都在同一普通队列上。逐帧关闭复制调用可能连带等待
无关执行域。可将复制调用保留到这对实例停止配合时。只替换一个目标时，重新绑定该目标的
复制和消费调用即可。关闭源实例会让两条旧复制调用都退役。重新绑定前应核对新尺寸。
每条存活的复制调用都保留源、目标和录制对象。宿主读回和实例退役仍可能扩大等待范围。

读者会加入或离开时，可用 [SnapshotCopies 示例](../../examples/aot_sdk/snapshot_copies.py)
管理复制绑定。将示例目录加入消费端导入路径即可。示例只用已有运行时接口，由一个宿主
提交循环驱动。下面每帧提供更新后的源实例和当前目标实例到消费调用的映射。

```python
from snapshot_copies import SnapshotCopies

with SnapshotCopies(["position"]) as copies:
    for source, readers in frames:
        copies.bind(source, readers)
        for dst, draw in readers.items():
            with copies.submit(dst) as ticket:
                ticket.wait()
            draw.run()
```

每次传入当前全部目标。调整顺序会保留原绑定。先准备新增绑定，再关闭退出的绑定，
换代时需为两者共存留出空间。若准备失败且清理成功，原实例有效时仍可用原绑定。
若清理失败，示例会阻止继续提交，应保留管理对象并重试 `copies.close()`。

示例不会关闭应用的实例。若要显式退役绑定后继续使用同一个实例，先移除对应目标，
或用 `copies.bind(source, ())` 清空整组，再于重新初始化后绑定。关闭实例仍会撤销
对应调用。字段选择不同的读者分组管理。投影可只选需要的字段，需要回滚状态的使用者
仍须保留完整发布集合。准备整组时不传输数据，后续多个目标的写入各自生效。

延迟读取时，可用同一示例中的 `SnapshotFrames` 预留一组固定且互相独立的目标。
下面两个源都能放入任一目标。每个绘制调用读取对应目标，写入各自的输出。
先消费第二帧，再读第一帧。

```python
from snapshot_copies import SnapshotFrames

with SnapshotFrames(["position"], [left, right]) as frames:
    with frames.capture(source) as first:
        first.wait()
        delayed = first.share()
    with delayed, frames.capture(updated) as second:
        second.wait()
        draw[second.destination].run()
        draw[delayed.destination].run()
```

每次捕获取得一份读取权，`share()` 为同一份数据增加一个读者。即使放弃读取，
也要显式关闭每个读者。等待只检查复制完成，仍保留读取权。关闭前须在同一普通队列
提交最后一次读取，后续写入就会排在该读取之后，无需等它执行完毕。主机访问期间
须保留读者。裸别名不会预留存储。不得通过别名写入、退役目标或改用其他队列。

没有空位时，`capture` 最多查询一份已放弃且提交最早的复制。仍无可用目标时
返回 `None`，无法预知余量时应先检查返回值再进入上下文。`wait=True` 可以等待
已交回的复制完成，不会等待其他读者交还帧。换源仍有准备和关闭调用的原有成本。
新帧只包含复制的前缀，较大目标的尾部可能保留旧值。提交或完成检查失败后停止发布，
释放读者并关闭管理对象，保留实例直到清理结束，丢弃可疑数据。示例不回滚写入，
也不决定舍弃哪些结果。

状态较多时，应用可以对已加载组件核验一次发布集合，直接使用集合里的资源名。
假设集合中除要保留的状态外，只有一个需求计数器需要保留新实例的初值。
只需按声明的属性路径（路径分段序列）解析该计数器。

```python
def state_names(component, set_name, demand_path):
    names = list(component.contract_view()["host_resource_sets"][set_name])
    names.remove(component.resource_name(demand_path))
    return tuple(names)
```

把返回值作为 `candidate.prepare_copy_from` 的第二个参数。计数器缺失时应在提交前
终止选择。仅在已加载组件、来源路径和迁移策略都相同时复用选择结果。
任一条件变化后重新核对发布集合。仅凭同名无法确认不同变体兼容。

仅能选择已初始化、归实例所有且紧密排列的数组，同一数组的多个别名只能选一次。
数据类型、元素形状、维数和后续各维长度必须相同。只有第一维可增长。新增尾部保留
初始化值，未选中的数组保持原值。交错排列的成员需要能处理步长的操作。
外借输入仍归原所有者管理，不能用该接口迁移。

多个 CUDA 执行域可读取同一份借用的组件 Field。编译器须能证明只读，且计划中
没有显式数组或加速结构参数。写入必须与所有存活读者有序。关闭调用可退役其使用关系，
只释放主机句柄时该关系仍保留至执行域退役。调用者仍须管理自行取得的原始别名。
主机传输仍会等待本运行时的先前工作。

在关闭调试并使用独立执行域的独立 CUDA 运行时中，新实例首次显式调用
`candidate.initialize(zero=[...])` 时，可以利用分配时的清零结果。
这要求私有 Dense 成员尚未被访问，且已验证其布局为连续紧排。
只有点名的成员计为已初始化。后续重置或同时提供数据的请求仍会实际写入。

关闭已准备的调用以结束其资源使用。此后关闭私有 Dense 实例时，可以只等待
普通路径上的工作和仍在使用该实例的操作，跳过无关执行域。通过 `resource()`
或 `borrow()` 暴露存储，或在 `release()` 后仍有使用未结束时，仍保留更广的等待。
原始别名的访问顺序由调用方负责。实际能否重叠取决于负载和设备。

给 `module.prepare_workspace_pool` 传入 `execution_domain=domain` 可让全部槽位
使用同一个已有执行域。每槽预留一个执行实例，并在借用前调用 `pool.initialize()`。
执行域暂时不能接收提交时，`lease.submit()` 抛出 `WorkspaceBusyError`，可以用原租约
重试或归还。先关闭池，再关闭所属执行域。不同池可以使用不同执行域，共享的可写参数
仍须由调用者安排顺序。

通过 `module.prepare_workspace_pool(...)` 借用的工作区在执行完成后仍由消费者持有。
消费后用 `release()` 归还，放弃结果可用 `discard()`，无须等待执行完成。
有空槽时 `acquire()` 不查询完成票据。无空槽时，它按提交顺序最多检查一个
未被其他线程认领的已放弃结果，即使放弃顺序相反也适用。没有可用槽位时抛出
`WorkspaceBusyError`。`acquire(wait=True)` 可等待已放弃的工作，始终保留消费者
仍在使用的结果。

### 统一位码的计算图与反向求导

在 `Module(artifact_format="unified-bitcode-library")` 中用 `add_graph()` 导出经典计算图。
`module.graph(name)` 从当前模块解析图中各个内核，可按名称绑定或预备执行。
嵌套 ArgPack 中数组的梯度由 `graph.argpack(..., gradients=...)` 绑定，其余梯度由
`graph.run(..., gradients=...)` 或 `graph.prepare(..., gradients=...)` 传入。
反向内核使用显式 ndarray 梯度，仍须遵守 JIT 的求导规则。统一位码尚不能保存
field 的伴随节点关系，涉及 field 的反向核请使用支持该场景的原生目标格式。

升级时请重新导出含 `needs_grad=True` 的旧统一位码入口，包括仅用于正向的入口。
旧签名没有区分正反向，Runtime 无法从用户指定的别名恢复求导模式。
新反向入口要求配套 Runtime，旧版会在读取内核时拒绝该入口。普通无梯度内核的格式保持不变。

### 经典计算图的值与图像绑定

用 `Module.add_graph()` 导出的图可在 `graph.run()` 和 `graph.bind()` 中按参数名传入矩阵、向量。
例如 `graph.run({"r": ((0., -1.), (1., 0.)), "d": (2., 3.), "dst": dst})`。
嵌套元组和列表须与导出形状一致。也可用 `graph.value("r", rotation)` 预编码矩阵。
绑定时复制值，原地修改列表不会改变已绑定的计算。更换变换参数时重新绑定。

采样纹理可用同一运行库的 `image/sampled` 资源。借用执行器时，
`runtime.import_texture(texture)` 可直接绑定已有 JIT 纹理。更新同一张纹理的像素后，
下一次调用可以复用原预绑定。保持源资源存活，按照所属执行器的顺序提交上传和采样。

CUDA 上，`Module.add_execution_plan()` 的 `source_bindings` 可传入固定容量的二维
`TextureCollection`。在 `resource_bindings` 中为每张不同的图像提供初始化输入，多级图像
使用 `pixels_0`、`pixels_1` 等端口。Runtime 初始化全部层级，按有序图像引用重建设备表。
重复槽位可以共享同一图像。借入 CUDA 图像也需要在准备集合消费前完成全部层级的初始化。

Vulkan 上，四成员、二维的 `TextureCollection` 需要在导出时声明
`caps=["spirv_has_sampled_image_array_non_uniform_indexing", "max_sampled_texture_collection_size=4"]`。
图记录维数与容量。绑定时按 `image_0` 到 `image_3` 指定同一运行库中的采样图像，
顺序或成员改变时用新集合重新绑定。

```python
table = runtime.native_resource(
    "image", "collection",
    parameters={"dimensions": 2, "image_count": 4},
    bindings={f"image_{i}": image for i, image in enumerate(images)},
)
graph = module.graph("draw")
with graph.bind({"t": table, "dst": dst}).prepare() as draw:
    draw.run()
    runtime.wait()
```

### Vulkan buffer 命令序列

`Module.add_execution_plan()` 将 `ti.graph.VulkanBufferCommandRecording`
重建为 `vulkan_rhi/buffer_commands@1`。使用
`runtime.native_operation_capabilities("vulkan_buffer_commands")` 查询工厂：
具备该能力的 Vulkan runtime 返回 `vulkan_inline`，CPU/CUDA 不报告执行模式。

参数包含 `buffer_count` 和非空 `commands` 列表，绑定为 `buffer_0` 至
`buffer_{buffer_count-1}`。命令按原顺序保存，以 buffer 索引引用操作数：

- `fill_u32`：`destination`、`bytes`、`value`（uint32 位模式），可选字节偏移
  `destination_offset`。
- `copy`：`destination`、`source`、`bytes`，可选字节偏移
  `destination_offset`、`source_offset`。
- `buffer_barrier`：`destination`，覆盖对应 buffer。
- `memory_barrier`：无操作数。仅有 memory barrier 的序列不需要 buffer 绑定。

传输范围必须非空、按4字节对齐，并位于紧凑绑定窗口内。准备阶段检查设备身份、
真实 transfer usage 和 copy 物理重叠，含不同导入包装的别名。不同命令可以有意
复用存储，显式 barrier 保留原顺序语义。不设置人为命令条数上限，重复执行不重新
解析存储或回读 host。原生命令列表占 host 内存；`workspace_bytes == 0` 表示没有
私有设备 scratch，不代表 runtime 总内存为零。

### cuSOLVERDn 保留式 Cholesky recording

CUDA 注册表提供 `cusolverdn/cholesky_plan` v1 资源及 `cusolverdn/cholesky` v1 操作。
通过 `runtime.configure_provider("cusolverdn", adapter_path=adapter, library_path=vendor)`
配置公共 adapter；准备前可 probe `cusolverdn_cholesky`，其组合能力为 `cuda_ordered`。
CPU/Vulkan 不提供该操作工厂。

[外部硬件 provider](external_hardware_providers.zh.md)
