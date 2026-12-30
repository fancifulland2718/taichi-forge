# 按包定义导出 AOT

[English](package_aot.en.md) · [独立 AOT SDK](aot_sdk.zh.md)

从已有的 Python 数值定义导出可分发的库。生产机使用 Forge 前端，应用可以使用配套 Runtime 独立运行。支持范围取决于入口所需的资源布局、设备操作和 provider。

## 资源声明与存储视图

当前源码支持 `ti.ResourceScope(self)` 和 `ti.ndarray_view(field)`。
也可用 `from taichi_forge import ResourceScope as Scope, ndarray_view as view`，
在 Host 代码中直接调用 `Scope(self)` 与 `view(field)`。旧写法
`ti.experimental.ResourceScope` 和 `ti.experimental.ndarray_view` 保持兼容。
导出器按调用识别资源，不能把构造函数本身返回给独立 Runtime。此处的视图只接受
整块存储，切片和访问模式参数的使用范围见[存储视图](storage_views.zh.md)。

`scope.static` 声明时仍需提供域内值。对同一对象上的布尔或 i32 静态条件，
如果导出器能证明某个属性的所有读取都受相同条件控制，Prepare 只在条件成立时
读取并校验该属性。例如，只有 `if ti.static(self.mode == 1)` 内部使用了
`self.child`，则切换到其他模式后可不再提供 `child`。切回模式 1 时，
缺失或越界仍会报错。已绑定的 Graph 保留绑定时的快照。

这类包使用定义包格式 107，需要支持该格式的 Runtime。条件包括直接布尔判断、
取反以及与布尔或整数常量的等值、不等值比较。涉及动态属性查找、不同的
读取条件或无法证明的调用关系时，请保留原声明的属性。

## 从一个数值模块到实际调用

生产机需要支持按定义导出的 Forge 前端和配套 Runtime。将下面的普通 Kernel 保存为 `src/small_engine.py`。

```python
import taichi_forge as ti


@ti.kernel
def twice(x: ti.i32) -> ti.i32:
    return 2 * x
```

**Produce（构建时导出）。** 在生产进程中将 `src` 加入 Python 模块搜索路径，从项目目录运行以下代码。每次构建都使用 `src` 以外的新输出目录。通用格式默认允许 x64、CUDA 和 Vulkan 消费。

```python
import small_engine
import taichi_forge as ti

ti.aot.export_package(
    small_engine, "dist/small-engine", artifact_format="unified-bitcode-library",
    build_cache="build/producer-cache",
)
```

要导出**单后端包**，将通用格式参数换成 `arch="cuda", artifact_format="cuda-bitcode-library"`、`arch="x64"` 或 `arch="vulkan"`。在**通用包**模式下指定 `arch` 可以限制允许消费的设备。包中保存可移植数值代码和相容的共享 helper，prepare 根据实际设备生成可执行代码。使用设备专有操作的入口仍需要相应能力和 provider。

目标限定格式及旧名称映射见[产物格式指南](aot_deployment_profiles.zh.md)。CPU bitcode 区分 `x64`（x86-64）与 `arm64`；`cpu` 仍表示本机架构。

通用包可以将同一定义的多个变体放进一个压缩块。使用这种存储方式的包需要能读取统一 LLVM 索引 v3 的 Forge Runtime。Runtime 在需要某个入口的代码时才解压对应块，每个变体保留自己的内容哈希。

交付时保留整个输出目录。`code.tcm` 保存数值代码和执行合同，`host/` 保存构造与调度用的可读 Python，`package.json` 记录导入名、入口映射和产物身份。导出器写出的其他资产也随包分发。部署环境单独安装兼容的 Forge Runtime。

要复用设备编译对象，请将离线缓存和本地编译记录保存在当前用户的专用目录中。
仅将 `build_cache` 指向新目录不会改变设备对象的位置。若父目录允许其他用户
替换缓存，原生层会拒绝复用，导出器会重新编译缺失的内容。整组静态配置命中时
按记录直接选取对象。整组记录不可用时，逐个候选核对依赖。检查增量效果时，
可开启 `TI_AOT_BUILD_LOG=1`，查看按设备导出时 `restored native capture objects`
的成功次数和尝试次数。这里仅统计直接恢复的捕获对象，整包复用和重新链接另计。

增量导出时保留上一次成功输出，并选择新的输出目录。支持增量的格式默认使用已配置的离线缓存。指定 `build_cache` 目录可选择生产工作区，传入 `None` 可关闭本次导出的包级缓存。缓存留在构建机。

统一库在指定 `source_root` 且启用目录缓存时，默认用上次成功的构建记录选择工作范围。源码树、编译工具链和请求一致时可直接恢复定义包。变动后优先更新受影响的函数和入口。完整导出的独立子包即使增删了模块，也可以单独重建并重链接。跨包共享依赖或资源变化可能需要重新解析更多声明。设置 `TI_AOT_BUILD_LOG=1` 可以核对选择范围和各阶段耗时。

切换配置时，每种配置分别保留一份输出目录。冻结索引会查找最近一次构建及最多三份更早的记录，校验目标目录，或边校验文件摘要边将保留的输出复制到新目录。索引保存构建元数据和生产记录，无法单独恢复已删除的输出。淘汰记录时保留应用目录。局部修改仍以上一次发布的结果为基线。

生产端保留完整的当前声明文件。发布新构建时，对至少 1 MiB 的旧声明，索引可以引用保留文件中逐字节相同的片段，单独保存其余内容，仅在节省空间时采用。整包命中无需展开这些记录。切换后首次编辑可能需要恢复声明并按构建记录校验摘要。引用丢失或损坏时放弃这条复用路径。淘汰文件前，索引会先恢复仍需保留且直接引用它的记录。这些文件仅留在构建缓存中。

直接导出适用于构建输入由源码树和当前 Forge 工具链确定的项目。将缓存和产物放在源码树外。依赖其他配置、外部安装或生成器时，使用下方显式配方声明这些输入。

冻结缓存忽略临时目录变量 `TEMP`、`TMP`、`TMPDIR` 和标准流编码 `PYTHONIOENCODING`，子进程仍继承这些设置。若项目用这些值决定生成内容，请通过配方的 `settings` 显式声明，并将所读文件列入 `inputs`。

创建缓存后，若只在 `sys.path` 开头加入一次已声明的 `source_root`，统一库请求与先加路径再创建缓存等价。导入前的配方检查仍使用初始路径，实际编译进程的搜索顺序、目标、能力和编译选项仍参与请求匹配。

可重现的冻结配方可以在导入前端前复用整份定义目录。每次构建创建 `taichi_forge_build.FrozenBuildCache(cache_dir, inputs=[...], toolchain=[...], settings=...)`，声明生产者实际读取的源码、配置和外部文件。先调用 `reuse(output)`，未命中时沿正常导出器写入新目录，成功后调用 `record(destination)`。保留上次的完整目录，即可恢复到其他目的地。只在组 wheel 时用到的示例和指南可以单独更新。

使用第 2 版公开 Python Host wheel 配方时，冻结构建核对输入后可调用 `cache.public_host_wheel(staged_spec, fresh_output_dir)`，返回用于最终装配的 wheel 路径。把 wheel 配方、项目元数据、示例和指南放在同一个私有暂存目录，声明的 Python 模块源码放在该目录之外。仅修改数值定义时可复用已验证的 Host wheel。公开模块、示例、配方或声明的工具链发生变化时，会重新打包。

统一 LLVM 库可以直接把确定性配方传给导出器。每次请求创建一份配方，保留上次成功输出，并选择新的输出目录。

```python
from taichi_forge_build import FrozenBuildCache

recipe = FrozenBuildCache.for_unified(".cache/producer", src, inputs=[config],
                                      settings=build_settings)
ti.aot.export_package(modules, destination, source_root=src,
                      artifact_format="unified-bitcode-library", build_cache=recipe)
```

缓存目录应放在源码和工具链目录之外。生产导出建议在源码树外用 `python -m venv .producer` 创建专用环境，用其中的 Python 安装项目所需的构建依赖并运行导出脚本。若启用 `--system-site-packages`，每次输入扫描都会遍历共享安装目录。

Forge 自动跟踪解释器、Forge 安装、可见的 `site-packages`、显式的 `PYTHONPATH` 路径，以及 `.pth` 文件用路径行加入导入范围的目录或归档。可编辑安装也可能通过 `.pth` 中的 Python 语句或自定义导入器定位外部源码。若构建依赖这种安装，应把相应源码目录加入 `toolchain`。构建脚本从受跟踪目录之外读取的数据文件应放入 `inputs`。若缓存落在受跟踪目录内，这个方法返回 `None`，仍可执行普通导出。

导出器会核对本次请求的入口、目标、能力和编译选项。共享计算可以写成模块级的普通 `@ti.func`，例如 `step(alpha: ti.f32) -> ti.f32` 返回 `alpha * 0.5`。当统一库独立保存这个函数并记录了调用处的类型时，修改系数只需为每种实际签名编译一份新实现，所有调用入口都可复用。增量导出时新加的独立 Kernel 也可以成为第一个调用者。这次生成的包可直接用作下次修改的基线。

例如，`geometry` 已有独立编译的 `point`，现在 `sampling` 中的一个模块级 Kernel 也要用它。在该文件中单独写一行 `from geometry import point as make_point`，并在 Kernel 中调用 `make_point`。当导出涉及的模块集合不变、该绑定仅供改动的独立 Kernel 使用且类型化调用可核实时，加入或撤回这行导入及其调用可以只重建这些入口。导出器会重新核对源码导入关系。可通过 `consumers("geometry.point")` 查询当前使用该实现的入口。其他声明也读取这个名字、调用已内联或依赖证据缺失时，可能需要扩大重建范围。

构建缓存只需为本次导出访问的源码和投影的 Host 模块建立局部重链接所需的声明记录。输入校验仍覆盖配方声明的完整范围。修改包外的输入文件也可能使旧结果失效。

对于读取 `self` 字段的设备方法，隐含的资源参数也是调用接口的一部分。统一库独立保存的 `@ti.func` 或 `@ti.real_func` 方法若只改受支持的浮点系数，可以按已有参数、返回类型和字段绑定重编函数体，再重链接已有入口。更换所读字段或改变返回类型时，生产器会重新处理受影响的调用。

独立修改算术表达式时，调用方代码及其原始导入标识可以保持不变。请通过 `implementations` 查询实际选用的函数体。只有确认所有导入该函数体的入口都已改用其他实现，链接器才会省去原函数体。撤销公式改动时可以重新写入原函数体，无需重编这些入口。冷建可能为相同计算生成不同的调用方符号。资源变化或纯计算证明失效时，生产器会重新检查受影响的调用方。旧调用全部被替换且新调用均有类型证据后，后续修改可以恢复独立编译。

输入或返回类型改变，以及修改已内联到调用者中的函数，都可能需要重建受影响的入口。修改类方法 Kernel 时可沿用已记录的接收对象和模板绑定。资源声明或模板选择改变时可能需要完整构建。如果配方已固定整次调用，可以在导入引擎前先调用 `recipe.reuse(previous_output)`。未命中时，把同一配方交给导出器写入新目录。若配方使用数值函数的源码文本或注解来配置其他入口，此类修改应传入普通缓存目录。

Host 循环可以用不可变元组列出模板参数的合法组合。例如，若 `scale` 和 `negate` 是模板参数、`x` 是普通标量，下面的调用只声明两种组合。

```python
def collect(self, x):
    result = []
    for row in ((2, True), (3, False), (2, True)):
        scale, negate = row
        result.append(self.evaluate(x, scale, negate))
    return result
```

三次调用保持原顺序。直接转发整行给 Host 方法后，可按相同长度解包或用固定下标取值。若没有其他调用声明 `(2, False)`，包会拒绝该组合。把两行的布尔值对调会改变可调用范围，即使每列的取值集合没有变化。多个合法组合可以复用同一数值实现。

若只把 Host 方法中的 `self.evaluate(5, 2, True)` 改成 `self.evaluate(7, 2, True)`，增量导出可以只更新 Host 和来源记录。导出器先验证旧包，将旧字面量代回后比对整个模块的语法树，再按参数名核对每个已发布实现中的普通标量类型。位置实参和关键字实参都适用。修改模板值、接收对象不明确或实现间参数类型不一致时，导出器会重新检查声明。

同一次修改可以跨越多个公开入口。对已在包内且模块清单不变的源码文件，统一库可以一起重建改动模块及引用其编译期绑定的模块。生产统计中的 `rebuilt_modules` 列出所选模块。只有 Host 投影变化时，沿用完整的 `code.tcm`。局部结果可以没有数值入口，完整包仍需包含可用的 Kernel。共享存储、跨模块分派或导入范围改变且无法局部重链接时，仍可使用完整的生产流程。

统一包配方可通过 `wheel_sources=("scene/loader.py",)` 标明从同一源码树发行的公开 Python 文件。适用条件是，文件在导出定义闭包之外时，仅 wheel 装配读取其源码。Host wheel 跟踪文件内容。数值导出跟踪文件增删，在导出闭包引用该模块时也跟踪内容。构建脚本直接读取的文件，包括动态读取的配置文件，应列入 `inputs`。

统一包、CPU bitcode 包和 Vulkan 包都可以复用已有的静态配置分支。条件是上次构建留下了每次访问的完整捕获记录。再次导出时，produce 用当前入口、helper 和资源布局核对记录，连同某个分支缺少必需资源的原因一起检查。记录缺失或依赖改变时，重新探索这组配置。统一包还可复用相应的 Host 绑定。连续修改源码或命中整包缓存后，构建机都可继续使用这些记录。

**查看编译进度。** 在 PowerShell 设置 `$env:TI_AOT_BUILD_LOG = "1"`，或在 shell 设置 `export TI_AOT_BUILD_LOG=1`，再运行原构建命令。进度实时写到标准错误流，可用 `2> build.log` 留存。默认关闭，切换日志开关可沿用同一份冻结构建缓存。

整包命中时会显示 `up to date`。局部重建会列出受影响的定义。如果热构建仍需处理全部声明，会显示 `full declaration scope`。每个数值定义都显示当前源模块序号、它在该模块待处理定义中的序号，以及用时。一个定义可能展开成许多配置，因此不能用序号估算剩余时间。统一包还区分三种结果：`restored` 是在捕获前恢复的根数，`native-reused` 是捕获后复用原生代码的根数，`emitted` 是新编译的根数。外层请求时间已包含 worker；逐入口时间已包含在数值构建阶段内。

**Prepare（消费时准备）和 perform（执行）。** 在项目目录启动新进程，使导出的包可用。调用脚本也要用 Forge JIT 时，在导入数值模块之前选择混合模式。

混合模式下，保留的 Host 代码可以使用当前 Program 的 GGUI 窗口、布局和输入接口。窗口创建、事件、绘制和销毁留在主线程，后台线程可通过借用的 Runtime 提交或等待。退出前先停止并回收后台线程。独立 AOT 模式即使安装了前端也不提供桌面窗口，请使用离屏渲染。

仿真器长期运行、视图短期使用时，可在加载的包上创建 `scope = package.storage_scope()`，用 `with scope.capture():` 包住视图构造和后续专属分配。保留的 Host 函数可通过 `getattr(ti, "package_storage_scope", None)` 取得相同的工厂。它记录当前上下文中新分配的包内 Field 和 ndarray。共享资源应在范围外分配。先停止使用这些缓冲区并回收相应 Graph，再调用 `scope.close()`。关闭时对这一组资源统一等待一次，清理相关调用绑定和存储，其他对象与模块仍可继续使用。

默认的 `package.dense_storage_snapshot()` 包含包内所有存活的 Dense 根。仿真需要独立核对存储时，先用包快照 `baseline` 调用 `scope.check_empty(baseline)`，再开始捕获。之后用 `package.dense_storage_snapshot(exclude_scopes=(scope,))` 核对仿真存储。仅指定范围捕获的根会被排除，其他包的范围会被拒绝。关闭视图时释放其存储，仿真的冻结基线保持不变。

```python
import taichi_forge as ti

ti.init(arch=ti.cpu, execution_mode="hybrid", aot_package_paths=["dist/small-engine"])
from small_engine import twice

assert twice(7) == 14
ti.reset()
```

独立 Python 应用只需安装 Runtime，使用同一份包，按原模块名导入。

```python
from taichi_forge_runtime import ExecutionSession

with ExecutionSession(mode="aot", arch="x64", package_paths=["dist/small-engine"]):
    from small_engine import twice

    assert twice(9) == 18
```

这两种调用都会为符合条件的入口自动准备。Prepare 绑定实例资源，按已知维度和布局特化，生成设备可执行代码。Perform 使用当次实参和数组内容提交计算。评估用户成本时，分别测量含 prepare 的首次使用和暖态调用至设备完成的时间。Produce 导出时间单列为构建成本。

统一库只把内核实际读取的数组维度和显式选定、受支持的整数标量用于代码特化。Vulkan 按特化后各个任务读取的布局值复用代码。例如，固定分支后，改变已裁剪分支中数组的行宽可以沿用已有代码。仍需绑定完整签名，各实例的存储和图资源保持独立。

启用 `fast_math` 时，CUDA 和 Vulkan 的 Prepare 可以先用已绑定的整数判断分支，再内联其中的大型辅助函数。例如，固定开关关闭某个计算步骤后，Prepare 仍会校验依赖，但可以跳过展开这段计算。开关若由运行时传入，两个分支及各自的写入都必须保留。

数值策略取自导出时记录的签名。启用 `fast_math` 时，内联顺序的变化可能让设备编译器重新组合求和项，或将乘法和加法融合。例如，即使点积使用相同的分量，舍入结果也可能不同。颜色通道的值若跨过量化边界，转换后的整数也会变化。如果计算依赖乘积单独舍入，请在导出时设置 `fast_math=False`。严格浮点和精确乘积路径保留原有内联顺序。

独立 Runtime 在 Vulkan 上默认使用 Forge 离线缓存。运行前可用 `TI_OFFLINE_CACHE_FILE_PATH` 指定本机缓存目录，或用 `TI_OFFLINE_CACHE=0` 关闭。借用 Runtime 时沿用已初始化的 Program 设置。只有具备持久身份的内核能跨进程复用设备代码。更换数组、重新绑定偏移或重建图时仍会准备当前实例。

独立 CPU 和 CUDA Runtime 默认只在进程内复用 Forge 编译结果。需要跨进程复用时，在创建运行时前同时设置 `TI_OFFLINE_CACHE=1` 和 `TI_OFFLINE_CACHE_FILE_PATH`，为每个应用指定独立、可信且可写的本机目录。可删除该目录后从交付包重新准备。该目录包含可执行的编译结果，完整性摘要只用于检测损坏和错放，不能认证写入者。

统一库每次打开仍要核验新载荷和所选入口的依赖。不可变包中输入完整、无实例存储依赖的入口，可跨发布目录复用 LLVM 位码和以下注册阶段的编译结果。

- CPU 缓存未链接的目标代码，匹配主机特性后在当前进程解析符号并重定位。
- CUDA 缓存 LLVM 为当前目标和指令集特性生成的 PTX。每次仍在当前设备上选择后续编译方式、加载驱动模块和绑定资源。驱动缓存独立管理，关闭或清空时仍可能需要重新编译 PTX。实验性的精确乘积路径跳过此项 Forge 缓存。

缓存键包含实际选中的实现、签名、已特化的事实、有效编译配置、目标与工具链信息。未绑定为常量的数值仍由本次提交提供。实例、资源绑定与执行句柄在本进程内创建。新记录在独立运行时正常关闭时一次写入，提前退出可能需要重新编译。调试、可变目录或不满足条件的入口继续走原路径。消费缓存独立于 `code.tcm` 和生产机缓存。

对于不可变包中不依赖 SNode 存储、没有缺省资源的 Vulkan 入口，Prepare 可以沿选定的辅助函数调用关系汇总形状、布局和步幅访问。每次加载仍核验根与所用辅助函数的内容。可直接确定访问关系时，先查询已有设备代码，未命中才内联并恢复数值 IR。无法解析的转发或裸指针访问继续使用完整读取路径。

多源码根、目标设备能力及增量导出的细节见[生产与消费](#生产与消费)。

## 生产与消费

### 检索和交付统一库

指定 `source_root` 的统一应用库直接生成第 5 版索引目录。未指定应用源码目录的统一库使用第 4 版索引目录。交付整个目录并使用匹配的 Runtime。AOT 执行会话中的普通导入和显式加载都使用这个目录。已有第 2 版目录仍可打开或迁移。

统一库格式的两种拼写共用生产、索引和增量记录。`export_package` 仍返回逻辑清单，文件列表包含各分区对象。只打包文件时设置 `files_only=True`，可跳过定义展开。只需要小型描述文件时可调用 `taichi_forge_build.export_indexed_library`。

```python
import small_engine
import taichi_forge as ti

ti.aot.export_package(
    small_engine, "dist/indexed", source_root="src",
    arch=["x64"], build_cache="build/indexed-cache",
    artifact_format="unified-bitcode-library", files_only=True,
)
```

修改后在新进程中使用同一缓存和新的输出路径。保留之前的输出目录，以便校验后复用整包。若还有其他配方输入，使用 `FrozenBuildCache.for_unified` 声明。仅修改 Host 调用实参时，可能只需更新 Host 文件和来源记录。类型兼容的函数改动可以更新归档和来源记录，保留调用入口的定义。绑定改变时可能需要重编调用方。局部编译可使用临时统一库切片。局部更新不成立时，生产端可回退到完整构建。设置 `TI_AOT_BUILD_LOG=1` 可以区分这些路径。

**迁移旧包。** 已有完整的第 2 版统一库时，也可以直接从它发布索引库。保留原目录用于对照和回退。

```python
from taichi_forge_build import publish_indexed_library

publish_indexed_library("dist/small-engine", "dist/indexed")
```

交付时保留整个新目录，包括 `catalog.json`、`objects/`、`host/` 和 `code.tcm`。使用支持相应索引版本的 Runtime，仍然通过 `load_package(runtime, "dist/indexed")` 上下文加载。已有统一库可直接加载。旧版 Runtime 和直接解析原清单的工具可继续使用原目录。

在打开设备前也能查询入口。

打开 `catalog.json` 即可按模块、类、方法或函数浏览。方法与函数的 `variants` 是关联的物理入口数，多个类可以共享同一入口。`id` 仅用于本包内的引用。跨版本检索请使用限定名。`browse` 只需描述文件和目录。调用 `trace` 时才读取实现和准入信息。

目录按声明的输入族归并具体所有者。类上的 `inputs` 表示具体所有者数量。用 `library.input_bindings(class_name)` 取得输入记录，再把所选记录的 `owner` 传给 `trace` 查看对应布局。同一方法在多个输入下共享的物理符号只计一次。

```python
from taichi_forge_runtime.aot import open_indexed_library

library = open_indexed_library("dist/indexed")
print(library.browse()["exports"])
print(library.browse("small_engine"))
entry = library.trace("small_engine.twice", "x64")
print(entry["implementations"], entry["contracts"])
```

查询方法时可以通过 `owner=` 指定具体的所有者声明，查看目标设备上的布局、提供者路径和字段组。每个逻辑入口按完整捕获路径查询自己的绑定，区分不同的子对象和参数传入的所有者。路径有歧义时保留未解析状态。动态绑定或外部提供的资源可能缺少对应声明。实际输入和资源是否存在仍由准备阶段检查。`source_consumers(qualified_name)` 按源码版本返回已记录的依赖者，`consumers(qualified_name)` 返回归档中记录的类型化调用关系。源码依赖可能已内联或没有单独的实现记录。替换类型化实现后，入口仍可能保留原来的源码观测。实际采用的函数体以 `implementations` 中的 `selected` 摘要为准。两种查询都不能单独证明允许复用。

在 `implementations`、`trace` 或 `storage` 中传入 `symbol=`，可以只查该定义下的一个物理变体。下面取第一个符号演示检索。实际分派仍取决于调用输入。查询会保留该变体的逻辑别名和关联的选择规则。

```python
name = "small_engine.twice"
symbol = next(iter(library.implementations(name)))
detail = library.trace(name, "x64", symbol=symbol)
storage = library.storage(name, symbol=symbol)
print(storage["imports"], storage["unindexed"])
print(sum(record["size"] for record in storage["records"].values()))
```

有原生捕获证据时，生产端为每个独立的数值根记录一份导入单元集合。`storage` 沿集合检索，并按符号应用当前类型化替换。`unindexed` 列出没有导入记录的符号，旧包中也可能出现这种情况。此时只能定位根和已有记录的类型化调用。仅凭空的导入列表无法断定该入口没有依赖。

上例把 `code.tcm` 中的本地记录按物理位置去重，计算包含本地文件头和压缩数据的字节数。多个单元可能共用一个块。结果不含归档目录、契约、资源和 Host 文件。首次查询仍会校验完整归档。单独抽取这些区间无法执行入口。

共享契约另行计量。`contract_imports` 按物理符号列出外部契约记录，空列表表示全部内联，缺少符号表示未记录引用。对 `contract_records` 中的 `size` 求和得到去重后的外部契约字节数，不含入口文档所在的块。重链接用同一份引用判断哪些共享契约仍需保留。只有未改动的入口按相同顺序完整覆盖原块时，才直接复制该块。缺少引用证据时从旧入口文档恢复。

### 一个发行包提供多个公开模块

位置参数指定从哪些模块发现源码。通过 `distribution` 声明公开接口后，给定同一份闭包，调换或重复这些起点不影响默认入口。可以公开从其他起点发现的模块。以下示例假定 `src` 中有两个独立模块，`solver` 定义 `Counter.read` 数值方法，`sampling` 定义采样入口。

```python
import taichi_forge as ti

ti.aot.export_package(
    ["sampling", "solver"], "dist/engine", source_root="src",
    arch=["x64", "cuda"], artifact_format="unified-bitcode-library",
    distribution={
        "name": "example.engine",
        "default": "engine.solve",
        "exports": {
            "engine.solve": "solver",
            "engine.sample": "sampling",
            "legacy.solve": "solver",
        },
    },
)
```

显式发行可传源码树内的模块名，或继续传已导入的模块对象。两种写法不能混用。名称区分大小写，包名作为发现起点时包含子模块。按名导出不需要把源码目录放进调用方的 `sys.path`，也不在调用方执行应用初始化。需要生产时仍在独立进程中执行导入。应用依赖和构建选项应在启动生产前就绪。

按使用者实际的 Python 导入路径选公开接口。已有包入口能提供构造器和操作函数时，直接公开该包。用户独立导入的子模块也要列出。不要把所有发现起点或内部实现自动公开。封装工具用 `files_only=True` 返回值中的 `base.distribution` 校验公开契约，按 `base.files` 和 `tcm_sha256` 校验交付文件。需要核对发现范围时另读 `open_indexed_library(path).build_metadata()["module_roots"]`，与去重排序后的发现起点比较。

`name` 是发行身份。一个设备上的同一执行会话不能同时选择两个同名的显式发行包。不同发行包可拥有同名私有依赖。它们公开同一个完整模块名时，解析该模块会报告冲突。名称按 Python 点分标识符填写。

沿用源码模块名时可直接写 `exports=["solver", "sampling"]`、`default="solver"`。需要别名时，`exports` 将公开模块名映射到实际 Host 模块。每个名称只授权该模块的公开导入路径，子模块单独声明。公开模块内已有的 Python 属性仍按该模块的定义工作。撤销 `legacy.solve` 后，`engine.solve` 和包内的私有调用仍可使用同一个实现。别名不复制数值代码、Host 或资源。需要两个模型时，分别构造两个实例。

对同一工程保留 `build_cache` 和上次输出，使用新的输出目录。仅调整显式发行名、默认入口或公开路径时，导出器核对原始请求、源码、工具链和前一版所有文件，验证目标 Host 存在，只生成新的 `package.json` 和上下文对象。其余文件仍须校验并复制到新目录。多个发行版本共享同一份生产记录，不需要逐个注册 kernel。

显式发行先从指定的源码起点扫描导入。构建器按模块名请求导入，最后导入没有前驱引用、仅含受支持导入和函数声明的独立 kernel 模块。两组各自按模块名排序，声明表仍按完整源码顺序生成。Python 模块内部的依赖仍按正常导入规则执行。避免让模块初始化依赖某个起点先于另一模块执行。使用默认缓存时，同一源码目录、同一发行名下的不同发现请求可以找到彼此的生产记录。完整请求仍分别校验。

例如 `solver` 已经导入 `sampling` 时，从 `[solver]` 改为 `[solver, sampling]` 会重新扫描导入。若来源、清单和其余输入都通过核对，更新发现记录即可，公开路径仍由 `exports` 决定。若同时修改跨模块调用，构建器先按原记录验证局部变化，再把新扫描的路径及摘要逐项与链接结果核对。

若同一源码树内改变发现起点，实际增减的模块刚好位于独立声明的末尾，构建器可以复用已有数值代码。例如在已交付的求解器旁加入只接收标量、数组的独立计算模块。增加时按冷建顺序执行应用导入，核对模块实际加载时机，只生成新增声明。移除时使用先前生产记录核对初始化和引用关系，删除对应 Host 文件、入口及不再使用的实现和签名。增删后均按新清单核对公开路由，继续公开已删除的模块会导致导出失败。

统一库在来源分区保存各源码模块需要的最低定义包版本。替换整个模块后，链接器按保留和新增的模块重新取最高要求。比如检查点改为录制另一个方法后，原有捕获绑定可能消失。如果其他模块仍使用这类绑定，整包仍保留相应要求。只更新部分方法时保留该模块已有的版本下限。版本证据缺失或不一致时，模块替换走完整生产。

该路径要求原有文件、构建配置和工具链一致。模块级初始化、提前动态导入、无法证明独立的外部捕获、同时修改源码等情形仍走常规生产。缓存格式改变后从源码重新导出，再以新包为增量起点。

`default` 指定 `package.host` 使用的公开名。在新进程中可直接选取另一个入口，无需预先导入默认模块或生产环境。

显式发行中，两个公开名指向同一 Host 模块时，各自保留 Python 导入路径，普通属性读写和函数内的全局变量使用同一份模块状态。用模块属性读取可能重新绑定的配置。与普通 Python 一样，`from ... import value` 保留导入时的对象。`vars(公开模块)` 提供当前名称快照，修改配置用公开属性或模块提供的函数。不同发行实例独立初始化。

```python
from taichi_forge_runtime import ExecutionSession
from taichi_forge_runtime.aot import open_indexed_library

library = open_indexed_library("dist/engine")
print(library.browse()["distribution"])
print(library.public_module("engine.solve"))  # Host 路径、摘要、源码目录与别名
entry = library.trace_public("legacy.solve", "Counter.read", "cpu")
print(entry["definition"], entry["contracts"], entry["storage"]["entry_locations"])

with ExecutionSession(mode="aot", arch="cpu", package_paths=["dist/engine"]):
    from engine import sample
```

`trace_public` 用公开名和源码目录中直接声明的函数名或类方法名查询。普通 Python 包装函数、动态属性、转导入的调用过程需沿返回的 Host 文件检查。源码目录保留私有实现用于检索，公开可见性由发行契约决定。源码发现记录在来源分区中，Host 绑定和数值引用按原限定名连接到同一份 `code.tcm`。

`taichi_forge_build.export_indexed_library` 也接受上述参数。省略 `distribution` 时保留原调用方式，包括首个模块作为默认 Host、原有应用模块的导入范围和多包归属规则。使用显式契约的应用需将现有用户要导入的模块列入 `exports`。不需要列出各个 kernel。

若另有普通 Host wheel，可在启动设备前对照一份显式索引发行包检查消费脚本。在 Forge 源码目录使用匹配的 Runtime 运行现有清单工具。

```sh
python python/taichi_forge/tools/_host_inventory.py --spec host.json --library dist/indexed --consumer example.py --fail-on-missing
```

多个脚本可重复传入 `--consumer`。纯 AOT 会话接管公开路径所属的顶层包。单独把文件放进 wheel，或仅将它保留为内部依赖，均不能在该包下建立公开导入路径。若只公开 `engine.solve`，自动生成的父命名空间只能提供子模块。需要 `from engine import Solver` 时，应公开实际提供此属性的父模块。普通 Python 属性本身也可指向模块。检查路径撤销时应直接按模块名导入。

工具静态检查绝对导入，不执行消费脚本。严格模式仅对受阻路径返回检查失败。可选分支也可能出现。动态导入、相对路径、星号导入和模块属性需在独立消费进程复核。会话未接管的路径走常规 Python 查找，仍可能缺文件。本检查不能代替完整 wheel 验收，也不会自动扩大公开范围。

### 从源码名称定位统一库记录

外部 `catalog.json` 用于浏览声明，输入族在这里归入声明它的类。`code.tcm` 内的 `entry_catalog.json` 记录具体模块、接收者和入口位置。只查数值实现、调用者或物理位置时，Runtime 校验归档和外部定义对象的摘要，按需检查输入族，无需展开全部外部定义与接口。查看准入契约和绑定时仍会读取相关分区。

例如，查询 `small_engine.Counter.write` 时，在 `scopes["small_engine.Counter"]["write"]` 下可以找到各变体的四个编号或数值。

| 字段 | 含义 |
| --- | --- |
| 符号序号 | 在 `unified_llvm.json` 的 `entries` 中按符号升序从零计数。该符号指向数值根，并与 `entry_imports.json` 的同序行关联 |
| 块号 | 所属模块或类内的局部编号。超大入口单独保存，此处为 `null` |
| 起点、长度 | 以解压后的块为基准，单位为字节 |

同一个符号的其他限定名通过 `aliases` 引用符号序号。例如，某个继承方法可以指向另一个类中已保存的入口。别名共享实现和入口文档，各自的选择条件、资源绑定和实例状态仍分别处理。符号序号只在本包内有效，原生辅助入口可以没有源码行。

```python
for symbol, row in storage.get("entry_locations", {}).items():
    print(symbol, row["member"], row["offset"], row["size"])
    print(row["record"], storage["entry_records"][row["record"]])
```

`member` 是逻辑路径，通过原生索引的 `members` 映射到 `record`。`entry_records` 给出归档内去重后的压缩记录范围，包含本地文件头。它与上表中的解压后范围使用不同坐标。普通入口按模块或类分块，每块最多 256 KiB。插入入口可以改变目录中的符号序号，其他模块的块边界保持不变。只在原有顺序和内容完整保留时复用压缩记录。单独读取一个入口时，只解压所在块和所需共享记录。

### 统一库中的签名与入口契约

部署新包时请使用配套的原生库和 Python Runtime。分发目录和调用接口保持不变。升级编译工具链后，重新导出要交付的包。

在 `code.tcm` 中沿 `unified_abi.json` 从入口符号查找签名摘要。逻辑文件名通过 `unified_llvm.json` 的 `members` 映射到实际记录。链接后的 `signatures/<摘要>.json` 在 `parameter_types` 中给出当前签名使用的参数描述摘要，`arguments` 按参数顺序保存从零开始的局部编号。同一编号可以重复。用摘要定位 `signatures/parameters/<摘要>.json`，其中包括类型、维度、元素形状、梯度标志和布局。返回值、嵌套参数路径和编译选项仍属于签名。独立导出的单核模块可以直接内联参数。

原生加载器按入口读取所需签名和参数。在不可变归档中，每个摘要的已验证描述由该模块共享。内核在私有参数槽上应用设备布局。缺失记录、错误摘要和越界编号都会使相关入口加载失败。

相邻入口中重复较多的捕获、成员、路径、资源条件和访问记录可以引用同一个行表。表内只合并完整内容相同的行。每个入口保留自身的顺序和重复次数。读取时校验行表和完整还原后的入口摘要，返回可独立修改的描述。行表计入 `contract_records`，不存放实例数据。外部索引保留按名称、所有者和绑定查询所需的投影。

描述文件通过摘要引用八个分区。定义按顺序引用共享的参数和捕获槽位，逻辑绑定保留各自的覆盖项。打开时校验文件，源码发现信息保持压缩。读取 `package.manifest` 会展开完整的可变清单，可能明显增加内存占用。

更新迁移得到的发行目录时，从新完成的统一库发布到另一个新路径，传入 `previous="dist/indexed"`。发布器逐个比较旧分区与本次序列化记录，缺失或损坏的部分重新生成。仍需读取统一清单、核对还原结果并复制交付文件。新目录可独立消费，确认消费者切换后即可移除旧发行目录。若输入只是局部编译切片，转换无法补齐缺少的应用模块。

统一库打开时，Runtime 会校验全部交付文件，包括本次尚未导入的 Host 模块。导入时直接使用校验过的源码，仍按实际依赖执行模块。这样可以避免重新读取源码，代价是包打开期间需要保留一份 Host 源码。发行目录内的时间戳字节码不会替代源码。

若要在连续发布之间复用 Host 字节码，可用 `python -X pycache_prefix=/path/to/private-cache app.py`，为同一应用保留一个可信、可写、位于发行目录外的目录。这个 Python 选项与 Forge 数值代码缓存独立。新版本移到其他目录或更新时间戳后，已核验的相同源码仍可命中。缓存按源码摘要区分，并保留 Python 的文件名、缓存标记与优化后缀。每次导入仍在当前包的命名空间执行模块，回溯使用当前路径。首次使用需写入字节码。缓存含可执行代码，只允许可信进程写入。

#### 在两版索引库之间交付更新

生产端保留准确的上一版发行目录，并先完成新版导出。两版索引库的格式版本均须为 4 或更高，并受所用 Runtime 支持。更新文件须写入两个发行目录之外的新路径，所在文件系统需要支持硬链接。

```python
from taichi_forge_runtime.aot import open_indexed_library

current = open_indexed_library("dist/current")
stats = current.write_update("dist/previous", "out/step.update")
print(stats["size"], stats["native_bytes"])
```

通过可信渠道传递更新文件。消费端只需匹配的旧安装和支持更新的 Runtime。将新目录放在旧安装之外，使用尚不存在的路径。

```python
from taichi_forge_runtime.aot import open_indexed_library

installed = open_indexed_library("releases/previous")
installed.apply_update("inbox/step.update", "releases/current")
```

安装端可读取版本 1 至 3 的更新文件。复用压缩分区内部区间或批量修补归档偏移需要版本 2 及以上。安装时直接复制压缩字节。源码清单变化时，未变的导入审计记录可以复用。

复用 Host Python 文件的相同前缀或后缀需要版本 3。生成器只对两版同路径的文件尝试复用，并估算压缩后节省的字节能否覆盖区间描述开销。安装器连同旧文件中被替换的部分一起校验，写出完整的普通 Python 文件。这个变化只涉及更新文件。旧安装端无法识别更新版本时，请交付完整目录。

安装时核验旧文件和还原后的目标，再发布完整独立的目录。正常打开 `releases/current` 即可。切换消费者之前要为两版保留足够空间。更新文件包含变化的 Host 和索引对象、复用原生记录的区间以及其余新增字节。`size` 是更新文件落盘大小，`native_bytes` 是写入更新文件前需要传输的原生归档原始字节数。

摘要用于检查完整性，发布者身份需另行核实。生成和安装期间应保持输入不变。旧安装不匹配或已损坏时，须恢复匹配的基线或直接交付完整目录。重建后能保留原记录时，这种方式可以减少传输量。生成和安装仍要读取完整发行内容，安装要写出完整目录，正常打开时的校验不变。

原生归档变化时，生成器和安装器按复用区间读取旧记录，在同一过程中校验完整旧归档。删除和跳过的字节也参与校验。记录重排可能需要回读局部区间。仅更新 Host 或来源记录时，冻结构建也会核验被替换和退役的文件，只将最终版本写入新目录。后续命中仍会校验留存目录。

### x64、CUDA 和 Vulkan 共用一个 LLVM 库

统一格式接受已导入的应用根模块和目标列表。下面的两次导出共用生产缓存。

```python
def build(output):
    return ti.aot.export_package(
        roots, output, arch=["x64", "cuda", "vulkan"],
        source_root="path/to/src", artifact_format="unified-bitcode-library",
        build_cache="build/unified-cache",
    )

build("build/unified-v1")
# 修改一个应用定义，在新进程中执行第二次导出。
build("build/unified-v2")
```

首次构建使用空缓存，保留生成的基线目录。以后每次构建指定新的输出目录。省略 `arch` 时允许三个消费后端。指定单个后端或后端列表只限制消费设备，produce 仍生成相同的通用数值单元。应用需要声明设备能力时，可通过 `caps` 按目标传入。

在版本 2 中，**produce** 为每个数值实现写入一份 LLVM 根体，把共享 helper 按内容哈希存入同一个 `code.tcm`。已支持的静态设备条件保留在 bitcode 中。生产缓存可一起恢复匹配的入口、签名和 helper 依赖。**Prepare** 按实际设备消去这些条件，再按绑定资源特化，由对应后端生成可执行代码。**Perform** 用这份可执行代码处理当次输入。三个后端使用同一个包目录。入口依赖外部 provider 时，目标设备仍须提供相应能力。

开启 `offline_cache=True` 后，Vulkan prepare 可跨进程复用无 SNode 树绑定的统一入口已编译出的 SPIR-V。缓存键包含根体及其 helper 依赖、签名、实际特化的整数、编译器版本、有效配置与设备能力。每个实例仍按自己的描述符布局绑定，并创建或复用驱动管线。着色器存入消费端的本地编译缓存。

在统一库中，可把模型声明的同一维度用于 `ti.loop_config(block_dim=self.width)` 和 `ti.simt.block.SharedArray((self.width,), dtype)`。Produce 只记录一次组宽表达式、组内编号和同步操作。Prepare 在绑定实例后确定宽度和临时数组尺寸。CUDA 和 Vulkan 使用各自的原生工作组。在 x64 上，一个 CPU 线程处理一个逻辑组，组内数组归这个组所有。协作循环省略组宽时，CPU 使用消费端 Program 的 `default_cpu_block_dim`，显式串行循环省略组宽时使用一个 lane。每到一个执行屏障，先完成当前阶段的全部有效 lane，再执行下一阶段。组内编号从零开始，全局调用编号从并行范围的起点计数。普通并行范围仍由 CPU 调度器分块。使用 CUDA 专有组内投票时，应放在 CUDA 设备分支中。

x64 目前支持组内分支和阶段之间的标量活值。多 lane 的执行屏障须位于工作组循环体的顶层，嵌套循环内的协作和设备专用子组指令仍有各自的支持范围。模型宽度可按实例改变，数组内容按调用读取。

普通 x64 JIT 核在并行范围及其内联的 `@ti.func` 中，也用同一套逻辑工作组实现定长 `SharedArray` 和组内操作。JIT 在编译循环时确定组宽，统一包可在 prepare 时绑定已声明的模型宽度。

### 检查应用声明

开发时可选调用 `ti.aot.check_package(module, arch="cuda", source_root="path/to/src")`。
正常导出和消费不会自动调用它。导出本身仍需解析编译所需声明；每次导出前另外
调用该检查会重复这部分工作，因此它不是必需的前置步骤。
它复用正式导出的声明预检，解析全部选定模块、owner/继承、准备闭包和类型化输入，
默认只执行正常 import/init 和声明分析，返回内存中的报告。
返回可 JSON 序列化的来源 hash、装饰器定义与类型清单、模板/owner 要求、目标分支、
输入和闭包来源。失败沿用 `PackageExportError`，不省略失败定义。
`declaration_check="passed"` 只证明声明阶段通过，报告明确将编译、Host 投影和消费
标为 `not_run`；不能据此宣称整个引擎已可导出。逐模块验证后，最终仍需完整导出与消费。

检查与导出可共用 `build_cache="path/to/build-cache"`。Forge 在该目录的
`preflight.sqlite3` 中按源码记录导入请求和资源工厂引用的名称路径，每次用当前
模块和 Python 绑定解析这些名称。仅检查导入时，命中索引的源码可跳过语法树解析。
需要声明快照时仍解析当前源码。统一库重链接按入口头部的定义名分组，原样复用
未变的合同片段。部署时只需交付导出的包。

导出时，Forge 根据当前声明生成随包的 Host Python。构建缓存记录哪些投影文本已经通过
Python 语法校验，以及设备入口符号应填入的位置。只改设备 helper 时，即使最终符号
发生变化，也能复用相同 Host 文本的记录。只改 Host 调度时，如果设备代码和执行合同的
链接输入相同，统一包可以直接复用 `code.tcm`。

声明发现按函数及完整输入来源上下文去重，再分析函数体；重复 Graph 调用不重复扫描
同一上下文。每个准备调用点仍单独核对来源覆盖，不同 owner/资源来源继续分别分析。
去重仅限当前声明发现轮次，不跨资源声明更新复用，也不增加消费端检查。

### 为指定后端生产包

生产端对导入的源码包调用一次导出接口，并显式选择后端：

```python
import taichi_forge as ti
import my_engine

ti.aot.export_package(my_engine, "dist/my_engine_cuda", arch="cuda")
```

## 从模型调用确定模板实参

假设模型方法 `read(self, x: ti.i32, policy: ti.template(), diagnostics: ti.template())`
读取模型的字段，包内的 Host 方法只通过下面两处调用它。

```python
def report(self, x):
    return self.read(x, 1, True)

def step(self, x):
    return self.read(x, 3, False)
```

统一包从这两处调用得到 `(1, True)` 和 `(3, False)`。无需在导出脚本里再列一遍选项。
`x` 每次调用都可变。两个模板实参按组合匹配，因此在这个包中直接调用
`model.read(x, 3, True)` 会被拒绝。若需要这个组合，请在模型里写出相应的实际调用。

若 Host 方法调用 `self.read(5, 1, True)`，只把 `5` 改成 `7` 时，增量导出可以复用数值库并跳过生产进程。
导出器先核验旧包，把旧字面量代回去比对完整源码语法树，再确认所有已发布实现都把 `x` 作为普通的
`ti.i32` 值传入。通过后只更新 Host 调用和清单。写成关键字实参 `x=5` 时也适用。
修改模板实参仍须核对合法调用组合。若无法确定接收对象或参数绑定，导出器会重新检查声明。

假设在 `read` 的 `if ti.static(diagnostics)` 内把赋值表达式从 `value` 改为 `value * 2`。
增量构建时，如果能核对原表达式及其全部绑定，并证明 `step` 每次展开都跳过了这项改动，
就可以恢复 `step` 的捕获。如果同一个内核以两种选择调用共享的内联函数，就要同时考虑两条路径。
改变条件本身需要重新检查。

也可以把这两个组合写在 Host 循环里。例如，用下面的方法替换 `report` 和 `step`。

```python
def collect(self, x):
    result = []
    for row in ((1, True), (3, False), (1, True)):
        result.append(self.dispatch(x, row))
    return result

def dispatch(self, x, row):
    policy, diagnostics = row
    return self.read(x, policy, diagnostics)
```

循环按顺序调用三次 `read`，重复出现的组合共用一份特化实现。每行是标量字面量组成的
不可变元组，辅助方法可直接拆开参数，也可用 `row[0]` 和 `row[1]` 取固定位置的值。
拆分时变量个数须与该行长度一致。若模板实参来自运行时数据，仅凭这个循环无法证明完整的组合范围。

这个例子依赖模型定义中的调用关系。
单独运行几次 JIT 或给 `Module.add_kernel` 传入 `template_args`，都不会为
`export_package` 声明自由函数的开放模板范围。

## 模型输入与资源

若标量只约束使用它的内核，可声明
`scope.value("mask", ti.u32, affects_plan=True, kernel_only=True)`。
录制包含排序的图时，使用该掩码的内核仍要求计划匹配。同一对象上不使用掩码的
组件可独立绑定。改变掩码后，需要为排序重新录图。数值参数仍在准备阶段绑定。
若 Python 会依据该值选择操作或控制录制次数，请保留默认的 `kernel_only=False`。

当非负 i32 计数决定图中记录的操作次数时，可用 `scope.dim("steps", affects_plan=True)` 声明。
定义包保留符号关系，在 Prepare 绑定模型。具体 Graph 记录选定次数。已录制的 Component
导出时固定该计划值与对应尺寸，更换输入大小不能自动延长原计划。

例如二叉归约可声明 `width = scope.dim("count")` 和
`levels = scope.dim("steps", affects_plan=True)`。声明表后使用
`scope.require_le("fits", width, levels.exp2(), when="table")`，需要恰好覆盖时再声明反向不等式。
i32 尺寸要求指数在 `[0, 30]` 内。`affects_plan` 必须是布尔字面量。
这些新尺寸声明需要定义包版本 105。原有声明和已冻结的常量约束沿用原有格式。

父对象构造设备存储和引用该存储的只读视图时，要同时保留两个子对象的声明。
例如先用 `scope.buffer = Storage(n)` 分配，再用 `scope.view = View(self.buffer)` 组合。
视图可以通过 `scope.owner_reference("source", source)` 表达借用关系。
导出器保留受管理父对象依赖的子对象类型和引用路径，以便独立运行时检查身份和回滚。
独立的纯主机组合仍可在没有这些依赖时简化。

两个资源选项有依赖关系时，可以在构造处直接声明。例如，自适应模式一定分配历史缓冲区，其他模式可以自行选择。先声明
`scope.static("adaptive", choices=(False, True))`，再声明
`scope.static("history", choices=(True,) if self.adaptive else (False, True))`。
实例构造时会检查当前选项。导出时，Forge 可以在捕获 kernel 前跳过不可达的组合，保留三种合法配置。

条件可以引用此前无条件声明的多个布尔量。例如 `scope.static("grouped", choices=(True,) if self.plastic or self.liquid else (False,))`
保留四种输入组合，并根据输入决定是否分组。每个条件可用一种连接词（`and` 或 `or`），单个选项或整个条件可用 `not` 取反。
例如，`scope.static("single", choices=(False, True) if self.enabled and not self.robust else (False,))`
只允许在功能开启且未启用稳健模式时选择单精度。两个分支都要提供非空、无重复的布尔字面量序列。

用 `scope.source = source` 绑定带类型的输入对象后，可以沿输入路径读取已声明的布尔静态选项。
例如，`scope.static("use_extra", choices=(False, True) if self.source.storage.heavy else (False,))`
使消费者只在输入存储提供额外字段时才可选择读取它。两个分支的取值集合须有区别。这一限制仅作用于当前消费者。

如果只有 `self.source.present` 为真时才声明存储，条件应写成
`self.source.present and self.source.storage.heavy`。Forge 按 Python 的短路顺序检查每次读取。
交换两项会在确认存储存在前读取它，导出会拒绝该声明。

规划代码与资源声明可以共用简单的模块级函数。例如，定义
`def allowed(enabled, robust): return enabled and not robust`，再用
`scope.static("single", choices=(False, True) if allowed(self.enabled, self.robust) else (False,))`。
实例构造时照常调用函数。导出时只分析单条返回语句，沿用上述布尔条件规则。用函数名直接传入位置参数，
每个形参在条件中使用一次，不带装饰器、默认值或闭包。Python 在调用前就会求值所有实参。
多个实参须为当前对象无条件声明的布尔静态选项，不能用第一个实参保证第二个实参存在。
单个实参可以使用调用之前已确认存在的输入路径。

若消费者对输入有固定限制，可以声明
`scope.owner_static("source", "storage.adaptive", choices=(False,))`。
路径沿无条件绑定的对象访问已有静态选项。构造时检查实际取值，生产数值入口前只收窄该消费者的选择范围。
其他消费者保留来源对象的完整选择范围。此声明适合表达真实的输入限制。可调迭代预算和活参数继续由准备阶段或调用接口传入。

在正常分配处声明字段、尺寸和所有权。设备端读取普通标量和数组的当次数值。不同模型可以复用相容代码，各实例独立绑定存储。只在依赖静态控制、元素类型或布局的入口保留相应特化。使用指针块和 bitmasked 稀疏布局时，活动节点归模型实例所有。

稳定绑定可复用已准备的调用。统计第一次使用时应计入设备生成和管线创建，统计暖态时应测量提交到实际完成的时间。资源关闭、重绑和异步操作遵循相应 Runtime 的所有权合同。[独立 Runtime](aot_sdk.zh.md) · [部署配置](aot_deployment_profiles.zh.md)
