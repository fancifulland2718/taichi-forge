# Taichi Forge 发布说明

[English](release_notes.en.md) · [文档入口](index.zh.md)

本页概括用户可见变化与升级注意事项。具体 API 用法请查阅对应 release tag 的文档。

## 快速索引

| 版本 | 主要内容 |
| --- | --- |
| [0.7.3](#073) | 几何微分、稀疏求解、GPU 算法、执行诊断、JIT 复用与 AOT 增量构建 |
| [0.7.2](#072) | AOT 局部重建、JIT 与数组修复、数值算法、自动微分及 Vulkan 图形 |
| [0.7.1](#071) | 按定义导出的通用 AOT 库、消费端特化、增量构建及 JIT 修复 |
| [0.7.0](#070) | 编译改进、AOT 覆盖与后端/自动微分修复 |
| [0.6.3](#063) | 完整 Graph recipe、硬件渲染、可复用操作与基础 ROCm/HIP |
| [0.6.2](#062) | 执行计划、动态工作、Graph 存储与求解器改进 |
| [0.6.1](#061) | task policy/label、device worklist、SNode 生命周期、Graph telemetry |
| [0.6.0](#060) | 结构化控制、operator/solver、driver-only CUDA primitive、互通 |
| [0.5.0](#050) | Dense Field Graph、异步 runtime 安全、完成票据 |
| [0.4.25](#0425) | GGUI 事件与帧生命周期 |
| [0.4.23](#0423) | runtime/shim 拆包、device check |
| [0.4.1](#041) | Graph/native replay、PrimitiveSequence、DisplayFrame、编译辅助 |
| [0.4.0](#040) | native 算法与 StructNdarray |
| [0.3.13](#0313) | 实验性 Hash SNode |
| [0.3.0](#030)–[0.3.12](#0312) | Vulkan sparse/quantized 与稀疏 runtime |
| [0.2.4](#024) | 编译/缓存、内存诊断 |
| [0.1.0](#010)–[0.1.3](#013) | Forge 包/导入名称与工具链 |

<a id="073"></a>

## 0.7.3

从 0.7.2 升级后，仿真和渲染可以共用一套网格、曲线与局部微分工具。统一 AOT 库把更多选择留到应用准备模型时处理，修改一个函数也更容易复用已有编译结果。新增的执行诊断可以分别观察主机提交、Graph 重放和设备任务。

[分项变更记录](changelog_0_7_3.zh.md) · [全部提交索引](changes_0_7_3.md)

### 几何、网格与数值计算

- **网格与空间查询**　[`ti.geometry`](geometry_integration.md) 统一了 Mesh、单元连接关系和位置绑定，保留 `ti.Mesh`。重排字段的批量传输保持逻辑顶点顺序。固定拓扑可复用表面提取、三角形绑定、材料点插值与载荷回写。最近点、有限射线和遮挡查询可使用 Morton BVH。移动顶点后应更新包围盒。
- **曲线与曲面微分**　[`ti.geometry.curve`](geometry_integration.md#discrete-curves) 支持三维线段、转角向量及其正反向微分。直线上的转角向量可微，无符号角在该点没有唯一导数。`turning_angle` 仍可用。[有向二面角](geometry_integration.md#local-geometry)区分原始角和相对角的分支，主伸长通过面积与较大伸长恢复较小值。
- **投影与采样**　新增固定绕向圆柱路径、正向镜头畸变投影、透视修正、盒区间、规则网格射线及三线性采样工具。局部投影可以显式选择双精度。反投影、滑动、Tri3 和铰链缓存、多世界表面仍属[实验接口](geometry_experimental.zh.md)。地形、凸分解和连续碰撞研究包含内部原型，支持范围见[几何指南](geometry_integration.md#other-opt-in-functions)。
- **数学工具**　[旋转与位姿](rotation.md)、[小矩阵运算](small_operators.md)和稳定增量可直接在内核中复用，包括标量在前的四元数、固定阶分解与求解、带符号 SVD、二次方程求根、范数和行列式的微小变化。
- **精度和自动微分**　新增两种显式中点舍入规则。修正复数运算、整数余数、位运算、负底数整数次幂与极端尺度的小矩阵计算。Tape 保留值参数及变化的 ArgPack，修正重复反传和分支梯度。Vulkan 支持循环反传历史栈、64 位随机字与双精度采样。随机数种子混合方式改变，升级后序列可能变化。

### 稀疏求解、并行算法与 Graph

- [固定拓扑 BSR](physics_sparse_solver_selection.zh.md) 支持 2 至 12 阶方块。`SmallBlockInverseBuilder` 支持 1 至 12 阶 f32 块的部分主元、对角正则化和逐块状态。非对称可逆块可用作固定右预条件。五组分有限体积示例展示了如何在更新系数后复用 GMRES。CUDA 固定 BSR 构造需要提供 `cusparseCreateBsr` 的 cuSPARSE 12.6.3 或更高版本。
- 新增工作组扫描、按整段或可写前缀预留设备队列、批量向量行打包与分组归约。改进 CUDA 归约与 Vulkan 扫描、基数排序和稀疏节点回收。Vulkan 根据设备子组能力选择可用路径。
- 修正 Vulkan 前缀和与 Graph 基数排序对 32 线程子组的假设。缺少原生浮点原子加的 Vulkan 设备也可以在 GPU 上执行 f32 散射累加和分组求和。通用算法与独立 AOT 可用的路径详见[原生算法](native_algorithms.zh.md)。`GraphBuilder` 的 `reduce`、`segmented_scan`、`segmented_reduce` 和 `keyed_reduce` 专用执行方案仍限 CUDA。
- Graph 与冻结计划保留数组签名、任务参数和资源生命周期。修复稀疏图复用、动态尺寸绑定及异步提交期间的资源回收。借用对象会保留必要的父资源。
- 修正批量 CG 终止时的残差验证与 BiCGSTAB 热启动。Vulkan Graph 可在设备端处理符合条件的平坦分支和掩码循环。CUDA 同步主机上传在非阻塞 Graph 消费前完成。

### JIT、AOT 与独立部署

- 普通 JIT 默认在单次内核编译中[复用符合条件的标量函数前端 IR](cache_compile.zh.md)。可用 `ti.init(inline_ir_cache=False)` 关闭。修复 Python 3.14 断言消息、默认整数宽度下的张量索引、临时视图和共享数组读写。等价的 NumPy 视图可共用 GPU 传输。CPU 会拒绝需要独立暂存却互相重叠的绑定。
- [统一 AOT 导出](package_aot.zh.md)按所属类与模块追踪导入的函数、内核和静态依赖。支持独立资源序列重新绑定、继承的配置、缺省参数和条件布局。模型尺寸与可延迟的静态选择在 Prepare 时确定，减少导出阶段的重复变体。
- 指定 `source_root` 与目录缓存时，导出默认先尝试局部重建。只改算式时可单独替换符合条件的函数实现，隔离子包的模块增删也可局部重链接。返回结构或资源绑定改变时会重新检查相关入口。用 `TI_AOT_BUILD_LOG=1` 查看实际范围。
- Prepare 根据各参数的步幅、实际读取的形状和选定标量准备代码。Vulkan 可复用所选任务不受布局变化影响的着色器。独立 Vulkan Runtime 默认启用离线缓存，可用 `TI_OFFLINE_CACHE_FILE_PATH` 指定目录，或用 `TI_OFFLINE_CACHE=0` 关闭。每个实例仍独立绑定数组和图资源。
- 修复 Vulkan 在准备统一 AOT 库时遇到条件分支内的空辅助函数就可能找不到局部变量地址的问题。同一分支中仍有用途的赋值会保留。
- 对符合增量条件的内核族，提取或重命名局部设备辅助函数后，导出器会重新链接受影响的调用方。

### 窗口输入与图形

- GGUI 事件可读取设备、物理键码、扫描码和按下时的修饰键。支持更多功能键、数字小键盘和鼠标按钮。通过 `window.set_input_events(text=True, repeat=True)` 可选接收文字与重复按键。
- 用 `window.show()` 驱动事件轮询的窗口可以每帧调用一次 `window.get_events(poll=False)`，避免重复轮询。连续移动仍可使用 `window.is_pressed()`。
- 修复 Linux 上无窗口 Vulkan 会话退出后再创建可见窗口时的显示连接生命周期问题。
- 修正兼容窗口缩放时的控件保留和深度读回尺寸，以及粒子投影、纹理通道和上传顺序。可使用 PIL 上传图像，直接光栅通道支持暂存 NumPy 顶点。

### 后端可靠性与诊断

- 修正 Vulkan 共享整数乘法的指针类型和 CPU 共享乘法的转换。Vulkan AOT 报告缺失的设备能力、失败任务和描述符用量。
- 部署方可分别选择 StorageBuffer CAS32 的原子加零初读策略和共享 64 位原子操作保护。两项均默认关闭。受共享原子误算影响的环境应在创建设备前设置 `TI_VULKAN_DISABLE_SHARED_ATOMIC64=1`。详见 [Vulkan 原子操作与 AOT 兼容性](vulkan_atomic_compatibility.zh.md)。
- Windows 和 [Linux](https://forums.developer.nvidia.com/t/595-99-02-vkcreatedevice-segfaults-in-libcuda-so-1-with-vk-khr-acceleration-structure-when-cuda-devices-are-hidden/390912) 上的部分驱动在 CUDA 设备被隐藏时，启用 Vulkan 加速结构可能导致 `vkCreateDevice` 崩溃。受影响的部署请在创建 Runtime 前设置 `TI_VULKAN_DISABLE_RAY_TRACING=1`，保留 Vulkan 计算并关闭加速结构及其依赖功能。默认按 Vulkan 扩展和特性选择，Forge 不再根据厂商或 `CUDA_VISIBLE_DEVICES` 自动关闭光追。
- 修复 Vulkan 同一线程对字段先写后读的可见性、64 位原子访问对齐、稀疏节点查询及部分 Radeon 小块逆管线问题。改进 CUDA 同步 warp 指令的 PTX 目标选择。可通过 `TI_CUBLAS_LIBRARY_PATH` 和 `TI_CUSPARSE_LIBRARY_PATH` 选择库文件。
- [执行诊断](execution_diagnostics.zh.md)关联提交、完成票据和任务，报告首次故障、采样范围与覆盖缺口。改进 CUDA 事件复用和 Vulkan 时间戳批处理。JIT、独立 AOT、CLI 与 C API 提供更具体的参数、驱动、编译、传输和归档错误。重置 Runtime 前请先保存诊断报告。

### 从 0.7.2 升级

[安装配套的前端与 Runtime](install_release.zh.md#published)，然后重启 Python。若曾安装同版本开发包，请用正式文件重新安装。若 Vulkan AOT 内核在同一次调用中由同一线程先写后读同一字段，请重新导出。首次运行请预留缓存重建时间。

本版使用私有 ABI **226**，持久执行计划为 **29**，编译缓存 schema 为 **108**（CPU 为 **111**），GFX metadata 为 **24**。

[五个可运行示例](showcase.zh.md) · [完整版本差异](https://github.com/fancifulland2718/taichi-forge/compare/forge-v0.7.2...forge-v0.7.3)

<a id="072"></a>

## 0.7.2

0.7.1 让同一份统一 AOT 数值库可以部署到 x64、CUDA 和 Vulkan。0.7.2 重点降低了修改一个函数后重新导出这份库的成本。其他变化覆盖 JIT 生成的设备代码、数组传输、求解器、自动微分，以及 Vulkan 图形资源和 PyTorch 的互操作。

### 修改一个定义后，需要重编译什么？

- 普通 `ti.aot.export_package` 可以用上次成功导出的结果作为下一次构建的基线。新增或修改独立 kernel 时可只编译该入口。对已独立保存、调用点类型已知的共享 helper，只改内部算式时，每个受影响的具体签名编译一次即可，调用它的入口可以复用。参数或返回类型、资源布局、静态分支发生变化时，导出器会重新检查受影响的调用方或配置族，必要时扩大重建范围。
- 仅修改 Host 调度、示例或打包说明时，符合条件的配方可以保留已有设备代码。使用 `FrozenBuildCache.for_unified` 声明完整构建输入后，无修改请求还可以直接复用整份定义包。一次 Windows GeoPhys 整引擎测量中，相同源码、环境与缓存的重复请求耗时 **3.85 秒**，生成的 85.10 MB 数值载荷逐字节相同。设置 `TI_AOT_BUILD_LOG=1` 可区分整包命中、局部重建和重新解析全部声明。[增量导出与构建日志](package_aot.zh.md)
- 统一包可以把相关 LLVM 变体放入同一压缩块，消费端首次用到时再解压。Prepare 遵循入口的编译预算，CPU 可跨不同调度范围复用适用的 kernel。CUDA 新增默认关闭的精确乘积实验。加载模块前设置 `TI_AOT_EXPERIMENTAL_EXACT_PRODUCTS=1`，可对范围和用途都合适的 FP64 乘积使用 FP32，累加仍可保留 FP64。[部署格式与精度选项](aot_deployment_profiles.zh.md)

### JIT、数组和数值算法

- CPU JIT 使用共享的分阶段转换执行受支持的工作组代码，并修正 `struct-for` 分块不均时的尾部迭代。CUDA 和 Vulkan 可在求导前并行化相互独立的 dense 网格计算。Vulkan 保留经 helper 传递的数组步长信息，独立的 grid-stride 循环遵循设备调度上限。
- NumPy 的 Fortran 顺序数组可以直接接收结果。CPU 调用会保留受支持的连续视图之间的共享存储关系。Python `float`、`int` 的 ndarray 注解跟随当前 Runtime 默认类型，外部数组会检查指定的维数、元素类型及向量或矩阵形状。`ti.reset()` 后访问旧 ndarray、Field 或 SNode 会得到生命周期诊断。[数组迁移指南](python_array_migration.zh.md)
- 原生基数排序可在准备时指定要比较的键位范围，并保留键相等元素的原始顺序。CUDA 复用临时键值缓冲区，Vulkan 简化相同数位的分区处理。分段扫描和归约正确处理带逻辑起点的 Field。无矩阵 Krylov 求解器可复用 Field 工作区，BiCGSTAB 可成对计算独立点积。符合布局条件的 CUDA Field 右端项在 cuDSS 求解时留在设备上。[原生算法](native_algorithms.zh.md) · [线性求解器](linear_operator.zh.md)
- 反向求导现在保存前向 gather 实际使用的索引，即使随后覆盖索引，也能把梯度写回正确的位置。Tape 修正了嵌套录制时的归属，连续覆盖同一输出的 transform 也会正确消费梯度。自动提升的设备函数在求导调用方中可以内联，前向求导可以接收外部系数输入。

### Vulkan 图形、异步执行和外部张量

- Vulkan ndarray 可以成批异步回读，在消费结果时等待完成。支持相应能力的设备可以构建和更新程序化 AABB 加速结构，在 ray query 中计算实际交点。AOT 消费端也可以重建这类场景。纹理增加按设备能力选择的 MIN/MAX 采样归约，并修正了 mip 链的奇数边缘和一维尾部。[Vulkan 光线查询](native_ray_programs.zh.md) · [硬件接口](external_hardware_providers.zh.md)
- CUDA 在特化后释放动态参数引用，按流完成情况退休临时 DLPack 借用，并在 Prepare 按需分配随机状态。Torch 与 Vulkan 可以在相容设备上共享缓冲区，准备可复用的零拷贝别名。Program compute Graph 可以在有效的借用作用域内重放。gswarp 的训练验证覆盖了其中的高频张量换绑和显存持有场景。[零拷贝与流顺序](zero_copy_interop.zh.md) · [Graph 绑定](graph_recipe_integration.zh.md)

### 安装与升级

常规 64 位 CPython 3.10–3.14 用户可在 Windows x64 和 Linux x86_64（glibc ≥ 2.35）运行 `python -m pip install --upgrade taichi-forge==0.7.2`。前端精确依赖 `taichi-forge-runtime==0.7.2`。使用 GitHub 附件时，选择相同系统的两个 0.7.2 wheel，前端还需匹配 Python 版本。采用新版分块压缩的统一库需要能读取 unified LLVM index v3 的 Runtime。CUDA 发行构建采用 Toolkit 12.8.1，保留 0.7.1 GitHub build 2 已提供的 OptiX 9.0 / 9.1 驱动适配。

发行 CI 核对安装后前端与 Runtime 的源码标识，并在 Linux 候选 wheel 上运行 CPU 回归。CUDA、Vulkan 的实际执行仍需配备相应设备的运行器。[CI 检查及覆盖范围](continuous_integration.zh.md)

前端与 Runtime 的私有 ABI **226**。Runtime 支持的最高持久执行计划为 **29**。基础编译缓存 schema 为 **106**，CPU 使用的修订为 **109**。GFX metadata 为 **24**。[两个发行标签的完整变更](https://github.com/fancifulland2718/taichi-forge/compare/forge-v0.7.1...forge-v0.7.2)

<a id="071"></a>

## 0.7.1

**GitHub wheel 构建 2。** R580 用户请同时安装构建 2 的前端和 Runtime。Forge 优先使用 OptiX 9.1（ABI 118），并可在相容驱动上使用 OptiX 9.0（ABI 105）。本次构建包含 Runtime 构建 1 的 Vulkan 字段布局修复。[安装指南](https://github.com/fancifulland2718/taichi-forge/blob/b9dafb2acd9a7cf44b541b9c92283da16938f7ee/docs/forge/install_release.zh.md)

### 从 Python 定义交付可独立运行的数值库

- **Produce（构建）。** `ti.aot.export_package` 可从一个或多个 Python 模块的定义导出数值入口、共享函数、可读的 Host 构造与调度代码。可以指定单一后端，也可以用 `artifact_format="unified-bc-library"` 生成一份面向 x64、CUDA 和 Vulkan 的可移植 LLVM 库。使用设备专有操作的入口仍需要相应硬件和 provider。[按包导出](package_aot.zh.md)
- **Prepare（消费时特化）。** Runtime 根据实际设备、模型尺寸、资源布局和可用的工作组能力，把通用代码和共享 helper 生成设备可执行代码。相容入口可以延迟内联。各实例拥有各自的可变状态，数组内容和普通运行参数可以逐次改变。Vulkan 消费者可跨进程复用相容的已编译 kernel。首次准备时间取决于入口和设备。[生产与消费](package_aot.zh.md)
- **Perform（执行）。** 应用可以用 `ti.init(execution_mode="hybrid")` 保留脚本 JIT，通过正常 Python 导入调用包内计算。只安装兼容 Runtime 的应用可用 `ExecutionSession(mode="aot")` 独立运行。稳定的资源绑定和原生 Graph 可以复用。受支持的指针块和 bitmasked 稀疏布局按模型实例重建，实际活动节点由该实例维护。[调用示例](package_aot.zh.md)
- **增量构建。** 保留上一次成功输出，复用生产端 `build_cache`，向新目录导出。未受改动影响的定义可以复用捕获和编译结果。应用只需分发导出目录及所声明的依赖，构建缓存留在生产端。[缓存用法](package_aot.zh.md)

### 其他用户可见变化

- CPU 的 fast 编译档使用 LLVM O1。普通 kernel 的离线缓存可在进程退出前逐项写盘。Graph 配置可以覆盖嵌套顺序段和 WHILE 区域。Vulkan 修正随机种子、随机状态竞争，部分 CPU/CUDA/Vulkan 反向求导路径减少冗余状态和梯度操作。[待发布修复及适用范围](pending_fixes.zh.md)
- `ti.solve` 和 `Matrix.inverse()` 增加了固定尺寸方阵的带选主元消元路径。已测尺寸包括 CPU/CUDA 的 32 阶和 Vulkan 的 32 阶 f32。更大尺寸的编译代价应按设备评估。[局部矩阵求解](local_matrix_solve.zh.md)
- Vulkan 默认设备选择优先考虑满足能力要求的独立显卡。硬件渲染应用可以在支持的配置下通过 Runtime 调用 OptiX 等外部 provider。这些入口的驱动、适配器和资源要求随所选设备和操作而定。[外部硬件 provider](external_hardware_providers.zh.md)

前端与 Runtime 的私有 ABI **226**。Runtime 支持的最高持久执行计划为 **29**。0.7.1 的 PyPI wheel 和 GitHub 构建 2 写入缓存格式 **104**，GFX metadata 为 **24**。

**从 0.7.0 迁移。** 使用 0.7.1 版 Forge 前端和 Runtime。共享数值代码的入口可以分别特化各自允许固定的标量，普通标量在每次调用时读取。请从源码重新导出需要新格式或新资源能力的包。部署时分发完整导出目录，包括 `code.tcm`、`package.json`、`host/` 和所需资产。已发布 0.7.0 的行为见下节。[部署方式](aot_deployment_profiles.zh.md)

<a id="070"></a>

## 0.7.0

0.7.0 重点改善大型 kernel 和 Graph 的编译开销与内存占用，扩展 AOT 部署能力，
并修复自动微分和多后端执行问题。

### 主要更新

- **编译与内存：** 减少静态循环展开、重复内联和优化分析中的冗余工作；大型 Graph
  共享不可变调度元数据，编译缓存和运行库按需加载，减少重复产物。
- **启动配置：** CUDA/Vulkan 为符合条件的普通循环在编译期选择 block 配置，并根据
  已知范围减少空工作组，覆盖 `ti.ndrange`、`ti.grouped` 和可降为 range 的 dense Field。
  保留显式用户配置，无需测速搜索。
- **AOT 部署：** CPU/CUDA/Vulkan 扩展参数、返回值、ArgPack、ndarray 梯度绑定和固定 Graph
  导出；支持已描述的 native 算法与外部 provider 资源重建。应用产物与用户安装的外部库分离。
- **Graph 与并发：** 独立 CUDA/Vulkan 执行域支持逐提交参数、GPU 计时及完成集合等待。
  符合条件的 CUDA 前处理、设备 WHILE 和收尾可合并为一次原生图提交。
- **渲染：** 改善 Vulkan 管线缓存与资源复用，提供 SPIR-V 标量特化；OptiX 批次查询支持
  遍历中的单/双面过滤。Python 与原生窗口公开 `get_scroll_delta()`。
- **正确性：** 修复 Vulkan SPIR-V/Struct cursor、自动微分、稀疏存储、异步资源退休和
  窗口 resize/close 问题。各功能的后端、布局与资源要求见详细文档。

### 升级与编译设置

- 配对升级 `taichi-forge` 与 `taichi-forge-runtime`，重新导出旧 AOT 包；旧编译缓存自动重建。
  runtime 仍与 Python 小版本无关，主包提供对应 CPython 扩展。
- 默认保持 `compile_tier="fast"`、`advanced_optimization=False`；**CompileIQ 自动调优默认关闭**。
  编译期默认启动配置不依赖 CompileIQ。
- OptiX 仅保留 **9.1（ABI 118，需要 NVIDIA R590+ 驱动）**，移除 8.1/9.0 adapter。
  发布构建使用 CUDA Toolkit 12.8.1 / PTX 8.7；使用官方 wheel 不需要安装 CUDA Toolkit。

组件格式：私有 ABI **226**，持久执行计划为 **27**，编译缓存 schema 为 **91**；
LLVM AOT metadata 为 **19/20**，GFX metadata 为 **16**。

```sh
python -m pip install --upgrade taichi-forge==0.7.0
```

[完整变更](changelog_0_7_0.zh.md) · [编译选项](cache_compile.zh.md) ·
[AOT 部署](aot_deployment_profiles.zh.md) · [执行域](cuda_execution_domains.zh.md)


<a id="063"></a>

## 0.6.3

### Graph 搜索与可复用执行

- 使用维护版 CompileIQ fork，通过公共 `freeze → search_recipes → materialize`
  搜索完整 Graph 执行方案。
- 外部 recipe provider、分阶段搜索、显式预算与重复评价、checkpoint 续跑、跨进程选择解析。
- JSON/Markdown 报告保留测量、失败、Pareto 取舍、选择理由与复用上下文，不改变 runtime 默认选择。
- 执行身份与资源实例、内存观测分离；selection 复用不序列化 Python executable 或 AOT 二进制。
- 扩大合格 template/dense-Field recipe，补充候选生成与执行路径诊断。
- 混合控制独立物化、事务化 close/reset 生命周期；CUDA 零 task dispatch 可作为 no-op capture。
- 合格控制形状增加可选压缩 nested CUDA conditional recipe，保留原展开式替代方案。
- 公共构建期执行方案选择与绑定准入诊断；受支持的缓存 Graph 路径可显式启用 GPU 阶段计时。
  计时范围及不可用数据明确报告，不由 replay 标签推断。

### 硬件与数据接入

- 标准 Windows/Linux runtime wheel 编入可选 ROCm/HIP 基础后端（`ti.amdgpu`）。
  HIP runtime、驱动与 linker 由用户配置；不改变默认后端，不包含高级 Graph/渲染功能。
  支持边界和构建输入见 [ROCm 指南](rocm_backend.zh.md)。
- 公共 capability、provider status、execution/memory report，逐操作区分 Graph/search 支持。
- 使用用户提供的库执行 prepared/recorded matmul、稀疏操作、FFT 与 contraction；
  提供可选 Vulkan FFT/Parallel Sort 和 Toolkit 源码 addon。
- Texture sampling/storage 与 Graph 绑定改进，typed ray hit、dense-storage ray 绑定、
  Vulkan acceleration-structure 参数。
- 受管 texture mip/subresource、raster 设备输出与 prepared draw、显式 Vulkan SPD plan。
- Vulkan 梯度/mip 采样、各向异性与 LOD 控制；深度比较采样与 depth-only pass 支持 shadow map 消费。
- Vulkan graphics 支持多颜色附件、逐附件混合公式和深度状态，包含浮点及整数输出。
  便捷 `RasterPass` 仍为 RGBA8；HDR 应使用低层 graphics API。
- 在已说明的设备/provider 边界内提供原生 Vulkan/OptiX ray program、紧凑遮挡查询、
  alpha-mask 过滤与 opacity micromap 导入；不代替应用渲染器或透明算法。
- 公共 GPU 显示目标借用与显式 consumer completion，支持有界异步源资源复用。
  既有 Graph→Canvas 设备顺序与“允许覆盖仍被消费的源资源”是不同合同。
- 固定绑定的 prepared sort、compact/unique 和 operator plan。
- 在文档限定 dtype/layout/lifetime 下，提供 device-resident cuSOLVERDn Cholesky 与 AmgX 数据路径。

### 修复与升级注意事项

- 修正新版 HIP ABI、Windows AMDGPU 构建/二进制链接及 CUDA/AMDGPU 内存池所有权。
  AMDGPU 编入 wheel 不代表所有 AMD GPU/驱动组合已完成实机验证。
- 修正 Vulkan storage texture 写入、storage image format 保留、mixed Graph 提交边界与纹理 transition。
- 修正旧 Graph 失效报错、物化 executor 释放、observation 拒绝后的清理，以及已链接 graphics 能力报告。
- 修正 Texture 创建与 Graph 提交的锁顺序、并发 compute/display 录制顺序；
  最小化窗口继续处理事件。完成跟踪不要求默认全局同步。
- 减少重复绑定/准备，改进控制图和 solver 执行；具体收益仍需实际 workload 测量。
- CPU argument-upload 的延迟释放存储与 device memory 分开报告。
- 使用兼容 runtime/shim，不要求 source commit 相同。完整 recipe 搜索要求维护版 fork，不能以基础 CompileIQ 替代。
- 旧 physical identity schema 或变化的 provider/evaluation 合同可能要求重测；
  应重建等价 definition 并检查 applicability，不复制运行中 handle。
- 可选 vendor 库继续由用户配置。OptiX 由 Forge 提供 adapter/PTX，应用提供兼容 driver/vendor runtime；
  安装库不会自动切换算法。
- probe 或普通 kernel 成功，不能证明不受支持的 capture、dtype/layout 或数值组合可用。

使用方式见 [Graph 执行](graph_runtime_optimization.zh.md)、
[recipe 接入](graph_recipe_integration.zh.md)、
[硬件/provider](external_hardware_providers.zh.md)与 [API 参考](forge_api_reference.zh.md)。
渲染接入另见[原生 ray program](native_ray_programs.zh.md)和
[显示所有权/完成通知](display_frame.zh.md)。

## 0.6.2

- 扩展 Graph 自有存储、有界/有序物理 dispatch、执行计划、active worklist 与确定性归约选择。
- 改进 dense SNode executable 复用、Graph replay/绑定、workspace 所有权与 nested telemetry。
- 扩大 LinearOperator/SolvePlan 组合、直接 Field 使用与合格 provider 的 device-convergent 执行。
- 隔离 runtime/shim native 链接边界，改善 wheel 兼容性。
- 提供实验性的有限 MUSA 支持，不代表完整 CUDA 能力。

升级时逐操作核对 provider 表；后端可用不表示全部 solver、Graph 或硬件操作都受支持。

## 0.6.1

- task manifest、显式 task-launch policy 与 dispatch label，可关联 Graph/kernel 诊断。
- 扩展 device worklist、有界与嵌套 Graph、submission telemetry。
- 改进 SNode 创建/销毁、dense binding 复用与 sparse runtime 生命周期。
- 扩大 solver-plan/recordable operator 组合、直接 Field 绑定和 workspace-lane 提交。
- 改进 native CUDA primitive 及 runtime/JIT 资源管理。

## 0.6.0

- 结构化 Graph while/if/switch、有界嵌套控制、显式 telemetry、Vulkan device-written indirect dispatch。
- runtime-bound LinearOperator、实验性 SolvePlan/batch plan、provider 对应的 Krylov 方法与固定 pattern 数值更新。
- 受管 dense storage view、DLPack/external-allocation 互通及 CUDA–Vulkan 共享显示。
- 标准 CUDA primitive 使用 driver-only provider，普通执行不要求 CUB/CUDART 或本机 Toolkit。
- 改进缓存协调、runtime 生命周期、数值/AD 和 UI 布局。

升级时使用公共 `method="auto"` 或文档列出的显式 method，不依赖开发参考 `cuda_cub*`。
查询 indirect/control 的后端能力，重新核对数值容差。
runtime/shim 发行版本必须兼容，但 commit 相同不是配对标准。

## 0.5.0

- dense scalar/vector/matrix Field Graph 绑定与定义期 `template_args`。
- 加固异步 compute/display 提交、后端失败处理、Graph/资源生命周期与 reset。
- 公共 runtime statistics/trace、Graph diagnostics、完成 ticket 与严格 runtime 参数合同。
- native capability 描述、连续 RLE/unique 与可复用 segmented reduce/scan layout。
- 减少小应用的 runtime 保留内存。

native algorithms、最初的 Graph modernization、PrimitiveSequence、
DisplayFrame 和 compile profiling 已在更早版本提供，不属于 0.5.0 首次引入。

## 0.4.25

- 为 GGUI event API 增加 `poll=False`，阻止每帧重复更新 native cursor，使异步渲染
  循环可以只让 `window.show()` 执行事件泵。
- 使用 `EndFrame()` 平衡空 ImGui frame 生命周期，并跳过不必要的 ImGui draw 提交。


## 0.4.24

- 将常见 CUDA/Vulkan Field 与 ndarray 图像在 device 上 pack 为 RGBA8，并为连续
  `uint8` RGBA NumPy 图像使用直接 host 路径。
- 降低仅渲染帧开销，并修正 package/version metadata。


## 0.4.23

- 将平台原生 runtime 拆为 `taichi-forge-runtime`，保留小型 per-CPython
  `taichi-forge` shim。
- 修复 Vulkan ArgPack 重复更新，以及创建 sparse SNode 后的 CPU/CUDA dense native
  Field 访问。
- 增加 device-side 数值 checks/metrics 与 native Graph result node。
- 加固 Vulkan ArgPack mapping、小整数 SPIR-V、CUDART 链接、版本传播与发布 workflow。
- 退役过时的编译与 runtime 配置开关；迁移旧配置时请核对[配置指南](forge_options.zh.md)。


## 0.4.2

- 修复 ArgPack allocation 生命周期、Vulkan 小整数 Field、Vector/Matrix ndarray
  释放和 PrefixSum 内部 warning。
- 修复 hidden/offscreen GGUI window teardown，以及早期 Vulkan sparse-SNode
  inactive-read/全激活问题。


## 0.4.1

- 增加 `ti.compile_kernels()`、`ti.parallel_compile()`，扩展
  `ti.compile_profile()`、compile tier 与 offline-cache sharding/locking。
- 在既有 GraphBuilder/CGraph API 下现代化 Graph 执行，并加入 Forge native replay
  node 与 `PrimitiveSequence`。
- 增加 `ti.ui.DisplayFrame`、`Canvas.submit_frame()`、display statistics、
  packed-u32 Vulkan 直接显示、texture upload 和有界 in-flight frame。
- 优化 native primitive plan、workspace reuse、dense-field route 与 GGUI staging。


## 0.4.0

- 增加 Forge 稳定排序调度器，以及 CPU/CUDA/Vulkan sort、scan、compact、reduce、
  histogram、transform、gather、scatter、scatter-add、bucket-builder 与
  grouped-reduce 路径。
- 增加可复用 native plan/workspace、基于 capability 的 `method="auto"` fallback、
  多 dtype 与 Vulkan shader 实现。
- 增加 StructNdarray opaque payload 和 scalar/tensor member-view 路径。
- 增加 Vulkan offscreen，以及 Linux/GCC wheel 构建修复。


## 0.3.13

- 在 CPU、CUDA、Vulkan 上增加实验性固定容量 Hash SNode。
- 增加可选 active list、compact child pool、probe/list-generation telemetry、测试和
  benchmark。


## 0.3.12

- 增加 CUDA deterministic pointer slot、fast reset、sparse-list reuse 和更安全的
  pool 生命周期。
- 改进 Vulkan list-generation reuse、descriptor/resource cache、task-adaptive SPIR-V
  优化、lazy submit 与 runtime statistics。
- 让 GGUI window 在 reset 时退役，并增加 pipeline-cache 持久化。


## 0.3.11

- 增加 per-SNode CUDA sparse-pool auto-sizing、`element_list` budget tracing 和
  LLVM runtime 诊断。


## 0.3.9

- 将 `vk_max_active` 作为 Vulkan pointer SNode 与 CUDA sparse-pool sizing 的显式
  capacity hint。
- 完成首个广泛可用的公开 Vulkan sparse-SNode 发布线。


## 0.3.7

- 回退不安全的隐式 CUDA sparse-pool auto-sizing，在继续测量期间恢复保守行为。


## 0.3.5

- 增加 intermediate-list-generation 控制、ballot/grid-dimension 改进和显式 CUDA
  sparse-pool 调优参数。


## 0.3.4

- 为 bitmasked node 增加 clear-on-deactivate。
- 融合两级 sparse deactivation，并修复 index 校验。


## 0.3.2

- 增加 deterministic-slot pointer activation，消除全激活时 CAS/spin 导致的
  device-lost 路径。
- 对不能使用 deterministic slot 的 layout 保留已记录的 fallback。


## 0.3.1

- 通过 ambient zone 让 inactive Vulkan pointer-cell 读取返回 dtype 零值。
- 加固 pointer allocator、freelist、嵌套 SNode list generation 与 allocator metadata。


## 0.3.0

- 首次加入实验性 Vulkan `pointer`、`bitmasked`、`dynamic` SNode，包括 SPIR-V
  list generation 与 pointer allocation。
- 增加实验性 Vulkan quantized-field 开关；未支持 quantized 操作继续明确拒绝，
  不静默误编译。


## 0.2.4

- 扩展 per-kernel optimization level、compile profiling、materialize fast path、
  source/backend cache 隔离与原子 cache 写入。
- 增加缓存/并行 SPIR-V codegen 与 optimizer 复用，并避免嵌套 compiler pool
  oversubscription。
- 增加 memory-pool statistics、Vulkan buffer pool、compiler telemetry，并更新
  MSVC/UTF-8/toolchain 依赖。


## 0.1.3

- 在 LLVM 20/scikit-build-core 工具链上确立 `taichi-forge` 发行包与
  `taichi_forge` import 身份。
- 增加首批 compile profiling、cache warmup、compiler tier 与后端隔离 cache 控制。
- 发布 Python 3.10-3.14 的 Windows/Linux wheel 线。


## 0.1.2

- 修复剩余 Python import/rewrite 问题。
- 在发行构建路径中开放 CUDA 编译选项。


## 0.1.1

- 将 Python import tree 从 `taichi` 重命名为 `taichi_forge`。
- 修复新包身份下的 scikit-build-core 安装路径、manifest、package data、示例与内部
  import。


## 0.1.0

- 将 Python 构建迁移至 scikit-build-core，并建立最初的 `taichi-forge` 发行包身份。
- 在保留 upstream Taichi DSL 模型的同时，开始 Forge 专用构建/工具链与编译配置线。
