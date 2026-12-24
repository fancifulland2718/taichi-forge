# Python ndarray 兼容性修复：验证与交接

日期：2026-12-02。用户迁移说明：[中文](python_array_migration.zh.md) / [English](python_array_migration.en.md)。

本分支按持续目标维护。下面保留第一轮对照结果；后续验证与当前剩余问题见文末。
现有 PR 保持草稿，不以提交 PR 作为工作结束条件。

## 起点与环境

- 远端：`fancifulland2718/taichi-forge`，固定起点
  `c1d7167a5e84483f4b4c3f5a29936b1a1d0ee9cd`，分支 `codex/public-python-array-compat`。
- Cloud：Linux x86_64、glibc 2.41，5 个逻辑 CPU，约 18 GB 内存；无可见 GPU 设备节点。
  GitHub 拉取和 PyPI 安装成功。没有 LLVM、CMake、Ninja 工具链，未尝试完整原生构建。
- 两个隔离环境：CPython 3.12.14、NumPy 2.5.5；分别安装 PyPI
  `taichi==1.7.4` 和 `taichi-forge==0.7.1` / `taichi-forge-runtime==0.7.1`。
  Forge wheel 的启动信息是 LLVM 20.1.7、commit `b832fadd`；上游为 LLVM 15.0.4、`b4b956fd`。
- 修复测试实际导入 checkout 下的 Python 源码，通过 `_lib/core/` 中一个被 Git 忽略的
  符号链接加载已发布的 CPython shim，并使用已发布 runtime。没有修改二进制或 ABI 校验。
  同样配置的独立 baseline worktree 用于修复前对照。

这组测试执行了真实 CPU kernel，不是模拟校验器。它不代表当前完整原生源码已构建，
也不代表 CUDA/Vulkan、Paddle 或 GPU 性能已经实测。PyTorch CPU 已在后续验证中补充。

## 依据与选择

[Taichi v1.7.4 的 ndarray 文档](https://github.com/taichi-dev/taichi/blob/v1.7.4/docs/lang/articles/basic/ndarray.md)
明确约定：省略 dtype/ndim 时推断，显式指定时校验，不匹配时报错。
对照源码固定在 tag `v1.7.4`，commit `53fd5f9d299b82ad4c6f2382a5a15e4d364b525b`。

| 场景 | 上游 1.7.4 wheel | Forge 0.7.1 wheel / 固定起点源码 | 修复源码 |
| --- | --- | --- | --- |
| init 前声明 `ndarray(float/int)`，随后以 f64/i64 初始化并传入 owned ndarray | 接受 | 拒绝，错误期望已缓存的 32 位类型 | 接受；reset 后跟随新默认类型 |
| `ndarray(float/int)` 接收匹配的 NumPy dtype | `AttributeError` | `AttributeError` | 接受；错 dtype 给出参数名和类型错误 |
| `ndarray(ndim=1)` 接收二维 NumPy 数组 | 意外接受 | 意外接受 | 拒绝 |
| vec3<f32> 注解接收 `(N,3)` float64 数组 | 意外接受 | 意外接受 | 拒绝 |
| `matrix(2,None)` 注解接收首个元素维度为 4 的数组 | 意外接受 | 意外接受 | 拒绝，保留未指定列数的泛化 |

第一项是相对上游的真实退化；其余是继承的实现缺口，不应继续覆盖公开的类型约束。
固定起点的部分矩阵场景由回归测试确认，其余表格场景另有独立 kernel 探针。

代表性用法的保留证据：

- [官方 stable_fluid_graph 示例](https://github.com/taichi-dev/taichi/blob/v1.7.4/python/taichi/examples/graph/stable_fluid_graph.py)
  广泛使用只指定 `ndim` 的注解；官方 ndarray 教程演示外部 NumPy 矩阵元素。
  既有 `test_numpy_ndarray_dim_check` 验证该教程模式，本次相关测试包括 owned ndarray 和 Graph 调用。
- [taichi_elements 粒子输入](https://github.com/taichi-dev/taichi_elements/blob/d19678869a28b09a32ef415b162e35dc929b792d/engine/mpm_solver.py#L1082)
  使用 `@ti.data_oriented`、泛型 `ti.types.ndarray()` 和 NumPy 到向量 field 的赋值。
  新测试保留这一缩减模式，分别传入 float32/float64。未运行整个 MPM 应用。
- 历史 `element_shape`、dtype 转换的 `from_numpy()`、Fortran 数组复制回写、
  managed DLPack、StructNdarray 与 ndarray view 的相关既有测试也进入验证。

## 结果与复现

新增文件 `tests/python/storage/test_ndarray_annotation_compat.py` 共 11 项：
固定起点 **9 失败、2 通过**；修复后 **11 通过**。同时测试成功调用之后换入错误参数，
确认已有编译缓存不会绕过约束。迁移文档中的中英文示例代码相同，已独立执行通过。

在具有匹配原生构建的源码环境中，从仓库根目录运行：

```bash
PYTHONPATH=python TI_WANTED_ARCHS=cpu TI_OFFLINE_CACHE=0 \
  python -m pytest tests/python/storage/test_ndarray_annotation_compat.py -q

PYTHONPATH=python TI_WANTED_ARCHS=cpu TI_OFFLINE_CACHE=0 \
  python -m pytest tests/python/interop/test_numpy.py tests/python/interop/test_numpy_io.py \
  tests/python/storage/test_ndarray.py tests/python/storage/test_ndarray_argument_snapshot.py \
  tests/python/interop/test_external_storage_interop.py -q --tb=short
```

本次 Cloud 使用 `/workspace/venvs/forge/bin/python`，并设置
`XDG_CACHE_HOME=/workspace/.cache`。第二组结果为 **189 通过、12 跳过、4 失败**，
耗时约 63 秒。4 项失败分别在固定起点重现，不能计作本次修复的成功验证：

| 测试（均位于 test_ndarray.py） | 实际失败与交接 |
| --- | --- |
| `test_ndarray_native_zero_fill` | 开发源码调用 `Program.fill_uint64`，发布 shim 尚无该方法。需要配套的当前原生构建。 |
| `test_ndarray_64bit_scalar_fill_no_compile` | 同上。 |
| `test_ndarray_launch_context_rejects_stale_resource_generation` | 测试传入 `CompiledKernelData`，绑定要求 `KernelExecutionHandle`；需要原生执行接口 owner 核对当前测试与接口。 |
| `test_arg_not_match` | 已正确拒绝输入，但测试要求旧 `VectorType[...]` 文本，当前描述为 `[Tensor (...) ...]`。这是既有断言与类型描述格式不一致。 |

最小的原生配套问题复现（在本次源码 + 发行 shim 环境）：

```python
import taichi_forge as ti
ti.init(arch=ti.cpu)
ti.ndarray(ti.f64, shape=3).fill(2.5)  # AttributeError: Program.fill_uint64
```

这不是对成套发行 wheel 的缺陷判定。其余失败可直接用上表测试名作为 pytest selector。
后续检查已修正旧 launch 测试与错误文本断言，见下面持续维护记录。
两项 64 位填充仍需要配套原生构建；没有修改原生执行接口或编译选项来适配旧 shim。

源码语法检查、新回归文件的 Black 25.1.0（120 列）检查及 `git diff --check` 通过。
原始探针、修复前后输出、相关测试及 baseline 失败日志保存在本次 Cloud 的
`/workspace/scratch/ndarray-*.log`，并随交接提供压缩包。

## 持续维护：发行 build 2、PyTorch 与 reset 后的数据操作

后续环境使用官方 Release 中的成套 0.7.1 build 2 wheel，CPython shim 启动信息为
`b9dafb2a`，仍使用 LLVM 20.1.7；另安装 `torch==2.5.1+cpu`，没有 CUDA runtime 依赖。
环境位于 `/workspace/venvs/forge-build2`。本分支源码的被忽略 shim 链接现指向此环境，
旧 PyPI 环境及第一轮 baseline 保留供对照。

轻量检查确认：build 2 仍没有 `Program.fill_uint64`，但使用其成套前端时
`ti.ndarray(ti.f64, 3).fill(2.5)` 正常。开发源码新增的 native fill 不能用发布 shim
冒充验证，因此停止继续更换环境，保留这两个测试的明确配套限制。

已落实的后续修改：

- `test_arg_not_match` 保留错误类型、参数名、期望／实际类型信息检查，去掉对旧
  `VectorType[...]`／`MatrixType[...]` 内部拼写的依赖。
- stale-generation 测试使用正式实现当前的 `compile_and_launch_kernel` 入口；
  仍注入过期 generation，确认它被拒绝且新分配的数据没有改变。两项旧失败均已通过。
- `test_fused_kernels` 不再要求本可使用 native copy 的传输强制编译 kernel；
  改为每个整体传输至多新增一个 helper，并增加非零数据、Torch 修改及回传结果的检查。
- ndarray 数据操作在访问存储前检查 runtime 有效性。原先 reset 后的 host 读写、
  填充与复制会触发 `NoneType` 属性错误或原生 null-pointer 错误；现在报告所属
  runtime 已 reset。检查也覆盖保留的向量元素访问器和 StructNdarray 成员传输。
  没有修改分配、释放、原生所有权或 JIT/AOT 机制。
- ndarray 注解回归增加六项 PyTorch CPU 路径，覆盖 dtype 别名、只指定 ndim、
  向量／矩阵标量 dtype，以及成功调用后更换错误参数。

新增生命周期回归在修改前 **6 项全部失败**；修改后 **6 项全部通过**。
其中结构数组使用 1 MiB payload，包含可进入 native host-transfer 路径的成员 view；
分别检查 reset 后尚未 init、以及重新 init 后访问旧对象，并确认新对象不被破坏。
注解与生命周期两组共 **23 项通过**（17 + 6）。

```bash
PYTHONPATH=python TI_WANTED_ARCHS=cpu TI_OFFLINE_CACHE=0 \
  python -m pytest tests/python/storage/test_ndarray_annotation_compat.py \
  tests/python/storage/test_ndarray_runtime_errors.py -q
```

扩大的证据按实际运行记录，避免相加重复测试数：

| 检查范围 | 结果 | 日志 |
| --- | --- | --- |
| 既有注解、kernel 装饰器、参数错误、参数绑定、data-oriented class、field、FieldsBuilder | 247 通过、1 跳过 | `python-api-followup-cpu.log` |
| ndarray、参数 snapshot、external storage、Torch IO/AD；排除两项已确认缺少 native 方法的填充测试，以及名称含 gpu/cuda 的测试 | 177 通过、8 跳过、10 未选中 | `python-api-followup-related.log` |
| 更新后的注解与生命周期专项 | 23 通过 | `ndarray-lifetime-and-annotations.log` |
| 加入 1 MiB struct/member 后的生命周期复测 | 6 通过 | `ndarray-lifetime-final.log` |

日志均在 `/workspace/scratch/`。旧 Torch 计数断言的失败保存在
`python-api-torch-before.log`；生命周期修复前六项失败保存在
`ndarray-lifetime-before.log`。

另对 dense field 的轴顺序进行了上游／Forge CPU kernel 对照：scalar 与 vector field
的 kernel 写入 → NumPy 读取、NumPy 上传 → kernel 读取、不同声明轴顺序之间的
`copy_from()` 都保留逻辑坐标值，未发现退化；没有为这个已排除的候选增加兼容层。
探针与输出是 `probe_field_layout.py`、`field-layout-{upstream,forge}.log`。

这一阶段的官方 CPU 程序与外部数组 AD 后续结果见下节。GPU 与完整当前原生构建
仍未实测；两项 64 位 native fill 的配套限制仍有效，不将其计入通过项。

## 官方数值程序、直接 tensor AD 与初始化复查

继续使用同一分支和 build 2 环境；没有合并主分支、重新搭建原生系统或推进 PR。
本轮数值检查没有调低示例规模，也没有修改 kernel、编译档位或数值算法：

- 上游 `autodiff/jacobian.py`：50 个参数、100 个输出，完整计算前向及反向 Jacobian；
  去掉 Matplotlib，明确 `arch=ti.cpu`。两种模式都与解析正弦外积比较。
  上游 1.7.4 与 Forge 的最大绝对误差均为 `1.3692363584338896e-6`。
- 上游 `simulation/mpm88.py`：保留 8192 粒子、128×128 网格、随机初始化和全部
  P2G/grid/G2P 数值代码；用 10 个 substep 替换 GUI 无限循环，并改用 CPU。
  每步检查有限值、正体积、粒子仍在域内和总质量；最终平均竖直位移应为负。
  两个版本均通过。脚本记录中 Forge 的质量为 `0.1249999925494194`、上游为 `0.125`，
  预期为 `0.125`；使用容差检查，没有逐位或性能比较。

可复现入口已加入分支：[`misc/validate_python_api_examples.py`](../../misc/validate_python_api_examples.py)。
它从固定上游提交 `53fd5f9d299b82ad4c6f2382a5a15e4d364b525b` 读取原始源码，
仅替换 import、设备选择和展示／终止部分，再加数值断言。脚本不依赖 Matplotlib 或 GPU。

```bash
# 只需取得一次上游 Git 对象，不改当前分支。
git fetch https://github.com/taichi-dev/taichi.git tag v1.7.4

# 在 taichi==1.7.4 环境运行；两个环境均需 NumPy。
python misc/validate_python_api_examples.py --package taichi
# 在与本分支配套的 Forge 环境运行。
PYTHONPATH=python python misc/validate_python_api_examples.py --package taichi_forge
```

两份完整输出为 `/workspace/scratch/official-examples-{upstream,forge}.log`。
这是无界面数值部分的执行，不代表 GUI、长期仿真稳定性或 GPU 已验证。

| 检查范围 | 结果 | 日志（`/workspace/scratch/`） |
| --- | --- | --- |
| 直接 ndarray/Torch 自动微分，含解析梯度、gradcheck、Tape、向量和循环控制流 | 89 通过、1 跳过 | `python-api-ndarray-ad.log` |
| 初始化参数、环境选项、显式覆盖、错误参数及版本要求 | 49 通过 | `python-api-init-runtime.log` |
| 更新后的注解、生命周期及既有 deepcopy／copy_from | 30 通过、160 未选中 | `ndarray-copy-and-typed-ad-after.log` |

AD 输出中的 PyTorch non-leaf `.grad` 和调用非 Taichi 函数的警告有保留，
没有隐藏警告来换取通过数。数值／梯度断言均通过。额外的 `float` 注解探针与新增回归
确认手动 `.grad()`、`Tape` 的梯度正确；新增回归要求两条路径均得到 `[2, -4, 6]`。
新增两项纳入 `test_ndarray_annotation_compat.py`，现为 19 项，其中 8 项使用 Torch CPU。

生命周期复审发现原补丁遗漏了公开的 `copy.deepcopy()`：源 ndarray 已 reset 时，
实现先创建目标，尚未 init 会产生 `NoneType.create_ndarray`，重新 init 后会先做无用分配。
在 scalar/vector/matrix/struct 的四个 deepcopy 入口提前检查源 runtime；没有改变复制算法。
回归加入 matrix 和 deepcopy 后，修复前 **4 失败、4 通过**，修复后 **8 通过**，
且既有有效数组复制测试通过。修复前日志为 `ndarray-deepcopy-before.log`。

确认并保留的行为：

- 对外 dtype/ndim/元素 shape 的检查在梯度路径仍适用；泛型输入与 dtype 转换保留。
- Forge 普通 primal 调用延迟创建 Torch `.grad`；上游 1.7.4 在 primal 中也创建零梯度。
  手动反向需要设置输出种子，Tape 自行设置 loss 种子。迁移说明补充这一既有差异。
- `require_version` 对照 Forge 自身版本，`compile_tier="fast"` 是当前前端有意默认值。
  本任务不把它们改成上游版本号或编译默认值。
- 轴顺序传输、装饰器／data-oriented 绑定、初始化和本轮官方数值路径均未发现需要修复的退化。

剩余交接仍集中于同一个原生配套问题：运行当前源码中的
`test_ndarray_native_zero_fill` 和 `test_ndarray_64bit_scalar_fill_no_compile`，需要
包含 `Program.fill_uint64` 的配套 shim。对应定义／导出位于
`taichi/program/program.{h,cpp}` 和 `taichi/python/export_lang.cpp`，由原生构建／发布维护者
用当前源码产物复测；最小复现见上节。没有据此认定成套 0.7.1 wheel 存在填充缺陷。
GPU、当前完整原生构建以及长期模拟尚未实测。本分支的改动可以独立审阅，既有 PR 保持草稿。

用户要求继续扩大检查后，新一轮问题与逐项修复记录移至
[公开接口问题清单](python_api_issue_inventory.md)，包括 field 过期访问崩溃、
结构体参数诊断和只读 NumPy 输入的分析边界。前面的阶段计数保留为历史证据。

## 返回值／断言的原生效果分析：局部构建证据

接续 `8b6d4fe`。`graph_kernel_metadata.cpp` 不再因为存在返回值就跳过读写分析，
并为 ReturnStmt／AssertStmt 保留独立的副作用和组合限制。缓存 schema 增至 106，
避免旧缓存继续提供不完整摘要。公开数组绑定沿用前一提交的正式 metadata 接口。

Cloud 有 GCC 14.2，可在不启用 LLVM 的情况下编译 IR／分析组件。只取得仓库锁定的
spdlog、googletest、Eigen 子模块，使用实际 IR、类型、遍历器及效果分析源码链接了一个
独立 GTest 可执行文件；没有链接发行 runtime、伪造分析结果或替换其内部符号，
也没有编译完整原生系统。局部构建过程中缺少头文件和依赖符号的日志一并保留。

| 检查 | 结果 | 日志（`/workspace/scratch/`） |
| --- | --- | --- |
| 原生分析首组，语义修改前 | 4 失败、2 通过 | `native-effects-before.log` |
| 同组，语义修改后 | 6 通过 | `native-effects-after.log` |
| 加入循环内分支断言及正常逐元素对照 | 7 通过 | `native-effects-final.log` |
| 新公共回归，仍使用发行 build 2 的旧 native 分析 | 4 失败 | `readonly-boundaries-released-native.log` |

前三项测试有重叠，不累加。原生回归文件为
`tests/cpp/analysis/graph_kernel_metadata_test.cpp`，由既有 CMake glob 纳入
`taichi_cpp_tests`；配套构建后运行 `taichi_cpp_tests --gtest_filter=GraphKernelMetadata.*`。
Cloud 局部构建脚本是 `/workspace/scratch/native-effects/build.py`，产物为同目录的
`graph_metadata_tests`；证据包保留脚本、生成头文件、编译命令配置及依赖提交。
若复用脚本验证其他源码版本，应先移除其构建目录中的 `.o` 文件，避免该临时脚本的
仅源文件时间戳缓存漏掉头文件改动。

公共复现入口：

```bash
PYTHONPATH=python TI_WANTED_ARCHS=cpu TI_OFFLINE_CACHE=0 \
  python -m pytest tests/python/interop/test_readonly_numpy_kernel_boundaries.py -q --tb=short
```

返回读取、带断言读取应正确产生输出且能重复调用；非法写入应保留原 field 和数组，
再换入可写实参继续执行。发行 runtime 上的失败证明问题仍能复现，不能算修复后验证。
该阶段尚未完成公共端到端验收；下一节记录匹配 CPU 构建的实际执行结果。
没有添加 xfail 或替换 metadata。real_func／AD 的效果传播继续留在本分支维护。

## H-14：匹配源码的 CPU 原生执行

接续 `fa19a42`，用户批准有界的 Fortran 布局扩展，限定只影响 CPU。
直接绑定 C／Fortran 连续 NumPy 的实际指针，沿用同步调用期所有权。
布局槽增加 CPU 模式 2，矩阵分量 lowering 和 LLVM 地址形成保留真实物理布局；
不同 CPU 数组参数不再被误判为一定不共享存储。后者覆盖后端临时块中的 offload，
否则 full 档仍会返回其他参数写入前的旧值。GPU 路径和默认编译选项不变。

### 构建身份与范围

Cloud 仅有 x64 CPU，Python 3.12.14、GCC 14.2、NumPy 2.5.5。
使用仓库公开 release `llvm20` 的 LLVM 20.1.7 预编译 SDK，SHA256：
`b17e5e711a7e8b98ee99419fa79b3c7cc305d9a35ffa62ae2658ea8ecb4395ba`。
CPU Python native 库从本分支源码构建，runtime bitcode 也来自本分支，使用 clang 19.1.7。
独立验证 venv 不安装发行版 native/runtime wheel；Python runtime 辅助模块来自
`packaging/runtime/src`。日志 banner 的 `fa19a42f` 是配置时父提交，实际含本阶段源码改动。

构建仅启用 LLVM／CPU Python target，未重编译 LLVM，未启用 GPU、C API 或 GGUI。
宿主 C++ 使用 `-O0 -g0` 降低构建成本，这不是 DSL kernel 的编译选项。
本分支补齐 CPU-only 配置中缺失的 backend 条件编译和三个 !Vulkan 方法定义；
开启相应 GPU 后端的实现保持原样。

H-14 验证时，两个共享构建问题通过本地 CMake overlay 处理，当时尚未修改仓库 CMake
（后续正式修复及无 overlay 验证见本文 H-19/H-20）：

- 单体构建的 `llvm_runtime`／`llvm_codegen` 静态库循环依赖缺少反向边，导致 import
  出现未解析的 Taichi 符号。overlay 声明实际静态库依赖，没有使用发行二进制或替代符号。
- `core.h` 取消 `NDEBUG`，pybind 头文件先后顺序使 `arg_v` 在不同翻译单元具有不同布局。
  宿主 O0 构建在 import 时发生 invalid free；统一 `taichi_python` target 的
  `PYBIND11_DETAILED_ERROR_MESSAGES` 后解决。保留 backtrace 和构建 owner 交接，
  不宣称标准单体构建已完全修好。

环境记录、overlay、配置命令、局部原生构建脚本和诊断日志包含在
`/workspace/artifacts/python-api-cpu-shared-storage-validation.tar.gz`。

### 必要证据

| 检查 | 结果 | 日志（`/workspace/scratch/`） |
| --- | --- | --- |
| 7 个新共享视图反例，上游 1.7.4／发行 build 2 | 两者均 7 失败 | `cpu-fortran-{upstream,release}-before.log` |
| 初始布局修复后，full 档 | 2 失败、13 通过；内存正确但返回旧值 | `cpu-fortran-full-tier.log` |
| 修正 CPU 别名分析和 detached offload 后，full 档 | 15 通过 | `cpu-fortran-full-tier-final.log` |
| 数组共享、只读、NumPy IO、ndarray、ArgPack、参数快照、init 保留 | 240 通过、14 跳过 | `cpu-fortran-regression-final.log` |
| full 档独立进程冷／热缓存 | 各 7 个用例通过；热运行 11 次磁盘命中 | `cpu-fortran-cache-{cold,warm}-final.log` |
| 局部原生布局绑定、矩阵分量、CPU 参数别名 | 5 + 1 + 2 通过 | `fortran-binding-tests.log`、`cpu-component-index-tests.log`、`cpu-array-alias-tests.log` |
| H-11 已有 CPU sparse uneven-splits 回归 | 1 通过 | `cpu-uneven-splits-current-native.log` |

各组有重叠，不累加。14 个跳过保留现有依赖／能力条件，没有新加 skip 或 xfail。
240 项包含此前因发行 shim 不配套而无法验证的 native zero/64-bit fill，以及 H-06
返回值／debug 断言的 4 项公共回归。H-11 使用固定起点已有修复，未另改 runtime。
GPU／ARM 分支只有元数据及 IR 单元对照，没有设备执行或性能测量。

在已有匹配 CPU 构建的 checkout 中：

```bash
PYTHONPATH=python:packaging/runtime/src TI_WANTED_ARCHS=cpu TI_OFFLINE_CACHE=0 \
  python -m pytest tests/python/storage/test_cpu_fortran_storage.py \
  tests/python/interop/test_readonly_numpy_inputs.py \
  tests/python/interop/test_readonly_numpy_kernel_boundaries.py \
  tests/python/interop/test_external_array_aliases.py tests/python/interop/test_numpy.py \
  tests/python/interop/test_numpy_io.py tests/python/storage/test_ndarray.py \
  tests/python/storage/test_argpack.py tests/python/storage/test_ndarray_argument_snapshot.py \
  tests/python/runtime/test_init_state_preservation.py -q --tb=short

PYTHONPATH=python:packaging/runtime/src TI_WANTED_ARCHS=cpu TI_COMPILE_TIER=full \
  python -m pytest tests/python/storage/test_cpu_fortran_storage.py \
  tests/python/interop/test_readonly_numpy_kernel_boundaries.py -q --tb=short
```

此 Cloud 的环境封装为 `/workspace/scratch/run-cpu-validation.sh`；缓存探针为
`probe_cpu_fortran_cache_final.py`，独立运行两次并检查实际 disk-cache 日志。
新增公共测试中的整向量／矩阵别名用例显式指定 full，防止默认 fast 掩盖优化错误。
布局绑定、分量、别名原生用例也由既有 CMake glob 纳入 `taichi_cpp_tests`。

仍保留暂存的两种路径是同时关闭两项 scalarization，以及调用含有未知效果的只读
Fortran 参数；这些路径尚不保证不同布局共享。real_func／AD 效果传播继续维护，
native Program 初始化失败回滚与任意手工 SNode 建树事务不在已验证范围内。

## H-06：CPU real_func 的合法只读调用与失败恢复

接续 `ee5d55b`，沿用上节 CPU 原生构建，只增量编译效果分析、数组来源分析、缓存 key
和 compilation manager；没有重新搭建工具链或启用其他后端。
`graph_kernel_metadata.cpp` 现在逐调用点映射非递归 CPU 函数的真实读写效果，
复用既有 descriptor-origin 证明及参数展开顺序。摘要识别函数访问降低后的 dense field
存储，并保留 call 同步、非逐元素 footprint 及融合边界。Python 绑定没有新增特殊豁免。
CPU cache schema 从 107 升为 108，GPU 保持 106 和原有 side-effect 判定。

| 检查 | 结果 | 日志（`/workspace/scratch/`） |
| --- | --- | --- |
| 首组 6 项公开复现，修复前 | 5 失败、1 通过 | `readonly-real-func-before.log` |
| dense field 捕获路径，补齐 lowered storage 前 | 1 失败 | `readonly-real-func-dense-before.log` |
| 最终 9 项新回归 | 全部通过 | `readonly-real-func-final.log` |
| 函数、Graph 效果、field 绑定、返回值、共享／只读数组 | 86 通过、1 项未运行 | `readonly-real-func-related-final.log` |
| full 档新回归 + H-14 + 返回／断言边界 | 24 通过 | `readonly-real-func-full-final.log` |
| full 档跨进程缓存 | 冷／热各 6 用例通过，热运行 9 次磁盘加载 | `readonly-real-func-cache-{cold,warm}.log` |
| 既有局部原生效果分析测试 | 7 通过 | `readonly-real-func-ir-tests-final.log` |
| 递归／ti.ref 剩余边界 | 两个正常可写调用通过，摘要仍 opaque | `readonly-real-func-opaque-boundaries.log` |
| H-17/H-18 用同一份匹配 CPU 库验收 | 初始化／field 构造失败恢复 27 通过 | `python-api-recovery-current-native-final.log` |

各组有重叠，不累加。唯一未运行项为
`test_real_function_bodies_distinguish_memory_and_aot_code_identity` 的独立 AOT runtime
加载：当前 CPU Python 构建没有启用 C API，原始运行在模块加载时报 native runtime
缺失，日志 `readonly-real-func-related.log` 保留。最终命令只排除此项，没有增加 skip／xfail，
也没有混入发行 runtime 来宣称匹配构建通过。

新回归 `tests/python/interop/test_readonly_numpy_real_func.py` 覆盖嵌套调用、结构体参数展开、
不同调用点的参数重排与多重角色、矩阵返回／mmap、ArgPack 和不同布局只读别名。
失败前 field=19、原数组及前一个函数调用的输出保持不变；改成可写实参后同一 kernel
继续执行。dense vector field 连续两次累加得到期望结果。Graph 回归同时验证完整
资源摘要仍保留同步和不透明 footprint，不能将两个相关调用并行或按逐元素融合。

```bash
PYTHONPATH=python:packaging/runtime/src TI_WANTED_ARCHS=cpu TI_OFFLINE_CACHE=0 \
  python -m pytest tests/python/interop/test_readonly_numpy_real_func.py \
  tests/python/graph/test_graph_resource_effects.py tests/python/kernels/test_real_func_field_binding.py \
  tests/python/kernels/test_real_func_return_lifetime.py tests/python/kernels/test_function.py \
  tests/python/storage/test_cpu_fortran_storage.py tests/python/interop/test_readonly_numpy_inputs.py \
  tests/python/interop/test_readonly_numpy_kernel_boundaries.py \
  -k 'not test_real_function_bodies_distinguish_memory_and_aot_code_identity' -q --tb=short

PYTHONPATH=python:packaging/runtime/src TI_WANTED_ARCHS=cpu TI_COMPILE_TIER=full \
  python -m pytest tests/python/interop/test_readonly_numpy_real_func.py \
  tests/python/storage/test_cpu_fortran_storage.py \
  tests/python/interop/test_readonly_numpy_kernel_boundaries.py -q --tb=short
```

本环境使用同一个 `/workspace/scratch/run-cpu-validation.sh`，独立缓存探针为
`probe_readonly_real_func_cache.py`，剩余机制探针为 `probe_real_func_effect_boundaries.py`。
源码差异、前后日志、命令与二进制身份保留在
`/workspace/artifacts/python-api-real-func-effects-validation.tar.gz`。

本阶段没有支持递归效果不动点、ti.ref 来源追踪、AD 或未知内部调用的完整只读证明。
这些路径仍可能使用旧的 Fortran 暂存／回写。对已证实的 CPU 普通调用，本轮完成的是
合法读取、真实共享与失败后的继续执行，不是只增加一个拒绝入口。
上述为 `a9ef477` 阶段的边界；后续标量引用与反向 AD 的结果见本文最后一节。

## H-19/H-20：Forge 构建修复

接续 `a9ef477`，优先处理 Forge 当前实现的问题，不继续扩展上游遗留的输入兼容范围。
本阶段不改变 Python／DSL 公共合同或 kernel 默认编译选项，无需修改用户程序。

- **H-19：静态库依赖。** `llvm_runtime` 的 AOT builder/loader 调用 Forge 增加的
  `unified_bitcode` 和 `cuda_graph_gate`，但 CMake 原先只声明反方向依赖。
  正式声明 `llvm_runtime → llvm_codegen`，由 CMake 处理已有静态库环的重复扫描。
  仅在 `STATIC_LIBRARY` 目标上声明；split runtime 直接汇集 OBJECT libraries，
  不给它引入 CMake 不支持的非静态目标环。没有移动实现或改写 JIT/AOT。
- **H-20：绑定类型布局。** `core.h` 取消 `NDEBUG`，使 pybind 的 `arg_v` 是否包含
  `std::string` 成员依赖头文件顺序，模块初始化时可能调用另一布局的析构函数。
  正式为 `_ti_pybind_compile_targets` 统一定义 `PYBIND11_DETAILED_ERROR_MESSAGES`，
  覆盖普通模块、split bindings 和 prebuilt-runtime shim 的相应编译目标。
  这是 Forge 中已定位的缺陷；没有以本次证据断言上游相同构建条件下不存在该问题。

本次复用已有 CPU 构建目录及 SDK，清空 `CMAKE_PROJECT_INCLUDE` 后重新配置、增量构建。
没有替换 native 符号或使用发行 runtime。配置仍为 GCC 14.2、LLVM 20.1.7、pybind11 3.1.0、
Python 3.12.14，宿主使用此前的 `-O0 -g0 -DNDEBUG` 和 `-include utility`。
这验证正式 CMake 中的两项修复，不代表默认 Release 优化、所有发行依赖组合或 GPU 已验证。
split runtime 只完成独立配置／生成，没有执行其二进制；独立 AOT C runtime 仍未验收。

| 检查 | 结果 | 日志（`/workspace/scratch/`） |
| --- | --- | --- |
| 无 overlay 的单体 CPU 原生配置与构建 | 成功，模块无未解析的 `taichi::` 符号 | `cpu-no-overlay-configure.log`、`cpu-no-overlay-build.log`、`cpu-no-overlay-unresolved.txt` |
| 单体／split 编译命令 | 各 14 个绑定编译单元均具有统一 pybind 定义；overlay 为空 | `cpu-no-overlay-build-audit.json` |
| split runtime 独立 CMake 配置／生成 | 成功，没有 OBJECT target 循环依赖 | `cpu-split-configure-check.log` |
| Python 原生回归及进程正常退出 | **52 通过** | `cpu-no-overlay-regression.log` |

新增 `test_unified_cpu_export_without_standalone_runtime` 实际导出 unified bitcode、核对归档中的
kernel 与签名，并在同一会话继续 JIT 执行得到 `[3, 4, 5, 6]`；不依赖独立 AOT C runtime。
其余回归复测普通 AOT 导出、storage view、数组共享、real_func 只读输入、返回值／断言边界，
以及 init／field 声明失败后的状态保留。

```bash
PYTHONPATH=python:packaging/runtime/src TI_WANTED_ARCHS=cpu TI_OFFLINE_CACHE=0 \
  python -m pytest -q \
  tests/python/aot/compilation/test_aot_unified_bitcode.py::test_unified_cpu_export_without_standalone_runtime \
  tests/python/aot/execution/test_aot.py::test_llvm_aot_declares_bitcode_payload \
  tests/python/aot/execution/test_aot.py::test_llvm_aot_dense_resource_contract \
  tests/python/storage/test_storage_view.py::test_storage_view_describes_existing_dense_storage_without_copy \
  tests/python/storage/test_storage_view.py::test_storage_view_shadow_checks_existing_algorithm_descriptors \
  tests/python/interop/test_external_array_aliases.py tests/python/interop/test_readonly_numpy_real_func.py \
  tests/python/interop/test_readonly_numpy_kernel_boundaries.py \
  tests/python/runtime/test_init_state_preservation.py tests/python/storage/test_field_creation_recovery.py
```

配置脚本、前后证据、补丁和 SHA-256 manifest 另存于
`/workspace/artifacts/python-api-forge-build-repair-validation.tar.gz`。

## CPU 标量引用与反向 AD：上游遗留问题

接续 `05152b5`，修复 H-06 的两类正常用法，并补齐 H-21：

- 非递归 `real_func` 的 `ti.ref` 从形式参数沿 `ReferenceStmt` 追溯实际资源，
  保留结构体／向量参数展开、调用点参数重排和嵌套引用；局部变量不会被误算成外部数组。
  合法只读输入与可写别名继续共享真实 CPU 存储；已知写入在启动前报告错误并保留已有状态。
- CPU 的反向 AD 在求导后收集 primal／gradient 的独立读写，局部 AD 栈不会造成假外部写入。
  保留 AD 的同步和融合边界，未知副作用仍为 opaque。没有新增执行时复制或改变 kernel 默认选项。
- dense field 元素作为 CPU real_func 的引用实参时，补齐其地址 lowering，避免未降低的
  `GlobalPtrStmt` 进入 LLVM codegen。仅覆盖已常驻的 dense 存储，不扩展稀疏激活规则。

官方 1.7.4 的只读数组／AD 证据沿用此前对照。新增 dense 引用探针在官方 wheel 中报
`Global Ptrs should have been lowered` 后进程退出 -6；修复前 Forge 抛 RuntimeError，修复后
局部变量返回 5、field 从 4 更新到 9。新增的前向 AD 外部数组探针在两者中均报类型断言；
上游在打印异常结果后还退出 -11，不能将其记为正常完成。该前向路径尚未修复。

### 必要验证

仍使用匹配源码的 x64 CPU native 构建、LLVM 20.1.7 和宿主 O0；未使用发行 runtime，未执行 GPU。
增量构建发现本环境 Ninja 的记录反复触发 119 个目标重建，停止重复构建后，直接复用实际
`compile_commands.json` 和 CMake 生成的链接命令重编译修改的分析／lowering 文件。
完整首次构建、局部命令和库的 SHA-256 均保留；没有用外部实现替换符号。
版本 banner 仍显示原配置时的 `a9ef477`，实际原生身份以本阶段源码、命令和 SHA-256 为准。
CPU 缓存 schema 从 108 升为 109，GPU 保持 106。

| 检查 | 结果 | 日志（`/workspace/scratch/`） |
| --- | --- | --- |
| 最终 7 项新回归，修复前匹配原生库 | 6 失败、1 通过 | `reference-ad-before-final-tests.log` |
| 同一组新回归，当前原生库 | 7 通过 | `reference-ad-after-final.log` |
| full 档同组回归 | 7 通过 | `reference-ad-full.log` |
| 相邻数组、Graph、函数和 ndarray AD | 128 通过、46 跳过；1 项因缺少独立 AOT C runtime 失败 | `reference-ad-related.log` |
| 局部 C++ 效果测试 | 9 通过；包括 primal／gradient 分离、局部 AD 栈及未知副作用 | `reference-ad-native-tests-final.log` |
| 独立进程 full 档冷／热缓存 | 各 7 通过；热运行 23 次磁盘加载（含 field accessor） | `reference-ad-cache-{cold,warm}.log` |

128 项中包含新回归，以上组不累加。未添加 skip／xfail 掩盖独立 AOT runtime 缺失。
测试中将 `np.ascontiguousarray` 替换为立即报错的探针，确认引用共享和反向 AD 的正常调用
不依赖偷偷复制输入；真实结果、重复调用以及失败后改用可写实参的恢复同时得到验证。

```bash
PYTHONPATH=python:packaging/runtime/src TI_WANTED_ARCHS=cpu TI_OFFLINE_CACHE=0 \
  python -m pytest -q tests/python/interop/test_readonly_numpy_reference_ad.py
TI_COMPILE_TIER=full PYTHONPATH=python:packaging/runtime/src TI_WANTED_ARCHS=cpu \
  python -m pytest -q tests/python/interop/test_readonly_numpy_reference_ad.py
```

### 编译与调用成本

保留修复前 native 库（SHA-256 `278736466e81ddc5efbac10a04448a5e43fc2207988c1f882d23d5b966ed08ab`），
用同一探针交替启动前后版本，单 CPU 工作线程、64×64 f32 数组、关闭磁盘缓存。
每个进程预热后做 7 批、每批 250 次调用。最终原生库在无并发构建／测试时完成 5 对进程；
下表取各进程批次中位数的中位数。此前采样也保留，但不与最终数据混合。

| 用法 | 首次调用 ms：前 → 后 | 热调用 µs：前 → 后 |
| --- | --- | --- |
| 普通读取（对照） | 12.06 → 11.93 | 263.49 → 256.21 |
| 嵌套标量引用 | 16.58 → 14.54 | 241.37 → 244.58 |
| AD primal | 61.74 → 84.11 | 286.84 → 285.58 |
| AD reverse | 74.19 → 63.66 | 305.89 → 296.33 |
| 引用读取只读 C 数组 | 10.80 → 10.75 | 236.70 → 242.84 |
| reverse 读取只读 C 数组 | 37.94 → 60.10 | 291.89 → 292.71 |

这些数据没有显示稳定的热调用退化，也不足以宣称加速。首次调用包含编译与首次执行，
不是纯编译计时；primal 首调的前后范围为 58.67–104.35 ms 和 58.53–147.93 ms。
另做 5 对无热循环的进程 CPU 时间对照，reverse 首调 CPU 中位数为 67.36→85.87 ms，
只读 C 的 reverse 变体为 62.59→35.00 ms，仍没有一致方向。不能据此认定总编译成本不变，
整体冷编译增量仍需在更稳定的发行优化构建中复验。宿主 O0 的结果不代表发行编译器或 GPU 性能。

另用可选 compile profile 测量效果分析本身：普通读取 18 µs、嵌套引用 39 µs、
简单 reverse 45 µs，16 层静态展开的 tanh reverse 为 226 µs；所测 6 个 kernel 中，
分析总耗时占首调耗时约 0.05%–0.32%。这包括既有分析，并非所有时间都是本次增量。
每个非递归函数仍在一次 kernel 分析中只扫描一次；6 个热调用窗口均没有再次执行分析。
`cpp.analysis.graph_kernel_metadata` 仅在启用 compile profile 时记录，不在 Python 热路径增加遍历。

递归需要处理调用环上的效果不动点，未采用反复扫描 IR 的临时方案；前向 AD 应先区分
只读外部系数与需要传播 dual 的外部中间结果，不能把所有外部导数默认为零来绕过断言。
两者保留为后续独立工作。
复现、前后原生身份、构建命令、原始性能数据和补丁保存于
`/workspace/artifacts/python-api-reference-ad-validation.tar.gz`。

## 独立 CPU AOT runtime：构建、导出与消费

接续 `4ab435f`，补齐此前缺少独立 runtime 的验证。仍在
`codex/public-python-array-compat`，没有推送或推进 PR。此前的缺库失败记录保留；
本阶段已构建匹配源码的 `libtaichi_runtime.so` 和 Python shim，并安装公共 C API SDK。

### 构建中确认并修复的 H-23

- `TI_WITH_C_API=OFF`、`TI_WITH_RUNTIME_C_API=ON` 时，SDK 脚本依赖另一路径间接加载
  `CMakePackageConfigHelpers`，直接配置失败。现在由使用它的 SDK 脚本明确加载。
- split runtime 强制汇集了始终存在的 `spirv_codegen`／`gfx_runtime` OBJECT targets，
  CPU-only 配置的空 creator 与真实 SPIR-V creator 因此重复定义。现在沿用 core 已有的
  OpenGL／Vulkan／DX11／Metal 启用条件选择这些对象，未启用 GPU 后端。
- CPU AOT loader 的 CUDA metadata 查询缺少 `TI_WITH_CUDA` 条件，链接出的共享库仍引用
  `CUDAContext::get_instance()`，加载失败。现在 CUDA include 与查询一起受同一条件控制。
- 源码构建的 Linux split shim 未使用已有的 LLVM header-only 设置，导入时报
  `llvm::DisableABIBreakingChecks` 未解析。将预编译-runtime shim 已用的设置移到两种
  split 构建的共同位置；14 个绑定编译单元一致，原生 runtime 的 LLVM ABI 校验仍开启。

这些改动修复构建依赖与编译边界，没有改 kernel 默认选项、缓存格式或执行时热路径。
初次构建复用了 LLVM SDK，未重新构建 LLVM；后续修复只重编译受影响目标并链接。
SDK 安装需要的三份未初始化子模块许可证按仓库 gitlink 的固定提交补齐，来源和哈希记录在
`/workspace/artifacts/cpu-aot-validation/sdk-license-sources.json`，未改变子模块版本。

配置为 Linux x86_64、GCC 14.2、LLVM 20.1.7、clang 19.1.7 runtime bitcode、Python 3.12、
pybind11 3.1.0，宿主 `-O0 -g0 -DNDEBUG`。CUDA／Vulkan／其他 GPU 后端关闭。
这不是发行优化构建，不据此判断发行性能。CPU AOT 消费者仍包含 LLVM；加载／prepare
可能编译 bitcode，独立消费并不表示消费端完全没有编译工作。

最终 native SHA-256 为
`f85473ceea94fcee5534e8c5ea670d0a57a5e1897511962c9c9ac4814815ff24`；安装后的库哈希相同。
源码配置身份为 `4ab435f` 加本阶段补丁，完整命令、shim／runtime bitcode 哈希和导出审计
保存在 `build-identity.json`。ELF 审计通过：1612 个导出，含 118 个公共 C API；
没有未解析的 Taichi 符号，也没有导出被禁止的第三方 API。

### 执行证据与复现

| 检查 | 结果 | 日志（`/workspace/artifacts/cpu-aot-validation/`） |
| --- | --- | --- |
| 此前缺库的 real_func identity 测试＋两项新进程回归 | 3 通过 | `targeted-aot.log` |
| AOT/JIT 共存、借用与销毁、显式梯度、ArgPack、unified 动态尺寸及相邻数组／引用／AD | 45 通过，无跳过 | `related-tests.log` |
| 已有 LLVM shim 配置回归 | 1 通过 | `packaging-test.log` |
| SDK 安装及原有 C++ 示例构建 | 通过 | `sdk-install-final.log`、`cpp-consumer-build.log` |
| C++ 直接调用和 Graph 前向／反向 | 通过 | `bundle-run.log` |
| 普通／unified `.tcm`，仅 runtime 的 Python 子进程 | 均通过，禁止导入 DSL／NumPy | `bundle-run.log` |
| 打包并解压到另一目录后的相同消费入口 | C++／Python 均通过，实际加载解压目录内的 runtime | `relocated-run.log` |

3 项定向测试包含在 45 项中，不累加。新增
`test_cpu_aot_real_function_references_in_standalone_process` 在 `python -S` 子进程里确认
两个不同函数体不会混用，局部／ndarray 标量引用正确，prepare 后重复执行正确，资源正常销毁。
已有共存回归另行覆盖 pure、AOT-first 和 JIT-first 三种进程路径。

```bash
bash /workspace/artifacts/cpu-aot-validation/run-related-tests.sh
bash /workspace/artifacts/cpu-aot-bundle/run.sh
```

可下载的运行包为 `/workspace/artifacts/cpu-aot-bundle.tar.gz`，证据包为
`/workspace/artifacts/cpu-aot-validation.tar.gz`，包含补丁、命令、原始日志与 SHA-256。

交付包包含 SDK、C++ 程序、runtime-only Python 源码、生产／消费脚本和以下产物：

- `modules/forward_reverse/`：`y = x*x + 2*x`，`x=[1,2,3,4]`，得到
  `y=[3,8,15,24]`、`dx=[4,6,8,10]`；C++ 还验证负梯度种子的 Graph 调用。
- `modules/references-bc.tcm` 与 `modules/references-unified-bc-library.tcm`：
  标量返回、两个 real_func 函数体和标量引用更新。直接执行一次、prepare 后执行两次，
  结果为 `[19,22,25,28]`，输入保持 `[1,2,3,4]`。

### 新确认但未修复的 H-24

同一会话先普通 bc 导出，再为相同 `real_func` 导出 unified bitcode，会报告
`Unified LLVM requires a pre-device helper body`。每种格式在新进程内导出和消费均通过。
这不是含义不明的输入：普通导出将 `Function::ir` 降到 `InitialIR` 之后，而 unified
writer 要求较早阶段的定义。最小复现及失败后 JIT 仍返回正确结果的证据为：

```bash
bash /workspace/artifacts/cpu-aot-validation/run-validation.sh \
  /workspace/artifacts/cpu-aot-validation/repro_real_func_export_order.py
```

建议下一步由编译／AOT 的函数定义生命周期路径处理这个顺序依赖，比较按需再生成与保留
原始 IR 的成本。这里没有为所有函数新增常驻 IR 副本，也没有改写 JIT/AOT 生命周期。
本次两个格式分别在新进程导出，未将导出顺序问题记为通过；原始失败和复现日志都保留。

## H-22：前向 AD 的外部系数读取

接续 `e0522a9`，只处理前向 AD，暂缓 Fortran 共享的剩余扩展。
匹配本分支的 CPU split runtime 在原探针仍报 `GlobalPtrStmt` 类型断言；新增首组
9 项在修复前全部失败，修复后全部通过。原因是 `MakeDual` 的 load/store/atomic
分支直接将指针当作 field，未区分 `ExternalPtrStmt` 及其矩阵分量。

正式变换现为固定外部系数读取生成对应 dtype／shape 的零切向量，保留其 primal
load 和对 field 的链式求导；外部矩阵分量不再创建错误的局部切向量指针。
整数外部索引和输出无需 dual。实数外部写入仍缺少 forward dual 存储合同，
在编译时报告该边界，不借用 reverse `.grad`、不静默截断中间量的导数。
这没有新增 Python 接口、编译默认选项、数组复制或运行时切向数组分配。

修复位于公共 `MakeDual`：LLVM 的 CPU/CUDA 路径调用 `compile_to_offloads`，
SPIR-V/Vulkan 经 `compile_to_executable` 进入同一 AD 变换。新增测试登记这三个后端，
本机仍无 GPU，以下执行证据仅来自 x64 CPU，不代表 GPU 编译／执行或性能已实测。

必要回归共 **37 项通过**，其中 10 项为本次新增：

- fast/full 档读取 NumPy 与 `ti.ndarray` 系数，核对解析 JVP 和 primal 有限差分；
  改变系数后重复执行，readonly NumPy 数据及已存在的 reverse `.grad` 保持原值。
- 向量／矩阵元素、整体算术和动态分量读取；`sqrt(0)` 与负底数整数次幂的被动输入
  不产生伪 NaN；整数间接索引和整数写入的 primal／dual 均正确。
- 实数外部中间量的 store/atomic 在提交前报告缺少 dual，原 field／数组保持原值，
  同一个 kernel 随后仍可普通 primal 执行。
- 相邻 field seed、归约、局部矩阵切向量、单目边界及 reverse ndarray 回归通过。

```bash
bash /workspace/artifacts/cpu-aot-validation/run-validation.sh -m pytest -q \
  tests/python/autodiff/test_ad_external_fwd.py tests/python/autodiff/test_ad_basics_fwd.py \
  tests/python/autodiff/test_ad_atomic_fwd.py tests/python/autodiff/test_ad_local_matrix_fwd.py \
  tests/python/autodiff/test_ad_unary_boundary_fwd.py \
  tests/python/autodiff/test_ad_ndarray.py::test_ndarray_needs_grad_false
```

有对应设备与构建时，可用 `TI_WANTED_ARCHS=cuda` 或 `TI_WANTED_ARCHS=vulkan`
直接运行 `tests/python/autodiff/test_ad_external_fwd.py`；不要使用上面的 CPU 限定 wrapper。

编译成本采用同一修复后原生库、256 元素的等价 field／ndarray 系数计算，各跑三个
新进程。首次 `cpp.ir.autodiff.transform` 中位数为 0.379／0.414 ms，首次 FwdMode
上下文为 44.6／48.9 ms；后续 16 次上下文调用均为零次 AD 变换。
这是两种输入表示的有界对照，不是修复前后速度比较；宿主库为现有 O0 验证构建，
没有由此推断 GPU 性能。代码仅在既有 visitor 中增加常数复杂度的指针分类，
没有新的全程序分析、跨调用缓存或热路径扫描。

详细证据保存在 `/workspace/artifacts/h22-forward-external/`：原始与修复后探针、
修复前后测试日志、原生构建日志、`profile_forward.py`、六组 JSON／CSV 和
`profile-summary.json`。外部数组作为 forward 参数／loss 或实数 dual 中间存储，
仍需独立定义其 API 与资源合同，本阶段未将这项新能力混入固定系数修复。
