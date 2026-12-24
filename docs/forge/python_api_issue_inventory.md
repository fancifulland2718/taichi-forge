# Python 公共接口：扩大检查与问题清单

接续 `codex/public-python-array-compat` 的 `9e171f4`；远端基线仍是
`c1d7167a5e84483f4b4c3f5a29936b1a1d0ee9cd`。本轮先记录可复现的问题，再逐项处置。
参照上游 Taichi 1.7.4。前期使用 Forge 0.7.1 build 2 发行 shim；H-14 阶段已构建并执行
本分支匹配的 CPU x64 原生产物，未使用 GPU。以下历史日志保留原版本说明。

**本轮维护标准：**错误诊断和生命周期保护不等于恢复能力。
接续 `a92b048`，优先保证有效输入能正确执行、失败操作不破坏已有可用状态；
H-06 和 H-14 的机制问题由本分支直接修复，不以交接说明作为完成。

**接续 `a9ef477` 的优先级：**先处理 Forge 自身的已确认问题，区分新增机制的缺陷、
上游已有的限制和来源尚未确定的问题。暂不继续扩展递归／`ti.ref`／AD 的效果分析、
原生初始化回滚或手工 SNode 事务（这是 H-19/H-20 阶段的范围；后续范围见下文）。
鲁棒性以公开合同和可确定的用户意图为边界：
合法的只读输入应允许读取；向只读输入写入、冲突的参数绑定、含义不明的布局声明应明确报错，
不靠猜测、丢弃写入或静默改形状继续执行。拒绝错误操作与保留此前可用状态是两个独立要求；
显式 reset／destroy 仍使原对象失效。实现暂时无法分析某种合法写法，不等于用户意图不明确，
不能以内部分析能力不足为理由扩大拒绝范围。

**接续 `05152b5`：**按后续授权，恢复处理重要的上游遗留问题。本阶段补齐 CPU 标量
`ti.ref` 的来源追踪、dense field 引用地址 lowering，以及反向 AD 的只读输入；
使用修复前原生库作编译／运行对照。递归不动点、前向 AD 外部数组和原生事务恢复仍独立记录。

| 编号 | 优先级 | 现象与影响 | 依据／处置状态 |
| --- | --- | --- | --- |
| H-05 | 高 | reset 后的旧 field 从 Python 读取导致进程段错误；常见于交互环境重新初始化后仍持有旧对象 | 已修复：沿用 runtime generation，在 Field 及保存的 host accessor 解引用前拒绝。8 个独立进程回归覆盖 reset 前后初始化、四种 field、梯度、保存的元素及旧 kernel；没有改变原生所有权 |
| H-06 | 中 | 只读 Fortran 输入的合法读取也因回写失败；C 连续只读输入仍可能被修改 | 已修复 CPU 返回值／断言、可追溯的非递归 real_func／标量 ti.ref 及反向 AD 读写：合法只读输入、共享存储、失败前状态保留及修正实参后的继续执行均有回归。递归、前向 AD 外部数组及未知效果仍有限制 |
| H-07 | 中 | `ti.types.struct` 构造器静默忽略未知关键字、重复绑定和多余位置参数 | 已修复：Python/DSL 入口报 `TaichiSyntaxError`。7 项回归通过；保留省略成员置零、嵌套类型、混合位置／关键字、关键字顺序及隐式转换 |
| H-08 | 低 | `test_matrix_ndarray_non_constant_index` 用 `mat2<f32>` 注解接收 `np.int32` | 已调整为 `np.float32` 并通过；保留原有动态索引数值检查，另一段 `vector<i32>` 测试仍使用整数输入 |
| H-09 | 中 | 单独销毁 SNodeTree 后，保留的向量／矩阵／结构体元素访问器报内部 `IndexError: _Map_base::at` | 已修复：host accessor 保留现有 field-layout lifetime 标记，进入原生方法前报告树已销毁。3 项回归确认 tree id 复用不会使旧元素重新有效，且新分配及其他树不受影响 |
| H-10 | 高 | reset 后独立保留的 SNode 包装器访问 `shape` 导致段错误，绕过 Field 的检查 | 已修复：SNode 原生指针访问增加 runtime generation 检查。2 项子进程回归覆盖 leaf/parent、shape、parent、deactivate 和字符串显示，以及新分配不受影响 |
| H-11 | 高 | CPU 稀疏 struct-for 分块不整除时漏掉活动单元 | 成套 Forge build 2 和上游 1.7.4 均漏掉索引 510、511、1023。固定起点源码已有向上取整修复和回归；匹配的 CPU 原生构建现已通过 uneven-splits 回归，未改本分支的 runtime 代码 |
| H-12 | 高 | 单独销毁树后，保存的稀疏 SNode 调用 `deactivate_all()` 导致段错误 | 已修复：builder、构建期节点及最终树共享现有 lifetime 标记，销毁成功后拒绝访问。覆盖 finalize 前后取得的节点、独立树、tree id 复用和销毁失败；原始探针退出 139 |
| H-13 | 中 | reset 后旧的未完成 FieldsBuilder 调用 `finalize()` 泄漏内部 `KeyError`，且错误修改 finalized 状态 | 已修复：在状态修改和读取新 runtime 配置前检查 builder 所属代际；覆盖 reset 后直接调用、重新 init 后调用及新 builder 正常工作 |
| H-14 | 中 | 同一个 Fortran 连续 NumPy 数组作为两个 kernel 参数，转换副本相互独立，回写丢失修改 | 已修复 CPU C／Fortran 连续存储的不同 shape、列切片及标量／向量／矩阵共享，并修复 full 档的陈旧读取。11 项新增公共回归和冷／热缓存执行通过；两种暂存配置及任意步长仍有限制，见下节 |
| H-15 | 中 | `float`／`int` 标量注解遇到错误类型时报告内部 `AttributeError: ... to_string` | 已修复：常规与通用参数绑定的错误路径解析当前 dtype 别名，报告 `TaichiRuntimeTypeError`。覆盖首次调用、成功后调用、32/64 位默认 dtype 和错误后恢复；上游也存在该问题 |
| H-16 | 中 | `default_fp/default_ip` 仅由 `assert` 校验，`python -O` 会接受错误类型 | 已修复：使用明确的 ValueError，保持原有允许类型集合。普通／优化 Python 均拒绝无效配置，并验证配置错误后的新 runtime 可用。Forge 与上游原先均接受错误组合 |
| H-17 | 高 | 再次 `ti.init()` 时，配置错误先销毁旧 runtime，导致原数据、kernel、Tape/Graph 一同失效 | 已修复 Python 配置准备阶段：独立构建新配置，校验完成后才 reset 并提交。错误配置后原对象、数据、编译调用和新分配继续可用；成功 reinit 仍保留 reset 语义，原生设备创建失败的回滚尚未解决 |
| H-18 | 高 | field 工厂构造失败后留下无法取得句柄的未放置成员或不完整 SNode，导致原有 kernel 也无法运行 | 已修复已确认的布局／成员声明路径：完整准备布局和内置复合类型，标量／矩阵成员构造成功后才登记。旧数据、pending 字段、正常调用、新分配及 AD 均有继续执行验证；直接手工 SNode 修改不在这项修复内 |
| H-19 | 高 | 单体 CPU native 模块链接后仍含未解析的 unified AOT／graph-gate 符号，无法导入 | 已修复：Forge 新增调用的静态库依赖未声明完整。正式 CMake 补上 `llvm_runtime → llvm_codegen`；仅对静态库声明。无 overlay 的 CPU 构建／导入／导出／执行通过，未解析 Taichi 符号为 0；split OBJECT 配置生成通过 |
| H-20 | 高 | Python 绑定初始化时 `arg_v` 析构发生 invalid free | 已修复当前构建：普通／split 绑定编译目标统一 `PYBIND11_DETAILED_ERROR_MESSAGES`，不再依赖包含顺序；两种配置均覆盖 14 个编译单元。CPU 原生执行回归 52 通过。此为 Forge 已定位缺陷，未判定为上游不存在的独有问题 |
| H-21 | 高 | 把 dense field 元素传给 real_func 的标量 ti.ref，报 Global Ptrs should have been lowered | 已修复 CPU dense 引用地址 lowering。官方 1.7.4 的最小复现因此终止进程（退出 -6），修复前 Forge 报 RuntimeError；修复后引用更新 field、局部变量及数组读取均正确，冷／热缓存通过。稀疏引用的激活语义未扩展 |
| H-22 | 中 | 前向 AD 即使只读取外部常量数组，也在 GlobalPtr 类型断言处失败 | 已修复外部系数读取：公共 MakeDual 区分 ExternalPtr 与 field，保留 field 导数链；scalar/vector/matrix、动态分量和整数索引均有回归。未借用 reverse `.grad` 作为 dual，也不静默截断实数外部中间量的导数。CPU 原生 37 项通过，包含有限差分；CUDA/Vulkan 共用变换且已登记回归，实机待验证。见验证记录 H-22 |
| H-23 | 高 | 从源码构建的 CPU split runtime／公共 C API 无法完成配置、链接或导入 | 已修复四个构建缺口：SDK 缺少 CMake helper、禁用的 SPIR-V 对象被强制链接、CPU AOT loader 残留 CUDA 符号、源码构建 shim 漏用已有 LLVM header-only 设置。匹配 CPU 库、SDK 安装、独立 C++／Python 消费、45 项相邻回归均通过；见验证记录的独立 AOT 阶段 |
| H-24 | 中 | 低层 Module 在同一 Program 中先 JIT／设备专用导出，再用相同 real_func 或延迟内联变体导出 unified，报 requires a pre-device helper body | 已修复：在 master 3e09cf3 基线上，Function 首次设备 lowering 前留存源 IR，unified 按同一捕获定义导出；随定义退休释放。CPU 原生顺序、嵌套／共享、静态值、数组／引用及独立消费回归通过。新稳定调用槽和实现绑定不变，未增加薄包装限制。成本及增量验证见 [定义所有权](aot_helper_definition_ownership.md)，格式与独立 Program 边界见 [调查](aot_format_ir_lifecycle.md) |
| H-25 | 中 | 正常消费 unified Host 包生成 __pycache__，使 FrozenBuildCache 判断产物已改动，下一次 helper 算术修改退回普通 producer | 已修复包加载副作用：HostProjection 不向发布目录写入字节码缓存，保留普通缓存读取与外部 pycache_prefix；未放宽产物校验或改 Python 全局选项。该问题在新主分支源码中已存在，与 H-24 无因果关系；复现、caller 字节不变及实际新实现执行证据见 [定义所有权](aot_helper_definition_ownership.md) |

## 最小复现

H-05 必须先在独立进程运行：旧版本可能崩溃。

```python
import taichi_forge as ti
ti.init(arch=ti.cpu)
old = ti.field(ti.i32, shape=4)
old[0] = 17
ti.reset()
ti.init(arch=ti.cpu)
fresh = ti.field(ti.i32, shape=4)
fresh.fill(23)
print(old[0])
```

H-06（把 `increment` 换为仅求和的 kernel，读取应继续可用）：

```python
import numpy as np
import taichi_forge as ti
ti.init(arch=ti.cpu)

@ti.kernel
def increment(a: ti.types.ndarray()):
    for i in a:
        a[i] += 1

a = np.arange(3, dtype=np.int32)
a.setflags(write=False)
increment(a)
print(a)  # 当前为 [1, 2, 3]，writeable 仍为 False。
```

H-07：

```python
record = ti.types.struct(x=ti.i32, y=ti.f32)
record(x=3, typo=7)  # typo 被忽略，y 仍为 0
record(3, x=7)       # x=7 被忽略
record(3, 4, 5)      # 第三个值被忽略
```

H-10 可在 H-05 的 reset 前保存 `node = old.snode`，reset 后改为访问
`node.shape`。独立进程原始探针 `probe_saved_snode.py` 退出 139，输出在
`/workspace/scratch/saved-snode-after-reset.log`。

H-11 的现有回归为
`tests/python/language/test_struct_for.py::test_cpu_sparse_struct_for_uneven_splits`。
使用 `ti.root.pointer(ti.i, 125).bitmasked(ti.i, 512)`，激活首个 leaf 全部单元和
第二个 leaf 的奇数索引，再对活动 field 遍历计数；上游及发行 Forge 均遗漏上述三项。
`/workspace/scratch/probe_sparse_uneven_iteration.py` 是可切换包名的独立复现，
输出为 `sparse-uneven-{released,upstream}.log`。

H-12：`fb.pointer(ti.i, 4).dense(ti.i, 8).place(x)` 后保存 pointer 节点，
`tree = fb.finalize()`、`tree.destroy()`、建立复用该 tree id 的新树，再调用旧节点的
`deactivate_all()`。独立探针 `probe_snode_destroy_deactivate.py` 退出 139，
修复后报告 `SNode's tree has been destroyed`。H-13 的
`probe_old_builder.py` 在 reset 前建立但不 finalize，reset 后 `fb.finalize()`
从内部 `KeyError` 改为明确的 runtime 失效错误。

## 当前证据

- 结构类型、嵌套结构、offset、函数参数／返回值和基础类型：150 项通过。
  日志：`/workspace/scratch/python-api-expanded-contracts.log`。
- 矩阵、切片、构造、布尔参数、类型检查和提升：149 通过、4 跳过、H-08 一项失败。
  日志：`/workspace/scratch/python-api-expanded-values.log`。
- H-05 探针：`/workspace/scratch/probe_field_lifetime.py`；输出：
  `field-lifetime-reset-{forge,released,upstream}.log`。
- H-06/H-07 探针：`/workspace/scratch/probe_public_candidates.py`；输出：
  `public-candidates-{forge,upstream}.log`。
- H-05/H-07/H-08 首轮修复：16 项通过。日志：`python-api-inventory-targeted-after.log`。
  相关 field、FieldsBuilder、NumPy IO、结构体、offset、矩阵和 bulk assignment：
  388 通过、6 跳过。日志：`python-api-field-struct-related.log`。
- H-07 修改前：6 失败、1 通过，日志 `struct-constructor-before.log`。
- H-09 修改前：3 失败，日志 `field-tree-lifetime-before.log`；探针
  `probe_saved_field_tree.py` 和 `saved-field-tree-before.log` 保留原始内部异常。
- 加入 H-09 后复测生命周期、结构体参数、FieldsBuilder、结构体 offset 和 H-08：
  **42 项通过**，日志 `python-api-inventory-final-targeted.log`。
- 结构体经函数参数、返回值及 AD 的相邻路径：29 通过、52 未选中，
  日志 `struct-calls-and-ad-after.log`。
- 加入 H-10 后复测生命周期、FieldsBuilder、offset 和 struct-for：52 通过、H-11
  一项失败。日志 `python-api-snode-and-field-after.log`；不把这次运行写成全通过。
- `ti.template()` field、data-oriented owner 和显式替换成员的 reset 探针通过：
  旧 field 被拒绝，新 owner、同一个 kernel 接收新 field、旧 owner 显式换上新 field
  都继续工作。探针／输出：`probe_template_field_reset.py`、`template-field-reset-after.log`。
- H-12/H-13：新增 3 项子进程回归，与已有 Field/FieldsBuilder 生命周期检查共
  35 项通过。相关稀疏激活／停用、SNode、host accessor 和 CPU AOT 导出检查中，
  发现两处旧测试断言需要调整：销毁前保存诊断 ID、格式错误匹配不再固定完整格式列表。
  调整后合并运行 **73 通过、32 跳过**（GPU 用例未执行），日志
  `snode-builder-final-after.log`。包括 compile-only AOT 树的销毁／复用及导出后 JIT。
- H-14 初始回归修复前 3 失败、2 通过；修复后数组／NumPy IO、ArgPack 及注解检查
  49 通过、2 跳过，日志 `external-array-aliases-related-after.log`。
  增补同一数组同时绑定为标量／向量注解、ArgPack 两成员，完整定向回归见
  `tests/python/interop/test_external_array_aliases.py` 和 `external-array-aliases-final.log`，7 项通过。
- H-15 的 4 项回归修复前全部失败；修复后与函数参数、装饰器、初始化、按值传递及
  real_func field 绑定共 **80 项通过**，日志 `scalar-alias-and-callable-after.log`。
  可切换包名的 `probe_scalar_alias_errors.py` 覆盖 16 种调用情况，记录在
  `scalar-alias-errors-{forge-before,forge-after,upstream}.log`。
- H-16 两项普通／优化 Python 子进程回归修复前均失败；修复后与初始化选项、
  标量注解错误共 **55 项通过**，日志 `init-dtype-validation-after.log`。
  配置层保留 f16/f32/f64 及 i32/i64 原有集合；没有据此声称所有设备可执行 f16。
- 生命周期标记共享的相邻使用方：正常 field、结构体、offset 和矩阵批量传输
  **215 通过、2 跳过**，日志 `field-transfer-lifetime-final.log`。
- H-14 另以显式 `TI_COMPILE_TIER=full` 运行同一引用传递探针，C/F 连续重复参数及
  完整 view 均得到 7；只读 Fortran 输入仍报既有回写错误。
  日志 `external-array-aliases-full-after.log`；这不是性能测量。

上述测试集有重叠，数量不累加为唯一用例总数。

初始化和装饰器的组合探针 `probe_init_function_recovery.py` 检查未知 init 参数、
错误 dtype、非法环境变量后的恢复，以及 pyfunc Python/DSL 调用、real_func 默认参数、
关键字绑定、重复绑定错误后继续使用。Forge 全部通过，日志
`init-function-recovery-forge-after.log`。上游分进程检查每种配置错误时也通过
（`init-function-recovery-upstream-isolated.log`）；在同一进程跨 reset 复用 real_func
会崩溃，已用不含错误配置的 `probe_real_func_reset_reference.py` 单独确认。
Forge 对应复现通过，现有 `test_function.py::test_real_func_cache_invalidated_after_reset`
已覆盖其缓存失效修复；本轮没有把它重复记为新的 Forge 问题。

回归入口（生命周期测试在子进程中执行，避免原生崩溃终止整个测试 worker）：

```bash
PYTHONPATH=python TI_WANTED_ARCHS=cpu python -m pytest \
  tests/python/storage/test_field_runtime_errors.py \
  tests/python/storage/test_snode_tree_lifetime.py \
  tests/python/interop/test_external_array_aliases.py \
  tests/python/language/test_scalar_annotation_errors.py \
  tests/python/runtime/test_init_dtype_validation.py \
  tests/python/language/test_struct_constructor_arguments.py \
  tests/python/numerics/test_matrix.py::test_matrix_ndarray_non_constant_index -q
```

## H-06：只读读取、共享存储与 CPU 函数效果传播

期望行为是允许读取只读输入、在 kernel 写入前拒绝对它的写入。仅查看 NumPy 的
`flags.writeable` 不足以区分两种调用；为了绕过问题而强制所有输入可写，会破坏合法读取。

已在 CPU 查询正式 `Program._kernel_resource_effects`：普通赋值 kernel 报
`access="write"`，原子加报 `access="atomic"`；返回数组求和结果的只读 kernel 和
调用 real_func 的返回值 kernel 均报 `opaque=true`、`blocker="callable_boundary"`，
没有完整 effects。修复前 `taichi/analysis/graph_kernel_metadata.cpp` 在 kernel 带返回值
或处于 AD 模式时提前返回，这是 Graph 分析的现有用途边界。

当前绑定复用这套正式摘要：每次读取实参的 `writeable`，每次调用至多查询一次摘要。
只有摘要完整且该参数无写入，才免去对只读输入的回写；已知的 store、read_write、atomic
在启动 kernel 前报告错误。没有强制输入变可写、通过比较运行前后数据猜测写入，或把
未知效果当作只读。没有新增跨调用数组／flags 缓存。

早期修复让同地址、shape、dtype 的 Fortran 参数共用转换缓冲区，并选择可写 view 回写。
H-14 阶段在摘要完整的 CPU 路径直接绑定真实存储；同样保证 kernel 经可写参数更新后，
从只读参数读取能看到修改，且与参数顺序无关。独立输出和 `mmap_mode="r"` 文件输入也已实测。

`tests/python/interop/test_readonly_numpy_inputs.py` 覆盖 C/F 输入、ArgPack/template 参数编号、
归约到 field、向量元素的只读 mmap、两种别名顺序，以及失败前的数据保留和同一 kernel
随后使用可写参数继续执行。原 10 项中 **8 失败、2 通过**，
`readonly-numpy-tests-before.log`；扩展后 **11 项通过**，`readonly-numpy-tests-final.log`。
相邻数组／NumPy IO／dtype／ArgPack 检查 **76 通过、5 跳过**，
`readonly-numpy-related-final.log`；显式 full 编译档位的只读／别名检查 **18 项通过**，
`readonly-numpy-full-after.log`。各组有重叠，不累加。

相邻测试曾有一项停在内部 API 类型错误：`compile_kernel()` 的 CompiledKernelData 被
传给需要 KernelExecutionHandle 的 `launch_kernel()`。测试改用现有
`compile_and_launch_kernel()` 后实际验证过期 ArgPack generation，并确认合法对象仍返回
17；没有更改生产启动 API 或跳过该检查。首次失败日志 `readonly-numpy-related-after.log`
继续保留。

详细探针和输出：`/workspace/scratch/probe_readonly_effects.py`、
`readonly-effects-cpu.log`；绑定前后探针为 `probe_readonly_numpy_binding.py` 和
`readonly-numpy-binding-{before,after}.log`。

**发行 runtime 中仍失败的实际调用：**带返回值的 Fortran 只读求和仍在回写处失败；带返回值的 C
连续写入 kernel 仍可能修改只读数组。`debug=True` 插入的断言也会让摘要变成 opaque，
使独立只读 Fortran 输入的普通复制仍失败。对应探针／日志为
`probe_readonly_numpy_remaining.py`、`readonly-numpy-remaining.log`、
`readonly-numpy-binding-debug.log`。本次没有把未知调用改成一律拒绝，也没有宣称完整只读保护。

本分支已修改正式 native 分析：返回值不再让整个分析提前退出；ReturnStmt 和 AssertStmt
保留各自的副作用及同步／组合限制，继续访问其操作数和周围语句的读写效果。
`opaque=false` 表示资源效果完整，`elementwise`、同步及副作用仍独立限制 Graph 组合。
没有把未知调用一律当作纯读取。离线缓存 schema 105→106，使旧摘要随现有缓存机制失效。

`tests/cpp/analysis/graph_kernel_metadata_test.cpp` 已用当前源码和仓库锁定的依赖局部编译执行：
首组修复前 **4 失败、2 通过**，修复后 **6 通过**；增加循环内分支断言及普通逐元素对照后
最终 **7 通过**。原生测试确认返回读、写、原子操作不会丢失，断言保留内存效果并阻止组合，
未知效果和 AD 保持保守；未链接发行 runtime 或替换其内部符号。

公共回归 `tests/python/interop/test_readonly_numpy_kernel_boundaries.py` 包含返回求和／独立输出、
debug 断言读取，以及返回写入失败后原 field／数组保留并用可写实参继续执行。
旧发行 runtime 的 **4 项全部失败**，日志 `readonly-boundaries-released-native.log`；
H-14 阶段取得匹配的 CPU 原生产物后，这 **4 项公共回归全部通过**，默认／full 档均覆盖。
日志见 `cpu-fortran-regression-final.log` 和 `cpu-fortran-full-tier-final.log`。
局部构建和端到端执行的前后证据见[验证记录](python_array_validation.md)。

后续 real_func 修复已沿现有参数来源机制汇总效果，见下节；没有只去掉 opaque 标记。
H-14 已沿用 CPU 调用期 raw external-array 绑定实现真实共享；没有改写外部存储的
所有权或访问 epoch。只读 Fortran 参数含未知效果时，整次调用仍保留旧的共享暂存路径。


### CPU real_func：映射实际读写，保留调用边界

接续 `ee5d55b`。首组新增公开复现 **5 失败、1 通过**：只读 Fortran 输入在正常计算后
因回写失败；real_func 的 C 连续非法写入没有被识别；不同布局的只读别名和矩阵 mmap
也不能正常使用。修复代码仍位于正式 `graph_kernel_metadata.cpp`，Python 绑定没有
新增特判或放宽只读条件。

函数摘要按函数自身的参数编号保存，每个调用点单独映射回调用者。复用现有
`forwarded_ndarray` 证明 shape、stride、布局模式及数据／梯度指针来自同一个实参；
参数叶子展开顺序由既有布局分析和效果分析共用，避免把结构体／矩阵参数误当作一个
物理参数。重复调用点、同一实参的多个角色以及嵌套调用均合并真实读写效果。

函数内的 dense field 已经过访问降低，因此继续沿 `GetChStmt` 的实际 SNode 存储标识
记录读写；动态向量分量覆盖物理兄弟成员。稀疏激活、量化／子字节存储及未知指针仍保守。
返回复合值的提取读取调用局部值，不抹掉函数本体的资源效果。
完整摘要仍保留 call 同步及融合边界，没有把它升级成逐元素访问或允许并行执行。
该传播仅用于 CPU；GPU 保留原有 side-effect 判定。CPU 缓存 schema 为 108，GPU 仍为 106。

`test_readonly_numpy_real_func.py` 的 **9 项回归通过**，包含只读 C/F 输入、结构体参数、
嵌套及重复调用、矩阵 mmap、ArgPack、不同布局别名、dense field 和 Graph 顺序执行。
失败恢复用例验证 field 值 19、两个数组及前一个调用点的输出均保留，然后使用同一 kernel
传入可写实参正常完成。额外相关回归 **86 通过、1 项未运行**；未运行项是需要独立 C runtime
的 AOT 模块加载，原始 ImportError 日志保留。full 档定向检查 **24 通过**；
6 个缓存探针冷／热各通过一次，热运行记录 9 次实际磁盘加载；已有原生效果测试 7 项通过。
这些组相互重叠，不累加。日志及复现命令见[验证记录](python_array_validation.md)。

`a9ef477` 阶段留下的标量引用来源和反向 AD 效果问题已在后续补齐：展开 `ReferenceStmt`，
将 callee 的形式引用映射回调用点的实际资源；从求导后的 IR 收集 primal／gradient 的独立效果，
仅将局部 AD 栈操作视为调用内部状态。AD 和 real_func 的同步／融合边界继续保留。
新增 7 项公共回归由修复前的 6 失败／1 通过变为全部通过，full 档及冷／热缓存也通过。
效果分析只在编译阶段执行；性能对照及保留范围见[验证记录](python_array_validation.md)。

剩余机制问题：递归 SCC 尚未计算效果不动点；前向 AD 的外部系数读取已由 H-22 修复，
实数外部数组作为可写求导中间量仍缺少 dual 存储合同；
未知内部调用和特殊 SNode 存储仍保留 opaque。递归需要调用环上的效果传播，不应反复扫描整个
函数 IR 或把不完整摘要当作只读。原生初始化回滚和手工 SNode 事务也未纳入本阶段。

## H-11：已有源码修复的原生发布验收

上游 `cpu_struct_for_block_helper` 使用 `element_size / element_split` 向下取整。
512 个单元分为 5 份时只能覆盖 510 个位置，与实际遗漏吻合。本分支固定起点已在
`taichi/runtime/llvm/runtime_module/runtime.cpp` 使用
`1 + (element_size - 1) / element_split`，末端同时由 leaf 上界截断。
H-14 阶段用匹配 CPU 原生产物执行 `test_cpu_sparse_struct_for_uneven_splits`，
**1 项通过**，见 `cpu-uneven-splits-current-native.log`。本轮没有修改这段代码；
建议发行 wheel 继续纳入这一现有回归。

## H-14：CPU 连续数组的真实共享与优化语义

[上游公共外部数组说明](https://github.com/taichi-dev/taichi/blob/v1.7.4/docs/lang/articles/basic/external.md)
将 kernel 数组参数描述为引用传递。逐参数生成 Fortran→C 副本会分裂共享存储，
即使接受参数并完成回写，计算结果也会错误。

```python
@ti.kernel
def update(a: ti.types.ndarray(ti.i32, ndim=2), b: ti.types.ndarray(ti.i32, ndim=2)):
    a[1, 3] = 5
    b[1, 2] += 2

values = np.zeros((2, 6), dtype=np.int32, order="F")
update(values, values.reshape((3, 4), order="F"))
assert values[1, 3] == 7
```

初步修复曾按地址、完整 shape 和 dtype 共用暂存，但不能覆盖上面的不同 shape、
连续列切片或同一存储的 flat／向量／矩阵视图。仅放开 managed storage 的 owner
限制也不够：既有 affine 描述符只保存外层步长，矩阵分量仍按 C 顺序寻址。
原始探针 `probe_external_overlap.py`、`probe_external_component_aliases.py` 和
`probe_fortran_affine_storage.py` 保留了这些判别依据。

用户已批准局部布局扩展，并明确限定 CPU。当前实现复用描述符的布局槽：0 canonical、
1 affine、2 CPU Fortran；不增加字段。CPU 普通 kernel 直接绑定实际 NumPy 指针，
填入外层 Fortran 步长，矩阵降低保留逻辑分量坐标，LLVM 从完整 shape 推导内部步长。
调用期所有权与同步仍沿用原有 external-array 路径。GPU 绑定、布局解释、编译默认值不变；
本阶段 CPU 缓存 schema 为 107；real_func 效果修复升为 108，引用／AD 修复升为 109，GPU 仍为 106。

`full` 档额外暴露了独立的优化错误：数组已更新为 12，返回的 flat view 值却为 10。
CPU 别名分析原来把不同参数编号当成不共享存储；CFG 因而转发了另一个参数写入前的旧值。
现在 CPU 对不同数组参数保留可能别名关系，同一参数内仍可精确比较地址。
目标架构既从 Callable 取得，也从临时块内的 OffloadedStmt 取得，覆盖后端晚期优化。
GPU 的既有别名判定未改变，没有降低 `full` 的优化设置来绕过问题。

证据：

- `probe_cpu_fortran_storage.py` 的 7 个反例在上游 1.7.4 和成套发行 build 2 均失败。
- 新公共回归 `test_cpu_fortran_storage.py` 共 11 项，覆盖改变 shape／数据的重复调用、
  动态分量、整向量／矩阵赋值、零外层 rank、ArgPack、real_func 和既有暂存配置。
- 匹配 CPU 构建的相关回归 **240 通过、14 跳过**；显式 full 的定向回归 **15 通过**。
  这两组有重叠，不累加。先前 full 的两项失败日志也保留。
- 新增 8 项局部原生测试通过；布局绑定、分量 lowering、参数别名以及 detached offload
  均有对应检查。GPU／ARM 条件仅作元数据和 IR 对照，未声称设备执行。
- full 档跨进程冷／热磁盘缓存各 7 个用例通过，热运行有实际磁盘命中日志。

两种调用仍保留暂存：显式同时关闭两项矩阵 scalarization，以及存在效果不完整的
只读 Fortran 参数。后一种整次调用保留 Fortran 共享暂存，保护原有同布局别名；
不同布局共享仍不保证。任意 strided、负步长、broadcast 视图不在本次范围内。
详细方案见 [CPU 共享存储记录](python_array_shared_storage_plan.md)，构建与复现命令见
[验证记录](python_array_validation.md)。

## H-17：配置失败后保留可工作的会话

此前 `init()` 在解析新 kwargs、dtype 和环境变量前先调用 `reset()`。即使错误只是
拼错一个配置名，异常发生时原 Program 已释放。H-05 等生命周期检查只能让后续访问
明确报错，无法保住计算状态。

现在先用独立的 `CompileConfig` 构造配置、解析默认 dtype、环境变量、编译选项、日志
级别和后端选择；准备成功后才替换 runtime。提交时保留编译选项来源，跳过只读的设备
属性以及未显式设置的编译选项，避免把默认值变成用户覆盖。没有改变成功初始化的默认配置。

`tests/python/runtime/test_init_state_preservation.py` 验证：

- 八类配置失败前后的 runtime、generation、dtype 和选项来源保持一致；已有 field 和
  ndarray 的非零数据保留，同一 kernel 继续更新它们，新建 field 仍可用。
- 错误发生在 Tape 内部时，后续计算仍得到 loss=9、梯度=6；已编译 Graph 随后继续运行。
- 成功 reinit 仍替换 runtime，保留从 `ti.cfg` 传入的新参数值；不会静默复活旧 field。

原七项回归修复前全部失败；修复后连同初始化、dtype 和来源记录 **60 项通过**，
日志 `init-state-preservation-after-v2.log`。追加 Tape/Graph、成功 reinit 与装饰器、
Graph 配置和 AOT 选项验证 **23 通过、7 跳过**，日志 `init-state-integration-after.log`。
两组有重叠，不累加。此处保证配置准备失败不破坏会话，尚未声称能够回滚新 Program／
驱动创建失败或 hybrid session 进入失败。

后续复查补上 `gdb_trigger`：这个特殊选项的 native bool 转换原先仍在 reset 之后，
`ti.init(gdb_trigger="not_a_boolean")` 会销毁旧会话再抛 TypeError。
现在在所有配置准备完成后、reset 前执行原 setter；沿用同一原生类型转换，不新增
Python 接受／拒绝规则。reset 不修改该进程级标志，成功初始化的行为不变。
新增用例修复前失败于 runtime 已被替换；修复后实际保留非零 field／ndarray 数据、
继续调用旧 kernel 并新建 field。包含 Tape/Graph、配置、dtype 和选项来源的相关检查
**63 项通过**，日志为 `init-debugger-recovery-before.log`、
`init-debugger-recovery-after-v2.log`。

## H-18：字段声明失败后继续运行

普通 field 工厂在 offset/order 检查前就登记了成员；矩阵／结构体逐成员创建，后续 dtype
出错时留下前面已登记的字段。`shape=(2, 0)` 更会在 native 检查失败前把空 dense 节点
接到 root 上。捕获原异常后，下次 kernel 仍被 `not placed` 或 `dense node must have at
least one child` 阻断。上游 1.7.4 的 offset、混合梯度类型、结构体成员和零维度探针同样失败。

修改将布局的 shape、offset、order 准备放在任何建树操作前；内置复合类型先准备完整成员
类型树。成员表达式的构造与 runtime 登记分离，标量／矩阵工厂完成构造和放置后才登记。
矩阵 compute-type 约束继续交给原生表达式构造器，不在 Python 复制一套 dtype 相等规则；
共享 compute type 的不同量化存储类型仍能正常使用。

```python
old = ti.field(ti.i32, shape=())
old[None] = 41
try:
    ti.field(ti.f32, shape=(2, 0))
except RuntimeError:
    pass
old[None] += 1  # 仍为原分配，结果为 42；无需 reset。
fresh = ti.field(ti.f32, shape=2)
fresh.fill(3)
```

`tests/python/storage/test_field_creation_recovery.py` 检查原 runtime、成员登记及 pending root
不变，然后实际继续执行 kernel、读写旧数据、放置新字段。成功的未放置声明不会被清掉；
仍可稍后显式 place。另验证 NumPy 整数／`__index__`、ordered SOA、混合量化成员，以及
Tape 和 FwdMode 中构造失败后的 loss=9、梯度=6。

- 原 13 项回归修复前全部失败，`field-creation-tests-before.log`；最终扩展为 **17 项通过**，
  `field-creation-tests-final.log`。
- field、matrix、struct、offset 和 materialization 回归 **379 通过、4 跳过**，
  `field-creation-related-final.log`。该组含最终 17 项中的 16 项。
- 初始化状态保留、结构体 offset、AD 和 ordered-dense AOT 相关检查 **80 通过、2 跳过**，
  `field-creation-integration-final.log`。与其他组有重叠，计数不累加。
- 独立复现为 `/workspace/scratch/probe_field_creation_recovery.py`，接受
  `offset/order/grad/mixed/struct/shape` 参数；`TI_MODULE=taichi` 可切到上游。
  原始／修复后／上游日志均保留为 `field-creation-*-{before,after,upstream}.log`。

这里修的是字段工厂的失败边界，没有宣称任意手工 `SNode` 建树或 native 分配失败具备
事务回滚能力；也没有通过 reset、删除已有声明或重建零值对象来恢复运行。

## 当前处置与持续工作

本轮扩大检查覆盖 field／复合类型、外部数组、函数和装饰器参数、初始化与生命周期。
H-05、H-07、H-09、H-10、H-12、H-13、H-15、H-16 的局部修复完成并有回归；
H-08 完成旧测试调整。H-14 完成 CPU 连续数组真实共享及 full 档别名修复，保留两种暂存配置边界。
上述生命周期保护属于必要的失效边界，不应单独计为可恢复运行。
H-17 已补上配置准备失败的状态保留，H-18 补上字段工厂失败后的继续运行能力。
显式 reset/destroy 已释放的数据不能凭空恢复，
不会自动创建零值资源来冒充原数据。

本轮鲁棒性目标已达到约定的交付条件：H-17/H-18 修复失败后的状态保留，H-14 恢复 CPU
连续数组真实共享，H-06 恢复返回值、断言及可追溯 CPU real_func 的合法只读调用。
上述路径均有实际继续执行证据，不以异常文案作为完成。后续又完成 CPU 标量引用、dense field
引用地址和反向 AD 只读输入修复。H-22 已补齐前向 AD 外部系数读取；剩余递归、
前向 AD 实数外部中间量、原生 Program
初始化回滚和手工 SNode 事务仍明确保留；没有宣称所有兼容性缺口已解决。匹配 CPU 构建
已可用。接续的 H-19/H-20 已将静态库依赖与 pybind ODR 修复纳入正式 CMake，
无 overlay 的 CPU 原生验证及 split 配置验证见 [验证记录](python_array_validation.md#h-19h-20forge-构建修复)。
最终还以同一份匹配 CPU 库复测 H-17/H-18：初始化／field 构造失败恢复 **27 项通过**，
见 `python-api-recovery-current-native-final.log`。
本分支只保留可审阅的本地提交，没有合并主分支或推进 PR。

本次追加证据保存为 `python-api-maintenance-checkpoint-validation.tar.gz`，
包含原始探针、前后／上游日志、提交差异和 SHA-256 manifest；此前证据包继续保留。

前一阶段的两项 `Program.fill_uint64` 配套验证仍保持原结论，见
[验证记录](python_array_validation.md)。本清单不将其重复算作新发现。
