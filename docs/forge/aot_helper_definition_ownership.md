# H-24：延迟内联的调用合同与函数定义所有权

本轮固定的新基线为远端 `master` 的
`3e09cf36786b07b15457cd83e2bbb36886ce2058`，合入现有维护分支的提交为
`25a2bd2`。仓库没有名为 `main` 的远端分支。

## 新基线的增量机制

helper 内部计算改变而调用合同不变时，应更新 helper 实现及本次构建的绑定，
复用 caller 的 produce 结果。旧包保持旧语义，新包选择新实现，两者不冲突。

新基线已经沿此方向前进：

- `_value_functions.compile_values` 可独立编译已识别的 typed value helper，
  比较实际参数／返回 ABI，不需要先重新 produce 一个 caller。
- `value_routes.json` 保存稳定调用槽；`value_implementations.json` 选择新的实现。
  符合条件的算术修改仅发布实现单元与绑定，caller 的 bitcode 字节不变。
- `read_bound_unified_kernel` 按绑定加载实现；消费端有效身份考虑实现变化，
  避免复用已内联旧函数体的执行缓存。
- 输入输出类型、外部依赖或静态条件发生变化时，沿既有依赖判定重建受影响入口。

SHA256 仍用于单元完整性、存储去重及部分缓存键；这不等于 caller 必须随函数体变化
重新 produce。不能把“源码仍有 SHA256”解释为新机制尚未生效，也不能声称所有 helper
都能独立替换。目前独立路径有明确的 value-formula 适用范围。

“输入输出不变”依据解析与类型化后的合同，不只比较 Python 注解。数组原地写入属于
可观察输出；资源、引用和 Host／静态求值依赖也不能被当作普通局部算术变化忽略。
H-24 不扩大这条增量路径的适用范围。

## 新机制没有覆盖的 live 定义生命周期

低层 `ti.aot.Module` 可以直接使用同一 Program 中已经实例化的函数。它不具备高层包
worker 的独立源码捕获域，也不保证已有一个可恢复的 portable 单元。

修复前的链条是：

1. Python 捕获静态值和具体参数，产生 `Function::ir`。
2. 设备编译复制 kernel IR，但其中的 `FuncCallStmt` 仍指向同一个 helper。
3. `compile_function` 原地降低该 helper，推进到 `BeforeLowerAccess`／`OptimizedIR`。
4. 后续 unified 导出只能取得已设备化的 helper，报
   `Unified LLVM requires a pre-device helper body`。

新基线 CPU 原生库仍复现此错误：显式 `real_func` 的设备导出 → unified，
以及开启 `jit_function_library` 的普通 `ti.func` 的 JIT → unified 都失败。
包含额外数组写入、嵌套调用的 kernel 同样受影响。只有一次 helper 调用的 kernel
不需要特殊限制；其数组写入或返回值本来就是有效计算。

目标 lowering 保持数值意义，但会改变数组地址、任务和调用 ABI 的表示。只修改阶段
标签、删除检查或重新核对 dtype，不能把设备 IR 还原成通用定义。
重新执行 Python 前端也可能读取变化后的闭包或全局值，不等价于恢复原先捕获的实现。

## 局部修复

在原有 `Function` 对象内保留该特化的源 IR：

- 首次进入破坏性设备 lowering 时复制一次 AST／InitialIR；之后的设备编译继续使用
  原有 `ir` 与阶段缓存，不按 caller 重新降低 helper。
- unified 的函数体生成、闭包身份读取和 standalone value emitter 从源 IR 读取，
  并在自己的克隆上变换。嵌套 helper 分别读取各自对应的源定义。
- `set_function_body` 清掉旧留存，`retire_definition` 同时释放源 IR、设备 IR 和
  前端 context；对象析构也自然释放它。没有全局表或独立永久缓存。
- 已有稳定调用槽、实现绑定、增量分类、归档编码和编译默认选项不变。

因此两种情况有不同而自然的行为：低层 Module 复用一个已捕获定义时保持原静态值；
高层新构建生成新 helper 时仍可以复用 caller 并绑定新实现。此修复不会把逻辑函数
锁定到第一次历史捕获。

实现入口：
[`Function`](../../taichi/program/function.cpp)、
[`compile_function`](../../taichi/transforms/compile_to_offloads.cpp)、
[`unified_bitcode.cpp`](../../taichi/codegen/llvm/unified_bitcode.cpp)。

## 使用与成本边界

同一会话可以先 JIT，再导出设备专用 bitcode 和 unified；无需重建函数对象或重置
Program。推荐公开格式名为 `x64-bitcode`、`arm64-bitcode`、
`cuda-bitcode` 及相应 library 形式；通用格式为 `unified-bitcode-library`。
旧格式别名与归档内部标记保留，详见[格式指南](aot_deployment_profiles.zh.md)。

```python
@ti.real_func
def add_one(x: ti.i32) -> ti.i32:
    return x + 1

@ti.kernel
def run(x: ti.i32) -> ti.i32:
    return add_one(x)

assert run(8) == 9  # 已完成设备 JIT lowering。
module = ti.aot.Module(artifact_format="unified-bitcode-library")
module.add_kernel(run)
module.archive("run.tcm")
```

留存成本随**已进入设备 lowering 的活跃函数特化**增长，不随调用次数或 caller 数量增长。
每个这样的特化增加一次源 IR 克隆及其内存；已有热调用没有新增检查或复制。
普通内联模板不经过此设备函数路径。不会为纯 JIT 提前执行 LLVM portable 导出。

源 IR 的额外内存不是零，首次编译的复制也不是免费；下述测量只描述所用 CPU 工作负载。
当前 Cloud 没有 GPU，CUDA／Vulkan／arm64 的执行仍未验证。
独立 `Runtime("cpu")` 与活跃 JIT Program 的共存限制属于另一层生命周期：
同进程消费请用 `ti.aot.borrow_runtime()`，独立进程可用轻量 runtime。

## H-25：消费 Host 包不应使构建基线失效

原生顺序回归通过后，新基线的三条增量用例仍失败。跟踪显示，`_local_edits` 在调用
任何数值编译前就退出：正常 `load_package` 导入 Host 模块生成 `host/__pycache__`，
`is_recorded_output` 发现发布目录不再匹配收据，因而退回普通 producer。
该 Python 路径与 `3e09cf3` 相同；临时禁止写入 `.pyc` 时同一原生库的 ABI 增量用例通过，
确认它不是 H-24 源 IR 留存引起的退化。

现在 `HostProjection` 使用局部 SourceFileLoader，只阻止向发布目录写字节码缓存。
产物校验仍严格，Python 全局选项不变，正常缓存读取及**包外** `sys.pycache_prefix`
继续生效。未配置外部缓存时，新一次 Host 模块装载需要从源码编译 Python 字节码；
若希望跨进程复用，可以用 `python -X pycache_prefix=/path/outside/package ...`。
这不改变数值 kernel 的 produce、prepare 或执行选项。
旧消费已写入额外文件的基线仍按既有完整性规则回退，生成新产物后可正常增量复用。

回归明确打开 Python 字节码写入，消费前后逐文件比较包内容，并检查后续算术修改的
caller 复用；另一用例验证外部缓存确实生成且下一次读取不重写。

## 原生执行与增量证据

CPU split runtime 与 Python shim 均从合入后的分支源码构建，LLVM 20.1.7、Python 3.12.14，
x64 CPU，Cloud 限额 4 CPU／16 GiB，无 GPU。原生宿主库沿用本工作区验证配置
`-O0 -g0 -DNDEBUG`，没有改项目默认编译选项。

最终两组共 **28 项通过**：

- 11 项覆盖三种初始顺序 × 显式／自动提取 helper、嵌套与共享定义、冻结配置、
  退休后的源表示不可导出，以及只加载 runtime 的 `python -S` 独立进程消费。
  重复 unified 归档内容完全相同；增加 caller、切换格式、重复导出均无新增源 IR 复制。
- 17 项覆盖 value-helper 增量 ABI、推断返回类型、相同实现的独立逻辑函数、串行／并行
  调用槽、Host 外部字节码缓存、既有 JIT 内联／张量／静态依赖、退休与格式别名。
  body-only 更新时 `compiled_definitions=[]`，符合条件的用例没有 caller 重链接或 root
  emission；既有 caller 成员字节不变，新实现执行结果正确。实际 ABI 改变时重建两个 root。
- 独立顺序探针从“设备导出成功、unified 失败”变为两者均可消费；包括未使用结果的纯调用。
  修复前后设备 bitcode 成员字节相同，构建 ABI 指纹元数据随原生构建变化。

主回归入口：

```bash
bash /workspace/artifacts/cpu-aot-validation/run-validation.sh -m pytest -q \
  tests/python/aot/compilation/test_aot_helper_source_lifetime.py \
  tests/python/aot/execution/test_aot_runtime_consumer.py::test_cpu_aot_real_function_references_in_standalone_process
bash /workspace/artifacts/h24-definition-fix/check-incremental.sh
```

## 编译与内存对照

`measure_helpers.py` 为 32 个 helper 各捕获 32 步算术；每个 helper 有两个共享 caller。
先编译第一批 caller，再编译第二批，最后热调用 3,200 次。修复前后各运行三个新进程，
关闭离线缓存、开启相同 compile profile，以下为中位数：

| 测量 | 修复前 | 修复后 |
| --- | ---: | ---: |
| 第一批编译并执行 | 1.024 s | 0.990 s |
| 第二批共享 caller 编译并执行 | 0.411 s | 0.411 s |
| 3,200 次热调用 | 0.188 s | 0.200 s |
| 第一批阶段 RSS 增长 | 18,104 KiB | 19,976 KiB |
| 第一批源 IR 复制次数／耗时 | 0 | 32／2.86 ms |
| 第二批及热调用源 IR 复制次数 | 0 | 0 |

增加的阶段 RSS 增长约 1.8 MiB，是进程级观测，不是 IR 对象精确大小。
冷编译范围为修复前 0.967–1.098 s、修复后 0.949–1.019 s；热调用为 0.187–0.204 s
与 0.193–0.207 s。范围有重叠，样本小；这些总耗时不证明加速，也不证明零开销。
能直接确认的新增工作是首次 32 次复制，总计约 2.9 ms；热路径不新增这项工作。
大函数及更多活跃特化的留存成本仍应在实际项目中评估。

详细证据位于 `/workspace/artifacts/h24-definition-fix/`：构建日志、原生库摘要、
`order-tests.log`、`incremental-final-tests.log`、顺序探针归档、初次失败与定位日志、
六次测量原始 JSON／CSV，以及 `measure-summary.json`。复现测量：

```bash
bash /workspace/artifacts/cpu-aot-validation/run-validation.sh \
  /workspace/artifacts/h24-definition-fix/measure_helpers.py /tmp/forge-helper-cost.json
```

本阶段完成这两个可复现缺口；后续最有价值的补充是 GPU 实机上的同类导出顺序与较大
helper 工作负载的内存对照。前向 AD 外部数组、原生初始化失败回滚等既有独立问题仍见
[问题清单](python_api_issue_inventory.md)，本次没有扩展其合同。
