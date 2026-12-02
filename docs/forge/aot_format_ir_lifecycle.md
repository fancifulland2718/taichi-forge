# H-24：unified 与设备专用 AOT 的函数定义复用

接续 `2ddbfdc`，使用同一分支已构建的 CPU split runtime 做检查。后续维护补充了格式公开
名称和延迟内联对照；没有改编译器或运行时实现，也没有重新构建原生库。
结论应区分产物格式、生产接口和消费端所有权。

## 格式合同

| 格式 | 生产端保存什么 | 消费端仍需做什么 |
| --- | --- | --- |
| `x64-bitcode`／`arm64-bitcode`／`cuda-bitcode`（旧名 `bc`） | 已按对应后端降低的 kernel LLVM bitcode，含该后端的任务与调用 ABI | LLVM 后端编译、装载与运行准备 |
| `x64-bitcode-library`／`cuda-bitcode-library`（旧名 `bc-library`） | 同样属于设备／后端专用 bitcode；将相容的函数体拆成共享单元 | 链接需要的 helper、特化和后端编译 |
| `unified-bitcode-library`（旧名 `unified-bc-library`） | 在任务调度、SNode 访问和目标数据布局降低前保存的通用语义，以 LLVM bitcode 作为载体 | 恢复逻辑 IR，按实际后端降低、编译与特化 |

`bc-library` 的共享存储方式不使它成为 unified。文件都以 `.bc` 结尾，也不表示其语义阶段相同。
实际归档中，前两者有 `aot_metadata.json` 的 `kernel_format`、`runtime_context_v2` 调用合同；
unified 具有 `unified_llvm.json`、`unified_abi.json` 及逻辑签名／代码单元。
公开名称在生产入口归一化为既有编码，归档和缓存格式不改。
完整名称、CPU 架构边界及迁移方式见[产物格式指南](aot_deployment_profiles.zh.md)。

统一 writer 的 `lower_body()` 在克隆上工作，`UnitWriter` 明确工作在 offload、SNode lowering、
target data layout 之前；例如数组／存储操作保留逻辑索引，由消费者决定地址与 ABI。
设备专用管线已经完成这类选择，不能把其结果重新标成 unified。PTX、cubin 以及普通 Vulkan
SPIR-V 也属于设备专用路线；本轮未执行这些 GPU 格式。统一包支持的 x64／CUDA／Vulkan
消费集合仍受入口操作、硬件能力和 provider 合同约束，不代表任意程序均跨设备可用。

## 根因：低层 Module 共享可变的函数定义

调用链如下：

1. [`Module.add_kernel`](../../python/taichi_forge/aot/module.py) 用相同参数特化键取得已有 kernel，
   `_for_aot=True` 用于构建生命周期，未建立 unified 专属的定义域。
2. [`Func._real_function_variant_id`](../../python/taichi_forge/lang/kernel_impl.py) 的普通路径按
   参数特化和 compile tier 管理同一 Program 内的函数变体，没有区分通用定义与设备降低结果。
3. [`KernelCompiler::compile`](../../taichi/codegen/llvm/kernel_compiler.cpp) 克隆 kernel IR，
   但 `FuncCallStmt` 仍引用共享的 `Function *`。
4. [`CompileTaichiFunctions`](../../taichi/transforms/compile_taichi_functions.cpp) 对
   `func->ir` 原地调用 `compile_function`，将其推进到 `BeforeLowerAccess`、`OptimizedIR`。
5. [`helper_digest`](../../taichi/codegen/llvm/unified_bitcode.cpp) 需要 AST／InitialIR；之后再
   导出 unified 时，kernel 的前端 IR 尚在，其调用的 helper 却已被设备管线降低。

因此新建一个 `Module`，甚至创建一个调用相同 helper 的新 kernel，都不能恢复通用定义。
现有检查防止把已设备化的函数体误当成通用语义；修复应处理定义的所有权与阶段，不应删除检查。
`FunctionCodeScope` 管理的是目标函数代码缓存的作用域，不保存／恢复原始函数 IR。

## CPU 实验

每行使用一个新进程、一个 Program，关闭离线缓存。每个成功产物都交给另一独立进程消费，
避免把导出顺序与消费端 Program 的限制混在一起。标量输入 8 的期望结果为 9；新 caller 为 19。

| 同一生产会话中的顺序 | 结果 |
| --- | --- |
| 设备专用 `bc` → unified | 前者导出／消费通过；后者在 helper 阶段失败 |
| 设备专用 `bc-library` → unified | 同上 |
| JIT → unified | JIT 正确；unified 在 helper 阶段失败 |
| unified → `bc` → unified | 前两次导出／消费通过；第三次失败 |
| `bc` → 新 kernel 调用相同 helper → unified | 仍失败；函数实例数保持 1，未发生定义退休 |
| unified → unified → `bc-library` → `bc` | 四次均通过 |
| 普通内联 `ti.func`：`bc` → unified | 此小例均通过，没有创建 real-function 实例 |

七个进程最后的普通 JIT 调用均正确。这里确认的是共享 `real_func` 变体的阶段污染，
没有由单个内联例子推断所有 `ti.func`、自动函数提取、模板或递归路径都不受影响。

### 补充：延迟内联与只有一次 helper 调用的 kernel

开启既有可选项 `jit_function_library=True` 后，普通 `ti.func` 在符合条件的线程内调用
位置会生成带 `_backend_inline_function=True` 的私有函数变体。外层只有 `fill(out)` 的
kernel 中，`fill` 循环调用标量 `leaf` 并写入数组；编译 profile 确认 `leaf` 经过一次
`python.func.real_transform`。此时 **JIT → unified** 也出现相同 helper 阶段错误。
这把已确认影响范围扩展到延迟内联变体，不限于显式 `ti.real_func`；没有修改该选项默认值。

薄包装不等于无计算：

```python
@ti.real_func
def set_value(out: ti.types.ndarray(ti.i32, 1), value: ti.i32):
    out[0] = value + 7

@ti.kernel
def thin(out: ti.types.ndarray(ti.i32, 1)):
    set_value(out, 5)
```

此 kernel 在 JIT、首次 unified 导出消费及设备专用 bitcode 消费中均把 `out[0]` 写为 12。
另一个 `mixed` kernel 在调用后再写 `out[1] = out[0] + 10`，得到 `[12, 22]`；它在先 JIT
后导出 unified 时仍失败。循环 helper 的薄包装同样实际写出 `[1, 4, 7, 10]`。
内联可以消去调用边界，必须保留这些可观察效果。

只有无可观察副作用且结果不被使用的调用才可能被死代码消除。补充用例也验证了这种
纯计算未使用结果的 kernel 可作为 no-op 执行；它不能解释上述有副作用用例的失败。
因此没有新增“kernel 只含函数调用就拒绝”的规则。

四组新进程对照（显式 real_func、带额外写入的 caller、开启延迟内联、先 unified 后设备
导出再 unified）都复现预期顺序依赖；每次失败之后普通 JIT 仍正确。延迟内联的第三次
unified 导出先通过未提取 helper 的 `thin`／`mixed`，再在包含提取后 `leaf` 的 `wrapper`
处失败，进一步定位到函数定义阶段，而不是整个 Module 无内容。

## 高层包导出已有隔离

`export_package(..., artifact_format="unified-bitcode-library")` 在
[`export_library`](../../python/taichi_forge/aot/_unified_package.py) 中启动独立 worker，
重新加载源码并建立自己的 Program；`PackageCompilation` 和 deployment capture 另外管理
构建拥有的 kernel／函数变体。

实测同一调用方先 JIT，再 `Module(..., artifact_format="bc-library")` 导出，然后进行
统一包导出：**包导出与独立消费均通过，调用方原 Program 保持不变，原 JIT 继续正确运行**。
因此不能把低层 `Module` 的问题概括为“unified 包导出不能接在 JIT 后面”。高层包是源码定义
导出；它不承诺复用调用方已经实例化、降低的那个函数对象。

## 另一个独立的消费端边界

unified 首次数值入口查找可能调用 `Runtime::get_unified_compiler()`，创建 `compile_only`
Program。设备专用 bitcode 的此次消费不需要恢复这一层通用 IR。

在已有活跃 JIT Program 的进程中，再创建独立 `Runtime("cpu")` 并查找 unified kernel，
本轮复现 `Only one instance at a time`。`ti.aot.borrow_runtime()` 已共享调用方的 Program，
同样产物可以执行；失败之后原 JIT 和借用路径也仍可用。独立消费进程同样通过。
这是已有 Program 所有权限制，应与 H-24 的生产端 helper 阶段错误分开记录。
是否放宽独立 runtime 与 JIT 的这一共存方式，需要单独处理 Program 生命周期。

## 修复方向与成本边界

后续[定义所有权分析](aot_helper_definition_ownership.md)确认，已封装的 unified helper
不受后续 JIT 影响，而重新捕获相同源码可能读取新的静态值。最新设计还要求明确区分
调用合同与实现更新：体内修改不应导致 caller 重新 produce，旧包保持旧语义也不妨碍
新包复用 caller 并绑定新 helper。待本地最新实现提交后，优先接入其定义版本／生命周期；
额外保存前设备 IR 仅作缺少可恢复源表示时的后备候选。不会单独限制只有一次 helper
调用的 kernel，也不将现有 SHA256 引用方式固化为长期合同。

具体实现必须明确源码捕获语义：重新执行 Python 前端可能读到变化后的闭包、全局值或
`ti.static` 条件，不能只清空函数缓存后重新调用 `do_compile()`，便假定恢复了原定义。
仅增加格式缓存键也不够，根 kernel 的调用引用和递归／嵌套 helper 闭包必须归属同一捕获域。
高层包已有源码定义合同，不能据此默认为低层 Module 改用重新捕获合同。
局部候选、首次复制／IR 留存成本和执行证据见上述分析；候选尚未实施。

本轮没有放宽类型／阶段检查、自动切换格式、静默重置用户 Program，或增加长期缓存。
若继续修复，必要对照是上述顺序用例、捕获值变化、共享／嵌套 helper、原 JIT 继续可用，
以及冷导出的函数变体数量、峰值内存、重复导出工作量；已有热 JIT 路径不应增加工作。
这些成本尚未测量，不据此声称某个修复方案没有性能影响。

## 复现入口

证据目录为 `/workspace/artifacts/aot-format-investigation/`，归档为
`/workspace/artifacts/aot-format-investigation.tar.gz`。

```bash
python /workspace/artifacts/aot-format-investigation/run_probes.py
bash /workspace/artifacts/cpu-aot-validation/run-validation.sh \
  /workspace/artifacts/aot-format-investigation/probe_consumer_ownership.py
# 包输出必须是新目录；最后一个参数可以指定其他输出名。
bash /workspace/artifacts/cpu-aot-validation/run-validation.sh \
  /workspace/artifacts/aot-format-investigation/probe_package.py /tmp/forge-format-check-new
```

`results.json`／`summary.log` 是修正后的生产／独立消费实验；`package.log` 与
`consumer-ownership.log` 分别保留高层包和借用验证。最初在生产进程中新建独立 runtime 的
实验保存在 `initial-same-process-consumer/`，其入口查找失败不计为 unified 导出失败。
所有结果来自 x64 CPU，未验证 GPU 执行或跨设备数值一致性。

后续命名与延迟内联证据保存在 `/workspace/artifacts/aot-format-naming/`：

```bash
python /workspace/artifacts/aot-format-naming/run_probes.py
bash /workspace/artifacts/cpu-aot-validation/run-validation.sh -m pytest -q \
  tests/python/test_aot_artifact_format.py \
  tests/python/test_aot_runtime_consumer.py::test_cpu_aot_real_function_references_in_standalone_process \
  tests/python/test_aot.py::test_aot_ptx_rejects_other_backends
```

上述 9 项通过，包含新旧名称的独立消费、统一包导出、包缓存命中及归档编码保留。
另外运行了既有 CPU 包对象增量复用和延迟内联嵌套控制流测试，4 项通过，总计 13 项。
命名归一化只发生在导出入口，不进入 kernel 调用、编译 pass 或 runtime 执行热路径。
没有据此推断任何性能提升；arm64／CUDA／Vulkan 的名称约束来自既有实现，本机没有执行
这些后端。H-24 的 IR 所有权问题仍未修复。
