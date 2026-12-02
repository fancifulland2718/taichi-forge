# H-24：延迟内联的调用合同与函数定义所有权

接续 `4da7f5a`。本轮只分析机制、补充执行证据和文档；原生库沿用已有 CPU 构建。
**不新增“kernel 只能调用一个 func 就非法”的 AOT 规则。** 如果定义所有权的修复自然覆盖
这种入口，就与包含额外计算的入口一起支持，不引入额外语法限制。

## 调用边界与定义是两层信息

“调用者通过输入输出合同引用通用数值函数，内容在以后内联”适用于已经封装完整的函数
单元。当前 unified 格式正是这个结构：caller 保存 `forge.fn.<SHA256>` 引用，归档另外
保存对应函数体。调用边界不要求提前把所有 helper 展开进每个 kernel。

输入输出合同包括值类型／返回结构、数组元素及维度合同、值参数与引用参数的区别、
资源描述符和捕获资源的绑定。数组原地写入属于可观察输出；即使 Python 签名没有返回值，
也不能把它当成没有效果。类型合同用于确定如何调用，内容身份用于确定调用哪个已经
捕获的定义；两者不互相替代。资源效果分析可采用保守结果，不需要为 H-24 新增一套函数
内容审查机制。

检查已有延迟内联示例的 unified 归档，得到：

```llvm
; caller 的循环体：构造参数帧并引用独立的通用 helper
call void @forge.fn.<helper_digest>(ptr %context, ptr %inputs, ptr %results)

; helper 的独立定义，省略参数帧的 load/store
%product = mul i32 %value, 3
%result = add i32 %product, 1
```

`wrapper` 根单元为 2,068 字节，`leaf` 为 1,448 字节；后者没有目标 triple。尺寸仅描述
这个小归档，不用于估算原生 IR 留存成本。检查程序直接读取 bitcode，没有通过目标编译
管线重写它。

## 两个内联时点及当前缺口

| 路径 | 生产端表示 | 后续处理 |
| --- | --- | --- |
| 普通 `ti.func` 开启 `jit_function_library` | 合格调用被提取为私有 `Function`，标记 `backend_inline` | 设备 codegen 生成函数并设置 LLVM `AlwaysInline` |
| 设备专用 bitcode library | 保存已按目标降低的共享 LLVM 函数单元 | 消费端按既有策略链接、特化与内联 |
| unified bitcode library | 保存目标降低前的逻辑操作和独立 helper 单元 | 消费端加载依赖、内联通用 helper、恢复 IR，再做目标降低 |

unified 的 [`import_helpers`](../../taichi/codegen/llvm/unified_kernel_reader.cpp)
按 digest 加载所选入口需要的依赖，验证内容及函数 ABI，先处理嵌套依赖，再调用
`llvm::InlineFunction`。`read_unified_kernel` 在它之后整理局部变量和控制流，交给
`KernelReader` 恢复逻辑 IR。因此当前 unified 消费并非直到机器码生成才第一次内联。

H-24 发生在这些消费步骤之前：

1. Python 前端完成参数特化和静态值捕获，生成 `Function::ir`。
2. [`KernelCompiler::compile`](../../taichi/codegen/llvm/kernel_compiler.cpp) 复制 kernel
   的 IR；`FuncCallStmt` 中的 `Function *` 仍指向同一个 helper 定义。
3. [`CompileTaichiFunctions`](../../taichi/transforms/compile_taichi_functions.cpp) 把该
   helper 的唯一 IR 原地推进到 `BeforeLowerAccess`／`OptimizedIR`。矩阵指针、原子操作、
   资源访问等都可能已转换为目标管线的表示。
4. 后来的 unified writer 准备封装 helper，却只能拿到这个设备化对象。
   [`helper_digest`](../../taichi/codegen/llvm/unified_bitcode.cpp) 要求 AST／InitialIR，
   因此报错。

数值意义应保持，不代表 IR 表示仍相同。例如 unified 数组访问保存逻辑索引和描述符，
设备 lowering 可以把它改成目标布局上的地址计算；设备 helper 的 RuntimeContext 调用
约定也不是 unified 的三指针私有参数帧合同。修改阶段标签或只重新核对 dtype 不能恢复
丢失的通用表示。

## 已封装定义不受后续 JIT 影响，重新捕获则可能改变内容

新增探针定义 `helper(x) = x + settings['bias']`，一个 kernel 只返回 helper 结果，
另一个在调用后加 10。先以 `bias=1` 导出 unified，再运行 JIT，把配置改为 99。
输入均为 8，关闭离线缓存。

| 路径 | 两个入口结果 |
| --- | --- |
| 首次 unified 归档消费 | 9、19 |
| 修改配置后的原 JIT 变体 | 9、19 |
| 此时导出的设备专用 library | 9、19 |
| 此时再次消费原 unified 归档 | 9、19；归档 SHA256 未变 |
| 此时从原 live Function 再导出 unified | H-24 阶段错误 |
| 用相同源码重新建立定义后导出 unified | 107、117 |

新旧归档的入口签名哈希完全相同，各自的两个入口共享一个 helper；两个归档的 helper
内容哈希不同。这说明已封装的数值单元保持稳定，缺口在 live 定义转换为通用单元的过程中。
同时说明“重新跑一遍 Python 前端”不等价于恢复已经捕获的定义，即使输入输出合同未变。

已有 `Function::ast_serialization_data_` 用于缓存身份；没有对应的通用 IR 恢复路径。
`FunctionCodeCache` 保存的是带目标与布局的 LLVM 代码，不能作为统一前端定义的替代品。
高层 `export_package` 的独立源码捕获仍是有效路线，但不能无说明地把这种源码定义合同
移植到复用已有特化的低层 `Module`。

## 建议的最小修复边界与成本

新的证据更支持保留首次捕获的通用定义，而不是在低层 Module 中重新读取当前 Python
状态。一个局部候选是：**在 helper 首次破坏性 lowering 前保留一份只读的前设备 IR，
现有设备 IR 和编译缓存继续复用；unified 导出从只读定义生成代码单元。**

具体边界：

- 按现有函数特化拥有源定义，不按每个调用点复制；单调用 kernel、额外计算、共享与嵌套
  helper 使用同一规则。嵌套调用必须全部解析到对应源定义，不能只复制根 kernel。
- unified 的函数体、签名和捕获资源绑定必须来自同一份特化；保留 frozen 常量，禁止
  静默重新执行 Python 捕获。读源定义不能通过临时交换 `Function::ir` 改变其他编译任务。
- 定义退休时一并释放新增状态；设备编译仍使用其现有阶段缓存，避免每个新 caller 都
  重新降低完整 helper 闭包。归档格式及消费端内联机制不需要因这个缺口重写。

这个方案不是零成本：每个首次进入设备 lowering 的函数特化会增加一次复制，并留存一份
源 IR。重复导出和已有热调用不需要反复捕获、复制，但这一点仍须在实现中验证。
如果直到用户第一次导出 unified 才保存，此时可能已经发生 JIT lowering，无法修复现有
顺序问题；若提前为每个 JIT helper 生成 portable bitcode，则又把不必要的 LLVM 导出工作
加入普通首次编译。这两种方式都不能被描述成免费延迟保存。

本轮未实现这个候选，不声称其内存或性能成本已验证。实施前应测首次编译的额外复制成本、
大量共享 helper 的峰值留存、重复导出的变体／工作量和退休释放；验证入口包含现有顺序
用例、冻结配置、嵌套与共享依赖、数组副作用以及原 JIT 持续可用。重点是保住定义所有权，
不增加薄包装的语法特判，也不改变默认编译选项。

## 复现与证据

目录：`/workspace/artifacts/aot-helper-ownership/`。

```bash
bash /workspace/artifacts/cpu-aot-validation/run-validation.sh \
  /workspace/artifacts/aot-helper-ownership/probe_frozen_definition.py \
  /tmp/forge-helper-frozen-check
python /workspace/artifacts/aot-helper-ownership/inspect_units.py
```

`frozen/result.json`、`frozen.log` 和三个 TCM 保存新探针结果；`wrapper.ll`、`leaf.ll`、
`units.json` 保存已有延迟内联归档的检查结果。bitcode 内容哈希与归档文件名核对一致。
执行证据来自 x64 CPU；没有执行 GPU／arm64，也没有重建原生库。
