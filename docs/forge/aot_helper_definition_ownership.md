# H-24：延迟内联的调用合同与函数定义所有权

初始调查接续 `4da7f5a`，执行证据使用已有 CPU 构建。后续已对照最新可见远端
`700eb1122e646ce3b692f329d170bd0adc53d491`，并按确定的身份／依赖分离方向调整方案。
用户本地尚未提交的实现不是本次可验证基线；等其提交后再同步并实施，不预先固化旧机制。
**不新增“kernel 只能调用一个 func 就非法”的 AOT 规则。** 如果定义所有权的修复自然覆盖
这种入口，就与包含额外计算的入口一起支持，不引入额外语法限制。

## 最新方向：实现更新不向 caller 的 produce 身份传播

函数内部计算改变而调用合同不变时，新构建应更新该函数的实现，复用调用它的对象的
produce 结果。延迟内联使这件事可行。旧包保持旧语义，与新包绑定新 helper 并不冲突；
前一轮冻结常量实验不能推出“新包必须重新 produce 全部 caller”。

后续机制需要区分以下信息，而不把 SHA256 当作公共身份合同：

| 信息 | 作用 | 函数体内部更新时 |
| --- | --- | --- |
| 逻辑定义／调用绑定 | 标识调用的是哪个函数特化 | 可保持稳定 |
| 调用合同 | 参数、返回值、资源及调用方实际依赖的约定 | 合同不变则保留 caller 的 produce 结果 |
| 实现版本 | 标识本次构建选定的数值实现 | 更新 helper，更新链接绑定和受影响的消费端执行缓存 |
| 产物完整性摘要 | 校验存储字节或参与去重 | 算法、是否使用哈希及保存位置服从新实现，不决定 caller 是否重编译 |

关键是改变依赖关系与失效传播规则。即使把 SHA256 换成递增版本，只要仍将 callee 的实现
版本递归混进 caller 的 produce 键，仍会级联失效。反过来，内容摘要还用于文件校验，也
不妨碍 caller 按稳定合同复用。

“输入输出不变”应以解析后的合同为准，不只比较 Python 注解。调用方若实际依赖 helper
的读写效果或在 Host／静态求值阶段使用了它的结果，这些依赖也要单独处理：保持稳定的
保守效果合同，或更新所需摘要／声明。不要把这类工作自动扩大为所有 caller 重新编译。
无关 Host 声明查询也不应因普通设备函数体变化全部重做。

### 已发布源码做到哪里

以下为固定远端 `700eb11` 的源码对照，不代表已经看到用户尚未提交的最新本地实现：

- `528dbdc`：`value_formula_interface` 区分可识别的局部算术修改与外部结构变化；
  `HelperRelinker` 用实际捕获到的参数／返回 ABI 复用已提取的 caller。
- `f9f2b24`：`SealedCallers` 在调度前选择复用对象；每个既有 ABI 仍需至少一个普通
  编译入口产生新的 typed helper，其余符合条件的 caller 不再重跑完整 produce。
- `5e29488`、`c479236`：继续复用不依赖被改 helper 的 Host 声明查询。
- 当前引用仍为 `forge.fn.<digest>`。`HelperRelinker.relocate` 改写 bitcode 中的引用，
  对改变后的 caller 字节重算 SHA256；caller 的产物身份可以变，但没有因此重新生成其
  AST／LLVM 函数体。源码中仍使用 SHA256，不能声称弃用已完成。

本轮直接运行了该固定版本的源码分类器：算术修改保持外部结构摘要、改变函数体摘要；
显式返回 dtype、新增全局读取和资源写入改变外部结构摘要。另一个例子把推断返回值的
`x * 2` 改成 `x * 0.5`，仍通过初步候选识别，因此必须在后续比较实际类型 ABI。
五个轻量对照均符合预期；它们没有启动原生编译或测量性能。

上游 `test_unified_helper_value_abi_controls_caller_relocation` 已包含如下验收断言：
body-only 更新时只编译一个入口并重链接另一个；ABI 改变时重新生成两个 root。
`test_unified_changed_inferred_result_type_recompiles_callers` 覆盖推断结果类型改变。
本轮审阅了这些断言，没有复跑最新版本的端到端测试。

## 调用边界与定义是两层信息

“调用者通过输入输出合同引用通用数值函数，内容在以后内联”适用于已经封装完整的函数
单元。已调查版本的 unified 格式是这个结构：caller 保存 `forge.fn.<SHA256>` 引用，归档另外
保存对应函数体。调用边界不要求提前把所有 helper 展开进每个 kernel。
这是现有产物编码的事实记录，不是后续函数身份／更新机制必须保持的设计。

输入输出合同包括值类型／返回结构、数组元素及维度合同、值参数与引用参数的区别、
资源描述符和捕获资源的绑定。数组原地写入属于可观察输出；即使 Python 签名没有返回值，
也不能把它当成没有效果。类型合同用于确定如何调用，本次构建的绑定决定选用哪个实现
版本；两者不互相替代。资源效果分析可采用保守结果，不需要为 H-24 新增一套函数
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
这只约束恢复同一实现版本的行为；新构建可以有意生成新 helper 版本，并复用、重新绑定
已有 caller。实验没有测量 caller 的增量 produce，不为递归内容哈希失效提供依据。

已有 `Function::ast_serialization_data_` 用于缓存身份；没有对应的通用 IR 恢复路径。
`FunctionCodeCache` 保存的是带目标与布局的 LLVM 代码，不能作为统一前端定义的替代品。
高层 `export_package` 的独立源码捕获仍是有效路线，但不能无说明地把这种源码定义合同
移植到复用已有特化的低层 `Module`。

## H-24 修复边界：先对齐新基线的定义版本，再确定留存方式

H-24 仍要求同一实现版本的通用表示不被设备 lowering 破坏，但不能据此把逻辑函数永久
锁定在第一次历史捕获，也不能重新引入 caller 对整个 helper 内容闭包的 produce 依赖。
**优先接入新基线已有的定义版本、调用合同与构建绑定；如果那里已拥有可恢复的通用单元，
直接复用其生命周期。**

前一轮“首次 lowering 前额外保存只读 IR”的方案降为局部后备候选，尚未实施。
只有新基线仍缺少同一版本的可恢复通用表示时，才评估这种留存及其成本；不另建一套
与新身份机制并行的永久快照／缓存体系。

具体边界：

- 按新基线的实现版本及特化拥有源定义，不按每个调用点复制；单调用 kernel、额外计算、
  共享与嵌套 helper 使用同一规则。嵌套调用必须全部解析到对应源定义，不能只复制根 kernel。
- unified 的函数体、签名和捕获资源绑定必须对应本次构建选定的版本；恢复同一版本时
  保留 frozen 常量，新构建则可有意发布新版本。读源定义不能通过临时交换
  `Function::ir` 改变其他编译任务。
- 仅实现变化时保留 caller 的 produce 结果；后续 prepare 若曾内联旧实现，其执行缓存
  必须考虑实现版本变化，不能只用未变的接口缓存键复用旧机器码。具体版本选择与校验
  使用新基线的合同，不在 H-24 中预定哈希算法或归档身份编码。
- 定义退休时一并释放新增状态；设备编译仍使用其现有阶段缓存，避免每个新 caller 都
  重新降低完整 helper 闭包。归档格式及消费端内联机制不需要因这个缺口重写。

若最终采用额外 IR 留存候选，它不是零成本：每个首次进入设备 lowering 的实现特化会
增加一次复制，并留存一份源 IR。重复导出和已有热调用不需要反复捕获、复制，但这一点
仍须在实现中验证。
如果直到用户第一次导出 unified 才保存，此时可能已经发生 JIT lowering，无法修复现有
顺序问题；若提前为每个 JIT helper 生成 portable bitcode，则又把不必要的 LLVM 导出工作
加入普通首次编译。这两种方式都不能被描述成免费延迟保存。

待本地内容提交后固定新的同步基线，再决定实际修改。本轮未实现这个候选，不声称其
内存或性能成本已验证。实施前应测首次编译的额外复制成本、大量共享 helper 的峰值留存、
重复导出的变体／工作量和退休释放；验证入口包含现有顺序
用例、冻结配置、嵌套与共享依赖、数组副作用以及原 JIT 持续可用。重点是保住定义所有权，
不增加薄包装的语法特判，也不改变默认编译选项。
增量验收还必须分别统计 helper 编译、caller produce、重链接、Host 声明和消费端 prepare
的工作；体内修改应复用 caller，真实合同变化应正确重建，旧包和新包都保持各自选定版本
的结果。不能用重链接次数替代 caller 重编译次数，也不能由源码断言推断实际耗时收益。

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

最新源码对照另存 `/workspace/artifacts/aot-identity-baseline-review/`：包含固定 `700eb11`
的六份相关源文件、`revision.txt`、分类器探针和 `classifier-results.json`。复现：

```bash
python /workspace/artifacts/aot-identity-baseline-review/probe_change_classifier.py
```
