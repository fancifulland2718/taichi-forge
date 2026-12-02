# H-14：CPU Fortran 共享存储实现与验收

状态：用户已同意推进，限定**只影响 CPU**；当前分支
`codex/public-python-array-compat`，检查起点 `fa19a42`。
Python、launch 绑定和 CPU LLVM 寻址已接入；匹配源码的 CPU 原生执行验收通过。
补充修复 full 档 CPU 参数别名分析，覆盖后端 detached offload 的晚期优化。
已有同地址、shape、dtype 的副本共用作为未切换路径的行为继续保留。

## 实际复现

同一块内存同时作为标量 view 和向量／矩阵 view 传入 kernel：先经标量参数写 5，
再经复合元素参数加 2，结果必须是 7。使用正整数数据和串行语句，没有数值误差或竞态。

| 参数组合 | 当前分支 + 发行 build 2 | 上游 1.7.4 |
| --- | --- | --- |
| C 连续标量 flat view + C 连续向量数组 | 7 | 7 |
| 同布局 Fortran 标量二维 view + 向量数组 | 7（本分支已有修复） | 2 |
| Fortran 底层存储的连续 flat view + Fortran 向量数组 | 2 | 2 |
| Fortran 底层存储的连续 flat view + Fortran 矩阵数组 | 2 | 2 |

探针：`/workspace/scratch/probe_external_component_aliases.py`；输出：
`external-component-aliases-{forge,upstream}.log`。既有不同 shape／列切片的标量反例
仍见 `probe_external_overlap.py`。

## 为什么仅解除 owner 限制不够

普通提交和 Graph scope 已有 external lease 与访问 epoch；需要沿这些路径核查所有权，
不能根据拒绝文案断言它们不存在。但还有独立的布局问题：

- `TypeFactory::get_ndarray_struct_type()` 只存外层索引步长。
- LLVM 和 SPIR-V 的 affine 地址计算仍用紧凑行主序计算元素内部偏移。
- `FuseMatrixPtr` 将矩阵分量下标压成一维，同时丢弃原矩阵 shape；直接解释为
  Fortran 分量下标会产生错误位置。
- Python 自动适配跳过 CPU；托管 DLPack 入口还要求 compact AOS。

例如 `(4, 2, 3)` 的 Fortran `int32` 数组，实际字节步长为 `(4, 16, 32)`。
当前 affine 契约只能提供外层的 4；矩阵分量仍按 `(12, 4)` 寻址。
只让标量参数直接绑定，而向量参数继续转换，会破坏上表第二行已有的正确行为。

## 已实现范围：有界的 Fortran 连续模式

本阶段修复已经公开接受的 C／Fortran 连续 NumPy 输入，支持 scalar/vector/matrix
之间及不同 shape 的真实共享。继续使用 CPU 同步外部数组绑定的调用期所有权，
不为 NumPy 新建长期资源登记机制，不实现任意 strided／负步长／broadcast 视图。

Fortran 连续布局的分量步长可由外层 shape 和已知元素 shape 推导，不必新增任意
分量步长数组。实现扩展现有布局模式的含义，让地址形成识别 Fortran 连续模式：

1. 绑定实际指针与外层步长，C/F 混合别名指向同一物理存储。
2. 保留矩阵分量坐标／shape，在现有 scalarization 和地址形成中计算 Fortran 分量偏移。
3. 将物理布局加入已有 specialization 身份，保证缓存不能混用两种寻址规则。
   复用现有缓存版本失效机制；默认编译选项不变。
4. 核对 real_func 的描述符传递和 ArgPack 路径；同步修改所有会读取新模式的入口。
   先验证 CPU，不将其外推为 GPU 或已有 AOT 包已支持。

这会触及数组 launch 模式的含义、矩阵指针降低及 CPU 代码生成，超过单纯 Python 绑定修补。
实现限定在 CPU 入口；CUDA／Vulkan 的布局解释、绑定路径和默认编译选项保持原样。
CPU 使用既有布局槽的值 2 表示 Fortran 模式；字段数量和默认编译选项不变。
矩阵分量保留逻辑坐标，组件步长由完整 Fortran shape 推导。
布局修复使用 CPU schema 107；后续 CPU real_func 效果传播升为 108。CUDA／Vulkan 仍为 106。
若该模式不能在现有机制中清楚表达，应先报告实际阻碍，不继续叠加特殊转换规则。

两个既有路径仍保留暂存：显式同时关闭 `real_matrix_scalarize` 和
`force_scalarize_matrix` 的调用，以及包含尚未能证明只读的只读 Fortran 参数的调用。
后一种情况整次调用的 Fortran 参数都沿用共享暂存，避免把可写别名改为直连后分裂存储。
它们不在“不同布局共享已恢复”的范围内；这不是新增拒绝规则。

## 验收

- 上表四种组合、不同 shape 和列切片均得到 7；改变输入后重复执行仍正确。
- 覆盖非首个元素、动态矩阵分量索引及整向量／矩阵读写，避免只验证偏移 0。
- 保留已通过的只读输入、同布局别名、ArgPack 和原数组生命周期行为。
- 配套原生执行验证必须证明共享修改真实可见；局部 IR／binding 测试不能替代它。
- 仓库公开的 LLVM 20.1.7 预编译 SDK 已验证 SHA256，CPU Python 原生产物及
  本分支 runtime bitcode 已构建并执行；没有编译 LLVM 或启用 GPU 后端。
- 相关公共回归 240 通过、14 跳过；full 定向回归 15 通过；新增局部原生测试 8 通过。
  full 档跨进程缓存冷／热各 7 个用例通过；上述测试有重叠，不累加。
- 环境、局部 CMake overlay 和未修改的共享构建问题见
  [验证记录](python_array_validation.md)；没有将局部 IR 检查当作端到端执行证据。

后续 H-06 已补齐可追溯的非递归 CPU real_func 效果传播。这些调用的只读参数不再进入
未知效果暂存路径；递归、ti.ref 和 AD 等仍有边界，见[问题清单](python_api_issue_inventory.md)。
