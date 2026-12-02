# Python ndarray 兼容性修复：验证与交接

日期：2026-12-02。用户迁移说明：[中文](python_array_migration.zh.md) / [English](python_array_migration.en.md)。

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
也不代表 CUDA/Vulkan、PyTorch/Paddle 或 GPU 性能已经实测。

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

新增文件 `tests/python/test_ndarray_annotation_compat.py` 共 11 项：
固定起点 **9 失败、2 通过**；修复后 **11 通过**。同时测试成功调用之后换入错误参数，
确认已有编译缓存不会绕过约束。迁移文档中的中英文示例代码相同，已独立执行通过。

在具有匹配原生构建的源码环境中，从仓库根目录运行：

```bash
PYTHONPATH=python TI_WANTED_ARCHS=cpu TI_OFFLINE_CACHE=0 \
  python -m pytest tests/python/test_ndarray_annotation_compat.py -q

PYTHONPATH=python TI_WANTED_ARCHS=cpu TI_OFFLINE_CACHE=0 \
  python -m pytest tests/python/test_numpy.py tests/python/test_numpy_io.py \
  tests/python/test_ndarray.py tests/python/test_ndarray_argument_snapshot.py \
  tests/python/test_external_storage_interop.py -q --tb=short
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
后续应在配套的原生构建中复核这三项执行/填充测试，并更新旧错误文本断言；
本任务没有修改原生执行接口、生命周期或编译选项来适配旧 shim。

源码语法检查、新回归文件的 Black 25.1.0（120 列）检查及 `git diff --check` 通过。
原始探针、修复前后输出、相关测试及 baseline 失败日志保存在本次 Cloud 的
`/workspace/scratch/ndarray-*.log`，并随交接提供压缩包。
