# Taichi Forge 文档

[English](index.en.md)

[0.7.3 简明参考](reference.zh.md)介绍安装配套、JIT、Graph 和 AOT 的选择、性能设置与升级注意事项。

## 版本与安装

**Taichi Forge 0.7.3**　可试用[离散曲线](geometry_integration.md#discrete-curves)、[曲面局部几何](geometry_integration.md#local-geometry)、[块预条件](physics_sparse_solver_selection.zh.md)和[执行诊断](execution_diagnostics.zh.md)。
[安装 0.7.3](install_release.zh.md#published) · [版本变化与 AOT 配套](release_notes.zh.md#073)

**正式版**　使用下方命令从 PyPI 安装，或选择 [GitHub 发行包](install_release.zh.md#published)。历史版本见[发布说明](release_notes.zh.md)和[修复记录](pending_fixes.zh.md)。

```bash
python -m pip install --upgrade taichi-forge==0.7.3
python -c "import taichi_forge as ti; print(ti.__version__); print(ti.__file__)"
```

导入名称是 `taichi_forge`，不是 `taichi`。pip 会安装兼容的 native runtime 依赖，
runtime 与 Python shim 不需要 Git commit 相同。普通 CUDA 运行需要驱动，不需要本机 CUDA Toolkit；
vendor 库及 Vulkan shader 编译 addon 另有显式依赖。
标准 Windows 和 Linux wheel 包含基础 `ti.amdgpu` 支持。HIP、驱动和 linker
仍需用户安装，使用其他后端不要求安装 HIP。
参见[外部 provider](external_hardware_providers.zh.md)、
[Linux 环境](linux_revalidation.zh.md)和[源码构建](build_wheels.zh.md)。

发行附件、完整源码和维护者步骤：[标准发布流程](../design/pypi_release.md)。

提交代码、验证候选 wheel 和选择 GPU 检查见[持续集成](continuous_integration.zh.md)。

### Beta 阶段的接口标识

`experimental` 用于已发布、仍有约定功能尚未实现的接口。实现完成后，即使验证还在进行，
也按常规名称提供，并单独说明已经验证的后端、数据类型、执行方式和已知限制。
使用前请核对[通用算法](native_algorithms.zh.md)和[求解计划](linear_operator.zh.md)的支持范围。
为兼容旧代码保留的名称不代表当前实现的成熟度。

## 按任务选择入口

| 任务 | 文档 |
| --- | --- |
| 计算曲线与曲面微分，查询网格 | [几何接口指南](geometry_integration.md)、[迁移与使用边界](geometry_experimental.zh.md) |
| 共享四面体拓扑并查询边界最近点 | [固定拓扑几何查询](geometry.zh.md) |
| 执行 kernel 并复用 Graph | [快速开始](quickstart.zh.md) |
| 理解分支变量合并规则 | [语言语义](language_semantics.zh.md) |
| 迁移 Python ndarray 注解与 NumPy 输入 | [数组兼容性](python_array_migration.zh.md) |
| 查看公开 Python API 问题与逐项修复状态 | [问题清单](python_api_issue_inventory.md) |
| 在 kernel 内求解局部方阵 | [局部矩阵求解](local_matrix_solve.zh.md) |
| 脱离 Python 部署 AOT | [独立 C/C++ SDK](aot_sdk.zh.md) |
| 导出 Python 数值模块并在 x64、CUDA 或 Vulkan 上调用 | [开发版按定义导出与调用示例](package_aot.zh.md#从一个数值模块到实际调用) |
| CUDA/Vulkan compute 多域调度及两后端关联 | [执行域](cuda_execution_domains.zh.md)、[实验 CiG 初始化与限制](cuda_vulkan_cig.zh.md)、[Vulkan 外部缓冲](vulkan_external_buffers.zh.md) |
| 等待任意 JIT/AOT 提交完成 | [完成集合、超时与取消](completion_wait_sets.zh.md) |
| 选择应用 AOT 格式和包结构 | [部署配置](aot_deployment_profiles.zh.md) |
| 选择基础 AMD GPU 后端 | [ROCm/HIP 配置与限制](rocm_backend.zh.md) |
| 查找公共符号与输入限制 | [API 参考](forge_api_reference.zh.md) |
| 选择初始化与编译配置 | [配置项](forge_options.zh.md)、[编译缓存](cache_compile.zh.md)、[取舍](compilation_tradeoffs.zh.md) |
| 迁移 Taichi Graph | [迁移指南](graph_migration_guide.zh.md)、[Dense Field Graph](dense_field_graph.zh.md) |
| 绑定、提交、等待、关闭与诊断 Graph | [Graph 执行](graph_runtime_optimization.zh.md) |
| 跟踪主机提交、测量设备任务或分享故障报告 | [执行诊断与计时](execution_diagnostics.zh.md) |
| 搜索、报告、恢复完整 recipe | [Recipe 接入](graph_recipe_integration.zh.md) |
| sort、scan、reduce 与保留 primitive plan | [Native algorithms](native_algorithms.zh.md)、[sort](sort_api.zh.md) |
| 无 staging 地使用 field/view | [存储 view](storage_views.zh.md)、[互通](zero_copy_interop.zh.md) |
| 选择稀疏存储 | [布局选择](sparse_layout_selection.zh.md)、[Vulkan sparse](sparse_snode_on_vulkan.zh.md)、[hash](hash_snode.zh.md) |
| 求解线性系统 | [Operator/SolvePlan](linear_operator.zh.md)、[稀疏 API](sparse_runtime_and_linear_algebra.zh.md)、[求解器选择](physics_sparse_solver_selection.zh.md) |
| 使用可选 GPU 库、ray、texture、graphics | [硬件/provider](external_hardware_providers.zh.md)、[API 参考](forge_api_reference.zh.md) |
| 呈现图像 | [DisplayFrame](display_frame.zh.md) |
| 使用原生光栅／射线程序与 Graph 消费者 | [Native programs](native_ray_programs.zh.md) |
| 使用 StructNdarray | [StructNdarray API](struct_ndarray_api.zh.md) |

## 人类与 agent 的阅读约定

- capability 查询、显式执行、Graph recording、recipe 搜索是不同支持层级。
  应核对操作的 backend、dtype、layout 和生命周期，不能仅凭模块可导入就认定支持。
- 使用公共符号与示例。下划线模块、实现类和私有环境开关不是应用接入 API。
- 固定布局与绑定在重复执行前准备。只有合同允许时才能原位更新数据；结构变化需重新准备。
- CPU 消费结果或不安全地复用资源前应等待完成。`close()`、`ti.reset()` 会使保留执行对象失效，
  之后重建对象，不要拿旧 handle 重试。
- 搜索指标由调用者定义。测量完整有效操作，保留失败与内存代价，区分准备和稳态执行；
  正确且被选中的 recipe 并不保证在所有场景加速。
- 搜索使用[维护版 CompileIQ fork](https://github.com/fancifulland2718/CompileIQ)，
  评价完整 recipe，不搜索单个 CUDA kernel 裸参数。
- 反馈问题时提供包/后端版本、公共调用、资源 shape 和最小复现，不要提交私有数据。

[语言教程](../lang/articles/about/overview.md)说明继承的 Taichi 编程模型；
[贡献者文档](../lang/articles/contribution/contributor_guide.md)面向源码开发，不是应用 API 合同。
