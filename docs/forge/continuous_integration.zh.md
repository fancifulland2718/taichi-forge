# 持续集成与发行前验证

| 需要回答的问题 | 入口与范围 |
| --- | --- |
| 当前提交是否破坏源码合同？ | PR、`master` 或 `ci/**` 推送自动运行 Forge CI。Linux 检查 Python 语法、发行合同，以及源码中的 AOT 执行计划和数值布局。 |
| Linux 与 Windows 能否运行基础原生用例？ | 原生代码、C++ 测试、子模块或该 CI 的构建入口变化时，两平台从 checkout 编译并运行现有 JSON 和 PrimitiveWorkspace 测试。只取固定的 GoogleTest 子模块，无需 LLVM。手动运行 Forge CI 可强制执行两平台。 |
| 这次改动做出的 wheel 能否运行实际计算？ | 手动选择下述 Linux CPU 流程，以一个 CPython 3.12 shim 检查 ELF、安装及加载顺序、两档 NumPy、模板特化、编译缓存和独立进程 AOT 生产消费。 |
| 是否具备发行资格？ | 用现有两个 wheel 工作流覆盖全部发行平台和 Python 版本并校验完整产物集。Windows 定向 shim 验证可选 `validation_platform=windows`。发行所需版本、产物重用和 Trusted Publisher 配置见[发行流程](../design/pypi_release.md)。 |

## Linux CPU 候选

在有 Actions 写权限的 Forge 分支上运行。若已有成功的 Linux runtime 产物，可直接从第二条命令开始。保留两次运行的链接，第一步完成后将其数字 ID 填入第二步。

```bash
gh workflow run publish_runtime_pypi.yml --ref "$BRANCH" \
  -f platform=linux -f publish=false -f reuse=false
gh workflow run publish_pypi.yml --ref "$BRANCH" \
  -f validation_platform=linux-cpu -f runtime_source=artifact \
  -f runtime_run_id="$RUNTIME_RUN_ID" -f publish=false -f reuse=false
```

原生代码、绑定、工具链、构建输入或 runtime 包内容变化时需要新 runtime。纯前端 Python、所列测试或文档变化可复用；具体路径由 [ci_candidate.py](../../scripts/ci_candidate.py) 检查。CI 核对官方工作流、成功的 Linux 构建作业、产物记录和 Git 差异，从当前 checkout 构建 shim，再分别核对实际载入的 runtime、shim 提交。下载失败或来源不符会使作业失败。发布方的五组 Python/NumPy 约束共用[同一份矩阵](../../packaging/constraints/shim-matrix.json)。

`wheel-linux-py3.12` 产物包含该次运行的 shim、两档 NumPy 检查结果，以及 CPU 候选的 `cpu-tests.xml`。出现跳过的 CPU 用例或缺少 AOT 消费用例时，该资格作业失败。

每次运行使用新 runner。冷编译使用已有 SHA256 校验的 LLVM 工具链；普通 PR 不上传或恢复跨运行的原生对象、JIT 或 AOT 缓存。缓存测试在作业内从空目录开始，再检查二次编译的结果与文件。分支保护可要求始终运行的 `contracts`；需要原生资格时另行核对 CPU 候选结果。

## GPU 与下游

手动运行 [CUDA Toolkit reference](../../.github/workflows/test_cuda_toolkit_reference.yml) 可在 Linux 和 Windows 编译可选参考实现。需要验证设备行为时，在已有对应设备上运行原有后端测试，例如 `python tests/run_tests.py -a cuda`，按改动选测试文件，并记录设备、驱动和构建提交。托管 CPU 运行只提供 CPU 执行证据。

下游可主动读取公开的构建 run ID、提交与 wheel 产物，在自身仓库执行应用用例。私有源码、资产和相应访问权限由消费方管理。
