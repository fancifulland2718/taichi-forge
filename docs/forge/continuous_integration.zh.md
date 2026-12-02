# 持续集成与发行前验证

CI 的作用是让作者和评审者在合入前知道，这次改动是否破坏了其他代码已经依赖的行为。双方看到的是同一提交、同一环境下的结果。开发者在本地复现问题、验证修复；公共检查交给 CI 跑一次，评审时直接使用该次运行的结果。

Forge 的 PR 和发行资格由本仓库的源码、测试及发行产物判定。Forge 提供带版本和来源记录的 wheel。应用仓库自行决定何时取用、验证或升级，验证结果用于该应用的升级决策。

## 评审一个改动时看什么

| 改动 | 可以从哪项结果作判断 |
| --- | --- |
| 文档、发行约束、AOT 执行计划或值编码 | PR 自动运行 `contracts`，从 checkout 检查发行约束，并对实际的 AOT 编码、解码和布局执行断言。例如改了数组布局，先看带填充的 NumPy 视图是否仍按预期编码。 |
| 增量 AOT 构建 | PR 用源码检查换行符变化时 kernel 摘要覆盖的字节，以及已有 receiver 的模板特化何时还能复用。Linux CPU 候选还会修改两个公开模块中的一个，重新导出并运行：输入 7 经更新模块乘 3，再经另一模块加 1，结果须为 22。撤销改动后，导出目录逐文件与初次构建一致。 |
| C++ JSON 解析或 PrimitiveWorkspace 工作区管理 | 查看 Linux 和 Windows 的 `Host C++ tests`。两边都编译当前实现，能发现数值解析差异、工作区复用或并发行为回归。其他原生文件变化也可能触发该作业；它编译的范围见[主机测试目标](../../ci/host-tests/CMakeLists.txt)。 |
| 编译器、JIT 缓存、AOT 生产消费或 runtime/shim 绑定 | 评审时看下文的 Linux CPU 候选及受影响用例。例如改了模板特化，主机 C++ 作业即使全绿，也还要看安装本次 shim 后，两个特化输入是否分别得到了预期数值。改动涉及原生实现时用本次构建的 runtime。 |
| 准备发行 | 用完整平台和 Python 矩阵确认将交付的那组 wheel 可安装、可加载、能配对。单独验证 Windows shim 可选 `validation_platform=windows`。构建资格与正式上传分别操作。[发行流程](../design/pypi_release.md) |

[Forge CI](../../.github/workflows/testing.yml) 在 PR、`master` 和 `ci/**` 推送时自动运行；手动运行可强制执行两平台的主机测试。只改文档时主机作业可能显示 `skipped`，表示本次没有取得新的跨平台执行结果。标题检查只反馈 PR 命名。

看失败时先定位第一个失败步骤。测试给出错误数值，就用同一输入和后端复现；若失败在下载或来源校验，先修复产物链，数值结果仍待验证。修复后用包含修复的提交重新运行受影响的检查。

决定一个用例要不要放进每个 PR 时，看它能否用很低的成本发现常见改动带来的具体错误。例如解析器把浮点数读错，两平台的小测试就能指出问题。完整 wheel 安装和实际设备执行各自回答不同的问题，在涉及这些行为的改动或发行前运行更合适。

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

## GPU 验证

手动运行 [CUDA Toolkit reference](../../.github/workflows/test_cuda_toolkit_reference.yml) 可在 Linux 和 Windows 编译可选参考实现。需要验证设备行为时，在已有对应设备上运行原有后端测试，例如 `python tests/run_tests.py -a cuda`，按改动选测试文件，并记录设备、驱动和构建提交。托管 CPU 运行只提供 CPU 执行证据。
