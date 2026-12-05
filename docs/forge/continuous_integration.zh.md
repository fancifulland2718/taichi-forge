# 持续集成与发行前验证

CI 的作用是让作者和评审者在合入前知道，这次改动是否破坏了其他代码已经依赖的行为。双方看到的是同一提交、同一环境下的结果。开发者在本地复现问题、验证修复；公共检查交给 CI 跑一次，评审时直接使用该次运行的结果。

Forge 的 PR 和发行资格由本仓库的源码、测试及发行产物判定。Forge 提供带版本和来源记录的 wheel。应用仓库自行决定何时取用、验证或升级，验证结果用于该应用的升级决策。

## 评审一个改动时看什么

- **当前源码是否仍能正确处理同一份输入？** PR、`master` 和 `ci/**` 推送都会运行 `contracts`。它直接从 checkout 检查发行约束、AOT 执行计划、值编码和增量构建输入。例如带填充的 NumPy 视图应编码出预期值，换行变化后 kernel 摘要应覆盖正确的源码字节。[Forge CI](../../.github/workflows/testing.yml)
- **Linux 和 Windows 编译出的行为是否一致？** 两个平台从当前源码编译同一组小型 C++ 测试，分别断言 JSON 数值解析、工作区复用和并发行为。该 CMake 目标独立于仓库的 Python，只改 Python 或 Markdown 时可省去两次编译。其他文件变动和无法判断差异时均运行，手动运行也会覆盖两个平台。[主机测试目标](../../ci/host-tests/CMakeLists.txt)
- **用户装上这组 wheel 后能否得到正确结果？** 下文的 Linux CPU 候选用安装后的 runtime 和 shim 验证模板特化、缓存及 AOT 生产消费。例如用相同缓存重新导出修改过的模块后，消费者输入 7，应得到 `7 × 3 + 1 = 22`。撤销改动后，导出文件应与初次构建一致。准备发行时用完整平台和 Python 矩阵验证实际交付的 wheel。单独验证 Windows shim 可选 `validation_platform=windows`。[发行流程](../design/pypi_release.md)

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
