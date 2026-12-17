# 安装 Taichi Forge

[English](install_release.en.md) · [文档入口](index.zh.md) · [升级说明](release_notes.zh.md#073)

<a id="candidate"></a>
<a id="published"></a>

## 正式版安装包 · 0.7.3

### 通过 PyPI 安装或升级

在应用使用的虚拟环境中升级前端，pip 会按精确版本依赖安装配套 Runtime。升级后重新启动正在运行的 Python 进程。

若环境中已有同版本的本地开发包，请在新环境安装，或对下方命令加上 `--force-reinstall`。可核对发布附件中的 `SHA256SUMS`。

```shell
python -m pip install --upgrade taichi-forge==0.7.3
```

### 从 GitHub 安装

在 [Forge 0.7.3 Release 的 Assets](https://github.com/fancifulland2718/taichi-forge/releases/tag/forge-v0.7.3) 下载两个 wheel，放进当前目录下的 `wheels/` 文件夹。

| 下载项 | 如何选择 |
| --- | --- |
| `taichi_forge-0.7.3-…` Python 前端 | 使用常规 64 位 CPython 3.10–3.14。按解释器选择 `cp310`、`cp311`、`cp312`、`cp313` 或 `cp314`，再匹配操作系统。 |
| `taichi_forge_runtime-0.7.3-py3-none-…` 原生 Runtime | 选择相同系统即可。Windows 选 `win_amd64`，Linux 选 `manylinux_2_35_x86_64`（glibc ≥ 2.35）。 |

#### 新环境

以下以 Python 3.10 为例。换解释器时，同时替换创建环境命令中的版本和前端文件名的两处 `cp310`。两个本地 wheel 一起交给 pip，其他 Python 依赖由 pip 获取。

**Windows x64 · PowerShell**
```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install ./wheels/taichi_forge-0.7.3-cp310-cp310-win_amd64.whl ./wheels/taichi_forge_runtime-0.7.3-py3-none-win_amd64.whl
```

**Linux x86_64 · Bash**
```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install ./wheels/taichi_forge-0.7.3-cp310-cp310-manylinux_2_35_x86_64.whl ./wheels/taichi_forge_runtime-0.7.3-py3-none-manylinux_2_35_x86_64.whl
```

### 验证正式版安装

新环境中将下面的 `python` 换成 `.\.venv\Scripts\python.exe`（Windows）或 `.venv/bin/python`（Linux）。第二条应输出 `0.7.3 0.7.3`。最后一条验证前端可加载 Runtime 并初始化 CPU。

```shell
python -m pip check
python -c "from importlib.metadata import version; print(version('taichi-forge'), version('taichi-forge-runtime'))"
python -c "import taichi_forge as ti; print(ti.geometry.curve.turning_vector); ti.init(arch=ti.cpu); ti.reset()"
```
