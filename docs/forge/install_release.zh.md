# 安装 Taichi Forge

[English](install_release.en.md) · [文档入口](index.zh.md) · [正式版安装包](#published)

<a id="candidate"></a>

## 从本地 wheel 安装 0.7.3 候选版

使用同一批候选包中的前端和 Runtime，或[从源码构建](build_wheels.zh.md)。请核对构建清单和校验和。早期开发包可能具有相同版本号，却缺少曲线接口。

在 `wheels/` 中只放适合当前解释器与平台的两个 wheel。在新环境中按所用终端选择下方一条命令，其他依赖由 pip 获取。

```powershell
python -m pip install (Get-ChildItem -File ./wheels/*.whl).FullName
```

```bash
python -m pip install ./wheels/*.whl
```

更换构建后重启 Python，检查两个包的版本和新增曲线入口。

```shell
python -m pip check
python -c "from importlib.metadata import version; print(version('taichi-forge'), version('taichi-forge-runtime'))"
python -c "import taichi_forge as ti; print(ti.__file__); print(ti.geometry.curve.turning_vector); ti.init(arch=ti.cpu); ti.reset()"
```

预期版本为 `0.7.3 0.7.3`。复用已导出模块前请阅读 [AOT 升级说明](release_notes.zh.md#073)。

<a id="published"></a>

## 正式版安装包 · 0.7.2

在 [Forge 0.7.2 Release 的 Assets](https://github.com/fancifulland2718/taichi-forge/releases/tag/forge-v0.7.2) 下载两个 wheel，放进当前目录下的 `wheels/` 文件夹。

| 下载项 | 如何选择 |
| --- | --- |
| `taichi_forge-0.7.2-…` Python 前端 | 使用常规 64 位 CPython 3.10–3.14。按解释器选择 `cp310`、`cp311`、`cp312`、`cp313` 或 `cp314`，再匹配操作系统。 |
| `taichi_forge_runtime-0.7.2-py3-none-…` 原生 Runtime | 选择相同系统即可。Windows 选 `win_amd64`，Linux 选 `manylinux_2_35_x86_64`（glibc ≥ 2.35）。 |

### 新环境

以下以 Python 3.10 为例。换解释器时，同时替换创建环境命令中的版本和前端文件名的两处 `cp310`。两个本地 wheel 一起交给 pip，其他 Python 依赖由 pip 获取。

**Windows x64 · PowerShell**
```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install ./wheels/taichi_forge-0.7.2-cp310-cp310-win_amd64.whl ./wheels/taichi_forge_runtime-0.7.2-py3-none-win_amd64.whl
```

**Linux x86_64 · Bash**
```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install ./wheels/taichi_forge-0.7.2-cp310-cp310-manylinux_2_35_x86_64.whl ./wheels/taichi_forge_runtime-0.7.2-py3-none-manylinux_2_35_x86_64.whl
```

### 通过 PyPI 升级

在应用使用的虚拟环境中升级前端，pip 会按精确版本依赖安装配套 Runtime。升级后重新启动正在运行的 Python 进程。

```shell
python -m pip install --upgrade taichi-forge==0.7.2
```

### 验证正式版安装

新环境中将下面的 `python` 换成 `.\.venv\Scripts\python.exe`（Windows）或 `.venv/bin/python`（Linux）。第二条应输出 `0.7.2 0.7.2`。最后一条验证前端可加载 Runtime 并初始化 CPU。

```shell
python -m pip check
python -c "from importlib.metadata import version; print(version('taichi-forge'), version('taichi-forge-runtime'))"
python -c "import taichi_forge as ti; ti.init(arch=ti.cpu); ti.reset()"
```
