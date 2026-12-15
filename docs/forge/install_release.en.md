# Install Taichi Forge

[中文](install_release.zh.md) · [Documentation](index.en.md) · [Published wheels](#published)

<a id="candidate"></a>

## 0.7.3 candidate from local wheels

Use the matching frontend and Runtime from one candidate build or [build them from source](build_wheels.en.md). Check the build manifest and checksums. Early builds can share the version number but lack the curve API.

Put just the two wheels for your interpreter and platform in `wheels/`. In a fresh environment, run the command for your shell. Pip can fetch the remaining dependencies.

```powershell
python -m pip install (Get-ChildItem -File ./wheels/*.whl).FullName
```

```bash
python -m pip install ./wheels/*.whl
```

Restart Python after replacing a build. Verify both packages and the new curve entry point.

```shell
python -m pip check
python -c "from importlib.metadata import version; print(version('taichi-forge'), version('taichi-forge-runtime'))"
python -c "import taichi_forge as ti; print(ti.__file__); print(ti.geometry.curve.turning_vector); ti.init(arch=ti.cpu); ti.reset()"
```

Expect `0.7.3 0.7.3`. Review the [AOT upgrade notes](release_notes.en.md#073) before reusing exported modules.

<a id="published"></a>

## Published wheels · 0.7.2

Download two wheels from the [Forge 0.7.2 release assets](https://github.com/fancifulland2718/taichi-forge/releases/tag/forge-v0.7.2) into a folder named `wheels/` in your current directory.

| Download | How to choose |
| --- | --- |
| `taichi_forge-0.7.2-…` Python frontend | Use standard 64-bit CPython 3.10–3.14. Match both the interpreter tag (`cp310` through `cp314`) and the operating system. |
| `taichi_forge_runtime-0.7.2-py3-none-…` native Runtime | Match the operating system. Choose `win_amd64` for Windows or `manylinux_2_35_x86_64` for Linux (glibc ≥ 2.35). |

### New environment

The commands use Python 3.10. For another supported interpreter, change the venv command and both occurrences of `cp310` in the frontend filename. Pass both local wheels to pip in the same command. Pip fetches the other Python dependencies.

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

### Upgrade from PyPI

In the application's environment, upgrade the frontend. Its exact dependency installs the matching Runtime. Restart any running Python processes after upgrading.

```shell
python -m pip install --upgrade taichi-forge==0.7.2
```

### Verify the published installation

For a new environment, use `.\.venv\Scripts\python.exe` (Windows) or `.venv/bin/python` (Linux) in place of `python` below. The second command should print `0.7.2 0.7.2`. The last command loads the native Runtime and initializes the CPU backend.

```shell
python -m pip check
python -c "from importlib.metadata import version; print(version('taichi-forge'), version('taichi-forge-runtime'))"
python -c "import taichi_forge as ti; ti.init(arch=ti.cpu); ti.reset()"
```
