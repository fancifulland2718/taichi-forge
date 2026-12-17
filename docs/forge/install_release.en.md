# Install Taichi Forge

[中文](install_release.zh.md) · [Documentation](index.en.md) · [Upgrade notes](release_notes.en.md#073)

<a id="candidate"></a>
<a id="published"></a>

## Published wheels · 0.7.3

### Install or upgrade from PyPI

In the application's environment, upgrade the frontend. Its exact dependency installs the matching Runtime. Restart any running Python processes after upgrading.

If a local development build has the same version number, install in a fresh environment or add `--force-reinstall` to the command below. Check the files against `SHA256SUMS` in the release assets.

```shell
python -m pip install --upgrade taichi-forge==0.7.3
```

### Install from GitHub

Download two wheels from the [Forge 0.7.3 release assets](https://github.com/fancifulland2718/taichi-forge/releases/tag/forge-v0.7.3) into a folder named `wheels/` in your current directory.

| Download | How to choose |
| --- | --- |
| `taichi_forge-0.7.3-…` Python frontend | Use standard 64-bit CPython 3.10–3.14. Match both the interpreter tag (`cp310` through `cp314`) and the operating system. |
| `taichi_forge_runtime-0.7.3-py3-none-…` native Runtime | Match the operating system. Choose `win_amd64` for Windows or `manylinux_2_35_x86_64` for Linux (glibc ≥ 2.35). |

#### New environment

The commands use Python 3.10. For another supported interpreter, change the venv command and both occurrences of `cp310` in the frontend filename. Pass both local wheels to pip in the same command. Pip fetches the other Python dependencies.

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

### Verify the published installation

For a new environment, use `.\.venv\Scripts\python.exe` (Windows) or `.venv/bin/python` (Linux) in place of `python` below. The second command should print `0.7.3 0.7.3`. The last command loads the native Runtime and initializes the CPU backend.

```shell
python -m pip check
python -c "from importlib.metadata import version; print(version('taichi-forge'), version('taichi-forge-runtime'))"
python -c "import taichi_forge as ti; print(ti.geometry.curve.turning_vector); ti.init(arch=ti.cpu); ti.reset()"
```
