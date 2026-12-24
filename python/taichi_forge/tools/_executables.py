"""Resolve installed helper programs independently of PATH and PATHEXT."""
from functools import lru_cache
import os
from pathlib import Path


def _roots():
    if os.name != "nt":
        return tuple(map(Path, ("/usr/bin", "/usr/local/bin", "/opt/homebrew/bin", "/bin")))

    import ctypes

    buf = ctypes.create_unicode_buffer(32768)
    roots = []
    if 0 < ctypes.windll.kernel32.GetSystemDirectoryW(buf, len(buf)) < len(buf):
        roots.append(Path(buf.value))
    # CSIDL_PROGRAM_FILES. Do not accept a replacement from the environment.
    if ctypes.windll.shell32.SHGetFolderPathW(None, 38, None, 0, buf) == 0:
        programs = Path(buf.value)
        roots.extend((programs / "ffmpeg/bin", programs / "NVIDIA Corporation/NVSMI",
                      programs / "glew/bin/Release/x64"))
        roots.extend(sorted(programs.glob("VulkanSDK/*/Bin"), reverse=True))
    return roots


@lru_cache(maxsize=None)
def _installed(name):
    if name not in {"ffmpeg", "glewinfo", "nvidia-smi", "lsb_release", "spirv-val"}:
        raise ValueError("Unknown external program")
    filename = name + (".exe" if os.name == "nt" else "")
    for root in _roots():
        if not root.is_absolute():
            continue
        path = (root / filename).resolve()
        if path.parent != root or not path.is_file() or not os.access(path, os.X_OK):
            continue
        if os.name != "nt" and any(p.stat().st_uid != 0 or p.stat().st_mode & 0o022
                                  for p in (path, *path.parents)):
            continue
        return path
    raise FileNotFoundError(f"Install {name} in a trusted system program directory")


def executable(name):
    path = _installed(name)
    if path.parent == Path.cwd().resolve():
        raise FileNotFoundError(f"Refusing {name} in the working directory")
    return str(path)
