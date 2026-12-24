# -*- coding: utf-8 -*-

# -- stdlib --
from pathlib import Path
import os
import platform
from typing import Optional
import subprocess
import sys
import sysconfig

# -- third party --
# -- own --
from .escapes import escape_codes


# -- code --
def is_in_venv() -> bool:
    """
    Are we in a virtual environment?
    """
    return hasattr(sys, "real_prefix") or (hasattr(sys, "base_prefix") and sys.base_prefix != sys.prefix)


def get_cache_home() -> Path:
    """
    Get the cache home directory. All intermediate files should be stored here.
    """
    if platform.system() == "Windows":
        return Path(os.environ["LOCALAPPDATA"]) / "ti-build-cache"
    else:
        return Path.home() / ".cache" / "ti-build-cache"


def run(*args, env=None):
    args = list(map(str, args))
    if env is None:
        return subprocess.Popen(args).wait()
    else:
        e = os.environ.copy()
        e.update(env)
        return subprocess.Popen(args, env=e).wait()


def restart():
    """
    Restart the current process.
    """
    if platform.system() == "Windows":
        # GitHub Actions will treat the step as completed when doing os.execl in Windows,
        # since Windows does not have real execve, its behavior is emulated by spawning a new process and
        # terminating the current process. So we do not use os.execl in Windows.
        os._exit(run(sys.executable, "-S", *sys.argv))
    else:
        os.execl(sys.executable, sys.executable, "-S", *sys.argv)


def ensure_dependencies():
    # No package resolver, previous bootstrap directory or unverified installer.
    import atexit
    import tempfile
    import zipfile
    from .verified import PINS, verified

    if not sys.flags.no_site:
        restart()
    machine = platform.machine().lower()
    platform_tag = {
        ("Windows", "amd64"): "win_amd64",
        ("Darwin", "arm64"): "macosx_11_0_arm64",
        ("Darwin", "x86_64"): "macosx_10_9_x86_64",
        ("Linux", "x86_64"): "manylinux2010_x86_64",
        ("Linux", "aarch64"): "manylinux2014_aarch64",
    }.get((platform.system(), machine))
    if not platform_tag or sysconfig.get_config_var("Py_GIL_DISABLED"):
        raise RuntimeError("No reviewed bootstrap wheel for this Python platform")
    root = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    atexit.register(root.cleanup)
    for selector in ("mslex-", "abi3-" + platform_tag):
        url, = [url for url in PINS if selector in url and url.endswith(".whl")]
        with verified(url, get_cache_home() / "deps") as wheel, zipfile.ZipFile(wheel) as archive:
            archive.extractall(root.name)
    sys.path.insert(0, root.name)


def chdir_to_root():
    """
    Change working directory to the root of the repository
    """
    root = Path("/")
    p = Path(__file__).resolve()
    while p != root:
        if (p / "setup.py").exists():
            os.chdir(p)
            break
        p = p.parent


_Environ = os.environ.__class__

_CHANGED_ENV = {}


class _EnvironWrapper(_Environ):
    def __setitem__(self, name: str, value: str) -> None:
        orig = self.get(name, None)
        _Environ.__setitem__(self, name, value)
        new = self[name]
        self._print_diff(name, orig, new)

    def __delitem__(self, name: str) -> None:
        orig = self.get(name, None)
        _Environ.__delitem__(self, name)
        new = self.get(name, None)
        self._print_diff(name, orig, new)

    def pop(self, name: str, default: Optional[str] = None) -> Optional[str]:
        orig = self.get(name, None)
        value = _Environ.pop(self, name, default)
        new = self.get(name, None)
        self._print_diff(name, orig, new)
        return value

    def _print_diff(self, name, orig, new):
        G = escape_codes["bold_green"]
        R = escape_codes["bold_red"]
        N = escape_codes["reset"]

        if orig == new:
            return

        _CHANGED_ENV[name] = new

        p = lambda v: print(v, file=sys.stderr, flush=True)

        if orig == None:
            p(f"{G}:: ENV+ {name}={new}{N}")
        elif new == None:
            p(f"{R}:: ENV- {name}={orig}{N}")
        elif new.startswith(orig):
            l = len(orig)
            p(f"{G}:: ENV{N} {name}={new[:l]}{G}{new[l:]}{N}")
        elif new.endswith(orig):
            l = len(new) - len(orig)
            p(f"{G}:: ENV{N} {name}={G}{new[:l]}{N}{new[l:]}")
        else:
            p(f"{R}:: ENV- {name}={orig}{N}")
            p(f"{G}:: ENV+ {name}={new}{N}")

    def get_changed_envs(self):
        return dict(_CHANGED_ENV)


def monkey_patch_environ():
    """
    Monkey patch os.environ to print changes.
    """
    os.environ.__class__ = _EnvironWrapper


def detect_crippled_python():
    if platform.system() == "Windows" and "Microsoft\\WindowsApps" in sys.executable:
        print(
            ":: ERROR Using Python installed from Microsoft Store to run build.py is not supported. "
            "Please use Python from https://python.org/downloads/",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(1)


def early_init():
    """
    Do early initialization.
    This must be called before any other non-stdlib imports.
    """
    detect_crippled_python()
    ensure_dependencies()
    chdir_to_root()
    monkey_patch_environ()
