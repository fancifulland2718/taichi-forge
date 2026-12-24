# -*- coding: utf-8 -*-

# -- stdlib --
import shutil
import zipfile
from pathlib import Path

# -- own --
from .misc import get_cache_home
from .tinysh import bash, sh, sudo, tar
from .verified import PINS, verified


# -- code --
def unzip(filename, extract_dir, strip=0):
    """
    Unpack zip `filename` to `extract_dir`, optionally stripping `strip` components.
    """
    if not zipfile.is_zipfile(filename):
        raise Exception(f"{filename} is not a zip file")

    extract_dir = Path(extract_dir)

    ar = zipfile.ZipFile(filename)
    try:
        for info in ar.infolist():
            name = info.filename

            # don't extract absolute paths or ones with .. in them
            if name.startswith("/") or ".." in name:
                continue

            target = extract_dir.joinpath(*name.split("/")[strip:]).resolve()
            if not target:
                continue

            target.parent.mkdir(parents=True, exist_ok=True)
            if not name.endswith("/"):
                # file
                data = ar.read(info.filename)
                f = open(target, "wb")
                try:
                    f.write(data)
                finally:
                    f.close()
                    del data
    finally:
        ar.close()


def download_dep(url, outdir, *, strip=0, force=False, args=None, plain=False, elevate=False):
    outdir = Path(outdir)
    with verified(url, get_cache_home() / "deps") as snapshot:
        marker = outdir / ".ti-verified"
        if not force and marker.is_file() and marker.read_text() == PINS[url]:
            return
        if outdir.exists():
            if not force and any(outdir.iterdir()):
                raise RuntimeError(f"Existing installation is unverified. Use an empty directory: {outdir}")
            shutil.rmtree(outdir)
        _install(snapshot, outdir, strip, args, plain, elevate)
        if outdir.is_dir():
            marker.write_text(PINS[url])


def _install(local_cached, outdir, strip, args, plain, elevate):
    name = local_cached.name
    if name.endswith(".zip"):
        outdir.mkdir(parents=True, exist_ok=True)
        unzip(local_cached, outdir, strip=strip)
    elif name.endswith(".tar.gz") or name.endswith(".tgz"):
        outdir.mkdir(parents=True, exist_ok=True)
        tar("-xzf", local_cached, "-C", outdir, f"--strip-components={strip}")
    elif name.endswith(".tar.xz") or name.endswith(".txz"):
        outdir.mkdir(parents=True, exist_ok=True)
        tar("-xJf", local_cached, "-C", outdir, f"--strip-components={strip}")
    elif name.endswith(".sh"):
        bash(local_cached, *args)
    elif "." not in name and args is not None:
        local_cached.chmod(0o755)
        sh.bake(local_cached)(*args)
    elif name.endswith(".exe") and args is not None:
        local_cached.chmod(0o755)
        cmd = sh.bake(local_cached)
        if elevate:
            with sudo():
                cmd(*args)
        else:
            cmd(*args)
    elif plain:
        outdir.mkdir(parents=True, exist_ok=True)
        shutil.copy(local_cached, outdir / name)
    else:
        raise RuntimeError(f"Unknown file type: {name}")
