"""Pins from release .sha256 files, LunarG sdk/files.json and PyPI version JSON."""
import hashlib
import json
import os
import platform
import shutil
import ssl
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, build_opener

PINS = json.loads(Path(__file__).with_name("dependencies.json").read_text())


def require_https(url):
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username is not None:
        raise ValueError("HTTPS dependency required")


class SecureRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        require_https(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(url):
    opener = build_opener(SecureRedirect(), HTTPSHandler(context=ssl.create_default_context()))
    return opener.open(url, timeout=90)


def _publisher(path):
    if platform.system() != "Windows":
        raise RuntimeError("Windows publisher verification unavailable")
    powershell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    subprocess.run([
        str(powershell), "-NoProfile", "-NonInteractive", "-Command",
        r'Import-Module "$PSHOME\Modules\Microsoft.PowerShell.Security\Microsoft.PowerShell.Security.psd1" -ErrorAction Stop; '
        "$s = Microsoft.PowerShell.Security\\Get-AuthenticodeSignature -ErrorAction Stop -LiteralPath $env:TI_SIGNED_INSTALLER; "
        "if ($s.Status -ne 'Valid' -or "
        "$s.SignerCertificate.GetNameInfo('SimpleName', $false) -cne 'LunarG, Inc.') {exit 1}",
    ], check=True, env=dict(os.environ, TI_SIGNED_INSTALLER=str(path.resolve())))


@contextmanager
def verified(url, cache):
    """Consume an isolated verified copy even when reusing the download cache."""
    require_https(url)
    if url not in PINS:
        raise ValueError("Dependency has no reviewed SHA-256 pin: " + url)
    expected = PINS[url]
    cache.mkdir(parents=True, exist_ok=True)
    cached = cache / expected
    name = Path(urlsplit(url).path).name
    with tempfile.TemporaryDirectory(dir=cache) as directory:
        snapshot = Path(directory) / name
        hit = cached.is_file()
        digest = hashlib.sha256()
        with (cached.open("rb") if hit else _open(url)) as source, snapshot.open("xb") as dest:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
                dest.write(block)
        if digest.hexdigest() != expected:
            raise ValueError("SHA-256 mismatch for " + name)
        if name.endswith(".exe"):
            if urlsplit(url).hostname == "sdk.lunarg.com":
                _publisher(snapshot)
            elif not url.startswith("https://github.com/conda-forge/miniforge/releases/"):
                raise ValueError("No publisher policy for " + name)
        if not hit:
            # Atomic publication after all checks. Keep the private path for consumption.
            staged = Path(directory) / "publish"
            shutil.copyfile(snapshot, staged)
            staged.replace(cached)
        yield snapshot
