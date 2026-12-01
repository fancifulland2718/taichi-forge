"""Reuse a verified public Host wheel built from a private staged recipe."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

from ._digests import file_digest
from ._frozen import _encoded, _entries, _install_cache_file


def _inputs(spec, toolchain):
    from taichi_forge.tools import _host_build, _host_wheel

    recipe = spec.parent
    declaration = _host_wheel._load(spec)
    if declaration.get("version") != 2:
        return None
    root, sources, _, _ = _host_build.read_spec(_host_wheel._inside(recipe, declaration["host_sources"]))
    if root.is_relative_to(recipe):
        return None  # Only hash a staged recipe, not an entire application checkout.
    files = {name: file_digest(path) for name, path in _entries(recipe) if path}
    modules = {name: file_digest(_host_wheel._inside(root, item["relative"])) for name, item in sources.items()}
    return hashlib.sha256(_encoded([toolchain, spec.name, files, modules, os.environ.get("SOURCE_DATE_EPOCH")])).hexdigest()


def public_host_wheel(spec, output, frozen):
    """Return a wheel path for the caller's private staging area."""
    from taichi_forge.tools import _host_wheel

    spec, output = Path(spec).resolve(), Path(output)
    toolchain = frozen.toolchain_identity()
    try:
        key = _inputs(spec, toolchain) if toolchain is not None else None
    except OSError:
        key = None
    if key is None:
        return Path(_host_wheel.build(spec, output)["wheel"])
    cache = frozen.directory / "host-wheel"
    cached = None
    try:
        record = json.loads((cache / "last.json").read_bytes())
        if record["key"] == key:
            name = _host_wheel._relative(record["name"])
            if "/" not in name and name.endswith(".whl"):
                data = (cache / "wheel").read_bytes()
                if hashlib.sha256(data).hexdigest() == record["sha256"]:
                    cached = data
    except (OSError, KeyError, TypeError, ValueError):
        pass
    if cached is not None:
        output.mkdir(parents=True, exist_ok=True)
        wheel = output / name
        with wheel.open("xb") as stream:
            stream.write(cached)
        return wheel
    wheel = Path(_host_wheel.build(spec, output)["wheel"])
    # The staging recipe belongs to this invocation. Public module sources may
    # change during the build. Publish only a result for the same input snapshot.
    try:
        if _inputs(spec, toolchain) == key:
            cache.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                receipt = Path(tmp) / "last.json"
                receipt.write_bytes(_encoded(dict(key=key, name=wheel.name, sha256=file_digest(wheel))))
                _install_cache_file(wheel, cache / "wheel")
                os.replace(receipt, cache / "last.json")
    except OSError:
        pass
    return wheel
