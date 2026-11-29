"""Optional, local whole-result cache for explicitly frozen producer recipes."""
import hashlib
import json
import os
import platform
import stat
import sys
import tempfile
from pathlib import Path

from ._digests import _hash, checked_file_digest, file_digest


def _encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _raise(error):
    raise error


def _entries(root, *, inputs=False):
    """Enumerate regular files and directories, including additions and removals."""
    for directory, dirs, files in os.walk(root, onerror=_raise):
        if inputs and "__pycache__" in dirs:
            dirs.remove("__pycache__")
        for name in sorted(dirs + files):
            path = os.path.join(directory, name)
            info = os.lstat(path)
            if getattr(info, "st_file_attributes", 0) & 0x400 or stat.S_ISLNK(info.st_mode):
                raise OSError(f"Untracked link in frozen tree: {path}")
            if stat.S_ISREG(info.st_mode):
                yield os.path.relpath(path, root), path
            elif stat.S_ISDIR(info.st_mode):
                yield os.path.relpath(path, root), None
            else:
                raise OSError(f"Untracked special file in frozen tree: {path}")


class FrozenBuildCache:
    """Reuse a finished output tree of a deterministic local build.

    Declare all application/recipe inputs and installed toolchain roots. The
    caller owns the last published output and any external producer inputs.
    Call reuse() before the ordinary build, then record() only on success.
    Use one instance per attempt. The index belongs outside the input/output
    trees. Source bytecode caches are excluded; use source-based producers.
    """

    def __init__(self, directory, *, inputs, toolchain, settings):
        self.directory = Path(directory).resolve()
        self.inputs = tuple(Path(p).absolute() for p in inputs)
        self.toolchain = tuple(Path(p).absolute() for p in toolchain)
        if any(self.directory.is_relative_to(p.resolve()) for p in self.inputs + self.toolchain):
            raise ValueError("Frozen build cache must be outside the input trees")
        # The cold producer may extend sys.path and initialize native loaders.
        # Those effects belong to this invocation, not to its input environment.
        self.context = _encoded([settings, str(Path.cwd()), list(sys.path), sys.version,
                                 sys.executable, sys.prefix, sys.base_prefix, list(sys.flags), sys._xoptions,
                                 platform.node(), platform.platform(), dict(os.environ)])
        self.key = None
        self.last = {}
        try:
            checksum, raw = (self.directory / "last-build").read_bytes().split(b"\n", 1)
            if hashlib.sha256(raw).hexdigest().encode() == checksum:
                record = json.loads(raw)
                if isinstance(record, dict) and record.get("version") == 1:
                    self.last = record
        except (OSError, ValueError):
            pass
        self.memo = self.last.get("toolchain", {})

    def _snapshot(self):
        files = {}
        memo = {}
        for stable, roots in ((True, self.toolchain), (False, self.inputs)):
            for root in roots:
                resolved = root.resolve(strict=True)
                rows = {}
                paths = _entries(resolved, inputs=True) if resolved.is_dir() else [("", str(resolved))]
                for name, path in paths:
                    if path is None:
                        rows[name] = None
                    elif stable:
                        rows[name] = checked_file_digest(path, self.memo, memo)
                    else:
                        rows[name] = file_digest(path)
                files[str(root)] = (str(resolved), rows)
        self.memo = memo
        h = hashlib.sha256(self.context)
        h.update(_encoded(files))
        return h.hexdigest()

    def reuse(self, output):
        """Return True for a verified existing output or a copy at a new destination."""
        output = Path(output).absolute()
        if self.directory.is_relative_to(output.resolve()):
            raise ValueError("Frozen build cache must be outside the output tree")
        self.key = None
        try:
            self.key = self._snapshot()
            if self.last.get("key") != self.key:
                return False
            expected = self.last["files"]
            if not isinstance(expected, dict) or not expected:
                return False
            if output.exists():
                actual = {name: file_digest(path) if path else None for name, path in _entries(output)}
                return actual == expected and self._snapshot() == self.key
            previous = Path(self.last["output"])
            if output.resolve().is_relative_to(previous.resolve()):
                return False
            output.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
                stage = Path(tmp) / "result"
                stage.mkdir()
                actual = {}
                for name, path in _entries(previous):
                    target = stage / name
                    if path is None:
                        target.mkdir(parents=True, exist_ok=True)
                        actual[name] = None
                    else:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with open(path, "rb") as reader, target.open("xb") as writer:
                            actual[name] = _hash(reader, writer)
                if actual != expected or self._snapshot() != self.key:
                    return False
                if output.exists():
                    return False
                stage.rename(output)
            return True
        except (OSError, KeyError, TypeError, ValueError):
            return False

    def record(self, output):
        """Publish only a complete result built against the original inputs."""
        output = Path(output).resolve()
        if self.key is None or self.directory.is_relative_to(output):
            return
        try:
            files = {name: file_digest(path) if path else None for name, path in _entries(output)}
            if not files or self._snapshot() != self.key:
                return
            raw = _encoded(dict(version=1, key=self.key, output=str(output), files=files, toolchain=self.memo))
            self.directory.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=self.directory, delete=False) as stream:
                tmp = Path(stream.name)
                try:
                    stream.write(hashlib.sha256(raw).hexdigest().encode() + b"\n" + raw)
                    stream.close()
                    os.replace(tmp, self.directory / "last-build")
                finally:
                    stream.close()
                    tmp.unlink(missing_ok=True)
        except OSError:
            # An optional cache update must not invalidate a successful build.
            return
