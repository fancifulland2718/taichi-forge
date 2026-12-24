"""Select records in a shared LLVM definition library without touching device code."""

import copy
import hashlib
import os
import stat
import sys
import importlib.machinery
import importlib.util
from pathlib import Path


def differences(base, view):
    """Return replacements and deletions. A missing value is distinct from JSON null."""
    changes = []

    def compare(path, left, right):
        if isinstance(left, dict) and isinstance(right, dict):
            for key in left:
                if key not in right:
                    changes.append([path + [key]])
            for key, item in right.items():
                if key in left:
                    compare(path + [key], left[key], item)
                else:
                    changes.append([path + [key], item])
        elif type(left) is not type(right) or left != right:
            changes.append([path, right])

    compare([], base, view)
    return changes


def select_records(base, changes):
    # Copy only containers on replacement paths. Shared immutable records
    # are already private to this consumer's JSON decoder.
    result = copy.copy(base)
    copied = {()}
    for change in changes:
        path = change[0]
        if not path:
            result = change[1]
            continue
        current = result
        for index, part in enumerate(path[:-1]):
            prefix = tuple(path[:index + 1])
            if prefix not in copied:
                current[part] = current[part].copy()
                copied.add(prefix)
            current = current[part]
        if len(change) == 1:
            del current[path[-1]]
        else:
            current[path[-1]] = change[1]
    return result


def select_manifest(document, arch):
    from ._package_manifest import _EntryRecords, decode_manifest

    if document.get("kind") != "forge_unified_definition_library" or document.get("version") not in (1, 2):
        raise ValueError("Unsupported unified LLVM library")
    target = "x64" if arch == "cpu" else arch
    if target not in document["targets"]:
        raise ValueError(f"Unified LLVM library has no implementation for {target}")
    base = decode_manifest(document["base"].copy())
    if document["version"] == 2:
        if base["target"] != "unified-llvm" or not isinstance(document["targets"], list):
            raise ValueError("Invalid portable LLVM manifest")
        base["frontend_target"] = target
        base["portable_llvm"] = True
        base["target_capabilities"] = document["target_capabilities"].get(target, [])
        resources = base.pop("device_resources", {}).get(target)
        if resources:
            base["owners"] = select_records(base["owners"], resources)
        if "field_groups" in base:
            base["field_groups"] = {
                name: {**contract, "device_members": contract["device_field_declarations"].get(target, {})}
                if "device_field_declarations" in contract else contract
                for name, contract in base["field_groups"].items()
            }
        base["files"] = {**base["files"], "code.tcm": document["tcm_sha256"]}
        return base
    changes = document["targets"][target]
    entries = base["entries"]
    if isinstance(entries, _EntryRecords):
        # Keep shared contract fragments lazy. Materialize only entries whose
        # logical ABI actually differs in this projection.
        general, per_entry = [], {}
        for change in changes:
            path, *value = change
            if len(path) >= 2 and path[0] == "entries":
                per_entry.setdefault(path[1], []).append([path[2:], *value])
            else:
                general.append(change)
        if per_entry:
            selected = copy.copy(entries)
            selected.headers = entries.headers.copy()
            selected._cache = {}
            for symbol, patches in per_entry.items():
                if patches[0][0]:
                    selected.headers[symbol] = select_records(entries[symbol], patches)
                elif len(patches[0]) == 1:
                    del selected.headers[symbol]
                else:
                    selected.headers[symbol] = patches[0][1]
            base["entries"] = selected
        changes = general
    manifest = select_records(base, changes)
    if manifest["frontend_target"] != target or manifest["target"] != "unified-llvm":
        raise ValueError("Invalid unified LLVM target selection")
    manifest["files"] = {**manifest["files"], "code.tcm": document["tcm_sha256"]}
    return manifest


def _host_tree(directory):
    """Inventory the real Host tree once. Resolve links and overrides separately."""
    host = (directory / "host").resolve(strict=True)
    if directory not in host.parents:
        raise ValueError("Host source inventory escapes package")
    pending = [(host, "host")]
    while pending:
        path, prefix = pending.pop()
        with os.scandir(path) as items:
            for item in items:
                name = prefix + "/" + item.name
                if item.is_symlink() or (os.name == "nt" and
                        item.stat(follow_symlinks=False).st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                    if name.endswith(".py"):
                        yield name, None
                elif item.is_dir(follow_symlinks=False):
                    pending.append((Path(item.path), name))
                elif name.endswith(".py") and item.is_file(follow_symlinks=False):
                    yield name, Path(item.path)


def verified_host(directory, manifest, payload_digest):
    """Hash every file at open. Hand exactly the verified source bytes to imports."""
    files = manifest["files"]
    overrides = manifest.get("host_paths", {})
    tree = dict(_host_tree(directory))
    saved = {}
    for relative, expected in files.items():
        name = overrides.get(relative, relative)
        path = tree.get(name)
        if path is None:
            path = (directory / name).resolve(strict=True)
            if directory not in path.parents:
                raise ValueError("Package payload changed: " + relative)
        if relative.startswith("host/") and relative.endswith(".py"):
            if relative not in tree:
                raise ValueError("Host source inventory differs from package manifest")
            data = path.read_bytes()
            actual = hashlib.sha256(data).hexdigest()
            saved[relative] = (data, actual)
        else:
            actual = payload_digest(path)
        if actual != expected:
            raise ValueError("Package payload changed: " + relative)
    return saved


class _HostSourceLoader(importlib.machinery.SourceFileLoader):
    def __init__(self, fullname, path, package_directory, source=None):
        super().__init__(fullname, path)
        self._package_directory = package_directory
        self._source = source

    def get_code(self, fullname):
        if self._source is not None and sys.pycache_prefix is None:
            # The package is immutable. In-package timestamp caches can neither
            # replace the verified source nor justify an extra filesystem probe.
            return self.source_to_code(self._source[0], self.path)
        return super().get_code(fullname)

    def path_stats(self, path):
        if self._source is None or path != self.path:
            return super().path_stats(path)
        # The loader reads an immutable snapshot. Give importlib a stable
        # version stamp even when publication changed the filesystem mtime.
        # The full verified digest, not this 32-bit stamp, identifies the file.
        data, digest = self._source
        return {"mtime": int(digest[:8], 16), "size": len(data)}

    def _cache_path(self, path):
        if self._source is None or sys.pycache_prefix is None:
            return path
        # Keep Python's cache tag and optimization suffix. Only the verified
        # source travels between publication directories. Importlib restores
        # the current filename and executes code in a fresh module namespace.
        digest = self._source[1]
        return os.path.join(sys.pycache_prefix, "taichi-forge-host", digest[:2],
                            digest + "." + os.path.basename(path))

    def get_data(self, path):
        path = os.fspath(path)
        if self._source is not None and path == self.path:
            return self._source[0]
        return super().get_data(self._cache_path(path) if path.endswith(".pyc") else path)

    def set_data(self, path, data, **kwargs):
        # Published Host files are inputs, including to a frozen build receipt.
        # Keep normal bytecode reads and an external sys.pycache_prefix, but do
        # not mutate the package by creating __pycache__ during consumption.
        destination = self._cache_path(path)
        if not Path(destination).resolve().is_relative_to(self._package_directory):
            super().set_data(destination, data, **kwargs)


class HostProjection:
    """Resolve imports in a loaded package's private namespace to its selected files."""

    def __init__(self, namespace, directory, manifest, *, sources=None):
        self.namespace = namespace
        self.directory = directory.resolve()
        self.modules = {}
        overrides = manifest.get("host_paths", {})
        for relative in manifest["files"]:
            if not relative.startswith("host/") or not relative.endswith(".py"):
                continue
            parts = relative[5:-3].split("/")
            is_package = parts[-1] == "__init__"
            if is_package:
                parts.pop()
            name = ".".join([namespace, *parts])
            path = directory / overrides.get(relative, relative)
            locations = [str((directory / relative).parent)] if is_package else None
            self.modules[name] = (path, locations, sources[relative] if sources is not None else None)

    def find_spec(self, fullname, path=None, target=None):
        if fullname != self.namespace and not fullname.startswith(self.namespace + "."):
            return None
        try:
            source, locations, snapshot = self.modules[fullname]
        except KeyError:
            raise ModuleNotFoundError(f"Module outside the selected Host projection: {fullname}", name=fullname) from None
        loader = _HostSourceLoader(fullname, str(source), self.directory, snapshot)
        return importlib.util.spec_from_file_location(
            fullname, source, loader=loader, submodule_search_locations=locations)
