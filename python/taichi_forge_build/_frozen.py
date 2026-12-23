"""Optional, local whole-result cache for explicitly frozen producer recipes."""
import hashlib
import json
import os
import platform
import shutil
import stat
import sys
import tempfile
from pathlib import Path

from ._build_log import build_environment, build_log
from ._digests import _hash, checked_file_digest, file_digest, unchanged_file_digest
from ._toolchain import WHEEL_ONLY_SOURCES, _CONSUMER_METHODS, forge_sources, source_identity

_RECORD_VERSION = 6
_PRODUCER_RECORDS = ("unified/latest.json", "portable/declarations/latest.json")


def _encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def manifest_for_files(document):
    """Project the published manifest fields needed to verify and package its files."""
    base = document.get("base", document)
    keys = ("version", "kind", "target", "target_capabilities", "artifact_format",
            "module_roots", "files", "host_paths")
    projected = {key: base[key] for key in keys if key in base}
    return dict(document, base=projected) if "base" in document else projected


def _install_cache_file(source, target):
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        shutil.copyfile(source, tmp)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def _entries(root, *, inputs=False):
    """Enumerate regular files and directories, including additions and removals."""
    pending = [("", root)]
    while pending:
        relative, directory = pending.pop()
        with os.scandir(directory) as entries:
            children = sorted(entries, key=lambda entry: entry.name)
        for entry in children:
            if inputs and entry.name == "__pycache__" and entry.is_dir():
                continue
            name = os.path.join(relative, entry.name)
            info = entry.stat(follow_symlinks=False)
            if getattr(info, "st_file_attributes", 0) & 0x400 or stat.S_ISLNK(info.st_mode):
                raise OSError(f"Untracked link in frozen tree: {entry.path}")
            if stat.S_ISREG(info.st_mode):
                yield name, entry.path
            elif stat.S_ISDIR(info.st_mode):
                yield name, None
                pending.append((name, entry.path))
            else:
                raise OSError(f"Untracked special file in frozen tree: {entry.path}")


def _copy_verified(previous, stage, expected):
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
    return actual == expected


def _output_files(root, *, tcm_digest=None):
    files = {}
    for name, path in _entries(root):
        if path is None:
            files[name] = None
        elif name == "code.tcm" and tcm_digest is not None:
            files[name] = tcm_digest
        else:
            files[name] = file_digest(path)
    return files


class FrozenBuildCache:
    """Reuse a finished output tree of a deterministic local build.

    Declare all application/recipe inputs and installed toolchain roots. The
    caller owns the last published output and any external producer inputs.
    Call reuse() before the ordinary build, then record() only on success.
    Use one instance per attempt. The index belongs outside the input/output
    trees. Source bytecode caches are excluded; use source-based producers.
    """

    @classmethod
    def _for_source_export(cls, directory, source_root):
        """Track the declared application tree and installed compiler for export_package.

        A direct export has no wheel recipe. Keep the input boundary at the
        source root, Forge and the selected native toolchain. Callers with
        extra build inputs use for_unified to declare the enclosing recipe.
        """
        from taichi_forge._lib import core, utils

        cache = Path(directory).resolve()
        source = Path(source_root).resolve()
        if cache.is_relative_to(source):
            return None
        tools = [root for _, root in forge_sources()]
        native = getattr(utils, "_loaded_native_runtime_path", None)
        if not native and os.environ.get("TAICHI_NATIVE_RUNTIME_DIR"):
            native = Path(os.environ["TAICHI_NATIVE_RUNTIME_DIR"]) / utils._native_runtime_library_name()
        if not native or not Path(native).is_file():
            return None
        for path in (core.__file__, native, utils._runtime_bitcode_dir(), sys.executable):
            path = Path(path).resolve()
            if not any(path.is_relative_to(parent) for parent in tools):
                tools.append(path)
        if any(cache.is_relative_to(root) for root in tools):
            return None
        return cls(cache / "source-export", inputs=[source], toolchain=tools,
                   settings="source-export", unified_library=(source, cache))

    @classmethod
    def for_unified(cls, directory, source_root, *, inputs=(), toolchain=(), settings=None, wheel_sources=()):
        """Use the standard producer toolchain for a deterministic source-based package.

        Declare additional recipe files in inputs and external installations in
        toolchain. Return None when a cache inside an input cannot be tracked.
        """
        from ._toolchain import unified_toolchain

        directory, source_root = Path(directory).resolve(), Path(source_root).resolve()
        sources = (source_root, *inputs)
        if any(directory.is_relative_to(Path(p).resolve()) for p in sources):
            return None
        tools = unified_toolchain(directory, source_root, toolchain)
        if tools is None or any(directory.is_relative_to(p) for p in tools):
            return None
        return cls(directory / "frozen", inputs=sources, toolchain=tools, settings=settings,
                   unified_library=(source_root, directory), wheel_sources=wheel_sources)

    def __init__(self, directory, *, inputs, toolchain, settings, unified_library=None, wheel_sources=()):
        self.directory = Path(directory).resolve()
        self.inputs = tuple(Path(p).absolute() for p in inputs)
        self.toolchain = tuple(Path(p).absolute() for p in toolchain)
        self.kernel_root, self.producer_cache = ((Path(root).absolute() for root in unified_library)
                                                 if unified_library is not None else (None, None))
        if self.kernel_root is not None and self.kernel_root not in self.inputs:
            raise ValueError("The numerical source root must be a declared frozen input")
        # The recipe owns this declaration: these public modules are read only
        # by wheel assembly unless the definition export also includes them.
        # Other build-time inputs (including arbitrary Python file reads) must
        # remain ordinary inputs. File additions and removals always matter.
        self.wheel_sources = set()
        for name in wheel_sources:
            path = Path(name)
            if self.kernel_root is None or path.anchor or ".." in path.parts or path.suffix != ".py":
                raise ValueError(f"Expected a Python source relative to the unified source root: {name}")
            self.wheel_sources.add(str(path))
        self.snapshot_files = {}
        self._changed_module_paths = set()
        self._wheel_tool_digests = {}
        self._runtime_tool_digests = {}
        if any(self.directory.is_relative_to(p.resolve()) for p in self.inputs + self.toolchain):
            raise ValueError("Frozen build cache must be outside the input trees")
        # The cold producer may extend sys.path and initialize native loaders.
        # Those effects belong to this invocation, not to its input environment.
        self._initial_path = tuple(sys.path)
        self.context = _encoded([settings, str(Path.cwd()), self._initial_path, sys.version,
                                 sys.executable, sys.prefix, sys.base_prefix, list(sys.flags), sys._xoptions,
                                 platform.node(), platform.platform(), build_environment()])
        self.recipe_context = self.context
        self._declared_key = None
        self.key = None
        self.last = {}
        try:
            checksum, raw = (self.directory / "last-build").read_bytes().split(b"\n", 1)
            if hashlib.sha256(raw).hexdigest().encode() == checksum:
                record = json.loads(raw)
                if isinstance(record, dict) and record.get("version") == _RECORD_VERSION:
                    self.last = record
        except (OSError, ValueError):
            pass
        self._wheel_only = self.wheel_sources.intersection(self.last.get("wheel_only", ()))
        # Older receipts contain stamps only for the toolchain. Missing source
        # stamps are seeded by the same content read as a new input.
        self.memo = self.last.get("toolchain", {})

    def _unified_recipe_context(self):
        # A caller can create the cache before adding the declared source root,
        # while export_package creates it after imports. Match only that exact
        # prepend. Pre-import reuse and the actual worker search order stay keyed.
        if self.kernel_root is None or sys.path != [str(self.kernel_root), *self._initial_path]:
            return self.recipe_context
        settings, cwd, _, *runtime = json.loads(self.recipe_context)
        return _encoded([settings, cwd, sys.path, *runtime])

    def restore_unified_export(self, output, roots, targets, capabilities, options, *, files_only=False):
        """Restore or update a complete unified export for this compiler request."""
        # A deterministic build script may already have checked its retained
        # output before importing the frontend. Bind that same input snapshot
        # to the actual request. Direct exporters always check their request.
        if self.context == self.recipe_context:
            self._declared_key = self.key
        worker_path = os.pathsep.join(str(Path(path or ".").resolve()) for path in sys.path)
        recipe = self._unified_recipe_context()
        environment = build_environment()

        def context(settings):
            return recipe + _encoded(
                ["unified-bc-library", roots, targets, capabilities, settings, worker_path, environment])

        self.context = context(options)
        self._named_exports = options.get("_named_exports") if options else None
        self._prior_named_context = None
        prior = self.last.get("named_exports")
        if (self._named_exports and isinstance(prior, list) and len(prior) == 2
                and prior[0] == self._named_exports[0]):
            self._prior_named_context = context(dict(options, _named_exports=prior))
        if self._declared_key is not None:
            self.key = self._key(self.snapshot_files)
        rebuilt = None
        if (self._declared_key is None or self.key == self.last.get("key")) and self.reuse(output):
            self._record_copy(output)
        else:
            rebuilt = self.rebuild_kernel(output, options=options, worker_path=worker_path, files_only=files_only)
            if not rebuilt:
                return None
        document = rebuilt if isinstance(rebuilt, dict) else json.loads((output / "package.json").read_bytes())
        if rebuilt:
            self._record(output, inputs_verified=True, tcm_digest=document["tcm_sha256"])
        return manifest_for_files(document) if files_only else document

    def _snapshot(self):
        files = {}
        memo = {}
        sources = tuple(forge_sources()) if self.kernel_root is not None and self.toolchain else ()
        by_prefix = {str(p) + os.sep: name for name, p in sources}
        packages = tuple(by_prefix)
        runtime_digests = {}
        wheel_tools = tuple(p / WHEEL_ONLY_SOURCES[name] for name, p in sources if name in WHEEL_ONLY_SOURCES)
        wheel_digests = {}
        for stable, roots in ((True, self.toolchain), (False, self.inputs)):
            digest = checked_file_digest if stable else unchanged_file_digest
            for root in roots:
                resolved = root.resolve(strict=True)
                rows = {}
                project = stable and root not in self.inputs and resolved.is_dir()
                paths = _entries(resolved, inputs=True) if resolved.is_dir() else [("", str(resolved))]
                for name, path in paths:
                    if path is None:
                        rows[name] = None
                    else:
                        key = digest(path, self.memo, memo)
                        if project and path.endswith(".py") and path.startswith(packages):
                            prefix = next(p for p in packages if path.startswith(p))
                            relative = path[len(prefix):].replace(os.sep, "/")
                            runtime = by_prefix[prefix] == "taichi_forge_runtime"
                            if runtime and relative in _CONSUMER_METHODS:
                                # Actions depending on the installed tools still observe the full file.
                                runtime_digests[path] = key
                            key = source_identity(path, relative, key, memo, runtime=runtime)
                        rows[name] = key
                # The unified definition tree is published before wheel assembly.
                # Keep the writer in the Host identity. Explicitly declared
                # input directories and individual tool files retain all bytes.
                if stable and wheel_tools and root not in self.inputs:
                    for tool in wheel_tools:
                        if resolved in tool.parents:
                            name = str(tool.relative_to(resolved))
                            if name in rows:
                                wheel_digests[str(tool)] = rows.pop(name)
                files[str(root)] = (str(resolved), rows)
        self.memo = memo
        self._wheel_tool_digests = wheel_digests
        self._runtime_tool_digests = runtime_digests
        self.snapshot_files = files
        return self._key(files)

    def _key(self, files, context=None):
        if self._wheel_only:
            root = str(self.kernel_root)
            resolved, rows = files[root]
            files = dict(files)
            files[root] = (resolved, {**rows, **{name: "wheel-source" for name in self._wheel_only
                                                 if rows.get(name) is not None}})
        h = hashlib.sha256(self.context if context is None else context)
        h.update(_encoded(files))
        return h.hexdigest()

    def toolchain_identity(self, *, include_wheel_tools=True):
        """Identify the already observed producer environment for a dependent build action."""
        if self.key is None or not self.snapshot_files:
            return None
        h = hashlib.sha256(self.recipe_context)
        h.update(_encoded({str(p): self.snapshot_files[str(p)] for p in self.toolchain}))
        if self._runtime_tool_digests:
            h.update(_encoded(self._runtime_tool_digests))
        if include_wheel_tools and self._wheel_tool_digests:
            h.update(_encoded(self._wheel_tool_digests))
        return h.hexdigest()

    def public_host_wheel(self, spec, output):
        from ._host_wheel import public_host_wheel

        return public_host_wheel(spec, output, self)

    def _tool_bytecode(self, work):
        """Seed an isolated prefix with checked-hash bytecode for loaded tools only."""
        import subprocess

        prefix = self.directory / "tool-pyc"
        try:
            identity = self.toolchain_identity(include_wheel_tools=False)
            marker = prefix / "prepared"
            if marker.is_file() and marker.read_text("ascii") == identity:
                return str(prefix)
            # The parent has already imported the frontend. Use the exact files it
            # loaded, intersected with this build's declared toolchain snapshot.
            from types import ModuleType

            loaded = {os.path.normcase(os.path.abspath(path)) for module in tuple(sys.modules.values())
                      if isinstance(module, ModuleType) and isinstance(path := vars(module).get("__file__"), str)
                      and path.endswith(".py")}
            paths = []
            for root in self.toolchain:
                resolved, rows = self.snapshot_files[str(root)]
                for name, digest in rows.items():
                    path = os.path.join(resolved, name) if name else resolved
                    if digest and os.path.normcase(path) in loaded and not any(
                        Path(path).is_relative_to(source) for source in self.inputs
                    ):
                        paths.append(path)
            prefix.mkdir(parents=True, exist_ok=True)
            # CPython chooses the platform-specific cache path and publishes each
            # file atomically. Workers read this prefix with automatic writes off.
            program = ("import json, py_compile, sys; "
                       "mode = py_compile.PycInvalidationMode.CHECKED_HASH; "
                       "[py_compile.compile(p, doraise=True, invalidation_mode=mode) for p in json.load(sys.stdin)]")
            subprocess.run([sys.executable, "-I", "-B", "-X", "pycache_prefix=" + str(prefix), "-c", program],
                           input=json.dumps(paths).encode(), check=True)
            marker.write_text(identity, encoding="ascii")
            return str(prefix)
        except (OSError, subprocess.CalledProcessError):
            return str(work / "bytecode")

    def _local_edits(self, previous):
        """Identify the complete set of local edits relative to a verified output."""
        if self.kernel_root is None or self.key is None or self.key == self.last.get("key"):
            return None
        from ._kernel_edits import module_bodies

        self._helper_interface_edits = []
        self._method_family_edits = []
        self._formula_calls = []
        self._helper_source_edit = None
        self._added_kernels = []
        try:
            if previous.resolve() != Path(self.last["output"]) or not previous.is_dir():
                return None
            root = str(self.kernel_root)
            resolved, rows = self.snapshot_files[root]
            saved = self.last["kernel_modules"]
            syntax_records = self.last.get("projected_syntax", {})
            previous_digests = {name: row[0] for name, row in saved.items()}
            previous_digests.update((name, row[0]) for name, row in syntax_records.items())
            changed = [name for name, digest in previous_digests.items() if rows.get(name) != digest]
            if not changed:
                return None
            # Only these files may differ from the complete frozen input.
            restored = dict(self.snapshot_files)
            restored[root] = (resolved, {**rows, **{name: previous_digests[name] for name in changed}})
            if self._key(restored) != self.last["key"]:
                return None
            edits = {"kernel": [], "func": []}
            host = {}
            for name in changed:
                syntax = [] if name in syntax_records else None
                scope = []
                after = module_bodies(self.kernel_root / name, rows[name], helper_scope=scope, syntax=syntax)
                if syntax and syntax[0] == syntax_records[name][1]:
                    host[name] = (previous_digests[name], rows[name], None, None)
                    continue
                before = saved[name][1] if name in saved else [None, {}]
                if (syntax and after and before[1].keys() <= after[1].keys()
                        and all(after[1][k] == v for k, v in before[1].items())):
                    from ._host_arguments import independent_kernel_edit

                    added = after[1].keys() - before[1].keys()
                    if all(after[1][k][0] == "kernel" and "." not in k for k in added):
                        groups = independent_kernel_edit(
                            (self.kernel_root / name).read_bytes(), (previous / "host" / name).read_bytes(),
                            syntax_records[name][1], added)
                        if groups is not None:
                            if added:
                                module = ".".join(Path(name).with_suffix("").parts).removesuffix(".__init__")
                                qualified = sorted(module + "." + k for k in added)
                                edits["kernel"].extend(qualified)
                                self._added_kernels.extend(qualified)
                            else:
                                host[name] = (previous_digests[name], rows[name], {"kernel_order": groups}, None)
                            continue
                if syntax and (after[1] if after else {}) == before[1]:
                    from ._host_arguments import projected_kernel_calls

                    projection = projected_kernel_calls((self.kernel_root / name).read_bytes(), previous,
                                                        name, syntax_records[name][1])
                    if projection is not None:
                        host[name] = (previous_digests[name], rows[name], projection, None)
                        continue
                if not after or before[1].keys() != after[1].keys():
                    return None
                # Unchanged enclosing source confines a signature or inferred
                # return edit to the same named helpers. Let typed compilation
                # distinguish it from an ordinary implementation change.
                prior_scope = self.last.get("helper_scopes", {}).get(name, [])
                isolated_helpers = scope and len(prior_scope) >= 2 and scope[0] == prior_scope[0]
                if before[0] != after[0] and not isolated_helpers and syntax and len(changed) == 1:
                    left, prior = prior_scope[3] if len(prior_scope) > 3 else (before[0], {})
                    right, current = scope[3] if len(scope) > 3 else (after[0], {})
                    modified = [k for k, body in after[1].items() if before[1][k] != body]
                    if left == right and len(modified) == 1:
                        key, = modified
                        if after[1][key][0] == "kernel" and before[1][key][2:] == after[1][key][2:]:
                            self._formula_calls = sorted(set(prior.get(key, ())) | set(current.get(key, ())))
                if before[0] != after[0] and not isolated_helpers and not self._formula_calls:
                    arguments = self.last.get("host_arguments", {}).get(name)
                    if not arguments:
                        return None
                    # Literal Host arguments and numerical bodies can change in
                    # the same file. The Host projection checks the enclosing
                    # source after putting its previous literals back.
                    outline = before[0] if before[1] != after[1] else None
                    host[name] = (saved[name][0], rows[name], arguments, outline)
                module = Path(name).with_suffix("")
                parts = module.parent.parts if module.name == "__init__" else module.parts
                for k, body in after[1].items():
                    if before[1][k] != body:
                        kind = body[0]
                        qualname = ".".join((*parts, k))
                        edits[kind].append(qualname)
                        if before[1][k][2:] != body[2:]:
                            self._method_family_edits.append(qualname)
                        if (len(changed) == 1 and kind == "func" and "." not in k
                                and syntax and before[0] == after[0]):
                            self._helper_source_edit = (name, previous_digests[name], rows[name])
                        if isolated_helpers and kind == "func" and scope[1].get(k) != prior_scope[1].get(k):
                            self._helper_interface_edits.append(qualname)
            if host:
                # The Host action verifies the complete baseline while staging
                # its projected files. Numerical actions can use that same tree.
                return sorted(edits["kernel"]), sorted(edits["func"]), host, None
            if not any(edits.values()):
                return None
            if not self.is_recorded_output(previous):
                return None
            builds = None
            if len(changed) == 1 and len(edits["func"]) == 1 and not edits["kernel"]:
                # The restored snapshot above proves that only this body changed
                # since the published build. Anchor its successor to that receipt.
                builds = self.last["key"], self.key
            return sorted(edits["kernel"]), sorted(edits["func"]), host, builds
        except (OSError, ValueError, TypeError, KeyError):
            return None

    def is_recorded_output(self, output):
        """Check the last published destination and its contents independently of current inputs."""
        try:
            path = Path(output).resolve()
            return (path == Path(self.last["output"]) and path.is_dir()
                    and _output_files(path) == self.last["files"])
        except (OSError, KeyError, TypeError, ValueError):
            return False

    def reuse(self, output):
        """Return True for a verified existing output or a copy at a new destination."""
        log = build_log("recipe")
        if log:
            log.stage("check frozen inputs and output")
        hit = self._reuse(output)
        if log:
            log.write("up to date (whole package reused)" if hit else "no whole-package hit")
            log.finish()
        return hit

    def _reuse(self, output):
        output = Path(output).absolute()
        if self.directory.is_relative_to(output.resolve()):
            raise ValueError("Frozen build cache must be outside the output tree")
        self.key = None
        try:
            expected = self.last.get("files")
            expected_key = self.last.get("key")
            if self.context == self.recipe_context:
                expected_key = self.last.get("declared_recipe", expected_key)
            self.key = self._snapshot()
            if expected_key != self.key or not isinstance(expected, dict) or not expected:
                return False
            # For a retained result this is a read-only lookup at the input
            # snapshot. A rebuild verifies its own baseline and rechecks inputs
            # before publishing, as does the copy to a fresh destination below.
            if output.is_dir():
                return _output_files(output) == expected
            if output.exists():
                return False
            previous = Path(self.last["output"])
            if output.resolve().is_relative_to(previous.resolve()):
                return False
            output.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
                stage = Path(tmp) / "result"
                if not _copy_verified(previous, stage, expected) or self._snapshot() != self.key:
                    return False
                if output.exists():
                    return False
                stage.rename(output)
            return True
        except (OSError, KeyError, TypeError, ValueError):
            return False

    def _structural_edit(self, previous):
        """Recognize edits confined to an existing independent public source tree."""
        if not self.kernel_root or not self.snapshot_files or not previous.is_dir():
            return None
        base = json.loads((previous / "package.json").read_bytes())["base"]
        report = base["dependencies"]
        resolved, current = self.snapshot_files[str(self.kernel_root)]
        prior = current.copy()
        changed = {}
        for module, row in report["missing_modules"].items():
            path = str(Path(row["path"]))
            if current.get(path) != row["sha256"]:
                changed[module] = path
                prior[path] = row["sha256"]
        # A new sibling in an exported package was absent from the previous
        # snapshot. Verify that exact snapshot after removing just the new
        # sources. A pre-existing unvisited file cannot pass this comparison.
        known = set(self.last.get("python_sources", current))
        for path in current.keys() - known:
            item = Path(path)
            if item.suffix == ".py" and item.name != "__init__.py":
                changed[".".join(item.with_suffix("").parts)] = path
                del prior[path]
        from ._root_update import independent_root, isolated_scope

        restored = {**self.snapshot_files, str(self.kernel_root): (resolved, prior)}
        context = getattr(self, "_prior_named_context", None)
        if context is not None and context != self.context:
            # A binding edit invalidates the selected root even with no file
            # edits. Substituting both the previous bindings and source digests
            # must reproduce the entire key, including tools and settings.
            if (not self.key or base.get("discovery") != "named_numerical_exports"
                    or base["module_roots"] != [self._named_exports[0]]
                    or self._key(restored, context) != self.last["key"]):
                return None
            root = independent_root(base["module_roots"], report, changed)
        elif changed and self._key(restored) == self.last["key"]:
            root = isolated_scope(base["module_roots"], report, changed)
        else:
            return None
        if root and self.is_recorded_output(previous):
            self._changed_module_paths = set(changed.values())
            return root
        return None

    def rebuild_kernel(self, output, *, options=None, worker_path=None, files_only=False):
        """Try local unified kernel edits using the previous complete frozen result."""
        records = self.last.get("producer_records")
        if not isinstance(records, list) or len(records) != len(_PRODUCER_RECORDS):
            return False
        previous = Path(self.last["output"])
        edits = self._local_edits(previous)
        structural = None
        if edits is None:
            try:
                structural = self._structural_edit(previous)
            except (OSError, KeyError, ValueError, TypeError):
                return False
            if not structural:
                return False
        kernels, helpers, host, builds = edits or ([], [], {}, None)
        changes = None
        if isinstance(structural, list):
            from ._kernel_edits import helper_changes

            try:
                changes = helper_changes(self.kernel_root, self._changed_module_paths,
                                         self.snapshot_files[str(self.kernel_root)][1], self.last)
            except (OSError, KeyError, TypeError, ValueError):
                pass
            if changes:
                helpers, structural = changes["helpers"], None
        log = build_log("recipe")
        if log:
            if structural:
                log.write(f"incremental: rebuilding source scope {structural}")
            elif kernels or helpers:
                log.write(f"incremental: trying local rebuild for {', '.join(kernels + helpers)}")
            else:
                log.write("incremental: updating Host bindings")
        import subprocess

        output = Path(output).resolve()
        if output.exists() or self.directory.is_relative_to(output):
            raise ValueError("Selective output must be a fresh directory outside the cache")
        inputs = self._producer_inputs()
        if inputs is None:
            if log:
                log.write("no matching producer record; continuing with the package producer")
            return False
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            work = Path(tmp)
            if host and not (kernels or helpers):
                return self._update_host_arguments(previous, output, work, host, inputs)
            baseline = previous
            if host:
                baseline = work / "host-update"
                if not self._stage_host_arguments(previous, baseline, host):
                    return False
            request = dict(previous=str(baseline), producer_output=self.last.get("producer_output", str(previous)),
                           cache=str(self.producer_cache.resolve()),
                           source=str(self.kernel_root), kernels=kernels, helpers=helpers, options=options,
                           records=self.last["producer_records"], structural=structural,
                           body_only=all(proof is None or isinstance(proof, (bytes, dict))
                                         for _, _, proof, _ in host.values()),
                           helper_changes=changes, interface_edits=getattr(self, "_helper_interface_edits", []),
                           method_family_edits=getattr(self, "_method_family_edits", []),
                           formula_calls=getattr(self, "_formula_calls", []),
                           check_unused_helper=bool(getattr(self, "_helper_source_edit", None)
                                                    and len(helpers) == 1 and not kernels and not host),
                           added_kernels=getattr(self, "_added_kernels", []),
                           host_query_builds=builds, files_only=files_only,
                           record_files=[str(p) for p in inputs])
            # Never import a timestamp-valid pyc of the edited source, including
            # in the isolated compiler worker spawned by the ordinary producer.
            prefix = self._tool_bytecode(work)
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPYCACHEPREFIX=prefix)
            if worker_path is not None:
                env["PYTHONPATH"] = worker_path
            command = [sys.executable, "-B", "-X", "pycache_prefix=" + prefix, "-m", "taichi_forge_build._kernel_update"]
            (work / "request.json").write_bytes(_encoded(request))
            result = subprocess.run([*command, str(work)], env=env)
            if result.returncode == 0 and request["check_unused_helper"] and (work / "unused-helper").is_file():
                name, old, new = self._helper_source_edit
                return self._update_host_arguments(previous, output, work, {name: (old, new, None, None)}, inputs)
            if result.returncode == 5:
                if log:
                    log.write("typed implementation or binding changed; rebuilding affected callers")
                work = work / "caller-build"
                work.mkdir()
                (work / "request.json").write_bytes(_encoded(dict(request, body_only=False)))
                result = subprocess.run([*command, str(work)], env=env)
            # A declaration or binding can outgrow the selected entries.
            # Retry once from the published baseline, in a fresh staging tree.
            if result.returncode == 4 and not structural:
                try:
                    root = self._structural_edit(previous)
                except (OSError, KeyError, ValueError, TypeError):
                    root = None
                if root:
                    if log:
                        log.write(f"entry scope insufficient; rebuilding public root {root}")
                    work = work / "root-build"
                    work.mkdir()
                    (work / "request.json").write_bytes(_encoded(dict(request, structural=root, helper_changes=None)))
                    result = subprocess.run([*command, str(work)], env=env)
            if result.returncode == 1 and (work / "export-error.txt").is_file():
                from taichi_forge.aot._package import PackageExportError
                raise PackageExportError((work / "export-error.txt").read_text(encoding="utf8"))
            if result.returncode in (3, 4):
                if log:
                    log.write("local rebuild declined; continuing with the package producer")
                return False
            result.check_returncode()
            if self._snapshot() != self.key:
                return False
            declarations = work / "cache/portable/declarations/latest.json"
            if not declarations.is_file():
                # A leaf-only build never decoded declarations. Check the
                # retained file before it can become part of a new receipt.
                declarations = inputs[1]
                try:
                    verified = file_digest(declarations) == records[1]
                except OSError:
                    verified = False
                if not verified:
                    if log:
                        log.write("declaration record changed; continuing with the package producer")
                    return False
            file_manifest = json.loads((work / "file-manifest.json").read_bytes()) if files_only else None
            (work / "complete").rename(output)
            import warnings

            try:
                state = json.loads((work / "next.json").read_bytes())
                state["output"] = str(output)
                catalog = state["catalog"] + ".tcb"
                src = work / "cache" / "unified" / catalog
                dst = self.producer_cache / "unified" / catalog
                if src.exists() and (not dst.exists() or file_digest(dst) != state["catalog"]):
                    _install_cache_file(src, dst)
                live = self.producer_cache / "portable/declarations/latest.json"
                if not live.exists() or not live.samefile(declarations):
                    _install_cache_file(declarations, live)
                rows = work / "cache/unified/dependency-rows.json"
                if rows.is_file():
                    _install_cache_file(rows, self.producer_cache / "unified/dependency-rows.json")
                (work / "next.json").write_bytes(_encoded(state))
                _install_cache_file(work / "next.json", self.producer_cache / "unified/latest.json")
            except OSError as error:
                warnings.warn(f"Published the package but could not update its optional producer cache: {error}",
                              RuntimeWarning, stacklevel=2)
            return file_manifest if files_only else True

    def _stage_host_arguments(self, previous, stage, changes):
        from ._host_arguments import projected_argument_files

        try:
            updates = projected_argument_files(previous, self.kernel_root, changes, self.last["files"]["package.json"])
            if not updates or not _copy_verified(previous, stage, self.last["files"]):
                return False
            for name, data in updates.items():
                (stage / name).write_bytes(data)
            return True
        except (ValueError, SyntaxError, OSError, KeyError, TypeError):
            return False

    def _update_host_arguments(self, previous, output, work, changes, inputs):
        latest = self.producer_cache / "unified/latest.json"
        native_record, declarations = inputs
        try:
            raw = native_record.read_bytes()
            state = json.loads(raw)
            state_digest, declarations_digest = self.last["producer_records"]
            if (hashlib.sha256(raw).hexdigest() != state_digest
                    or state.get("preflight_without_kernels") is not True
                    or state.get("tcm_sha256") != self.last["files"]["code.tcm"]
                    or Path(state["output"]) != Path(self.last.get("producer_output", previous))):
                return False
            if file_digest(declarations) != declarations_digest:
                return False
            stage = work / "complete"
            if not self._stage_host_arguments(previous, stage, changes) or self._snapshot() != self.key:
                return False
            state["output"] = str(output)
            state["produce"] = dict(compiled_definitions=[], rebuilt_kernels=[], rebuilt_helpers=[],
                                    unified_root_emissions=0, standalone_value_functions=[], value_function_emissions=0)
            next_record = work / "next.json"
            next_record.write_bytes(_encoded(state))
            stage.rename(output)
        except (ValueError, SyntaxError, OSError, KeyError, TypeError):
            return False
        try:
            live = self.producer_cache / _PRODUCER_RECORDS[1]
            if not live.exists() or not declarations.samefile(live):
                _install_cache_file(declarations, live)
            _install_cache_file(next_record, latest)
        except OSError as error:
            import warnings
            warnings.warn(f"Could not update the optional unified cache after publishing {output}: {error}",
                          RuntimeWarning, stacklevel=2)
        return True

    def _producer_inputs(self):
        live = [self.producer_cache / rel for rel in _PRODUCER_RECORDS]
        slot = self.last.get("producer_slot")
        if slot in (0, 1):
            for i in range(len(live)):
                pinned = self.directory / f"producer-{slot}-{i}"
                if not pinned.is_file():
                    continue
                # A detached copy can be damaged while the producer still
                # holds the exact published bytes. Never follow a newer
                # generation just because its record is readable.
                try:
                    if not pinned.samefile(live[i]):
                        expected = self.last["producer_records"][i]
                        if file_digest(pinned) != expected:
                            if file_digest(live[i]) != expected:
                                return None
                            continue
                except OSError:
                    pass  # The pinned file may be the only remaining copy.
                live[i] = pinned
        return live

    def _pin_producer_records(self, record):
        # latest.json belongs to the numerical producer. It can advance while
        # the caller still owns the previous completed build. Hold that build's
        # two existing files until last-build atomically selects its successor.
        slot = 1 - self.last.get("producer_slot", 1)
        self.directory.mkdir(parents=True, exist_ok=True)
        digests = []
        with tempfile.TemporaryDirectory(dir=self.directory) as tmp:
            for i, rel in enumerate(_PRODUCER_RECORDS):
                source = self.producer_cache / rel
                pinned = Path(tmp) / str(i)
                try:
                    os.link(source, pinned)
                except OSError:
                    shutil.copyfile(source, pinned)
                digests.append(file_digest(pinned))
                os.replace(pinned, self.directory / f"producer-{slot}-{i}")
        record.update(producer_records=digests, producer_slot=slot)

    def record(self, output):
        """Publish only a complete result built against the original inputs."""
        self._record(output, inputs_verified=False)

    def _record_copy(self, output):
        # reuse() just verified the input snapshot and every byte it copied.
        # The native catalog still names the original producer destination.
        try:
            record = dict(self.last, output=str(output), toolchain=self.memo,
                          producer_output=self.last.get("producer_output", self.last["output"]))
            if self._declared_key is not None:
                record["declared_recipe"] = self._declared_key
            self._save_record(record)
        except OSError:
            pass

    def _record(self, output, *, inputs_verified, tcm_digest=None):
        output = Path(output).resolve()
        if self.key is None or self.directory.is_relative_to(output):
            return
        try:
            files = _output_files(output, tcm_digest=tcm_digest)
            if tcm_digest is not None and files.get("code.tcm") is None:
                return
            snapshot = self.snapshot_files
            if not files or (not inputs_verified and (self._snapshot() != self.key
                                                     or self._wheel_only and snapshot != self.snapshot_files)):
                return
            if self.wheel_sources and not inputs_verified:
                manifest = json.loads((output / "package.json").read_bytes())["base"]
                sources = {os.path.normcase(module) for module in manifest["sources"]}
                self._wheel_only = {name for name in self.wheel_sources
                                    if os.path.normcase(".".join(Path(name).with_suffix("").parts)
                                                        .removesuffix(".__init__")) not in sources}
                self.key = self._key(self.snapshot_files)
                if self._declared_key is not None:
                    self._declared_key = self._key(self.snapshot_files, self.recipe_context)
            record = dict(version=_RECORD_VERSION, key=self.key, output=str(output), files=files, toolchain=self.memo)
            if getattr(self, "_named_exports", None):
                record["named_exports"] = self._named_exports
            if self._wheel_only:
                record["wheel_only"] = sorted(self._wheel_only)
            if self._declared_key is not None:
                record["declared_recipe"] = self._declared_key
            if self.kernel_root is not None:
                from ._kernel_edits import module_bodies

                rows = self.snapshot_files[str(self.kernel_root)][1]
                # A root replacement may add device definitions to a previously
                # Host-only source. Reindex those changed files as well.
                # A full build can follow a compiler or interpreter change:
                # recompute its structural fingerprints from the current source.
                previous = self.last.get("kernel_modules", {}) if inputs_verified else {}
                prior_syntax = self.last.get("projected_syntax", {}) if inputs_verified else {}
                projected = {str(Path(path).relative_to("host")) for path in files
                             if Path(path).parts[0] == "host" and path.endswith(".py")}
                syntax_records = {}
                modules = {}
                host_arguments = {}
                helper_scopes = {}
                for name in (previous.keys() | projected | self._changed_module_paths if inputs_verified else rows):
                    digest = rows.get(name)
                    if not name.endswith(".py") or digest is None:
                        continue
                    prior = previous.get(name)
                    syntax = [] if name in projected else None
                    cached = prior_syntax.get(name) if syntax is not None else prior
                    if cached and cached[0] == digest and "helper_scopes" in self.last:
                        bodies = prior[1] if prior else None
                        scope = self.last["helper_scopes"].get(name)
                        arguments = self.last["host_arguments"].get(name)
                        if syntax is not None:
                            syntax.append(cached[1])
                    else:
                        arguments = []
                        scope = []
                        bodies = module_bodies(self.kernel_root / name, digest, host_arguments=arguments,
                                               helper_scope=scope, syntax=syntax)
                    if syntax:
                        syntax_records[name] = [digest, syntax[0]]
                    if bodies:
                        modules[name] = [digest, bodies]
                        if scope:
                            helper_scopes[name] = scope
                        if arguments:
                            host_arguments[name] = arguments
                record["python_sources"] = [name for name in rows if name.endswith(".py")]
                record["kernel_modules"] = modules
                record["projected_syntax"] = syntax_records
                record["host_arguments"] = host_arguments
                record["helper_scopes"] = helper_scopes
                cache = self.producer_cache
                if all((cache / rel).is_file() for rel in _PRODUCER_RECORDS):
                    self._pin_producer_records(record)
            self._save_record(record)
            if self.last.get("producer_slot") in (0, 1) and self.last["producer_slot"] != record.get("producer_slot"):
                for i in range(len(_PRODUCER_RECORDS)):
                    (self.directory / f"producer-{self.last['producer_slot']}-{i}").unlink(missing_ok=True)
        except OSError:
            # An optional cache update must not invalidate a successful build.
            return

    def _save_record(self, record):
        raw = _encoded(record)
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
