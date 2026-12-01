"""Measure a numerical body update of a unified definition package against an independent full export.

Pass the previous --baseline, --baseline-source and producer --cache (containing
unified/latest.json), the edited --source, an independent ordinary --reference
and a fresh --output. The reference may also be a wheel containing one definition
package. Edit free helpers or one standalone free kernel. An isolated kernel
can change its array element dtype alongside Host code in the same module.
--work-dir holds the reusable reverse index. Run in the same producer environment, with the edited
source on PYTHONPATH for workers.
A candidate is published only after every delivered file matches the reference.
Timings exclude building that reference. This is a producer experiment for
free and owner kernels with stable capture, rejection and dispatch contracts.
Use a frozen baseline and a quiescent source tree.
"""
import argparse
import ast
import filecmp
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from zipfile import ZipFile
import zlib

from _helper_relink import View, affected_entries, dependency_index, encoded, numerical_actions, relink, standalone_entry


def files(root):
    return {f.relative_to(root) for f in root.rglob("*")
            if f.is_file() and "__pycache__" not in f.parts and f.suffix != ".pyc"}


def changed_definitions(before, after, sources):
    paths = files(before)
    if paths != files(after):
        raise ValueError("Source inventory changed")
    helpers, kernels, host_modules = [], [], set()
    for path in sorted(paths):
        old_raw, new_raw = (before / path).read_bytes(), (after / path).read_bytes()
        if old_raw == new_raw:
            continue
        name = path.with_suffix("")
        module = ".".join((name.parent if name.name == "__init__" else name).parts)
        if path.suffix != ".py" or module not in sources:
            raise ValueError("Changed file is outside the baseline source closure: " + str(path))
        old_text = (before / path).read_text(encoding="utf-8")
        if sources[module] != hashlib.sha256(old_text.encode()).hexdigest():
            raise ValueError("Changed file is outside the baseline source closure: " + str(path))
        left, right = ast.parse(old_text).body, ast.parse(new_raw).body
        if len(left) != len(right):
            raise ValueError("Module declarations changed: " + module)
        found = False
        for a, b in zip(left, right):
            if ast.dump(a) == ast.dump(b):
                continue
            kinds = {d.attr for d in getattr(a, "decorator_list", ()) if isinstance(d, ast.Attribute)}
            if not (isinstance(a, ast.FunctionDef) and isinstance(b, ast.FunctionDef)):
                raise ValueError("Only free device function bodies may change: " + module)
            a.body, b.body = [], []
            if not a.decorator_list and not b.decorator_list and ast.dump(a) == ast.dump(b):
                host_modules.add(module)
                continue
            if not kinds & {"func", "real_func", "kernel"}:
                raise ValueError("Changed unsupported decorator: " + a.name)
            if "kernel" in kinds:
                # Keep names, arity, defaults and decorators. Argument changes
                # are checked against the typed before/after entry contracts.
                for fn in (a, b):
                    for param in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs:
                        param.annotation = None
            if ast.dump(a) != ast.dump(b):
                raise ValueError("Device signature or decorator changed: " + a.name)
            (kernels if "kernel" in kinds else helpers).append(module + "." + a.name)
            found = True
        if not found:
            raise ValueError("No changed device body in " + module)
    if kernels and (helpers or len(kernels) != 1):
        raise ValueError("A standalone kernel edit must be isolated")
    if host_modules and (not kernels or host_modules != {kernels[0].rpartition(".")[0]}):
        raise ValueError("Host edits must share the rebuilt standalone kernel's module")
    if not helpers and not kernels:
        raise ValueError("No device edit")
    return helpers, kernels[0] if kernels else None


def reverse_index(raw, directory):
    digest = hashlib.sha256(b"reverse-capture-dispatch-v5\0")
    digest.update(raw)
    key = digest.digest()
    path = directory / "capture-users"
    try:
        record = path.read_bytes()
        if record[:32] == key and record[32:64] == hashlib.sha256(record[64:]).digest():
            return json.loads(zlib.decompress(record[64:])), True
    except (OSError, ValueError, zlib.error):
        pass
    index = dependency_index(raw)
    payload = zlib.compress(encoded(index), 1)
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        tmp.write_bytes(key + hashlib.sha256(payload).digest() + payload)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return index, False


def seed_cache(cache, directory, state, declarations):
    target = directory / "unified"
    target.mkdir(parents=True)
    (target / "latest.json").write_bytes(encoded(state))
    for key in ("catalog", "helpers", "calls"):
        if key == "calls" and key not in state:
            continue
        digest = state[key]
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Malformed producer catalog digest")
        name = digest + ".tcb"
        shutil.copyfile(cache / "unified" / name, target / name)
    path = directory / "portable/declarations/latest.json"
    path.parent.mkdir(parents=True)
    path.write_bytes(declarations)


def verify(candidate, reference):
    paths = {p.relative_to(candidate).as_posix() for p in candidate.rglob("*") if p.is_file()}
    if reference.suffix == ".whl" and reference.is_file():
        with ZipFile(reference) as archive:
            names = [info.filename for info in archive.infolist() if not info.is_dir()]
            members = set(names)
            if len(names) != len(members):
                raise ValueError("Duplicate wheel member")
            prefixes = [name.removesuffix("code.tcm") for name in members if name.rpartition("/")[2] == "code.tcm"]
            prefixes = [prefix for prefix in prefixes if prefix + "package.json" in members]
            if len(prefixes) != 1:
                raise ValueError("Reference wheel must contain exactly one definition package")
            prefix, = prefixes
            if {n[len(prefix):] for n in members if n.startswith(prefix)} != paths:
                raise ValueError("Delivered file set differs from the reference wheel")
            for name in sorted(paths):
                with archive.open(prefix + name) as expected, (candidate / name).open("rb") as actual:
                    if archive.getinfo(prefix + name).file_size != os.fstat(actual.fileno()).st_size:
                        raise ValueError("Package differs from reference wheel: " + name)
                    for block in iter(lambda: expected.read(1024 * 1024), b""):
                        if actual.read(len(block)) != block:
                            raise ValueError("Package differs from reference wheel: " + name)
    else:
        if paths != {p.relative_to(reference).as_posix() for p in reference.rglob("*") if p.is_file()}:
            raise ValueError("Delivered file set differs from the ordinary export")
        for name in sorted(paths):
            if not filecmp.cmp(candidate / name, reference / name, shallow=False):
                raise ValueError("Package differs from ordinary export: " + name)
    return len(paths)


def run(args):
    start = time.perf_counter()
    if args.output.exists():
        raise FileExistsError(args.output)
    for dest in (args.work_dir, args.output):
        for src in (args.source, args.baseline_source, args.baseline, args.cache, args.reference):
            if dest.is_relative_to(src) or src.is_relative_to(dest):
                raise ValueError("Separate working paths from the inputs")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.source))
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        temp = Path(temp)
        sys.pycache_prefix = str(temp / "pycache")
        os.environ["PYTHONPYCACHEPREFIX"] = sys.pycache_prefix
        os.environ["PYTHONPATH"] = os.pathsep.join([str(args.source), os.environ.get("PYTHONPATH", "")])
        sys.dont_write_bytecode = True
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
        state = json.loads((args.cache / "unified/latest.json").read_bytes())
        with ZipFile(args.baseline / "code.tcm") as archive:
            old = View(args.baseline, archive)
            if (Path(state["output"]).resolve() != args.baseline
                    or state["tcm_sha256"] != old.document["tcm_sha256"]
                    or hashlib.sha256((args.baseline / "code.tcm").read_bytes()).hexdigest() != state["tcm_sha256"]):
                raise ValueError("Producer cache does not match baseline")
            helpers, kernel = changed_definitions(args.baseline_source, args.source, old.manifest["sources"])
            source_done = time.perf_counter()
            declarations = (args.cache / "portable/declarations/latest.json").read_bytes()
            deps, hit = reverse_index(declarations, args.work_dir)
            definitions = ({standalone_entry(old.manifest, deps, kernel): kernel} if kernel else
                           affected_entries(old.manifest, deps, helpers))
            modules, actions, rejected_origins = numerical_actions(old.manifest, definitions, deps, helpers)
            full_context = bool(rejected_origins)
            selected = time.perf_counter()
            cache = temp / "cache"
            seed_cache(args.cache, cache, state, declarations)
            import taichi_forge as ti

            if full_context:
                from taichi_forge.aot._unified_package import export_library

                roots = [importlib.import_module(n) for n in old.manifest["module_roots"]]
                export_library(roots, temp / "partial", old.document["targets"], old.document["target_capabilities"],
                               args.source, cache, numerical_slice=dict(baseline=str(args.baseline), modules=modules,
                                                                      definitions=actions))
            else:
                ti.aot.export_package([importlib.import_module(n) for n in modules], temp / "partial",
                                      arch=old.document["targets"], caps=old.document["target_capabilities"],
                                      artifact_format="unified-bc-library", source_root=args.source, build_cache=cache)
            partial_state = json.loads((cache / "unified/latest.json").read_bytes())
            if any(partial_state[k] != state[k] for k in ("context", "native_context")):
                raise ValueError("Producer context changed")
            current_deps = dependency_index((cache / "portable/declarations/latest.json").read_bytes())
            compiled = time.perf_counter()
            stage = Path(tempfile.mkdtemp(dir=args.output.parent, prefix="." + args.output.name + "."))
            try:
                with ZipFile(temp / "partial/code.tcm") as partial_archive:
                    part = View(temp / "partial", partial_archive)
                    mapping = relink(old, part, definitions, deps, current_deps, helpers, stage, kernel=kernel)
                linked = time.perf_counter()
                count = verify(stage, args.reference)
            except BaseException:
                shutil.rmtree(stage)
                raise
        from taichi_forge.aot._package import _publish_package

        _publish_package(stage, args.output)
    end = time.perf_counter()
    return dict(helpers=helpers, kernel=kernel, modules=modules, full_declaration_context=full_context,
                affected_definitions=sorted(set(definitions.values())),
                refreshed=len(mapping), entries=len(old.index["entries"]), files_verified=count,
                producer=partial_state["produce"], dependency_index_hit=hit,
                source_seconds=source_done - start, selection_seconds=selected - source_done,
                compile_seconds=compiled - selected, link_seconds=linked - compiled,
                candidate_seconds=linked - start, verify_and_cleanup_seconds=end - linked, total_seconds=end - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "baseline-source", "source", "cache", "reference", "work-dir", "output"):
        parser.add_argument("--" + field, required=True, type=lambda v: Path(v).resolve())
    print(json.dumps(run(parser.parse_args()), indent=2))
